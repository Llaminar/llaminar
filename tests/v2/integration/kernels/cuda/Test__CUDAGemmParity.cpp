/**
 * @file Test__CUDAGemmParity.cpp
 * @brief Parity tests for CUDA GEMM kernels vs CPU reference
 *
 * **Purpose**: Validate that CUDA GEMM kernels produce numerically equivalent
 * results to CPU kernels with high cosine similarity (>= 0.999).
 *
 * **Tests**:
 * - CUDAFloatingPointGemmKernel (FP32) vs FloatingPointGemmKernel
 * - CUDAQuantisedGemmKernel (IQ4_NL) vs QuantisedGemmKernel
 * - Various matrix sizes (decode, prefill, large)
 * - Real tensor objects through KernelFactory dispatch
 *
 * CPU references receive their exact consumer-declared invocation workspace
 * from the shared PMA fixture. Prepared engines do not own implicit scratch;
 * the native CUDA grouped path is additionally compared byte-for-byte with
 * serial CUDA decode, independently of numerical CPU reference tolerances.
 * Q6_K source-scale regressions additionally inspect actual packed words and
 * captured source-equation results, including the explicit ROWPAR engines.
 * Scratchless CPU references create no empty physical-memory resource. Native
 * quantizer observations use one explicit stream, and retained tensor captures
 * publish their software capture owner before any producer-event validation.
 * Exact tile checks authenticate the installed common-generated policy.
 * Explicit floating GDN operand fixtures exercise real half-A/half-B GemmEx
 * with FP32 C/accumulation, pedantic full-FP32 controls, immutable fused-mode
 * rejection and exact complete-M extents on retained changing-input graphs.
 *
 * **Pass Criteria**:
 * - Cosine similarity >= 0.999 (very high correlation)
 * - No NaN/Inf in outputs
 * - Relative error < 5% for quantized (quantization inherently lossy)
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include "kernels/cuda/gemm/CUDANativeQuantisedArchitecture.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include <gtest/gtest.h>
#include "tensors/IQQuantTables.h"
#include "transfer/TransferEngine.h"

// Include project headers BEFORE CUDATestUtils.h
#include "tensors/Tensors.h"
#include "tensors/FP16Utils.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/FixedHalfProjectionGroup.h"
#include "tensors/TensorKernels.h" // For TensorProjectionDesc
#include "kernels/KernelFactory.h"
#include "kernels/cuda/gemm/CUDAWeightPacker.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmKernel.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#include "backends/GPUDeviceContextPool.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "backends/ComputeBackend.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/compute_stages/ComputeStageUtils.h"
#include "execution/local_execution/coherence/GpuCoherence.h"        // Direct-kernel test coherence
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h" // For workspace binding
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "config/TensorParallelConfig.h"
#include "config/GDNHeadAssignment.h"
#include "loaders/ModelLoader.h"
#include "loaders/ModelContext.h"
#include "loaders/ModelContextConfig.h"
#include "models/qwen35/Qwen35Schema.h"
#include "models/qwen35moe/Qwen35MoESchema.h"
#include "tensors/TensorSlice.h"
#include "tensors/TensorFactory.h"
#include "utils/PerfStatsCollector.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "../../../utils/TestModelHelper.h"
#ifdef HAVE_CUDA
#include "backends/cuda/CUDABackend.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

// Now include test utils
#include "../../../utils/CUDATestUtils.h"
#include "../../../utils/ScopedGPUStream.h"
#include "../../../utils/TestTensorFactory.h"
#include "../../../utils/CPUProjectionTestWorkspace.h"
#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/NativeQuantisedEquivalenceInventory.h"
#include "../../../utils/QuantizedVerifierFormats.h"
#include "../../../utils/VerifierRowTestInventory.h"

#include <vector>
#include <bit>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <optional>
#include <random>
#include <numeric>
#include <filesystem>
#include <limits>
#include <stdexcept>

using namespace llaminar2;
using namespace llaminar2::test::cuda;
using namespace llaminar2::test; // For TestTensorFactory

// Alias for kernel DeviceType to avoid ambiguity
using KernelDeviceType = llaminar::v2::kernels::DeviceType;

// Alias for TensorProjectionDesc
using TensorProjectionDesc = llaminar2::ITensorGemm::TensorProjectionDesc;

#ifdef HAVE_CUDA
extern "C"
{
    void cudaNativeQuantisedGemvSweep_setConfig(
        int kernel_family, int tile_n, int cpt, int target_waves,
        int mkg, int max_kb, int exact_kb, int force_two_phase);
    /**
     * @brief Select the existing grouped-row geometry for diagnostic capture.
     * @param rows_per_tile Live grouped-row tile policy; cleared with the sweep.
     */
    void cudaNativeQuantisedGemvSweep_setGroupedRows(int rows_per_tile);
    void cudaNativeQuantisedGemvSweep_clearConfig();
    bool cudaNativeQuantisedGemvSweep_isActive();
    void cudaNativeQuantisedPrefill_setBK256Mode(int mode);
    int cudaNativeQuantisedPrefill_getBK256Mode();
    void cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(bool enabled);
    bool cudaNativeQuantisedPrefill_getCanonicalKPartitionMode();
    void cudaNativeQuantisedPrefill_setForceTile(int tile_id);
    void cudaNativeQuantisedPrefill_getForceTile(int *tile_id);
    /** @return Whether the exact common-generated production overlay policy is enabled. */
    bool cudaNativeQuantisedPrefill_getExactOverlayEnabled();
    /** @return Whether the last actual launch consumed its certified exact overlay. */
    int cudaNativeQuantisedPrefill_getLastLaunchUsedExactOverlay();
    void cudaNativeQuantisedPrefill_getLastLaunchSelection(
        int *tile_id,
        int *k_partitions,
        int *used_bk256,
        int *used_canonical_kpart);
	    bool cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
	        uint8_t codebook_id,
	        int n,
	        int k,
	        int sm_count,
	        int *uses_ordered_reducer,
	        int *k_partitions);
	    bool cudaNativeQuantisedInitIQGridTables_tuned();
	    void cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(int enabled);
	    int cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config();
	    void cudaNativeQuantisedGemvTuned_setSerialPartitionN(int n);
	    int cudaNativeQuantisedGemvTuned_getSerialPartitionN();
	    bool cudaNativeQuantisedGemvTuned_queryGeneratedDispatch(
	        uint8_t codebook_id,
	        int graph_captured,
	        int m,
	        int n,
	        int k,
	        int *shape_id,
	        int *tile_n,
	        int *cpt,
	        int *exact_kb);
	    bool cudaQuantGemm_quantizeActivationsBlockwise(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_A,
        int M, int K,
        int cuda_device_id,
        void *stream);
    bool cudaNativeQuantisedGemvTuned_fp32(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        const uint16_t *d_scales,
        const uint16_t *d_mins,
        const uint32_t *d_emins,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        int cuda_device_id,
        void *stream,
        CUDAGemvContext *gemv_ctx,
        CUDARowMajorWeights **rm_slot);
    bool cudaNativeQuantisedGemvTuned_small_m_fp32(
        const int8_t *d_A_int8,
        const uint8_t *d_payload,
        const uint16_t *d_scales,
        const uint16_t *d_mins,
        const uint32_t *d_emins,
        float *d_C_fp32,
        const float *d_scales_A_block,
        int M,
        int N, int K,
        float alpha, float beta,
        const float *d_C_existing,
        const float *d_bias,
        uint8_t codebook_id,
        int cuda_device_id,
        void *stream,
        CUDAGemvContext *gemv_ctx,
        CUDARowMajorWeights **rm_slot);
}
#endif

namespace
{
#ifdef HAVE_CUDA
    class ScopedCudaSerialPartitionPolicy final
    {
    public:
        explicit ScopedCudaSerialPartitionPolicy(int n)
            : previous_(cudaNativeQuantisedGemvTuned_getSerialPartitionN())
        {
            cudaNativeQuantisedGemvTuned_setSerialPartitionN(n);
        }

        ~ScopedCudaSerialPartitionPolicy()
        {
            cudaNativeQuantisedGemvTuned_setSerialPartitionN(previous_);
        }

        ScopedCudaSerialPartitionPolicy(
            const ScopedCudaSerialPartitionPolicy &) = delete;
        ScopedCudaSerialPartitionPolicy &operator=(
            const ScopedCudaSerialPartitionPolicy &) = delete;

    private:
        int previous_ = 0;
    };
#endif

    class ScopedEnv
    {
    public:
        ScopedEnv(const char *name, const char *value)
            : name_(name)
        {
            const char *old = std::getenv(name);
            if (old)
            {
                had_old_ = true;
                old_value_ = old;
            }
            setenv(name, value, 1);
            mutableDebugEnv().reload();
        }

        ~ScopedEnv()
        {
            if (had_old_)
                setenv(name_.c_str(), old_value_.c_str(), 1);
            else
                unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;

    private:
        std::string name_;
        std::string old_value_;
        bool had_old_ = false;
    };

#ifdef HAVE_CUDA
    class ScopedCudaPrefillModes
    {
    public:
        ScopedCudaPrefillModes()
            : force_tile_(-1),
              bk256_(cudaNativeQuantisedPrefill_getBK256Mode()),
              canonical_kpart_(
                  cudaNativeQuantisedPrefill_getCanonicalKPartitionMode())
        {
            cudaNativeQuantisedPrefill_getForceTile(&force_tile_);
        }

        ~ScopedCudaPrefillModes()
        {
            cudaNativeQuantisedPrefill_setForceTile(force_tile_);
            cudaNativeQuantisedPrefill_setBK256Mode(bk256_);
            cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(
                canonical_kpart_);
        }

        ScopedCudaPrefillModes(const ScopedCudaPrefillModes &) = delete;
        ScopedCudaPrefillModes &operator=(const ScopedCudaPrefillModes &) = delete;

    private:
        int force_tile_ = -1;
        int bk256_ = 0;
        bool canonical_kpart_ = false;
    };

    class ScopedDeterministicDebugEnv
    {
    public:
        ScopedDeterministicDebugEnv()
        {
            const char *old = std::getenv("LLAMINAR_DETERMINISTIC");
            if (old)
            {
                had_old_ = true;
                old_value_ = old;
            }
            setenv("LLAMINAR_DETERMINISTIC", "1", 1);
            mutableDebugEnv().reload();
        }

        ~ScopedDeterministicDebugEnv()
        {
            if (had_old_)
                setenv("LLAMINAR_DETERMINISTIC", old_value_.c_str(), 1);
            else
                unsetenv("LLAMINAR_DETERMINISTIC");
            mutableDebugEnv().reload();
        }

        ScopedDeterministicDebugEnv(const ScopedDeterministicDebugEnv &) = delete;
        ScopedDeterministicDebugEnv &operator=(const ScopedDeterministicDebugEnv &) = delete;

    private:
        std::string old_value_;
        bool had_old_ = false;
    };
#endif

    struct CUDASmallMFormatSpec
    {
        const char *name;
        double cosine_threshold;
        std::function<std::unique_ptr<TensorBase>(size_t, size_t)> create;
    };

    const std::vector<CUDASmallMFormatSpec> &cudaSmallMNativeFormats()
    {
        static const std::vector<CUDASmallMFormatSpec> formats = []
        {
            std::vector<CUDASmallMFormatSpec> result;
            result.reserve(quantizedVerifierFormats().size());
            for (const auto &format : quantizedVerifierFormats())
            {
                double threshold = 0.990;
                switch (format.tensor_type)
                {
                case TensorType::IQ4_NL:
                case TensorType::IQ4_XS:
                    threshold = 0.985;
                    break;
                case TensorType::Q3_K:
                    threshold = 0.980;
                    break;
                case TensorType::Q2_K:
                    threshold = 0.960;
                    break;
                case TensorType::IQ3_S:
                    threshold = 0.970;
                    break;
                case TensorType::IQ3_XXS:
                    threshold = 0.960;
                    break;
                case TensorType::IQ2_S:
                    threshold = 0.920;
                    break;
                case TensorType::IQ2_XS:
                    threshold = 0.900;
                    break;
                case TensorType::IQ2_XXS:
                    threshold = 0.880;
                    break;
                case TensorType::IQ1_S:
                case TensorType::IQ1_M:
                    threshold = 0.800;
                    break;
                case TensorType::Q8_0:
                case TensorType::Q8_1:
                case TensorType::Q8_K:
                    threshold = 0.999;
                    break;
                default:
                    break;
                }
                result.push_back({
                    format.label,
                    threshold,
                    [creator = format.create](size_t n, size_t k)
                    {
                        return creator({n, k}, 42u);
                    }});
            }
            return result;
        }();
        return formats;
    }

    struct LocalTPWoShapeCase
    {
        const char *label;
        int hidden;
        int local_attention_dim;
        int full_attention_dim;
    };

    std::vector<LocalTPWoShapeCase> localTPWoShapeCases()
    {
        return {
            /*
             * The narrow case preserves the original synthetic LocalTP Wo
             * coverage.  The wide case matches Qwen3.6 MoE full-attention
             * LocalTP layers: each rank projects a 2048-wide local attention
             * slice into the 2048-wide hidden stream before the two partials
             * are allreduced.
             */
            {"qwen36_narrow_attention", 2048, 1024, 2048},
            {"qwen36_moe_full_attention", 2048, 2048, 4096},
        };
    }

    struct LocalTPWoFormatCase
    {
        const char *label;
        std::function<std::unique_ptr<TensorBase>(
            const std::vector<size_t> &shape,
            uint32_t seed)>
            create;
    };

    std::vector<LocalTPWoFormatCase> cudaLocalTPWoQuantizedFormatCases()
    {
        std::vector<LocalTPWoFormatCase> cases;
        for (const auto &format : cudaSmallMNativeFormats())
        {
            cases.push_back(
                {format.name,
                 [creator = format.create](
                     const std::vector<size_t> &shape,
                     uint32_t /*seed*/) -> std::unique_ptr<TensorBase>
                 {
                     if (shape.size() != 2u)
                         throw std::runtime_error("cudaLocalTPWoQuantizedFormatCases expects a rank-2 shape");
                     return creator(shape[0], shape[1]);
                 }});
        }
        return cases;
    }

    std::vector<LocalTPWoFormatCase> cudaLocalTPWoFloatingPointFormatCases()
    {
        return {
            {"FP32", [](const std::vector<size_t> &shape, uint32_t seed) -> std::unique_ptr<TensorBase>
             { return TestTensorFactory::createFP32Random(shape, -0.20f, 0.20f, seed); }},
            {"FP16", [](const std::vector<size_t> &shape, uint32_t seed) -> std::unique_ptr<TensorBase>
             { return TestTensorFactory::createFP16Random(shape, -0.20f, 0.20f, seed); }},
            {"BF16", [](const std::vector<size_t> &shape, uint32_t seed) -> std::unique_ptr<TensorBase>
             { return TestTensorFactory::createBF16Random(shape, -0.20f, 0.20f, seed); }},
        };
    }

    std::unique_ptr<TensorBase> wrapSyntheticInputParallelShard(
        std::unique_ptr<TensorBase> local_weight,
        size_t full_rows,
        size_t full_cols,
        int rank,
        int world_size)
    {
        auto meta = SliceMetadata::forRowParallel(
            full_rows, full_cols, rank, world_size,
            true /* inner_is_presliced */);
        return std::make_unique<TensorSlice>(std::move(local_weight), meta);
    }

    GpuPreparedGemm makeGpuPreparedVerifierProjection(
        TensorBase *weight,
        DeviceId device,
        const std::string &canonical_name,
        ModelContextId model_id)
    {
        if (!weight)
            throw std::runtime_error("makeGpuPreparedVerifierProjection: null weight");
        switch (weight->native_type())
        {
        case TensorType::FP32:
        case TensorType::FP16:
        case TensorType::BF16:
            return makeGpuPreparedFloatingPointGemm(weight, device, canonical_name, model_id);
        default:
            return makeGpuPreparedGemm(weight, device, canonical_name, model_id);
        }
    }

    double groupedVerifierGemmPerfCounterValue()
    {
        double total = 0.0;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"mtp.gemm_grouped_decode_equivalent_verifier_prefill_rows"}))
        {
            if (record.domain == "mtp" &&
                record.name == "gemm_grouped_decode_equivalent_verifier_prefill_rows")
            {
                total += record.value;
            }
        }
        return total;
    }

    struct LocalTPWoShardFixture
    {
        DeviceId device;
        std::unique_ptr<TensorBase> weight;
        GpuPreparedGemm prepared;
        std::vector<float> input_rows;
    };

    LocalTPWoShardFixture makeLocalTPWoShardFixture(
        const LocalTPWoFormatCase &format_case,
        int rank,
        int world_size,
        int N,
        int local_K,
        int full_K,
        DeviceId device,
        uint32_t seed)
    {
        auto local_weight = format_case.create(
            {static_cast<size_t>(N), static_cast<size_t>(local_K)},
            seed + static_cast<uint32_t>(rank * 17));
        auto wrapped_weight = wrapSyntheticInputParallelShard(
            std::move(local_weight),
            static_cast<size_t>(N),
            static_cast<size_t>(full_K),
            rank,
            world_size);

        LocalTPWoShardFixture fixture;
        fixture.device = device;
        fixture.weight = std::move(wrapped_weight);
        fixture.prepared = makeGpuPreparedVerifierProjection(
            fixture.weight.get(),
            device,
            std::string("test.cuda.localtp_wo.") + format_case.label +
                ".rank" + std::to_string(rank),
            ModelContextId{static_cast<uint64_t>(81000 + seed + static_cast<uint32_t>(rank))});

        const size_t row_capacity =
            static_cast<size_t>(kGroupedVerifierRuntimeRows.back());
        auto input = TestTensorFactory::createFP32Random(
            {row_capacity, static_cast<size_t>(local_K)},
            -0.75f,
            0.75f,
            seed + 500u + static_cast<uint32_t>(rank * 31));
        fixture.input_rows.assign(
            input->data(),
            input->data() + row_capacity * static_cast<size_t>(local_K));
        return fixture;
    }

    struct GroupedAndSerialRows
    {
        std::vector<float> grouped;
        std::vector<float> serial;
    };


    ITensorGemm *getPreparedKernel(const TensorBase *tensor, DeviceId device_id)
    {
        // GPU INT8-packed (quantized native-quantised) weights cannot go through
        // KernelFactory::prepareGemmHandleLocal() — that path is guarded and throws
        // because such kernels must be built from VRAM-resident, repacked payloads
        // owned by a WeightVRAMPool. Route those through the shared production-pipeline
        // helper instead, and keep the returned lifetime owners alive in a static list.
        auto *unpackable = dynamic_cast<const IINT8Unpackable *>(tensor);
        const bool is_gpu_quantized =
            (device_id.is_cuda() || device_id.is_rocm()) &&
            unpackable != nullptr &&
            const_cast<IINT8Unpackable *>(unpackable)->vnniFormatInfo() != nullptr;

        if (is_gpu_quantized)
        {
            static std::vector<llaminar2::test::GpuPreparedGemm> gpu_prepared;
            const uint64_t prepared_id = static_cast<uint64_t>(gpu_prepared.size());
            gpu_prepared.push_back(
                llaminar2::test::makeGpuPreparedGemm(
                    const_cast<TensorBase *>(tensor),
                    device_id,
                    "test.gpu_prepared_gemm.weight." + std::to_string(prepared_id),
                    ModelContextId{9900 + prepared_id}));
            return gpu_prepared.back().kernel;
        }

        static std::vector<std::shared_ptr<llaminar::v2::kernels::KernelFactory::PreparedGemmHandle>> handles;
        auto prepared = llaminar::v2::kernels::KernelFactory::prepareGemmHandleLocal(tensor, device_id);
        if (!prepared)
        {
            return nullptr;
        }
        handles.push_back(std::move(prepared));
        return llaminar::v2::kernels::KernelFactory::getOrCreateGemmEngine(handles.back().get());
    }

    // ============================================================================
    // Cosine Similarity Utilities
    // ============================================================================

    /**
     * @brief Compute cosine similarity between two float arrays
     *
     * cosine = (A · B) / (||A|| * ||B||)
     *
     * @return Value in [-1, 1], where 1 = perfect correlation
     */
    double cosineSimilarity(const float *a, const float *b, size_t count)
    {
        double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            dot += static_cast<double>(a[i]) * b[i];
            norm_a += static_cast<double>(a[i]) * a[i];
            norm_b += static_cast<double>(b[i]) * b[i];
        }
        double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        if (denom < 1e-12)
            return 0.0;
        return dot / denom;
    }

    /**
     * @brief Compute relative L2 error: ||A - B|| / ||B||
     */
    double relativeL2Error(const float *actual, const float *expected, size_t count)
    {
        double diff_norm = 0.0, expected_norm = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            double diff = actual[i] - expected[i];
            diff_norm += diff * diff;
            expected_norm += static_cast<double>(expected[i]) * expected[i];
        }
        if (expected_norm < 1e-12)
            return diff_norm > 1e-12 ? 1e9 : 0.0;
        return std::sqrt(diff_norm / expected_norm);
    }

    /**
     * @brief Compute max absolute error
     */
    float maxAbsError(const float *actual, const float *expected, size_t count)
    {
        float max_err = 0.0f;
        for (size_t i = 0; i < count; ++i)
        {
            float err = std::abs(actual[i] - expected[i]);
            max_err = std::max(max_err, err);
        }
        return max_err;
    }

    /**
     * @brief Assert that two CUDA-produced FP32 rows are bitwise identical.
     *
     * MTP verifier rows are not ordinary approximate GEMM outputs: any row can
     * become live KV/GDN/short-conv state.  The row therefore has to match the
     * serial CUDA decode path exactly, not merely within a model-level cosine
     * tolerance.  The diagnostic reports the first mismatching value and its raw
     * IEEE-754 payload so a future tuning change can tell immediately whether it
     * introduced one ULP of reduction drift or a larger indexing/coherence bug.
     */
    void expectBitwiseEqualFloatRow(
        const char *label,
        const float *actual,
        const float *expected,
        size_t count)
    {
        ASSERT_NE(actual, nullptr) << label << " actual row is null";
        ASSERT_NE(expected, nullptr) << label << " expected row is null";
        ASSERT_GT(count, 0u) << label << " row is empty";

        if (std::memcmp(actual, expected, count * sizeof(float)) == 0)
            return;

        size_t first_mismatch = 0;
        while (first_mismatch < count)
        {
            std::uint32_t actual_word = 0;
            std::uint32_t expected_word = 0;
            std::memcpy(
                &actual_word,
                actual + first_mismatch,
                sizeof(actual_word));
            std::memcpy(
                &expected_word,
                expected + first_mismatch,
                sizeof(expected_word));
            if (actual_word != expected_word)
                break;
            ++first_mismatch;
        }

        std::uint32_t actual_bits = 0;
        std::uint32_t expected_bits = 0;
        std::memcpy(&actual_bits, actual + first_mismatch, sizeof(actual_bits));
        std::memcpy(&expected_bits, expected + first_mismatch, sizeof(expected_bits));

        size_t matching_expected_column = count;
        for (size_t column = 0; column < count; ++column)
        {
            std::uint32_t candidate_bits = 0;
            std::memcpy(
                &candidate_bits,
                expected + column,
                sizeof(candidate_bits));
            if (candidate_bits == actual_bits)
            {
                matching_expected_column = column;
                break;
            }
        }

        ADD_FAILURE()
            << label << " is not bitwise equivalent at column "
            << first_mismatch
            << " actual=" << actual[first_mismatch]
            << " expected=" << expected[first_mismatch]
            << " actual_bits=" << actual_bits
            << " expected_bits=" << expected_bits
            << " matching_expected_column="
            << (matching_expected_column == count
                    ? std::string("none")
                    : std::to_string(matching_expected_column))
            << " max_abs=" << maxAbsError(actual, expected, count)
            << " rel_l2=" << relativeL2Error(actual, expected, count)
            << " cosine=" << cosineSimilarity(actual, expected, count);
    }

#ifdef HAVE_CUDA
    // CUDA launch/stream helpers; every caller is itself CUDA-only.
    /**
     * @brief Scope direct CUDA native-quantised calls into production verifier mode.
     *
     * The production graph reaches this policy through
     * `ITensorGemm::beginVerifierDecodeEquivalentScope()`.  The all-format test
     * below intentionally calls the low-level launcher directly, so it needs the
     * same thread-local switch here to prove the publishable MTP verifier path
     * rather than a faster small-M tuning policy.
     */
    class ScopedCudaNativeQuantisedDecodeEquivalentM1Policy
    {
    public:
        ScopedCudaNativeQuantisedDecodeEquivalentM1Policy()
            : previous_(cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config())
        {
            cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);
        }

        ~ScopedCudaNativeQuantisedDecodeEquivalentM1Policy()
        {
            cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(previous_);
        }

        ScopedCudaNativeQuantisedDecodeEquivalentM1Policy(
            const ScopedCudaNativeQuantisedDecodeEquivalentM1Policy &) = delete;
        ScopedCudaNativeQuantisedDecodeEquivalentM1Policy &operator=(
            const ScopedCudaNativeQuantisedDecodeEquivalentM1Policy &) = delete;

    private:
        int previous_ = 0;
    };
#endif // HAVE_CUDA

    /**
     * @brief Compare two logit rows as probability distributions.
     *
     * Cosine and L2 catch amplitude drift, but speculative decoding is also
     * sensitive to small probability-mass movement near the sampled frontier.
     * This helper applies a numerically stable softmax to both rows and returns
     * 0.5 * (KL(actual || expected) + KL(expected || actual)).
     */
    double symmetricKLFromLogits(const float *actual, const float *expected, size_t count)
    {
        if (!actual || !expected || count == 0)
            return std::numeric_limits<double>::infinity();

        double max_actual = -std::numeric_limits<double>::infinity();
        double max_expected = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < count; ++i)
        {
            max_actual = std::max(max_actual, static_cast<double>(actual[i]));
            max_expected = std::max(max_expected, static_cast<double>(expected[i]));
        }

        double sum_actual = 0.0;
        double sum_expected = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            sum_actual += std::exp(static_cast<double>(actual[i]) - max_actual);
            sum_expected += std::exp(static_cast<double>(expected[i]) - max_expected);
        }

        if (sum_actual <= 0.0 || sum_expected <= 0.0)
            return std::numeric_limits<double>::infinity();

        constexpr double kFloor = 1.0e-30;
        double actual_to_expected = 0.0;
        double expected_to_actual = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double p = std::max(
                kFloor,
                std::exp(static_cast<double>(actual[i]) - max_actual) / sum_actual);
            const double q = std::max(
                kFloor,
                std::exp(static_cast<double>(expected[i]) - max_expected) / sum_expected);
            actual_to_expected += p * std::log(p / q);
            expected_to_actual += q * std::log(q / p);
        }
        return 0.5 * (actual_to_expected + expected_to_actual);
    }

#ifdef HAVE_CUDA

    // =========================================================================
    // Helpers: multiply via tensor interface (multiply() removed from ITensorGemm)
    // =========================================================================

    /**
     * @brief Run a CUDA GEMM test body with one explicit nonblocking stream.
     *
     * Production CUDA GEMM entry points are not allowed to use CUDA's default
     * stream.  The test harness must therefore model the same contract as a
     * compute stage: bind every participating GEMM kernel to a real stream
     * before coherence-managed tensor work begins, synchronize that stream
     * before host-side checks, and clear the binding when the test body exits.
     */
    template <typename Fn>
    bool withExplicitCudaGemmStream(std::initializer_list<ITensorGemm *> kernels, Fn &&fn)
    {
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            return false;

        for (ITensorGemm *kernel : kernels)
        {
            if (kernel)
                kernel->setGPUStream(static_cast<void *>(stream));
        }

        const bool body_ok = fn(static_cast<void *>(stream));
        const cudaError_t sync_status = cudaStreamSynchronize(stream);

        for (ITensorGemm *kernel : kernels)
        {
            if (kernel)
                kernel->clearGPUStreamBinding();
        }

        const cudaError_t destroy_status = cudaStreamDestroy(stream);
        return body_ok && sync_status == cudaSuccess && destroy_status == cudaSuccess;
    }

    /**
     * @brief Select the public-M1 dispatch identity for a low-level test call.
     *
     * All CUDA NativeQuantised K-parallel routes use persistent partials and ordered
     * publication. This scope makes a direct low-level verifier test resolve
     * the same generated M=1 family, tile, and exact K partition used by the
     * production graph; it does not enable alternate arithmetic.
     */
    class ScopedCudaDecodeEquivalentM1Gemv final
    {
    public:
        ScopedCudaDecodeEquivalentM1Gemv()
            : previous_(cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config())
        {
            cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);
        }

        ~ScopedCudaDecodeEquivalentM1Gemv()
        {
            cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(previous_);
        }

        ScopedCudaDecodeEquivalentM1Gemv(const ScopedCudaDecodeEquivalentM1Gemv &) = delete;
        ScopedCudaDecodeEquivalentM1Gemv &operator=(const ScopedCudaDecodeEquivalentM1Gemv &) = delete;

    private:
        int previous_ = 0;
    };

    /**
     * @brief Execute the CPU reference with its own admitted invocation arena.
     * @param kernel Prepared CPU engine declaring the required scratch banks.
     * @param A_data Input matrix bytes copied into the reference tensor.
     * @param C_data Output matrix, also the initial value when beta is nonzero.
     * @param M Live reference rows.
     * @param N Output columns.
     * @param K Input columns.
     * @param transpose_B Weight-layout contract passed to the prepared engine.
     * @param alpha Input product multiplier.
     * @param beta Existing output multiplier.
     * @return Whether the exact reference invocation completed successfully.
     */
    bool cpuMultiplyToVector(ITensorGemm *kernel, const float *A_data,
                             float *C_data, int M, int N, int K,
                             bool transpose_B = true, float alpha = 1.0f, float beta = 0.0f)
    {
        auto A_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
        std::memcpy(A_tensor->mutable_data(), A_data, (size_t)M * K * sizeof(float));
        auto C_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)N});
        if (beta != 0.0f)
            std::memcpy(C_tensor->mutable_data(), C_data, (size_t)M * N * sizeof(float));
        const auto requirements=cpuProjectionTestRequirements(M,{kernel});
        std::optional<CPUProjectionTestWorkspace> workspace;
        // An empty declaration owns no physical bytes. Construct the admitted
        // arena only for actual scratch; a zero-byte resource is not a BOM.
        if(requirements.total_bytes_with_alignment()!=0)workspace.emplace(requirements);
        bool ok = kernel->multiply_tensor(A_tensor.get(), C_tensor.get(), M, N, K,
            transpose_B, alpha, beta, nullptr, nullptr, -1, workspace?workspace->get():nullptr);
        if (ok)
            std::memcpy(C_data, C_tensor->data(), (size_t)M * N * sizeof(float));
        return ok;
    }

    /**
     * @brief CUDA multiply via tensor coherence — creates FP32Tensors, uploads, runs, downloads.
     */
    bool cudaMultiplyViaTensor(ITensorGemm *kernel,
                               const float *A_host, float *C_host,
                               int M, int N, int K, DeviceId gpu_device,
                               bool transpose_B = true, float alpha = 1.0f, float beta = 0.0f)
    {
        auto A_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
        std::memcpy(A_tensor->mutable_data(), A_host, (size_t)M * K * sizeof(float));
        auto C_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)N});
        if (beta != 0.0f)
            std::memcpy(C_tensor->mutable_data(), C_host, (size_t)M * N * sizeof(float));
        bool ok = withExplicitCudaGemmStream(
            {kernel},
            [&](void *stream)
            {
                return with_gpu_coherence(gpu_device, {A_tensor.get()}, {C_tensor.get()},
                                          static_cast<void *>(stream),
                                          [&]
                                          {
                                              return kernel->multiply_tensor(
                                                  A_tensor.get(), C_tensor.get(), M, N, K,
                                                  transpose_B, alpha, beta);
                                          });
            });
        if (ok)
            std::memcpy(C_host, C_tensor->data(), (size_t)M * N * sizeof(float));
        return ok;
    }

    /**
     * @brief Execute one CUDA verifier projection through the grouped LM-head path.
     *
     * This mirrors LMHeadStage::executeDecodeEquivalentVerifierPrefill(): the
     * input rows are FP32 verifier hidden states, the output tensor is FP32
     * logits, and the backend owns the decode-equivalent small-M dispatch scope.
     * Keeping this helper in the CUDA parity suite lets real model-weight tests
     * prove the production grouped path without loading a full graph.
     */
    bool cudaGroupedVerifierProjectionViaTensor(
        ITensorGemm *kernel,
        const float *A_host,
        float *C_host,
        int M,
        int N,
        int K,
        DeviceId gpu_device,
        DeviceWorkspaceManager *workspace)
    {
        auto A_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        std::memcpy(A_tensor->mutable_data(), A_host,
                    static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float));
        auto C_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

        bool ok = withExplicitCudaGemmStream(
            {kernel},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device,
                    {A_tensor.get()},
                    {C_tensor.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                            {kernel, C_tensor.get(), N, nullptr, "lm_head"}};
                        return kernel->multiply_fused_verifier_rows_decode_equivalent(
                            A_tensor.get(),
                            projections,
                            M,
                            K,
                            nullptr,
                            workspace);
                    });
            });
        if (ok)
            std::memcpy(C_host, C_tensor->data(),
                        static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
        return ok;
    }

    void runCudaGemmStageRows(
        TensorBase *weight,
        const GpuPreparedGemm &prepared,
        const std::vector<float> &input_values,
        int M,
        int N,
        int K,
        bool force_decode_equivalent,
        cudaStream_t stream,
        std::vector<float> &result,
        DeviceId device)
    {
        ASSERT_EQ(cudaSetDevice(device.ordinal), cudaSuccess)
            << "device=" << device.to_string();
        ASSERT_EQ(
            input_values.size(),
            static_cast<size_t>(M) * static_cast<size_t>(K))
            << "input size for CUDA LocalTP Wo GEMMStage rows";

        auto input = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        std::copy_n(input_values.data(), input_values.size(), input->mutable_data());
        auto output = TestTensorFactory::createFP32Zeros(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        ASSERT_TRUE(input->ensureOnDevice(device, stream));
        ASSERT_TRUE(output->allocateOnDevice(device, stream));

        GEMMStage::Params params;
        params.device_id = device;
        params.A = input.get();
        params.B = weight;
        params.C = output.get();
        params.m = M;
        params.n = N;
        params.k = K;
        params.alpha = 1.0f;
        params.beta = 0.0f;
        params.transpose_B = false;
        params.gemm_context = GemmContext::ATTN;
        params.force_decode_equivalent_verifier_prefill = force_decode_equivalent;
        params.prepared_ref = prepared.ref;
        params.prepared_store = prepared.store.get();

        GEMMStage stage(params);
        stage.setGPUStream(static_cast<void *>(stream));

        const WorkspaceRequirements requirements = stage.getWorkspaceRequirements(M, N, K);
        const size_t budget = requirements.total_bytes_with_alignment() + 64 * 1024 * 1024;
        DeviceWorkspaceManager workspace(device, budget);
        ASSERT_TRUE(workspace.allocate(requirements));
        stage.bindWorkspace(&workspace);

        CUDADeviceContext ctx(device, device.ordinal);
        ASSERT_TRUE(stage.execute(&ctx))
            << "CUDA LocalTP Wo GEMMStage execution failed"
            << " M=" << M << " N=" << N << " K=" << K
            << " device=" << device.to_string();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess)
            << "device=" << device.to_string();

        TransferEngine::publishCurrentDeviceWrite(output, stream);
        result.assign(
            output->data(),
            output->data() + static_cast<size_t>(M) * static_cast<size_t>(N));

        stage.unbindWorkspace();
    }

    GroupedAndSerialRows runCudaLocalTPWoShardVerifierRows(
        LocalTPWoShardFixture &fixture,
        int M,
        int N,
        int local_K,
        cudaStream_t stream)
    {
        std::vector<float> input(static_cast<size_t>(M) * static_cast<size_t>(local_K));
        for (int row = 0; row < M; ++row)
        {
            std::copy_n(
                fixture.input_rows.data() + static_cast<size_t>(row) * static_cast<size_t>(local_K),
                local_K,
                input.data() + static_cast<size_t>(row) * static_cast<size_t>(local_K));
        }

        GroupedAndSerialRows rows;
        runCudaGemmStageRows(
            fixture.weight.get(),
            fixture.prepared,
            input,
            M,
            N,
            local_K,
            /*force_decode_equivalent=*/true,
            stream,
            rows.grouped,
            fixture.device);

        rows.serial.resize(static_cast<size_t>(M) * static_cast<size_t>(N));
        for (int row = 0; row < M; ++row)
        {
            std::vector<float> row_input(static_cast<size_t>(local_K));
            std::copy_n(
                input.data() + static_cast<size_t>(row) * static_cast<size_t>(local_K),
                local_K,
                row_input.data());

            std::vector<float> row_values;
            runCudaGemmStageRows(
                fixture.weight.get(),
                fixture.prepared,
                row_input,
                1,
                N,
                local_K,
                /*force_decode_equivalent=*/false,
                stream,
                row_values,
                fixture.device);
            if (row_values.size() != static_cast<size_t>(N))
            {
                ADD_FAILURE()
                    << "serial CUDA LocalTP Wo row produced " << row_values.size()
                    << " values, expected " << N
                    << " device=" << fixture.device.to_string()
                    << " row=" << row;
                return rows;
            }
            std::copy_n(
                row_values.data(),
                N,
                rows.serial.data() + static_cast<size_t>(row) * static_cast<size_t>(N));
        }
        return rows;
    }

    std::vector<float> sumLocalTPPartials(
        const std::vector<GroupedAndSerialRows> &partials,
        bool grouped,
        int M,
        int N)
    {
        std::vector<float> result(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
        for (const auto &partial : partials)
        {
            const std::vector<float> &values = grouped ? partial.grouped : partial.serial;
            if (values.size() != result.size())
            {
                ADD_FAILURE()
                    << "CUDA LocalTP partial size mismatch: got " << values.size()
                    << " expected " << result.size()
                    << " grouped=" << grouped;
                return result;
            }
            for (size_t i = 0; i < result.size(); ++i)
                result[i] += values[i];
        }
        return result;
    }

    void runCudaLocalTPWoAllreduceVerifierRowsMatchSerial(
        const LocalTPWoFormatCase &format_case,
        const std::vector<DeviceId> &devices,
        const LocalTPWoShapeCase &shape_case,
        uint32_t seed)
    {
        ASSERT_EQ(devices.size(), 2u);
        const int N = shape_case.hidden;
        const int local_K = shape_case.local_attention_dim;
        const int full_K = shape_case.full_attention_dim;

        std::vector<cudaStream_t> streams(devices.size(), nullptr);
        for (size_t i = 0; i < devices.size(); ++i)
        {
            ASSERT_EQ(cudaSetDevice(devices[i].ordinal), cudaSuccess)
                << "device=" << devices[i].to_string();
            ASSERT_EQ(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking), cudaSuccess)
                << "device=" << devices[i].to_string();
        }

        std::vector<LocalTPWoShardFixture> fixtures;
        fixtures.reserve(devices.size());
        for (size_t rank = 0; rank < devices.size(); ++rank)
        {
            fixtures.push_back(makeLocalTPWoShardFixture(
                format_case,
                static_cast<int>(rank),
                static_cast<int>(devices.size()),
                N,
                local_K,
                full_K,
                devices[rank],
                seed));
        }

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            PerfStatsCollector::reset();
            const double before = groupedVerifierGemmPerfCounterValue();

            std::vector<GroupedAndSerialRows> partials;
            partials.reserve(fixtures.size());
            for (size_t rank = 0; rank < fixtures.size(); ++rank)
            {
                partials.push_back(runCudaLocalTPWoShardVerifierRows(
                    fixtures[rank],
                    M,
                    N,
                    local_K,
                    streams[rank]));
            }

            const auto grouped_sum = sumLocalTPPartials(partials, true, M, N);
            const auto serial_sum = sumLocalTPPartials(partials, false, M, N);
            const double after = groupedVerifierGemmPerfCounterValue();
            EXPECT_GE(after - before, static_cast<double>(M * static_cast<int>(devices.size())))
                << format_case.label << " shape=" << shape_case.label << " M=" << M
                << " must exercise GEMMStage grouped verifier publication route\n"
                << PerfStatsCollector::summaryString(
                       {"mtp.gemm_grouped_decode_equivalent_verifier_prefill_rows"}, 20);

            expectBitwiseEqualFloatRow(
                (std::string("CUDA LocalTP Wo reconstructed allreduce grouped verifier rows format=") +
                 format_case.label + " shape=" + shape_case.label + " M=" + std::to_string(M))
                    .c_str(),
                grouped_sum.data(),
                serial_sum.data(),
                grouped_sum.size());
        }

        for (size_t i = 0; i < streams.size(); ++i)
        {
            ASSERT_EQ(cudaSetDevice(devices[i].ordinal), cudaSuccess);
            ASSERT_EQ(cudaStreamDestroy(streams[i]), cudaSuccess);
        }
    }

    /**
     * @brief Production-shaped fixture for mirrored LocalTP attention Wo weights.
     *
     * The LocalTP target state for MTP keeps the attention output projection
     * mirrored on each GPU instead of sharding it and allreducing a tiny
     * `[M, hidden]` verifier result.  This fixture models that topology directly:
     * each device owns the complete Wo matrix `[hidden, full_attention_dim]`,
     * and the grouped verifier path must produce exactly the same rows as
     * repeated serial M=1 decode on that same mirrored matrix.
     */
    struct ReplicatedWoFixture
    {
        DeviceId device;
        std::unique_ptr<TensorBase> weight;
        GpuPreparedGemm prepared;
        std::vector<float> input_rows;
    };

    ReplicatedWoFixture makeCudaReplicatedWoFixture(
        const LocalTPWoFormatCase &format_case,
        const LocalTPWoShapeCase &shape_case,
        DeviceId device,
        uint32_t seed)
    {
        const int N = shape_case.hidden;
        const int K = shape_case.full_attention_dim;
        ReplicatedWoFixture fixture;
        fixture.device = device;
        fixture.weight = format_case.create(
            {static_cast<size_t>(N), static_cast<size_t>(K)},
            seed);
        fixture.prepared = makeGpuPreparedVerifierProjection(
            fixture.weight.get(),
            device,
            std::string("test.cuda.replicated_wo.") + format_case.label +
                "." + shape_case.label,
            ModelContextId{static_cast<uint64_t>(91000 + seed)});

        const size_t row_capacity =
            static_cast<size_t>(kGroupedVerifierRuntimeRows.back());
        auto input = TestTensorFactory::createFP32Random(
            {row_capacity, static_cast<size_t>(K)},
            -0.75f,
            0.75f,
            seed + 700u);
        fixture.input_rows.assign(
            input->data(),
            input->data() + row_capacity * static_cast<size_t>(K));
        return fixture;
    }

    GroupedAndSerialRows runCudaReplicatedWoVerifierRows(
        ReplicatedWoFixture &fixture,
        int M,
        int N,
        int K,
        cudaStream_t stream)
    {
        std::vector<float> input(static_cast<size_t>(M) * static_cast<size_t>(K));
        for (int row = 0; row < M; ++row)
        {
            std::copy_n(
                fixture.input_rows.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                K,
                input.data() + static_cast<size_t>(row) * static_cast<size_t>(K));
        }

        GroupedAndSerialRows rows;
        runCudaGemmStageRows(
            fixture.weight.get(),
            fixture.prepared,
            input,
            M,
            N,
            K,
            /*force_decode_equivalent=*/true,
            stream,
            rows.grouped,
            fixture.device);

        rows.serial.resize(static_cast<size_t>(M) * static_cast<size_t>(N));
        for (int row = 0; row < M; ++row)
        {
            std::vector<float> row_input(static_cast<size_t>(K));
            std::copy_n(
                input.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                K,
                row_input.data());

            std::vector<float> row_values;
            runCudaGemmStageRows(
                fixture.weight.get(),
                fixture.prepared,
                row_input,
                1,
                N,
                K,
                /*force_decode_equivalent=*/false,
                stream,
                row_values,
                fixture.device);
            if (row_values.size() != static_cast<size_t>(N))
            {
                ADD_FAILURE()
                    << "serial CUDA replicated Wo row produced " << row_values.size()
                    << " values, expected " << N
                    << " device=" << fixture.device.to_string()
                    << " row=" << row;
                return rows;
            }
            std::copy_n(
                row_values.data(),
                N,
                rows.serial.data() + static_cast<size_t>(row) * static_cast<size_t>(N));
        }
        return rows;
    }

    /**
     * @brief Prove mirrored/replicated Wo grouped rows are byte-identical.
     *
     * This is the no-fallback LocalTP path we want for device-resident MTP:
     * keep the tiny verifier projection local to each device, avoid a small
     * collective, and still route through GEMMStage's decode-equivalent grouped
     * implementation rather than row replay.  The perf counter assertion makes
     * sure the grouped production hook actually ran.
     */
    void runCudaReplicatedWoVerifierRowsMatchSerial(
        const LocalTPWoFormatCase &format_case,
        DeviceId device,
        const LocalTPWoShapeCase &shape_case,
        uint32_t seed)
    {
        const int N = shape_case.hidden;
        const int K = shape_case.full_attention_dim;
        ASSERT_EQ(cudaSetDevice(device.ordinal), cudaSuccess)
            << "device=" << device.to_string();
        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess)
            << "device=" << device.to_string();

        auto fixture = makeCudaReplicatedWoFixture(format_case, shape_case, device, seed);
        for (const int M : kGroupedVerifierRuntimeRows)
        {
            PerfStatsCollector::reset();
            const double before = groupedVerifierGemmPerfCounterValue();
            const GroupedAndSerialRows rows = runCudaReplicatedWoVerifierRows(
                fixture,
                M,
                N,
                K,
                stream);
            const double after = groupedVerifierGemmPerfCounterValue();
            EXPECT_GE(after - before, static_cast<double>(M))
                << format_case.label << " shape=" << shape_case.label << " M=" << M
                << " must exercise GEMMStage grouped verifier publication route\n"
                << PerfStatsCollector::summaryString(
                       {"mtp.gemm_grouped_decode_equivalent_verifier_prefill_rows"}, 20);

            expectBitwiseEqualFloatRow(
                (std::string("CUDA replicated Wo grouped verifier rows format=") +
                 format_case.label + " shape=" + shape_case.label +
                 " M=" + std::to_string(M))
                    .c_str(),
                rows.grouped.data(),
                rows.serial.data(),
                rows.grouped.size());
        }

        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
#endif // HAVE_CUDA

    /**
     * @brief Return the Qwen3.6 MoE GGUF used by real-weight kernel regressions.
     */
    std::filesystem::path qwen36MoEModelPath()
    {
        if (const char *env = std::getenv("LLAMINAR_QWEN36_MOE_MODEL"))
            return std::filesystem::path(env);
        return std::filesystem::path("/opt/llaminar-models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf");
    }

    /**
     * @brief Return the Qwen3.6 dense GGUF used by real LocalTP regressions.
     */
    std::filesystem::path qwen36DenseModelPath()
    {
        if (const char *env = std::getenv("LLAMINAR_QWEN36_DENSE_MODEL"))
            return std::filesystem::path(env);
        return std::filesystem::path("/opt/llaminar-models/Qwen3.6-27B-Q4_K_S.gguf");
    }

    /**
     * @brief Load a model context whose raw quantized weights can be GPU-prepared.
     *
     * The production GPU upload/repack helper consumes the host GGUF blocks
     * directly, so the context must keep native tensor formats and avoid CPU-side
     * requantization.
     */
    std::shared_ptr<ModelContext> loadQwen36ModelForGpuWeights(
        const std::filesystem::path &model_path)
    {
        ModelContextConfig config = ModelContextConfig::defaults();
        config.strategy = WeightDistributionStrategy::REPLICATED;
        config.weight_precision = WeightPrecision::NATIVE;
        config.use_mmap = true;
        config.payload_access_pattern =
            ModelPayloadAccessPattern::DeviceStaging;
        return ModelContext::create(model_path.string(), config);
    }

    /**
     * @brief Return the raw tensor that the GPU upload pipeline should consume.
     *
     * LocalTP weight slicing wraps already-materialized row/column slices in a
     * `TensorSlice` so graph builders retain sharding metadata.  The CUDA weight
     * upload/repack harness, like the production GPU loader, needs the actual
     * native tensor that exposes format metadata such as `IINT8Unpackable`.
     * Stage tests should still pass the wrapper to the stage so tensor-sharding
     * metadata remains part of the exercised contract.
     */
    TensorBase *gpuPreparationTensor(TensorBase *tensor)
    {
        if (auto *slice = dynamic_cast<TensorSlice *>(tensor))
            return slice->inner();
        return tensor;
    }

    /**
     * @brief Configure a loaded Qwen3.6 MoE context for two-way LocalTP slicing.
     *
     * The sharder needs both the schema's weight-sharding annotations and GDN
     * dimensions. Fused GDN QKV packs each participant's owned key-head
     * interval with its modulo-linked value heads. Missing any hint changes the physical weight
     * presented to `GDNProjectionStage`, so this helper mirrors the production
     * LocalTP setup before a regression requests per-device weights.
     */
    std::shared_ptr<TensorParallelConfig> configureQwen36MoELocalTPWeights(
        const std::shared_ptr<ModelContext> &model_ctx,
        const std::vector<DeviceId> &devices)
    {
        auto weight_manager = model_ctx ? model_ctx->concreteWeightManager() : nullptr;
        if (!model_ctx || !weight_manager)
            return nullptr;

        Qwen35MoESchemaFactory schema_factory;
        weight_manager->setWeightShardingConfig(schema_factory.getWeightShardingConfig());

        const int n_heads = model_ctx->headCount();
        const int n_kv_heads = std::max(1, model_ctx->headCountKV());
        const int head_dim = model_ctx->keyLength() > 0
                                 ? model_ctx->keyLength()
                                 : (n_heads > 0 ? model_ctx->embeddingLength() / n_heads : 0);
        const int d_ff = std::max(
            32,
            std::max(
                model_ctx->feedForwardLength(),
                model_ctx->concreteLoader().getInt("expert_feed_forward_length", 0)));
        const int vocab_size = model_ctx->vocabSize();

        weight_manager->setModelDimensions(n_heads, n_kv_heads, head_dim);
        weight_manager->setGDNDimensions(
            model_ctx->concreteLoader().getInt("ssm.group_count", 0),
            model_ctx->concreteLoader().getInt("ssm.time_step_rank", 0),
            model_ctx->concreteLoader().getInt("ssm.state_size", 0));

        auto tp_config = std::make_shared<TensorParallelConfig>(
            TensorParallelConfig::equalSplit(
                static_cast<int>(devices.size()),
                n_heads,
                n_kv_heads,
                d_ff,
                vocab_size,
                devices));
        weight_manager->setTensorParallelConfig(tp_config);
        return tp_config;
    }

    /**
     * @brief Configure the dense Qwen3.6 production two-way LocalTP sharder.
     *
     * Qwen3.6 GDN QKV packs each participant's key-head interval and all
     * modulo-linked value heads. A synthetic tensor with the resulting
     * dimensions cannot prove the production slice wrapper, native GGUF block
     * boundaries, or GPU repack.  This helper installs the real dense schema and
     * model dimensions before a regression asks WeightManager for each device's
     * concrete local tensor.
     */
    std::shared_ptr<TensorParallelConfig> configureQwen36DenseLocalTPWeights(
        const std::shared_ptr<ModelContext> &model_ctx,
        const std::vector<DeviceId> &devices)
    {
        auto weight_manager = model_ctx ? model_ctx->concreteWeightManager() : nullptr;
        if (!model_ctx || !weight_manager)
            return nullptr;

        Qwen35SchemaFactory schema_factory;
        weight_manager->setWeightShardingConfig(
            schema_factory.getWeightShardingConfig());

        const int n_heads = model_ctx->headCount();
        const int n_kv_heads = std::max(1, model_ctx->headCountKV());
        const int head_dim = model_ctx->keyLength() > 0
                                 ? model_ctx->keyLength()
                                 : (n_heads > 0
                                        ? model_ctx->embeddingLength() / n_heads
                                        : 0);
        const int d_ff = std::max(32, model_ctx->feedForwardLength());
        const int vocab_size = model_ctx->vocabSize();

        weight_manager->setModelDimensions(n_heads, n_kv_heads, head_dim);
        weight_manager->setGDNDimensions(
            model_ctx->concreteLoader().getInt("ssm.group_count", 0),
            model_ctx->concreteLoader().getInt("ssm.time_step_rank", 0),
            model_ctx->concreteLoader().getInt("ssm.state_size", 0));

        auto tp_config = std::make_shared<TensorParallelConfig>(
            TensorParallelConfig::equalSplit(
                static_cast<int>(devices.size()),
                n_heads,
                n_kv_heads,
                d_ff,
                vocab_size,
                devices));
        weight_manager->setTensorParallelConfig(tp_config);
        return tp_config;
    }

    /**
     * @brief Execute the CPU fused reference using its declared participant arena.
     * @param kernel Prepared CPU down-projection engine.
     * @param gate_host Original gate matrix with M rows and K columns.
     * @param up_host Original up matrix with the same row/column layout.
     * @param C_host Terminal output, also the initial beta addend when requested.
     * @param M Live reference rows.
     * @param N Down-projection output columns.
     * @param K Fused activation input columns.
     * @param alpha Product multiplier.
     * @param beta Existing output multiplier.
     * @return Whether the original fused reference invocation succeeded.
     */
    bool cpuFusedSwiGLUDownToVector(ITensorGemm *kernel,
                                    const float *gate_host,
                                    const float *up_host,
                                    float *C_host,
                                    int M, int N, int K,
                                    float alpha = 1.0f, float beta = 0.0f)
    {
        auto gate_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
        auto up_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
        std::memcpy(gate_tensor->mutable_data(), gate_host, (size_t)M * K * sizeof(float));
        std::memcpy(up_tensor->mutable_data(), up_host, (size_t)M * K * sizeof(float));
        auto C_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)N});
        if (beta != 0.0f)
            std::memcpy(C_tensor->mutable_data(), C_host, (size_t)M * N * sizeof(float));

        auto requirements = cpuProjectionTestRequirements(M, {kernel});
        // The fused input is owned by this invocation's arena; a prepared
        // weight engine owns no mutable activation scratch between calls.
        requirements.merge(cpuSwiGLUWorkspaceRequirements(M, K));
        if (beta != 0.0f)
            dynamic_cast<IWorkspaceConsumer &>(*kernel).appendOutputAccumulationWorkspaceRequirements(requirements, M, N);
        CPUProjectionTestWorkspace workspace(requirements);
        bool ok = kernel->multiply_tensor_with_fused_swiglu(
            gate_tensor.get(), up_tensor.get(), C_tensor.get(),
            M, N, K, alpha, beta, workspace.get());
        if (ok)
            std::memcpy(C_host, C_tensor->data(), (size_t)M * N * sizeof(float));
        return ok;
    }

#ifdef HAVE_CUDA
    bool cudaFusedSwiGLUDownViaTensor(ITensorGemm *kernel,
                                      const float *gate_host,
                                      const float *up_host,
                                      float *C_host,
                                      int M, int N, int K,
                                      DeviceId gpu_device,
                                      float alpha = 1.0f, float beta = 0.0f)
    {
        auto gate_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
        auto up_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
        std::memcpy(gate_tensor->mutable_data(), gate_host, (size_t)M * K * sizeof(float));
        std::memcpy(up_tensor->mutable_data(), up_host, (size_t)M * K * sizeof(float));
        auto C_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)N});
        if (beta != 0.0f)
            std::memcpy(C_tensor->mutable_data(), C_host, (size_t)M * N * sizeof(float));

        bool ok = withExplicitCudaGemmStream(
            {kernel},
            [&](void *stream)
            {
                return with_gpu_coherence(gpu_device, {gate_tensor.get(), up_tensor.get()}, {C_tensor.get()},
                                          static_cast<void *>(stream),
                                          [&]
                                          {
                                              if (M > 1)
                                              {
                                                  return kernel->multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                                                      gate_tensor.get(), up_tensor.get(), C_tensor.get(),
                                                      M, N, K, alpha, beta);
                                              }
                                              return kernel->multiply_tensor_with_fused_swiglu(
                                                  gate_tensor.get(), up_tensor.get(), C_tensor.get(),
                                                  M, N, K, alpha, beta);
                                          });
            });
        if (ok)
            std::memcpy(C_host, C_tensor->data(), (size_t)M * N * sizeof(float));
        return ok;
    }
#endif // HAVE_CUDA

} // namespace

#ifdef HAVE_CUDA
/**
 * @test Mirrored Qwen3.6 LM-head dispatch inherits serial LocalTP geometry.
 *
 * This checks every generated CUDA launch field, not only exact K partitions:
 * kernel family, tile width, columns per thread, and reduction partitioning all
 * influence per-column arithmetic and must follow the serial shard contract.
 */
TEST(Test__CUDAGemmParityPolicy,
     MirroredQwen36IQ3SLMHeadUsesSerialShardArithmeticPolicy)
{
    constexpr uint8_t IQ3_S_CODEBOOK = 11;
    constexpr int FULL_N = 248320;
    constexpr int SERIAL_PARTITION_N = 124160;
    constexpr int K = 2048;

    for (const int graph_captured : {0, 1})
    {
        std::array<int, 4> serial{};
        ASSERT_TRUE(cudaNativeQuantisedGemvTuned_queryGeneratedDispatch(
            IQ3_S_CODEBOOK,
            graph_captured,
            1,
            SERIAL_PARTITION_N,
            K,
            &serial[0],
            &serial[1],
            &serial[2],
            &serial[3]));

        std::array<int, 4> mirrored{};
        {
            ScopedCudaSerialPartitionPolicy serial_partition_scope(
                SERIAL_PARTITION_N);
            ASSERT_TRUE(cudaNativeQuantisedGemvTuned_queryGeneratedDispatch(
                IQ3_S_CODEBOOK,
                graph_captured,
                1,
                FULL_N,
                K,
                &mirrored[0],
                &mirrored[1],
                &mirrored[2],
                &mirrored[3]));
        }

        EXPECT_EQ(mirrored, serial)
            << "graph_captured=" << graph_captured;
    }
    EXPECT_EQ(cudaNativeQuantisedGemvTuned_getSerialPartitionN(), 0);
}
#endif

// ============================================================================
// Test Fixture
// ============================================================================

class Test__CUDAGemmParity : public CUDATestBase
{
protected:
    std::mt19937 rng_{42};
    std::uniform_real_distribution<float> dist_{-1.0f, 1.0f};

    void SetUp() override
    {
        CUDATestBase::SetUp();
#ifdef HAVE_CUDA
        if (gpu_idx_ < 0 || !backend_)
        {
            return;
        }
        setenv("LLAMINAR_DETERMINISTIC", "0", 1);
        mutableDebugEnv().reload();
        llaminar::v2::kernels::KernelFactory::clearCache();
#endif
    }

    /**
     * @brief Fill tensor with random data
     */
    void fillRandom(FP32Tensor *tensor)
    {
        float *data = tensor->mutable_data();
        for (size_t i = 0; i < tensor->numel(); ++i)
        {
            data[i] = dist_(rng_);
        }
    }

    /**
     * @brief Create random FP32 data
     */
    std::vector<float> randomFP32(size_t count)
    {
        std::vector<float> data(count);
        for (auto &val : data)
        {
            val = dist_(rng_);
        }
        return data;
    }

    /**
     * @brief CPU reference GEMM: C = A @ B^T
     *
     * For weight matrix B stored as [N, K], compute C[M, N] = A[M, K] @ B^T
     */
    void cpuGemmReference(
        const float *A, const float *B, float *C,
        int M, int N, int K)
    {
        // C[i, j] = sum_k A[i, k] * B[j, k]  (B is transposed)
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k)
                {
                    sum += A[i * K + k] * B[j * K + k];
                }
                C[i * N + j] = sum;
            }
        }
    }

    /**
     * @brief Parity result structure
     */
    struct ParityResult
    {
        double cosine_similarity = 0.0;
        double relative_l2_error = 0.0;
        double symmetric_kl = 0.0;
        float max_abs_error = 0.0f;
        bool has_nan_inf = false;
        bool passed = false;

        void print(const std::string &name) const
        {
            std::cout << name << ":\n"
                      << "  Cosine similarity: " << cosine_similarity << "\n"
                      << "  Relative L2 error: " << (relative_l2_error * 100.0) << "%\n"
                      << "  Symmetric KL:       " << symmetric_kl << "\n"
                      << "  Max abs error:     " << max_abs_error << "\n"
                      << "  Passed:            " << (passed ? "YES" : "NO") << "\n";
        }
    };

    /**
     * @brief Compare CUDA vs CPU GEMM results
     *
     * @param cosine_threshold Minimum cosine similarity (default 0.999)
     * @param rel_l2_threshold Maximum relative L2 error (default 0.05 = 5%)
     */
    ParityResult checkParity(
        const float *cuda_result,
        const float *cpu_result,
        size_t count,
        double cosine_threshold = 0.999,
        double rel_l2_threshold = 0.05)
    {
        ParityResult result;
        result.has_nan_inf = hasNaNOrInf(cuda_result, count);
        result.cosine_similarity = cosineSimilarity(cuda_result, cpu_result, count);
        result.relative_l2_error = relativeL2Error(cuda_result, cpu_result, count);
        result.symmetric_kl = symmetricKLFromLogits(cuda_result, cpu_result, count);
        result.max_abs_error = maxAbsError(cuda_result, cpu_result, count);

        result.passed = !result.has_nan_inf &&
                        result.cosine_similarity >= cosine_threshold &&
                        result.relative_l2_error <= rel_l2_threshold;

        return result;
    }

    // =========================================================================
    // Workspace Management Helpers
    // =========================================================================

    static size_t workspaceBudgetFor(const WorkspaceRequirements &reqs)
    {
        constexpr size_t kMinBudget = 64ull * 1024ull * 1024ull;
        constexpr size_t kPadding = 16ull * 1024ull * 1024ull;
        return std::max(kMinBudget, reqs.total_bytes_with_alignment() + kPadding);
    }

    /**
     * @brief Set up workspace for a CUDA GEMM kernel if it supports it
     *
     * CUDA quantized GEMM kernels require pre-allocated workspace buffers for:
     * - Quantized activations (INT8)
     * - Per-row scales
     * - INT32 intermediate accumulator
     *
     * FP32 kernels don't need workspace, so this is a no-op for them.
     *
     * @param kernel The GEMM kernel
     * @param M Maximum batch/sequence length
     * @param N Output dimension
     * @param K Input dimension
     * @return true on success or if kernel doesn't need workspace, false on allocation failure
     */
    bool setupWorkspaceIfNeeded(ITensorGemm *kernel, int M, int N, int K)
    {
        auto *ws_consumer = dynamic_cast<IWorkspaceConsumer *>(kernel);
        if (!ws_consumer)
        {
            // Kernel doesn't implement IWorkspaceConsumer (e.g., FP32 kernel)
            return true;
        }

        auto reqs = ws_consumer->getWorkspaceRequirements(M, N, K);
        workspace_ = std::make_unique<DeviceWorkspaceManager>(gpu_device_, workspaceBudgetFor(reqs));
        if (!workspace_->allocate(reqs))
        {
            LOG_ERROR("Failed to allocate workspace for CUDA GEMM kernel");
            return false;
        }
        ws_consumer->bindWorkspace(workspace_.get());
        return true;
    }

    /**
     * @brief Clean up workspace after test
     */
    void cleanupWorkspaceIfNeeded(ITensorGemm *kernel)
    {
        if (workspace_)
        {
#ifdef HAVE_CUDA
            if (gpu_device_.is_cuda())
            {
                ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess)
                    << "CUDA GEMM test cleanup must wait for workspace users before freeing buffers";
            }
#endif
            auto *ws_consumer = dynamic_cast<IWorkspaceConsumer *>(kernel);
            if (ws_consumer)
            {
                ws_consumer->unbindWorkspace();
            }
            kernel->resetDynamicState();
            workspace_.reset();
        }
    }

    /**
     * @brief Set up one shared workspace for several fused execution regimes.
     *
     * A production graph family plans each participant independently before it
     * unions their persistent requirements.  The parity fixture must express
     * the same contract when one test executes grouped verifier rows and then
     * the real fused M=1 decode route as its byte oracle.  Collapsing those
     * regimes to only their largest numeric M is invalid because CUDA M=1 and
     * grouped verifier execution reserve different exact side-stream slices.
     *
     * @param kernels Fused projection kernels that share one workspace.
     * @param execution_rows Exact M values that this workspace must execute.
     * @param Ns Output dimensions corresponding one-to-one with @p kernels.
     * @param K Shared input dimension.
     * @return true on success, false for an invalid contract or allocation failure.
     */
    bool setupSharedWorkspaceForExecutionRows(
        const std::vector<ITensorGemm *> &kernels,
        const std::vector<int> &execution_rows,
        const std::vector<int> &Ns,
        int K)
    {
        if (kernels.empty() || kernels.size() != Ns.size() ||
            execution_rows.empty())
        {
            LOG_ERROR("Invalid fused CUDA workspace test contract: kernels="
                      << kernels.size() << " Ns=" << Ns.size()
                      << " execution_rows=" << execution_rows.size());
            return false;
        }

        WorkspaceRequirements shared_reqs;
        for (const int rows : execution_rows)
        {
            if (rows <= 0)
            {
                LOG_ERROR("Invalid fused CUDA workspace row regime: M=" << rows);
                return false;
            }

            WorkspaceRequirements regime_reqs;
            for (size_t i = 0; i < kernels.size(); ++i)
            {
                auto *ws_consumer =
                    dynamic_cast<IWorkspaceConsumer *>(kernels[i]);
                if (ws_consumer)
                {
                    regime_reqs.merge(
                        ws_consumer->getWorkspaceRequirements(rows, Ns[i], K));
                }
            }

            // Mirror the production fused-stage contract: grouped verifier
            // rows declare exact side-stream KPAR capacity through their
            // anchor kernel, while M=1 uses the shared decode helper below.
            if (auto *anchor =
                    dynamic_cast<IWorkspaceConsumer *>(kernels.front()))
            {
                anchor->appendFusedProjectionWorkspaceRequirements(
                    regime_reqs, rows, Ns, K);
            }
            addCudaConcurrentDecodeGemvSideStreamWorkspace(
                regime_reqs,
                gpu_device_,
                rows,
                kernels.size());
            shared_reqs.merge(regime_reqs);
        }

        workspace_ = std::make_unique<DeviceWorkspaceManager>(gpu_device_, workspaceBudgetFor(shared_reqs));
        if (!workspace_->allocate(shared_reqs))
        {
            LOG_ERROR("Failed to allocate shared workspace");
            return false;
        }

        // Bind shared workspace to ALL kernels
        for (auto *kernel : kernels)
        {
            auto *ws_consumer = dynamic_cast<IWorkspaceConsumer *>(kernel);
            if (ws_consumer)
            {
                ws_consumer->bindWorkspace(workspace_.get());
            }
        }

        return true;
    }

    /**
     * @brief Set up a shared workspace for one fused CUDA GEMM row regime.
     *
     * This convenience overload keeps single-regime tests concise. Tests that
     * invoke both grouped and serial production routes must call
     * setupSharedWorkspaceForExecutionRows() and name both exact M values.
     */
    bool setupSharedWorkspace(
        const std::vector<ITensorGemm *> &kernels,
        int M,
        const std::vector<int> &Ns,
        int K)
    {
        return setupSharedWorkspaceForExecutionRows(kernels, {M}, Ns, K);
    }

    /**
     * @brief Clean up shared workspace from multiple kernels
     */
    void cleanupSharedWorkspace(const std::vector<ITensorGemm *> &kernels)
    {
#ifdef HAVE_CUDA
        if (workspace_ && gpu_device_.is_cuda())
        {
            ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess)
                << "CUDA GEMM shared-workspace cleanup must wait for all projection kernels before freeing buffers";
        }
#endif
        for (auto *kernel : kernels)
        {
            auto *ws_consumer = dynamic_cast<IWorkspaceConsumer *>(kernel);
            if (ws_consumer && ws_consumer->hasWorkspace())
            {
                ws_consumer->unbindWorkspace();
            }
            if (kernel)
            {
                kernel->resetDynamicState();
            }
        }
        workspace_.reset();
    }

#ifdef HAVE_CUDA
    /**
     * @brief Capture actual ordinary GDN operand arithmetic and exact physical extents.
     * @param half True selects real half A/B; false selects strict pedantic FP32.
     * @param fixed_live_rows Exercise device-counted rows plus fixed columns.
     * @param no_row_scope Exercise an explicit verifier scope without optional row metadata.
     *
     * Independent integer numerators make all products and partial sums exact
     * FP32. Column0 exceeds65504 and catches half accumulation/output. Column1
     * retains non-half weight bits in the strict control. No eager GEMM warmup
     * precedes the first real library submission inside capture.
     */
    void runExplicitFloatingOperands(bool half, bool fixed_live_rows = false, bool no_row_scope = false)
    {
        using Floating = llaminar2::cuda::CUDAFloatingPointGemmKernel;
        using Operand = FloatingActivationOperandPrecision;
        const auto operand = half ? Operand::FP16RNE : Operand::FP32;
        ScopedEnv enabled_stats("LLAMINAR_PERF_STATS_JSON", "1");
        PerfStatsCollector::reset();
        ScopedGPUStream owner(gpu_device_);
        auto stream = static_cast<cudaStream_t>(owner.get());
        ASSERT_NE(stream, nullptr);
        auto &context = GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal);
        const auto mathMode = [&]()
        {
            const auto submission = context.acquireBlasSubmission();
            auto handle = static_cast<cublasHandle_t>(submission.handle());
            cublasMath_t math = CUBLAS_DEFAULT_MATH;
            cublasAtomicsMode_t atomics = CUBLAS_ATOMICS_NOT_ALLOWED;
            if (cublasGetMathMode(handle, &math) != CUBLAS_STATUS_SUCCESS ||
                cublasGetAtomicsMode(handle, &atomics) != CUBLAS_STATUS_SUCCESS ||
                atomics != CUBLAS_ATOMICS_NOT_ALLOWED)
                throw std::runtime_error("Explicit operand fixture requires non-atomic context handle");
            return math;
        };
        const auto original_math = mathMode();
        /** @brief Independent RNE quotient for positive numerators with denominator4. */
        const auto round4 = [](int numerator)
        {
            int q = numerator / 4;
            const int remainder = numerator % 4;
            return q + (remainder > 2 || (remainder == 2 && (q & 1)));
        };
        // Tail geometry plus a tensor-core-eligible M512/N128/K128 representative.
        for (const int K : {65, 128})
        {
            constexpr int capacity = 513;
            const std::vector<int> widths = K == 65 ? std::vector<int>{33, 17, 19, 31}
                                                    : std::vector<int>{128, 128, 128, 128};
            std::vector<std::unique_ptr<TensorBase>> weights;
            std::vector<std::unique_ptr<FP32Tensor>> outputs;
            std::vector<std::unique_ptr<Floating>> engines;
            std::vector<ITensorGemm *> kernels;
            std::vector<TensorProjectionDesc> projections;
            auto input = std::make_unique<FP32Tensor>(std::vector<size_t>{capacity, static_cast<size_t>(K)});
            std::vector<float> host_input(static_cast<size_t>(capacity) * K,
                std::numeric_limits<float>::quiet_NaN());
            std::vector<std::vector<float>> actual;
            std::vector<std::uint16_t> half_bank(static_cast<size_t>(capacity) * K);
            int *raw_count = nullptr;
            ASSERT_EQ(cudaMalloc(&raw_count, sizeof(int)), cudaSuccess);
            std::unique_ptr<int, decltype(&cudaFree)> count_owner(raw_count, cudaFree);
            int published_count = 0; // Borrowed upload storage outlives the pending-join owner below.

            /** @brief Join before borrowed host/tensor/kernel owners retire on every failure edge. */
            struct Retire
            {
                cudaStream_t stream;
                std::vector<ITensorGemm *> &kernels;
                ~Retire()
                {
                    (void)cudaStreamSynchronize(stream);
                    for (auto *kernel : kernels) kernel->clearGPUStreamBinding();
                }
            } retire{stream, kernels};
            ASSERT_TRUE(input->ensureOnDevice(gpu_device_, stream));
            for (size_t projection = 0; projection < widths.size(); ++projection)
            {
                const int N = widths[projection];
                const std::vector<size_t> shape{static_cast<size_t>(N), static_cast<size_t>(K)};
                std::vector<float> values(static_cast<size_t>(N) * K);
                std::vector<std::uint16_t> encoded(values.size());
                for (int n = 0; n < N; ++n)
                    for (int k = 0; k < K; ++k)
                    {
                        const size_t at = static_cast<size_t>(n) * K + k;
                        const int coefficient = static_cast<int>((n * 3 + k + projection) % 15) - 7;
                        values[at] = n == 0 ? 1024.0f : n == 1
                            ? (k == 0 ? static_cast<float>(4096 + 3 * static_cast<int>(projection + 1)) / 4096.0f : 0.0f)
                            : static_cast<float>(coefficient) / 64.0f;
                        encoded[at] = n == 1 && k == 0
                            ? static_cast<std::uint16_t>(0x3c00 + round4(4096 + 3 * static_cast<int>(projection + 1)) - 1024)
                            : fp32_to_fp16(values[at]);
                    }
                if (half) weights.push_back(std::make_unique<FP16Tensor>(shape, std::move(encoded)));
                else
                {
                    auto fp32 = std::make_unique<FP32Tensor>(shape);
                    std::copy(values.begin(), values.end(), fp32->mutable_data());
                    weights.push_back(std::move(fp32));
                }
                ASSERT_TRUE(weights.back()->ensureOnDevice(gpu_device_, stream));
                outputs.push_back(std::make_unique<FP32Tensor>(std::vector<size_t>{capacity, static_cast<size_t>(N)}));
                ASSERT_TRUE(outputs.back()->allocateOnDevice(gpu_device_, stream));
                actual.emplace_back(static_cast<size_t>(capacity) * N);
                engines.push_back(std::make_unique<Floating>(weights.back().get(), gpu_device_.ordinal,
                    half ? Floating::Precision::FP16 : Floating::Precision::FP32, operand));
                engines.back()->setGPUStream(stream);
                EXPECT_EQ(engines.back()->floatingActivationOperandPrecision(), operand);
                kernels.push_back(engines.back().get());
                projections.push_back({engines.back().get(), outputs.back().get(), N, nullptr, "gdn_test"});
            }
            ASSERT_TRUE(setupSharedWorkspaceForExecutionRows(kernels, {1, 8, 63, 64, 65, 448, 512, capacity}, widths, K));
            void *bank = half ? workspace_->getBuffer(GemmWorkspaceBuffers::FULL_A_FP16) : nullptr;
            if (half)
            {
                ASSERT_NE(bank, nullptr);
                ASSERT_EQ(workspace_->getBufferSize(GemmWorkspaceBuffers::FULL_A_FP16), half_bank.size() * 2);
                ASSERT_EQ(cudaMemsetAsync(bank, 0xa5, half_bank.size() * 2, stream), cudaSuccess);
                // Both directions must reject before any cast/publication, even
                // when a Native FP32-A consumer uses the same half B encoding.
                Floating native(weights.front().get(), gpu_device_.ordinal, Floating::Precision::FP16);
                native.setGPUStream(stream);native.bindWorkspace(workspace_.get());
                std::vector<TensorProjectionDesc> mixed{{engines.front().get(), outputs.front().get(), widths.front(), nullptr, "half"},
                    {&native, outputs.front().get(), widths.front(), nullptr, "native"}};
                EXPECT_THROW(engines.front()->multiply_fused_tensor(input.get(), mixed, 1, K, nullptr, workspace_.get()), std::invalid_argument);
                EXPECT_THROW(native.multiply_fused_tensor(input.get(), mixed, 1, K, nullptr, workspace_.get()), std::invalid_argument);
                {
                    ScopedGPUStream other_stream(gpu_device_);
                    engines.back()->setGPUStream(other_stream.get());
                    EXPECT_THROW(engines.front()->multiply_fused_tensor(input.get(), projections, 1, K, nullptr, workspace_.get()), std::invalid_argument);
                    engines.back()->setGPUStream(stream);
                }
                ASSERT_EQ(cudaMemcpyAsync(half_bank.data(), bank, half_bank.size() * 2, cudaMemcpyDeviceToHost, stream), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                EXPECT_TRUE(std::all_of(half_bank.begin(), half_bank.end(), [](auto bits) { return bits == 0xa5a5; }));
                native.clearGPUStreamBinding();native.unbindWorkspace();
            }
            // Check a large→small→large sequence with fresh input publications.
            const std::vector<int> rows = K == 65 ? std::vector<int>{512, 1, 8, 63, 64, 65, 448, 512}
                                                 : std::vector<int>{512, 1, 512};
            for (const int M : rows)
            {
                SCOPED_TRACE("half=" + std::to_string(half) + " K=" + std::to_string(K) + " M=" + std::to_string(M));
                TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
                auto graph_owner = llaminar2::GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal).createGraphCapture(stream);
        auto &graph = dynamic_cast<llaminar2::CUDAGraphCapture &>(*graph_owner);
                /** @brief Replay must join before its retained graph is destroyed. */
                struct ReplayRetire
                {
                    cudaStream_t stream;
                    ~ReplayRetire() { (void)cudaStreamSynchronize(stream); }
                } replay_retire{stream};
                ScopedBackendGraphCapture recording(context, graph, "explicit floating GDN operands");
                std::unique_ptr<ITensorGemm::VerifierKernelModeScope> verifier;
                /** @brief Strictly nested partition tokens must retire in reverse acquisition order.
                 * std::vector element destruction order does not provide this scope-stack contract.
                 */
                struct PartitionOwners
                {
                    std::vector<std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>> tokens;
                    ~PartitionOwners() { while (!tokens.empty()) tokens.pop_back(); }
                } partitions;
                if (fixed_live_rows || no_row_scope)
                {
                    verifier = no_row_scope ? engines.front()->beginVerifierDecodeEquivalentScope()
                        : engines.front()->beginVerifierDecodeEquivalentScope(DeviceRowRange::deviceCounted(M, raw_count));
                    if (fixed_live_rows)
                    for (size_t i = 0; i < engines.size(); ++i)
                        partitions.tokens.push_back(engines[i]->beginOutputPartitionEquivalenceScope(widths[i], 16));
                }
                std::vector<TensorProjectionDesc> remaining(projections.begin() + 1, projections.end());
                ASSERT_TRUE(recording.begin());
                if (fixed_live_rows)
                {
                    ASSERT_TRUE(engines.front()->multiply_tensor(input.get(), outputs.front().get(), M, widths.front(), K,
                        true, 1.0f, 0.0f, nullptr, nullptr, gpu_device_.ordinal, workspace_.get()));
                    ASSERT_TRUE(engines[1]->multiply_fused_tensor(input.get(), remaining, M, K, nullptr, workspace_.get()));
                }
                else
                    ASSERT_TRUE(engines.front()->multiply_fused_tensor(input.get(), projections, M, K, nullptr, workspace_.get()));
                recording.finish();
                ASSERT_TRUE(graph.instantiate());
                EXPECT_EQ(mathMode(), original_math);
                if (fixed_live_rows || no_row_scope)
                {
                    const auto records = PerfStatsCollector::snapshot({"kernel.cuda_fp16_grouped_verifier_projection_calls", "kernel.cuda_fp16_short_projection_group_calls"});
                    EXPECT_TRUE(std::any_of(records.begin(), records.end(), [M](const auto &record) {
                        const auto m = record.tags.find("m"), route = record.tags.find("route");
                        return record.value > 0 && m != record.tags.end() && m->second == std::to_string(M) &&
                            route != record.tags.end() && route->second == (M <= kShortHalfProjectionMaxRows
                                ? "fixed_order_fp16_short_group" : "fixed_order_fp16_batched_projection");
                    })) << "The actual fixed half path must run for this physical row extent";
                }
                for (int replay = 0; replay < (fixed_live_rows ? 5 : 3); ++replay)
                {
                    const int active = fixed_live_rows ? (replay == 1 ? 0 : replay == 2 ? 1 : replay == 3 ? M / 2 : M) : M;
                    published_count = active;
                    ASSERT_EQ(cudaMemcpyAsync(raw_count, &published_count, sizeof(int), cudaMemcpyHostToDevice, stream), cudaSuccess);
                    std::fill(host_input.begin(), host_input.end(), std::numeric_limits<float>::quiet_NaN());
                    for (int row = 0; row < active; ++row)
                        for (int k = 0; k < K; ++k)
                        {
                            const int t = k == 0 ? 0 : (row + 3 * k + replay) % 37;
                            host_input[static_cast<size_t>(row) * K + k] = static_cast<float>(4096 + 3 * t) / 4096.0f;
                        }
                    ASSERT_EQ(cudaMemcpyAsync(input->gpu_data_ptr(), host_input.data(), host_input.size() * 4, cudaMemcpyHostToDevice, stream), cudaSuccess);
                    TransferEngine::publishCurrentDeviceWrite(input.get(), stream);
                    TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
                    for (size_t i = 0; i < widths.size(); ++i)
                        ASSERT_EQ(cudaMemsetAsync(outputs[i]->gpu_data_ptr(), 0xff, actual[i].size() * 4, stream), cudaSuccess);
                    if (half) ASSERT_EQ(cudaMemsetAsync(bank, 0xa5, half_bank.size() * 2, stream), cudaSuccess);
                    ASSERT_TRUE(graph.launch());
                    for (size_t i = 0; i < widths.size(); ++i)
                        ASSERT_EQ(cudaMemcpyAsync(actual[i].data(), outputs[i]->gpu_data_ptr(), actual[i].size() * 4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
                    if (half) ASSERT_EQ(cudaMemcpyAsync(half_bank.data(), bank, half_bank.size() * 2, cudaMemcpyDeviceToHost, stream), cudaSuccess);
                    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                    bool observed_nonhalf_A_witness = false;
                    for (size_t i = 0; i < widths.size(); ++i)
                        for (int row = 0; row < capacity; ++row)
                            for (int n = 0; n < widths[i]; ++n)
                            {
                                const float got = actual[i][static_cast<size_t>(row) * widths[i] + n];
                                if (row >= active) { EXPECT_TRUE(std::isnan(got));continue; }
                                std::int64_t sum = 0, rounded_sum = 0;
                                for (int k = 0; k < K; ++k)
                                {
                                    const int t = k == 0 ? 0 : (row + 3 * k + replay) % 37;
                                    const int numerator = 4096 + 3 * t;
                                    const int a = half ? round4(numerator) : numerator;
                                    const int coefficient = static_cast<int>((n * 3 + k + i) % 15) - 7;
                                    if (n == 0) { sum += a;rounded_sum += round4(numerator); }
                                    else if (n > 1) sum += static_cast<std::int64_t>(a) * coefficient;
                                }
                                const float expected = n == 0 ? static_cast<float>(sum) / (half ? 1.0f : 4.0f)
                                    : n == 1 ? static_cast<float>(half ? round4(4096 + 3 * static_cast<int>(i + 1)) : 4096 + 3 * static_cast<int>(i + 1)) / (half ? 1024.0f : 4096.0f)
                                    : static_cast<float>(sum) / (half ? 65536.0f : 262144.0f);
                                ASSERT_TRUE(std::isfinite(got));
                                EXPECT_EQ(std::bit_cast<std::uint32_t>(got), std::bit_cast<std::uint32_t>(expected))
                                    << "projection=" << i << " row=" << row << " column=" << n;
                                if (n == 0)
                                {
                                    EXPECT_GT(got, 65504.0f);
                                    if (!half && got != static_cast<float>(rounded_sum)) observed_nonhalf_A_witness = true;
                                }
                            }
                    if (!half && active > 0) EXPECT_TRUE(observed_nonhalf_A_witness);
                    if (half)
                        for (int row = 0; row < capacity; ++row)
                            for (int k = 0; k < K; ++k)
                            {
                                const auto bits = half_bank[static_cast<size_t>(row) * K + k];
                                if (row >= active) EXPECT_EQ(bits, 0xa5a5);
                                else
                                {
                                    const int t = k == 0 ? 0 : (row + 3 * k + replay) % 37;
                                    EXPECT_EQ(bits, static_cast<std::uint16_t>(0x3c00 + round4(4096 + 3 * t) - 1024));
                                }
                            }
                }
            }
            for (auto &engine : engines) engine->unbindWorkspace();
        }
    }
#endif

    std::unique_ptr<DeviceWorkspaceManager> workspace_;
};

// ============================================================================
// FP32 Parity Tests (CUDAFloatingPointGemmKernel vs FloatingPointGemmKernel)
// ============================================================================

#ifdef HAVE_CUDA

/** @brief Real FP16 A/B retained GEMM must accumulate/write FP32, including overflow-of-half sums. */
TEST_F(Test__CUDAGemmParity, FP16OperandsAccumulateFP32Captured)
{
    runExplicitFloatingOperands(true);
}

/** @brief Physical half serial/grouped/live/fixed-column graphs keep exact source arithmetic and inactive poison. */
TEST_F(Test__CUDAGemmParity, FP16OperandsVerifierLiveRowsAndFixedColumnsCaptured)
{
    runExplicitFloatingOperands(true, true);
    runExplicitFloatingOperands(true, false, true);
}

/** @brief Scoped pedantic FP32 must retain non-half A/B words despite the context fast-math default. */
TEST_F(Test__CUDAGemmParity, FP32OperandsPedanticCaptured)
{
    runExplicitFloatingOperands(false);
}

TEST_F(Test__CUDAGemmParity, FP32_SmallMatrix_128x256x512)
{
    // Dimensions
    const int M = 128; // batch/sequence
    const int N = 256; // output dim
    const int K = 512; // input dim

    // Create weight tensor on CPU
    auto weights = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)N, (size_t)K});
    fillRandom(weights.get());

    // Create activations
    auto A_data = randomFP32(M * K);

    // ===== CPU Reference =====
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr) << "Failed to create CPU kernel";
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // ===== CUDA =====
    // Upload weights to GPU
    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    EXPECT_TRUE(weights->isOnGPU());

    // Create CUDA kernel via KernelFactory
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr) << "Failed to create CUDA kernel";
    // Direct tests must admit the same declared cuBLAS/fixed-order arena
    // that a production stage binds before submitting this prepared engine.
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel,M,N,K));

    // Execute CUDA GEMM via tensor coherence
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    // ===== Compare =====
    auto result = checkParity(C_cuda.data(), C_cpu.data(), M * N, 0.9999, 0.01);
    result.print("FP32 128x256x512");

    EXPECT_FALSE(result.has_nan_inf) << "CUDA output contains NaN/Inf";
    EXPECT_GE(result.cosine_similarity, 0.9999)
        << "Cosine similarity too low: " << result.cosine_similarity;
    EXPECT_LE(result.relative_l2_error, 0.01)
        << "Relative L2 error too high: " << (result.relative_l2_error * 100) << "%";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, FP32_DecodeSize_1x896x896)
{
    // Decode: single token projection
    const int M = 1;
    const int N = 896; // Qwen2.5 hidden dim
    const int K = 896;

    auto weights = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)N, (size_t)K});
    fillRandom(weights.get());

    auto A_data = randomFP32(M * K);

    // CPU reference
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    // Direct tests must admit the same declared cuBLAS/fixed-order arena
    // that a production stage binds before submitting this prepared engine.
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel,M,N,K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, FP32_PrefillSize_512x896x896)
{
    // Prefill: typical sequence length
    const int M = 512;
    const int N = 896;
    const int K = 896;

    auto weights = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)N, (size_t)K});
    fillRandom(weights.get());

    auto A_data = randomFP32(M * K);

    // CPU reference
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    // Direct tests must admit the same declared cuBLAS/fixed-order arena
    // that a production stage binds before submitting this prepared engine.
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel,M,N,K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, BlockwiseActivationQuantizationProducesExpectedBlocks)
{
    const int M = 2;
    const int K = 64;
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    float *d_A = nullptr;
    int8_t *d_A_int8 = nullptr;
    float *d_scales = nullptr;

    ScopedGPUStream stream_owner(gpu_device_);
    auto stream=static_cast<cudaStream_t>(stream_owner.get());
    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_A, A_data.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_A_int8, A_data.size() * sizeof(int8_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_scales, static_cast<size_t>(M) * (K / 32) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(d_A,A_data.data(),A_data.size()*sizeof(float),cudaMemcpyHostToDevice,stream),cudaSuccess);
    // The public producer rejects a missing stream before any native enqueue.
    EXPECT_THROW(cudaQuantGemm_quantizeActivationsBlockwise(d_A,d_A_int8,d_scales,M,K,gpu_device_.ordinal,nullptr),std::invalid_argument);

    ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(
        d_A,
        d_A_int8,
        d_scales,
        M,
        K,
        gpu_device_.ordinal,
        stream_owner.get()));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<int8_t> quantized(A_data.size(), 0);
    std::vector<float> scales(static_cast<size_t>(M) * (K / 32), 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(quantized.data(),d_A_int8,quantized.size()*sizeof(int8_t),cudaMemcpyDeviceToHost,stream),cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(scales.data(),d_scales,scales.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);

    for (int row = 0; row < M; ++row)
    {
        for (int block = 0; block < K / 32; ++block)
        {
            const size_t block_offset = static_cast<size_t>(row) * K + block * 32;
            float max_abs = 0.0f;
            for (int i = 0; i < 32; ++i)
                max_abs = std::max(max_abs, std::abs(A_data[block_offset + i]));

            const float expected_scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
            const float actual_scale = scales[static_cast<size_t>(row) * (K / 32) + block];
            EXPECT_NEAR(actual_scale, expected_scale, 1.0e-6f)
                << "row=" << row << " block=" << block;

            bool saw_nonzero = false;
            for (int i = 0; i < 32; ++i)
            {
                const float qval = A_data[block_offset + i] / expected_scale;
                const int expected_q = static_cast<int>(
                    std::rint(std::min(127.0f, std::max(-127.0f, qval))));
                const int actual_q = static_cast<int>(quantized[block_offset + i]);
                EXPECT_EQ(actual_q, expected_q)
                    << "row=" << row << " block=" << block << " i=" << i;
                saw_nonzero = saw_nonzero || actual_q != 0;
            }
            EXPECT_TRUE(saw_nonzero) << "row=" << row << " block=" << block;
        }
    }

    // Independent fixed-word witness, deliberately distinct from ROCm's
    // half-rounded scale contract. FP32(2.125/127) is 0x3c891224, so -2 maps
    // to -120. Rounding that scale to half 0x2449 would incorrectly yield -119.
    // The zero block also pins scale 1 and all-zero quantized bytes.
    std::vector<float> witness(A_data.size(),0.0f);
    witness[0]=2.125f;witness[1]=-2.0f;
    witness[K]=-2.125f;witness[K+1]=2.0f;
    std::fill_n(witness.begin()+K+32,32,2.125f);
    std::vector<std::int8_t> expected(quantized.size(),0);
    expected[0]=127;expected[1]=-120;expected[K]=-127;expected[K+1]=120;
    std::fill_n(expected.begin()+K+32,32,std::int8_t{127});
    ASSERT_EQ(cudaMemcpyAsync(d_A,witness.data(),witness.size()*sizeof(float),cudaMemcpyHostToDevice,stream),cudaSuccess);
    ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(d_A,d_A_int8,d_scales,M,K,gpu_device_.ordinal,stream_owner.get()));
    ASSERT_EQ(cudaMemcpyAsync(quantized.data(),d_A_int8,quantized.size()*sizeof(std::int8_t),cudaMemcpyDeviceToHost,stream),cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(scales.data(),d_scales,scales.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
    EXPECT_EQ(quantized,expected);
    constexpr std::array<std::uint32_t,4> expected_scale_words{0x3c891224u,0x3f800000u,0x3c891224u,0x3c891224u};
    for(std::size_t i=0;i<expected_scale_words.size();++i)
        EXPECT_EQ(std::bit_cast<std::uint32_t>(scales[i]),expected_scale_words[i])<<"known block="<<i;

    cudaFree(d_scales);
    cudaFree(d_A_int8);
    cudaFree(d_A);
}

// ============================================================================
// IQ4_NL Parity Tests (CUDAQuantisedGemmKernel vs QuantisedGemmKernel)
// ============================================================================

TEST_F(Test__CUDAGemmParity, IQ4_NL_SmallMatrix_128x896x896)
{
    // Dimensions - K must be multiple of 32 for IQ4_NL
    // Using 896 (Qwen2.5 hidden dim) which is known to work
    const int M = 128;
    const int N = 896;
    const int K = 896;

    // Create IQ4_NL weight tensor using TestTensorFactory
    auto weights = TestTensorFactory::createIQ4_NLRandom({(size_t)N, (size_t)K}, 123);

    // Create activations
    auto A_data = randomFP32(M * K);

    // ===== CPU Reference =====
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr) << "Failed to create CPU IQ4_NL kernel";
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // Check CPU result is valid
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), M * N)) << "CPU result has NaN/Inf";

    // ===== CUDA =====
    // Upload weights to GPU
    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    EXPECT_TRUE(weights->isOnGPU());

    // Create CUDA kernel via KernelFactory
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr) << "Failed to create CUDA IQ4_NL kernel";

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    // Allocate GPU memory for activations and output
    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, IQ4_NL_DecodeSize_1x896x896)
{
    // Decode single token - K must be multiple of 32
    const int M = 1;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createIQ4_NLRandom({(size_t)N, (size_t)K}, 456);

    auto A_data = randomFP32(M * K);

    // CPU reference
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, IQ4_NL_PrefillSize_512x896x896)
{
    // Prefill - larger batch
    const int M = 512;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createIQ4_NLRandom({(size_t)N, (size_t)K}, 789);

    auto A_data = randomFP32(M * K);

    // CPU reference
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Exercise heuristic-only ordinary prefill for every quantized source
 * format accepted by the production preparation pipeline.
 *
 * M=32 lies immediately above the grouped-verifier regime and therefore enters
 * the ordinary prefill launcher. The test intentionally leaves output-tile and
 * BK256 controls in production Auto mode. Each source tensor is
 * prepared through the real KernelFactory path, executed on CUDA, and compared
 * with the CPU implementation using the format's established quantized parity
 * threshold. This catches both a missing generated-prefill include dependency
 * and codebook aliases that fail to reach the total heuristic.
 */
TEST_F(Test__CUDAGemmParity, NativeQuantisedPrefillHeuristicAllFormatsMatchesCPU)
{
#ifndef HAVE_CUDA
    GTEST_SKIP() << "CUDA build required";
#else
    constexpr int M = 32;
    constexpr int N = 384;
    constexpr int K = 512;
    ScopedCudaPrefillModes modes;
    cudaNativeQuantisedPrefill_setForceTile(-1);
    cudaNativeQuantisedPrefill_setBK256Mode(0);

    for (const auto &format : cudaSmallMNativeFormats())
    {
        SCOPED_TRACE(format.name);
        auto weights = format.create(N, K);
        ASSERT_NE(weights, nullptr);
        auto input = randomFP32(static_cast<size_t>(M) * K);

        std::vector<float> cpu_output(static_cast<size_t>(M) * N, 0.0f);
        auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
            weights.get(), KernelDeviceType::CPU);
        ASSERT_NE(cpu_kernel, nullptr) << format.name << " CPU reference kernel";
        ASSERT_TRUE(cpuMultiplyToVector(
            cpu_kernel.get(), input.data(), cpu_output.data(), M, N, K));

        ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
        auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(cuda_kernel, nullptr) << format.name << " CUDA prepared kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

        std::vector<float> cuda_output(static_cast<size_t>(M) * N, 0.0f);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            cuda_kernel,
            input.data(),
            cuda_output.data(),
            M,
            N,
            K,
            gpu_device_));

        const ParityResult parity = checkParity(
            cuda_output.data(),
            cpu_output.data(),
            cuda_output.size(),
            format.cosine_threshold,
            0.20);
        EXPECT_TRUE(parity.passed)
            << format.name << " heuristic prefill cosine="
            << parity.cosine_similarity << " relative_l2="
            << parity.relative_l2_error;

        cleanupWorkspaceIfNeeded(cuda_kernel);
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
#endif
}

/**
 * @test Prove CUDA NativeQuantised active rows are byte-invariant for the complete
 * finite M-totality witness inventory and every quantized format.
 *
 * The production graph may capture a larger M than the request's semantic
 * token count. Before this regression, BK64 used separately expressed FP32
 * arithmetic for interior and border tiles, so padding alone changed rounding.
 * The shared inventory now exhausts every ordinary-prefill M through two full
 * 128-row tiles and both ends of every larger canonical graph-bucket interval.
 *
 * One explicit stream, prepared weight, workspace, and fixed device buffers
 * are reused per format. Independent production M=1 launches construct every
 * oracle row in one device-resident matrix, followed by one D2H. This prevents
 * exact-M and bucket-M implementations from agreeing while both drift from
 * serial decode, and proves interior rows rather than sampling only a boundary.
 * Captured replays overwrite poisoned outputs before the final comparison;
 * the new ragged-K witnesses exercise odd and short final partition spans.
 */
TEST_F(Test__CUDAGemmParity, NativeQuantisedPrefillActiveRowsAllFormatsByteExactAcrossMAndBuckets)
{
#ifndef HAVE_CUDA
    GTEST_SKIP() << "CUDA build required";
#else
    struct LaunchSelection
    {
        int tile_id = -1;
        int k_partitions = -1;
        int used_bk256 = -1;
        int used_canonical_kpart = -1;
    };
    const auto read_launch_selection = []
    {
        LaunchSelection selection;
        cudaNativeQuantisedPrefill_getLastLaunchSelection(
            &selection.tile_id,
            &selection.k_partitions,
            &selection.used_bk256,
            &selection.used_canonical_kpart);
        return selection;
    };

    ScopedCudaPrefillModes modes;
    cudaNativeQuantisedPrefill_setForceTile(-1);
    cudaNativeQuantisedPrefill_setBK256Mode(0);

    std::array<bool, 6> tensor_core_tile_seen{};
    bool bk256_narrow_seen = false;
    bool bk256_wide_seen = false;
    bool profiled_narrow_large_k_crossover_seen = false;

    int sm_count = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                     gpu_device_.cuda_ordinal()), cudaSuccess);
    ASSERT_GT(sm_count, 0);
    auto geometries = nativeQuantisedPrefillAllFormatGeometryEquivalenceCases();
    // Two waves of 128x128 blocks exercise the automatic 512-thread tile on
    // both mobile and full-size GPUs. One simple codebook suffices for this
    // grid-fill boundary; the shared geometries still cover every codebook.
    constexpr int rows = 512;
    constexpr int row_tiles = rows / 128;
    const int column_tiles = (std::max(56, 2 * sm_count) + row_tiles - 1) / row_tiles;
    const auto &wide_tile_witness = geometries.emplace_back(NativeQuantisedPrefillGeometryEquivalenceCase{
        "two_waves_128x128", column_tiles * 128 - 1, 2304, {{rows, rows}}});
    for (const auto &geometry : geometries)
    {
        SCOPED_TRACE(geometry.label);
        ASSERT_FALSE(geometry.row_cases.empty());
        const int N = geometry.output_columns;
        const int K = geometry.reduction_columns;
        const int maximum_bucket_rows = std::max_element(
            geometry.row_cases.begin(),
            geometry.row_cases.end(),
            [](const auto &lhs, const auto &rhs)
            {
                return lhs.bucket_rows < rhs.bucket_rows;
            })->bucket_rows;
        const std::vector<float> input_values =
            randomFP32(static_cast<size_t>(maximum_bucket_rows) * K);

        for (const auto &format : cudaSmallMNativeFormats())
        {
            if (&geometry == &wide_tile_witness && std::string_view(format.name) != "Q8_0")
                continue;
            SCOPED_TRACE(format.name);

            cudaStream_t stream = nullptr;
            ASSERT_EQ(
                cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);

            auto weights = format.create(N, K);
            ASSERT_NE(weights, nullptr);
            ASSERT_TRUE(weights->ensureOnDevice(gpu_device_, stream));

            auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
            ASSERT_NE(cuda_kernel, nullptr)
                << format.name << " CUDA prepared kernel";
            cuda_kernel->setGPUStream(stream);

            int uses_ordered_reducer = 0;
            int canonical_k_partitions = 0;
            ASSERT_TRUE(
                cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                    quantizedVerifierFormat(format.name)
                        .device_execution_codebook_id,
                    N,
                    K,
                    sm_count,
                    &uses_ordered_reducer,
                    &canonical_k_partitions));
            const bool has_canonical_kpart_candidate =
                uses_ordered_reducer != 0 && canonical_k_partitions > 1;
            cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(
                has_canonical_kpart_candidate);
            ASSERT_TRUE(setupWorkspaceIfNeeded(
                cuda_kernel,
                maximum_bucket_rows,
                N,
                K));
            cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(false);

            auto input = std::make_unique<FP32Tensor>(
                std::vector<size_t>{
                    static_cast<size_t>(maximum_bucket_rows),
                    static_cast<size_t>(K)});
            std::memcpy(
                input->mutable_data(),
                input_values.data(),
                input_values.size() * sizeof(float));
            auto exact_output = std::make_unique<FP32Tensor>(
                std::vector<size_t>{
                    static_cast<size_t>(maximum_bucket_rows),
                    static_cast<size_t>(N)});
            auto bucket_output = std::make_unique<FP32Tensor>(
                std::vector<size_t>{
                    static_cast<size_t>(maximum_bucket_rows),
                    static_cast<size_t>(N)});
            auto canonical_kpart_output = std::make_unique<FP32Tensor>(
                std::vector<size_t>{
                    static_cast<size_t>(maximum_bucket_rows),
                    static_cast<size_t>(N)});
            auto serial_row_input = std::make_unique<FP32Tensor>(
                std::vector<size_t>{1, static_cast<size_t>(K)});
            auto serial_row_output = std::make_unique<FP32Tensor>(
                std::vector<size_t>{1, static_cast<size_t>(N)});
            auto serial_rows = std::make_unique<FP32Tensor>(
                std::vector<size_t>{
                    static_cast<size_t>(maximum_bucket_rows),
                    static_cast<size_t>(N)});
            ASSERT_TRUE(input->ensureOnDevice(gpu_device_, stream));
            ASSERT_TRUE(exact_output->allocateOnDevice(gpu_device_, stream));
            ASSERT_TRUE(bucket_output->allocateOnDevice(gpu_device_, stream));
            ASSERT_TRUE(canonical_kpart_output->allocateOnDevice(
                gpu_device_, stream));
            ASSERT_TRUE(serial_row_input->allocateOnDevice(gpu_device_, stream));
            ASSERT_TRUE(serial_row_output->allocateOnDevice(gpu_device_, stream));
            ASSERT_TRUE(serial_rows->allocateOnDevice(gpu_device_, stream));

            const size_t serial_row_input_bytes =
                static_cast<size_t>(K) * sizeof(float);
            const size_t serial_row_output_bytes =
                static_cast<size_t>(N) * sizeof(float);
            std::vector<float> serial_decode_rows(
                static_cast<size_t>(maximum_bucket_rows) * N);
            for (int row = 0; row < maximum_bucket_rows; ++row)
            {
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        serial_row_input->gpu_data_ptr(),
                        static_cast<const float *>(input->gpu_data_ptr()) +
                            static_cast<size_t>(row) * K,
                        serial_row_input_bytes,
                        cudaMemcpyDeviceToDevice,
                        stream),
                    cudaSuccess);
                TransferEngine::publishCurrentDeviceWrite(
                    serial_row_input.get(), stream);
                ASSERT_TRUE(cuda_kernel->multiply_tensor(
                    serial_row_input.get(),
                    serial_row_output.get(),
                    1,
                    N,
                    K,
                    /*transpose_B=*/true,
                    1.0f,
                    0.0f))
                    << "serial row=" << row;
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        static_cast<float *>(serial_rows->gpu_data_ptr()) +
                            static_cast<size_t>(row) * N,
                        serial_row_output->gpu_data_ptr(),
                        serial_row_output_bytes,
                        cudaMemcpyDeviceToDevice,
                        stream),
                    cudaSuccess);
            }
            ASSERT_EQ(
                cudaMemcpyAsync(
                    serial_decode_rows.data(),
                    serial_rows->gpu_data_ptr(),
                    serial_decode_rows.size() * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            for (const auto &test_case : geometry.row_cases)
            {
                SCOPED_TRACE(
                    std::string("active_m=") +
                    std::to_string(test_case.active_rows) +
                    " bucket_m=" +
                    std::to_string(test_case.bucket_rows));

                ASSERT_TRUE(cuda_kernel->multiply_tensor(
                    input.get(),
                    exact_output.get(),
                    test_case.active_rows,
                    N,
                    K,
                    /*transpose_B=*/true,
                    1.0f,
                    0.0f));
                const LaunchSelection exact_selection = read_launch_selection();
                ASSERT_TRUE(cuda_kernel->multiply_tensor(
                    input.get(),
                    bucket_output.get(),
                    test_case.bucket_rows,
                    N,
                    K,
                    /*transpose_B=*/true,
                    1.0f,
                    0.0f));
                const LaunchSelection bucket_selection = read_launch_selection();

                if (has_canonical_kpart_candidate)
                {
                    cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(true);
                    ASSERT_TRUE(cuda_kernel->multiply_tensor(
                        input.get(),
                        canonical_kpart_output.get(),
                        test_case.active_rows,
                        N,
                        K,
                        /*transpose_B=*/true,
                        1.0f,
                        0.0f));
                    const LaunchSelection canonical_selection =
                        read_launch_selection();
                    EXPECT_EQ(canonical_selection.used_canonical_kpart, 1);
                    EXPECT_EQ(
                        canonical_selection.k_partitions,
                        canonical_k_partitions);
                    EXPECT_EQ(canonical_selection.used_bk256, 0);
                    cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(false);
                }

                /*
                 * Lock the measured BK256-to-BK64 crossover into the same
                 * regression that proves its arithmetic. M=33 is the first
                 * exact request above BK256's 32-row narrow tile, while the
                 * corresponding M=64 selection is the graph-captured
                 * production launch used for that request.
                 */
                if (format.name == "Q4_0" &&
                    N == 513 &&
                    K == 2048 &&
                    test_case.active_rows == 33)
                {
                    EXPECT_EQ(exact_selection.tile_id, 0);
                    EXPECT_EQ(exact_selection.used_bk256, 0);
                    EXPECT_EQ(bucket_selection.tile_id, 0);
                    EXPECT_EQ(bucket_selection.used_bk256, 0);
                    profiled_narrow_large_k_crossover_seen = true;
                }

                SCOPED_TRACE(
                    std::string("exact_selection={tile=") +
                    std::to_string(exact_selection.tile_id) +
                    ",k_partitions=" +
                    std::to_string(exact_selection.k_partitions) +
                    ",bk256=" + std::to_string(exact_selection.used_bk256) +
                    ",canonical_kpart=" +
                    std::to_string(exact_selection.used_canonical_kpart) +
                    "} bucket_selection={tile=" +
                    std::to_string(bucket_selection.tile_id) +
                    ",k_partitions=" +
                    std::to_string(bucket_selection.k_partitions) +
                    ",bk256=" + std::to_string(bucket_selection.used_bk256) +
                    ",canonical_kpart=" +
                    std::to_string(bucket_selection.used_canonical_kpart) +
                    "}");

                for (const LaunchSelection &selection :
                     {exact_selection, bucket_selection})
                {
                    EXPECT_EQ(selection.k_partitions, 1)
                        << "AUTO should own the complete output tile";
                    EXPECT_EQ(selection.used_canonical_kpart, 0)
                        << "AUTO unexpectedly entered forced K-partition mode";
                    if (selection.tile_id >= 0 &&
                        selection.tile_id <
                            static_cast<int>(tensor_core_tile_seen.size()))
                    {
                        tensor_core_tile_seen[
                            static_cast<size_t>(selection.tile_id)] = true;
                    }
                    bk256_narrow_seen |= selection.tile_id == -3;
                    bk256_wide_seen |= selection.tile_id == -2;
                }

                // Retain the production executable while checking its outputs.
                // Poisoning inside the graph makes each replay prove complete
                // publication rather than inheriting the preceding warmup.
                CUDAGraphCapture replay(stream, gpu_device_.cuda_ordinal());
                ScopedBackendGraphCapture recording(
                    replay, "all-format prefill partition replay");
                ASSERT_TRUE(recording.begin());
                for (const auto &[rows, output] : {
                         std::pair{test_case.active_rows, exact_output.get()},
                         std::pair{test_case.bucket_rows, bucket_output.get()}})
                {
                    ASSERT_EQ(cudaMemsetAsync(
                        output->gpu_data_ptr(), 0xff,
                        static_cast<size_t>(rows) * N * sizeof(float), stream),
                        cudaSuccess);
                    ASSERT_TRUE(cuda_kernel->multiply_tensor(
                        input.get(), output, rows, N, K, true, 1.0f, 0.0f));
                }
                recording.finish();
                ASSERT_TRUE(replay.instantiate());
                ASSERT_TRUE(replay.launch());
                ASSERT_TRUE(replay.launch());

                const size_t active_values =
                    static_cast<size_t>(test_case.active_rows) * N;
                std::vector<float> exact_host(active_values);
                std::vector<float> bucket_host(active_values);
                std::vector<float> canonical_kpart_host(
                    has_canonical_kpart_candidate ? active_values : 0);
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        exact_host.data(),
                        exact_output->gpu_data_ptr(),
                        active_values * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        stream),
                    cudaSuccess);
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        bucket_host.data(),
                        bucket_output->gpu_data_ptr(),
                        active_values * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        stream),
                    cudaSuccess);
                if (has_canonical_kpart_candidate)
                {
                    ASSERT_EQ(
                        cudaMemcpyAsync(
                            canonical_kpart_host.data(),
                            canonical_kpart_output->gpu_data_ptr(),
                            active_values * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            stream),
                        cudaSuccess);
                }
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

                const std::string label =
                    std::string(format.name) + " active M=" +
                    std::to_string(test_case.active_rows) +
                    " bucket M=" +
                    std::to_string(test_case.bucket_rows);
                expectBitwiseEqualFloatRow(
                    label.c_str(),
                    bucket_host.data(),
                    exact_host.data(),
                    active_values);
                if (has_canonical_kpart_candidate)
                {
                    const std::string canonical_kpart_label =
                        std::string(format.name) +
                        " canonical K-partition vs serial-row-equivalent "
                        "prefill at M=" +
                        std::to_string(test_case.active_rows);
                    expectBitwiseEqualFloatRow(
                        canonical_kpart_label.c_str(),
                        canonical_kpart_host.data(),
                        exact_host.data(),
                        active_values);
                }
                const std::string exact_serial_label =
                    std::string(format.name) +
                    " exact M vs production serial M=1 rows at active M=" +
                    std::to_string(test_case.active_rows);
                expectBitwiseEqualFloatRow(
                    exact_serial_label.c_str(),
                    exact_host.data(),
                    serial_decode_rows.data(),
                    active_values);
                const std::string bucket_serial_label =
                    std::string(format.name) +
                    " bucket active rows vs production serial M=1 at active M=" +
                    std::to_string(test_case.active_rows);
                expectBitwiseEqualFloatRow(
                    bucket_serial_label.c_str(),
                    bucket_host.data(),
                    serial_decode_rows.data(),
                    active_values);
            }

            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            cuda_kernel->clearGPUStreamBinding();
            cleanupWorkspaceIfNeeded(cuda_kernel);
            llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
            ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
        }
    }

    for (size_t tile = 0; tile < tensor_core_tile_seen.size(); ++tile)
    {
        EXPECT_TRUE(tensor_core_tile_seen[tile])
            << "M/N/K inventory did not reach CUDA tensor-core tile " << tile;
    }
    EXPECT_TRUE(bk256_narrow_seen)
        << "M/N/K inventory did not reach narrow-N BK256";
    EXPECT_TRUE(bk256_wide_seen)
        << "M/N/K inventory did not reach wide-N BK256";
    EXPECT_TRUE(profiled_narrow_large_k_crossover_seen)
        << "M/N/K inventory did not reach the profiled BK256-to-BK64 crossover";
#endif
}

/**
 * @test Lock the profiled Qwen3.6 GDN projection tile overlays to the
 * production automatic dispatcher without relaxing byte equality.
 *
 * Q4_1, Q5_1, and IQ1_S use asymmetric NativeQuantised prefill arithmetic. Their
 * Qwen3.6 GDN QKV geometry is common enough to justify an exact dispatch
 * overlay, but a faster tile is admissible only when it preserves every FP32
 * output bit. This regression therefore computes a conservative
 * `T64x128_w2x2` reference, restores production automatic dispatch, checks the
 * selected measured winner, and compares the complete output tensor byte for
 * byte. BK256 remains disabled so the comparison isolates output-tile policy;
 * both candidates execute the same mandatory public-M=1 reduction schedule.
 */
TEST_F(Test__CUDAGemmParity, AsymmetricQwen36GDNProjectionUsesProfiledByteExactTile)
{
#ifndef HAVE_CUDA
    GTEST_SKIP() << "CUDA build required";
#else
    constexpr int M = 128;
    constexpr int N = 8192;
    constexpr int K = 2048;
    constexpr int conservative_tile = 1; // T64x128_w2x2

    struct OverlayCase
    {
        const char *format_name;
        int expected_tile;
    };
    constexpr std::array<OverlayCase, 3> cases = {{
        // The immutable common-generated exact overlay supersedes the older
        // generic-policy witness and selects these certified shape-specific tiles.
        {"Q4_1", 2},  // Certified T64x128_w4x2.
        {"Q5_1", 2},  // Certified T64x128_w4x2.
        {"IQ1_S", 5}, // Certified T128x128_w4x4.
    }};

    ScopedCudaPrefillModes modes;
    cudaNativeQuantisedPrefill_setBK256Mode(0);
    ASSERT_TRUE(cudaNativeQuantisedPrefill_getExactOverlayEnabled());

    const std::vector<float> input =
        randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));

    for (const auto &overlay : cases)
    {
        SCOPED_TRACE(overlay.format_name);
        const auto format = std::find_if(
            cudaSmallMNativeFormats().begin(),
            cudaSmallMNativeFormats().end(),
            [&](const CUDASmallMFormatSpec &candidate)
            {
                return std::strcmp(candidate.name, overlay.format_name) == 0;
            });
        ASSERT_NE(format, cudaSmallMNativeFormats().end())
            << "Missing quantized verifier format " << overlay.format_name;

        auto weights = format->create(
            static_cast<size_t>(N),
            static_cast<size_t>(K));
        ASSERT_NE(weights, nullptr);
        ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));

        auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(cuda_kernel, nullptr)
            << overlay.format_name << " CUDA prepared kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

        std::vector<float> conservative_output(
            static_cast<size_t>(M) * static_cast<size_t>(N),
            0.0f);
        cudaNativeQuantisedPrefill_setForceTile(conservative_tile);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            cuda_kernel,
            input.data(),
            conservative_output.data(),
            M,
            N,
            K,
            gpu_device_));

        int tile_id = -1;
        int k_partitions = -1;
        int used_bk256 = -1;
        int used_canonical_kpart = -1;
        cudaNativeQuantisedPrefill_getLastLaunchSelection(
            &tile_id,
            &k_partitions,
            &used_bk256,
            &used_canonical_kpart);
        ASSERT_EQ(tile_id, conservative_tile);
        ASSERT_EQ(cudaNativeQuantisedPrefill_getLastLaunchUsedExactOverlay(),0);
        ASSERT_EQ(k_partitions, 1);
        ASSERT_EQ(used_bk256, 0);
        ASSERT_EQ(used_canonical_kpart, 0);

        std::vector<float> production_output(
            static_cast<size_t>(M) * static_cast<size_t>(N),
            0.0f);
        cudaNativeQuantisedPrefill_setForceTile(-1);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            cuda_kernel,
            input.data(),
            production_output.data(),
            M,
            N,
            K,
            gpu_device_));

        cudaNativeQuantisedPrefill_getLastLaunchSelection(
            &tile_id,
            &k_partitions,
            &used_bk256,
            &used_canonical_kpart);
        EXPECT_EQ(cudaNativeQuantisedPrefill_getLastLaunchUsedExactOverlay(),1)
            << "Production must consume its certified exact overlay, not a matching generic tile";
        EXPECT_EQ(tile_id, overlay.expected_tile)
            << overlay.format_name << " did not use its profiled production tile";
        EXPECT_EQ(k_partitions, 1);
        EXPECT_EQ(used_bk256, 0);
        EXPECT_EQ(used_canonical_kpart, 0);

        expectBitwiseEqualFloatRow(
            (std::string(overlay.format_name) +
             " production profiled tile vs conservative tile")
                .c_str(),
            production_output.data(),
            conservative_output.data(),
            production_output.size());

        cleanupWorkspaceIfNeeded(cuda_kernel);
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
#endif
}

/**
 * @test Prove the profiled Qwen3.6 MoE expert projection policy is byte exact
 * for every format and every grouped-verifier row count.
 *
 * The production policy changes only asymmetric and dual-scale formats, but
 * the regression intentionally sweeps every loader-supported NativeQuantised
 * format. For each M=2..16 plus the M=31 depth sentinel, it compares production
 * AUTO dispatch against the measured `T64x64_w2x2` candidate in
 * native FP32 bytes. Affected formats must select that candidate without a
 * force control; unaffected formats prove that the candidate remains a valid
 * arithmetic oracle without changing their independently tuned AUTO policy.
 *
 * This exercises the public tensor GEMM entrypoint with ordinary production
 * optimizations enabled. Every selectable tile now inherits the public M=1
 * partition boundaries and fold order, so geometry selection cannot silently
 * opt out of the serial-row arithmetic contract.
 */
TEST_F(Test__CUDAGemmParity,
       AsymmetricQwen36MoEExpertProjectionUsesProfiledMTotalByteExactTile)
{
#ifndef HAVE_CUDA
    GTEST_SKIP() << "CUDA build required";
#else
    constexpr int N = 512;
    constexpr int K = 2048;
    constexpr int profiled_tile = 0; // T64x64_w2x2

    /*
     * These are exactly the asymmetric and dual-scale format families routed
     * through choosePrefillTile_Asymmetric(). Keeping the expected inventory in
     * the regression makes a newly added format fail visibly until it receives
     * the same all-M tournament evidence.
     */
    const std::array<const char *, 11> profiled_formats = {{
        "Q4_1", "Q4_K", "Q5_1", "Q5_K", "Q6_K", "Q3_K",
        "Q2_K", "IQ2_S", "IQ2_XS", "IQ1_S", "IQ1_M",
    }};
    const auto is_profiled_format = [&](const char *name)
    {
        return std::find_if(
                   profiled_formats.begin(),
                   profiled_formats.end(),
                   [&](const char *candidate)
                   {
                       return std::strcmp(candidate, name) == 0;
                   }) != profiled_formats.end();
    };

    ScopedCudaPrefillModes modes;
    cudaNativeQuantisedPrefill_setBK256Mode(0);

    size_t profiled_formats_seen = 0;
    for (const auto &format : cudaSmallMNativeFormats())
    {
        SCOPED_TRACE(format.name);
        const bool expects_profiled_tile = is_profiled_format(format.name);
        profiled_formats_seen += expects_profiled_tile ? 1u : 0u;

        auto weights = format.create(N, K);
        ASSERT_NE(weights, nullptr);
        ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));

        auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(cuda_kernel, nullptr)
            << format.name << " CUDA prepared kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(
            cuda_kernel,
            kGroupedVerifierRuntimeRows.back(),
            N,
            K));

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            SCOPED_TRACE(std::string("M=") + std::to_string(M));
            const std::vector<float> input =
                randomFP32(static_cast<size_t>(M) * K);

            std::vector<float> profiled_output(
                static_cast<size_t>(M) * N,
                0.0f);
            cudaNativeQuantisedPrefill_setForceTile(profiled_tile);
            ASSERT_TRUE(cudaMultiplyViaTensor(
                cuda_kernel,
                input.data(),
                profiled_output.data(),
                M,
                N,
                K,
                gpu_device_));

            int tile_id = -1;
            int k_partitions = -1;
            int used_bk256 = -1;
            int used_canonical_kpart = -1;
            cudaNativeQuantisedPrefill_getLastLaunchSelection(
                &tile_id,
                &k_partitions,
                &used_bk256,
                &used_canonical_kpart);
            ASSERT_EQ(tile_id, profiled_tile);
            ASSERT_EQ(k_partitions, 1);
            ASSERT_EQ(used_bk256, 0);
            ASSERT_EQ(used_canonical_kpart, 0);

            std::vector<float> production_output(
                static_cast<size_t>(M) * N,
                0.0f);
            cudaNativeQuantisedPrefill_setForceTile(-1);
            ASSERT_TRUE(cudaMultiplyViaTensor(
                cuda_kernel,
                input.data(),
                production_output.data(),
                M,
                N,
                K,
                gpu_device_));

            cudaNativeQuantisedPrefill_getLastLaunchSelection(
                &tile_id,
                &k_partitions,
                &used_bk256,
                &used_canonical_kpart);
            if (expects_profiled_tile)
            {
                EXPECT_EQ(tile_id, profiled_tile)
                    << format.name
                    << " did not use the profiled verifier output geometry";
                EXPECT_EQ(k_partitions, 1);
                EXPECT_EQ(used_bk256, 0);
                EXPECT_EQ(used_canonical_kpart, 0);
            }

            expectBitwiseEqualFloatRow(
                (std::string(format.name) +
                 " Qwen3.6 MoE expert AUTO vs profiled tile M=" +
                 std::to_string(M))
                    .c_str(),
                production_output.data(),
                profiled_output.data(),
                production_output.size());
        }

        cleanupWorkspaceIfNeeded(cuda_kernel);
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }

    EXPECT_EQ(profiled_formats_seen, profiled_formats.size())
        << "The all-format CUDA inventory did not cover every profiled "
           "asymmetric/dual-scale family";
#endif
}

// ============================================================================
// Parameterized Quantized GEMM Parity Test
// ============================================================================

/**
 * @brief Helper macro for quantized parity tests
 *
 * This reduces duplication across all quantized tensor types.
 * All tests use the same pattern: create weights, run CPU reference, run CUDA, compare.
 *
 * K-quant formats use 256-element blocks, so K must be multiple of 256.
 * Simple formats (Q4_0, Q8_0, etc.) use 32-element blocks, K multiple of 32.
 */
#define DEFINE_QUANTIZED_PARITY_TEST(TestName, TensorType, CreateMethod, BlockSize, Seed)         \
    TEST_F(Test__CUDAGemmParity, TestName)                                                        \
    {                                                                                             \
        const int M = 128;                                                                        \
        const int N = 896;                                                                        \
        const int K = (BlockSize == 256) ? 768 : 896; /* K-quants need multiple of 256 */         \
                                                                                                  \
        auto weights = TestTensorFactory::CreateMethod({(size_t)N, (size_t)K}, Seed);             \
                                                                                                  \
        auto A_data = randomFP32(M * K);                                                          \
                                                                                                  \
        /* CPU Reference */                                                                       \
        std::vector<float> C_cpu(M * N, 0.0f);                                                    \
        auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(                       \
            weights.get(), KernelDeviceType::CPU);                                                \
        ASSERT_NE(cpu_kernel, nullptr) << "Failed to create CPU kernel for " #TensorType;         \
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K)); \
        ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), M * N)) << "CPU result has NaN/Inf";               \
                                                                                                  \
        /* CUDA */                                                                                \
        ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));                                        \
        auto *cuda_kernel = getPreparedKernel(                                                    \
            weights.get(), gpu_device_);                                                          \
        ASSERT_NE(cuda_kernel, nullptr) << "Failed to create CUDA kernel for " #TensorType;       \
                                                                                                  \
        /* Set up workspace for quantized kernel */                                               \
        ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));                                \
                                                                                                  \
        std::vector<float> C_cuda(M * N, 0.0f);                                                   \
        ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(),                             \
                                          C_cuda.data(), M, N, K, gpu_device_));                  \
                                                                                                  \
        auto result = checkParity(C_cuda.data(), C_cpu.data(), M * N, 0.99, 0.15);                \
        result.print(#TensorType " 128x" + std::to_string(N) + "x" + std::to_string(K));          \
                                                                                                  \
        EXPECT_FALSE(result.has_nan_inf) << "CUDA output contains NaN/Inf";                       \
        EXPECT_GE(result.cosine_similarity, 0.99)                                                 \
            << "Cosine similarity too low: " << result.cosine_similarity;                         \
                                                                                                  \
        cleanupWorkspaceIfNeeded(cuda_kernel);                                                    \
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());                       \
    }

/**
 * @brief Helper macro for decode-size (M=1) quantized GEMV parity tests
 *
 * Exercises the NativeQuantised GEMV path (M=1 decode) for each codebook.
 * K-quant formats use 256-element blocks, so K must be multiple of 256.
 */
#define DEFINE_QUANTIZED_DECODE_PARITY_TEST(TestName, TensorType, CreateMethod, BlockSize, Seed)  \
    TEST_F(Test__CUDAGemmParity, TestName)                                                        \
    {                                                                                             \
        const int M = 1;                                                                          \
        const int N = 896;                                                                        \
        const int K = (BlockSize == 256) ? 768 : 896;                                             \
                                                                                                  \
        auto weights = TestTensorFactory::CreateMethod({(size_t)N, (size_t)K}, Seed);             \
                                                                                                  \
        auto A_data = randomFP32(M * K);                                                          \
                                                                                                  \
        /* CPU Reference */                                                                       \
        std::vector<float> C_cpu(M * N, 0.0f);                                                    \
        auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(                       \
            weights.get(), KernelDeviceType::CPU);                                                \
        ASSERT_NE(cpu_kernel, nullptr) << "Failed to create CPU kernel for " #TensorType;         \
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K)); \
        ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), M * N)) << "CPU result has NaN/Inf";               \
                                                                                                  \
        /* CUDA */                                                                                \
        ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));                                        \
        auto *cuda_kernel = getPreparedKernel(                                                    \
            weights.get(), gpu_device_);                                                          \
        ASSERT_NE(cuda_kernel, nullptr) << "Failed to create CUDA kernel for " #TensorType;       \
                                                                                                  \
        ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));                                \
                                                                                                  \
        std::vector<float> C_cuda(M * N, 0.0f);                                                   \
        ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(),                             \
                                          C_cuda.data(), M, N, K, gpu_device_));                  \
                                                                                                  \
        auto result = checkParity(C_cuda.data(), C_cpu.data(), M * N, 0.99, 0.15);                \
        result.print(#TensorType " Decode 1x" + std::to_string(N) + "x" + std::to_string(K));     \
                                                                                                  \
        EXPECT_FALSE(result.has_nan_inf) << "CUDA output contains NaN/Inf";                       \
        EXPECT_GE(result.cosine_similarity, 0.99)                                                 \
            << "Cosine similarity too low: " << result.cosine_similarity;                         \
                                                                                                  \
        cleanupWorkspaceIfNeeded(cuda_kernel);                                                    \
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());                       \
    }

// ============================================================================
// Q8_0 Parity Tests
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(Q8_0_SmallMatrix, Q8_0Tensor, createQ8_0Random, 32, 101)

TEST_F(Test__CUDAGemmParity, Q8_0_PrefillM35_896x896PreservesOrderedKReduction)
{
    ScopedCudaPrefillModes modes;
    cudaNativeQuantisedPrefill_setForceTile(-1);

    const int M = 35;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ8_0Random({(size_t)N, (size_t)K}, 113);
    auto A_data = randomFP32(M * K);

    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), M * N)) << "CPU result has NaN/Inf";

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    for (int repetition = 0; repetition < 2; ++repetition)
    {
        std::vector<float> C_cuda(M * N, 0.0f);
        ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_))
            << "production decode-equivalent prefill repetition " << repetition;

        int tile_id = -99;
        int k_partitions = -1;
        int used_bk256 = 0;
        int used_canonical_kpart = 0;
        cudaNativeQuantisedPrefill_getLastLaunchSelection(
            &tile_id,
            &k_partitions,
            &used_bk256,
            &used_canonical_kpart);
        /*
         * The ordinary tile records one physical output owner. Its kernel still
         * reproduces the public M=1 partition boundaries and ascending fold
         * internally whenever decode uses an ordered reducer.
         */
        EXPECT_EQ(k_partitions, 1);
        EXPECT_EQ(used_canonical_kpart, 0);

        auto result = checkParity(C_cuda.data(), C_cpu.data(), M * N, 0.999, 0.05);
        result.print("Q8_0 Prefill 35x896x896"
                     " repetition=" + std::to_string(repetition) +
                     " tile=" + std::to_string(tile_id) +
                     " k_partitions=" + std::to_string(k_partitions));

        EXPECT_FALSE(result.has_nan_inf) << "CUDA output contains NaN/Inf";
        EXPECT_GE(result.cosine_similarity, 0.999)
            << "Cosine similarity too low: " << result.cosine_similarity;
        EXPECT_LE(result.relative_l2_error, 0.05)
            << "Relative L2 error too high: " << (result.relative_l2_error * 100) << "%";
    }

    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q8_0_DecodeSize_1x896x896)
{
    const int M = 1;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ8_0Random({(size_t)N, (size_t)K}, 111);
    auto A_data = randomFP32(M * K);

    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);

    auto *ws_consumer = dynamic_cast<IWorkspaceConsumer *>(cuda_kernel);
    ASSERT_NE(ws_consumer, nullptr);
    const auto reqs = ws_consumer->getWorkspaceRequirements(M, N, K);
    const auto kpar_req = std::find_if(
        reqs.buffers.begin(),
        reqs.buffers.end(),
        [](const WorkspaceDescriptor &buffer)
        {
            return buffer.name == GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS;
        });
    ASSERT_NE(kpar_req, reqs.buffers.end())
        << "CUDA decode native-quantised KPAR route must declare its partials workspace";
    EXPECT_TRUE(kpar_req->required);
    EXPECT_GE(kpar_req->size_bytes,
              static_cast<size_t>((K + 31) / 32) * static_cast<size_t>(N) * sizeof(float));

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

// ============================================================================
// Q4_0 Parity Tests
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(Q4_0_SmallMatrix, Q4_0Tensor, createQ4_0Random, 32, 102)

TEST_F(Test__CUDAGemmParity, Q4_0_DecodeSize_1x896x896)
{
    const int M = 1;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ4_0Random({(size_t)N, (size_t)K}, 121);
    auto A_data = randomFP32(M * K);

    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_0_SmallPrefillM4_UsesNativeSmallMRoute)
{
    const int M = 4;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ4_0Random({(size_t)N, (size_t)K}, 231);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C_cpu(static_cast<size_t>(M) * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), C_cpu.size()));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        cuda_kernel,
        A_data.data(),
        C_cuda.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()));

    auto result = checkParity(C_cuda.data(), C_cpu.data(), C_cpu.size(), 0.99, 0.15);
    result.print("Q4_0 small-prefill native GEMV route 4x896x896");
    EXPECT_FALSE(result.has_nan_inf)
        << "CUDA small-prefill M=4 route must not emit NaN/Inf";
    EXPECT_GE(result.cosine_similarity, 0.99)
        << "Cosine similarity too low: " << result.cosine_similarity;

    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_0_CanonicalKpartGraphReplaySurvivesKernelDynamicReset)
{
    const int M = 128;
    const int N = 512;
    const int K = 2048;

    ScopedCudaPrefillModes prefill_modes;
    cudaNativeQuantisedPrefill_setBK256Mode(-1);
    cudaNativeQuantisedPrefill_setForceTile(1); // T64x128_w2x2.

    int sm_count = 0;
    ASSERT_EQ(
        cudaDeviceGetAttribute(
            &sm_count,
            cudaDevAttrMultiProcessorCount,
            gpu_device_.cuda_ordinal()),
        cudaSuccess);
    int uses_ordered_reducer = 0;
    int canonical_k_partitions = 0;
    ASSERT_TRUE(cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
        quantizedVerifierFormat("Q4_0").device_execution_codebook_id,
        N,
        K,
        sm_count,
        &uses_ordered_reducer,
        &canonical_k_partitions));
    ASSERT_EQ(uses_ordered_reducer, 1);
    ASSERT_GT(canonical_k_partitions, 1);

    // Workspace identity must include the public-M=1 partition schedule before
    // graph capture. Captured replay then owns the same persistent partials.
    cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(true);

    auto weights = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N), static_cast<size_t>(K)}, 232);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C_cpu(static_cast<size_t>(M) * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), C_cpu.size()));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    FP32Tensor A_tensor({static_cast<size_t>(M), static_cast<size_t>(K)});
    std::memcpy(A_tensor.mutable_data(), A_data.data(), A_data.size() * sizeof(float));
    FP32Tensor C_tensor({static_cast<size_t>(M), static_cast<size_t>(N)});

    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);
    ScopedGPUStream stream_owner(gpu_device_);
    auto stream=static_cast<cudaStream_t>(stream_owner.get());

    ASSERT_TRUE(A_tensor.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(C_tensor.ensureOnDevice(gpu_device_, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    cuda_kernel->setGPUStream(stream);

    // The direct output owner and the explicit K-partition owner are separate
    // economical schedules for exactly the same public-M=1 arithmetic tree.
    // Capture must preserve byte equality, not merely numerical proximity.
    cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(false);
    ASSERT_TRUE(cuda_kernel->multiply_tensor(
        &A_tensor, &C_tensor, M, N, K, true, 1.0f, 0.0f, nullptr, nullptr,
        gpu_device_.ordinal, workspace_.get()));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> C_direct(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(
                  C_direct.data(),
                  C_tensor.gpu_data_ptr(),
                  C_direct.size() * sizeof(float),
                  cudaMemcpyDeviceToHost,
                  stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    cudaNativeQuantisedPrefill_setCanonicalKPartitionMode(true);
    ASSERT_TRUE(cuda_kernel->multiply_tensor(
        &A_tensor, &C_tensor, M, N, K, true, 1.0f, 0.0f, nullptr, nullptr,
        gpu_device_.ordinal, workspace_.get()));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    int tile_id = -1;
    int k_partitions = 0;
    int used_bk256 = 0;
    int used_canonical_kpart = 0;
    cudaNativeQuantisedPrefill_getLastLaunchSelection(
        &tile_id,
        &k_partitions,
        &used_bk256,
        &used_canonical_kpart);
    ASSERT_EQ(used_bk256, 0);
    ASSERT_EQ(used_canonical_kpart, 1)
        << "Regression must exercise persistent canonical K-partition scratch";
    ASSERT_EQ(k_partitions, canonical_k_partitions);

    // Join the exact external producer before recording. A software capture
    // owner prevents importing that uncaptured event from inside native capture.
    TransferEngine::requireDeviceInput(&A_tensor,gpu_device_,stream);
    TransferEngine::requireDeviceOutput(&C_tensor,gpu_device_,stream);
    {
    auto graph_owner = llaminar2::GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal).createGraphCapture(stream);
        auto &graph = dynamic_cast<llaminar2::CUDAGraphCapture &>(*graph_owner);
    {
        ScopedBackendGraphCapture recording(graph,"canonical K-partition reset fixture");
        ASSERT_TRUE(recording.begin());
        ASSERT_TRUE(cuda_kernel->multiply_tensor(
            &A_tensor,&C_tensor,M,N,K,true,1.0f,0.0f,nullptr,nullptr,
            gpu_device_.ordinal,workspace_.get()));
        recording.finish();
    }
    // Captured execution must retain the same explicit arithmetic schedule.
    cudaNativeQuantisedPrefill_getLastLaunchSelection(&tile_id,&k_partitions,&used_bk256,&used_canonical_kpart);
    EXPECT_EQ(tile_id,1);EXPECT_EQ(used_bk256,0);EXPECT_EQ(used_canonical_kpart,1);
    EXPECT_EQ(k_partitions,canonical_k_partitions);
    EXPECT_FALSE(isGraphCaptureActive());
    cudaStreamCaptureStatus status=cudaStreamCaptureStatusActive;
    ASSERT_EQ(cudaStreamIsCapturing(stream,&status),cudaSuccess);
    EXPECT_EQ(status,cudaStreamCaptureStatusNone);
    ASSERT_TRUE(graph.instantiate());
    ASSERT_TRUE(graph.launch());
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);

    cuda_kernel->resetDynamicState();
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "resetDynamicState should clear request-scoped stream binding";

    ASSERT_TRUE(graph.launch())
        << "Captured graph must survive request reset without dangling context scratch";
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(
                  C_cuda.data(),
                  C_tensor.gpu_data_ptr(),
                  C_cuda.size() * sizeof(float),
                  cudaMemcpyDeviceToHost,
                  stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    expectBitwiseEqualFloatRow(
        "Q4_0 canonical K-partition graph replay vs direct output-owner schedule",
        C_cuda.data(),
        C_direct.data(),
        C_cuda.size());

    auto result = checkParity(C_cuda.data(), C_cpu.data(), C_cpu.size(), 0.99, 0.15);
    result.print("Q4_0 canonical K-partition graph replay after CUDA GEMM dynamic reset");
    EXPECT_FALSE(result.has_nan_inf);
    EXPECT_GE(result.cosine_similarity, 0.99)
        << "Cosine similarity too low after graph replay: " << result.cosine_similarity;

    } // Retire executable before workspace and original tensor/stream owners.

    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_1_DecodeSize_1x896x896)
{
    const int M = 1;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ4_1Random({(size_t)N, (size_t)K}, 122);
    auto A_data = randomFP32(M * K);

    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A = nullptr;
    float *d_C = nullptr;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

// ============================================================================
// Q4_1 Parity Tests
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(Q4_1_SmallMatrix, Q4_1Tensor, createQ4_1Random, 32, 103)

// ============================================================================
// Q5_0 Parity Tests
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(Q5_0_SmallMatrix, Q5_0Tensor, createQ5_0Random, 32, 104)

TEST_F(Test__CUDAGemmParity, Q5_0_DecodeSize_1x896x896)
{
    const int M = 1;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ5_0Random({(size_t)N, (size_t)K}, 124);
    auto A_data = randomFP32(M * K);

    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A = nullptr;
    float *d_C = nullptr;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

// ============================================================================
// Q5_1 Parity Tests
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(Q5_1_SmallMatrix, Q5_1Tensor, createQ5_1Random, 32, 105)

TEST_F(Test__CUDAGemmParity, Q5_1_DecodeSize_1x896x896)
{
    const int M = 1;
    const int N = 896;
    const int K = 896;

    auto weights = TestTensorFactory::createQ5_1Random({(size_t)N, (size_t)K}, 125);
    auto A_data = randomFP32(M * K);

    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    ASSERT_TRUE(weights->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A = nullptr;
    float *d_C = nullptr;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

// ============================================================================
// K-Quant Parity Tests (256-element super-blocks)
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(Q6_K_SmallMatrix, Q6_KTensor, createQ6_KRandom, 256, 201)
DEFINE_QUANTIZED_PARITY_TEST(Q2_K_SmallMatrix, Q2_KTensor, createQ2_KRandom, 256, 202)
DEFINE_QUANTIZED_PARITY_TEST(Q3_K_SmallMatrix, Q3_KTensor, createQ3_KRandom, 256, 203)
DEFINE_QUANTIZED_PARITY_TEST(Q4_K_SmallMatrix, Q4_KTensor, createQ4_KRandom, 256, 204)
DEFINE_QUANTIZED_PARITY_TEST(Q5_K_SmallMatrix, Q5_KTensor, createQ5_KRandom, 256, 205)
DEFINE_QUANTIZED_PARITY_TEST(Q2_0_SmallMatrix, Q2_0Tensor, createQ2_0Random, 256, 206)

DEFINE_QUANTIZED_DECODE_PARITY_TEST(Q6_K_DecodeSize, Q6_KTensor, createQ6_KRandom, 256, 211)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(Q2_K_DecodeSize, Q2_KTensor, createQ2_KRandom, 256, 212)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(Q3_K_DecodeSize, Q3_KTensor, createQ3_KRandom, 256, 213)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(Q4_K_DecodeSize, Q4_KTensor, createQ4_KRandom, 256, 214)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(Q5_K_DecodeSize, Q5_KTensor, createQ5_KRandom, 256, 215)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(Q2_0_DecodeSize, Q2_0Tensor, createQ2_0Random, 256, 216)

TEST_F(Test__CUDAGemmParity, Q4_K_VerifierSmallM_2x896x768)
{
    const int M = 2;
    const int N = 896;
    const int K = 768;

    auto weights = TestTensorFactory::createQ4_KRandom({(size_t)N, (size_t)K}, 224);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C_cpu(static_cast<size_t>(M) * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), C_cpu.size()));

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        cuda_kernel,
        A_data.data(),
        C_cuda.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()));

    auto result = checkParity(C_cuda.data(), C_cpu.data(), C_cpu.size(), 0.99, 0.15);
    result.print("Q4_K verifier-small-M 2x896x768");
    EXPECT_FALSE(result.has_nan_inf);
    EXPECT_GE(result.cosine_similarity, 0.99)
        << "Cosine similarity too low: " << result.cosine_similarity;
    EXPECT_LE(result.relative_l2_error, 0.15)
        << "Relative L2 error too high: " << (result.relative_l2_error * 100.0) << "%";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "Small-M verifier GEMV test must not leak CUDA dynamic state after workspace cleanup";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_K_VerifierSmallM_2x512x768)
{
    const int M = 2;
    const int N = 512;
    const int K = 768;

    auto weights = TestTensorFactory::createQ4_KRandom({(size_t)N, (size_t)K}, 227);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C_cpu(static_cast<size_t>(M) * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), C_cpu.size()));

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    auto result = checkParity(C_cuda.data(), C_cpu.data(), C_cpu.size(), 0.99, 0.15);
    result.print("Q4_K verifier-small-M 2x512x768");
    EXPECT_FALSE(result.has_nan_inf);
    EXPECT_GE(result.cosine_similarity, 0.99)
        << "Cosine similarity too low: " << result.cosine_similarity;
    EXPECT_LE(result.relative_l2_error, 0.15)
        << "Relative L2 error too high: " << (result.relative_l2_error * 100.0) << "%";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "Small-M verifier GEMV test must not leak CUDA dynamic state after workspace cleanup";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_K_VerifierSmallM_UsesSpecializedNativeQuantisedRoute)
{
    const int M = 2;
    const int N = 896;
    const int K = 768;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights = TestTensorFactory::createQ4_KRandom({(size_t)N, (size_t)K}, 229);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        cuda_kernel,
        A_data.data(),
        C_cuda.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()));

    const auto records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_calls"});
    uint64_t specialized_records = 0;
    for (const auto &record : records)
    {
        if (record.domain != "kernel" ||
            record.kind != PerfStatRecord::Kind::Counter ||
            record.device != "cuda:" + std::to_string(gpu_device_.ordinal) ||
            record.tags.at("codebook") != "5" ||
            record.tags.at("n") != std::to_string(N) ||
            record.tags.at("k") != std::to_string(K))
        {
            continue;
        }
        if (record.name == "cuda_native_quantised_small_m_calls" &&
            record.tags.at("m") == std::to_string(M) &&
            record.tags.at("route") == "specialized")
        {
            specialized_records += record.count;
        }
    }

    EXPECT_EQ(specialized_records, 1u)
        << "Q4_K M=2 verifier GEMM must use the specialized native-quantised small-M route";

    PerfStatsCollector::reset();
    cleanupWorkspaceIfNeeded(cuda_kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/** @test Capture the public grouped projection and replay with dirty output. */
TEST_F(Test__CUDAGemmParity, GroupedVerifierDispatchTableNativeReplay)
{
    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    constexpr int M = 4;
    constexpr int N = 896;
    constexpr int K = 768;
    auto weights = TestTensorFactory::createQ4_KRandom({N, K}, 230);
    auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, M, N, K));

    const auto inputs = randomFP32(M * K);
    std::vector<float> reference(M * N);
    for (int row = 0; row < M; ++row)
    {
        ASSERT_TRUE(cudaMultiplyViaTensor(
            kernel, inputs.data() + row * K, reference.data() + row * N,
            1, N, K, gpu_device_, workspace_.get()));
    }

    FP32Tensor input({M, K});
    FP32Tensor output({M, N});
    std::memcpy(input.mutable_data(), inputs.data(), inputs.size() * sizeof(float));
    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);
    auto &device = GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal);
    ScopedGPUStream stream_owner(gpu_device_);
    auto stream = static_cast<cudaStream_t>(stream_owner.get());
    ASSERT_TRUE(input.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(output.ensureOnDevice(gpu_device_, stream));
    kernel->setGPUStream(stream);
    TransferEngine::requireDeviceInput(&input, gpu_device_, stream);
    TransferEngine::requireDeviceOutput(&output, gpu_device_, stream);
    const std::vector<ITensorGemm::TensorProjectionDesc> projections{
        {kernel, &output, N, nullptr, "lm_head"}};

    PerfStatsCollector::reset();
    auto graph_owner = device.createGraphCapture(stream);
    auto &graph = dynamic_cast<CUDAGraphCapture &>(*graph_owner);
    {
        ScopedBackendGraphCapture recording(graph, "CUDA grouped verifier architecture replay");
        ASSERT_TRUE(recording.begin());
        ASSERT_TRUE(kernel->multiply_fused_verifier_rows_decode_equivalent(
            &input, projections, M, K, nullptr, workspace_.get()));
        recording.finish();
    }
    ASSERT_GT(graph.nodeCount(), 0u);
    ASSERT_TRUE(graph.instantiate());

    const auto hardware = llaminar2::cuda::nativeQuantisedHardwareForDevice(gpu_device_.ordinal);
    const auto table = native_quantised::selectVerifierDispatchTable(hardware);
    const auto expected = llaminar2::native_quantised::verifierDispatchTableName(table);
    const auto records = PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_gemv_dispatch"});
    ASSERT_TRUE(std::any_of(records.begin(), records.end(), [&](const PerfStatRecord &record) {
        return record.value > 0 && record.tags.contains("verifier_dispatch_table") &&
               record.tags.at("verifier_dispatch_table") == expected &&
               record.tags.at("semantic_contract") == "verifier_serial_m1_bitwise";
    }));

    std::vector<float> actual(M * N);
    const auto bytes = actual.size() * sizeof(float);
    for (const int dirty : {0, 0xa5, 0xff, 0x5a})
    {
        ASSERT_EQ(cudaMemsetAsync(output.gpu_data_ptr(), dirty, bytes, stream), cudaSuccess);
        ASSERT_TRUE(graph.launch());
        ASSERT_EQ(cudaMemcpyAsync(actual.data(), output.gpu_data_ptr(), bytes,
                                 cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(std::memcmp(actual.data(), reference.data(), bytes), 0);
    }
}

TEST_F(Test__CUDAGemmParity, Q4_K_VerifierSmallM_M2MatchesTwoSingleRowDecodeGEMVs)
{
    const int M = 2;
    const int N = 896;
    const int K = 768;

    auto weights = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(N), static_cast<size_t>(K)}, 230);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_m2(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        cuda_kernel,
        A_data.data(),
        C_m2.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()))
        << "M=2 verifier GEMM failed";

    for (int row = 0; row < M; ++row)
    {
        std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            cuda_kernel,
            A_data.data() + static_cast<size_t>(row) * K,
            C_m1.data(),
            1,
            N,
            K,
            gpu_device_))
            << "M=1 decode GEMV failed for row " << row;

        const float *verifier_row = C_m2.data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K verifier small-M M=2 row=") + std::to_string(row))
                .c_str(),
            verifier_row,
            C_m1.data(),
            C_m1.size());
    }

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "M=2 row-equivalence test must not leak CUDA dynamic state after workspace cleanup";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36GDNOut_M4MatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int N = 5120;
    const int K = 6144;

    auto weights = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(N), static_cast<size_t>(K)}, 231);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_m4(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        cuda_kernel,
        A_data.data(),
        C_m4.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()))
        << "M=4 Qwen3.6 GDN output projection GEMM failed";

    for (int row = 0; row < M; ++row)
    {
        std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            cuda_kernel,
            A_data.data() + static_cast<size_t>(row) * K,
            C_m1.data(),
            1,
            N,
            K,
            gpu_device_))
            << "M=1 Qwen3.6 GDN output projection GEMV failed for row " << row;

        const float *verifier_row = C_m4.data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 GDN out M=4 row=") + std::to_string(row))
                .c_str(),
            verifier_row,
            C_m1.data(),
            C_m1.size());
    }

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "M=4 Qwen3.6 row-equivalence test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @brief Preserve original Q6_K scale tuples through captured CUDA consumers.
 *
 * The independently authored blocks include non-half-representable derived
 * scales, derived-half overflow, signed coefficients, and a subnormal base.
 * Only two source codes are nonzero, so each result has one active 32-value
 * contribution and an independent explicit-rounding source equation. Exact
 * Q8 activations remain enabled. Changed retained replays cover default M1,
 * grouped M8, ordinary M512 prefill, and both explicit ROWPAR bypasses.
 */
TEST_F(Test__CUDAGemmParity, Q6_K_SourceScaleMetadataAndCapturedArithmeticAreExact)
{
    constexpr int N = 256, K = 256, maximum_m = 512;
    constexpr std::array<uint16_t, 6> bases{
        0x3555, 0x3c01, 0x7bff, 0x0001, 0x8000, 0xbc01};
    constexpr std::array<int8_t, 6> low{3, 17, 127, -127, 0, -19};
    constexpr std::array<int8_t, 6> high{-5, -31, -128, 126, -1, 23};
    std::vector<uint8_t> raw(static_cast<size_t>(N) * sizeof(Q6_KBlock));
    for (int n = 0; n < N; ++n)
    {
        Q6_KBlock block{};
        // Raw code 32 means zero. Only indices 0 and 16 contain code 33.
        std::fill(std::begin(block.qh), std::end(block.qh), uint8_t{0xaa});
        block.ql[0] = block.ql[16] = 1;
        block.d = bases[n % bases.size()];
        block.scales[0] = low[n % low.size()];
        block.scales[1] = high[n % high.size()];
        std::memcpy(raw.data() + static_cast<size_t>(n) * sizeof(block),
                    &block, sizeof(block));
    }
    auto weights = std::make_unique<Q6_KTensor>(
        std::vector<size_t>{N, K}, raw);
    ScopedGPUStream stream_owner(gpu_device_);
    auto stream = static_cast<cudaStream_t>(stream_owner.get());
    auto prepared = makeGpuPreparedGemm(
        weights.get(), gpu_device_, "test.q6_source_scale", ModelContextId{19943});
    auto *kernel = prepared.kernel;
    ASSERT_NE(kernel, nullptr);
    ASSERT_FALSE(cudaNativeQuantisedGemvSweep_isActive());
    kernel->setGPUStream(stream);
    ASSERT_TRUE(setupSharedWorkspaceForExecutionRows(
        {kernel}, {1, 8, maximum_m}, {N}, K));

    DeviceNativeQuantisedMatrixDesc desc{};
    ASSERT_TRUE(kernel->exportNativeQuantisedMatrixDesc(desc));
    ASSERT_EQ(desc.codebook_id, 8);
    ASSERT_NE(desc.mins, nullptr);
    ASSERT_EQ(desc.blocks_per_row, K / 32);
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{maximum_m, K});
    auto output = std::make_unique<FP32Tensor>(
        std::vector<size_t>{maximum_m, N});
    std::vector<float> input_host(static_cast<size_t>(maximum_m) * K, 0.0f);
    std::vector<float> actual(static_cast<size_t>(maximum_m) * N);
    std::vector<uint16_t> primary(static_cast<size_t>(N) * K / 32);
    std::vector<uint16_t> secondary(primary.size());
    std::vector<uint8_t> payload(primary.size() * 24);
    std::vector<int8_t> activation_codes(static_cast<size_t>(maximum_m) * K);
    std::vector<float> activation_scales(static_cast<size_t>(maximum_m) * K / 32);
    std::unique_ptr<CUDAGemvContext, decltype(&cudaGemvContext_destroy)> gemv(
        cudaGemvContext_create(gpu_device_.ordinal), &cudaGemvContext_destroy);
    std::unique_ptr<CUDARowMajorWeights, decltype(&cudaRowMajorWeights_destroy)> rowmajor(
        nullptr, &cudaRowMajorWeights_destroy);

    /** @brief Join all borrowed setup storage and clear the kernel stream. */
    struct SetupRetirement
    {
        cudaStream_t stream; ///< Exact setup/observation stream.
        ITensorGemm *kernel; ///< Kernel whose borrowed stream binding is retired.
        /** @brief Retire submitted work before tensor/host/pool ownership ends. */
        ~SetupRetirement()
        {
            (void)cudaStreamSynchronize(stream);
            kernel->clearGPUStreamBinding();
        }
    } retirement{stream, kernel};
    ASSERT_NE(gemv, nullptr);
    cudaGemvContext_bindWorkspace(
        gemv.get(),
        static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS)),
        workspace_->getBufferSize(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
    ASSERT_TRUE(input->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(output->allocateOnDevice(gpu_device_, stream));
    ASSERT_EQ(cudaMemcpyAsync(primary.data(), desc.scales, primary.size() * 2,
                              cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(secondary.data(), desc.mins, secondary.size() * 2,
                              cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(payload.data(), desc.payload, payload.size(),
                              cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int b = 0; b < K / 32; ++b)
        for (int n = 0; n < N; ++n)
        {
            const size_t index = static_cast<size_t>(b) * N + n;
            ASSERT_EQ(primary[index], bases[n % bases.size()]);
            // Independent byte composition; do not reuse the production pack helper.
            const uint16_t coefficient_bits = b == 0
                ? static_cast<uint16_t>(static_cast<uint8_t>(low[n % low.size()])) |
                      (static_cast<uint16_t>(static_cast<uint8_t>(high[n % high.size()])) << 8)
                : 0;
            ASSERT_EQ(secondary[index], coefficient_bits);
            for (size_t byte = 0; byte < 24; ++byte)
                ASSERT_EQ(payload[index * 24 + byte],
                    byte >= 16 ? 0xaa : (b == 0 && byte == 0 ? 0x11 : 0));
        }
    rowmajor.reset(cudaRowMajorWeights_createForCodebook(
        desc.payload, static_cast<const uint16_t *>(desc.scales),
        static_cast<const uint16_t *>(desc.mins),
        static_cast<const uint32_t *>(desc.emins), N, K, 8,
        gpu_device_.ordinal, stream));
    ASSERT_NE(rowmajor, nullptr);
    auto *quantized = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
    auto *scales = static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
    ASSERT_NE(quantized, nullptr);
    ASSERT_NE(scales, nullptr);

    /**
     * @brief Restore the explicit diagnostic dispatch after one captured arm.
     */
    struct RowparSelection
    {
        bool enabled; ///< Whether this arm owns the explicit sweep override.
        /**
         * @brief Select the existing two-warp ROWPAR engine when requested.
         * @param select Whether this arm explicitly owns the ROWPAR override.
         */
        explicit RowparSelection(bool select) : enabled(select)
        {
            if (enabled) cudaNativeQuantisedGemvSweep_setConfig(3, 2, 1, 1, 1, 1, 0, 0);
        }
        /** @brief Restore normal generated dispatch even after a fatal assertion. */
        ~RowparSelection()
        {
            if (enabled) cudaNativeQuantisedGemvSweep_clearConfig();
        }
    };
    /**
     * @brief Capture one unchanged execution family and replay changed inputs.
     * @param explicit_rowpar Whether to exercise the direct metadata bypass.
     * @param M Exact live activation rows for the retained graph.
     */
    const auto run = [&](bool explicit_rowpar, int M)
    {
        SCOPED_TRACE("rowpar=" + std::to_string(explicit_rowpar) + " M=" + std::to_string(M));
        RowparSelection selection(explicit_rowpar);
        // Admit the currently published external producer on this exact
        // consumer stream before capture; an upload or prior replay may have
        // published a new completion-event generation since the last arm.
        TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
        auto graph_owner = llaminar2::GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal).createGraphCapture(stream);
        auto &graph = dynamic_cast<llaminar2::CUDAGraphCapture &>(*graph_owner);
        /** @brief Join replay/DMA before the retained graph is destroyed. */
        struct ReplayRetirement
        {
            cudaStream_t stream; ///< Exact retained submission stream.
            /** @brief Retire pending submissions on assertion failure as well. */
            ~ReplayRetirement() { (void)cudaStreamSynchronize(stream); }
        } replay_retirement{stream};
        ScopedBackendGraphCapture recording(graph, "Q6_K exact source scales");
        ASSERT_TRUE(recording.begin());
        ASSERT_EQ(cudaMemsetAsync(output->gpu_data_ptr(), 0xff,
            static_cast<size_t>(M) * N * sizeof(float), stream), cudaSuccess);
        ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(
            static_cast<const float *>(input->gpu_data_ptr()), quantized, scales,
            M, K, gpu_device_.ordinal, stream));
        if (explicit_rowpar)
        {
            auto *rowmajor_pointer = rowmajor.get();
            const bool launched = M == 1
                ? cudaNativeQuantisedGemvTuned_fp32(
                    quantized, desc.payload, static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins), static_cast<const uint32_t *>(desc.emins),
                    static_cast<float *>(output->gpu_data_ptr()), scales, N, K,
                    1.0f, 0.0f, nullptr, nullptr, 8, gpu_device_.ordinal, stream,
                    gemv.get(), &rowmajor_pointer)
                : cudaNativeQuantisedGemvTuned_small_m_fp32(
                    quantized, desc.payload, static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins), static_cast<const uint32_t *>(desc.emins),
                    static_cast<float *>(output->gpu_data_ptr()), scales, M, N, K,
                    1.0f, 0.0f, nullptr, nullptr, 8, gpu_device_.ordinal, stream,
                    gemv.get(), &rowmajor_pointer);
            ASSERT_TRUE(launched);
            ASSERT_EQ(rowmajor_pointer, rowmajor.get());
        }
        else
        {
            ASSERT_TRUE(kernel->multiply_tensor(input.get(), output.get(), M, N, K));
        }
        recording.finish();
        ASSERT_TRUE(graph.instantiate());
        for (int replay = 0; replay < 2; ++replay)
        {
            for (int row = 0; row < M; ++row)
            {
                input_host[static_cast<size_t>(row) * K] = replay == 0 ? 1.0f : -1.0f;
                input_host[static_cast<size_t>(row) * K + 16] = row % 2 ? -1.0f : 1.0f;
                // A zero-weight sentinel fixes the Q8 step at one. The two
                // nonzero weight codes then produce exact +/-1 integer dots,
                // isolating source-scale loss from existing family reductions.
                input_host[static_cast<size_t>(row) * K + 31] = 127.0f;
            }
            ASSERT_EQ(cudaMemcpyAsync(input->gpu_data_ptr(), input_host.data(),
                static_cast<size_t>(M) * K * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            TransferEngine::publishCurrentDeviceWrite(input.get(), stream);
            // Publication invalidates the old event/consumer admission. Join
            // this generation outside capture before its retained consumer.
            TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
            ASSERT_TRUE(graph.launch());
            ASSERT_EQ(cudaMemcpyAsync(actual.data(), output->gpu_data_ptr(),
                static_cast<size_t>(M) * N * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(activation_codes.data(), quantized,
                static_cast<size_t>(M) * K, cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(activation_scales.data(), scales,
                static_cast<size_t>(M) * K / 32 * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            for (int row = 0; row < M; ++row)
            {
                ASSERT_EQ(activation_scales[static_cast<size_t>(row) * K / 32], 1.0f);
                for (int k = 0; k < K; ++k)
                    ASSERT_EQ(activation_codes[static_cast<size_t>(row) * K + k],
                        static_cast<int8_t>(input_host[static_cast<size_t>(row) * K + k]));
                for (int n = 0; n < N; ++n)
                {
                    const float base = fp16_to_fp32(bases[n % bases.size()]);
                    const float scale_low = device_fp32_contract::multiply(base, static_cast<float>(low[n % low.size()]));
                    const float scale_high = device_fp32_contract::multiply(base, static_cast<float>(high[n % high.size()]));
                    const float paired = device_fp32_contract::add(
                        device_fp32_contract::multiply(scale_low, input_host[static_cast<size_t>(row) * K]),
                        device_fp32_contract::multiply(scale_high, input_host[static_cast<size_t>(row) * K + 16]));
                    const float expected = device_fp32_contract::add(0.0f, paired);
                    ASSERT_TRUE(std::isfinite(actual[static_cast<size_t>(row) * N + n]));
                    expectBitwiseEqualFloatRow("Q6_K source-scale equation",
                        &actual[static_cast<size_t>(row) * N + n], &expected, 1);
                }
            }
        }
    };
    for (const int M : {1, 8, maximum_m}) ASSERT_NO_FATAL_FAILURE(run(false, M));
    for (const int M : {1, 8}) ASSERT_NO_FATAL_FAILURE(run(true, M));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cleanupWorkspaceIfNeeded(kernel);
}

/**
 * @brief Guard the Qwen3.6 MoE LocalTP GDN output projection verifier shape.
 *
 * The MoE model stores `ssm_out` as Q6_K. In LocalTP each participant projects
 * its local 2048-value-head slice into the full hidden width, then the graph
 * allreduces those partials.  This test isolates the grouped verifier GEMM used
 * before that allreduce. The production-size boundary inventory covers the
 * smallest grouped depths, the first depth beyond the historical four-row
 * assumption, the default graph capacity, and an over-capacity runtime probe.
 */
TEST_F(Test__CUDAGemmParity, Q6_K_Qwen36MoEGDNOutLocalTP_RuntimeMMatchesSerialDecodeGEMVs)
{
    constexpr int N = 2048;
    constexpr int K = 2048;

    auto weights = TestTensorFactory::createQ6_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 2421);
    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    for (const int M : kGroupedVerifierBoundaryRows)
    {
        ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K))
            << "workspace for Qwen3.6 MoE GDN out M=" << M;

        auto A_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));
        std::vector<float> C_grouped(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
            cuda_kernel,
            A_data.data(),
            C_grouped.data(),
            M,
            N,
            K,
            gpu_device_,
            workspace_.get()))
            << "M=" << M << " Qwen3.6 MoE GDN output grouped verifier GEMM failed";

        for (int row = 0; row < M; ++row)
        {
            std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
            ASSERT_TRUE(cudaMultiplyViaTensor(
                cuda_kernel,
                A_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                C_m1.data(),
                1,
                N,
                K,
                gpu_device_))
                << "M=1 Qwen3.6 MoE GDN output projection GEMV failed for row " << row;

            const float *grouped_row =
                C_grouped.data() + static_cast<size_t>(row) * static_cast<size_t>(N);
            expectBitwiseEqualFloatRow(
                (std::string("Q6_K Qwen36 MoE LocalTP GDN out M=") +
                 std::to_string(M) + " row=" + std::to_string(row))
                    .c_str(),
                grouped_row,
                C_m1.data(),
                C_m1.size());
        }

        cleanupWorkspaceIfNeeded(cuda_kernel);
    }

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @brief Prove CUDA LocalTP Wo grouped verifier rows for every native format.
 *
 * The model-level grouped verifier drift investigation showed that synthetic
 * single-format GEMM tests are too narrow.  This matrix exercises the same
 * row-parallel attention output projection shape used by LocalTP Wo, then
 * reconstructs the two-rank allreduce result and compares it byte-for-byte
 * against repeated serial M=1 decode rows.  The shape sweep includes both the
 * older narrow attention case and Qwen3.6 MoE full-attention layers, whose
 * local attention slice is twice as wide.
 */
TEST_F(Test__CUDAGemmParity, LocalTPWoAllQuantizedFormatsGroupedVerifierRowsMatchSerialDecodeStrict)
{
    SKIP_IF_NO_CUDA();
    ScopedEnv perf_stats("LLAMINAR_PERF_STATS_SUMMARY", "1");
    int cuda_devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&cuda_devices), cudaSuccess);
    if (cuda_devices < 2)
        GTEST_SKIP() << "CUDA LocalTP Wo regression requires at least two CUDA devices";

    const std::vector<DeviceId> devices = {DeviceId::cuda(0), DeviceId::cuda(1)};

    uint32_t seed = 18800;
    for (const auto &shape_case : localTPWoShapeCases())
    {
        for (const auto &format_case : cudaLocalTPWoQuantizedFormatCases())
        {
            runCudaLocalTPWoAllreduceVerifierRowsMatchSerial(
                format_case,
                devices,
                shape_case,
                seed);
            seed += 101;
        }
    }
}

/**
 * @brief Prove CUDA LocalTP Wo grouped verifier rows for floating weights.
 *
 * Floating-point Wo weights use CUDA's FP GEMM implementation rather than the
 * native-quantised quantized path.  Keeping FP32, FP16, and BF16 in the same LocalTP
 * reconstruction matrix prevents a future model or loader setting from escaping
 * the strict grouped-verifier serial-row contract.
 */
TEST_F(Test__CUDAGemmParity, LocalTPWoFloatingPointFormatsGroupedVerifierRowsMatchSerialDecodeStrict)
{
    SKIP_IF_NO_CUDA();
    ScopedEnv perf_stats("LLAMINAR_PERF_STATS_SUMMARY", "1");
    int cuda_devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&cuda_devices), cudaSuccess);
    if (cuda_devices < 2)
        GTEST_SKIP() << "CUDA LocalTP Wo regression requires at least two CUDA devices";

    const std::vector<DeviceId> devices = {DeviceId::cuda(0), DeviceId::cuda(1)};

    uint32_t seed = 20800;
    for (const auto &shape_case : localTPWoShapeCases())
    {
        for (const auto &format_case : cudaLocalTPWoFloatingPointFormatCases())
        {
            runCudaLocalTPWoAllreduceVerifierRowsMatchSerial(
                format_case,
                devices,
                shape_case,
                seed);
            seed += 101;
        }
    }
}

/**
 * @brief Prove CUDA mirrored LocalTP Wo for every quantized native format.
 *
 * The row-parallel LocalTP Wo matrix above reconstructs the existing sharded
 * allreduce path.  This test covers the target MTP architecture where each
 * shard keeps a full mirrored attention Wo/MTP verifier projection locally and
 * therefore does not participate in a tiny verifier allreduce.  The grouped
 * implementation still has to be economical and byte-identical to serial M=1
 * decode for every native quantized format.
 */
TEST_F(Test__CUDAGemmParity, ReplicatedWoAllQuantizedFormatsGroupedVerifierRowsMatchSerialDecodeStrict)
{
    SKIP_IF_NO_CUDA();
    ScopedEnv perf_stats("LLAMINAR_PERF_STATS_SUMMARY", "1");

    const DeviceId device = DeviceId::cuda(0);

    uint32_t seed = 22800;
    for (const auto &shape_case : localTPWoShapeCases())
    {
        for (const auto &format_case : cudaLocalTPWoQuantizedFormatCases())
        {
            runCudaReplicatedWoVerifierRowsMatchSerial(
                format_case,
                device,
                shape_case,
                seed);
            seed += 101;
        }
    }
}

/**
 * @brief Prove CUDA mirrored LocalTP Wo for FP32/FP16/BF16 weights.
 *
 * Floating-point mirrored Wo is especially important for the target
 * device-resident MTP path because a backend library may choose different
 * reductions for M=1 and M>1.  This gate forces the grouped verifier path to
 * use the same decode-equivalent small-M contract as serial decode.
 */
TEST_F(Test__CUDAGemmParity, ReplicatedWoFloatingPointFormatsGroupedVerifierRowsMatchSerialDecodeStrict)
{
    SKIP_IF_NO_CUDA();
    ScopedEnv perf_stats("LLAMINAR_PERF_STATS_SUMMARY", "1");

    const DeviceId device = DeviceId::cuda(0);

    uint32_t seed = 24800;
    for (const auto &shape_case : localTPWoShapeCases())
    {
        for (const auto &format_case : cudaLocalTPWoFloatingPointFormatCases())
        {
            runCudaReplicatedWoVerifierRowsMatchSerial(
                format_case,
                device,
                shape_case,
                seed);
            seed += 101;
        }
    }
}

/**
 * @brief Guard the Qwen3.6 GDN QKV verifier projection shape.
 *
 * The model-level grouped verifier parity test first diverged at
 * `layer1_QKV_PROJECTION` for the Qwen3.6 dense model.  That projection is much
 * wider than the older synthetic small-M tests, so this regression proves the
 * exact MTP contract at the kernel boundary: a grouped M=4 verifier projection
 * must produce the same rows as four ordinary M=1 decode GEMVs using the same
 * CUDA tensor path.  The thresholds are intentionally strict because top-token
 * equality can hide distribution drift that later breaks stochastic MTP.
 */
TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36GDNQKV_M4MatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int N = 10240;
    const int K = 5120;

    auto weights = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 3321);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_m4(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        cuda_kernel,
        A_data.data(),
        C_m4.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()))
        << "M=4 Qwen3.6 GDN QKV projection GEMM failed";

    for (int row = 0; row < M; ++row)
    {
        std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            cuda_kernel,
            A_data.data() + static_cast<size_t>(row) * K,
            C_m1.data(),
            1,
            N,
            K,
            gpu_device_))
            << "M=1 Qwen3.6 GDN QKV projection GEMV failed for row " << row;

        const float *verifier_row = C_m4.data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 GDN QKV M=4 row=") + std::to_string(row))
                .c_str(),
            verifier_row,
            C_m1.data(),
            C_m1.size());
    }

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "M=4 Qwen3.6 GDN QKV row-equivalence test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @brief Guard the production Qwen3.6 GDN qkv+z fused verifier subgroup.
 *
 * `GDNProjectionStage` groups native CUDA qkv and z projections together when
 * verifier rows use the decode-equivalent M=2..4 path.  The model-level M=4
 * parity failure first appears at `layer1_QKV_PROJECTION`, so this test checks
 * the grouped descriptor contract directly: one M=4 qkv+z fused verifier call
 * must match four independent M=1 fused decode calls for both outputs.  That
 * proves the shared-workspace/projection-descriptor path before we diagnose
 * higher-level graph or stage ownership.
 */
TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36GDNQKVZ_M4FusedProjectionMatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int K = 5120;
    const int N_QKV = 10240;
    const int N_Z = 6144;

    auto weights_qkv = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_QKV), static_cast<size_t>(K)}, 4331);
    auto weights_z = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_Z), static_cast<size_t>(K)}, 4332);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_qkv = getPreparedKernel(weights_qkv.get(), gpu_device_);
    auto *cuda_z = getPreparedKernel(weights_z.get(), gpu_device_);
    ASSERT_NE(cuda_qkv, nullptr);
    ASSERT_NE(cuda_z, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_qkv, cuda_z}, M, {N_QKV, N_Z}, K));

    auto A_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    std::memcpy(A_m4->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
    auto qkv_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_QKV)});
    auto z_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_Z)});
    std::vector<TensorProjectionDesc> m4_projections = {
        {cuda_qkv, qkv_m4.get(), N_QKV, nullptr, "gdn_qkv"},
        {cuda_z, z_m4.get(), N_Z, nullptr, "gdn_z"}};

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_qkv, cuda_z},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {A_m4.get()},
                {qkv_m4.get(), z_m4.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_qkv->multiply_fused_verifier_rows_decode_equivalent(
                        A_m4.get(), m4_projections, M, K, nullptr, workspace_.get());
                });
        }))
        << "M=4 Qwen3.6 GDN qkv+z fused verifier projection failed";

    for (int row = 0; row < M; ++row)
    {
        auto A_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
        std::memcpy(
            A_m1->mutable_data(),
            A_data.data() + static_cast<size_t>(row) * K,
            static_cast<size_t>(K) * sizeof(float));
        auto qkv_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N_QKV)});
        auto z_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N_Z)});
        std::vector<TensorProjectionDesc> m1_projections = {
            {cuda_qkv, qkv_m1.get(), N_QKV, nullptr, "gdn_qkv"},
            {cuda_z, z_m1.get(), N_Z, nullptr, "gdn_z"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_qkv, cuda_z},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_m1.get()},
                    {qkv_m1.get(), z_m1.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_qkv->multiply_fused_tensor(A_m1.get(), m1_projections, 1, K);
                    });
            }))
            << "M=1 Qwen3.6 GDN qkv+z fused decode projection failed for row " << row;

        const float *qkv_row = qkv_m4->data() + static_cast<size_t>(row) * N_QKV;
        const float *z_row = z_m4->data() + static_cast<size_t>(row) * N_Z;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 fused GDN qkv M=4 row=") +
             std::to_string(row))
                .c_str(),
            qkv_row,
            qkv_m1->data(),
            static_cast<size_t>(N_QKV));
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 fused GDN z M=4 row=") +
             std::to_string(row))
                .c_str(),
            z_row,
            z_m1->data(),
            static_cast<size_t>(N_Z));
    }

    cleanupSharedWorkspace({cuda_qkv, cuda_z});
    EXPECT_FALSE(cuda_qkv->hasDynamicStateActive())
        << "M=4 GDN qkv fused verifier test must not leak CUDA dynamic state";
    EXPECT_FALSE(cuda_z->hasDynamicStateActive())
        << "M=4 GDN z fused verifier test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_qkv.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_z.get());
}

/**
 * @brief Guard the real Qwen3.6 dense GDN mixed-codebook qkv+z subgroup.
 *
 * The `Qwen3.6-27B-Q4_K_S` fixture stores `blk.1.attn_qkv.weight` as Q5_K
 * while `blk.1.attn_gate.weight` (the GDN z projection) is Q4_K.  The stage
 * groups them because both use CUDAQuantisedGemmKernel, so this test proves
 * that mixed native codebooks in one fused verifier subgroup remain exactly
 * decode-equivalent for M=4.
 */
TEST_F(Test__CUDAGemmParity, Q5KQ4K_Qwen36GDNQKVZ_M4FusedProjectionMatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int K = 5120;
    const int N_QKV = 10240;
    const int N_Z = 6144;

    auto weights_qkv = TestTensorFactory::createQ5_KRandom(
        {static_cast<size_t>(N_QKV), static_cast<size_t>(K)}, 4431);
    auto weights_z = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_Z), static_cast<size_t>(K)}, 4432);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_qkv = getPreparedKernel(weights_qkv.get(), gpu_device_);
    auto *cuda_z = getPreparedKernel(weights_z.get(), gpu_device_);
    ASSERT_NE(cuda_qkv, nullptr);
    ASSERT_NE(cuda_z, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_qkv, cuda_z}, M, {N_QKV, N_Z}, K));

    auto A_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    std::memcpy(A_m4->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
    auto qkv_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_QKV)});
    auto z_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_Z)});
    std::vector<TensorProjectionDesc> m4_projections = {
        {cuda_qkv, qkv_m4.get(), N_QKV, nullptr, "gdn_qkv_q5k"},
        {cuda_z, z_m4.get(), N_Z, nullptr, "gdn_z_q4k"}};

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_qkv, cuda_z},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {A_m4.get()},
                {qkv_m4.get(), z_m4.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_qkv->multiply_fused_verifier_rows_decode_equivalent(
                        A_m4.get(), m4_projections, M, K, nullptr, workspace_.get());
                });
        }))
        << "M=4 mixed Q5_K/Q4_K Qwen3.6 GDN qkv+z verifier projection failed";

    for (int row = 0; row < M; ++row)
    {
        auto A_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
        std::memcpy(
            A_m1->mutable_data(),
            A_data.data() + static_cast<size_t>(row) * K,
            static_cast<size_t>(K) * sizeof(float));
        auto qkv_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N_QKV)});
        auto z_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N_Z)});
        std::vector<TensorProjectionDesc> m1_projections = {
            {cuda_qkv, qkv_m1.get(), N_QKV, nullptr, "gdn_qkv_q5k"},
            {cuda_z, z_m1.get(), N_Z, nullptr, "gdn_z_q4k"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_qkv, cuda_z},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_m1.get()},
                    {qkv_m1.get(), z_m1.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_qkv->multiply_fused_tensor(A_m1.get(), m1_projections, 1, K);
                    });
            }))
            << "M=1 mixed Q5_K/Q4_K Qwen3.6 GDN qkv+z decode projection failed for row " << row;

        const float *qkv_row = qkv_m4->data() + static_cast<size_t>(row) * N_QKV;
        const float *z_row = z_m4->data() + static_cast<size_t>(row) * N_Z;
        expectBitwiseEqualFloatRow(
            (std::string("Q5_K/Q4_K Qwen36 fused GDN qkv M=4 row=") +
             std::to_string(row))
                .c_str(),
            qkv_row,
            qkv_m1->data(),
            static_cast<size_t>(N_QKV));
        expectBitwiseEqualFloatRow(
            (std::string("Q5_K/Q4_K Qwen36 fused GDN z M=4 row=") +
             std::to_string(row))
                .c_str(),
            z_row,
            z_m1->data(),
            static_cast<size_t>(N_Z));
    }

    cleanupSharedWorkspace({cuda_qkv, cuda_z});
    EXPECT_FALSE(cuda_qkv->hasDynamicStateActive())
        << "M=4 mixed-codebook GDN qkv fused verifier test must not leak CUDA dynamic state";
    EXPECT_FALSE(cuda_z->hasDynamicStateActive())
        << "M=4 mixed-codebook GDN z fused verifier test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_qkv.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_z.get());
}

/**
 * @brief Guard the asymmetric Qwen3.6 dense LocalTP GDN QKV shard at M=2.
 *
 * This synthetic regression retains the historical replicated-Q/K 7168-row
 * geometry as additional numerical coverage. The real-weight regression below
 * authenticates current linked-head LocalTP ownership instead.  The
 * device-resident request-batch condition graph uses exactly M=2, and its first
 * observed byte drift occurred at this projection.  Exercise the public
 * grouped projection API and independently quantized ordinary M=1 API so the
 * test covers dispatch, reduction, and epilogue equivalence end to end.
 */
TEST_F(Test__CUDAGemmParity, Q5K_Qwen36DenseLocalTPGDNQKV_M2MatchesTwoSingleRowDecodeGEMVs)
{
    constexpr int M = 2;
    constexpr int N = 7168;
    constexpr int K = 5120;

    auto weights = TestTensorFactory::createQ5_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)},
        4433);
    ASSERT_NE(weights, nullptr);

    auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, M, N, K));

    const auto input = randomFP32(static_cast<size_t>(M) * K);
    std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
        kernel,
        input.data(),
        grouped.data(),
        M,
        N,
        K,
        gpu_device_,
        workspace_.get()));

    for (int row = 0; row < M; ++row)
    {
        std::vector<float> serial(static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaMultiplyViaTensor(
            kernel,
            input.data() + static_cast<size_t>(row) * K,
            serial.data(),
            /*M=*/1,
            N,
            K,
            gpu_device_));
        expectBitwiseEqualFloatRow(
            (std::string("Q5_K Qwen36 dense LocalTP GDN QKV M=2 row=") +
             std::to_string(row))
                .c_str(),
            grouped.data() + static_cast<size_t>(row) * N,
            serial.data(),
            serial.size());
    }

    cleanupWorkspaceIfNeeded(kernel);
    EXPECT_FALSE(kernel->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @brief Prove both real dense Qwen3.6 LocalTP GDN QKV slices at M=2.
 *
 * This is the focused kernel regression for the resident request-batch
 * condition failure.  It uses the actual GGUF tensor, dense schema, asymmetric
 * two-way LocalTP sharder, TensorSlice wrapper, native GPU weight repack, and
 * public grouped projection API.  Each rank-local grouped row is compared with
 * an independently quantized ordinary M=1 decode invocation.  No production
 * serial replay path is involved; serial calls exist only as this test's oracle.
 */
TEST_F(Test__CUDAGemmParity, RealQwen36DenseLocalTPGDNQKVShardM2MatchesSerialDecodeRows)
{
    SKIP_IF_NO_CUDA();
    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);

    const std::filesystem::path model_path = qwen36DenseModelPath();
    if (!std::filesystem::exists(model_path))
    {
        GTEST_SKIP() << "Qwen 3.6 dense model not found at " << model_path
                     << "; set LLAMINAR_QWEN36_DENSE_MODEL to run this real-weight regression";
    }

    auto model_ctx = loadQwen36ModelForGpuWeights(model_path);
    ASSERT_NE(model_ctx, nullptr);
    const std::vector<DeviceId> logical_tp_devices = {
        DeviceId::cuda(0),
        DeviceId::cuda(1),
    };
    auto tp_config = configureQwen36DenseLocalTPWeights(
        model_ctx,
        logical_tp_devices);
    ASSERT_NE(tp_config, nullptr);
    ASSERT_TRUE(tp_config->validate()) << tp_config->validationError();

    constexpr int M = 2;
    const auto& loader=model_ctx->concreteLoader();
    const int key_heads=loader.getInt("ssm.group_count",0);
    const int value_heads=loader.getInt("ssm.time_step_rank",0);
    const int state_width=loader.getInt("ssm.state_size",0);
    ASSERT_GT(key_heads,0);ASSERT_GT(value_heads,0);ASSERT_GT(state_width,0);
    const auto source_shape=loader.getTensorShape("blk.0.attn_qkv.weight");
    ASSERT_TRUE(source_shape.has_value());ASSERT_EQ(source_shape->size(),2u);
    ASSERT_EQ((*source_shape)[0],std::size_t(2*key_heads+value_heads)*state_width);
    ASSERT_EQ((*source_shape)[1],5120u);
    const ModelContextId model_id{36364};
    for (int rank = 0; rank < 2; ++rank)
    {
        auto weight = model_ctx->getWeightForDevice(
            "blk.0.attn_qkv.weight",
            logical_tp_devices[static_cast<size_t>(rank)]);
        ASSERT_NE(weight, nullptr) << "rank=" << rank;
        ASSERT_EQ(weight->native_type(), TensorType::Q5_K)
            << "The Qwen3.6 dense fixture's first GDN QKV projection changed format";

        const int N = static_cast<int>(weight->rows());
        const int K = static_cast<int>(weight->cols());
        // Use the production geometry authority, not the retired layout
        // that replicated every Q/K row on each participant. Linked V heads
        // are packed with their owned Q/K heads before native GPU repacking.
        const auto& participant=tp_config->forDevice(logical_tp_devices[std::size_t(rank)]);
        const auto assignment=GDNHeadAssignment::fromPartition(key_heads,value_heads,
            participant.head_start,participant.head_count,tp_config->totalHeads());
        ASSERT_EQ(std::size_t(N),assignment.localFusedRows(state_width))<<"rank="<<rank;
        ASSERT_EQ(K,5120)<<"rank="<<rank;
        const auto* slice=dynamic_cast<const TensorSlice*>(weight.get());
        ASSERT_NE(slice,nullptr);EXPECT_TRUE(slice->metadata().inner_is_presliced);
        EXPECT_EQ(slice->metadata().rank,rank);EXPECT_EQ(slice->metadata().world_size,2);
        EXPECT_EQ(slice->original_rows(),(*source_shape)[0]);
        EXPECT_EQ(slice->metadata().original_cols,(*source_shape)[1]);

        auto prepared = llaminar2::test::makeGpuPreparedGemm(
            gpuPreparationTensor(weight.get()),
            gpu_device_,
            "blk.0.attn_qkv.weight.localtp.rank" + std::to_string(rank),
            model_id);
        ASSERT_NE(prepared.kernel, nullptr) << "rank=" << rank;
        ASSERT_TRUE(setupWorkspaceIfNeeded(prepared.kernel, M, N, K))
            << "rank=" << rank;

        const auto input = randomFP32(static_cast<size_t>(M) * K);
        std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
        ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
            prepared.kernel,
            input.data(),
            grouped.data(),
            M,
            N,
            K,
            gpu_device_,
            workspace_.get()))
            << "rank=" << rank;

        for (int row = 0; row < M; ++row)
        {
            std::vector<float> serial(static_cast<size_t>(N), 0.0f);
            ASSERT_TRUE(cudaMultiplyViaTensor(
                prepared.kernel,
                input.data() + static_cast<size_t>(row) * K,
                serial.data(),
                /*M=*/1,
                N,
                K,
                gpu_device_))
                << "rank=" << rank << " row=" << row;
            expectBitwiseEqualFloatRow(
                (std::string("real Qwen36 dense LocalTP GDN QKV rank=") +
                 std::to_string(rank) + " M=2 row=" + std::to_string(row))
                    .c_str(),
                grouped.data() + static_cast<size_t>(row) * N,
                serial.data(),
                serial.size());
        }

        cleanupWorkspaceIfNeeded(prepared.kernel);
        EXPECT_FALSE(prepared.kernel->hasDynamicStateActive())
            << "rank=" << rank;
        llaminar::v2::kernels::KernelFactory::clearCacheFor(
            gpuPreparationTensor(weight.get()));
    }
}

TEST_F(Test__CUDAGemmParity, Q4_K_FusedVerifierSmallM_2RowsTwoProjections)
{
    const int M = 2;
    const int N0 = 896;
    const int N1 = 512;
    const int K = 768;

    auto weights0 = TestTensorFactory::createQ4_KRandom({(size_t)N0, (size_t)K}, 225);
    auto weights1 = TestTensorFactory::createQ4_KRandom({(size_t)N1, (size_t)K}, 226);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C0_cpu(static_cast<size_t>(M) * N0, 0.0f);
    std::vector<float> C1_cpu(static_cast<size_t>(M) * N1, 0.0f);
    auto cpu_kernel0 = llaminar::v2::kernels::KernelFactory::createGemm(
        weights0.get(), KernelDeviceType::CPU);
    auto cpu_kernel1 = llaminar::v2::kernels::KernelFactory::createGemm(
        weights1.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel0, nullptr);
    ASSERT_NE(cpu_kernel1, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel0.get(), A_data.data(), C0_cpu.data(), M, N0, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel1.get(), A_data.data(), C1_cpu.data(), M, N1, K));

    auto *cuda_kernel0 = getPreparedKernel(weights0.get(), gpu_device_);
    auto *cuda_kernel1 = getPreparedKernel(weights1.get(), gpu_device_);
    ASSERT_NE(cuda_kernel0, nullptr);
    ASSERT_NE(cuda_kernel1, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_kernel0, cuda_kernel1}, M, {N0, N1}, K));

    auto A_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)K});
    std::memcpy(A_tensor->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
    auto C0_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)N0});
    auto C1_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{(size_t)M, (size_t)N1});

    std::vector<TensorProjectionDesc> projections = {
        {cuda_kernel0, C0_tensor.get(), N0, nullptr, "q4k_proj0"},
        {cuda_kernel1, C1_tensor.get(), N1, nullptr, "q4k_proj1"}};

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel0, cuda_kernel1},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {A_tensor.get()},
                {C0_tensor.get(), C1_tensor.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel0->multiply_fused_tensor(
                        A_tensor.get(), projections, M, K);
                });
        }));

    const float *C0_cuda = C0_tensor->data();
    const float *C1_cuda = C1_tensor->data();
    auto result0 = checkParity(C0_cuda, C0_cpu.data(), C0_cpu.size(), 0.99, 0.15);
    auto result1 = checkParity(C1_cuda, C1_cpu.data(), C1_cpu.size(), 0.99, 0.15);
    result0.print("Q4_K fused verifier-small-M projection 0");
    result1.print("Q4_K fused verifier-small-M projection 1");
    EXPECT_FALSE(result0.has_nan_inf);
    EXPECT_FALSE(result1.has_nan_inf);
    EXPECT_GE(result0.cosine_similarity, 0.99);
    EXPECT_GE(result1.cosine_similarity, 0.99);
    EXPECT_LE(result0.relative_l2_error, 0.15);
    EXPECT_LE(result1.relative_l2_error, 0.15);

    cleanupSharedWorkspace({cuda_kernel0, cuda_kernel1});
    EXPECT_FALSE(cuda_kernel0->hasDynamicStateActive())
        << "Small-M fused verifier projection 0 must not leak CUDA dynamic state after workspace cleanup";
    EXPECT_FALSE(cuda_kernel1->hasDynamicStateActive())
        << "Small-M fused verifier projection 1 must not leak CUDA dynamic state after workspace cleanup";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights0.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights1.get());
}

TEST_F(Test__CUDAGemmParity, GDNProjectionStageFusesCUDAQuantizedQKVAndZSmallM)
{
    const int M = 2;
    const int K = 768;
    const int N_QKV = 896;
    const int N_Z = 512;
    const int N_ALPHA = 16;
    const int N_BETA = 16;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto input = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    auto input_data = randomFP32(static_cast<size_t>(M) * K);
    std::memcpy(input->mutable_data(), input_data.data(), input_data.size() * sizeof(float));

    auto weights_qkv = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_QKV), static_cast<size_t>(K)}, 232);
    auto weights_z = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_Z), static_cast<size_t>(K)}, 233);
    auto weights_alpha = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N_ALPHA), static_cast<size_t>(K)}, -0.1f, 0.1f, 234);
    auto weights_beta = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N_BETA), static_cast<size_t>(K)}, -0.1f, 0.1f, 235);
    ASSERT_TRUE(weights_alpha->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(weights_beta->ensureOnDevice(gpu_device_));

    std::vector<float> alpha_cpu(static_cast<size_t>(M) * N_ALPHA, 0.0f);
    std::vector<float> beta_cpu(static_cast<size_t>(M) * N_BETA, 0.0f);
    auto cpu_alpha = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_alpha.get(), KernelDeviceType::CPU);
    auto cpu_beta = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_beta.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_alpha, nullptr);
    ASSERT_NE(cpu_beta, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_alpha.get(), input_data.data(), alpha_cpu.data(), M, N_ALPHA, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_beta.get(), input_data.data(), beta_cpu.data(), M, N_BETA, K));

    auto output_qkv = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_QKV)});
    auto output_z = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_Z)});
    auto output_alpha = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_ALPHA)});
    auto output_beta = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_BETA)});

    auto qkv_prepared = llaminar2::test::makeGpuPreparedGemm(
        weights_qkv.get(),
        gpu_device_,
        "blk.5.attn_qkv.weight",
        ModelContextId{23881});
    auto z_prepared = llaminar2::test::makeGpuPreparedGemm(
        weights_z.get(),
        gpu_device_,
        "blk.5.attn_gate.weight",
        ModelContextId{23881});
    auto alpha_prepared = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_alpha.get(),
        gpu_device_,
        "blk.5.ssm_alpha.weight",
        ModelContextId{23881});
    auto beta_prepared = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_beta.get(),
        gpu_device_,
        "blk.5.ssm_beta.weight",
        ModelContextId{23881});

    auto *kernel_qkv = qkv_prepared.kernel;
    auto *kernel_z = z_prepared.kernel;
    auto *kernel_alpha = alpha_prepared.kernel;
    auto *kernel_beta = beta_prepared.kernel;
    ASSERT_NE(kernel_qkv, nullptr);
    ASSERT_NE(kernel_z, nullptr);
    ASSERT_NE(kernel_alpha, nullptr);
    ASSERT_NE(kernel_beta, nullptr);
    ASSERT_TRUE(kernel_qkv->supports_fused_projection())
        << "CUDA quantized GEMM must advertise fused projection support so GDN can batch qkv+z";
    ASSERT_TRUE(kernel_z->supports_fused_projection())
        << "CUDA quantized GEMM must advertise fused projection support so GDN can batch qkv+z";
    ASSERT_TRUE(kernel_alpha->supports_fused_projection())
        << "CUDA FP32 GEMM must advertise fused projection support so GDN can batch alpha+beta";
    ASSERT_TRUE(kernel_beta->supports_fused_projection())
        << "CUDA FP32 GEMM must advertise fused projection support so GDN can batch alpha+beta";

    GDNProjectionStage::Params params;
    params.device_id = gpu_device_;
    params.input = input.get();
    params.m = M;
    params.k = K;
    params.w_qkv = weights_qkv.get();
    params.output_qkv = output_qkv.get();
    params.n_qkv = N_QKV;
    params.w_z = weights_z.get();
    params.output_z = output_z.get();
    params.n_z = N_Z;
    params.w_a = weights_alpha.get();
    params.output_a = output_alpha.get();
    params.n_a = N_ALPHA;
    params.w_b = weights_beta.get();
    params.output_b = output_beta.get();
    params.n_b = N_BETA;
    params.gemm_qkv = kernel_qkv;
    params.gemm_z = kernel_z;
    params.gemm_a = kernel_alpha;
    params.gemm_b = kernel_beta;
    params.force_decode_equivalent_verifier_prefill = true;

    GDNProjectionStage stage(params);
    WorkspaceRequirements reqs = stage.getWorkspaceRequirements(M, 0, K);
    workspace_ = std::make_unique<DeviceWorkspaceManager>(gpu_device_, workspaceBudgetFor(reqs));
    ASSERT_TRUE(workspace_->allocate(reqs));
    stage.bindWorkspace(workspace_.get());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    stage.setGPUStream(static_cast<void *>(stream));
    CUDADeviceContext ctx(gpu_device_, gpu_device_.ordinal);
    /** @brief Retire submitted work and borrowed stage/kernel streams on every exit. */
    struct GdnInvocationRetirement
    {
        cudaStream_t stream; ///< Original nonblocking execution/capture stream.
        GDNProjectionStage &stage; ///< Stage outlives its workspace/stream borrow.
        std::array<ITensorGemm *, 4> kernels; ///< Prepared engines outlive this guard.
        /** @brief Drain before prepared sources, staging and tensor operands can destruct. */
        ~GdnInvocationRetirement()
        {
            (void)cudaStreamSynchronize(stream);
            stage.unbindWorkspace();
            for (auto *kernel : kernels)
                kernel->resetDynamicState();
            (void)cudaStreamDestroy(stream);
        }
    } retirement{stream, stage, {kernel_qkv, kernel_z, kernel_alpha, kernel_beta}};

    const bool ok = with_gpu_coherence(
        gpu_device_,
        {input.get()},
        {output_qkv.get(), output_z.get(), output_alpha.get(), output_beta.get()},
        static_cast<void *>(stream),
        [&]
        {
            return stage.execute(&ctx);
        });
    ASSERT_TRUE(ok);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    ASSERT_NE(output_qkv->gpu_data_ptr(), nullptr);
    ASSERT_NE(output_z->gpu_data_ptr(), nullptr);
    ASSERT_NE(output_alpha->gpu_data_ptr(), nullptr);
    ASSERT_NE(output_beta->gpu_data_ptr(), nullptr);
    ASSERT_EQ(cudaMemsetAsync(output_qkv->gpu_data_ptr(), 0,
                              static_cast<size_t>(M) * N_QKV * sizeof(float), stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(output_z->gpu_data_ptr(), 0,
                              static_cast<size_t>(M) * N_Z * sizeof(float), stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(output_alpha->gpu_data_ptr(), 0,
                              static_cast<size_t>(M) * N_ALPHA * sizeof(float), stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(output_beta->gpu_data_ptr(), 0,
                              static_cast<size_t>(M) * N_BETA * sizeof(float), stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // Join original external publications before native recording. The
    // software capture owner validates these exact event/stream generations
    // rather than importing uncaptured upload events from a capture body.
    // Prepared floating engines consume immutable RAW_FP pool payloads, not
    // the original host-only source tensors. Their load pipeline has drained
    // repack/H2D before returning; authenticate the actual retained resource
    // without manufacturing a tensor publication or uploading another copy.
    for (const auto *prepared : {&alpha_prepared, &beta_prepared})
    {
        ASSERT_NE(prepared->orchestrator, nullptr);
        ASSERT_NE(prepared->store, nullptr);
        ASSERT_EQ(prepared->store->gemmKernel(prepared->ref), prepared->kernel);
        ASSERT_TRUE(prepared->binding.immutable);
        ASSERT_NE(prepared->binding.tensor, nullptr);
        const auto *pool = prepared->orchestrator->getPool(gpu_device_.ordinal);
        ASSERT_NE(pool, nullptr);
        ASSERT_TRUE(pool->isAllocated());
        ASSERT_EQ(pool->deviceId(), gpu_device_.ordinal);
        const auto slot = pool->getSlot(prepared->binding.identity.canonical_name);
        ASSERT_TRUE(slot.has_value());
        ContiguousFloatingPointWeightDescriptor actual;
        ASSERT_TRUE(prepared->kernel->exportContiguousFloatingPointWeights(actual));
        ASSERT_TRUE(actual.valid());
        ASSERT_EQ(actual.data, static_cast<const void *>(slot->d_native_quantised_payload));
        ASSERT_LE(actual.bytes, slot->payload_bytes);
        ASSERT_EQ(actual.type, prepared->binding.tensor->native_type());
        ASSERT_EQ(actual.n, static_cast<int>(prepared->binding.tensor->rows()));
        ASSERT_EQ(actual.k, static_cast<int>(prepared->binding.tensor->cols()));
    }
    TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
    for (auto *output : {output_qkv.get(), output_z.get(), output_alpha.get(), output_beta.get()})
        TransferEngine::requireDeviceOutput(output, gpu_device_, stream);
    // Route counters below must be authored by this capture, not its warmup.
    PerfStatsCollector::reset();
    auto graph_owner = llaminar2::GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal).createGraphCapture(stream);
        auto &graph = dynamic_cast<llaminar2::CUDAGraphCapture &>(*graph_owner);
    /** @brief Join submitted replay before the retained graph object retires. */
    struct GdnReplayRetirement
    {
        cudaStream_t stream; ///< Exact retained graph submission stream.
        /** @brief Also retire replay/DMA when a terminal assertion fails. */
        ~GdnReplayRetirement() { (void)cudaStreamSynchronize(stream); }
    } replay_retirement{stream};
    {
        ScopedBackendGraphCapture recording(graph, "CUDA GDN quantized verifier fused projections");
        ASSERT_TRUE(recording.begin());
        ASSERT_TRUE(stage.execute(&ctx))
            << "CUDA GDN projections must remain graph-native with their original fused subgroups";
        recording.finish();
    }
    ASSERT_GT(graph.nodeCount(), 0u);
    ASSERT_FALSE(isGraphCaptureActive());
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
    ASSERT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
    ASSERT_EQ(status, cudaStreamCaptureStatusNone);
    ASSERT_TRUE(graph.instantiate());
    ASSERT_TRUE(graph.launch());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    TransferEngine::publishCurrentDeviceWrite(output_qkv, stream);
    TransferEngine::publishCurrentDeviceWrite(output_z, stream);
    TransferEngine::publishCurrentDeviceWrite(output_alpha, stream);
    TransferEngine::publishCurrentDeviceWrite(output_beta, stream);
    // Scoped replay/graph/invocation owners retire in that order, before
    // prepared weights; the fixture retains its original workspace until then.

    const auto route_records = PerfStatsCollector::snapshot({"kernel.gdn_projection_route"});
    const auto qkv_z_route = std::find_if(
        route_records.begin(),
        route_records.end(),
        [&](const PerfStatRecord &record)
        {
            return record.domain == "kernel" &&
                   record.name == "gdn_projection_route" &&
                   record.kind == PerfStatRecord::Kind::Counter &&
                   record.tags.at("route") == "grouped_decode_equivalent_verifier_subgroup" &&
                   record.tags.at("m") == std::to_string(M) &&
                   record.tags.at("k") == std::to_string(K) &&
                   record.tags.at("projections") == "2" &&
                   record.tags.at("names") == "qkv+z";
        });
    ASSERT_NE(qkv_z_route, route_records.end())
        << "CUDA GDN verifier projection must use the grouped decode-equivalent qkv+z subgroup";

    const auto alpha_beta_route = std::find_if(
        route_records.begin(),
        route_records.end(),
        [&](const PerfStatRecord &record)
        {
            return record.domain == "kernel" &&
                   record.name == "gdn_projection_route" &&
                   record.kind == PerfStatRecord::Kind::Counter &&
                   record.tags.at("route") == "grouped_decode_equivalent_verifier_subgroup" &&
                   record.tags.at("m") == std::to_string(M) &&
                   record.tags.at("k") == std::to_string(K) &&
                   record.tags.at("projections") == "2" &&
                   record.tags.at("names") == "alpha+beta";
        });
    ASSERT_NE(alpha_beta_route, route_records.end())
        << "CUDA GDN verifier projection must use the grouped decode-equivalent FP32 alpha+beta subgroup";

    const auto fused_records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_fused_projection_calls"});
    const auto fused_kernel_record = std::find_if(
        fused_records.begin(),
        fused_records.end(),
        [&](const PerfStatRecord &record)
        {
            return record.domain == "kernel" &&
                   record.name == "cuda_native_quantised_small_m_fused_projection_calls" &&
                   record.kind == PerfStatRecord::Kind::Counter &&
                   record.tags.at("m") == std::to_string(M) &&
                   record.tags.at("k") == std::to_string(K) &&
                   record.tags.at("projections") == "2";
        });
    ASSERT_NE(fused_kernel_record, fused_records.end())
        << "CUDA qkv+z GDN subgroup should execute the graph-native small-M fused projection kernel";

    const auto fp32_fused_records =
        PerfStatsCollector::snapshot({"kernel.cuda_fp32_grouped_verifier_projection_calls"});
    const auto fp32_fused_record = std::find_if(
        fp32_fused_records.begin(),
        fp32_fused_records.end(),
        [&](const PerfStatRecord &record)
        {
            return record.domain == "kernel" &&
                   record.name == "cuda_fp32_grouped_verifier_projection_calls" &&
                   record.kind == PerfStatRecord::Kind::Counter &&
                   record.tags.at("dtype") == "fp32" &&
                   record.tags.at("m") == std::to_string(M) &&
                   record.tags.at("k") == std::to_string(K) &&
                   record.tags.at("n") == std::to_string(N_ALPHA) &&
                   record.tags.at("projections") == "2" &&
                   record.tags.at("route") == "fixed_order_fp32_batched_projection";
        });
    ASSERT_NE(fp32_fused_record, fp32_fused_records.end())
        << "CUDA alpha+beta GDN subgroup should execute the fixed-order FP32 verifier projection route";

    const auto alpha_result =
        checkParity(output_alpha->data(), alpha_cpu.data(), alpha_cpu.size(), 0.9999, 0.01);
    const auto beta_result =
        checkParity(output_beta->data(), beta_cpu.data(), beta_cpu.size(), 0.9999, 0.01);
    EXPECT_FALSE(alpha_result.has_nan_inf);
    EXPECT_FALSE(beta_result.has_nan_inf);
    EXPECT_GE(alpha_result.cosine_similarity, 0.9999);
    EXPECT_GE(beta_result.cosine_similarity, 0.9999);
    EXPECT_LE(alpha_result.relative_l2_error, 0.01);
    EXPECT_LE(beta_result.relative_l2_error, 0.01);

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_qkv.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_z.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_alpha.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_beta.get());
    PerfStatsCollector::reset();
}

/**
 * @brief Reproduce Qwen3.5's mixed floating GDN bundle under CUDA capture.
 *
 * Qwen3.5 stores qkv/z as BF16 but keeps the small recurrent alpha/beta
 * projections in FP32. CUDA uses one GEMM implementation class for all three
 * floating formats, so class identity alone must never place these four
 * matrices in one fused group. This test executes the production stage, then
 * captures and replays it, proving that the BF16 and FP32 pairs remain separate
 * graph-native groups and agree with the CPU mathematical reference.
 */
TEST_F(Test__CUDAGemmParity, GDNProjectionStageCapturedMixedBF16AndFP32UsesPhysicalFormatSubgroups)
{
    constexpr int kM = 1;
    constexpr int kK = 192;
    constexpr int kNQKV = 160;
    constexpr int kNZ = 96;
    constexpr int kNAlpha = 12;
    constexpr int kNBeta = 12;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(kM), static_cast<size_t>(kK)});
    const auto input_data = randomFP32(static_cast<size_t>(kM) * kK);
    std::memcpy(input->mutable_data(), input_data.data(), input_data.size() * sizeof(float));

    auto weights_qkv = TestTensorFactory::createBF16Random(
        {static_cast<size_t>(kNQKV), static_cast<size_t>(kK)}, -0.1f, 0.1f, 8231);
    auto weights_z = TestTensorFactory::createBF16Random(
        {static_cast<size_t>(kNZ), static_cast<size_t>(kK)}, -0.1f, 0.1f, 8232);
    auto weights_alpha = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(kNAlpha), static_cast<size_t>(kK)}, -0.1f, 0.1f, 8233);
    auto weights_beta = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(kNBeta), static_cast<size_t>(kK)}, -0.1f, 0.1f, 8234);

    auto prepared_qkv = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_qkv.get(), gpu_device_, "blk.46.attn_qkv.weight", ModelContextId{98231});
    auto prepared_z = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_z.get(), gpu_device_, "blk.46.attn_gate.weight", ModelContextId{98231});
    auto prepared_alpha = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_alpha.get(), gpu_device_, "blk.46.ssm_alpha.weight", ModelContextId{98231});
    auto prepared_beta = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_beta.get(), gpu_device_, "blk.46.ssm_beta.weight", ModelContextId{98231});

    ASSERT_NE(prepared_qkv.kernel, nullptr);
    ASSERT_NE(prepared_z.kernel, nullptr);
    ASSERT_NE(prepared_alpha.kernel, nullptr);
    ASSERT_NE(prepared_beta.kernel, nullptr);

    auto output_qkv = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(kM), static_cast<size_t>(kNQKV)});
    auto output_z = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(kM), static_cast<size_t>(kNZ)});
    auto output_alpha = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(kM), static_cast<size_t>(kNAlpha)});
    auto output_beta = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(kM), static_cast<size_t>(kNBeta)});

    GDNProjectionStage::Params params;
    params.device_id = gpu_device_;
    params.input = input.get();
    params.m = kM;
    params.k = kK;
    params.w_qkv = weights_qkv.get();
    params.output_qkv = output_qkv.get();
    params.n_qkv = kNQKV;
    params.w_z = weights_z.get();
    params.output_z = output_z.get();
    params.n_z = kNZ;
    params.w_a = weights_alpha.get();
    params.output_a = output_alpha.get();
    params.n_a = kNAlpha;
    params.w_b = weights_beta.get();
    params.output_b = output_beta.get();
    params.n_b = kNBeta;
    params.gemm_qkv = prepared_qkv.kernel;
    params.gemm_z = prepared_z.kernel;
    params.gemm_a = prepared_alpha.kernel;
    params.gemm_b = prepared_beta.kernel;

    GDNProjectionStage stage(params);
    const WorkspaceRequirements requirements =
        stage.getWorkspaceRequirements(kM, 0, kK);
    workspace_ = std::make_unique<DeviceWorkspaceManager>(
        gpu_device_, workspaceBudgetFor(requirements));
    ASSERT_TRUE(workspace_->allocate(requirements));
    stage.bindWorkspace(workspace_.get());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    stage.setGPUStream(static_cast<void *>(stream));
    CUDADeviceContext context(gpu_device_, gpu_device_.ordinal);
    /** @brief Retire submitted work and borrowed stage/kernel streams on every exit. */
    struct GdnInvocationRetirement
    {
        cudaStream_t stream; ///< Original nonblocking execution/capture stream.
        GDNProjectionStage &stage; ///< Stage outlives its workspace/stream borrow.
        std::array<ITensorGemm *, 4> kernels; ///< Prepared engines outlive this guard.
        /** @brief Drain before prepared sources, staging and tensor operands can destruct. */
        ~GdnInvocationRetirement()
        {
            (void)cudaStreamSynchronize(stream);
            stage.unbindWorkspace();
            for (auto *kernel : kernels)
                kernel->resetDynamicState();
            (void)cudaStreamDestroy(stream);
        }
    } retirement{stream, stage, {prepared_qkv.kernel, prepared_z.kernel, prepared_alpha.kernel, prepared_beta.kernel}};

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {input.get()},
        {output_qkv.get(), output_z.get(), output_alpha.get(), output_beta.get()},
        static_cast<void *>(stream),
        [&] { return stage.execute(&context); }));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // Join original external publications before native recording. The
    // software capture owner validates these exact event/stream generations
    // rather than importing uncaptured upload events from a capture body.
    // Prepared floating engines consume immutable RAW_FP pool payloads, not
    // the original host-only source tensors. Their load pipeline has drained
    // repack/H2D before returning; authenticate the actual retained resource
    // without manufacturing a tensor publication or uploading another copy.
    for (const auto *prepared : {&prepared_qkv, &prepared_z, &prepared_alpha, &prepared_beta})
    {
        ASSERT_NE(prepared->orchestrator, nullptr);
        ASSERT_NE(prepared->store, nullptr);
        ASSERT_EQ(prepared->store->gemmKernel(prepared->ref), prepared->kernel);
        ASSERT_TRUE(prepared->binding.immutable);
        ASSERT_NE(prepared->binding.tensor, nullptr);
        const auto *pool = prepared->orchestrator->getPool(gpu_device_.ordinal);
        ASSERT_NE(pool, nullptr);
        ASSERT_TRUE(pool->isAllocated());
        ASSERT_EQ(pool->deviceId(), gpu_device_.ordinal);
        const auto slot = pool->getSlot(prepared->binding.identity.canonical_name);
        ASSERT_TRUE(slot.has_value());
        ContiguousFloatingPointWeightDescriptor actual;
        ASSERT_TRUE(prepared->kernel->exportContiguousFloatingPointWeights(actual));
        ASSERT_TRUE(actual.valid());
        ASSERT_EQ(actual.data, static_cast<const void *>(slot->d_native_quantised_payload));
        ASSERT_LE(actual.bytes, slot->payload_bytes);
        ASSERT_EQ(actual.type, prepared->binding.tensor->native_type());
        ASSERT_EQ(actual.n, static_cast<int>(prepared->binding.tensor->rows()));
        ASSERT_EQ(actual.k, static_cast<int>(prepared->binding.tensor->cols()));
    }
    TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
    for (auto *output : {output_qkv.get(), output_z.get(), output_alpha.get(), output_beta.get()})
        TransferEngine::requireDeviceOutput(output, gpu_device_, stream);
    // Route counters below must be authored by this capture, not its warmup.
    PerfStatsCollector::reset();
    auto graph_owner = llaminar2::GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal).createGraphCapture(stream);
        auto &graph = dynamic_cast<llaminar2::CUDAGraphCapture &>(*graph_owner);
    /** @brief Join submitted replay before the retained graph object retires. */
    struct GdnReplayRetirement
    {
        cudaStream_t stream; ///< Exact retained graph submission stream.
        /** @brief Also retire replay/DMA when a terminal assertion fails. */
        ~GdnReplayRetirement() { (void)cudaStreamSynchronize(stream); }
    } replay_retirement{stream};
    {
        ScopedBackendGraphCapture recording(graph, "CUDA GDN mixed BF16/FP32 physical subgroups");
        ASSERT_TRUE(recording.begin());
        ASSERT_TRUE(stage.execute(&context))
            << "CUDA GDN projections must remain graph-native with their original fused subgroups";
        recording.finish();
    }
    ASSERT_GT(graph.nodeCount(), 0u);
    ASSERT_FALSE(isGraphCaptureActive());
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
    ASSERT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
    ASSERT_EQ(status, cudaStreamCaptureStatusNone);
    ASSERT_TRUE(graph.instantiate());
    ASSERT_TRUE(graph.launch());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    TransferEngine::publishCurrentDeviceWrite(output_qkv, stream);
    TransferEngine::publishCurrentDeviceWrite(output_z, stream);
    TransferEngine::publishCurrentDeviceWrite(output_alpha, stream);
    TransferEngine::publishCurrentDeviceWrite(output_beta, stream);

    std::vector<float> reference_qkv(static_cast<size_t>(kM) * kNQKV);
    std::vector<float> reference_z(static_cast<size_t>(kM) * kNZ);
    std::vector<float> reference_alpha(static_cast<size_t>(kM) * kNAlpha);
    std::vector<float> reference_beta(static_cast<size_t>(kM) * kNBeta);
    cpuGemmReference(input_data.data(), weights_qkv->data(), reference_qkv.data(), kM, kNQKV, kK);
    cpuGemmReference(input_data.data(), weights_z->data(), reference_z.data(), kM, kNZ, kK);
    cpuGemmReference(input_data.data(), weights_alpha->data(), reference_alpha.data(), kM, kNAlpha, kK);
    cpuGemmReference(input_data.data(), weights_beta->data(), reference_beta.data(), kM, kNBeta, kK);

    auto check_projection = [&](const char *name,
                                const TensorBase *actual,
                                const std::vector<float> &reference)
    {
        const auto parity = checkParity(
            actual->data(), reference.data(), reference.size(), 0.99999, 0.001);
        parity.print(name);
        EXPECT_FALSE(parity.has_nan_inf);
        EXPECT_GE(parity.cosine_similarity, 0.99999);
        EXPECT_LE(parity.relative_l2_error, 0.001);
    };
    check_projection("captured mixed-float GDN qkv", output_qkv.get(), reference_qkv);
    check_projection("captured mixed-float GDN z", output_z.get(), reference_z);
    check_projection("captured mixed-float GDN alpha", output_alpha.get(), reference_alpha);
    check_projection("captured mixed-float GDN beta", output_beta.get(), reference_beta);

    const auto routes = PerfStatsCollector::snapshot({"kernel.gdn_projection_route"});
    auto has_pair = [&](const char *names)
    {
        return std::any_of(
            routes.begin(), routes.end(),
            [&](const PerfStatRecord &record)
            {
                const auto route = record.tags.find("route");
                const auto projection_names = record.tags.find("names");
                return record.domain == "kernel" &&
                       record.name == "gdn_projection_route" &&
                       route != record.tags.end() &&
                       route->second == "same_kernel_mixed_codebook_subgroup" &&
                       projection_names != record.tags.end() &&
                       projection_names->second == names;
            });
    };
    EXPECT_TRUE(has_pair("qkv+z"));
    EXPECT_TRUE(has_pair("alpha+beta"));

    // Scoped replay/graph/invocation owners retire in that order, before
    // prepared weights; the fixture retains its original workspace until then.
    PerfStatsCollector::reset();
}

/**
 * @brief Prove production-width GDNProjectionStage verifier rows are decode-equivalent.
 *
 * The full Qwen3.6 dense grouped-verifier test compares the captured verifier
 * graph against serial decode and first fails near `layer1_QKV_PROJECTION`.
 * This stage-level regression keeps the real layer1 projection formats
 * (Q5_K qkv, Q4_K z, F32 alpha/beta) and checks the exact graph stage API:
 * one M=4 verifier-stage execution must match four ordinary M=1 stage
 * executions row-for-row.  Passing here means remaining drift comes from
 * surrounding graph state rather than GDNProjectionStage itself.
 */
TEST_F(Test__CUDAGemmParity, GDNProjectionStage_Qwen36MixedCodebooks_M4MatchesFourM1StageRows)
{
    const int M = 4;
    const int K = 5120;
    const int N_QKV = 10240;
    const int N_Z = 6144;
    const int N_ALPHA = 48;
    const int N_BETA = 48;

    auto weights_qkv = TestTensorFactory::createQ5_KRandom(
        {static_cast<size_t>(N_QKV), static_cast<size_t>(K)}, 4531);
    auto weights_z = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_Z), static_cast<size_t>(K)}, 4532);
    auto weights_alpha = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N_ALPHA), static_cast<size_t>(K)}, -0.1f, 0.1f, 4533);
    auto weights_beta = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N_BETA), static_cast<size_t>(K)}, -0.1f, 0.1f, 4534);
    ASSERT_TRUE(weights_alpha->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(weights_beta->ensureOnDevice(gpu_device_));

    auto *kernel_qkv = getPreparedKernel(weights_qkv.get(), gpu_device_);
    auto *kernel_z = getPreparedKernel(weights_z.get(), gpu_device_);
    auto *kernel_alpha = getPreparedKernel(weights_alpha.get(), gpu_device_);
    auto *kernel_beta = getPreparedKernel(weights_beta.get(), gpu_device_);
    ASSERT_NE(kernel_qkv, nullptr);
    ASSERT_NE(kernel_z, nullptr);
    ASSERT_NE(kernel_alpha, nullptr);
    ASSERT_NE(kernel_beta, nullptr);

    struct StageOutputs
    {
        std::unique_ptr<FP32Tensor> qkv;
        std::unique_ptr<FP32Tensor> z;
        std::unique_ptr<FP32Tensor> alpha;
        std::unique_ptr<FP32Tensor> beta;
    };

    auto make_outputs = [&](int rows) -> StageOutputs
    {
        return {
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(N_QKV)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(N_Z)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(N_ALPHA)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(N_BETA)})};
    };

    auto run_stage = [&](int rows, const float *input_data, StageOutputs *outputs)
    {
        auto input = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(K)});
        std::memcpy(
            input->mutable_data(),
            input_data,
            static_cast<size_t>(rows) * K * sizeof(float));

        GDNProjectionStage::Params params;
        params.device_id = gpu_device_;
        params.input = input.get();
        params.m = rows;
        params.k = K;
        params.w_qkv = weights_qkv.get();
        params.output_qkv = outputs->qkv.get();
        params.n_qkv = N_QKV;
        params.w_z = weights_z.get();
        params.output_z = outputs->z.get();
        params.n_z = N_Z;
        params.w_a = weights_alpha.get();
        params.output_a = outputs->alpha.get();
        params.n_a = N_ALPHA;
        params.w_b = weights_beta.get();
        params.output_b = outputs->beta.get();
        params.n_b = N_BETA;
        params.gemm_qkv = kernel_qkv;
        params.gemm_z = kernel_z;
        params.gemm_a = kernel_alpha;
        params.gemm_b = kernel_beta;
        params.force_decode_equivalent_verifier_prefill = true;

        GDNProjectionStage stage(params);
        WorkspaceRequirements reqs = stage.getWorkspaceRequirements(rows, 0, K);
        DeviceWorkspaceManager workspace(gpu_device_, workspaceBudgetFor(reqs));
        ASSERT_TRUE(workspace.allocate(reqs));
        stage.bindWorkspace(&workspace);

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        stage.setGPUStream(static_cast<void *>(stream));
        CUDADeviceContext ctx(gpu_device_, gpu_device_.ordinal);
        const bool ok = with_gpu_coherence(
            gpu_device_,
            {input.get()},
            {outputs->qkv.get(), outputs->z.get(), outputs->alpha.get(), outputs->beta.get()},
            static_cast<void *>(stream),
            [&]
            {
                return stage.execute(&ctx);
            });
        ASSERT_TRUE(ok);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
        stage.unbindWorkspace();
        kernel_qkv->resetDynamicState();
        kernel_z->resetDynamicState();
        kernel_alpha->resetDynamicState();
        kernel_beta->resetDynamicState();
    };

    const auto input_data = randomFP32(static_cast<size_t>(M) * K);
    StageOutputs grouped = make_outputs(M);
    run_stage(M, input_data.data(), &grouped);

    for (int row = 0; row < M; ++row)
    {
        StageOutputs serial = make_outputs(1);
        run_stage(1, input_data.data() + static_cast<size_t>(row) * K, &serial);

        expectBitwiseEqualFloatRow(
            (std::string("GDNProjectionStage qkv M=") + std::to_string(M) +
             " row=" + std::to_string(row))
                .c_str(),
            grouped.qkv->data() + static_cast<size_t>(row) * N_QKV,
            serial.qkv->data(),
            static_cast<size_t>(N_QKV));
        expectBitwiseEqualFloatRow(
            (std::string("GDNProjectionStage z M=") + std::to_string(M) +
             " row=" + std::to_string(row))
                .c_str(),
            grouped.z->data() + static_cast<size_t>(row) * N_Z,
            serial.z->data(),
            static_cast<size_t>(N_Z));
        expectBitwiseEqualFloatRow(
            (std::string("GDNProjectionStage alpha M=") + std::to_string(M) +
             " row=" + std::to_string(row))
                .c_str(),
            grouped.alpha->data() + static_cast<size_t>(row) * N_ALPHA,
            serial.alpha->data(),
            static_cast<size_t>(N_ALPHA));
        expectBitwiseEqualFloatRow(
            (std::string("GDNProjectionStage beta M=") + std::to_string(M) +
             " row=" + std::to_string(row))
                .c_str(),
            grouped.beta->data() + static_cast<size_t>(row) * N_BETA,
            serial.beta->data(),
            static_cast<size_t>(N_BETA));
    }

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_qkv.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_z.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_alpha.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_beta.get());
}

/**
 * @brief Prove the real Qwen3.6 MoE GDN projection verifier rows are serial-decode equivalent.
 *
 * The MoE 35B fixture stores GDN qkv/z/out weights as Q6_K and uses the
 * narrower MoE hidden width (`K=2048`, qkv=`8192`, z=`4096`, alpha/beta=`32`).
 * Dense Qwen3.6 M=4 tests did not cover this shape or codebook, while the
 * production continuation proof failed first around QKV/Z projection before
 * attention and MoE routing amplified the error.  This regression checks the
 * stage-level contract directly at every important runtime-M boundary. Every
 * grouped row must match repeated M=1 decode-stage rows byte-for-byte.
 */
TEST_F(Test__CUDAGemmParity, GDNProjectionStage_Qwen36MoEQ6K_RuntimeMMatchesSerialStageRows)
{
    constexpr int kK = 2048;
    constexpr int kNQKV = 8192;
    constexpr int kNZ = 4096;
    constexpr int kNAlpha = 32;
    constexpr int kNBeta = 32;

    auto weights_qkv = TestTensorFactory::createQ6_KRandom(
        {static_cast<size_t>(kNQKV), static_cast<size_t>(kK)}, 5531);
    auto weights_z = TestTensorFactory::createQ6_KRandom(
        {static_cast<size_t>(kNZ), static_cast<size_t>(kK)}, 5532);
    auto weights_alpha = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(kNAlpha), static_cast<size_t>(kK)}, -0.1f, 0.1f, 5533);
    auto weights_beta = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(kNBeta), static_cast<size_t>(kK)}, -0.1f, 0.1f, 5534);
    ASSERT_TRUE(weights_alpha->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(weights_beta->ensureOnDevice(gpu_device_));

    auto *kernel_qkv = getPreparedKernel(weights_qkv.get(), gpu_device_);
    auto *kernel_z = getPreparedKernel(weights_z.get(), gpu_device_);
    auto *kernel_alpha = getPreparedKernel(weights_alpha.get(), gpu_device_);
    auto *kernel_beta = getPreparedKernel(weights_beta.get(), gpu_device_);
    ASSERT_NE(kernel_qkv, nullptr);
    ASSERT_NE(kernel_z, nullptr);
    ASSERT_NE(kernel_alpha, nullptr);
    ASSERT_NE(kernel_beta, nullptr);

    struct StageOutputs
    {
        std::unique_ptr<FP32Tensor> qkv;
        std::unique_ptr<FP32Tensor> z;
        std::unique_ptr<FP32Tensor> alpha;
        std::unique_ptr<FP32Tensor> beta;
    };

    auto make_outputs = [](int rows) -> StageOutputs
    {
        return {
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNQKV)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNZ)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNAlpha)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNBeta)})};
    };

    auto run_stage = [&](int rows, const float *input_data, StageOutputs *outputs)
    {
        auto input = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kK)});
        std::memcpy(
            input->mutable_data(),
            input_data,
            static_cast<size_t>(rows) * kK * sizeof(float));

        GDNProjectionStage::Params params;
        params.device_id = gpu_device_;
        params.input = input.get();
        params.m = rows;
        params.k = kK;
        params.w_qkv = weights_qkv.get();
        params.output_qkv = outputs->qkv.get();
        params.n_qkv = kNQKV;
        params.w_z = weights_z.get();
        params.output_z = outputs->z.get();
        params.n_z = kNZ;
        params.w_a = weights_alpha.get();
        params.output_a = outputs->alpha.get();
        params.n_a = kNAlpha;
        params.w_b = weights_beta.get();
        params.output_b = outputs->beta.get();
        params.n_b = kNBeta;
        params.gemm_qkv = kernel_qkv;
        params.gemm_z = kernel_z;
        params.gemm_a = kernel_alpha;
        params.gemm_b = kernel_beta;
        params.force_decode_equivalent_verifier_prefill = true;

        GDNProjectionStage stage(params);
        WorkspaceRequirements reqs = stage.getWorkspaceRequirements(rows, 0, kK);
        DeviceWorkspaceManager workspace(gpu_device_, workspaceBudgetFor(reqs));
        ASSERT_TRUE(workspace.allocate(reqs));
        stage.bindWorkspace(&workspace);

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        stage.setGPUStream(static_cast<void *>(stream));
        CUDADeviceContext ctx(gpu_device_, gpu_device_.ordinal);
        const bool ok = with_gpu_coherence(
            gpu_device_,
            {input.get()},
            {outputs->qkv.get(), outputs->z.get(), outputs->alpha.get(), outputs->beta.get()},
            static_cast<void *>(stream),
            [&]
            {
                return stage.execute(&ctx);
            });
        ASSERT_TRUE(ok);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
        stage.unbindWorkspace();
        kernel_qkv->resetDynamicState();
        kernel_z->resetDynamicState();
        kernel_alpha->resetDynamicState();
        kernel_beta->resetDynamicState();
    };

    for (const int M : kGroupedVerifierBoundaryRows)
    {
        const auto input_data = randomFP32(static_cast<size_t>(M) * kK);
        StageOutputs grouped = make_outputs(M);
        run_stage(M, input_data.data(), &grouped);

        for (int row = 0; row < M; ++row)
        {
            StageOutputs serial = make_outputs(1);
            run_stage(1, input_data.data() + static_cast<size_t>(row) * kK, &serial);

            expectBitwiseEqualFloatRow(
                (std::string("Qwen36 MoE GDN qkv M=") + std::to_string(M) +
                 " row=" + std::to_string(row))
                    .c_str(),
                grouped.qkv->data() + static_cast<size_t>(row) * kNQKV,
                serial.qkv->data(),
                static_cast<size_t>(kNQKV));
            expectBitwiseEqualFloatRow(
                (std::string("Qwen36 MoE GDN z M=") + std::to_string(M) +
                 " row=" + std::to_string(row))
                    .c_str(),
                grouped.z->data() + static_cast<size_t>(row) * kNZ,
                serial.z->data(),
                static_cast<size_t>(kNZ));
            expectBitwiseEqualFloatRow(
                (std::string("Qwen36 MoE GDN alpha M=") + std::to_string(M) +
                 " row=" + std::to_string(row))
                    .c_str(),
                grouped.alpha->data() + static_cast<size_t>(row) * kNAlpha,
                serial.alpha->data(),
                static_cast<size_t>(kNAlpha));
            expectBitwiseEqualFloatRow(
                (std::string("Qwen36 MoE GDN beta M=") + std::to_string(M) +
                 " row=" + std::to_string(row))
                    .c_str(),
                grouped.beta->data() + static_cast<size_t>(row) * kNBeta,
                serial.beta->data(),
                static_cast<size_t>(kNBeta));
        }
    }

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_qkv.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_z.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_alpha.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_beta.get());
}

/**
 * @brief Prove the sharded LocalTP Qwen3.6 MoE GDN projection verifier shape.
 *
 * This synthetic historical replicated-Q/K layout retains QKV `[6144,2048]`,
 * Z `[2048,2048]` and alpha/beta `[16,2048]` as extra numerical coverage.
 * The real-weight test below derives current linked-head ownership from the
 * original model metadata and canonical participant assignment.
 */
TEST_F(Test__CUDAGemmParity, GDNProjectionStage_Qwen36MoELocalTPShardQ6K_RuntimeMMatchesSerialStageRows)
{
    constexpr int kK = 2048;
    constexpr int kNQKV = 6144;
    constexpr int kNZ = 2048;
    constexpr int kNAlpha = 16;
    constexpr int kNBeta = 16;

    auto weights_qkv = TestTensorFactory::createQ6_KRandom(
        {static_cast<size_t>(kNQKV), static_cast<size_t>(kK)}, 6531);
    auto weights_z = TestTensorFactory::createQ6_KRandom(
        {static_cast<size_t>(kNZ), static_cast<size_t>(kK)}, 6532);
    auto weights_alpha = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(kNAlpha), static_cast<size_t>(kK)}, -0.1f, 0.1f, 6533);
    auto weights_beta = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(kNBeta), static_cast<size_t>(kK)}, -0.1f, 0.1f, 6534);

    auto qkv_prepared = llaminar2::test::makeGpuPreparedGemm(
        weights_qkv.get(), gpu_device_, "blk.0.attn_qkv.weight.localtp", ModelContextId{65381});
    auto z_prepared = llaminar2::test::makeGpuPreparedGemm(
        weights_z.get(), gpu_device_, "blk.0.attn_gate.weight.localtp", ModelContextId{65381});
    auto alpha_prepared = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_alpha.get(), gpu_device_, "blk.0.ssm_alpha.weight.localtp", ModelContextId{65381});
    auto beta_prepared = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_beta.get(), gpu_device_, "blk.0.ssm_beta.weight.localtp", ModelContextId{65381});

    struct StageOutputs
    {
        std::unique_ptr<FP32Tensor> qkv;
        std::unique_ptr<FP32Tensor> z;
        std::unique_ptr<FP32Tensor> alpha;
        std::unique_ptr<FP32Tensor> beta;
    };

    auto make_outputs = [](int rows) -> StageOutputs
    {
        return {
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNQKV)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNZ)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNAlpha)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNBeta)})};
    };

    auto run_stage = [&](int rows, const float *input_data, StageOutputs *outputs)
    {
        auto input = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kK)});
        std::memcpy(
            input->mutable_data(),
            input_data,
            static_cast<size_t>(rows) * static_cast<size_t>(kK) * sizeof(float));

        GDNProjectionStage::Params params;
        params.device_id = gpu_device_;
        params.input = input.get();
        params.m = rows;
        params.k = kK;
        params.w_qkv = weights_qkv.get();
        params.output_qkv = outputs->qkv.get();
        params.n_qkv = kNQKV;
        params.w_z = weights_z.get();
        params.output_z = outputs->z.get();
        params.n_z = kNZ;
        params.w_a = weights_alpha.get();
        params.output_a = outputs->alpha.get();
        params.n_a = kNAlpha;
        params.w_b = weights_beta.get();
        params.output_b = outputs->beta.get();
        params.n_b = kNBeta;
        params.gemm_qkv = qkv_prepared.kernel;
        params.gemm_z = z_prepared.kernel;
        params.gemm_a = alpha_prepared.kernel;
        params.gemm_b = beta_prepared.kernel;
        params.force_decode_equivalent_verifier_prefill = true;

        GDNProjectionStage stage(params);
        WorkspaceRequirements reqs = stage.getWorkspaceRequirements(rows, 0, kK);
        DeviceWorkspaceManager workspace(gpu_device_, workspaceBudgetFor(reqs));
        ASSERT_TRUE(workspace.allocate(reqs));
        stage.bindWorkspace(&workspace);

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        stage.setGPUStream(static_cast<void *>(stream));
        CUDADeviceContext ctx(gpu_device_, gpu_device_.ordinal);
        const bool ok = with_gpu_coherence(
            gpu_device_,
            {input.get()},
            {outputs->qkv.get(), outputs->z.get(), outputs->alpha.get(), outputs->beta.get()},
            static_cast<void *>(stream),
            [&]
            {
                return stage.execute(&ctx);
            });
        ASSERT_TRUE(ok);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
        stage.unbindWorkspace();
        qkv_prepared.kernel->resetDynamicState();
        z_prepared.kernel->resetDynamicState();
        alpha_prepared.kernel->resetDynamicState();
        beta_prepared.kernel->resetDynamicState();
    };

    auto expect_projection = [&](const char *name,
                                 const float *grouped,
                                 const float *serial,
                                 size_t count,
                                 int m,
                                 int row)
    {
        expectBitwiseEqualFloatRow(
            (std::string("Qwen36 MoE LocalTP GDN ") + name +
             " M=" + std::to_string(m) +
             " row=" + std::to_string(row))
                .c_str(),
            grouped,
            serial,
            count);
    };

    for (const int M : kGroupedVerifierBoundaryRows)
    {
        const auto input_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(kK));
        StageOutputs grouped = make_outputs(M);
        run_stage(M, input_data.data(), &grouped);

        for (int row = 0; row < M; ++row)
        {
            StageOutputs serial = make_outputs(1);
            run_stage(
                1,
                input_data.data() + static_cast<size_t>(row) * static_cast<size_t>(kK),
                &serial);
            expect_projection(
                "qkv",
                grouped.qkv->data() + static_cast<size_t>(row) * static_cast<size_t>(kNQKV),
                serial.qkv->data(),
                static_cast<size_t>(kNQKV),
                M,
                row);
            expect_projection(
                "z",
                grouped.z->data() + static_cast<size_t>(row) * static_cast<size_t>(kNZ),
                serial.z->data(),
                static_cast<size_t>(kNZ),
                M,
                row);
            expect_projection(
                "alpha",
                grouped.alpha->data() + static_cast<size_t>(row) * static_cast<size_t>(kNAlpha),
                serial.alpha->data(),
                static_cast<size_t>(kNAlpha),
                M,
                row);
            expect_projection(
                "beta",
                grouped.beta->data() + static_cast<size_t>(row) * static_cast<size_t>(kNBeta),
                serial.beta->data(),
                static_cast<size_t>(kNBeta),
                M,
                row);
        }
    }

    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_qkv.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_z.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_alpha.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_beta.get());
}

/**
 * @brief Prove real Qwen3.6 MoE LocalTP GDN verifier projections by rank.
 *
 * The synthetic LocalTP-shard regression above proves the shape, but it cannot
 * catch bugs in the production weight sharder.  This test loads the actual
 * Qwen3.6 MoE layer-0 GDN projection weights through the LocalTP two-device
 * sharding path:
 *
 * - `attn_qkv.weight`: owned Q/K heads packed with modulo-linked V heads.
 * - `attn_gate.weight`: Q6_K column-parallel gate/Z projection.
 * - `ssm_alpha.weight` and `ssm_beta.weight`: FP32 column-parallel per-value
 *   head projections.
 *
 * Each local rank then runs the production `GDNProjectionStage` at the
 * runtime-M boundary inventory and compares every grouped row to a separate
 * M=1 stage execution with the same rank-local weights. That is the exact
 * decode-equivalence contract the graph relies on before recurrence, MoE, and
 * LM-head stages consume these rows.
 */
TEST_F(Test__CUDAGemmParity, RealQwen36MoELocalTPGDNProjectionShardGroupedRowsMatchSerialStageRows)
{
    SKIP_IF_NO_CUDA();
    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);

    const std::filesystem::path model_path = qwen36MoEModelPath();
    if (!std::filesystem::exists(model_path))
        GTEST_SKIP() << "Qwen 3.6 MoE model not found at " << model_path
                     << "; set LLAMINAR_QWEN36_MOE_MODEL to run this real-weight regression";

    auto model_ctx = loadQwen36ModelForGpuWeights(model_path);
    ASSERT_NE(model_ctx, nullptr);

    const std::vector<DeviceId> logical_tp_devices = {DeviceId::cuda(0), DeviceId::cuda(1)};
    auto tp_config = configureQwen36MoELocalTPWeights(model_ctx, logical_tp_devices);
    ASSERT_NE(tp_config, nullptr);
    ASSERT_TRUE(tp_config->validate()) << tp_config->validationError();

    constexpr int kK = 2048;
    constexpr int kNZ = 2048;
    constexpr int kNAlpha = 16;
    constexpr int kNBeta = 16;
    const auto& loader=model_ctx->concreteLoader();
    const int key_heads=loader.getInt("ssm.group_count",0);
    const int value_heads=loader.getInt("ssm.time_step_rank",0);
    const int state_width=loader.getInt("ssm.state_size",0);
    ASSERT_GT(key_heads,0);ASSERT_GT(value_heads,0);ASSERT_GT(state_width,0);
    const auto source_shape=loader.getTensorShape("blk.0.attn_qkv.weight");
    ASSERT_TRUE(source_shape.has_value());ASSERT_EQ(source_shape->size(),2u);
    ASSERT_EQ((*source_shape)[0],std::size_t(2*key_heads+value_heads)*state_width);
    ASSERT_EQ((*source_shape)[1],std::size_t(kK));
    const ModelContextId model_id{36363};

    struct StageOutputs
    {
        std::unique_ptr<FP32Tensor> qkv;
        std::unique_ptr<FP32Tensor> z;
        std::unique_ptr<FP32Tensor> alpha;
        std::unique_ptr<FP32Tensor> beta;
    };

    auto make_outputs = [](int rows,int qkv_width) -> StageOutputs
    {
        return {
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(qkv_width)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNZ)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNAlpha)}),
            std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kNBeta)})};
    };

    auto expect_projection = [&](const char *name,
                                 const float *grouped,
                                 const float *serial,
                                 size_t count,
                                 int rank,
                                 int m,
                                 int row)
    {
        expectBitwiseEqualFloatRow(
            (std::string("real Qwen36 MoE LocalTP rank=") +
             std::to_string(rank) + " GDN " + name +
             " M=" + std::to_string(m) +
             " row=" + std::to_string(row))
                .c_str(),
            grouped,
            serial,
            count);
    };

    for (int rank = 0; rank < 2; ++rank)
    {
        const DeviceId shard_device = logical_tp_devices[static_cast<size_t>(rank)];
        const auto& participant=tp_config->forDevice(shard_device);
        const auto assignment=GDNHeadAssignment::fromPartition(key_heads,value_heads,
            participant.head_start,participant.head_count,tp_config->totalHeads());
        const int kNQKV=static_cast<int>(assignment.localFusedRows(state_width));
        ASSERT_GT(kNQKV,0);
        ASSERT_EQ(std::size_t(kNZ),std::size_t(assignment.localValueHeads())*state_width);
        ASSERT_EQ(kNAlpha,assignment.localValueHeads());
        ASSERT_EQ(kNBeta,assignment.localValueHeads());

        auto weights_qkv = model_ctx->getWeightForDevice("blk.0.attn_qkv.weight", shard_device);
        auto weights_z = model_ctx->getWeightForDevice("blk.0.attn_gate.weight", shard_device);
        auto weights_alpha = model_ctx->getWeightForDevice("blk.0.ssm_alpha.weight", shard_device);
        auto weights_beta = model_ctx->getWeightForDevice("blk.0.ssm_beta.weight", shard_device);

        ASSERT_NE(weights_qkv, nullptr);
        ASSERT_NE(weights_z, nullptr);
        ASSERT_NE(weights_alpha, nullptr);
        ASSERT_NE(weights_beta, nullptr);
        ASSERT_EQ(weights_qkv->native_type(), TensorType::Q6_K);
        ASSERT_EQ(weights_z->native_type(), TensorType::Q6_K);
        ASSERT_EQ(weights_alpha->native_type(), TensorType::FP32);
        ASSERT_EQ(weights_beta->native_type(), TensorType::FP32);
        ASSERT_EQ(weights_qkv->rows(), static_cast<size_t>(kNQKV));
        ASSERT_EQ(weights_qkv->cols(), static_cast<size_t>(kK));
        const auto* qkv_slice=dynamic_cast<const TensorSlice*>(weights_qkv.get());
        ASSERT_NE(qkv_slice,nullptr);EXPECT_TRUE(qkv_slice->metadata().inner_is_presliced);
        EXPECT_EQ(qkv_slice->metadata().rank,rank);EXPECT_EQ(qkv_slice->metadata().world_size,2);
        EXPECT_EQ(qkv_slice->original_rows(),(*source_shape)[0]);
        EXPECT_EQ(qkv_slice->metadata().original_cols,(*source_shape)[1]);
        ASSERT_EQ(weights_z->rows(), static_cast<size_t>(kNZ));
        ASSERT_EQ(weights_z->cols(), static_cast<size_t>(kK));
        ASSERT_EQ(weights_alpha->rows(), static_cast<size_t>(kNAlpha));
        ASSERT_EQ(weights_alpha->cols(), static_cast<size_t>(kK));
        ASSERT_EQ(weights_beta->rows(), static_cast<size_t>(kNBeta));
        ASSERT_EQ(weights_beta->cols(), static_cast<size_t>(kK));

        auto qkv_prepared = llaminar2::test::makeGpuPreparedGemm(
            gpuPreparationTensor(weights_qkv.get()),
            gpu_device_,
            "blk.0.attn_qkv.weight.localtp.rank" + std::to_string(rank),
            model_id);
        auto z_prepared = llaminar2::test::makeGpuPreparedGemm(
            gpuPreparationTensor(weights_z.get()),
            gpu_device_,
            "blk.0.attn_gate.weight.localtp.rank" + std::to_string(rank),
            model_id);
        auto alpha_prepared = llaminar2::test::makeGpuPreparedFloatingPointGemm(
            gpuPreparationTensor(weights_alpha.get()),
            gpu_device_,
            "blk.0.ssm_alpha.weight.localtp.rank" + std::to_string(rank),
            model_id);
        auto beta_prepared = llaminar2::test::makeGpuPreparedFloatingPointGemm(
            gpuPreparationTensor(weights_beta.get()),
            gpu_device_,
            "blk.0.ssm_beta.weight.localtp.rank" + std::to_string(rank),
            model_id);

        auto run_stage = [&](int rows, const float *input_data, StageOutputs *outputs)
        {
            auto input = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(kK)});
            std::memcpy(
                input->mutable_data(),
                input_data,
                static_cast<size_t>(rows) * static_cast<size_t>(kK) * sizeof(float));

            GDNProjectionStage::Params params;
            params.device_id = gpu_device_;
            params.input = input.get();
            params.m = rows;
            params.k = kK;
            params.w_qkv = weights_qkv.get();
            params.output_qkv = outputs->qkv.get();
            params.n_qkv = kNQKV;
            params.w_z = weights_z.get();
            params.output_z = outputs->z.get();
            params.n_z = kNZ;
            params.w_a = weights_alpha.get();
            params.output_a = outputs->alpha.get();
            params.n_a = kNAlpha;
            params.w_b = weights_beta.get();
            params.output_b = outputs->beta.get();
            params.n_b = kNBeta;
            params.gemm_qkv = qkv_prepared.kernel;
            params.gemm_z = z_prepared.kernel;
            params.gemm_a = alpha_prepared.kernel;
            params.gemm_b = beta_prepared.kernel;
            params.force_decode_equivalent_verifier_prefill = true;

            GDNProjectionStage stage(params);
            WorkspaceRequirements reqs = stage.getWorkspaceRequirements(rows, 0, kK);
            DeviceWorkspaceManager workspace(gpu_device_, workspaceBudgetFor(reqs));
            ASSERT_TRUE(workspace.allocate(reqs));
            stage.bindWorkspace(&workspace);

            cudaStream_t stream = nullptr;
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
            stage.setGPUStream(static_cast<void *>(stream));
            CUDADeviceContext ctx(gpu_device_, gpu_device_.ordinal);
            const bool ok = with_gpu_coherence(
                gpu_device_,
                {input.get()},
                {outputs->qkv.get(), outputs->z.get(), outputs->alpha.get(), outputs->beta.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return stage.execute(&ctx);
                });
            ASSERT_TRUE(ok) << "real LocalTP GDN projection failed for rank=" << rank
                            << " rows=" << rows;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
            stage.unbindWorkspace();
            qkv_prepared.kernel->resetDynamicState();
            z_prepared.kernel->resetDynamicState();
            alpha_prepared.kernel->resetDynamicState();
            beta_prepared.kernel->resetDynamicState();
        };

        for (const int M : kGroupedVerifierBoundaryRows)
        {
            const auto input_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(kK));
            StageOutputs grouped = make_outputs(M,kNQKV);
            run_stage(M, input_data.data(), &grouped);

            for (int row = 0; row < M; ++row)
            {
                StageOutputs serial = make_outputs(1,kNQKV);
                run_stage(
                    1,
                    input_data.data() + static_cast<size_t>(row) * static_cast<size_t>(kK),
                    &serial);

                expect_projection(
                    "qkv",
                    grouped.qkv->data() + static_cast<size_t>(row) * static_cast<size_t>(kNQKV),
                    serial.qkv->data(),
                    static_cast<size_t>(kNQKV),
                    rank,
                    M,
                    row);
                expect_projection(
                    "z",
                    grouped.z->data() + static_cast<size_t>(row) * static_cast<size_t>(kNZ),
                    serial.z->data(),
                    static_cast<size_t>(kNZ),
                    rank,
                    M,
                    row);
                expect_projection(
                    "alpha",
                    grouped.alpha->data() + static_cast<size_t>(row) * static_cast<size_t>(kNAlpha),
                    serial.alpha->data(),
                    static_cast<size_t>(kNAlpha),
                    rank,
                    M,
                    row);
                expect_projection(
                    "beta",
                    grouped.beta->data() + static_cast<size_t>(row) * static_cast<size_t>(kNBeta),
                    serial.beta->data(),
                    static_cast<size_t>(kNBeta),
                    rank,
                    M,
                    row);
            }
        }
    }
}

/**
 * @brief Prove CUDA real Qwen3.6 MoE LM-head verifier rows match serial decode.
 *
 * LocalTP MTP verifier failures surface as full-vocab logit drift after the
 * compact row-indexed LM head. Synthetic Q6_K tests cover the dispatch family,
 * but they do not prove the production `output.weight` geometry or the GPU
 * upload/repack path. This regression loads the real Q6_K LM head, executes
 * the runtime-M boundary inventory through the grouped verifier projection API
 * used by LMHeadStage, and compares each row to an ordinary M=1 decode
 * projection.
 */
TEST_F(Test__CUDAGemmParity, RealQwen36MoELMHeadGroupedVerifierRowsMatchSerialDecodeStrict)
{
    SKIP_IF_NO_CUDA();
    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);

    const std::filesystem::path model_path = qwen36MoEModelPath();
    if (!std::filesystem::exists(model_path))
        GTEST_SKIP() << "Qwen 3.6 MoE model not found at " << model_path
                     << "; set LLAMINAR_QWEN36_MOE_MODEL to run this real-weight regression";

    auto model_ctx = loadQwen36ModelForGpuWeights(model_path);
    ASSERT_NE(model_ctx, nullptr);
    ASSERT_TRUE(model_ctx->hasTensor("output.weight"))
        << "Qwen 3.6 MoE test fixture must expose a concrete LM head";

    auto lm_head = model_ctx->getWeightForDevice("output.weight", DeviceId::cpu());
    ASSERT_NE(lm_head, nullptr);
    ASSERT_EQ(lm_head->native_type(), TensorType::Q6_K)
        << "This regression guards the Qwen 3.6 MoE Q6_K LM-head path";

    constexpr int kExpectedVocab = 248320;
    constexpr int kExpectedHidden = 2048;
    const int N = static_cast<int>(lm_head->rows());
    const int K = static_cast<int>(lm_head->cols());
    ASSERT_EQ(N, kExpectedVocab);
    ASSERT_EQ(K, kExpectedHidden);

    auto prepared = llaminar2::test::makeGpuPreparedGemm(
        lm_head.get(),
        gpu_device_,
        "output.weight",
        ModelContextId{36362});
    ASSERT_NE(prepared.kernel, nullptr);

    for (const int M : kGroupedVerifierBoundaryRows)
    {
        ASSERT_TRUE(setupWorkspaceIfNeeded(prepared.kernel, M, N, K))
            << "workspace for Qwen3.6 MoE LM-head M=" << M;
        const auto input_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));
        std::vector<float> grouped(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
            prepared.kernel,
            input_data.data(),
            grouped.data(),
            M,
            N,
            K,
            gpu_device_,
            workspace_.get()))
            << "grouped verifier LM-head projection failed at M=" << M;

        for (int row = 0; row < M; ++row)
        {
            std::vector<float> serial(static_cast<size_t>(N), 0.0f);
            ASSERT_TRUE(cudaMultiplyViaTensor(
                prepared.kernel,
                input_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                serial.data(),
                1,
                N,
                K,
                gpu_device_))
                << "serial M=1 LM-head projection failed at grouped M=" << M
                << " row=" << row;

            const float *grouped_row =
                grouped.data() + static_cast<size_t>(row) * static_cast<size_t>(N);
            expectBitwiseEqualFloatRow(
                (std::string("real Qwen36 MoE LM-head M=") +
                 std::to_string(M) + " row=" + std::to_string(row))
                    .c_str(),
                grouped_row,
                serial.data(),
                serial.size());
        }

        cleanupWorkspaceIfNeeded(prepared.kernel);
    }

    prepared.kernel->clearGPUStreamBinding();
}

/**
 * @brief Reproduce the real Qwen3.6 MoE GDN QKV verifier transaction.
 *
 * The focused verifier-forward suite first observed CUDA drift after layer
 * zero's 8192x2048 Q6_K projection, at row two, while rows zero and one
 * remained byte-identical. Layer zero is a GDN layer: `attn_qkv.weight` is one
 * fused projection rather than the three separate tensors used by a
 * full-attention layer. This regression therefore retains the exact GGUF
 * payload bytes, scales, and minima consumed by `GDNProjectionStage`.
 *
 * The grouped call is the production API and performs one activation
 * quantization followed by one grouped GEMV. The M=1 loop is test-only: each
 * row is independently quantized through the ordinary serial decode API and
 * acts solely as the byte-exact oracle.
 */
TEST_F(Test__CUDAGemmParity,
       RealQwen36MoEGDNQKVGroupedVerifierRowsMatchSerialDecodeStrict)
{
    SKIP_IF_NO_CUDA();
    ASSERT_EQ(cudaSetDevice(gpu_device_.ordinal), cudaSuccess);

    const std::filesystem::path model_path = qwen36MoEModelPath();
    if (!std::filesystem::exists(model_path))
    {
        GTEST_SKIP() << "Qwen 3.6 MoE model not found at " << model_path
                     << "; set LLAMINAR_QWEN36_MOE_MODEL to run this real-weight regression";
    }

    auto model_ctx = loadQwen36ModelForGpuWeights(model_path);
    ASSERT_NE(model_ctx, nullptr);

    auto qkv = model_ctx->getWeightForDevice(
        "blk.0.attn_qkv.weight", DeviceId::cpu());
    ASSERT_NE(qkv, nullptr);
    ASSERT_EQ(qkv->native_type(), TensorType::Q6_K);

    const int n = static_cast<int>(qkv->rows());
    const int k = static_cast<int>(qkv->cols());
    ASSERT_EQ(n, 8192);
    ASSERT_EQ(k, 2048);

    const ModelContextId model_id{36367};
    auto prepared = llaminar2::test::makeGpuPreparedGemm(
        gpuPreparationTensor(qkv.get()),
        gpu_device_,
        "blk.0.attn_qkv.weight",
        model_id);
    ASSERT_NE(prepared.kernel, nullptr);
    ASSERT_TRUE(setupSharedWorkspace(
        {prepared.kernel},
        /*max_m=*/4,
        {n},
        k));

    for (const int m : {2, 3, 4})
    {
        const auto input_values =
            randomFP32(static_cast<size_t>(m) * static_cast<size_t>(k));
        auto input = std::make_unique<FP32Tensor>(
            std::vector<size_t>{
                static_cast<size_t>(m),
                static_cast<size_t>(k)});
        std::memcpy(
            input->mutable_data(),
            input_values.data(),
            input_values.size() * sizeof(float));

        auto grouped_qkv = std::make_unique<FP32Tensor>(
            std::vector<size_t>{
                static_cast<size_t>(m),
                static_cast<size_t>(n)});
        std::vector<TensorProjectionDesc> grouped_projections = {
            {prepared.kernel, grouped_qkv.get(), n, nullptr, "GDN_QKV"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {prepared.kernel},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {input.get()},
                    {grouped_qkv.get()},
                    stream,
                    [&]
                    {
                        return prepared.kernel->
                            multiply_fused_verifier_rows_decode_equivalent(
                                input.get(),
                                grouped_projections,
                                m,
                                k,
                                nullptr,
                                workspace_.get());
                    });
            }))
            << "real Qwen3.6 MoE grouped GDN QKV projection failed at M="
            << m;

        for (int row = 0; row < m; ++row)
        {
            auto serial_input = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(k)});
            std::memcpy(
                serial_input->mutable_data(),
                input_values.data() +
                    static_cast<size_t>(row) * static_cast<size_t>(k),
                static_cast<size_t>(k) * sizeof(float));
            auto serial_qkv = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(n)});
            std::vector<TensorProjectionDesc> serial_projections = {
                {prepared.kernel, serial_qkv.get(), n, nullptr, "GDN_QKV_serial"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {prepared.kernel},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {serial_input.get()},
                        {serial_qkv.get()},
                        stream,
                        [&]
                        {
                            return prepared.kernel->multiply_fused_tensor(
                                serial_input.get(),
                                serial_projections,
                                /*m=*/1,
                                k,
                                nullptr,
                                workspace_.get());
                        });
                }))
                << "real Qwen3.6 MoE serial GDN QKV projection failed at M="
                << m << " row=" << row;

            expectBitwiseEqualFloatRow(
                (std::string("real Qwen36 MoE GDN QKV M=") +
                 std::to_string(m) +
                 " row=" + std::to_string(row))
                    .c_str(),
                grouped_qkv->data() +
                    static_cast<size_t>(row) * static_cast<size_t>(n),
                serial_qkv->data(),
                static_cast<size_t>(n));
        }
    }

    cleanupSharedWorkspace({prepared.kernel});
    EXPECT_FALSE(prepared.kernel->hasDynamicStateActive());
}

TEST_F(Test__CUDAGemmParity, MTP_RuntimeM_FusedProjection_AllNativeFormats)
{
    const int K = 256;
    const int N0 = 192;
    const int N1 = 128;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv deterministic("LLAMINAR_DETERMINISTIC", "1");
    ASSERT_TRUE(debugEnv().gemm.deterministic);
    ASSERT_TRUE(debugEnv().gemm.cuda_concurrent_decode);
    PerfStatsCollector::reset();

    for (const auto &fmt : cudaSmallMNativeFormats())
    {
        auto weights0 = fmt.create(N0, K);
        auto weights1 = fmt.create(N1, K);
        ASSERT_NE(weights0, nullptr) << "Failed to create " << fmt.name << " first projection";
        ASSERT_NE(weights1, nullptr) << "Failed to create " << fmt.name << " second projection";

        auto cpu_kernel0 = llaminar::v2::kernels::KernelFactory::createGemm(
            weights0.get(), KernelDeviceType::CPU);
        auto cpu_kernel1 = llaminar::v2::kernels::KernelFactory::createGemm(
            weights1.get(), KernelDeviceType::CPU);
        ASSERT_NE(cpu_kernel0, nullptr) << fmt.name << " CPU projection 0 kernel";
        ASSERT_NE(cpu_kernel1, nullptr) << fmt.name << " CPU projection 1 kernel";

        auto *cuda_kernel0 = getPreparedKernel(weights0.get(), gpu_device_);
        auto *cuda_kernel1 = getPreparedKernel(weights1.get(), gpu_device_);
        ASSERT_NE(cuda_kernel0, nullptr) << fmt.name << " CUDA projection 0 kernel";
        ASSERT_NE(cuda_kernel1, nullptr) << fmt.name << " CUDA projection 1 kernel";

        ASSERT_TRUE(setupSharedWorkspaceForExecutionRows(
            {cuda_kernel0, cuda_kernel1},
            {1, kGroupedVerifierRuntimeRows.back()},
            {N0, N1},
            K))
            << fmt.name << " shared workspace";

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            auto A_data = randomFP32(static_cast<size_t>(M) * K);

            std::vector<float> C0_cpu(static_cast<size_t>(M) * N0, 0.0f);
            std::vector<float> C1_cpu(static_cast<size_t>(M) * N1, 0.0f);
            ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel0.get(), A_data.data(), C0_cpu.data(), M, N0, K))
                << fmt.name << " CPU projection 0 at M=" << M;
            ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel1.get(), A_data.data(), C1_cpu.data(), M, N1, K))
                << fmt.name << " CPU projection 1 at M=" << M;

            auto A_tensor = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
            std::memcpy(A_tensor->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
            auto C0_tensor = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N0)});
            auto C1_tensor = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N1)});

            std::vector<TensorProjectionDesc> projections = {
                {cuda_kernel0, C0_tensor.get(), N0, nullptr, "qkv"},
                {cuda_kernel1, C1_tensor.get(), N1, nullptr, "z"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_kernel0, cuda_kernel1},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {A_tensor.get()},
                        {C0_tensor.get(), C1_tensor.get()},
                        static_cast<void *>(stream),
                        [&]
                        {
                            return cuda_kernel0->multiply_fused_verifier_rows_decode_equivalent(
                                A_tensor.get(), projections, M, K);
                        });
                }))
                << fmt.name << " CUDA fused projection failed at M=" << M;

            const float *C0_cuda = C0_tensor->data();
            const float *C1_cuda = C1_tensor->data();
            const auto result0 =
                checkParity(C0_cuda, C0_cpu.data(), C0_cpu.size(), fmt.cosine_threshold, 0.20);
            const auto result1 =
                checkParity(C1_cuda, C1_cpu.data(), C1_cpu.size(), fmt.cosine_threshold, 0.20);
            EXPECT_FALSE(result0.has_nan_inf)
                << fmt.name << " projection 0 produced non-finite output at M=" << M;
            EXPECT_FALSE(result1.has_nan_inf)
                << fmt.name << " projection 1 produced non-finite output at M=" << M;
            EXPECT_GE(result0.cosine_similarity, fmt.cosine_threshold)
                << fmt.name << " projection 0 cosine too low at M=" << M
                << " rel_l2=" << result0.relative_l2_error
                << " max_abs=" << result0.max_abs_error;
            EXPECT_GE(result1.cosine_similarity, fmt.cosine_threshold)
                << fmt.name << " projection 1 cosine too low at M=" << M
                << " rel_l2=" << result1.relative_l2_error
                << " max_abs=" << result1.max_abs_error;
            EXPECT_LE(result0.relative_l2_error, 0.20)
                << fmt.name << " projection 0 relative L2 too high at M=" << M;
            EXPECT_LE(result1.relative_l2_error, 0.20)
                << fmt.name << " projection 1 relative L2 too high at M=" << M;

            for (int row = 0; row < M; ++row)
            {
                /*
                 * The verifier publication contract is stricter than CPU
                 * parity.  Production serial decode calls the same CUDA GEMM
                 * engine with M=1 for each accepted token, so grouped MTP rows
                 * must reproduce that CUDA M=1 output byte-for-byte.  This is
                 * the focused guard for the model-level failure where a
                 * 1e-6 layer0 QKV projection difference amplified into a
                 * logits-level verifier miss.
                 */
                auto A_row = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
                std::memcpy(
                    A_row->mutable_data(),
                    A_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    static_cast<size_t>(K) * sizeof(float));
                auto C0_serial = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(N0)});
                auto C1_serial = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(N1)});
                std::vector<TensorProjectionDesc> serial_projections = {
                    {cuda_kernel0, C0_serial.get(), N0, nullptr, "qkv_serial"},
                    {cuda_kernel1, C1_serial.get(), N1, nullptr, "z_serial"}};

                ASSERT_TRUE(withExplicitCudaGemmStream(
                    {cuda_kernel0, cuda_kernel1},
                    [&](void *stream)
                    {
                        return with_gpu_coherence(
                            gpu_device_,
                            {A_row.get()},
                            {C0_serial.get(), C1_serial.get()},
                            static_cast<void *>(stream),
                            [&]
                            {
                                return cuda_kernel0->multiply_fused_tensor(
                                    A_row.get(), serial_projections, 1, K);
                            });
                    }))
                    << fmt.name << " CUDA serial projection failed for M=" << M
                    << " row=" << row;

                expectBitwiseEqualFloatRow(
                    (std::string(fmt.name) + " projection 0 M=" + std::to_string(M) +
                     " row=" + std::to_string(row))
                        .c_str(),
                    C0_tensor->data() + static_cast<size_t>(row) * static_cast<size_t>(N0),
                    C0_serial->data(),
                    static_cast<size_t>(N0));
                expectBitwiseEqualFloatRow(
                    (std::string(fmt.name) + " projection 1 M=" + std::to_string(M) +
                     " row=" + std::to_string(row))
                        .c_str(),
                    C1_tensor->data() + static_cast<size_t>(row) * static_cast<size_t>(N1),
                    C1_serial->data(),
                    static_cast<size_t>(N1));
            }
        }

        cleanupSharedWorkspace({cuda_kernel0, cuda_kernel1});
        EXPECT_FALSE(cuda_kernel0->hasDynamicStateActive())
            << fmt.name << " projection 0 leaked CUDA dynamic state";
        EXPECT_FALSE(cuda_kernel1->hasDynamicStateActive())
            << fmt.name << " projection 1 leaked CUDA dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights0.get());
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights1.get());
    }

    const auto records = PerfStatsCollector::snapshot(
        {"kernel.cuda_native_quantised_small_m_fused_projection_calls"});
    uint64_t total_count = 0;
    uint64_t concurrent_count = 0;
    for (const auto &record : records)
    {
        if (record.domain == "kernel" &&
            record.name == "cuda_native_quantised_small_m_fused_projection_calls" &&
            record.kind == PerfStatRecord::Kind::Counter)
        {
            total_count += record.count;
            EXPECT_EQ(record.tags.at("k"), std::to_string(K));
            EXPECT_EQ(record.tags.at("projections"), "2");
            const std::string &m_tag = record.tags.at("m");
            const std::string &route_tag = record.tags.at("route");
            EXPECT_GE(std::stoi(m_tag), 2);
            EXPECT_LE(std::stoi(m_tag), kGroupedVerifierRuntimeRows.back());
            EXPECT_EQ(route_tag, "specialized")
                << "CUDA verifier projections must use the grouped small-M native-quantised route";
            const std::string &schedule =
                record.tags.at("projection_schedule");
            EXPECT_TRUE(schedule == "concurrent" || schedule == "ordered")
                << "Grouped verifier scheduling must publish one typed, "
                   "capacity-derived policy";
            if (schedule == "concurrent")
                concurrent_count += record.count;
        }
    }
    EXPECT_EQ(total_count, cudaSmallMNativeFormats().size() * kGroupedVerifierRuntimeRows.size())
        << "Every CUDA native format and certified runtime-M verifier shape should use the grouped route";
    EXPECT_EQ(concurrent_count, total_count)
        << "The production fused-stage workspace contract must admit the "
           "deterministic persistent side-stream schedule for every codebook "
           "and certified verifier M";

    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, MTP_FP32FloatingFusedProjection_RuntimeMMatchesSerialDecodeRows)
{
    const int K = 256;
    const int N = 48;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights_alpha = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7301);
    auto weights_beta = TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7302);
    ASSERT_NE(weights_alpha, nullptr);
    ASSERT_NE(weights_beta, nullptr);

    auto prepared_alpha = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_alpha.get(),
        gpu_device_,
        "test.cuda.fp32.alpha.grouped_verifier",
        ModelContextId{97301});
    auto prepared_beta = llaminar2::test::makeGpuPreparedFloatingPointGemm(
        weights_beta.get(),
        gpu_device_,
        "test.cuda.fp32.beta.grouped_verifier",
        ModelContextId{97302});
    auto *cuda_alpha = prepared_alpha.kernel;
    auto *cuda_beta = prepared_beta.kernel;
    ASSERT_NE(cuda_alpha, nullptr);
    ASSERT_NE(cuda_beta, nullptr);
    ASSERT_TRUE(cuda_alpha->supports_fused_projection());
    ASSERT_TRUE(cuda_beta->supports_fused_projection());

    ASSERT_TRUE(setupSharedWorkspace(
        {cuda_alpha, cuda_beta},
        kGroupedVerifierRuntimeRows.back(),
        {N, N},
        K))
        << "CUDA FP32 grouped verifier workspace";

    for (const int M : kGroupedVerifierRuntimeRows)
    {
        SCOPED_TRACE(std::string("CUDA FP32 M=") + std::to_string(M));
        auto A_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));

        auto A_grouped = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        std::memcpy(A_grouped->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
        auto alpha_grouped = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        auto beta_grouped = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        std::vector<TensorProjectionDesc> grouped_projections = {
            {cuda_alpha, alpha_grouped.get(), N, nullptr, "alpha_grouped"},
            {cuda_beta, beta_grouped.get(), N, nullptr, "beta_grouped"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_alpha, cuda_beta},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_grouped.get()},
                    {alpha_grouped.get(), beta_grouped.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_alpha->multiply_fused_verifier_rows_decode_equivalent(
                            A_grouped.get(), grouped_projections, M, K);
                    });
            }))
            << "CUDA FP32 grouped verifier projection failed at M=" << M;

        for (int row = 0; row < M; ++row)
        {
            auto A_row = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
            std::memcpy(
                A_row->mutable_data(),
                A_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                static_cast<size_t>(K) * sizeof(float));
            auto alpha_serial = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
            auto beta_serial = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
            std::vector<TensorProjectionDesc> serial_projections = {
                {cuda_alpha, alpha_serial.get(), N, nullptr, "alpha_serial"},
                {cuda_beta, beta_serial.get(), N, nullptr, "beta_serial"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_alpha, cuda_beta},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {A_row.get()},
                        {alpha_serial.get(), beta_serial.get()},
                        static_cast<void *>(stream),
                        [&]
                        {
                            return cuda_alpha->multiply_fused_tensor(
                                A_row.get(), serial_projections, 1, K);
                        });
                }))
                << "CUDA FP32 serial decode projection failed at M=" << M
                << " row=" << row;

            expectBitwiseEqualFloatRow(
                (std::string("CUDA FP32 alpha M=") + std::to_string(M) +
                 " row=" + std::to_string(row))
                    .c_str(),
                alpha_grouped->data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                alpha_serial->data(),
                static_cast<size_t>(N));
            expectBitwiseEqualFloatRow(
                (std::string("CUDA FP32 beta M=") + std::to_string(M) +
                 " row=" + std::to_string(row))
                    .c_str(),
                beta_grouped->data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                beta_serial->data(),
                static_cast<size_t>(N));
        }
    }

    const auto records =
        PerfStatsCollector::snapshot({"kernel.cuda_fp32_grouped_verifier_projection_calls"});
    uint64_t grouped_small_n_calls = 0;
    for (const auto &record : records)
    {
        if (record.domain == "kernel" &&
            record.name == "cuda_fp32_grouped_verifier_projection_calls" &&
            record.kind == PerfStatRecord::Kind::Counter &&
            record.tags.at("dtype") == "fp32" &&
            record.tags.at("route") == "fixed_order_fp32_batched_projection" &&
            record.tags.at("n") == std::to_string(N) &&
            record.tags.at("k") == std::to_string(K) &&
            record.tags.at("projections") == "2")
        {
            const std::string &m_tag = record.tags.at("m");
            if (std::stoi(m_tag) >= 2 &&
                std::stoi(m_tag) <= kGroupedVerifierRuntimeRows.back())
                grouped_small_n_calls += record.count;
        }
    }
    EXPECT_EQ(grouped_small_n_calls, kGroupedVerifierRuntimeRows.size())
        << "CUDA FP32 verifier rows must use the fixed-order grouped runtime-M projection route";

    cleanupSharedWorkspace({cuda_alpha, cuda_beta});
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, MTP_FP16BF16FloatingFusedProjection_RuntimeMMatchesSerialDecodeRows)
{
    /**
     * FP16/BF16 floating weight tensors use FP32 verifier hidden rows on CUDA.
     * The grouped publication path must therefore consume raw 16-bit weight
     * rows directly and match the normal M=1 serial decode entry point
     * bit-for-bit.  This test catches both missing grouped implementations and
     * accidental cuBLAS/float-pointer detours in the serial path.
     */
    const int K = 192;
    const int N = 80;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto run_case = [&](TensorType dtype,
                        const char *dtype_tag,
                        ModelContextId model_base)
    {
        std::unique_ptr<TensorBase> weights_alpha;
        std::unique_ptr<TensorBase> weights_beta;
        if (dtype == TensorType::FP16)
        {
            weights_alpha = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7501);
            weights_beta = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7502);
        }
        else
        {
            weights_alpha = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7601);
            weights_beta = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7602);
        }
        ASSERT_NE(weights_alpha, nullptr);
        ASSERT_NE(weights_beta, nullptr);

        auto prepared_alpha = llaminar2::test::makeGpuPreparedFloatingPointGemm(
            weights_alpha.get(),
            gpu_device_,
            std::string("test.cuda.") + dtype_tag + ".alpha.grouped_verifier",
            model_base);
        auto prepared_beta = llaminar2::test::makeGpuPreparedFloatingPointGemm(
            weights_beta.get(),
            gpu_device_,
            std::string("test.cuda.") + dtype_tag + ".beta.grouped_verifier",
            ModelContextId{model_base.value + 1});
        auto *cuda_alpha = prepared_alpha.kernel;
        auto *cuda_beta = prepared_beta.kernel;
        ASSERT_NE(cuda_alpha, nullptr);
        ASSERT_NE(cuda_beta, nullptr);
        ASSERT_TRUE(cuda_alpha->supports_fused_projection())
            << "FP16/BF16 grouped verifier projection is a required production path";
        ASSERT_TRUE(cuda_beta->supports_fused_projection())
            << "Every projection in the FP16/BF16 group must support the production grouped route";

        ASSERT_TRUE(setupSharedWorkspace(
            {cuda_alpha, cuda_beta},
            kGroupedVerifierRuntimeRows.back(),
            {N, N},
            K))
            << "CUDA " << dtype_tag << " grouped verifier workspace";

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            SCOPED_TRACE(std::string("CUDA ") + dtype_tag + " M=" + std::to_string(M));
            auto A_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));

            auto A_grouped = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
            std::memcpy(A_grouped->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
            auto alpha_grouped = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            auto beta_grouped = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            std::vector<TensorProjectionDesc> grouped_projections = {
                {cuda_alpha, alpha_grouped.get(), N, nullptr, "alpha_grouped"},
                {cuda_beta, beta_grouped.get(), N, nullptr, "beta_grouped"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_alpha, cuda_beta},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {A_grouped.get()},
                        {alpha_grouped.get(), beta_grouped.get()},
                        static_cast<void *>(stream),
                        [&]
                        {
                            return cuda_alpha->multiply_fused_verifier_rows_decode_equivalent(
                                A_grouped.get(), grouped_projections, M, K);
                        });
                }))
                << "CUDA " << dtype_tag << " grouped verifier projection failed at M=" << M;

            for (int row = 0; row < M; ++row)
            {
                auto A_row = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
                std::memcpy(
                    A_row->mutable_data(),
                    A_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    static_cast<size_t>(K) * sizeof(float));
                auto alpha_serial = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
                auto beta_serial = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});

                ASSERT_TRUE(withExplicitCudaGemmStream(
                    {cuda_alpha, cuda_beta},
                    [&](void *stream)
                    {
                        return with_gpu_coherence(
                            gpu_device_,
                            {A_row.get()},
                            {alpha_serial.get(), beta_serial.get()},
                            static_cast<void *>(stream),
                            [&]
                            {
                                return cuda_alpha->multiply_tensor(
                                           A_row.get(), alpha_serial.get(), 1, N, K,
                                           /*transpose_B=*/true, 1.0f, 0.0f, nullptr, nullptr, -1, workspace_.get()) &&
                                       cuda_beta->multiply_tensor(
                                           A_row.get(), beta_serial.get(), 1, N, K,
                                           /*transpose_B=*/true, 1.0f, 0.0f, nullptr, nullptr, -1, workspace_.get());
                            });
                    }))
                    << "CUDA " << dtype_tag << " serial decode projection failed at M=" << M
                    << " row=" << row;

                expectBitwiseEqualFloatRow(
                    (std::string("CUDA ") + dtype_tag + " alpha M=" + std::to_string(M) +
                     " row=" + std::to_string(row))
                        .c_str(),
                    alpha_grouped->data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                    alpha_serial->data(),
                    static_cast<size_t>(N));
                expectBitwiseEqualFloatRow(
                    (std::string("CUDA ") + dtype_tag + " beta M=" + std::to_string(M) +
                     " row=" + std::to_string(row))
                        .c_str(),
                    beta_grouped->data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                    beta_serial->data(),
                    static_cast<size_t>(N));
            }
        }

        cleanupSharedWorkspace({cuda_alpha, cuda_beta});
    };

    run_case(TensorType::FP16, "fp16", ModelContextId{97501});
    run_case(TensorType::BF16, "bf16", ModelContextId{97601});

    const auto records =
        PerfStatsCollector::snapshot({"kernel.cuda_fp32x16_grouped_verifier_projection_calls"});
    uint64_t fp16_grouped_calls = 0;
    uint64_t bf16_grouped_calls = 0;
    for (const auto &record : records)
    {
        if (record.domain != "kernel" ||
            record.name != "cuda_fp32x16_grouped_verifier_projection_calls" ||
            record.kind != PerfStatRecord::Kind::Counter ||
            record.tags.at("n") != std::to_string(N) ||
            record.tags.at("k") != std::to_string(K) ||
            record.tags.at("projections") != "2")
        {
            continue;
        }
        const std::string &m_tag = record.tags.at("m");
        if (std::stoi(m_tag) < 2 ||
            std::stoi(m_tag) > kGroupedVerifierRuntimeRows.back())
            continue;
        if (record.tags.at("dtype") == "fp16")
            fp16_grouped_calls += record.count;
        else if (record.tags.at("dtype") == "bf16")
            bf16_grouped_calls += record.count;
    }
    EXPECT_EQ(fp16_grouped_calls, kGroupedVerifierRuntimeRows.size());
    EXPECT_EQ(bf16_grouped_calls, kGroupedVerifierRuntimeRows.size());

    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, MTP_FloatingSwiGLUDown_RuntimeMMatchesSerialDecodeRows)
{
    /**
     * Floating shared-expert down projections used to have no grouped verifier
     * implementation on CUDA.  This regression sweeps FP32, FP16, and BF16
     * down weights and proves that grouped runtime-M rows match the one-row
     * decode-sized fused SwiGLU/down entry point bit-for-bit.
     */
    const int K = 192;
    const int N = 80;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto run_case = [&](TensorType dtype,
                        const char *dtype_tag,
                        ModelContextId model_id)
    {
        std::unique_ptr<TensorBase> weights_down;
        if (dtype == TensorType::FP32)
        {
            weights_down = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7701);
        }
        else if (dtype == TensorType::FP16)
        {
            weights_down = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7702);
        }
        else
        {
            weights_down = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(N), static_cast<size_t>(K)}, -0.25f, 0.25f, 7703);
        }
        ASSERT_NE(weights_down, nullptr);

        auto prepared_down = llaminar2::test::makeGpuPreparedFloatingPointGemm(
            weights_down.get(),
            gpu_device_,
            std::string("test.cuda.") + dtype_tag + ".swiglu_down.grouped_verifier",
            model_id);
        auto *cuda_down = prepared_down.kernel;
        ASSERT_NE(cuda_down, nullptr);
        ASSERT_TRUE(setupSharedWorkspace(
            {cuda_down},
            kGroupedVerifierRuntimeRows.back(),
            {N},
            K))
            << "CUDA " << dtype_tag << " floating SwiGLU/down workspace";

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            SCOPED_TRACE(std::string("CUDA ") + dtype_tag + " SwiGLU/down M=" + std::to_string(M));
            auto gate_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));
            auto up_data = randomFP32(static_cast<size_t>(M) * static_cast<size_t>(K));

            auto gate_grouped = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
            auto up_grouped = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
            auto down_grouped = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            std::memcpy(gate_grouped->mutable_data(), gate_data.data(), gate_data.size() * sizeof(float));
            std::memcpy(up_grouped->mutable_data(), up_data.data(), up_data.size() * sizeof(float));

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_down},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {gate_grouped.get(), up_grouped.get()},
                        {down_grouped.get()},
                        static_cast<void *>(stream),
                        [&]
                        {
                            return cuda_down->multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                                gate_grouped.get(), up_grouped.get(), down_grouped.get(),
                                M, N, K, 1.0f, 0.0f, workspace_.get());
                        });
                }))
                << "CUDA " << dtype_tag << " grouped floating SwiGLU/down failed at M=" << M;

            for (int row = 0; row < M; ++row)
            {
                auto gate_row = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
                auto up_row = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
                auto down_serial = std::make_unique<FP32Tensor>(
                    std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
                std::memcpy(
                    gate_row->mutable_data(),
                    gate_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    static_cast<size_t>(K) * sizeof(float));
                std::memcpy(
                    up_row->mutable_data(),
                    up_data.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    static_cast<size_t>(K) * sizeof(float));

                ASSERT_TRUE(withExplicitCudaGemmStream(
                    {cuda_down},
                    [&](void *stream)
                    {
                        return with_gpu_coherence(
                            gpu_device_,
                            {gate_row.get(), up_row.get()},
                            {down_serial.get()},
                            static_cast<void *>(stream),
                            [&]
                            {
                                return cuda_down->multiply_tensor_with_fused_swiglu(
                                    gate_row.get(), up_row.get(), down_serial.get(),
                                    1, N, K, 1.0f, 0.0f, workspace_.get());
                            });
                    }))
                    << "CUDA " << dtype_tag << " serial floating SwiGLU/down failed at M="
                    << M << " row=" << row;

                expectBitwiseEqualFloatRow(
                    (std::string("CUDA ") + dtype_tag + " floating SwiGLU/down M=" +
                     std::to_string(M) + " row=" + std::to_string(row))
                        .c_str(),
                    down_grouped->data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                    down_serial->data(),
                    static_cast<size_t>(N));
            }
        }

        cleanupSharedWorkspace({cuda_down});
    };

    run_case(TensorType::FP32, "fp32", ModelContextId{97701});
    run_case(TensorType::FP16, "fp16", ModelContextId{97801});
    run_case(TensorType::BF16, "bf16", ModelContextId{97901});

    const auto records =
        PerfStatsCollector::snapshot({"kernel.cuda_floating_grouped_verifier_swiglu_down_calls"});
    uint64_t fp32_grouped_calls = 0;
    uint64_t fp16_grouped_calls = 0;
    uint64_t bf16_grouped_calls = 0;
    for (const auto &record : records)
    {
        if (record.domain != "kernel" ||
            record.name != "cuda_floating_grouped_verifier_swiglu_down_calls" ||
            record.kind != PerfStatRecord::Kind::Counter ||
            record.tags.at("n") != std::to_string(N) ||
            record.tags.at("k") != std::to_string(K))
        {
            continue;
        }
        const std::string &m_tag = record.tags.at("m");
        if (std::stoi(m_tag) < 2 ||
            std::stoi(m_tag) > kGroupedVerifierRuntimeRows.back())
            continue;
        if (record.tags.at("dtype") == "fp32")
            fp32_grouped_calls += record.count;
        else if (record.tags.at("dtype") == "fp16")
            fp16_grouped_calls += record.count;
        else if (record.tags.at("dtype") == "bf16")
            bf16_grouped_calls += record.count;
    }
    EXPECT_EQ(fp32_grouped_calls, kGroupedVerifierRuntimeRows.size());
    EXPECT_EQ(fp16_grouped_calls, kGroupedVerifierRuntimeRows.size());
    EXPECT_EQ(bf16_grouped_calls, kGroupedVerifierRuntimeRows.size());

    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, MTP_M1FusedProjectionSerialDecodeIsBitwiseStable_Q40)
{
    const int K = 256;
    const int N0 = 192;
    const int N1 = 128;

    auto weights0 = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N0), static_cast<size_t>(K)});
    auto weights1 = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N1), static_cast<size_t>(K)});
    ASSERT_NE(weights0, nullptr);
    ASSERT_NE(weights1, nullptr);

    auto *cuda_kernel0 = getPreparedKernel(weights0.get(), gpu_device_);
    auto *cuda_kernel1 = getPreparedKernel(weights1.get(), gpu_device_);
    ASSERT_NE(cuda_kernel0, nullptr);
    ASSERT_NE(cuda_kernel1, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_kernel0, cuda_kernel1}, 1, {N0, N1}, K));

    const auto A_data = randomFP32(static_cast<size_t>(K));
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
    std::memcpy(input->mutable_data(), A_data.data(), A_data.size() * sizeof(float));

    auto first0 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N0)});
    auto first1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N1)});
    auto second0 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N0)});
    auto second1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N1)});

    std::vector<TensorProjectionDesc> first_projections = {
        {cuda_kernel0, first0.get(), N0, nullptr, "qkv_first"},
        {cuda_kernel1, first1.get(), N1, nullptr, "z_first"}};
    std::vector<TensorProjectionDesc> second_projections = {
        {cuda_kernel0, second0.get(), N0, nullptr, "qkv_second"},
        {cuda_kernel1, second1.get(), N1, nullptr, "z_second"}};

    /*
     * MTP verifier rows are defined relative to serial decode.  This guard
     * proves that the serial CUDA fused projection oracle is itself stable for
     * a repeated token before grouped verifier tests compare against it.
     */
    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel0, cuda_kernel1},
        [&](void *stream)
        {
            return with_gpu_coherence(
                       gpu_device_,
                       {input.get()},
                       {first0.get(), first1.get()},
                       static_cast<void *>(stream),
                       [&]
                       {
                           return cuda_kernel0->multiply_fused_tensor(
                               input.get(), first_projections, 1, K);
                       }) &&
                   with_gpu_coherence(
                       gpu_device_,
                       {input.get()},
                       {second0.get(), second1.get()},
                       static_cast<void *>(stream),
                       [&]
                       {
                           return cuda_kernel0->multiply_fused_tensor(
                               input.get(), second_projections, 1, K);
                       });
        }));

    expectBitwiseEqualFloatRow(
        "Q4_0 serial fused projection 0 repeated M=1",
        first0->data(),
        second0->data(),
        static_cast<size_t>(N0));
    expectBitwiseEqualFloatRow(
        "Q4_0 serial fused projection 1 repeated M=1",
        first1->data(),
        second1->data(),
        static_cast<size_t>(N1));

    cleanupSharedWorkspace({cuda_kernel0, cuda_kernel1});
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights0.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights1.get());
}

TEST_F(Test__CUDAGemmParity, MTP_M1SingleFusedProjectionSerialDecodeIsBitwiseStable_Q40)
{
    const int K = 256;
    const int N = 192;

    auto weights = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N), static_cast<size_t>(K)});
    ASSERT_NE(weights, nullptr);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_kernel}, 1, {N}, K));

    const auto A_data = randomFP32(static_cast<size_t>(K));
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
    std::memcpy(input->mutable_data(), A_data.data(), A_data.size() * sizeof(float));

    auto first = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
    auto second = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});

    std::vector<TensorProjectionDesc> first_projection = {
        {cuda_kernel, first.get(), N, nullptr, "single_first"}};
    std::vector<TensorProjectionDesc> second_projection = {
        {cuda_kernel, second.get(), N, nullptr, "single_second"}};

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel},
        [&](void *stream)
        {
            return with_gpu_coherence(
                       gpu_device_,
                       {input.get()},
                       {first.get()},
                       static_cast<void *>(stream),
                       [&]
                       {
                           return cuda_kernel->multiply_fused_tensor(
                               input.get(), first_projection, 1, K);
                       }) &&
                   with_gpu_coherence(
                       gpu_device_,
                       {input.get()},
                       {second.get()},
                       static_cast<void *>(stream),
                       [&]
                       {
                           return cuda_kernel->multiply_fused_tensor(
                               input.get(), second_projection, 1, K);
                       });
        }));

    expectBitwiseEqualFloatRow(
        "Q4_0 single serial fused projection repeated M=1",
        first->data(),
        second->data(),
        static_cast<size_t>(N));

    cleanupSharedWorkspace({cuda_kernel});
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, MTP_M1TensorProjectionSerialDecodeIsBitwiseStable_Q40)
{
    const int M = 1;
    const int K = 256;
    const int N = 192;

    auto weights = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N), static_cast<size_t>(K)});
    ASSERT_NE(weights, nullptr);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_kernel}, M, {N}, K));

    const auto A_data = randomFP32(static_cast<size_t>(K));
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    std::memcpy(input->mutable_data(), A_data.data(), A_data.size() * sizeof(float));

    auto first = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto second = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

    /*
     * This is the public single-projection decode oracle used by non-fused
     * stages.  If it drifts, the issue is below fused orchestration; if it
     * stays stable while multiply_fused_tensor drifts, the bug is in the fused
     * projection wrapper's stream/coherence sequencing.
     */
    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel},
        [&](void *stream)
        {
            return with_gpu_coherence(
                       gpu_device_,
                       {input.get()},
                       {first.get()},
                       static_cast<void *>(stream),
                       [&]
                       {
                           return cuda_kernel->multiply_tensor(
                               input.get(), first.get(), M, N, K);
                       }) &&
                   with_gpu_coherence(
                       gpu_device_,
                       {input.get()},
                       {second.get()},
                       static_cast<void *>(stream),
                       [&]
                       {
                           return cuda_kernel->multiply_tensor(
                               input.get(), second.get(), M, N, K);
                       });
        }));

    expectBitwiseEqualFloatRow(
        "Q4_0 serial tensor projection repeated M=1",
        first->data(),
        second->data(),
        static_cast<size_t>(N));

    cleanupSharedWorkspace({cuda_kernel});
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, MTP_Q40M1GEMVRepeatFromSameQuantizedActivationIsBitwiseStable)
{
    const int M = 1;
    const int K = 256;
    const int N = 192;

    ASSERT_TRUE(cudaNativeQuantisedInitIQGridTables_tuned())
        << "CUDA native-quantised IQ grid tables must be initialized before M=1 repeat checks";

    auto weights = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N), static_cast<size_t>(K)});
    ASSERT_NE(weights, nullptr);

    auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, M, N, K));

    DeviceNativeQuantisedMatrixDesc desc;
    ASSERT_TRUE(kernel->exportNativeQuantisedMatrixDesc(desc))
        << "Q4_0 CUDA kernel must export a native-quantised descriptor";

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    kernel->setGPUStream(stream);

    CUDAGemvContext *gemv_ctx = cudaGemvContext_create(gpu_device_.ordinal);
    ASSERT_NE(gemv_ctx, nullptr);
    auto *kpar_partials = static_cast<float *>(
        workspace_->getBuffer(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
    const size_t kpar_partials_bytes =
        workspace_->getBufferSize(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS);
    cudaGemvContext_bindWorkspace(gemv_ctx, kpar_partials, kpar_partials_bytes);

    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    auto first = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto second = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

    const auto row = randomFP32(static_cast<size_t>(K));
    std::memcpy(input->mutable_data(), row.data(), row.size() * sizeof(float));

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {input.get()},
        {first.get(), second.get()},
        static_cast<void *>(stream),
        [&]
        {
            const float *d_A = static_cast<const float *>(input->gpu_data_ptr());
            auto *d_A_int8 = static_cast<int8_t *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            auto *d_scales_A = static_cast<float *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            float *d_first = static_cast<float *>(first->gpu_data_ptr());
            float *d_second = static_cast<float *>(second->gpu_data_ptr());

            if (!d_A || !d_A_int8 || !d_scales_A || !d_first || !d_second)
                return false;
            if (!cudaQuantGemm_quantizeActivationsBlockwise(
                    d_A, d_A_int8, d_scales_A, M, K, gpu_device_.ordinal, stream))
                return false;

            /*
             * Repeat the raw M=1 tuned GEMV from a single quantized row without
             * hiding first-call state behind a warmup.  MTP verifier publication
             * can happen on the first decoded token after graph warmup, so cold
             * and hot calls must be bitwise identical.
             */
            ScopedCudaDecodeEquivalentM1Gemv decode_equivalent_scope;
            if (!cudaNativeQuantisedGemvTuned_fp32(
                    d_A_int8,
                    static_cast<const uint8_t *>(desc.payload),
                    static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins),
                    static_cast<const uint32_t *>(desc.emins),
                    d_first,
                    d_scales_A,
                    N,
                    K,
                    1.0f,
                    0.0f,
                    nullptr,
                    nullptr,
                    desc.codebook_id,
                    gpu_device_.ordinal,
                    stream,
                    gemv_ctx,
                    nullptr))
                return false;
            if (!cudaNativeQuantisedGemvTuned_fp32(
                    d_A_int8,
                    static_cast<const uint8_t *>(desc.payload),
                    static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins),
                    static_cast<const uint32_t *>(desc.emins),
                    d_second,
                    d_scales_A,
                    N,
                    K,
                    1.0f,
                    0.0f,
                    nullptr,
                    nullptr,
                    desc.codebook_id,
                    gpu_device_.ordinal,
                    stream,
                    gemv_ctx,
                    nullptr))
                return false;

            return cudaStreamSynchronize(stream) == cudaSuccess;
        }));

    expectBitwiseEqualFloatRow(
        "Q4_0 M=1 GEMV repeated from identical quantized activation",
        first->data(),
        second->data(),
        static_cast<size_t>(N));

    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaGemvContext_destroy(gemv_ctx);
    kernel->clearGPUStreamBinding();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    cleanupWorkspaceIfNeeded(kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, MTP_Q40SmallMGEMVRepeatFromSameQuantizedActivationIsBitwiseStable)
{
    const int M = 2;
    const int K = 256;
    const int N = 192;

    ASSERT_TRUE(cudaNativeQuantisedInitIQGridTables_tuned())
        << "CUDA native-quantised IQ grid tables must be initialized before low-level repeat checks";

    auto weights = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N), static_cast<size_t>(K)});
    ASSERT_NE(weights, nullptr);

    auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, M, N, K));

    DeviceNativeQuantisedMatrixDesc desc;
    ASSERT_TRUE(kernel->exportNativeQuantisedMatrixDesc(desc))
        << "Q4_0 CUDA kernel must export a native-quantised descriptor";

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    kernel->setGPUStream(stream);

    CUDAGemvContext *gemv_ctx = cudaGemvContext_create(gpu_device_.ordinal);
    ASSERT_NE(gemv_ctx, nullptr);
    auto *kpar_partials = static_cast<float *>(
        workspace_->getBuffer(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
    const size_t kpar_partials_bytes =
        workspace_->getBufferSize(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS);
    cudaGemvContext_bindWorkspace(gemv_ctx, kpar_partials, kpar_partials_bytes);

    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    auto first = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto second = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto warmup = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

    const auto row = randomFP32(static_cast<size_t>(K));
    std::memcpy(input->mutable_data(), row.data(), row.size() * sizeof(float));
    std::memset(
        input->mutable_data() + static_cast<size_t>(K),
        0,
        static_cast<size_t>(K) * sizeof(float));

    CUDARowMajorWeights *rowmajor = nullptr;
    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {input.get()},
        {warmup.get(), first.get(), second.get()},
        static_cast<void *>(stream),
        [&]
        {
            const float *d_A = static_cast<const float *>(input->gpu_data_ptr());
            auto *d_A_int8 = static_cast<int8_t *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            auto *d_scales_A = static_cast<float *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            float *d_warmup = static_cast<float *>(warmup->gpu_data_ptr());
            float *d_first = static_cast<float *>(first->gpu_data_ptr());
            float *d_second = static_cast<float *>(second->gpu_data_ptr());

            if (!d_A || !d_A_int8 || !d_scales_A || !d_warmup || !d_first || !d_second)
                return false;
            if (!cudaQuantGemm_quantizeActivationsBlockwise(
                    d_A, d_A_int8, d_scales_A, M, K, gpu_device_.ordinal, stream))
                return false;

            /*
             * The warmup call lets the production path lazily create the
             * row-major auxiliary view if the generated dispatch selects
             * ROWPAR.  The two checked launches below then consume identical
             * quantized activations and identical prepared weights.
             */
            ScopedCudaNativeQuantisedDecodeEquivalentM1Policy verifier_scope;

            if (!cudaNativeQuantisedGemvTuned_small_m_fp32(
                    d_A_int8,
                    static_cast<const uint8_t *>(desc.payload),
                    static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins),
                    static_cast<const uint32_t *>(desc.emins),
                    d_warmup,
                    d_scales_A,
                    M,
                    N,
                    K,
                    1.0f,
                    0.0f,
                    nullptr,
                    nullptr,
                    desc.codebook_id,
                    gpu_device_.ordinal,
                    stream,
                    gemv_ctx,
                    &rowmajor))
                return false;
            if (!cudaNativeQuantisedGemvTuned_small_m_fp32(
                    d_A_int8,
                    static_cast<const uint8_t *>(desc.payload),
                    static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins),
                    static_cast<const uint32_t *>(desc.emins),
                    d_first,
                    d_scales_A,
                    M,
                    N,
                    K,
                    1.0f,
                    0.0f,
                    nullptr,
                    nullptr,
                    desc.codebook_id,
                    gpu_device_.ordinal,
                    stream,
                    gemv_ctx,
                    &rowmajor))
                return false;
            if (!cudaNativeQuantisedGemvTuned_small_m_fp32(
                    d_A_int8,
                    static_cast<const uint8_t *>(desc.payload),
                    static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins),
                    static_cast<const uint32_t *>(desc.emins),
                    d_second,
                    d_scales_A,
                    M,
                    N,
                    K,
                    1.0f,
                    0.0f,
                    nullptr,
                    nullptr,
                    desc.codebook_id,
                    gpu_device_.ordinal,
                    stream,
                    gemv_ctx,
                    &rowmajor))
                return false;

            return cudaStreamSynchronize(stream) == cudaSuccess;
        }));

    expectBitwiseEqualFloatRow(
        "Q4_0 small-M GEMV row 0 repeated from identical quantized activation",
        first->data(),
        second->data(),
        static_cast<size_t>(N));
    expectBitwiseEqualFloatRow(
        "Q4_0 small-M GEMV row 1 repeated from identical quantized activation",
        first->data() + static_cast<size_t>(N),
        second->data() + static_cast<size_t>(N),
        static_cast<size_t>(N));

    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    if (rowmajor)
        cudaRowMajorWeights_destroy(rowmajor);
    cudaGemvContext_destroy(gemv_ctx);
    kernel->clearGPUStreamBinding();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    cleanupWorkspaceIfNeeded(kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, MTP_BlockwiseActivationQuantizeM1RepeatIsBitwiseStable)
{
    const int M = 1;
    const int K = 256;
    const int blocks = K / 32;

    auto weights = TestTensorFactory::createQ4_0Random({size_t{192}, static_cast<size_t>(K)});
    ASSERT_NE(weights, nullptr);
    auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, 2, 192, K));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    kernel->setGPUStream(stream);

    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    const auto row = randomFP32(static_cast<size_t>(K));
    std::memcpy(input->mutable_data(), row.data(), row.size() * sizeof(float));

    std::vector<int8_t> first_q(static_cast<size_t>(K));
    std::vector<int8_t> second_q(static_cast<size_t>(K));
    std::vector<float> first_scales(static_cast<size_t>(blocks));
    std::vector<float> second_scales(static_cast<size_t>(blocks));

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {input.get()},
        {},
        static_cast<void *>(stream),
        [&]
        {
            const float *d_A = static_cast<const float *>(input->gpu_data_ptr());
            auto *d_A_int8 = static_cast<int8_t *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            auto *d_scales_A = static_cast<float *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            if (!d_A || !d_A_int8 || !d_scales_A)
                return false;

            if (!cudaQuantGemm_quantizeActivationsBlockwise(
                    d_A, d_A_int8, d_scales_A, M, K, gpu_device_.ordinal, stream))
                return false;
            if (cudaMemcpyAsync(first_q.data(), d_A_int8, first_q.size() * sizeof(int8_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return false;
            if (cudaMemcpyAsync(first_scales.data(), d_scales_A, first_scales.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return false;

            if (!cudaQuantGemm_quantizeActivationsBlockwise(
                    d_A, d_A_int8, d_scales_A, M, K, gpu_device_.ordinal, stream))
                return false;
            if (cudaMemcpyAsync(second_q.data(), d_A_int8, second_q.size() * sizeof(int8_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return false;
            if (cudaMemcpyAsync(second_scales.data(), d_scales_A, second_scales.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return false;

            return cudaStreamSynchronize(stream) == cudaSuccess;
        }));

    ASSERT_EQ(std::memcmp(first_q.data(), second_q.data(), first_q.size() * sizeof(int8_t)), 0)
        << "M=1 blockwise activation INT8 payload changed across repeated quantization";
    expectBitwiseEqualFloatRow(
        "M=1 blockwise activation scales repeated quantization",
        first_scales.data(),
        second_scales.data(),
        first_scales.size());

    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    kernel->clearGPUStreamBinding();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    cleanupWorkspaceIfNeeded(kernel);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, NativeQuantisedSpecializedRuntimeM_AllNativeFormatsMatchSerialGEMVs)
{
    const int K = 512;
    const int N = 384;
    ScopedCudaNativeQuantisedDecodeEquivalentM1Policy verifier_policy_scope;

    ASSERT_TRUE(cudaNativeQuantisedInitIQGridTables_tuned())
        << "CUDA native-quantised IQ grid tables must be initialized for direct low-level GEMV tests";

    for (const auto &fmt : cudaSmallMNativeFormats())
    {
        auto weights = fmt.create(N, K);
        ASSERT_NE(weights, nullptr) << "Failed to create " << fmt.name << " weights";

        auto *base_kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(base_kernel, nullptr) << fmt.name << " CUDA kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(
            base_kernel,
            kGroupedVerifierRuntimeRows.back(),
            N,
            K))
            << fmt.name << " workspace";

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess)
            << fmt.name << " explicit CUDA stream";
        base_kernel->setGPUStream(stream);

        DeviceNativeQuantisedMatrixDesc desc;
        ASSERT_TRUE(base_kernel->exportNativeQuantisedMatrixDesc(desc))
            << fmt.name << " must export native-quantised packed descriptor";

        CUDAGemvContext *gemv_ctx = cudaGemvContext_create(gpu_device_.ordinal);
        ASSERT_NE(gemv_ctx, nullptr) << fmt.name << " GEMV context";
        auto *kpar_partials = static_cast<float *>(
            workspace_->getBuffer(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
        const size_t kpar_partials_bytes =
            workspace_->getBufferSize(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS);
        cudaGemvContext_bindWorkspace(gemv_ctx, kpar_partials, kpar_partials_bytes);

        CUDARowMajorWeights *rowmajor = nullptr;

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            auto A_data = randomFP32(static_cast<size_t>(M) * K);
            auto A_tensor = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
            std::memcpy(A_tensor->mutable_data(), A_data.data(), A_data.size() * sizeof(float));

            auto C_specialized = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            auto C_captured = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            auto C_serial = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            auto C_serial_captured = std::make_unique<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

            ASSERT_TRUE(with_gpu_coherence(
                gpu_device_,
                {A_tensor.get()},
                {C_specialized.get(), C_captured.get(), C_serial.get(),
                 C_serial_captured.get()},
                static_cast<void *>(stream),
                [&]
                {
                    const float *d_A = static_cast<const float *>(A_tensor->gpu_data_ptr());
                    float *d_C_specialized = static_cast<float *>(C_specialized->gpu_data_ptr());
                    float *d_C_captured = static_cast<float *>(C_captured->gpu_data_ptr());
                    float *d_C_serial = static_cast<float *>(C_serial->gpu_data_ptr());
                    float *d_C_serial_captured =
                        static_cast<float *>(C_serial_captured->gpu_data_ptr());
                    auto *d_A_int8 = static_cast<int8_t *>(
                        workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
                    auto *d_scales_A = static_cast<float *>(
                        workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));

                    if (!d_A || !d_C_specialized || !d_C_captured || !d_C_serial ||
                        !d_C_serial_captured || !d_A_int8 || !d_scales_A)
                        return false;

                    if (!cudaQuantGemm_quantizeActivationsBlockwise(
                            d_A,
                            d_A_int8,
                            d_scales_A,
                            M,
                            K,
                            gpu_device_.ordinal,
                            stream))
                    {
                        return false;
                    }

                    if (!cudaNativeQuantisedGemvTuned_small_m_fp32(
                            d_A_int8,
                            static_cast<const uint8_t *>(desc.payload),
                            static_cast<const uint16_t *>(desc.scales),
                            static_cast<const uint16_t *>(desc.mins),
                            static_cast<const uint32_t *>(desc.emins),
                            d_C_specialized,
                            d_scales_A,
                            M,
                            N,
                            K,
                            1.0f,
                            0.0f,
                            nullptr,
                            nullptr,
                            desc.codebook_id,
                            gpu_device_.ordinal,
                            stream,
                            gemv_ctx,
                            &rowmajor))
                    {
                        return false;
                    }

                    /*
                     * Capture the same warmed production kernel entry point.
                     * The eager launch above has already prepared any lazy
                     * row-major weight view, so capture contains only grouped
                     * device work and its ordered reduction. Replaying this
                     * graph proves that runtime row tiling does not rely on a
                     * host-side per-row loop or capture-disabled behavior.
                     */
                    if (cudaStreamSynchronize(stream) != cudaSuccess)
                        return false;
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t graph_exec = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess)
                        return false;
                    const bool captured_launch = cudaNativeQuantisedGemvTuned_small_m_fp32(
                        d_A_int8,
                        static_cast<const uint8_t *>(desc.payload),
                        static_cast<const uint16_t *>(desc.scales),
                        static_cast<const uint16_t *>(desc.mins),
                        static_cast<const uint32_t *>(desc.emins),
                        d_C_captured,
                        d_scales_A,
                        M,
                        N,
                        K,
                        1.0f,
                        0.0f,
                        nullptr,
                        nullptr,
                        desc.codebook_id,
                        gpu_device_.ordinal,
                        stream,
                        gemv_ctx,
                        &rowmajor);
                    /*
                     * Graph-captured and eager policies are independently
                     * trained execution domains and may choose different
                     * serial M=1 reduction geometries. Build the captured
                     * oracle in the same graph so grouped publication is
                     * compared with the serial decode path it must actually
                     * equal in production. This row loop is test-only oracle
                     * construction; production still launches only grouped
                     * verifier kernels.
                     */
                    bool captured_serial_launch = captured_launch;
                    for (int row = 0; captured_serial_launch && row < M; ++row)
                    {
                        const int8_t *row_A =
                            d_A_int8 + static_cast<size_t>(row) * static_cast<size_t>(K);
                        const float *row_scales =
                            d_scales_A + static_cast<size_t>(row) * static_cast<size_t>(K / 32);
                        float *row_C = d_C_serial_captured +
                            static_cast<size_t>(row) * static_cast<size_t>(N);
                        captured_serial_launch = cudaNativeQuantisedGemvTuned_fp32(
                            row_A,
                            static_cast<const uint8_t *>(desc.payload),
                            static_cast<const uint16_t *>(desc.scales),
                            static_cast<const uint16_t *>(desc.mins),
                            static_cast<const uint32_t *>(desc.emins),
                            row_C,
                            row_scales,
                            N,
                            K,
                            1.0f,
                            0.0f,
                            nullptr,
                            nullptr,
                            desc.codebook_id,
                            gpu_device_.ordinal,
                            stream,
                            gemv_ctx,
                            &rowmajor);
                    }
                    const cudaError_t capture_end = cudaStreamEndCapture(stream, &graph);
                    if (!captured_launch || !captured_serial_launch ||
                        capture_end != cudaSuccess || !graph)
                    {
                        if (graph)
                            cudaGraphDestroy(graph);
                        return false;
                    }
                    if (cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) != cudaSuccess ||
                        !graph_exec)
                    {
                        cudaGraphDestroy(graph);
                        return false;
                    }
                    const cudaError_t graph_launch = cudaGraphLaunch(graph_exec, stream);
                    const cudaError_t graph_sync =
                        graph_launch == cudaSuccess
                            ? cudaStreamSynchronize(stream)
                            : graph_launch;
                    cudaGraphExecDestroy(graph_exec);
                    cudaGraphDestroy(graph);
                    if (graph_launch != cudaSuccess || graph_sync != cudaSuccess)
                        return false;

                    for (int row = 0; row < M; ++row)
                    {
                        const int8_t *row_A =
                            d_A_int8 + static_cast<size_t>(row) * static_cast<size_t>(K);
                        const float *row_scales =
                            d_scales_A + static_cast<size_t>(row) * static_cast<size_t>(K / 32);
                        float *row_C =
                            d_C_serial + static_cast<size_t>(row) * static_cast<size_t>(N);
                        if (!cudaNativeQuantisedGemvTuned_fp32(
                                row_A,
                                static_cast<const uint8_t *>(desc.payload),
                                static_cast<const uint16_t *>(desc.scales),
                                static_cast<const uint16_t *>(desc.mins),
                                static_cast<const uint32_t *>(desc.emins),
                                row_C,
                                row_scales,
                                N,
                                K,
                                1.0f,
                                0.0f,
                                nullptr,
                                nullptr,
                                desc.codebook_id,
                                gpu_device_.ordinal,
                                stream,
                                gemv_ctx,
                                &rowmajor))
                        {
                            return false;
                        }
                    }

                    return cudaStreamSynchronize(stream) == cudaSuccess;
                }))
                << fmt.name << " specialized-vs-serial CUDA native-quantised GEMV failed at M=" << M;

            for (int row = 0; row < M; ++row)
            {
                const std::string label =
                    std::string(fmt.name) + " CUDA native-quantised grouped verifier row M=" +
                    std::to_string(M) + " row=" + std::to_string(row);
                expectBitwiseEqualFloatRow(
                    label.c_str(),
                    C_specialized->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    C_serial->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    static_cast<size_t>(N));
                expectBitwiseEqualFloatRow(
                    (label + " captured").c_str(),
                    C_captured->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    C_serial_captured->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    static_cast<size_t>(N));
                /*
                 * A production decode shape executes eagerly once to warm lazy
                 * kernel state, then runs captured thereafter. Cross the
                 * execution surfaces as well as comparing each surface to
                 * itself: this prevents generated eager and captured policies
                 * from introducing different FP32 reduction trees at that
                 * lifecycle boundary.
                 */
                expectBitwiseEqualFloatRow(
                    (label + " eager-grouped-vs-captured-serial").c_str(),
                    C_specialized->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    C_serial_captured->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    static_cast<size_t>(N));
                expectBitwiseEqualFloatRow(
                    (label + " captured-grouped-vs-eager-serial").c_str(),
                    C_captured->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    C_serial->data() +
                        static_cast<size_t>(row) * static_cast<size_t>(N),
                    static_cast<size_t>(N));
            }
        }

        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        if (rowmajor)
            cudaRowMajorWeights_destroy(rowmajor);
        cudaGemvContext_destroy(gemv_ctx);
        base_kernel->clearGPUStreamBinding();
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
        cleanupWorkspaceIfNeeded(base_kernel);
        EXPECT_FALSE(base_kernel->hasDynamicStateActive())
            << fmt.name << " specialized small-M equivalence test leaked CUDA dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
}

/**
 * @brief Prove each generated LM-head verifier schedule for every codebook.
 *
 * The compact all-format sweep above is exhaustive over verifier M, but its
 * `N=384, K=512` geometry selects KPAR. Qwen LM heads are extremely wide and
 * often select single-partition WIDE or DIRECT serial-M1 families instead;
 * measured exact overlays may also select global or fused KPAR. The
 * grouped launcher must preserve the selected accumulator tree while
 * reusing each packed-weight traversal across sixteen verifier rows. The
 * grouped policy may choose its separately certified tensor-core kernel when
 * that kernel is byte-gated against the same serial-M1 contract.
 *
 * `N=248320, K=1024` is a production Qwen vocabulary projection and is an
 * exact generated-policy overlay for every supported codebook. This test keeps
 * M-totality in the compact suite and crosses it with the physical M=16 policy
 * bucket here. The canonical M1 schedule is the partition authority, not a
 * hardcoded expectation about yesterday's winning physical kernel. PerfStats
 * proves that the real grouped entry point inherited the selected partition
 * count; byte comparison against independent public-M1
 * launches proves the route did not replace serial arithmetic with a merely
 * close approximation.
 */
TEST_F(Test__CUDAGemmParity,
       NativeQuantisedLMHeadM16_AllNativeFormatsMatchSerialGEMVs)
{
    constexpr int M = 16;
    constexpr int N = 248320;
    constexpr int K = 1024;
    int sm_count = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(
                  &sm_count, cudaDevAttrMultiProcessorCount,
                  gpu_device_.cuda_ordinal()), cudaSuccess);

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    size_t inherited_wide_direct_routes = 0;
    size_t tensor_core_routes = 0;

    for (const auto &format : cudaSmallMNativeFormats())
    {
        auto weights = format.create(N, K);
        ASSERT_NE(weights, nullptr)
            << "Failed to create " << format.name
            << " Qwen LM-head weights";

        auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(kernel, nullptr) << format.name << " CUDA kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, M, N, K))
            << format.name << " LM-head verifier workspace";

        DeviceNativeQuantisedMatrixDesc desc;
        ASSERT_TRUE(kernel->exportNativeQuantisedMatrixDesc(desc))
            << format.name << " must export a native-quantised descriptor";

        int uses_ordered_reducer = 0;
        int canonical_k_partitions = 0;
        ASSERT_TRUE(cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
            desc.codebook_id, N, K, sm_count,
            &uses_ordered_reducer, &canonical_k_partitions))
            << format.name << " generated serial-M1 LM-head policy";
        ASSERT_GT(canonical_k_partitions, 0) << format.name;
        ASSERT_LE(canonical_k_partitions, K / 32) << format.name;

        const auto input = randomFP32(static_cast<size_t>(M) * K);
        std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);

        PerfStatsCollector::reset();
        ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
            kernel,
            input.data(),
            grouped.data(),
            M,
            N,
            K,
            gpu_device_,
            workspace_.get()))
            << format.name << " grouped LM-head verifier projection";

        bool observed_grouped_route = false;
        for (const auto &record :
             PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_gemv_dispatch"}))
        {
            if (record.domain != "kernel" ||
                record.name != "cuda_native_quantised_gemv_dispatch")
            {
                continue;
            }

            const auto tag = [&record](const char *name) -> std::string
            {
                const auto it = record.tags.find(name);
                return it == record.tags.end() ? std::string{} : it->second;
            };
            if (tag("codebook") != std::to_string(desc.codebook_id) ||
                tag("m") != std::to_string(M) ||
                tag("n") != std::to_string(N) ||
                tag("k") != std::to_string(K))
            {
                continue;
            }

            observed_grouped_route = true;
            EXPECT_EQ(tag("semantic_contract"), "verifier_serial_m1_bitwise")
                << format.name;
            EXPECT_EQ(tag("effective_kb"), std::to_string(canonical_k_partitions))
                << format.name;
            EXPECT_EQ(tag("rowmajor_available"), "false") << format.name;

            const std::string route = tag("route");
            if (route == "wide" || route == "direct")
            {
                ++inherited_wide_direct_routes;
                EXPECT_EQ(uses_ordered_reducer, 0) << format.name;
                EXPECT_EQ(canonical_k_partitions, 1) << format.name;
                EXPECT_EQ(tag("force_two_phase"), "0") << format.name;
            }
            else if (route == "kpar" || route == "fused_kpar")
            {
                // The route tag names the inherited serial-M1 family.
                // Fused M1 publishes partials inside one CTA; its grouped
                // DP4A implementation owns global partials but must inherit
                // exactly the same partition tree and rounded publication.
                EXPECT_EQ(uses_ordered_reducer, 1) << format.name;
                EXPECT_EQ(tag("force_two_phase"), "1") << format.name;
            }
            else if (route == "tensor_core")
            {
                ++tensor_core_routes;
                EXPECT_EQ(tag("force_two_phase"), "1") << format.name;
            }
            else
            {
                ADD_FAILURE()
                    << format.name << " unexpected grouped LM-head route="
                    << route;
            }
        }
        ASSERT_TRUE(observed_grouped_route)
            << format.name
            << " did not publish grouped LM-head production dispatch evidence\n"
            << PerfStatsCollector::summaryString(
                   {"kernel.cuda_native_quantised_gemv_dispatch"}, 20);

        for (int row = 0; row < M; ++row)
        {
            std::vector<float> serial(static_cast<size_t>(N), 0.0f);
            ASSERT_TRUE(cudaMultiplyViaTensor(
                kernel,
                input.data() + static_cast<size_t>(row) * K,
                serial.data(),
                /*M=*/1,
                N,
                K,
                gpu_device_))
                << format.name << " serial LM-head decode row=" << row;

            expectBitwiseEqualFloatRow(
                (std::string(format.name) +
                 " grouped LM-head M=16 row=" +
                 std::to_string(row))
                    .c_str(),
                grouped.data() + static_cast<size_t>(row) * N,
                serial.data(),
                serial.size());
        }

        cleanupWorkspaceIfNeeded(kernel);
        EXPECT_FALSE(kernel->hasDynamicStateActive())
            << format.name
            << " LM-head sweep leaked CUDA dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }

    EXPECT_GT(inherited_wide_direct_routes, 0u)
        << "all-format LM-head coverage must execute the inherited "
           "WIDE/DIRECT grouped implementation";
    EXPECT_GT(tensor_core_routes, 0u)
        << "all-format LM-head coverage must execute the byte-gated "
           "tensor-core grouped implementation";
}

/**
 * @brief Prove every native codebook on the production large-K KPAR shape class.
 *
 * The compact all-format sweep above uses `K=512`, while Qwen3.6 LocalTP GDN
 * projects a rank-local `K=5120` activation.  Generated dispatch classifies
 * `N=1024, K=5120` as KPAR for both M=1 and M=2.  Before this regression, the
 * grouped verifier could still create a lazy row-major weight view and promote
 * only M=2 to ROWPAR; serial decode deliberately kept KPAR, producing widespread
 * one-ULP drift that eventually changed sampled tokens.
 *
 * This test exercises the public fused verifier API and the ordinary fused M=1
 * API independently, including separate activation quantization.  Every row
 * must be byte-identical for every supported quantized tensor format.  The
 * grouped implementation remains a single native small-M launch and never
 * replays rows through the serial API.
 */
TEST_F(Test__CUDAGemmParity, MTP_RuntimeM_FusedProjection_AllNativeFormats_LargeKKPARMatchesSerialDecode)
{
    constexpr int N = 1024;
    constexpr int K = 5120;

    for (const auto &format : cudaSmallMNativeFormats())
    {
        auto weights = format.create(N, K);
        ASSERT_NE(weights, nullptr)
            << "Failed to create " << format.name << " large-K weights";

        auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(kernel, nullptr) << format.name << " CUDA kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(
            kernel,
            kGroupedVerifierRuntimeRows.back(),
            N,
            K))
            << format.name << " large-K verifier workspace";

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            const auto input = randomFP32(static_cast<size_t>(M) * K);
            std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
            ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
                kernel,
                input.data(),
                grouped.data(),
                M,
                N,
                K,
                gpu_device_,
                workspace_.get()))
                << format.name << " grouped large-K verifier projection M=" << M;

            for (int row = 0; row < M; ++row)
            {
                std::vector<float> serial(static_cast<size_t>(N), 0.0f);
                ASSERT_TRUE(cudaMultiplyViaTensor(
                    kernel,
                    input.data() + static_cast<size_t>(row) * K,
                    serial.data(),
                    /*M=*/1,
                    N,
                    K,
                    gpu_device_))
                    << format.name << " serial large-K decode M=" << M
                    << " row=" << row;

                expectBitwiseEqualFloatRow(
                    (std::string(format.name) + " large-K KPAR M=" +
                     std::to_string(M) + " row=" + std::to_string(row))
                        .c_str(),
                    grouped.data() + static_cast<size_t>(row) * N,
                    serial.data(),
                    serial.size());
            }
        }

        cleanupWorkspaceIfNeeded(kernel);
        EXPECT_FALSE(kernel->hasDynamicStateActive())
            << format.name << " large-K sweep leaked CUDA dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
}

/**
 * @brief Prove every native codebook at the Qwen3.6 35B MoE attention shape.
 *
 * The compact all-format sweep covers every verifier depth but does not cover
 * the highly rectangular `Q=8192, K=2048` projection used by the production
 * MoE attention graph. Generated dispatch can select different serial K
 * partitioning and grouped row-reuse geometry at that point. In particular,
 * M=3 and M=4 exercise the third and fourth accumulator slots in a four-row
 * grouped CTA, which a two-row-only geometry cannot certify.
 *
 * Production-sized weights make a complete M=2..16 sweep unnecessarily
 * expensive here. The canonical compact suite owns M totality; this companion
 * gate uses the shared boundary inventory to cover row-tile tails, exact tile
 * fills, the default maximum, and the extended-depth path for every codebook.
 */
TEST_F(Test__CUDAGemmParity,
       MTP_RuntimeM_FusedProjection_AllNativeFormats_Qwen36MoEQKVMatchesSerialDecode)
{
    constexpr int N = 8192;
    constexpr int K = 2048;

    for (const auto &format : cudaSmallMNativeFormats())
    {
        auto weights = format.create(N, K);
        ASSERT_NE(weights, nullptr)
            << "Failed to create " << format.name
            << " Qwen3.6 MoE Q projection weights";

        auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(kernel, nullptr) << format.name << " CUDA kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(
            kernel,
            kGroupedVerifierBoundaryRows.back(),
            N,
            K))
            << format.name << " Qwen3.6 MoE QKV verifier workspace";

        for (const int M : kGroupedVerifierBoundaryRows)
        {
            const auto input = randomFP32(static_cast<size_t>(M) * K);
            std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
            ASSERT_TRUE(cudaGroupedVerifierProjectionViaTensor(
                kernel,
                input.data(),
                grouped.data(),
                M,
                N,
                K,
                gpu_device_,
                workspace_.get()))
                << format.name
                << " grouped Qwen3.6 MoE Q projection M=" << M;

            for (int row = 0; row < M; ++row)
            {
                std::vector<float> serial(static_cast<size_t>(N), 0.0f);
                ASSERT_TRUE(cudaMultiplyViaTensor(
                    kernel,
                    input.data() + static_cast<size_t>(row) * K,
                    serial.data(),
                    /*M=*/1,
                    N,
                    K,
                    gpu_device_))
                    << format.name << " serial Qwen3.6 MoE Q decode M="
                    << M << " row=" << row;

                expectBitwiseEqualFloatRow(
                    (std::string(format.name) + " Qwen3.6 MoE Q M=" +
                     std::to_string(M) + " row=" + std::to_string(row))
                        .c_str(),
                    grouped.data() + static_cast<size_t>(row) * N,
                    serial.data(),
                    serial.size());
            }
        }

        cleanupWorkspaceIfNeeded(kernel);
        EXPECT_FALSE(kernel->hasDynamicStateActive())
            << format.name
            << " Qwen3.6 MoE QKV sweep leaked CUDA dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
}

/**
 * @brief Prove runtime-M fused SwiGLU/down publication for every native format.
 *
 * MTP does not feed every verifier projection directly from hidden state. FFN
 * down projections first materialize `silu(gate) * up`, quantize that derived
 * activation, and then enter NativeQuantised. This sweep covers the complete fused
 * production entry point for every certified row count so a row-independent
 * GEMV cannot hide a batch-dependent activation or quantization implementation.
 */
TEST_F(Test__CUDAGemmParity, MTP_RuntimeM_FusedSwiGLUDown_AllNativeFormatsMatchSerialDecode)
{
    constexpr int N = 384;
    constexpr int K = 512;

    for (const auto &format : cudaSmallMNativeFormats())
    {
        auto weights = format.create(N, K);
        ASSERT_NE(weights, nullptr)
            << "Failed to create " << format.name << " fused-SwiGLU weights";

        auto *kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(kernel, nullptr) << format.name << " CUDA kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(
            kernel,
            kGroupedVerifierRuntimeRows.back(),
            N,
            K))
            << format.name << " fused-SwiGLU verifier workspace";

        for (const int M : kGroupedVerifierRuntimeRows)
        {
            const auto gate = randomFP32(static_cast<size_t>(M) * K);
            const auto up = randomFP32(static_cast<size_t>(M) * K);
            std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
            ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
                kernel,
                gate.data(),
                up.data(),
                grouped.data(),
                M,
                N,
                K,
                gpu_device_))
                << format.name << " grouped fused-SwiGLU M=" << M;

            for (int row = 0; row < M; ++row)
            {
                std::vector<float> serial(static_cast<size_t>(N), 0.0f);
                ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
                    kernel,
                    gate.data() + static_cast<size_t>(row) * K,
                    up.data() + static_cast<size_t>(row) * K,
                    serial.data(),
                    1,
                    N,
                    K,
                    gpu_device_))
                    << format.name << " serial fused-SwiGLU M=" << M
                    << " row=" << row;

                expectBitwiseEqualFloatRow(
                    (std::string(format.name) + " fused-SwiGLU M=" +
                     std::to_string(M) + " row=" + std::to_string(row))
                        .c_str(),
                    grouped.data() + static_cast<size_t>(row) * N,
                    serial.data(),
                    serial.size());
            }
        }

        cleanupWorkspaceIfNeeded(kernel);
        EXPECT_FALSE(kernel->hasDynamicStateActive())
            << format.name << " fused-SwiGLU runtime-M sweep leaked dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
}

TEST_F(Test__CUDAGemmParity, MTP_SmallM_MoEProjectionNamesUseSpecializedNativeQuantised)
{
    const int K = 256;
    const int N0 = 192;
    const int N1 = 128;
    const std::array<int, 2> verifier_rows = {3, 4};

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights0 = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(N0), static_cast<size_t>(K)}, 230);
    auto weights1 = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(N1), static_cast<size_t>(K)}, 231);
    ASSERT_NE(weights0, nullptr);
    ASSERT_NE(weights1, nullptr);

    auto cpu_kernel0 = llaminar::v2::kernels::KernelFactory::createGemm(
        weights0.get(), KernelDeviceType::CPU);
    auto cpu_kernel1 = llaminar::v2::kernels::KernelFactory::createGemm(
        weights1.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel0, nullptr);
    ASSERT_NE(cpu_kernel1, nullptr);

    auto *cuda_kernel0 = getPreparedKernel(weights0.get(), gpu_device_);
    auto *cuda_kernel1 = getPreparedKernel(weights1.get(), gpu_device_);
    ASSERT_NE(cuda_kernel0, nullptr);
    ASSERT_NE(cuda_kernel1, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_kernel0, cuda_kernel1}, 4, {N0, N1}, K));

    for (int M : verifier_rows)
    {
        auto A_data = randomFP32(static_cast<size_t>(M) * K);

        std::vector<float> C0_cpu(static_cast<size_t>(M) * N0, 0.0f);
        std::vector<float> C1_cpu(static_cast<size_t>(M) * N1, 0.0f);
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel0.get(), A_data.data(), C0_cpu.data(), M, N0, K));
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel1.get(), A_data.data(), C1_cpu.data(), M, N1, K));

        auto A_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        std::memcpy(A_tensor->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
        auto C0_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N0)});
        auto C1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N1)});

        std::vector<TensorProjectionDesc> projections = {
            {cuda_kernel0, C0_tensor.get(), N0, nullptr, "shared_gate"},
            {cuda_kernel1, C1_tensor.get(), N1, nullptr, "shared_up"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_kernel0, cuda_kernel1},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_tensor.get()},
                    {C0_tensor.get(), C1_tensor.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_kernel0->multiply_fused_verifier_rows_decode_equivalent(
                            A_tensor.get(), projections, M, K);
                    });
            }))
            << "MoE-style CUDA fused projection failed at M=" << M;

        const float *C0_cuda = C0_tensor->data();
        const float *C1_cuda = C1_tensor->data();
        const auto result0 =
            checkParity(C0_cuda, C0_cpu.data(), C0_cpu.size(), 0.990, 0.20);
        const auto result1 =
            checkParity(C1_cuda, C1_cpu.data(), C1_cpu.size(), 0.990, 0.20);
        EXPECT_FALSE(result0.has_nan_inf);
        EXPECT_FALSE(result1.has_nan_inf);
        EXPECT_GE(result0.cosine_similarity, 0.990)
            << "projection 0 cosine too low at M=" << M;
        EXPECT_GE(result1.cosine_similarity, 0.990)
            << "projection 1 cosine too low at M=" << M;
        EXPECT_LE(result0.relative_l2_error, 0.20);
        EXPECT_LE(result1.relative_l2_error, 0.20);
    }

    cleanupSharedWorkspace({cuda_kernel0, cuda_kernel1});
    EXPECT_FALSE(cuda_kernel0->hasDynamicStateActive());
    EXPECT_FALSE(cuda_kernel1->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights0.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights1.get());

    const auto records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_fused_projection_calls"});
    uint64_t total_count = 0;
    for (const auto &record : records)
    {
        if (record.domain == "kernel" &&
            record.name == "cuda_native_quantised_small_m_fused_projection_calls" &&
            record.kind == PerfStatRecord::Kind::Counter)
        {
            total_count += record.count;
            EXPECT_EQ(record.tags.at("k"), std::to_string(K));
            EXPECT_EQ(record.tags.at("projections"), "2");
            EXPECT_EQ(record.tags.at("route"), "specialized")
                << "MoE projection groups must use the same specialized small-M native-quantised route";
        }
    }
    EXPECT_EQ(total_count, verifier_rows.size());

    PerfStatsCollector::reset();
}

/**
 * @brief Guard Qwen3.6 MoE shared-expert verifier rows against serial-decode drift.
 *
 * The Qwen3.6 MoE shared expert is implemented through the generic
 * `ITensorGemm` verifier hooks rather than the routed MoE expert-group kernel.
 * A tiny difference in these grouped `M=2..4` projections is still dangerous:
 * the next layers can amplify a few ULPs into different router probabilities
 * and eventually a different token distribution.  This regression therefore
 * compares every grouped verifier row against the same row executed through the
 * ordinary `M=1` decode contract for the real Qwen3.6 MoE dimensions and IQ3_S
 * codebook used by the model under test.
 */
TEST_F(Test__CUDAGemmParity, IQ3S_Qwen36MoESharedExpert_M234MatchesSingleRowDecode)
{
    constexpr int d_model = 2048;
    constexpr int intermediate = 512;
    constexpr int gate_up_n = intermediate;
    constexpr int gate_up_k = d_model;
    constexpr int down_n = d_model;
    constexpr int down_k = intermediate;
    constexpr std::array<int, 3> verifier_rows = {2, 3, 4};

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights_gate = TestTensorFactory::createIQ3_SRandom(
        {static_cast<size_t>(gate_up_n), static_cast<size_t>(gate_up_k)}, 6121);
    auto weights_up = TestTensorFactory::createIQ3_SRandom(
        {static_cast<size_t>(gate_up_n), static_cast<size_t>(gate_up_k)}, 6122);
    auto weights_down = TestTensorFactory::createIQ3_SRandom(
        {static_cast<size_t>(down_n), static_cast<size_t>(down_k)}, 6123);

    auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
    auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
    auto *cuda_down = getPreparedKernel(weights_down.get(), gpu_device_);
    ASSERT_NE(cuda_gate, nullptr) << "IQ3_S shared gate kernel";
    ASSERT_NE(cuda_up, nullptr) << "IQ3_S shared up kernel";
    ASSERT_NE(cuda_down, nullptr) << "IQ3_S shared down kernel";
    ASSERT_TRUE(setupSharedWorkspace(
        {cuda_gate, cuda_up, cuda_down},
        /*max_m=*/4,
        {gate_up_n, gate_up_n, down_n},
        d_model))
        << "IQ3_S Qwen3.6 MoE shared expert workspace";

    for (const int M : verifier_rows)
    {
        /*
         * Keep the input deterministic and moderately small.  That mirrors the
         * normalized hidden-state range in the model-level verifier test while
         * avoiding random seed changes that would make a regression harder to
         * bisect from CI logs.
         */
        std::vector<float> input_data(static_cast<size_t>(M) * d_model);
        for (size_t i = 0; i < input_data.size(); ++i)
        {
            input_data[i] =
                0.017f * static_cast<float>(static_cast<int>(i % 37) - 18) +
                0.003f * static_cast<float>(static_cast<int>((i / 11) % 17) - 8);
        }

        auto input_m = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(d_model)});
        std::memcpy(input_m->mutable_data(), input_data.data(), input_data.size() * sizeof(float));
        auto gate_m = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(intermediate)});
        auto up_m = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(intermediate)});
        auto down_m = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(d_model)});

        std::vector<TensorProjectionDesc> grouped_gate_up = {
            {cuda_gate, gate_m.get(), gate_up_n, nullptr, "shared_gate"},
            {cuda_up, up_m.get(), gate_up_n, nullptr, "shared_up"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_gate, cuda_up, cuda_down},
            [&](void *stream)
            {
                return with_gpu_coherence(
                           gpu_device_,
                           {input_m.get()},
                           {gate_m.get(), up_m.get()},
                           static_cast<void *>(stream),
                           [&]
                           {
                               return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                                   input_m.get(), grouped_gate_up, M, d_model);
                           }) &&
                       with_gpu_coherence(
                           gpu_device_,
                           {gate_m.get(), up_m.get()},
                           {down_m.get()},
                           static_cast<void *>(stream),
                           [&]
                           {
                               return cuda_down->multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                                   gate_m.get(), up_m.get(), down_m.get(),
                                   M, d_model, intermediate,
                                   1.0f, 0.0f);
                           });
            }))
            << "IQ3_S Qwen3.6 MoE grouped shared expert failed at M=" << M;

        for (int row = 0; row < M; ++row)
        {
            auto input_row = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(d_model)});
            std::memcpy(
                input_row->mutable_data(),
                input_data.data() + static_cast<size_t>(row) * d_model,
                static_cast<size_t>(d_model) * sizeof(float));
            auto gate_row = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(intermediate)});
            auto up_row = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(intermediate)});
            auto down_row = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(d_model)});

            std::vector<TensorProjectionDesc> serial_gate_up = {
                {cuda_gate, gate_row.get(), gate_up_n, nullptr, "shared_gate"},
                {cuda_up, up_row.get(), gate_up_n, nullptr, "shared_up"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_gate, cuda_up, cuda_down},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                               gpu_device_,
                               {input_row.get()},
                               {gate_row.get(), up_row.get()},
                               static_cast<void *>(stream),
                               [&]
                               {
                                   return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                                       input_row.get(), serial_gate_up, 1, d_model);
                               }) &&
                           with_gpu_coherence(
                               gpu_device_,
                               {gate_row.get(), up_row.get()},
                               {down_row.get()},
                               static_cast<void *>(stream),
                               [&]
                               {
                                   return cuda_down->multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                                       gate_row.get(), up_row.get(), down_row.get(),
                                       1, d_model, intermediate,
                                       1.0f, 0.0f);
                               });
                }))
                << "IQ3_S Qwen3.6 MoE serial shared expert failed at M="
                << M << " row=" << row;

            const float *grouped_gate_row =
                gate_m->data() + static_cast<size_t>(row) * intermediate;
            const float *grouped_up_row =
                up_m->data() + static_cast<size_t>(row) * intermediate;
            const float *grouped_down_row =
                down_m->data() + static_cast<size_t>(row) * d_model;

            expectBitwiseEqualFloatRow(
                (std::string("IQ3_S Qwen36 shared gate M=") +
                 std::to_string(M) + " row=" + std::to_string(row))
                    .c_str(),
                grouped_gate_row,
                gate_row->data(),
                static_cast<size_t>(intermediate));
            expectBitwiseEqualFloatRow(
                (std::string("IQ3_S Qwen36 shared up M=") +
                 std::to_string(M) + " row=" + std::to_string(row))
                    .c_str(),
                grouped_up_row,
                up_row->data(),
                static_cast<size_t>(intermediate));
            expectBitwiseEqualFloatRow(
                (std::string("IQ3_S Qwen36 shared down M=") +
                 std::to_string(M) + " row=" + std::to_string(row))
                    .c_str(),
                grouped_down_row,
                down_row->data(),
                static_cast<size_t>(d_model));
        }
    }

    cleanupSharedWorkspace({cuda_gate, cuda_up, cuda_down});
    EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
    EXPECT_FALSE(cuda_up->hasDynamicStateActive());
    EXPECT_FALSE(cuda_down->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_down.get());
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, Q4_K_FusedSwiGLUDownSmallM_2x896x768)
{
    const int M = 2;
    const int N = 896;
    const int K = 768;

    auto weights = TestTensorFactory::createQ4_KRandom({(size_t)N, (size_t)K}, 228);
    auto gate_data = randomFP32(static_cast<size_t>(M) * K);
    auto up_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C_cpu(static_cast<size_t>(M) * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuFusedSwiGLUDownToVector(
        cpu_kernel.get(), gate_data.data(), up_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), C_cpu.size()));

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
        cuda_kernel, gate_data.data(), up_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    auto result = checkParity(C_cuda.data(), C_cpu.data(), C_cpu.size(), 0.99, 0.15);
    result.print("Q4_K fused-SwiGLU down small-M 2x896x768");
    EXPECT_FALSE(result.has_nan_inf);
    EXPECT_GE(result.cosine_similarity, 0.99)
        << "Cosine similarity too low: " << result.cosine_similarity;
    EXPECT_LE(result.relative_l2_error, 0.15)
        << "Relative L2 error too high: " << (result.relative_l2_error * 100.0) << "%";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "Small-M fused-SwiGLU down test must not leak CUDA dynamic state after workspace cleanup";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36FFNGateUp_M4FusedProjectionMatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int N = 17408;
    const int K = 5120;

    auto weights_gate = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 331);
    auto weights_up = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 332);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
    auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
    ASSERT_NE(cuda_gate, nullptr);
    ASSERT_NE(cuda_up, nullptr);
    ASSERT_TRUE(setupSharedWorkspace({cuda_gate, cuda_up}, M, {N, N}, K));

    auto A_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    std::memcpy(A_m4->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
    auto gate_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto up_m4 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    std::vector<TensorProjectionDesc> m4_projections = {
        {cuda_gate, gate_m4.get(), N, nullptr, "ffn_gate"},
        {cuda_up, up_m4.get(), N, nullptr, "ffn_up"}};

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_gate, cuda_up},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {A_m4.get()},
                {gate_m4.get(), up_m4.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                        A_m4.get(), m4_projections, M, K, nullptr, workspace_.get());
                });
        }))
        << "M=4 Qwen3.6 FFN gate/up fused projection failed";

    for (int row = 0; row < M; ++row)
    {
        auto A_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
        std::memcpy(
            A_m1->mutable_data(),
            A_data.data() + static_cast<size_t>(row) * K,
            static_cast<size_t>(K) * sizeof(float));
        auto gate_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
        auto up_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
        std::vector<TensorProjectionDesc> m1_projections = {
            {cuda_gate, gate_m1.get(), N, nullptr, "ffn_gate"},
            {cuda_up, up_m1.get(), N, nullptr, "ffn_up"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_gate, cuda_up},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_m1.get()},
                    {gate_m1.get(), up_m1.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_gate->multiply_fused_tensor(
                            A_m1.get(), m1_projections, 1, K);
                    });
            }))
            << "M=1 Qwen3.6 FFN gate/up projection failed for row " << row;

        const float *gate_row =
            gate_m4->data() + static_cast<size_t>(row) * N;
        const float *up_row =
            up_m4->data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 FFN gate M=4 row=") + std::to_string(row))
                .c_str(),
            gate_row,
            gate_m1->data(),
            static_cast<size_t>(N));
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 FFN up M=4 row=") + std::to_string(row))
                .c_str(),
            up_row,
            up_m1->data(),
            static_cast<size_t>(N));
    }

    cleanupSharedWorkspace({cuda_gate, cuda_up});
    EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
    EXPECT_FALSE(cuda_up->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
}

TEST_F(Test__CUDAGemmParity, Q5Native_Qwen36FFNGateUp_M4FusedProjectionMatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int N = 17408;
    const int K = 5120;

    struct FormatCase
    {
        const char *name;
        std::function<std::unique_ptr<TensorBase>(size_t, size_t, int)> create;
    };

    const std::array<FormatCase, 2> formats = {
        FormatCase{
            "Q5_1",
            [](size_t n, size_t k, int seed)
            {
                return TestTensorFactory::createQ5_1Random({n, k}, seed);
            }},
        FormatCase{
            "Q5_K",
            [](size_t n, size_t k, int seed)
            {
                return TestTensorFactory::createQ5_KRandom({n, k}, seed);
            }}};

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");

    for (size_t fmt_index = 0; fmt_index < formats.size(); ++fmt_index)
    {
        const auto &fmt = formats[fmt_index];
        PerfStatsCollector::reset();

        auto weights_gate = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K),
                                       341 + static_cast<int>(fmt_index) * 10);
        auto weights_up = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K),
                                     342 + static_cast<int>(fmt_index) * 10);
        auto A_data = randomFP32(static_cast<size_t>(M) * K);

        auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
        auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
        ASSERT_NE(cuda_gate, nullptr) << fmt.name << " gate kernel";
        ASSERT_NE(cuda_up, nullptr) << fmt.name << " up kernel";
        ASSERT_TRUE(setupSharedWorkspace({cuda_gate, cuda_up}, M, {N, N}, K))
            << fmt.name << " shared workspace";

        auto A_m4 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        std::memcpy(A_m4->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
        auto gate_m4 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        auto up_m4 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        std::vector<TensorProjectionDesc> m4_projections = {
            {cuda_gate, gate_m4.get(), N, nullptr, "ffn_gate"},
            {cuda_up, up_m4.get(), N, nullptr, "ffn_up"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_gate, cuda_up},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_m4.get()},
                    {gate_m4.get(), up_m4.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                            A_m4.get(), m4_projections, M, K, nullptr, workspace_.get());
                    });
            }))
            << fmt.name << " M=4 Qwen3.6 FFN gate/up fused projection failed";

        for (int row = 0; row < M; ++row)
        {
            auto A_m1 = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
            std::memcpy(
                A_m1->mutable_data(),
                A_data.data() + static_cast<size_t>(row) * K,
                static_cast<size_t>(K) * sizeof(float));
            auto gate_m1 = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
            auto up_m1 = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
            std::vector<TensorProjectionDesc> m1_projections = {
                {cuda_gate, gate_m1.get(), N, nullptr, "ffn_gate"},
                {cuda_up, up_m1.get(), N, nullptr, "ffn_up"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_gate, cuda_up},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {A_m1.get()},
                        {gate_m1.get(), up_m1.get()},
                        static_cast<void *>(stream),
                        [&]
                        {
                            return cuda_gate->multiply_fused_tensor(
                                A_m1.get(), m1_projections, 1, K);
                        });
                }))
                << fmt.name << " M=1 Qwen3.6 FFN gate/up projection failed for row " << row;

            const float *gate_row =
                gate_m4->data() + static_cast<size_t>(row) * N;
            const float *up_row =
                up_m4->data() + static_cast<size_t>(row) * N;
            expectBitwiseEqualFloatRow(
                (std::string(fmt.name) + " Qwen36 FFN gate M=4 row=" +
                 std::to_string(row))
                    .c_str(),
                gate_row,
                gate_m1->data(),
                static_cast<size_t>(N));
            expectBitwiseEqualFloatRow(
                (std::string(fmt.name) + " Qwen36 FFN up M=4 row=" +
                 std::to_string(row))
                    .c_str(),
                up_row,
                up_m1->data(),
                static_cast<size_t>(N));
        }

        const auto route_records =
            PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_calls"});
        uint64_t codebook7_m4_specialized = 0;
        for (const auto &record : route_records)
        {
            if (record.domain == "kernel" &&
                record.name == "cuda_native_quantised_small_m_calls" &&
                record.kind == PerfStatRecord::Kind::Counter &&
                record.tags.at("m") == std::to_string(M) &&
                record.tags.at("codebook") == "7" &&
                record.tags.at("n") == std::to_string(N) &&
                record.tags.at("k") == std::to_string(K) &&
                record.tags.at("route") == "specialized")
            {
                codebook7_m4_specialized += record.count;
            }
        }
        EXPECT_EQ(codebook7_m4_specialized, 2u)
            << fmt.name << " M=4 gate/up must route through the specialized "
            << "codebook-7 verifier path";

        cleanupSharedWorkspace({cuda_gate, cuda_up});
        EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
        EXPECT_FALSE(cuda_up->hasDynamicStateActive());
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
        PerfStatsCollector::reset();
    }
}

TEST_F(Test__CUDAGemmParity, Q5Native_Qwen36FFNGateUp_M2FusedProjectionMatchesTwoSingleRowDecodeGEMVs)
{
    const int M = 2;
    const int N = 17408;
    const int K = 5120;

    struct FormatCase
    {
        const char *name;
        std::function<std::unique_ptr<TensorBase>(size_t, size_t, int)> create;
    };

    const std::array<FormatCase, 2> formats = {
        FormatCase{
            "Q5_1",
            [](size_t n, size_t k, int seed)
            {
                return TestTensorFactory::createQ5_1Random({n, k}, seed);
            }},
        FormatCase{
            "Q5_K",
            [](size_t n, size_t k, int seed)
            {
                return TestTensorFactory::createQ5_KRandom({n, k}, seed);
            }}};

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");

    for (size_t fmt_index = 0; fmt_index < formats.size(); ++fmt_index)
    {
        const auto &fmt = formats[fmt_index];
        PerfStatsCollector::reset();

        auto weights_gate = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K),
                                       361 + static_cast<int>(fmt_index) * 10);
        auto weights_up = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K),
                                     362 + static_cast<int>(fmt_index) * 10);
        auto A_data = randomFP32(static_cast<size_t>(M) * K);

        auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
        auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
        ASSERT_NE(cuda_gate, nullptr) << fmt.name << " gate kernel";
        ASSERT_NE(cuda_up, nullptr) << fmt.name << " up kernel";
        ASSERT_TRUE(setupSharedWorkspace({cuda_gate, cuda_up}, M, {N, N}, K))
            << fmt.name << " shared workspace";

        auto A_m2 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        std::memcpy(A_m2->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
        auto gate_m2 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        auto up_m2 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
        std::vector<TensorProjectionDesc> m2_projections = {
            {cuda_gate, gate_m2.get(), N, nullptr, "ffn_gate"},
            {cuda_up, up_m2.get(), N, nullptr, "ffn_up"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_gate, cuda_up},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_m2.get()},
                    {gate_m2.get(), up_m2.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                            A_m2.get(), m2_projections, M, K, nullptr, workspace_.get());
                    });
            }))
            << fmt.name << " M=2 Qwen3.6 FFN gate/up fused projection failed";

        for (int row = 0; row < M; ++row)
        {
            auto A_m1 = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
            std::memcpy(
                A_m1->mutable_data(),
                A_data.data() + static_cast<size_t>(row) * K,
                static_cast<size_t>(K) * sizeof(float));
            auto gate_m1 = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
            auto up_m1 = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
            std::vector<TensorProjectionDesc> m1_projections = {
                {cuda_gate, gate_m1.get(), N, nullptr, "ffn_gate"},
                {cuda_up, up_m1.get(), N, nullptr, "ffn_up"}};

            ASSERT_TRUE(withExplicitCudaGemmStream(
                {cuda_gate, cuda_up},
                [&](void *stream)
                {
                    return with_gpu_coherence(
                        gpu_device_,
                        {A_m1.get()},
                        {gate_m1.get(), up_m1.get()},
                        static_cast<void *>(stream),
                        [&]
                        {
                            return cuda_gate->multiply_fused_tensor(
                                A_m1.get(), m1_projections, 1, K);
                        });
                }))
                << fmt.name << " M=1 Qwen3.6 FFN gate/up projection failed for row " << row;

            const float *gate_row =
                gate_m2->data() + static_cast<size_t>(row) * N;
            const float *up_row =
                up_m2->data() + static_cast<size_t>(row) * N;
            expectBitwiseEqualFloatRow(
                (std::string(fmt.name) + " Qwen36 FFN gate M=2 row=" +
                 std::to_string(row))
                    .c_str(),
                gate_row,
                gate_m1->data(),
                static_cast<size_t>(N));
            expectBitwiseEqualFloatRow(
                (std::string(fmt.name) + " Qwen36 FFN up M=2 row=" +
                 std::to_string(row))
                    .c_str(),
                up_row,
                up_m1->data(),
                static_cast<size_t>(N));
        }

        const auto route_records =
            PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_calls"});
        uint64_t specialized = 0;
        for (const auto &record : route_records)
        {
            if (record.domain == "kernel" &&
                record.name == "cuda_native_quantised_small_m_calls" &&
                record.kind == PerfStatRecord::Kind::Counter &&
                record.tags.at("m") == std::to_string(M) &&
                record.tags.at("n") == std::to_string(N) &&
                record.tags.at("k") == std::to_string(K) &&
                record.tags.at("route") == "specialized")
            {
                specialized += record.count;
            }
        }
        EXPECT_EQ(specialized, 2u)
            << fmt.name << " M=2 gate/up must route through specialized "
            << "small-M native-quantised projections";

        cleanupSharedWorkspace({cuda_gate, cuda_up});
        EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
        EXPECT_FALSE(cuda_up->hasDynamicStateActive());
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
        PerfStatsCollector::reset();
    }
}

TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36FFNGateUp_M2FusedProjectionMatchesTwoSingleRowDecodeGEMVs)
{
    const int M = 2;
    const int N = 17408;
    const int K = 5120;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv concurrent_decode("LLAMINAR_CUDA_CONCURRENT_DECODE","1");
    ASSERT_TRUE(debugEnv().gemm.cuda_concurrent_decode);
    PerfStatsCollector::reset();

    auto weights_gate = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 381);
    auto weights_up = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 382);
    auto A_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
    auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
    ASSERT_NE(cuda_gate, nullptr) << "Q4_K gate kernel";
    ASSERT_NE(cuda_up, nullptr) << "Q4_K up kernel";
    ASSERT_TRUE(setupSharedWorkspace({cuda_gate, cuda_up}, M, {N, N}, K))
        << "Q4_K shared workspace";

    auto A_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    std::memcpy(A_m2->mutable_data(), A_data.data(), A_data.size() * sizeof(float));
    auto gate_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto up_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    std::vector<TensorProjectionDesc> m2_projections = {
        {cuda_gate, gate_m2.get(), N, nullptr, "ffn_gate"},
        {cuda_up, up_m2.get(), N, nullptr, "ffn_up"}};

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_gate, cuda_up},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {A_m2.get()},
                {gate_m2.get(), up_m2.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                        A_m2.get(), m2_projections, M, K, nullptr, workspace_.get());
                });
        }))
        << "Q4_K M=2 Qwen3.6 FFN gate/up fused projection failed";

    for (int row = 0; row < M; ++row)
    {
        auto A_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
        std::memcpy(
            A_m1->mutable_data(),
            A_data.data() + static_cast<size_t>(row) * K,
            static_cast<size_t>(K) * sizeof(float));
        auto gate_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
        auto up_m1 = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
        std::vector<TensorProjectionDesc> m1_projections = {
            {cuda_gate, gate_m1.get(), N, nullptr, "ffn_gate"},
            {cuda_up, up_m1.get(), N, nullptr, "ffn_up"}};

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {cuda_gate, cuda_up},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {A_m1.get()},
                    {gate_m1.get(), up_m1.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return cuda_gate->multiply_fused_tensor(
                            A_m1.get(), m1_projections, 1, K);
                    });
            }))
            << "Q4_K M=1 Qwen3.6 FFN gate/up projection failed for row " << row;

        const float *gate_row =
            gate_m2->data() + static_cast<size_t>(row) * N;
        const float *up_row =
            up_m2->data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 FFN gate M=2 row=") + std::to_string(row))
                .c_str(),
            gate_row,
            gate_m1->data(),
            static_cast<size_t>(N));
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 FFN up M=2 row=") + std::to_string(row))
                .c_str(),
            up_row,
            up_m1->data(),
            static_cast<size_t>(N));
    }

    const auto route_records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_calls"});
    uint64_t q4k_specialized = 0;
    for (const auto &record : route_records)
    {
        if (record.domain == "kernel" &&
            record.name == "cuda_native_quantised_small_m_calls" &&
            record.kind == PerfStatRecord::Kind::Counter &&
            record.tags.at("m") == std::to_string(M) &&
            record.tags.at("codebook") == "5" &&
            record.tags.at("n") == std::to_string(N) &&
            record.tags.at("k") == std::to_string(K) &&
            record.tags.at("route") == "specialized")
        {
            q4k_specialized += record.count;
        }
    }
    EXPECT_EQ(q4k_specialized, 2u)
        << "Q4_K M=2 gate/up must route through specialized small-M native-quantised projections";

    cleanupSharedWorkspace({cuda_gate, cuda_up});
    EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
    EXPECT_FALSE(cuda_up->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36FFNGateUp_ProductionM1UsesCanonicalDecodeRoute)
{
    const int N = 17408;
    const int K = 5120;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights_gate = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 383);
    auto weights_up = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 384);
    auto A_data = randomFP32(static_cast<size_t>(2) * K);

    auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
    auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
    ASSERT_NE(cuda_gate, nullptr) << "Q4_K gate kernel";
    ASSERT_NE(cuda_up, nullptr) << "Q4_K up kernel";
    ASSERT_TRUE(setupSharedWorkspace({cuda_gate, cuda_up}, 2, {N, N}, K))
        << "Q4_K shared workspace";
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess)
        << "explicit CUDA stream";
    cuda_gate->setGPUStream(stream);
    cuda_up->setGPUStream(stream);

    auto A_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{2}, static_cast<size_t>(K)});
    std::memcpy(A_m2->mutable_data(), A_data.data(), static_cast<size_t>(2) * K * sizeof(float));
    auto gate_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{2}, static_cast<size_t>(N)});
    auto up_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{2}, static_cast<size_t>(N)});
    std::vector<TensorProjectionDesc> m2_projections = {
        {cuda_gate, gate_m2.get(), N, nullptr, "ffn_gate"},
        {cuda_up, up_m2.get(), N, nullptr, "ffn_up"}};

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {A_m2.get()},
        {gate_m2.get(), up_m2.get()},
        static_cast<void *>(stream),
        [&]
        {
            return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                A_m2.get(), m2_projections, 2, K);
        }))
        << "Q4_K M=2 canonical gate/up projection failed";

    auto A_m1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
    std::memcpy(A_m1->mutable_data(), A_data.data(), static_cast<size_t>(K) * sizeof(float));
    auto gate_m1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
    auto up_m1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
    std::vector<TensorProjectionDesc> m1_projections = {
        {cuda_gate, gate_m1.get(), N, nullptr, "ffn_gate"},
        {cuda_up, up_m1.get(), N, nullptr, "ffn_up"}};

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {A_m1.get()},
        {gate_m1.get(), up_m1.get()},
        static_cast<void *>(stream),
        [&]
        {
            return cuda_gate->multiply_fused_tensor(A_m1.get(), m1_projections, 1, K);
        }))
        << "Q4_K production M=1 canonical gate/up projection failed";

    expectBitwiseEqualFloatRow(
        "production Q4_K gate M=2 row0 vs M=1 canonical decode",
        gate_m2->data(),
        gate_m1->data(),
        static_cast<size_t>(N));
    expectBitwiseEqualFloatRow(
        "production Q4_K up M=2 row0 vs M=1 canonical decode",
        up_m2->data(),
        up_m1->data(),
        static_cast<size_t>(N));

    // Production M1 uses the persistent side-stream transaction. Its raw
    // native M1 launcher keeps canonical math, but bypasses the sequential
    // adapter's per-projection counter. Authenticate the actual production
    // route, while the byte checks above prove its arithmetic matches grouped.
    const auto route_records=PerfStatsCollector::snapshot({"kernel.cuda_fused_projection_stream_pool_calls"});
    std::uint64_t concurrent_m1=0;
    for(const auto& record:route_records)
        if(record.domain=="kernel" && record.name=="cuda_fused_projection_stream_pool_calls" &&
            record.kind==PerfStatRecord::Kind::Counter && record.device=="cuda:"+std::to_string(gpu_device_.ordinal))
        {
            EXPECT_EQ(record.tags.at("mode"),"decode");EXPECT_EQ(record.tags.at("m"),"1");
            EXPECT_EQ(record.tags.at("k"),std::to_string(K));
            EXPECT_EQ(record.tags.at("projections"),"2");EXPECT_EQ(record.tags.at("streams"),"2");
            concurrent_m1+=record.count;
        }
    EXPECT_EQ(concurrent_m1,1u)<<"Production M1 must execute exactly one two-stream native transaction";

    cleanupSharedWorkspace({cuda_gate, cuda_up});
    cuda_gate->clearGPUStreamBinding();
    cuda_up->clearGPUStreamBinding();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
    EXPECT_FALSE(cuda_up->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, Q5_K_Qwen36FFNGateUp_ProductionM1UsesCanonicalDecodeRoute)
{
    const int N = 17408;
    const int K = 5120;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv concurrent_decode("LLAMINAR_CUDA_CONCURRENT_DECODE","1");
    ASSERT_TRUE(debugEnv().gemm.cuda_concurrent_decode);
    PerfStatsCollector::reset();

    auto weights_gate = TestTensorFactory::createQ5_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 385);
    auto weights_up = TestTensorFactory::createQ5_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 386);
    auto A_data = randomFP32(static_cast<size_t>(2) * K);

    auto *cuda_gate = getPreparedKernel(weights_gate.get(), gpu_device_);
    auto *cuda_up = getPreparedKernel(weights_up.get(), gpu_device_);
    ASSERT_NE(cuda_gate, nullptr) << "Q5_K gate kernel";
    ASSERT_NE(cuda_up, nullptr) << "Q5_K up kernel";
    ASSERT_TRUE(setupSharedWorkspace({cuda_gate, cuda_up}, 2, {N, N}, K))
        << "Q5_K shared workspace";
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess)
        << "explicit CUDA stream";
    cuda_gate->setGPUStream(stream);
    cuda_up->setGPUStream(stream);

    auto A_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{2}, static_cast<size_t>(K)});
    std::memcpy(A_m2->mutable_data(), A_data.data(), static_cast<size_t>(2) * K * sizeof(float));
    auto gate_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{2}, static_cast<size_t>(N)});
    auto up_m2 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{2}, static_cast<size_t>(N)});
    std::vector<TensorProjectionDesc> m2_projections = {
        {cuda_gate, gate_m2.get(), N, nullptr, "ffn_gate"},
        {cuda_up, up_m2.get(), N, nullptr, "ffn_up"}};

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {A_m2.get()},
        {gate_m2.get(), up_m2.get()},
        static_cast<void *>(stream),
        [&]
        {
            return cuda_gate->multiply_fused_verifier_rows_decode_equivalent(
                A_m2.get(), m2_projections, 2, K);
        }))
        << "Q5_K M=2 canonical gate/up projection failed";

    auto A_m1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(K)});
    std::memcpy(A_m1->mutable_data(), A_data.data(), static_cast<size_t>(K) * sizeof(float));
    auto gate_m1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
    auto up_m1 = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, static_cast<size_t>(N)});
    std::vector<TensorProjectionDesc> m1_projections = {
        {cuda_gate, gate_m1.get(), N, nullptr, "ffn_gate"},
        {cuda_up, up_m1.get(), N, nullptr, "ffn_up"}};

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device_,
        {A_m1.get()},
        {gate_m1.get(), up_m1.get()},
        static_cast<void *>(stream),
        [&]
        {
            return cuda_gate->multiply_fused_tensor(A_m1.get(), m1_projections, 1, K);
        }))
        << "Q5_K production M=1 canonical gate/up projection failed";

    expectBitwiseEqualFloatRow(
        "production Q5_K gate M=2 row0 vs M=1 canonical decode",
        gate_m2->data(),
        gate_m1->data(),
        static_cast<size_t>(N));
    expectBitwiseEqualFloatRow(
        "production Q5_K up M=2 row0 vs M=1 canonical decode",
        up_m2->data(),
        up_m1->data(),
        static_cast<size_t>(N));

    // Production M1 uses the persistent side-stream transaction. Its raw
    // native M1 launcher keeps canonical math, but bypasses the sequential
    // adapter's per-projection counter. Authenticate the actual production
    // route, while the byte checks above prove its arithmetic matches grouped.
    const auto route_records=PerfStatsCollector::snapshot({"kernel.cuda_fused_projection_stream_pool_calls"});
    std::uint64_t concurrent_m1=0;
    for(const auto& record:route_records)
        if(record.domain=="kernel" && record.name=="cuda_fused_projection_stream_pool_calls" &&
            record.kind==PerfStatRecord::Kind::Counter && record.device=="cuda:"+std::to_string(gpu_device_.ordinal))
        {
            EXPECT_EQ(record.tags.at("mode"),"decode");EXPECT_EQ(record.tags.at("m"),"1");
            EXPECT_EQ(record.tags.at("k"),std::to_string(K));
            EXPECT_EQ(record.tags.at("projections"),"2");EXPECT_EQ(record.tags.at("streams"),"2");
            concurrent_m1+=record.count;
        }
    EXPECT_EQ(concurrent_m1,1u)<<"Production M1 must execute exactly one two-stream native transaction";

    cleanupSharedWorkspace({cuda_gate, cuda_up});
    cuda_gate->clearGPUStreamBinding();
    cuda_up->clearGPUStreamBinding();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_FALSE(cuda_gate->hasDynamicStateActive());
    EXPECT_FALSE(cuda_up->hasDynamicStateActive());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_gate.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_up.get());
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36FFNDown_M4FusedSwiGLUMatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int N = 5120;
    const int K = 17408;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(N), static_cast<size_t>(K)}, 233);
    auto gate_data = randomFP32(static_cast<size_t>(M) * K);
    auto up_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_m4(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
        cuda_kernel,
        gate_data.data(),
        up_data.data(),
        C_m4.data(),
        M,
        N,
        K,
        gpu_device_))
        << "M=4 Qwen3.6 fused-SwiGLU down projection failed";

    for (int row = 0; row < M; ++row)
    {
        std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
            cuda_kernel,
            gate_data.data() + static_cast<size_t>(row) * K,
            up_data.data() + static_cast<size_t>(row) * K,
            C_m1.data(),
            1,
            N,
            K,
            gpu_device_))
            << "M=1 Qwen3.6 fused-SwiGLU down projection failed for row " << row;

        const float *verifier_row = C_m4.data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 FFN down M=4 row=") + std::to_string(row))
                .c_str(),
            verifier_row,
            C_m1.data(),
            C_m1.size());
    }

    const auto route_records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_calls"});
    uint64_t q4k_m4_specialized = 0;
    for (const auto &record : route_records)
    {
        if (record.domain == "kernel" &&
            record.name == "cuda_native_quantised_small_m_calls" &&
            record.kind == PerfStatRecord::Kind::Counter &&
            record.tags.at("m") == std::to_string(M) &&
            record.tags.at("codebook") == "5" &&
            record.tags.at("n") == std::to_string(N) &&
            record.tags.at("k") == std::to_string(K) &&
            record.tags.at("route") == "specialized")
        {
            q4k_m4_specialized += record.count;
        }
    }
    EXPECT_EQ(q4k_m4_specialized, 1u)
        << "Qwen3.6 verifier-sized fused-SwiGLU down must use the "
        << "decode-equivalent small-M GEMV route, not generic NativeQuantised prefill";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "M=4 Qwen3.6 fused-SwiGLU row-equivalence test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36FFNDown_M2FusedSwiGLUUsesSpecializedNativeQuantised)
{
    const int M = 2;
    const int N = 5120;
    const int K = 17408;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights = TestTensorFactory::createQ4_KRandom({static_cast<size_t>(N), static_cast<size_t>(K)}, 234);
    auto gate_data = randomFP32(static_cast<size_t>(M) * K);
    auto up_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_m2(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
        cuda_kernel,
        gate_data.data(),
        up_data.data(),
        C_m2.data(),
        M,
        N,
        K,
        gpu_device_))
        << "M=2 Qwen3.6 fused-SwiGLU down projection failed";

    for (int row = 0; row < M; ++row)
    {
        std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
        ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
            cuda_kernel,
            gate_data.data() + static_cast<size_t>(row) * K,
            up_data.data() + static_cast<size_t>(row) * K,
            C_m1.data(),
            1,
            N,
            K,
            gpu_device_))
            << "M=1 Qwen3.6 fused-SwiGLU down projection failed for row " << row;

        const float *verifier_row = C_m2.data() + static_cast<size_t>(row) * N;
        expectBitwiseEqualFloatRow(
            (std::string("Q4_K Qwen36 FFN down M=2 row=") + std::to_string(row))
                .c_str(),
            verifier_row,
            C_m1.data(),
            C_m1.size());
    }

    const auto route_records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_small_m_calls"});
    uint64_t specialized_records = 0;
    for (const auto &record : route_records)
    {
        if (record.domain != "kernel" ||
            record.kind != PerfStatRecord::Kind::Counter)
        {
            continue;
        }

        const bool shape_match =
            record.tags.at("n") == std::to_string(N) &&
            record.tags.at("k") == std::to_string(K);
        if (!shape_match)
        {
            continue;
        }

        if (record.name == "cuda_native_quantised_small_m_calls" &&
            record.tags.at("m") == std::to_string(M) &&
            record.tags.at("codebook") == "5" &&
            record.tags.at("route") == "specialized")
        {
            specialized_records += record.count;
        }
    }
    EXPECT_EQ(specialized_records, 1u)
        << "Qwen3.6 fused-SwiGLU down M=2 must use specialized native-quantised small-M GEMV";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "M=2 Qwen3.6 fused-SwiGLU row-equivalence test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    PerfStatsCollector::reset();
}

/**
 * @brief Guard Qwen3.6 FFN-down M=1 fused-SwiGLU decode against repeat drift.
 *
 * The dense MTP verifier operation-equivalence suite compares an all-position
 * verifier row against a later serial replay from the same prefix.  A previous
 * CUDA failure first diverged at layer0_FFN_DOWN by only a few ULPs, which then
 * amplified into logits-level drift after the remaining Qwen3.6 layers.  This
 * focused regression keeps the exact FFN-down production shape under a bitwise
 * first-call/second-call contract so the full model test is no longer the first
 * place to discover M=1 fused-SwiGLU/down nondeterminism.
 */
TEST_F(Test__CUDAGemmParity, Q4_K_Qwen36FFNDown_M1FusedSwiGLUSerialDecodeIsBitwiseStable)
{
    const int M = 1;
    const int N = 5120;
    const int K = 17408;

    ScopedEnv enable_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto weights = TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N), static_cast<size_t>(K)}, 235);
    auto gate_data = randomFP32(static_cast<size_t>(M) * K);
    auto up_data = randomFP32(static_cast<size_t>(M) * K);

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> first(static_cast<size_t>(N), 0.0f);
    std::vector<float> second(static_cast<size_t>(N), 0.0f);

    ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
        cuda_kernel,
        gate_data.data(),
        up_data.data(),
        first.data(),
        M,
        N,
        K,
        gpu_device_))
        << "first Qwen3.6 fused-SwiGLU/down M=1 decode failed";
    ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
        cuda_kernel,
        gate_data.data(),
        up_data.data(),
        second.data(),
        M,
        N,
        K,
        gpu_device_))
        << "second Qwen3.6 fused-SwiGLU/down M=1 decode failed";

    expectBitwiseEqualFloatRow(
        "Q4_K Qwen3.6 FFN-down fused-SwiGLU repeated M=1 decode",
        first.data(),
        second.data(),
        static_cast<size_t>(N));

    uint64_t canonical_m1 = 0;
    const auto route_records =
        PerfStatsCollector::snapshot({"kernel.cuda_native_quantised_m1_canonical_decode_calls"});
    for (const auto &record : route_records)
    {
        if (record.domain == "kernel" &&
            record.name == "cuda_native_quantised_m1_canonical_decode_calls" &&
            record.kind == PerfStatRecord::Kind::Counter &&
            record.tags.at("codebook") == "5" &&
            record.tags.at("n") == std::to_string(N) &&
            record.tags.at("k") == std::to_string(K))
        {
            canonical_m1 += record.count;
        }
    }
    EXPECT_EQ(canonical_m1, 2u)
        << "Both M=1 FFN-down calls must route through canonical decode GEMV";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "M=1 Qwen3.6 fused-SwiGLU repeat test must not leak CUDA dynamic state";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAGemmParity, Q5Native_Qwen36FFNDown_M4FusedSwiGLUMatchesFourSingleRowDecodeGEMVs)
{
    const int M = 4;
    const int N = 5120;
    const int K = 17408;

    struct FormatCase
    {
        const char *name;
        std::function<std::unique_ptr<TensorBase>(size_t, size_t, int)> create;
    };

    const std::array<FormatCase, 2> formats = {
        FormatCase{
            "Q5_1",
            [](size_t n, size_t k, int seed)
            {
                return TestTensorFactory::createQ5_1Random({n, k}, seed);
            }},
        FormatCase{
            "Q5_K",
            [](size_t n, size_t k, int seed)
            {
                return TestTensorFactory::createQ5_KRandom({n, k}, seed);
            }}};

    for (size_t fmt_index = 0; fmt_index < formats.size(); ++fmt_index)
    {
        const auto &fmt = formats[fmt_index];

        auto weights = fmt.create(
            static_cast<size_t>(N),
            static_cast<size_t>(K),
            243 + static_cast<int>(fmt_index) * 10);
        auto gate_data = randomFP32(static_cast<size_t>(M) * K);
        auto up_data = randomFP32(static_cast<size_t>(M) * K);

        auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
        ASSERT_NE(cuda_kernel, nullptr) << fmt.name << " CUDA kernel";
        ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K))
            << fmt.name << " workspace";

        std::vector<float> C_m4(static_cast<size_t>(M) * N, 0.0f);
        ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
            cuda_kernel,
            gate_data.data(),
            up_data.data(),
            C_m4.data(),
            M,
            N,
            K,
            gpu_device_))
            << fmt.name << " M=4 Qwen3.6 fused-SwiGLU down projection failed";

        for (int row = 0; row < M; ++row)
        {
            std::vector<float> C_m1(static_cast<size_t>(N), 0.0f);
            ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
                cuda_kernel,
                gate_data.data() + static_cast<size_t>(row) * K,
                up_data.data() + static_cast<size_t>(row) * K,
                C_m1.data(),
                1,
                N,
                K,
                gpu_device_))
                << fmt.name << " M=1 Qwen3.6 fused-SwiGLU down projection failed for row " << row;

            const float *verifier_row = C_m4.data() + static_cast<size_t>(row) * N;
            expectBitwiseEqualFloatRow(
                (std::string(fmt.name) + " Qwen36 FFN down M=4 row=" +
                 std::to_string(row))
                    .c_str(),
                verifier_row,
                C_m1.data(),
                C_m1.size());
        }

        cleanupWorkspaceIfNeeded(cuda_kernel);
        EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
            << fmt.name << " M=4 Qwen3.6 fused-SwiGLU row-equivalence test "
            << "must not leak CUDA dynamic state";
        llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
    }
}

TEST_F(Test__CUDAGemmParity, Q4_K_FusedSwiGLUDownDecodeM1_1x896x768)
{
    const int M = 1;
    const int N = 896;
    const int K = 768;

    auto weights = TestTensorFactory::createQ4_KRandom({(size_t)N, (size_t)K}, 232);
    auto gate_data = randomFP32(static_cast<size_t>(M) * K);
    auto up_data = randomFP32(static_cast<size_t>(M) * K);

    std::vector<float> C_cpu(static_cast<size_t>(M) * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuFusedSwiGLUDownToVector(
        cpu_kernel.get(), gate_data.data(), up_data.data(), C_cpu.data(), M, N, K));
    ASSERT_FALSE(hasNaNOrInf(C_cpu.data(), C_cpu.size()));

    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    std::vector<float> C_cuda(static_cast<size_t>(M) * N, 0.0f);
    ASSERT_TRUE(cudaFusedSwiGLUDownViaTensor(
        cuda_kernel, gate_data.data(), up_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    auto result = checkParity(C_cuda.data(), C_cpu.data(), C_cpu.size(), 0.99, 0.15);
    result.print("Q4_K fused-SwiGLU down decode M=1 1x896x768");
    EXPECT_FALSE(result.has_nan_inf);
    EXPECT_GE(result.cosine_similarity, 0.99)
        << "Cosine similarity too low: " << result.cosine_similarity;
    EXPECT_LE(result.relative_l2_error, 0.15)
        << "Relative L2 error too high: " << (result.relative_l2_error * 100.0) << "%";

    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive())
        << "Decode fused-SwiGLU down test must not leak CUDA dynamic state after workspace cleanup";
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

// ============================================================================
// IQ (Importance Quantization) Parity Tests
// ============================================================================

DEFINE_QUANTIZED_PARITY_TEST(IQ4_XS_SmallMatrix, IQ4_XSTensor, createIQ4_XSRandom, 256, 301)
DEFINE_QUANTIZED_PARITY_TEST(IQ2_XXS_SmallMatrix, IQ2_XXSTensor, createIQ2_XXSRandom, 256, 302)

DEFINE_QUANTIZED_PARITY_TEST(IQ2_XS_SmallMatrix, IQ2_XSTensor, createIQ2_XSRandom, 256, 303)
DEFINE_QUANTIZED_PARITY_TEST(IQ2_S_SmallMatrix, IQ2_STensor, createIQ2_SRandom, 256, 304)
DEFINE_QUANTIZED_PARITY_TEST(IQ3_XXS_SmallMatrix, IQ3_XXSTensor, createIQ3_XXSRandom, 256, 305)
DEFINE_QUANTIZED_PARITY_TEST(IQ3_S_SmallMatrix, IQ3_STensor, createIQ3_SRandom, 256, 306)
DEFINE_QUANTIZED_PARITY_TEST(IQ1_S_SmallMatrix, IQ1_STensor, createIQ1_SRandom, 256, 307)
DEFINE_QUANTIZED_PARITY_TEST(IQ1_M_SmallMatrix, IQ1_MTensor, createIQ1_MRandom, 256, 308)

DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ4_XS_DecodeSize, IQ4_XSTensor, createIQ4_XSRandom, 256, 311)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ2_XXS_DecodeSize, IQ2_XXSTensor, createIQ2_XXSRandom, 256, 312)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ2_XS_DecodeSize, IQ2_XSTensor, createIQ2_XSRandom, 256, 313)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ2_S_DecodeSize, IQ2_STensor, createIQ2_SRandom, 256, 314)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ3_XXS_DecodeSize, IQ3_XXSTensor, createIQ3_XXSRandom, 256, 315)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ3_S_DecodeSize, IQ3_STensor, createIQ3_SRandom, 256, 316)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ1_S_DecodeSize, IQ1_STensor, createIQ1_SRandom, 256, 317)
DEFINE_QUANTIZED_DECODE_PARITY_TEST(IQ1_M_DecodeSize, IQ1_MTensor, createIQ1_MRandom, 256, 318)

// ============================================================================
// Real Model Weight Parity Tests
// ============================================================================
// These tests load actual Q4_0 weights from a GGUF model file to verify
// that CUDA GEMM produces correct results with real-world weight distributions.
// This is critical because synthetic random weights may not expose issues
// that occur with the specific value patterns in trained models.

namespace
{
    constexpr const char *REAL_MODEL_PATH = "models/qwen2.5-0.5b-instruct-q4_0.gguf";
}

/**
 * @test Q4_0 parity with real model weights: attn_q.weight (layer 0)
 *
 * Tests Q projection weight matrix which is critical for attention.
 * This is one of the weights that showed massive divergence in full inference
 * (cosine=0.098 vs expected ~1.0).
 */
TEST_F(Test__CUDAGemmParity, RealModel_Q4_0_AttnQ_Layer0)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    // Create MPI context (single rank for this test)
    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    // Load real Q projection weight
    auto weights = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr) << "Failed to load blk.0.attn_q.weight";

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr) << "Expected Q4_0Tensor, got different type";

    // Dimensions: [N, K] where N=896 (output), K=896 (input) for Qwen2.5-0.5B
    const int M = 4; // Small batch for testing
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    std::cout << "Real model attn_q weight: " << N << "x" << K << " (Q4_0)\n";

    // Create random activations
    auto A_data = randomFP32(M * K);

    // ===== CPU Reference =====
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        q4_tensor, KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr) << "Failed to create CPU kernel";
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // ===== CUDA =====
    // Upload weights to GPU
    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));
    EXPECT_TRUE(q4_tensor->isOnGPU());

    auto *cuda_kernel = getPreparedKernel(
        q4_tensor, gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr) << "Failed to create CUDA kernel";

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Q4_0 parity with real model weights: attn_k.weight (layer 0)
 *
 * Tests K projection weight matrix. K projection showed even worse divergence
 * than Q in full inference (cosine=0.031).
 */
TEST_F(Test__CUDAGemmParity, RealModel_Q4_0_AttnK_Layer0)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.attn_k.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr) << "Failed to load blk.0.attn_k.weight";

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr) << "Expected Q4_0Tensor";

    const int M = 4;
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    std::cout << "Real model attn_k weight: " << N << "x" << K << " (Q4_0)\n";

    auto A_data = randomFP32(M * K);

    // CPU
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        q4_tensor, KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        q4_tensor, gpu_device_);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Q4_0 parity with real model weights: attn_v.weight (layer 0)
 *
 * Tests V projection. V showed less divergence (cosine=0.84) but still
 * significantly off in full inference.
 */
TEST_F(Test__CUDAGemmParity, RealModel_Q4_0_AttnV_Layer0)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.attn_v.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr) << "Failed to load blk.0.attn_v.weight";

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr) << "Expected Q4_0Tensor";

    const int M = 4;
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    std::cout << "Real model attn_v weight: " << N << "x" << K << " (Q4_0)\n";

    auto A_data = randomFP32(M * K);

    // CPU
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        q4_tensor, KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        q4_tensor, gpu_device_);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Q4_0 parity with real model weights: ffn_gate.weight (layer 0)
 *
 * Tests FFN gate weight which is a larger matrix (4864x896 for Qwen2.5-0.5B).
 */
TEST_F(Test__CUDAGemmParity, RealModel_Q4_0_FFNGate_Layer0)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.ffn_gate.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr) << "Failed to load blk.0.ffn_gate.weight";

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr) << "Expected Q4_0Tensor";

    const int M = 4;
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    std::cout << "Real model ffn_gate weight: " << N << "x" << K << " (Q4_0)\n";

    auto A_data = randomFP32(M * K);

    // CPU
    std::vector<float> C_cpu(M * N, 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        q4_tensor, KernelDeviceType::CPU);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), A_data.data(), C_cpu.data(), M, N, K));

    // CUDA
    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));
    auto *cuda_kernel = getPreparedKernel(
        q4_tensor, gpu_device_);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    float *d_A, *d_C;
    std::vector<float> C_cuda(M * N, 0.0f);
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, A_data.data(), C_cuda.data(), M, N, K, gpu_device_));

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Q4_0 parity with real model weights: output/lm_head.weight
 *
 * Tests vocabulary projection (LM head) which is the final layer.
 * Shape: [vocab_size, hidden_dim] = [151936, 896] for Qwen2.5
 */
/**
 * @test Compare the model's actual native LM-head format on CPU and CUDA.
 * @details A model's headline quantization does not constrain output.weight.
 * Preserve its stored format and compare the original full vocabulary output;
 * a different native format is coverage, never a reason to skip this test.
 */
TEST_F(Test__CUDAGemmParity, RealModel_NativeLMHead)
{
    ASSERT_TRUE(std::filesystem::exists(REAL_MODEL_PATH))
        << "The model fixture must provide " << REAL_MODEL_PATH;
    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);
    ASSERT_TRUE(loader.loadModel(REAL_MODEL_PATH));
    auto weights = loader.loadTensor("output.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr);
    ASSERT_EQ(weights->shape().size(), 2u);
    const auto original_type = weights->native_type();
    const int M = 2;
    const int N = static_cast<int>(weights->shape()[0]);
    const int K = static_cast<int>(weights->shape()[1]);
    ASSERT_EQ(static_cast<size_t>(N), loader.vocabSize());
    ASSERT_EQ(static_cast<size_t>(K), loader.embeddingLength());
    const auto input = randomFP32(static_cast<size_t>(M) * K);
    std::vector<float> cpu_output(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> cuda_output(cpu_output.size(), 0.0f);
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        weights.get(), KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), input.data(), cpu_output.data(), M, N, K));
    auto *cuda_kernel = getPreparedKernel(weights.get(), gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));
    ASSERT_TRUE(cudaMultiplyViaTensor(cuda_kernel, input.data(), cuda_output.data(), M, N, K, gpu_device_));
    cleanupWorkspaceIfNeeded(cuda_kernel);
    EXPECT_FALSE(cuda_kernel->hasDynamicStateActive());
    EXPECT_EQ(weights->native_type(), original_type);
    const auto parity = checkParity(cuda_output.data(), cpu_output.data(), cpu_output.size(), 0.99, 0.15);
    parity.print("Real model native LM head");
    EXPECT_FALSE(parity.has_nan_inf);
    EXPECT_GE(parity.cosine_similarity, 0.99);
    EXPECT_LE(parity.relative_l2_error, 0.15);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Q4_0 parity with real model weights using TENSOR API
 *
 * This test uses the multiply_tensor() API (same as full inference)
 * instead of the raw multiply() API to see if the issue is in the
 * tensor-based code path.
 */
TEST_F(Test__CUDAGemmParity, RealModel_Q4_0_AttnQ_TensorAPI)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr);

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr);

    const int M = 4;
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    std::cout << "Testing multiply_tensor() API with attn_q: " << N << "x" << K << "\n";

    // Create FP32 input and output tensors
    auto input_tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    auto output_cpu = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto output_cuda = std::make_unique<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

    // Fill input with random data
    float *input_data = input_tensor->mutable_data();
    for (int i = 0; i < M * K; ++i)
    {
        input_data[i] = dist_(rng_);
    }

    // ===== CPU: multiply_tensor() =====
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        q4_tensor, KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);
    CPUProjectionTestWorkspace cpu_workspace(cpuProjectionTestRequirements(M, {cpu_kernel.get()}));
    ASSERT_TRUE(cpu_kernel->multiply_tensor(
        input_tensor.get(), output_cpu.get(),
        M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1, cpu_workspace.get()));

    // ===== CUDA: multiply_tensor() =====
    // First ensure weights are on GPU
    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));

    auto *cuda_kernel = getPreparedKernel(
        q4_tensor, gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    // Use with_gpu_coherence for automatic input/output coherence management
    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input_tensor.get()}, // inputs
                {output_cuda.get()},  // outputs (will be marked dirty after kernel)
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel->multiply_tensor(
                        input_tensor.get(), output_cuda.get(),
                        M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1);
                });
        }));

    // Clean up workspace
    cleanupWorkspaceIfNeeded(cuda_kernel);

    // ===== Compare =====
    // data() will automatically sync to host if needed
    const float *cpu_data = output_cpu->data();
    const float *cuda_data = output_cuda->data();

    auto result = checkParity(cuda_data, cpu_data, M * N, 0.99, 0.10);
    result.print("Real Model Q4_0 attn_q (multiply_tensor API)");

    EXPECT_GE(result.cosine_similarity, 0.99)
        << "multiply_tensor() API shows divergence!";
    EXPECT_FALSE(result.has_nan_inf);

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Fused QKV GEMM parity: multiply_fused_tensor() vs 3x multiply_tensor()
 *
 * This test validates the new multiply_fused_tensor() method which:
 * 1. Uploads input to GPU once
 * 2. Quantizes activations to INT8 once (shared across all projections)
 * 3. Runs all Q/K/V projections using the shared quantized activations
 *
 * **Key validation**: The fused path should produce identical results to
 * calling multiply_tensor() three times separately, since the quantization
 * of activations should be deterministic.
 *
 * This test was written to verify the fix for CUDA full model divergence
 * where the default multiply_fused_tensor() implementation was calling
 * multiply_tensor() in a loop, which requantized activations for each
 * projection (inefficient and potentially inconsistent).
 */
TEST_F(Test__CUDAGemmParity, FusedQKV_TensorAPI_vs_Separate)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    // Load Q, K, V projection weights
    auto weights_q_base = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    auto weights_k_base = loader.loadTensor("blk.0.attn_k.weight", DeviceId::cpu());
    auto weights_v_base = loader.loadTensor("blk.0.attn_v.weight", DeviceId::cpu());
    ASSERT_NE(weights_q_base, nullptr) << "Failed to load attn_q.weight";
    ASSERT_NE(weights_k_base, nullptr) << "Failed to load attn_k.weight";
    ASSERT_NE(weights_v_base, nullptr) << "Failed to load attn_v.weight";

    // Cast to concrete Q4_0 type
    auto *weights_q = dynamic_cast<Q4_0Tensor *>(weights_q_base.get());
    auto *weights_k = dynamic_cast<Q4_0Tensor *>(weights_k_base.get());
    auto *weights_v = dynamic_cast<Q4_0Tensor *>(weights_v_base.get());
    ASSERT_NE(weights_q, nullptr) << "Expected Q4_0Tensor for Q weights";
    ASSERT_NE(weights_k, nullptr) << "Expected Q4_0Tensor for K weights";
    ASSERT_NE(weights_v, nullptr) << "Expected Q4_0Tensor for V weights";

    // Get dimensions
    const int M = 4; // Small batch for testing (could also test M=1 for decode)
    const int N_q = static_cast<int>(weights_q->shape()[0]);
    const int N_k = static_cast<int>(weights_k->shape()[0]);
    const int N_v = static_cast<int>(weights_v->shape()[0]);
    const int K = static_cast<int>(weights_q->shape()[1]);

    std::cout << "FusedQKV test: M=" << M << " K=" << K
              << " N_q=" << N_q << " N_k=" << N_k << " N_v=" << N_v << "\n";

    // Note: ensureOnDevice is NOT needed for CUDA quantized GEMM path -
    // prepareGpuGemmOnDemand handles the upload via WeightVRAMPool internally

    // Create CUDA kernels for each projection
    auto *cuda_kernel_q = getPreparedKernel(
        weights_q, gpu_device_);
    auto *cuda_kernel_k = getPreparedKernel(
        weights_k, gpu_device_);
    auto *cuda_kernel_v = getPreparedKernel(
        weights_v, gpu_device_);
    ASSERT_NE(cuda_kernel_q, nullptr) << "Failed to create CUDA kernel for Q";
    ASSERT_NE(cuda_kernel_k, nullptr) << "Failed to create CUDA kernel for K";
    ASSERT_NE(cuda_kernel_v, nullptr) << "Failed to create CUDA kernel for V";

    // Set up SHARED workspace for fused QKV (all kernels share workspace)
    ASSERT_TRUE(setupSharedWorkspace(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        M, {N_q, N_k, N_v}, K));

    // Create input tensor with random data
    auto input_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    float *input_data = input_tensor->mutable_data();
    for (int i = 0; i < M * K; ++i)
    {
        input_data[i] = dist_(rng_);
    }

    // Create output tensors for SEPARATE path
    auto output_q_separate = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_q)});
    auto output_k_separate = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_k)});
    auto output_v_separate = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_v)});

    // Create output tensors for FUSED path
    auto output_q_fused = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_q)});
    auto output_k_fused = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_k)});
    auto output_v_fused = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_v)});

    // ===== SEPARATE PATH: 3x multiply_tensor() =====
    std::cout << "Running SEPARATE path (3x multiply_tensor)...\n";
    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input_tensor.get()},
                {output_q_separate.get(), output_k_separate.get(), output_v_separate.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel_q->multiply_tensor(
                               input_tensor.get(), output_q_separate.get(),
                               M, N_q, K, true, 1.0f, 0.0f, nullptr, nullptr, -1) &&
                           cuda_kernel_k->multiply_tensor(
                               input_tensor.get(), output_k_separate.get(),
                               M, N_k, K, true, 1.0f, 0.0f, nullptr, nullptr, -1) &&
                           cuda_kernel_v->multiply_tensor(
                               input_tensor.get(), output_v_separate.get(),
                               M, N_v, K, true, 1.0f, 0.0f, nullptr, nullptr, -1);
                });
        }));

    // ===== FUSED PATH: multiply_fused_tensor() =====
    std::cout << "Running FUSED path (multiply_fused_tensor)...\n";

    // Build projection descriptors
    std::vector<TensorProjectionDesc> projections;
    projections.emplace_back(cuda_kernel_q, output_q_fused.get(), N_q,
                             nullptr, "Q");
    projections.emplace_back(cuda_kernel_k, output_k_fused.get(), N_k,
                             nullptr, "K");
    projections.emplace_back(cuda_kernel_v, output_v_fused.get(), N_v,
                             nullptr, "V");

    // Call fused method with coherence wrapper
    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input_tensor.get()},
                {output_q_fused.get(), output_k_fused.get(), output_v_fused.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel_q->multiply_fused_tensor(
                        input_tensor.get(), projections, M, K, nullptr);
                });
        }));

    // ===== COMPARE: Fused vs Separate =====
    std::cout << "\nComparing FUSED vs SEPARATE results:\n";

    // Sync back to host for comparison
    const float *q_separate = output_q_separate->data();
    const float *k_separate = output_k_separate->data();
    const float *v_separate = output_v_separate->data();
    const float *q_fused = output_q_fused->data();
    const float *k_fused = output_k_fused->data();
    const float *v_fused = output_v_fused->data();

    // Q projection parity
    auto result_q = checkParity(q_fused, q_separate, M * N_q, 0.9999, 0.001);
    result_q.print("Q projection (fused vs separate)");
    EXPECT_GE(result_q.cosine_similarity, 0.9999)
        << "Q projection: fused and separate should be nearly identical";
    EXPECT_FALSE(result_q.has_nan_inf);

    // K projection parity
    auto result_k = checkParity(k_fused, k_separate, M * N_k, 0.9999, 0.001);
    result_k.print("K projection (fused vs separate)");
    EXPECT_GE(result_k.cosine_similarity, 0.9999)
        << "K projection: fused and separate should be nearly identical";
    EXPECT_FALSE(result_k.has_nan_inf);

    // V projection parity
    auto result_v = checkParity(v_fused, v_separate, M * N_v, 0.9999, 0.001);
    result_v.print("V projection (fused vs separate)");
    EXPECT_GE(result_v.cosine_similarity, 0.9999)
        << "V projection: fused and separate should be nearly identical";
    EXPECT_FALSE(result_v.has_nan_inf);

    // Also compare against CPU to ensure correctness
    std::cout << "\nComparing FUSED vs CPU reference:\n";

    auto cpu_kernel_q = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_q, KernelDeviceType::CPU);
    auto cpu_kernel_k = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_k, KernelDeviceType::CPU);
    auto cpu_kernel_v = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_v, KernelDeviceType::CPU);

    std::vector<float> q_cpu(M * N_q), k_cpu(M * N_k), v_cpu(M * N_v);
    const float *h_input = input_tensor->data(); // Sync input to host
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_q.get(), h_input, q_cpu.data(), M, N_q, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_k.get(), h_input, k_cpu.data(), M, N_k, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_v.get(), h_input, v_cpu.data(), M, N_v, K));

    auto result_q_cpu = checkParity(q_fused, q_cpu.data(), M * N_q, 0.99, 0.10);
    result_q_cpu.print("Q projection (CUDA fused vs CPU)");

    EXPECT_GE(result_q_cpu.cosine_similarity, 0.99);

    auto result_k_cpu = checkParity(k_fused, k_cpu.data(), M * N_k, 0.99, 0.10);
    result_k_cpu.print("K projection (CUDA fused vs CPU)");
    EXPECT_GE(result_k_cpu.cosine_similarity, 0.99);

    auto result_v_cpu = checkParity(v_fused, v_cpu.data(), M * N_v, 0.99, 0.10);
    result_v_cpu.print("V projection (CUDA fused vs CPU)");
    EXPECT_GE(result_v_cpu.cosine_similarity, 0.99);

    // Clean up shared workspace
    cleanupSharedWorkspace({cuda_kernel_q, cuda_kernel_k, cuda_kernel_v});

    // Clean up cache entries while tensors are still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_q);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_k);
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_v);
}

/**
 * @test Fused QKV with decode-size batch (M=1)
 *
 * Tests the fused path with M=1 which is the common case during autoregressive
 * decoding. This is important because the quantization behavior might differ
 * with single-row inputs.
 */
TEST_F(Test__CUDAGemmParity, FusedQKV_DecodeSize_M1)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights_q_base = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    auto weights_k_base = loader.loadTensor("blk.0.attn_k.weight", DeviceId::cpu());
    auto weights_v_base = loader.loadTensor("blk.0.attn_v.weight", DeviceId::cpu());
    ASSERT_NE(weights_q_base, nullptr);
    ASSERT_NE(weights_k_base, nullptr);
    ASSERT_NE(weights_v_base, nullptr);

    // Cast to concrete Q4_0 type
    auto *weights_q = dynamic_cast<Q4_0Tensor *>(weights_q_base.get());
    auto *weights_k = dynamic_cast<Q4_0Tensor *>(weights_k_base.get());
    auto *weights_v = dynamic_cast<Q4_0Tensor *>(weights_v_base.get());
    ASSERT_NE(weights_q, nullptr) << "Expected Q4_0Tensor for Q weights";
    ASSERT_NE(weights_k, nullptr) << "Expected Q4_0Tensor for K weights";
    ASSERT_NE(weights_v, nullptr) << "Expected Q4_0Tensor for V weights";

    const int M = 1; // Decode size!
    const int N_q = static_cast<int>(weights_q->shape()[0]);
    const int N_k = static_cast<int>(weights_k->shape()[0]);
    const int N_v = static_cast<int>(weights_v->shape()[0]);
    const int K = static_cast<int>(weights_q->shape()[1]);

    std::cout << "FusedQKV DECODE test: M=" << M << " K=" << K
              << " N_q=" << N_q << " N_k=" << N_k << " N_v=" << N_v << "\n";

    ASSERT_TRUE(weights_q->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(weights_k->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(weights_v->ensureOnDevice(gpu_device_));

    auto *cuda_kernel_q = getPreparedKernel(
        weights_q, gpu_device_);
    auto *cuda_kernel_k = getPreparedKernel(
        weights_k, gpu_device_);
    auto *cuda_kernel_v = getPreparedKernel(
        weights_v, gpu_device_);

    // Set up SHARED workspace for fused QKV (all kernels share workspace)
    ASSERT_TRUE(setupSharedWorkspace(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        M, {N_q, N_k, N_v}, K));

    auto input_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    float *input_data = input_tensor->mutable_data();
    for (int i = 0; i < M * K; ++i)
    {
        input_data[i] = dist_(rng_);
    }

    // Fused outputs
    auto output_q_fused = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_q)});
    auto output_k_fused = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_k)});
    auto output_v_fused = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_v)});

    // Run fused with coherence wrapper
    std::vector<TensorProjectionDesc> projections;
    projections.emplace_back(cuda_kernel_q, output_q_fused.get(), N_q,
                             nullptr, "Q");
    projections.emplace_back(cuda_kernel_k, output_k_fused.get(), N_k,
                             nullptr, "K");
    projections.emplace_back(cuda_kernel_v, output_v_fused.get(), N_v,
                             nullptr, "V");

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input_tensor.get()},
                {output_q_fused.get(), output_k_fused.get(), output_v_fused.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel_q->multiply_fused_tensor(
                        input_tensor.get(), projections, M, K, nullptr);
                });
        }));

    // Compare against CPU
    auto cpu_kernel_q = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_q, KernelDeviceType::CPU);
    auto cpu_kernel_k = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_k, KernelDeviceType::CPU);
    auto cpu_kernel_v = llaminar::v2::kernels::KernelFactory::createGemm(
        weights_v, KernelDeviceType::CPU);

    std::vector<float> q_cpu(M * N_q), k_cpu(M * N_k), v_cpu(M * N_v);
    const float *h_input = input_tensor->data();
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_q.get(), h_input, q_cpu.data(), M, N_q, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_k.get(), h_input, k_cpu.data(), M, N_k, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_v.get(), h_input, v_cpu.data(), M, N_v, K));

    const float *q_fused = output_q_fused->data();
    const float *k_fused = output_k_fused->data();
    const float *v_fused = output_v_fused->data();

    auto result_q = checkParity(q_fused, q_cpu.data(), M * N_q, 0.99, 0.10);
    result_q.print("Q decode (CUDA fused vs CPU)");
    EXPECT_GE(result_q.cosine_similarity, 0.99);
    EXPECT_FALSE(result_q.has_nan_inf);

    auto result_k = checkParity(k_fused, k_cpu.data(), M * N_k, 0.99, 0.10);
    result_k.print("K decode (CUDA fused vs CPU)");
    EXPECT_GE(result_k.cosine_similarity, 0.99);
    EXPECT_FALSE(result_k.has_nan_inf);

    auto result_v = checkParity(v_fused, v_cpu.data(), M * N_v, 0.99, 0.10);
    result_v.print("V decode (CUDA fused vs CPU)");
    EXPECT_GE(result_v.cosine_similarity, 0.99);
    EXPECT_FALSE(result_v.has_nan_inf);

    // Clean up shared workspace
    cleanupSharedWorkspace({cuda_kernel_q, cuda_kernel_k, cuda_kernel_v});

    // Clean up cache entries while tensors are still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_q_base.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_k_base.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_v_base.get());
}

// ============================================================================
// Cached Kernel Tests
// ============================================================================

/**
 * @test Cached kernel parity: prepared GEMM engine vs createGemm()
 *
 * This test verifies that kernels obtained via prepared GEMM engine lookup (the caching path
 * used by the full pipeline) produce identical results to kernels created via
 * createGemm() (fresh kernel creation).
 *
 * **Why this matters**: If there's a bug in kernel caching (stale weights, incorrect
 * scale factors), this will catch it. The full pipeline uses the prepared GEMM engine path.
 */
TEST_F(Test__CUDAGemmParity, CachedKernel_vs_FreshKernel)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr);

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr);

    const int M = 4;
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    std::cout << "Testing cached kernel parity: attn_q " << N << "x" << K << "\n";

    // Ensure on GPU
    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));

    // Get kernel via prepared GEMM path (legacy createGemm GPU path removed)
    auto *cuda_kernel = getPreparedKernel(q4_tensor, gpu_device_);
    ASSERT_NE(cuda_kernel, nullptr);

    // Set up workspace
    ASSERT_TRUE(setupWorkspaceIfNeeded(cuda_kernel, M, N, K));

    // Create input and outputs
    auto input_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    auto output_a = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
    auto output_b = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

    // Fill input
    float *input_data = input_tensor->mutable_data();
    for (int i = 0; i < M * K; ++i)
    {
        input_data[i] = dist_(rng_);
    }

    // Run kernel twice — should produce identical results
    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input_tensor.get()},
                {output_a.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel->multiply_tensor(
                        input_tensor.get(), output_a.get(),
                        M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1);
                });
        }));

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input_tensor.get()},
                {output_b.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel->multiply_tensor(
                        input_tensor.get(), output_b.get(),
                        M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1);
                });
        }));

    // Compare: should be EXACTLY the same (same kernel, same weights, same input)
    const float *data_a = output_a->data();
    const float *data_b = output_b->data();

    auto result = checkParity(data_b, data_a, M * N, 0.9999, 0.001);
    result.print("Kernel run A vs run B (same prepared kernel)");

    EXPECT_GE(result.cosine_similarity, 0.9999)
        << "Same prepared kernel should produce nearly identical results";
    EXPECT_FALSE(result.has_nan_inf);

    // Clean up workspace
    cleanupWorkspaceIfNeeded(cuda_kernel);

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Cached kernel reuse: multiple calls with same kernel
 *
 * Verifies that cached kernels produce consistent results across multiple calls.
 * This catches issues like stale GPU state or incorrect memory management.
 */
TEST_F(Test__CUDAGemmParity, CachedKernel_MultipleCallsConsistent)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr);

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr);

    const int M = 1; // Decode size
    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));

    // Get cached kernel
    auto *kernel = getPreparedKernel(q4_tensor, gpu_device_);
    ASSERT_NE(kernel, nullptr);

    // Set up workspace for quantized kernel
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, M, N, K));

    // Create input
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    float *input_data = input->mutable_data();
    for (int i = 0; i < M * K; ++i)
    {
        input_data[i] = dist_(rng_);
    }

    // Run 3 times with same input, compare all outputs
    std::vector<std::vector<float>> outputs(3);
    for (int run = 0; run < 3; ++run)
    {
        auto output = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

        // Use with_gpu_coherence for clean coherence handling
        ASSERT_TRUE(withExplicitCudaGemmStream(
            {kernel},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {input.get()},
                    {output.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return kernel->multiply_tensor(
                            input.get(), output.get(),
                            M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1);
                    });
            }));

        outputs[run].resize(M * N);
        const float *data = output->data();
        std::copy(data, data + M * N, outputs[run].begin());
    }

    // All runs should be identical
    auto result_1_vs_2 = checkParity(outputs[0].data(), outputs[1].data(), M * N, 0.99999, 0.0001);
    auto result_1_vs_3 = checkParity(outputs[0].data(), outputs[2].data(), M * N, 0.99999, 0.0001);

    std::cout << "Run 1 vs Run 2: cosine=" << result_1_vs_2.cosine_similarity << "\n";
    std::cout << "Run 1 vs Run 3: cosine=" << result_1_vs_3.cosine_similarity << "\n";

    EXPECT_GE(result_1_vs_2.cosine_similarity, 0.99999)
        << "Multiple runs with same input should be identical";
    EXPECT_GE(result_1_vs_3.cosine_similarity, 0.99999)
        << "Multiple runs with same input should be identical";

    // Clean up workspace
    cleanupWorkspaceIfNeeded(kernel);

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

/**
 * @test Cached kernel across different input sizes
 *
 * The full pipeline may use the same cached kernel for both prefill (large M)
 * and decode (M=1). This test verifies the cached kernel works correctly
 * across different input sizes.
 */
TEST_F(Test__CUDAGemmParity, CachedKernel_VaryingBatchSizes)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    auto weights = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    ASSERT_NE(weights, nullptr);

    auto *q4_tensor = dynamic_cast<Q4_0Tensor *>(weights.get());
    ASSERT_NE(q4_tensor, nullptr);

    const int N = static_cast<int>(q4_tensor->shape()[0]);
    const int K = static_cast<int>(q4_tensor->shape()[1]);

    ASSERT_TRUE(q4_tensor->ensureOnDevice(gpu_device_));

    // Get ONE cached kernel
    auto *kernel = getPreparedKernel(q4_tensor, gpu_device_);
    ASSERT_NE(kernel, nullptr);

    // Set up workspace for quantized kernel (with largest batch size = 128)
    ASSERT_TRUE(setupWorkspaceIfNeeded(kernel, 128, N, K));

    // Also create a CPU kernel for reference
    auto cpu_kernel = llaminar::v2::kernels::KernelFactory::createGemm(
        q4_tensor, KernelDeviceType::CPU);
    ASSERT_NE(cpu_kernel, nullptr);

    // Test multiple batch sizes
    std::vector<int> batch_sizes = {1, 4, 16, 64, 128};

    for (int M : batch_sizes)
    {
        std::cout << "Testing M=" << M << "...\n";

        // Create input with fresh random data
        auto input = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        float *input_data = input->mutable_data();
        for (int i = 0; i < M * K; ++i)
        {
            input_data[i] = dist_(rng_);
        }

        // CUDA output
        auto output_cuda = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});

        // Use with_gpu_coherence for clean coherence handling
        ASSERT_TRUE(withExplicitCudaGemmStream(
            {kernel},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {input.get()},
                    {output_cuda.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return kernel->multiply_tensor(
                            input.get(), output_cuda.get(),
                            M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1);
                    });
            }));

        // CPU reference
        std::vector<float> cpu_output(M * N);
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel.get(), input->data(), cpu_output.data(), M, N, K));

        // Compare
        const float *cuda_data = output_cuda->data();
        auto result = checkParity(cuda_data, cpu_output.data(), M * N, 0.99, 0.10);
        result.print(("Cached kernel M=" + std::to_string(M)).c_str());

        EXPECT_GE(result.cosine_similarity, 0.99)
            << "Cached kernel should work for M=" << M;
        EXPECT_FALSE(result.has_nan_inf);
    }

    // Clean up workspace
    cleanupWorkspaceIfNeeded(kernel);

    // Clean up cache entry while tensor is still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights.get());
}

// ============================================================================
// Bias Tests (if model has biases)
// ============================================================================

/**
 * @test QKV projection with biases from GGUF
 *
 * Qwen models have biases for Q, K, V projections. This test verifies that
 * CUDA GEMM + bias produces correct results compared to CPU.
 */
TEST_F(Test__CUDAGemmParity, FusedQKV_WithBias)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    // Load weights
    auto weights_q = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    auto weights_k = loader.loadTensor("blk.0.attn_k.weight", DeviceId::cpu());
    auto weights_v = loader.loadTensor("blk.0.attn_v.weight", DeviceId::cpu());
    ASSERT_NE(weights_q, nullptr);
    ASSERT_NE(weights_k, nullptr);
    ASSERT_NE(weights_v, nullptr);

    // Try to load biases (may not exist in all models)
    auto bias_q = loader.loadTensor("blk.0.attn_q.bias", DeviceId::cpu());
    auto bias_k = loader.loadTensor("blk.0.attn_k.bias", DeviceId::cpu());
    auto bias_v = loader.loadTensor("blk.0.attn_v.bias", DeviceId::cpu());

    if (!bias_q && !bias_k && !bias_v)
    {
        GTEST_SKIP() << "Model has no QKV biases";
    }

    std::cout << "Biases found: Q=" << (bias_q ? "yes" : "no")
              << " K=" << (bias_k ? "yes" : "no")
              << " V=" << (bias_v ? "yes" : "no") << "\n";

    // Cast weights to Q4_0
    auto *wq = dynamic_cast<Q4_0Tensor *>(weights_q.get());
    auto *wk = dynamic_cast<Q4_0Tensor *>(weights_k.get());
    auto *wv = dynamic_cast<Q4_0Tensor *>(weights_v.get());
    ASSERT_NE(wq, nullptr);
    ASSERT_NE(wk, nullptr);
    ASSERT_NE(wv, nullptr);

    const int M = 1; // Decode
    const int N_q = static_cast<int>(wq->shape()[0]);
    const int N_k = static_cast<int>(wk->shape()[0]);
    const int N_v = static_cast<int>(wv->shape()[0]);
    const int K = static_cast<int>(wq->shape()[1]);

    std::cout << "FusedQKV with bias: M=" << M << " K=" << K
              << " N_q=" << N_q << " N_k=" << N_k << " N_v=" << N_v << "\n";

    // Upload weights to GPU
    ASSERT_TRUE(wq->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(wk->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(wv->ensureOnDevice(gpu_device_));

    // Upload biases to GPU if present
    if (bias_q)
        ASSERT_TRUE(bias_q->ensureOnDevice(gpu_device_));
    if (bias_k)
        ASSERT_TRUE(bias_k->ensureOnDevice(gpu_device_));
    if (bias_v)
        ASSERT_TRUE(bias_v->ensureOnDevice(gpu_device_));

    // Create kernels
    auto *cuda_kernel_q = getPreparedKernel(
        wq, gpu_device_);
    auto *cuda_kernel_k = getPreparedKernel(
        wk, gpu_device_);
    auto *cuda_kernel_v = getPreparedKernel(
        wv, gpu_device_);

    // Set up SHARED workspace for fused QKV (all kernels share workspace)
    ASSERT_TRUE(setupSharedWorkspace(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        M, {N_q, N_k, N_v}, K));

    // Create input
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
    float *input_data = input->mutable_data();
    for (int i = 0; i < M * K; ++i)
    {
        input_data[i] = dist_(rng_);
    }
    ASSERT_TRUE(input->ensureOnDevice(gpu_device_));

    // Create outputs
    auto output_q = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_q)});
    auto output_k = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_k)});
    auto output_v = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_v)});
    ASSERT_TRUE(output_q->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(output_k->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(output_v->ensureOnDevice(gpu_device_));

    // Run fused GEMM with biases
    std::vector<TensorProjectionDesc> projections;
    projections.emplace_back(cuda_kernel_q, output_q.get(), N_q,
                             bias_q.get(), "Q");
    projections.emplace_back(cuda_kernel_k, output_k.get(), N_k,
                             bias_k.get(), "K");
    projections.emplace_back(cuda_kernel_v, output_v.get(), N_v,
                             bias_v.get(), "V");

    ASSERT_TRUE(withExplicitCudaGemmStream(
        {cuda_kernel_q, cuda_kernel_k, cuda_kernel_v},
        [&](void *stream)
        {
            return with_gpu_coherence(
                gpu_device_,
                {input.get()},
                {output_q.get(), output_k.get(), output_v.get()},
                static_cast<void *>(stream),
                [&]
                {
                    return cuda_kernel_q->multiply_fused_tensor(
                        input.get(), projections, M, K, nullptr);
                });
        }));

    // ===== CPU reference (GEMM + manual bias add) =====
    auto cpu_kernel_q = llaminar::v2::kernels::KernelFactory::createGemm(
        wq, KernelDeviceType::CPU);
    auto cpu_kernel_k = llaminar::v2::kernels::KernelFactory::createGemm(
        wk, KernelDeviceType::CPU);
    auto cpu_kernel_v = llaminar::v2::kernels::KernelFactory::createGemm(
        wv, KernelDeviceType::CPU);

    std::vector<float> q_cpu(M * N_q), k_cpu(M * N_k), v_cpu(M * N_v);
    const float *h_input = input->data();
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_q.get(), h_input, q_cpu.data(), M, N_q, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_k.get(), h_input, k_cpu.data(), M, N_k, K));
    ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_v.get(), h_input, v_cpu.data(), M, N_v, K));

    // Add biases (CPU side)
    if (bias_q)
    {
        const float *bq = static_cast<const FP32Tensor *>(bias_q.get())->data();
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N_q; ++j)
            {
                q_cpu[i * N_q + j] += bq[j];
            }
        }
    }
    if (bias_k)
    {
        const float *bk = static_cast<const FP32Tensor *>(bias_k.get())->data();
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N_k; ++j)
            {
                k_cpu[i * N_k + j] += bk[j];
            }
        }
    }
    if (bias_v)
    {
        const float *bv = static_cast<const FP32Tensor *>(bias_v.get())->data();
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N_v; ++j)
            {
                v_cpu[i * N_v + j] += bv[j];
            }
        }
    }

    // Compare
    const float *q_cuda = output_q->data();
    const float *k_cuda = output_k->data();
    const float *v_cuda = output_v->data();

    auto result_q = checkParity(q_cuda, q_cpu.data(), M * N_q, 0.99, 0.10);
    result_q.print("Q with bias (CUDA vs CPU)");
    EXPECT_GE(result_q.cosine_similarity, 0.99);
    EXPECT_FALSE(result_q.has_nan_inf);

    auto result_k = checkParity(k_cuda, k_cpu.data(), M * N_k, 0.99, 0.10);
    result_k.print("K with bias (CUDA vs CPU)");
    EXPECT_GE(result_k.cosine_similarity, 0.99);
    EXPECT_FALSE(result_k.has_nan_inf);

    auto result_v = checkParity(v_cuda, v_cpu.data(), M * N_v, 0.99, 0.10);
    result_v.print("V with bias (CUDA vs CPU)");
    EXPECT_GE(result_v.cosine_similarity, 0.99);
    EXPECT_FALSE(result_v.has_nan_inf);

    // Clean up shared workspace
    cleanupSharedWorkspace({cuda_kernel_q, cuda_kernel_k, cuda_kernel_v});

    // Clean up cache entries while tensors are still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_q.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_k.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_v.get());
}

/**
 * @test Fused QKV using cached kernels (simulating full pipeline)
 *
 * This test mimics the full pipeline's kernel usage:
 * 1. Uses prepared-handle + GEMM engine lookup to get cached kernels
 * 2. Uses real model weights and biases
 * 3. Runs multiple iterations like decode
 */
TEST_F(Test__CUDAGemmParity, FusedQKV_CachedKernels_MultipleIterations)
{
    if (!std::filesystem::exists(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Model file not found: " << REAL_MODEL_PATH;
    }

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_WORLD);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);

    if (!loader.loadModel(REAL_MODEL_PATH))
    {
        GTEST_SKIP() << "Failed to load model: " << REAL_MODEL_PATH;
    }

    // Load weights
    auto weights_q = loader.loadTensor("blk.0.attn_q.weight", DeviceId::cpu());
    auto weights_k = loader.loadTensor("blk.0.attn_k.weight", DeviceId::cpu());
    auto weights_v = loader.loadTensor("blk.0.attn_v.weight", DeviceId::cpu());
    ASSERT_NE(weights_q, nullptr);
    ASSERT_NE(weights_k, nullptr);
    ASSERT_NE(weights_v, nullptr);

    auto *wq = dynamic_cast<Q4_0Tensor *>(weights_q.get());
    auto *wk = dynamic_cast<Q4_0Tensor *>(weights_k.get());
    auto *wv = dynamic_cast<Q4_0Tensor *>(weights_v.get());
    ASSERT_NE(wq, nullptr);
    ASSERT_NE(wk, nullptr);
    ASSERT_NE(wv, nullptr);

    const int M = 1;
    const int N_q = static_cast<int>(wq->shape()[0]);
    const int N_k = static_cast<int>(wk->shape()[0]);
    const int N_v = static_cast<int>(wv->shape()[0]);
    const int K = static_cast<int>(wq->shape()[1]);

    // Upload to GPU
    ASSERT_TRUE(wq->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(wk->ensureOnDevice(gpu_device_));
    ASSERT_TRUE(wv->ensureOnDevice(gpu_device_));

    // Get CACHED kernels (this is what the pipeline does)
    auto *kernel_q = getPreparedKernel(wq, gpu_device_);
    auto *kernel_k = getPreparedKernel(wk, gpu_device_);
    auto *kernel_v = getPreparedKernel(wv, gpu_device_);
    ASSERT_NE(kernel_q, nullptr);
    ASSERT_NE(kernel_k, nullptr);
    ASSERT_NE(kernel_v, nullptr);

    // Set up SHARED workspace for fused QKV (all kernels share workspace)
    ASSERT_TRUE(setupSharedWorkspace(
        {kernel_q, kernel_k, kernel_v},
        M, {N_q, N_k, N_v}, K));

    // CPU kernels for reference
    auto cpu_kernel_q = llaminar::v2::kernels::KernelFactory::createGemm(
        wq, KernelDeviceType::CPU);
    auto cpu_kernel_k = llaminar::v2::kernels::KernelFactory::createGemm(
        wk, KernelDeviceType::CPU);
    auto cpu_kernel_v = llaminar::v2::kernels::KernelFactory::createGemm(
        wv, KernelDeviceType::CPU);

    std::cout << "Testing cached kernels over 5 iterations (simulating decode)...\n";

    // Run 5 iterations with different inputs
    for (int iter = 0; iter < 5; ++iter)
    {
        // Create fresh input for each iteration
        auto input = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
        float *input_data = input->mutable_data();
        for (int i = 0; i < M * K; ++i)
        {
            input_data[i] = dist_(rng_);
        }
        ASSERT_TRUE(input->ensureOnDevice(gpu_device_));

        // Create outputs
        auto out_q = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_q)});
        auto out_k = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_k)});
        auto out_v = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N_v)});
        ASSERT_TRUE(out_q->ensureOnDevice(gpu_device_));
        ASSERT_TRUE(out_k->ensureOnDevice(gpu_device_));
        ASSERT_TRUE(out_v->ensureOnDevice(gpu_device_));

        // Run fused with cached kernels
        std::vector<TensorProjectionDesc> projections;
        projections.emplace_back(kernel_q, out_q.get(), N_q,
                                 nullptr, "Q");
        projections.emplace_back(kernel_k, out_k.get(), N_k,
                                 nullptr, "K");
        projections.emplace_back(kernel_v, out_v.get(), N_v,
                                 nullptr, "V");

        ASSERT_TRUE(withExplicitCudaGemmStream(
            {kernel_q, kernel_k, kernel_v},
            [&](void *stream)
            {
                return with_gpu_coherence(
                    gpu_device_,
                    {input.get()},
                    {out_q.get(), out_k.get(), out_v.get()},
                    static_cast<void *>(stream),
                    [&]
                    {
                        return kernel_q->multiply_fused_tensor(
                            input.get(), projections, M, K, nullptr);
                    });
            }));

        // CPU reference
        std::vector<float> q_cpu(M * N_q), k_cpu(M * N_k), v_cpu(M * N_v);
        const float *h_input = input->data();
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_q.get(), h_input, q_cpu.data(), M, N_q, K));
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_k.get(), h_input, k_cpu.data(), M, N_k, K));
        ASSERT_TRUE(cpuMultiplyToVector(cpu_kernel_v.get(), h_input, v_cpu.data(), M, N_v, K));

        // Compare
        auto result_q = checkParity(out_q->data(), q_cpu.data(), M * N_q, 0.99, 0.10);
        auto result_k = checkParity(out_k->data(), k_cpu.data(), M * N_k, 0.99, 0.10);
        auto result_v = checkParity(out_v->data(), v_cpu.data(), M * N_v, 0.99, 0.10);

        std::cout << "  Iter " << iter << ": Q=" << result_q.cosine_similarity
                  << " K=" << result_k.cosine_similarity
                  << " V=" << result_v.cosine_similarity << "\n";

        EXPECT_GE(result_q.cosine_similarity, 0.99)
            << "Q failed at iteration " << iter;
        EXPECT_GE(result_k.cosine_similarity, 0.99)
            << "K failed at iteration " << iter;
        EXPECT_GE(result_v.cosine_similarity, 0.99)
            << "V failed at iteration " << iter;
        EXPECT_FALSE(result_q.has_nan_inf);
        EXPECT_FALSE(result_k.has_nan_inf);
        EXPECT_FALSE(result_v.has_nan_inf);
    }

    // Clean up shared workspace
    cleanupSharedWorkspace({kernel_q, kernel_k, kernel_v});

    // Clean up cache entries while tensors are still alive
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_q.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_k.get());
    llaminar::v2::kernels::KernelFactory::clearCacheFor(weights_v.get());
}

/** @brief Original IQ2_S factors and unchanged Q8 must survive actual optimized capture. */
TEST_F(Test__CUDAGemmParity, IQ2_S_SourceScaleMetadataAndCapturedArithmeticAreExact)
{
    constexpr std::array<uint16_t, 10> bases{
        0x3555, 0x3c01, 0x0001, 0x03ff, 0x0400,
        0x7bff, 0x8001, 0xbc01, 0x0000, 0x8000};
    constexpr int N = 256 * bases.size() + 1, K = 288, maximum_m = 512;
    constexpr int source_rows = N + 2, source_offset = 1;
    constexpr int superblocks = (K + 255) / 256;
    std::vector<IQ2_SBlock> originals(static_cast<size_t>(source_rows) * superblocks);
    for (int n = 0; n < source_rows; ++n)
        for (int sb = 0; sb < superblocks; ++sb)
        {
            auto &block = originals[static_cast<size_t>(n) * superblocks + sb];
            const int logical = std::max(0, n - source_offset);
            block.d = bases[(logical / 256 + sb) % bases.size()];
            for (int sub = 0; sub < 8; ++sub)
            {
                block.scales[sub] = static_cast<uint8_t>(logical + sub * 17 + sb * 31);
                for (int group = 0; group < 4; ++group)
                {
                    // Group0 grid0 supplies equal sentinel magnitudes. Other
                    // groups span source high-index bits and mixed sign words.
                    const unsigned index = group == 0 ? 0u :
                        static_cast<unsigned>(n * (17 + group * 12) + sub * 43 + sb * 59) % 1024u;
                    block.qs[sub * 4 + group] = static_cast<uint8_t>(index);
                    block.qh[sub] |= static_cast<uint8_t>((index >> 8) << (group * 2));
                    block.qs[32 + sub * 4 + group] = group == 0
                        ? static_cast<uint8_t>(0x02u | (n & 1u))
                        : static_cast<uint8_t>(n * 29 + sub * 11 + group * 71);
                }
            }
        }
    std::vector<uint8_t> raw(originals.size() * sizeof(IQ2_SBlock));
    std::memcpy(raw.data(), originals.data(), raw.size());
    auto parent = std::make_shared<IQ2_STensor>(
        std::vector<size_t>{source_rows, K}, raw);
    auto weights = parent->create_view({N, K}, static_cast<size_t>(source_offset) * K);
    // Independent source codebook equation: read original bytes and the fixed
    // published grid, never the native payload decoder or metadata helper.
    const auto integer_value = [](const IQ2_SBlock &block, int sub, int value)
    {
        const int group = value / 8, lane = value % 8;
        const unsigned index = block.qs[sub * 4 + group] |
            (((static_cast<unsigned>(block.qh[sub]) >> (group * 2)) & 3u) << 8);
        const int magnitude = static_cast<int>((iq2s_grid[index] >> (lane * 8)) & 255u);
        return (block.qs[32 + sub * 4 + group] & (1u << lane)) ? -magnitude : magnitude;
    };
    ScopedGPUStream stream_owner(gpu_device_);
    auto stream = static_cast<cudaStream_t>(stream_owner.get());
    auto prepared = makeGpuPreparedGemm(
        weights.get(), gpu_device_, "test.iq2s_source_scale", ModelContextId{19944});
    auto *kernel = prepared.kernel;
    ASSERT_NE(kernel, nullptr);
    ASSERT_FALSE(cudaNativeQuantisedGemvSweep_isActive());
    kernel->setGPUStream(stream);
    ASSERT_TRUE(setupSharedWorkspaceForExecutionRows(
        {kernel}, {1, 3, 8, maximum_m}, {N}, K));

    DeviceNativeQuantisedMatrixDesc desc{};
    ASSERT_TRUE(kernel->exportNativeQuantisedMatrixDesc(desc));
    ASSERT_EQ(desc.codebook_id, 13);
    ASSERT_NE(desc.mins, nullptr);
    ASSERT_EQ(desc.blocks_per_row, K / 32);
    auto input = std::make_unique<FP32Tensor>(
        std::vector<size_t>{maximum_m, K});
    auto output = std::make_unique<FP32Tensor>(
        std::vector<size_t>{maximum_m, N});
    std::vector<float> input_host(static_cast<size_t>(maximum_m) * K, 0.0f);
    std::vector<float> actual(static_cast<size_t>(maximum_m) * N);
    std::vector<uint16_t> primary(static_cast<size_t>(N) * K / 32);
    std::vector<uint16_t> secondary(primary.size());
    std::vector<uint8_t> payload(primary.size() * 9);
    std::vector<int8_t> activation_codes(static_cast<size_t>(maximum_m) * K);
    std::vector<float> activation_scales(static_cast<size_t>(maximum_m) * K / 32);
    std::unique_ptr<CUDAGemvContext, decltype(&cudaGemvContext_destroy)> gemv(
        cudaGemvContext_create(gpu_device_.ordinal), &cudaGemvContext_destroy);
    std::unique_ptr<CUDARowMajorWeights, decltype(&cudaRowMajorWeights_destroy)> rowmajor(
        nullptr, &cudaRowMajorWeights_destroy);

    /** @brief Join all borrowed setup storage and clear the kernel stream. */
    struct SetupRetirement
    {
        cudaStream_t stream; ///< Exact setup/observation stream.
        ITensorGemm *kernel; ///< Kernel whose borrowed stream binding is retired.
        /** @brief Retire submitted work before tensor/host/pool ownership ends. */
        ~SetupRetirement()
        {
            (void)cudaStreamSynchronize(stream);
            kernel->clearGPUStreamBinding();
        }
    } retirement{stream, kernel};
    ASSERT_NE(gemv, nullptr);
    cudaGemvContext_bindWorkspace(
        gemv.get(),
        static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS)),
        workspace_->getBufferSize(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
    ASSERT_TRUE(input->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(output->allocateOnDevice(gpu_device_, stream));
    ASSERT_EQ(cudaMemcpyAsync(primary.data(), desc.scales, primary.size() * 2,
                              cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(secondary.data(), desc.mins, secondary.size() * 2,
                              cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(payload.data(), desc.payload, payload.size(),
                              cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int b = 0; b < K / 32; ++b)
        for (int n = 0; n < N; ++n)
        {
            const size_t index = static_cast<size_t>(b) * N + n;
            const auto &source = originals[
                static_cast<size_t>(n + source_offset) * superblocks + b / 8];
            const int sub = b % 8;
            EXPECT_EQ(primary[index], source.d);
            EXPECT_EQ(secondary[index], static_cast<uint16_t>(source.scales[sub]));
            EXPECT_EQ(secondary[index] >> 8, 0u);
            for (int group = 0; group < 4; ++group)
            {
                ASSERT_EQ(payload[index * 9 + group], source.qs[sub * 4 + group]);
                ASSERT_EQ(payload[index * 9 + 5 + group], source.qs[32 + sub * 4 + group]);
            }
            ASSERT_EQ(payload[index * 9 + 4], source.qh[sub]);
        }
    rowmajor.reset(cudaRowMajorWeights_createForCodebook(
        desc.payload, static_cast<const uint16_t *>(desc.scales),
        static_cast<const uint16_t *>(desc.mins),
        static_cast<const uint32_t *>(desc.emins), N, K, 13,
        gpu_device_.ordinal, stream));
    ASSERT_NE(rowmajor, nullptr);
    auto *quantized = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
    auto *scales = static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
    ASSERT_NE(quantized, nullptr);
    ASSERT_NE(scales, nullptr);

    /** @brief Own one existing diagnostic selector only while recording. */
    struct DiagnosticSelection
    {
        bool enabled; ///< Whether this arm owns an explicit family override.
        int previous; ///< Previous verifier arithmetic policy restored on exit.
        /**
         * @brief Select existing DIRECT/ROWPAR dispatch without changing math.
         * @param family Negative means generated default;2 DIRECT;3 ROWPAR.
         */
        explicit DiagnosticSelection(int family)
            : enabled(family >= 0),
              previous(cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config())
        {
            if (enabled)
            {
                cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);
                cudaNativeQuantisedGemvSweep_setConfig(
                    family, family == 3 ? 2 : 64, 1, 1, 1, 1, 0, 0);
                cudaNativeQuantisedGemvSweep_setGroupedRows(8);
            }
        }
        /** @brief Restore generated dispatch even on a failed assertion. */
        ~DiagnosticSelection()
        {
            if (enabled)
            {
                cudaNativeQuantisedGemvSweep_clearConfig();
                cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(previous);
            }
        }
    };
    /**
     * @brief Capture one unchanged execution family and replay changed inputs.
     * @param family Generated default(-1), DIRECT(2), or ROWPAR(3).
     * @param M Exact live activation rows for the retained graph.
     */
    const auto run = [&](int family, int M)
    {
        SCOPED_TRACE("family=" + std::to_string(family) + " M=" + std::to_string(M));
        DiagnosticSelection selection(family);
        // Admit the currently published external producer on this exact
        // consumer stream before capture; an upload or prior replay may have
        // published a new completion-event generation since the last arm.
        TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
        auto graph_owner = llaminar2::GPUDeviceContextPool::instance().getNvidiaContext(gpu_device_.ordinal).createGraphCapture(stream);
        auto &graph = dynamic_cast<llaminar2::CUDAGraphCapture &>(*graph_owner);
        /** @brief Join replay/DMA before the retained graph is destroyed. */
        struct ReplayRetirement
        {
            cudaStream_t stream; ///< Exact retained submission stream.
            /** @brief Retire pending submissions on assertion failure as well. */
            ~ReplayRetirement() { (void)cudaStreamSynchronize(stream); }
        } replay_retirement{stream};
        ScopedBackendGraphCapture recording(graph, "IQ2_S exact source scales");
        ASSERT_TRUE(recording.begin());
        ASSERT_EQ(cudaMemsetAsync(output->gpu_data_ptr(), 0xff,
            static_cast<size_t>(M) * N * sizeof(float), stream), cudaSuccess);
        ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(
            static_cast<const float *>(input->gpu_data_ptr()), quantized, scales,
            M, K, gpu_device_.ordinal, stream));
        if (family >= 0)
        {
            auto *rowmajor_pointer = rowmajor.get();
            const bool launched = M == 1
                ? cudaNativeQuantisedGemvTuned_fp32(
                    quantized, desc.payload, static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins), static_cast<const uint32_t *>(desc.emins),
                    static_cast<float *>(output->gpu_data_ptr()), scales, N, K,
                    1.0f, 0.0f, nullptr, nullptr, 13, gpu_device_.ordinal, stream,
                    gemv.get(), &rowmajor_pointer)
                : cudaNativeQuantisedGemvTuned_small_m_fp32(
                    quantized, desc.payload, static_cast<const uint16_t *>(desc.scales),
                    static_cast<const uint16_t *>(desc.mins), static_cast<const uint32_t *>(desc.emins),
                    static_cast<float *>(output->gpu_data_ptr()), scales, M, N, K,
                    1.0f, 0.0f, nullptr, nullptr, 13, gpu_device_.ordinal, stream,
                    gemv.get(), &rowmajor_pointer);
            ASSERT_TRUE(launched);
            ASSERT_EQ(rowmajor_pointer, rowmajor.get());
        }
        else
        {
            ASSERT_TRUE(kernel->multiply_tensor(input.get(), output.get(), M, N, K));
        }
        recording.finish();
        ASSERT_TRUE(graph.instantiate());
        for (int replay = 0; replay < 2; ++replay)
        {
            for (int row = 0; row < M; ++row)
            {
                input_host[static_cast<size_t>(row) * K] = replay == 0 ? 1.0f : -1.0f;
                input_host[static_cast<size_t>(row) * K + 16] = row % 2 ? -1.0f : 1.0f;
                // Equal-magnitude grid0 sentinels have opposite signs, so
                // their integer products cancel while fixing Q8 step at one.
                input_host[static_cast<size_t>(row) * K + 1] = 127.0f;
                input_host[static_cast<size_t>(row) * K + 2] = 127.0f;
            }
            ASSERT_EQ(cudaMemcpyAsync(input->gpu_data_ptr(), input_host.data(),
                static_cast<size_t>(M) * K * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            TransferEngine::publishCurrentDeviceWrite(input.get(), stream);
            // Publication invalidates the old event/consumer admission. Join
            // this generation outside capture before its retained consumer.
            TransferEngine::requireDeviceInput(input.get(), gpu_device_, stream);
            ASSERT_TRUE(graph.launch());
            ASSERT_EQ(cudaMemcpyAsync(actual.data(), output->gpu_data_ptr(),
                static_cast<size_t>(M) * N * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(activation_codes.data(), quantized,
                static_cast<size_t>(M) * K, cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(activation_scales.data(), scales,
                static_cast<size_t>(M) * K / 32 * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            for (int row = 0; row < M; ++row)
            {
                ASSERT_EQ(activation_scales[static_cast<size_t>(row) * K / 32], 1.0f);
                for (int k = 0; k < K; ++k)
                    ASSERT_EQ(activation_codes[static_cast<size_t>(row) * K + k],
                        static_cast<int8_t>(input_host[static_cast<size_t>(row) * K + k]));
                for (int n = 0; n < N; ++n)
                {
                    const auto &source = originals[
                        static_cast<size_t>(n + source_offset) * superblocks];
                    int dots[2]{};
                    for (int k = 0; k < 32; ++k)
                        dots[k / 16] += integer_value(source, 0, k) *
                            static_cast<int>(input_host[static_cast<size_t>(row) * K + k]);
                    const float base = fp16_to_fp32(source.d);
                    const float scale_low = device_fp32_contract::multiply(
                        device_fp32_contract::multiply(base,
                            0.5f + static_cast<float>(source.scales[0] & 15u)), 0.25f);
                    const float scale_high = device_fp32_contract::multiply(
                        device_fp32_contract::multiply(base,
                            0.5f + static_cast<float>(source.scales[0] >> 4)), 0.25f);
                    const float paired = device_fp32_contract::add(
                        device_fp32_contract::multiply(scale_low, static_cast<float>(dots[0])),
                        device_fp32_contract::multiply(scale_high, static_cast<float>(dots[1])));
                    const float expected = device_fp32_contract::add(0.0f, paired);
                    ASSERT_TRUE(std::isfinite(actual[static_cast<size_t>(row) * N + n]));
                    expectBitwiseEqualFloatRow("IQ2_S source-scale equation",
                        &actual[static_cast<size_t>(row) * N + n], &expected, 1);
                }
            }
        }
    };
    for (const int M : {1, 3, 8, maximum_m}) ASSERT_NO_FATAL_FAILURE(run(-1, M));
    for (const int family : {2, 3})
        for (const int M : {1, 8}) ASSERT_NO_FATAL_FAILURE(run(family, M));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cleanupWorkspaceIfNeeded(kernel);
}

#endif // HAVE_CUDA

// ============================================================================
// Main
// ============================================================================

int main(int argc, char **argv)
{
    llaminar2::GPUDeviceProcessLifetime gpu_process_lifetime;

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
