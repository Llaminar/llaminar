/**
 * @file CUDAQuantisedGemmKernel.cpp
 * @note Const prepared-descriptor inspection observes only existing resident
 * metadata. Active export retains the original preparation contract and reuses
 * that projection; declaration must never materialize GPU weights implicitly.
 * @brief ITensorGemm adapter implementation for CUTLASS INT8 quantized GEMM
 *
 * This is the C++ adapter that wraps the CUTLASS INT8 GEMM kernel. It implements
 * the full ITensorGemm interface and can be compiled with the regular C++ compiler
 * (not nvcc), avoiding MPI/TensorKernels.h compilation issues.
 *
 * **Design**:
 * 1. Implements ITensorGemm (includes IMPIContext, TensorBase, etc.)
 * 2. Delegates CUDA work to CUDAQuantisedGemmKernel_Impl (in .cu file)
 * 3. Handles tensor type introspection in multiply_tensor()
 * 4. Manages lazy weight conversion to INT8 + scales
 *
 * Concurrent stream/event resources belong to the exact worker context. A
 * typed host lease spans complete eager fork/join submission or the entire
 * native capture, and retained context ownership prevents lookup/retirement
 * races. No per-kernel/global ordinal resource pool owns these native handles.
 *
 * Concurrent projections borrow disjoint aligned slices of the admitted
 * workspace envelope. A merged graph-family capacity need not be divisible by
 * a particular stage's fan-out, so slice offsets are computed in element
 * alignment units, never by truncating an arbitrary byte division.
 *
 * **Weight Conversion Pipeline**:
 * 1. Dequantize original quantized weights to FP32
 * 2. Per-column symmetric quantization to INT8
 * 3. Store INT8 weights in ColumnMajor layout (CUTLASS requirement)
 * 4. Store per-column scales for output rescaling
 *
 * @author David Sanftenberg
 * @date January 2026
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 * HC two-term input publication retains the original activated FP32 value,
 * backend nonlinear arithmetic and prepared projection/workspace authority.
 *
 * Projection work admission is copied independently of arithmetic dispatch.
 * Borrowed original request intervals guard native operand/partial/output
 * accesses; physical matrix strides and each row's reduction order stay fixed.
 */

#include "kernels/cpu/gemm/CPUNativeQuantisedEncoding.h"
#include "kernels/common/HCDownOutputPublication.h"
#include "kernels/common/ProjectionWorkLaunch.h"
#include "kernels/common/PublishedActivationQ8.h"
#include "CUDAQuantisedActivationProducers.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "CUDAQuantisedGemmKernel.h"
#include "kernels/cuda/gemm/CUDALMHeadShadowScreen.h"
#include "kernels/common/HCDownProjectionInput.h"
#include "kernels/common/HCBranchNormSingleQ8Publication.h"
#include "kernels/common/GPUQ8ResidualNative.h"
#include "backends/BackendManager.h"
#include "CUDAQuantisedGemmWorkspaceContract.h"
#include "kernels/cuda/gemm/CUDAGroupedVerifierLaunch.h"
#include "CUDADeviceWorkspace.h"
#include "backends/ComputeBackend.h" // DeviceManager
#include "backends/BackendManager.h"
#include "backends/DeviceId.h"       // DeviceId
#include "backends/GPUDeviceContextPool.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "tensors/Tensors.h"         // Q8_1Tensor, FP32Tensor, etc.
#include "tensors/TensorSlice.h"     // TensorSlice - for unwrapping sliced biases
#include "tensors/BlockStructures.h" // Q8_1Block
#include "tensors/KernelSnapshotInfo.h"
#include "tensors/NativeQuantisedScalePlane.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "kernels/common/NativeQuantisedPrimaryPlaneUpload.h"
#include "transfer/TransferEngine.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/AlignedWorkspaceSlices.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "loaders/gpu_pipeline/RepackFormat.h"
#include "utils/Logger.h"
#include "utils/CUDAKernelProfiler.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "utils/PrefillGraphBucketDefaults.h"

#include <cuda_runtime.h>
#include <optional>

#include <stdexcept>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace llaminar2
{
    namespace cuda
    {

        // =====================================================================
        // Forward declarations for CUDA implementation (defined in .cu file)
        // =====================================================================

        // These functions are implemented in CUDAQuantisedGemmKernel_CUTLASS.cu
        extern "C"
        {
            // Quantize FP32 activations to INT8 with per-block-of-32 scales

            // Free device memory
            void cudaQuantGemm_freeDevice(void *d_ptr, int cuda_device_id);

            // Fused SwiGLU + blockwise quantization (from CUDAFusedOpsKernels.cu)

            // Concurrent prefill stream/event helpers (from CUDAQuantisedGemmKernel_CUTLASS.cu)
            bool cudaQuantGemm_recordEvent(void *event, void *stream);
            bool cudaQuantGemm_streamWaitEvent(void *stream, void *event);

            // Upload raw bytes from host to device (nvcc-compiled for CUDA runtime consistency)
            bool cudaQuantGemm_uploadRawBytes(const void *h_src, void **d_dst, size_t bytes, int cuda_device_id);
            // Primary-plane setup upload with exact live extents (0 = uploaded).
            int cudaQuantGemm_uploadPrimaryPlane(uint8_t physical_codebook, size_t blocks_per_chunk, size_t chunks,
                                                 const void *h_src, size_t host_bytes, void **d_dst, int cuda_device_id);

            // Memory movement helpers for prepared tensor projections.
            bool cudaQuantGemm_copyHostToDevice(float *d_dst, const float *h_src, size_t count, int cuda_device_id);
            bool cudaQuantGemm_copyDeviceToHost(float *h_dst, const float *d_src, size_t count, int cuda_device_id);
            bool cudaQuantGemm_copyInt32DeviceToHost(int32_t *h_dst, const int32_t *d_src, size_t count, int cuda_device_id);
            bool cudaQuantGemm_copyDeviceToDeviceAsync(float *d_dst, const float *d_src, size_t count, int cuda_device_id, void *stream);
            bool cudaQuantGemm_setDevice(int cuda_device_id);
            bool cudaQuantGemm_streamSync(int cuda_device_id, void *stream);

            // -----------------------------------------------------------------
            // Per-shape tensor-core GEMM kernel family (decomposed, fallback)
            // (CUDADecomposedTCGemm.cu)
            // -----------------------------------------------------------------

            bool cudaNativeQuantisedGemvTuned_supportsCodebook(uint8_t codebook_id);

            bool cudaNativeQuantisedInitIQGridTables_tuned();

            bool cudaNativeQuantisedGemvSweep_isActive();

            bool cudaNativeQuantisedGemvTuned_fp32(
                const int8_t *d_A_int8,
                const uint8_t *d_payload,
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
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

            /** Execute physical M=1 bytes under source-format arithmetic policy. */
            bool cudaNativeQuantisedGemvTuned_fp32_withPolicy(
                const int8_t *d_A_int8,
                const uint8_t *d_payload,
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
                float *d_C_fp32,
                const float *d_scales_A_block,
                int N, int K,
                float alpha, float beta,
                const float *d_C_existing,
                const float *d_bias,
                uint8_t codebook_id,
                uint8_t arithmetic_policy_codebook_id,
                int cuda_device_id,
                void *stream,
                CUDAGemvContext *gemv_ctx,
                CUDARowMajorWeights **rm_slot);

            bool cudaNativeQuantisedGemvTuned_small_m_fp32(
                const int8_t *d_A_int8,
                const uint8_t *d_payload,
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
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

            void cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(int enabled);
            int cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config();
            void cudaNativeQuantisedGemvTuned_setSerialPartitionN(int n);
            int cudaNativeQuantisedGemvTuned_getSerialPartitionN();

            /**
             * @brief Query the exact ordered-reduction scratch contract used by
             *        production graph-captured M=1 decode.
             */
            bool cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                uint8_t codebook_id,
                int n,
                int k,
                int sm_count,
                int *uses_ordered_reducer,
                int *k_partitions);

            int cudaNativeQuantisedGemv_m1_fused_shard_local_argmax_fp32(
                const int8_t *d_A_int8,
                const uint8_t *d_payload,
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
                const float *d_scales_A,
                int N,
                int K,
                int vocab_offset,
                uint8_t codebook_id,
                uint8_t arithmetic_policy_codebook_id,
                float *partial_vals,
                int32_t *partial_idxs,
                int partial_capacity,
                uint32_t *completion_counter,
                float *out_pairs,
                int cuda_device_id,
                void *raw_stream);

            bool cudaNativeQuantisedInitIQGridTables_tuned();

            // Unified prefill dispatch for all formats
            bool cudaNativeQuantisedPrefill_fp32(
                const int8_t *d_A_int8,
                const uint8_t *d_payload,
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
                float *d_C_fp32,
                const float *d_scales_A_block,
                const int32_t *d_sums_A_block,
                int M, int N, int K,
                float alpha, float beta,
                const float *d_C_existing,
                const float *d_bias,
                uint8_t codebook_id,
                int cuda_device_id,
                void *stream,
                CUDAPrefillContext *prefill_ctx);

            /**
             * @brief Execute physical NativeQuantised bytes with a source policy.
             *
             * The original source selects reduction order independently of decoding.
             */
            bool cudaNativeQuantisedPrefill_fp32_withPolicy(
                const int8_t *d_A_int8,
                const uint8_t *d_payload,
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
                float *d_C_fp32,
                const float *d_scales_A_block,
                const int32_t *d_sums_A_block,
                int M, int N, int K,
                float alpha, float beta,
                const float *d_C_existing,
                const float *d_bias,
                uint8_t codebook_id,
                uint8_t arithmetic_policy_codebook_id,
                int cuda_device_id,
                void *stream,
                CUDAPrefillContext *prefill_ctx);

            void cudaPrefillContext_bindWorkspace(
                CUDAPrefillContext *ctx,
                float *canonical_kpart_partials,
                size_t canonical_kpart_partials_bytes);

            bool cudaNativeQuantisedPrefill_getWorkspacePlan(
                uint8_t codebook_id,
                int M,
                int N,
                int K,
                int cuda_device_id,
                size_t *canonical_kpart_partials_bytes,
                int *planned_k_partitions);

            bool cudaNativeQuantisedPrefill_getWorkspaceEnvelope(
                uint8_t codebook_id,
                int max_M,
                int N,
                int K,
                int cuda_device_id,
                size_t *canonical_kpart_partials_bytes,
                int *planned_k_partitions,
                int *planned_rows);

            /** @brief Plan prefill scratch for distinct decoder/policy IDs. */
            bool cudaNativeQuantisedPrefill_getWorkspaceEnvelopeWithPolicy(
                uint8_t codebook_id,
                uint8_t arithmetic_policy_codebook_id,
                int max_M,
                int N,
                int K,
                int cuda_device_id,
                size_t *canonical_kpart_partials_bytes,
                int *planned_k_partitions,
                int *planned_rows);

            void cudaNativeQuantisedPrefill_getLastLaunchSelection(
                int *tile_id,
                int *k_partitions,
                int *used_bk256,
                int *used_canonical_kpart);

            int cudaNativeQuantisedPrefill_getBK256Mode();
            bool cudaNativeQuantisedPrefill_getExactOverlayEnabled();
            bool cudaNativeQuantisedPrefill_getCanonicalKPartitionMode();
            void cudaNativeQuantisedPrefill_getForceTile(int *tile_id);

        }

        // =====================================================================
        // Concurrent prefill stream pool (per-device stream/event handles only)
        // =====================================================================

        // Current graph builders can form up to four quantized projection groups
        // that benefit from concurrent prefill dispatch: fused QKV (3), gate/up
        // (2), and GDN q/k/v/z (4). Slot 0 reuses the normal ACC_INT32
        // workspace; the remaining slots live in
        // CUDA_CONCURRENT_PREFILL_ACC_INT32.
        constexpr int kCudaConcurrentPrefillWorkspaceSlots = 4;
        constexpr int kCudaConcurrentPrefillExtraAccumulatorSlots =
            kCudaConcurrentPrefillWorkspaceSlots - 1;
        // Decode projection fan-out can exceed the stream count, especially
        // for MoE top-k gate/up decode where 8 experts become 16 projections.
        // Only this many stream slots can be active at once; later projections
        // reuse a slot after that slot's completion event is observed.
        constexpr int kCudaConcurrentDecodeWorkspaceSlots = 8;

        thread_local bool g_cuda_native_quantised_verifier_scope_active = false;

        /**
         * @brief Mark CUDA NativeQuantised calls as publication-sensitive verifier work.
         *
         * One scope binds both the tensor-adapter route and the raw generated
         * M1 arithmetic selector. A caller may launch a fused bundle or a raw
         * grouped operation without relying on a second, hidden helper scope.
         * Nested scopes restore both selectors together. They affect graph
         * recording only; device replay retains the chosen ordered kernels.
         */
        class ScopedNativeQuantisedDecodeEquivalentDispatch final : public ITensorGemm::VerifierKernelModeScope
        {
        public:
            /** @brief Atomically bind the adapter/raw launch policy for this scope. */
            explicit ScopedNativeQuantisedDecodeEquivalentDispatch(std::optional<DeviceRowRange> rows)
                : VerifierKernelModeScope(rows),
                  previous_scope_(g_cuda_native_quantised_verifier_scope_active),
                  previous_policy_(cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config())
            {
                g_cuda_native_quantised_verifier_scope_active = true;
                cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);
            }

            /** @brief Restore the enclosing capture policy, including raw dispatch. */
            ~ScopedNativeQuantisedDecodeEquivalentDispatch()
            {
                cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(previous_policy_);
                g_cuda_native_quantised_verifier_scope_active = previous_scope_;
            }

            ScopedNativeQuantisedDecodeEquivalentDispatch(const ScopedNativeQuantisedDecodeEquivalentDispatch &) = delete;
            ScopedNativeQuantisedDecodeEquivalentDispatch &operator=(const ScopedNativeQuantisedDecodeEquivalentDispatch &) = delete;

        private:
            bool previous_scope_ = false;
            int previous_policy_ = 0; ///< Enclosing generated-policy selector.
        };

        /**
         * @brief Bind generated NativeQuantised policy to the serial TP shard width.
         *
         * Only generated-policy lookup observes this value. Device pointers,
         * launch extents, and output strides retain the full replicated width.
         */
        class ScopedNativeQuantisedSerialPartition final
            : public ITensorGemm::OutputPartitionEquivalenceScope
        {
        public:
            explicit ScopedNativeQuantisedSerialPartition(int serial_partition_n)
                : previous_(cudaNativeQuantisedGemvTuned_getSerialPartitionN())
            {
                cudaNativeQuantisedGemvTuned_setSerialPartitionN(serial_partition_n);
            }

            ~ScopedNativeQuantisedSerialPartition() override
            {
                cudaNativeQuantisedGemvTuned_setSerialPartitionN(previous_);
            }

            ScopedNativeQuantisedSerialPartition(
                const ScopedNativeQuantisedSerialPartition &) = delete;
            ScopedNativeQuantisedSerialPartition &operator=(
                const ScopedNativeQuantisedSerialPartition &) = delete;

        private:
            int previous_ = 0;
        };

        bool useCanonicalM1Decode()
        {
            /*
             * CUDA NativeQuantised M=1 decode is part of the MTP verifier oracle, not
             * merely a fast approximate GEMV.  The canonical transaction is the
             * ordinary generated M=1 decode GEMV that serial inference uses after
             * activation quantization.  Grouped verifier paths may batch their
             * outer loop, but any row that can be published to live state must
             * enter this exact M=1 reduction contract.
             */
            return true;
        }


        /** @brief Submit quantization with the enclosing immutable prefix authority.
         * Ordinary work retains its original ABI and count-free native kernel.
         * Counted work owns every input read and every scratch write by live row.
         */
        bool cudaQuantGemm_quantizeActivationsBlockwiseScoped(const float *input, int8_t *quant, float *scales, int m, int k, int device, void *stream)
        {
            // The kernel before this projection may have written the rows already.
            if (PublishedActivationQ8::take(input, quant, scales, nullptr, m, k, stream))
                return true;
            const auto *rows = ITensorGemm::VerifierKernelModeScope::rowsFor(m);
            if (rows && rows->countOwner())
                return cudaQuantGemm_quantizeActivationsBlockwise_rows(input, quant, scales, m, k, device, stream, rows);
            return cudaQuantGemm_quantizeActivationsBlockwise(input, quant, scales, m, k, device, stream);
        }

        /** @brief Submit quantization with the enclosing immutable prefix authority.
         * Ordinary work retains its original ABI and count-free native kernel.
         * Counted work owns every input read and every scratch write by live row.
         */
        bool cudaQuantGemm_quantizeActivationsBlockwiseWithSumsScoped(const float *input, int8_t *quant, float *scales, int32_t *sums, int m, int k, int device, void *stream)
        {
            if (PublishedActivationQ8::take(input, quant, scales, sums, m, k, stream))
                return true;
            const auto *rows = ITensorGemm::VerifierKernelModeScope::rowsFor(m);
            if (rows && rows->countOwner())
                return cudaQuantGemm_quantizeActivationsBlockwiseWithSums_rows(input, quant, scales, sums, m, k, device, stream, rows);
            return cudaQuantGemm_quantizeActivationsBlockwiseWithSums(input, quant, scales, sums, m, k, device, stream);
        }

        /** @brief Submit quantization with the enclosing immutable prefix authority.
         * Ordinary work retains its original ABI and count-free native kernel.
         * Counted work owns every input read and every scratch write by live row.
         */
        bool cudaOps_fused_swiglu_quantize_blockwiseScoped(const float *gate, const float *up, int8_t *quant, float *scales, int m, int k, int device, void *stream)
        {
            PublishedActivationQ8::requireNoneUnread();
            const auto *rows = ITensorGemm::VerifierKernelModeScope::rowsFor(m);
            if (rows && rows->countOwner())
                return cudaOps_fused_swiglu_quantize_blockwise_rows(gate, up, quant, scales, m, k, device, stream, rows);
            return cudaOps_fused_swiglu_quantize_blockwise(gate, up, quant, scales, m, k, device, stream);
        }

        /** @brief Submit quantization with the enclosing immutable prefix authority.
         * Ordinary work retains its original ABI and count-free native kernel.
         * Counted work owns every input read and every scratch write by live row.
         */
        bool cudaOps_fused_swiglu_quantize_blockwise_with_sumsScoped(const float *gate, const float *up, int8_t *quant, float *scales, int32_t *sums, int m, int k, int device, void *stream)
        {
            PublishedActivationQ8::requireNoneUnread();
            const auto *rows = ITensorGemm::VerifierKernelModeScope::rowsFor(m);
            if (rows && rows->countOwner())
                return cudaOps_fused_swiglu_quantize_blockwise_with_sums_rows(gate, up, quant, scales, sums, m, k, device, stream, rows);
            return cudaOps_fused_swiglu_quantize_blockwise_with_sums(gate, up, quant, scales, sums, m, k, device, stream);
        }

        /**
         * @brief Select counted M1 without changing the ordinary decode route.
         * The descriptor is immutable recording metadata; its device count is
         * consumed only by submitted kernels. Geometry validation remains owned
         * by VerifierKernelModeScope, including rejection of request-hole scopes.
         */
        bool countedVerifierRows(int m)
        {
            const auto *rows = ITensorGemm::VerifierKernelModeScope::rowsFor(m);
            return rows && rows->countOwner();
        }

        bool explicitSmallMVerifierScopeActive()
        {
            return g_cuda_native_quantised_verifier_scope_active;
        }

        /**
         * @brief Resolve grouped verifier work through public-M1 dispatch.
         *
         * CUDA NativeQuantised has one ordered K-partition arithmetic contract. The
         * thread-local scope selects the public-M1 family, tile, and exact K
         * partition for a grouped launch; it does not enable a slower or
         * alternate reduction implementation.
         */
        class ScopedNativeQuantisedGemvDecodeEquivalentM1Config final
        {
        public:
            ScopedNativeQuantisedGemvDecodeEquivalentM1Config()
                : previous_(cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config())
            {
                cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);
            }

            ~ScopedNativeQuantisedGemvDecodeEquivalentM1Config()
            {
                cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(previous_);
            }

            ScopedNativeQuantisedGemvDecodeEquivalentM1Config(
                const ScopedNativeQuantisedGemvDecodeEquivalentM1Config &) = delete;
            ScopedNativeQuantisedGemvDecodeEquivalentM1Config &operator=(
                const ScopedNativeQuantisedGemvDecodeEquivalentM1Config &) = delete;

        private:
            int previous_ = 0;
        };

        // =====================================================================
        // PIMPL implementation struct
        // =====================================================================

        struct CUDAQuantisedGemmKernel::Impl
        {
            int cuda_device_id = -1;

            // Device memory for converted weights (only used when owns_weight_memory_ = true)
            uint8_t *d_weights_native_quantised = nullptr;
            uint16_t *d_weights_native_scales = nullptr;
            uint16_t *d_weights_native_mins = nullptr;
            uint32_t *d_weights_native_emins = nullptr;
            uint8_t native_codebook_id = 0;
            uint32_t native_blocks_per_row = 0;
            /**
             * Packed metadata layout (representation + superblock phase) recorded
             * by the weights' producer; zero is the per-block-plane layout.
             */
            uint8_t native_metadata_layout = 0;

            /** @return The typed metadata planes of the prepared matrix. */
            [[nodiscard]] ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes nativeMetadataPlanes() const
            {
                if (!nativeQuantisedLayoutValid(native_codebook_id, native_metadata_layout))
                    throw std::logic_error(
                        "[CUDAQuantisedGemmKernel] prepared weights carry an invalid metadata layout");
                return {d_weights_native_scales, d_weights_native_mins, d_weights_native_emins,
                        nativeQuantisedLayoutPhase(native_metadata_layout),
                        nativeQuantisedLayoutRepresentation(native_metadata_layout),
                        nativeQuantisedLayoutCodeBitShift(native_metadata_layout)};
            }
            NativeQuantisedSourceIdentity native_source_identity;
            // Borrowed immutable IQ view is bound cold once and never replaced.
            // A backend reset invalidates it together with the prepared weights.
            NativeEmbeddingIQTables residual_iq_tables;
            std::atomic<std::uint64_t> residual_iq_generation{0};
            std::once_flag residual_iq_once;
            NativeQuantisedReusableDeviceAllocationFormat native_allocation_format;
            CUDARowMajorWeights *rowmajor = nullptr;

            // Per-device contexts (replaces process-global static state)
            mutable CUDAGemvContext *gemv_ctx = nullptr;
            mutable CUDAPrefillContext *prefill_ctx = nullptr;

            // Work buffers - ALWAYS from workspace (never owned by kernel)
            // These pointers are set from workspace in validateWorkspace()
            int8_t *d_A_int8 = nullptr;   // [M x K] - from workspace
            float *d_scales_A = nullptr;  // [M] - from workspace
            int32_t *d_C_int32 = nullptr; // [M x N] - from workspace

            // Flag to track if we own weight memory
            bool owns_weight_memory = false;

            ~Impl()
            {
                // Only free weight memory if we own it (not from CUDAPackedWeights cache)
                if (owns_weight_memory)
                {
                    if (d_weights_native_quantised)
                        cudaQuantGemm_freeDevice(d_weights_native_quantised, cuda_device_id);
                    if (d_weights_native_scales)
                        cudaQuantGemm_freeDevice(d_weights_native_scales, cuda_device_id);
                    if (d_weights_native_mins)
                        cudaQuantGemm_freeDevice(d_weights_native_mins, cuda_device_id);
                    if (d_weights_native_emins)
                        cudaQuantGemm_freeDevice(d_weights_native_emins, cuda_device_id);
                }
                // Per-device contexts
                if (gemv_ctx)
                {
                    cudaGemvContext_destroy(gemv_ctx);
                    gemv_ctx = nullptr;
                }
                if (prefill_ctx)
                {
                    cudaPrefillContext_destroy(prefill_ctx);
                    prefill_ctx = nullptr;
                }
                if (rowmajor)
                {
                    cudaRowMajorWeights_destroy(rowmajor);
                    rowmajor = nullptr;
                }
                // Work buffers are NEVER owned by kernel - they come from workspace
            }
        };

        namespace
        {
            size_t paddedNativePrefillM(int m)
            {
                return (m > 1) ? static_cast<size_t>((m + 127) & ~127) : static_cast<size_t>(m);
            }

            size_t concurrentPrefillScratchSlotsForM(int m)
            {
                return (m > 16 && debugEnv().gemm.cuda_concurrent_prefill)
                           ? static_cast<size_t>(kCudaConcurrentPrefillWorkspaceSlots)
                           : 1ULL;
            }

            size_t paddedCanonicalKpartBytes(
                int m,
                int n,
                int k_partitions)
            {
                if (m <= 0 || n <= 0 || k_partitions <= 1)
                    return 0;
                return static_cast<size_t>(k_partitions) *
                       paddedNativePrefillM(m) *
                       static_cast<size_t>(n) *
                       sizeof(float);
            }

            struct NativePrefillWorkspaceBounds
            {
                size_t canonical_kpart_partials_bytes = 0;
                int canonical_kpart_rows = 0;
                int planned_k_partitions = 1;
            };

            struct NativePrefillWorkspaceCacheKey
            {
                uint8_t codebook_id = 0;
                uint8_t arithmetic_policy_codebook_id = 0;
                int max_m = 0;
                int n = 0;
                int k = 0;
                int cuda_device_id = 0;
                std::optional<NativeQuantisedWorkspaceHardware> planning_hardware; // Null means runtime inventory binding, never unknown physical facts.
                int bk256_mode = 0;
                int canonical_kpart_mode = 0;
                int exact_overlay_enabled = 1;
                int force_tile = -1;

                bool operator==(const NativePrefillWorkspaceCacheKey &other) const
                {
                    return codebook_id == other.codebook_id &&
                           arithmetic_policy_codebook_id ==
                               other.arithmetic_policy_codebook_id &&
                           max_m == other.max_m &&
                           n == other.n &&
                           k == other.k &&
                           cuda_device_id == other.cuda_device_id &&
                           planning_hardware == other.planning_hardware &&
                           bk256_mode == other.bk256_mode &&
                           canonical_kpart_mode == other.canonical_kpart_mode &&
                           exact_overlay_enabled == other.exact_overlay_enabled &&
                           force_tile == other.force_tile;
                }
            };

            struct NativePrefillWorkspaceCacheKeyHash
            {
                size_t operator()(const NativePrefillWorkspaceCacheKey &key) const
                {
                    size_t h = 1469598103934665603ULL;
                    auto mix = [&h](size_t v)
                    {
                        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                    };
                    mix(static_cast<size_t>(key.codebook_id));
                    mix(static_cast<size_t>(
                        key.arithmetic_policy_codebook_id));
                    mix(static_cast<size_t>(key.max_m));
                    mix(static_cast<size_t>(key.n));
                    mix(static_cast<size_t>(key.k));
                    mix(static_cast<size_t>(key.cuda_device_id));
                    mix(key.planning_hardware.has_value());
                    if (key.planning_hardware)
                    {
                        mix(static_cast<size_t>(key.planning_hardware->deviceOrdinal()));
                        mix(key.planning_hardware->observedSMCount().has_value());
                        if (key.planning_hardware->observedSMCount())
                            mix(static_cast<size_t>(*key.planning_hardware->observedSMCount()));
                    }
                    mix(static_cast<size_t>(key.bk256_mode));
                    mix(static_cast<size_t>(key.canonical_kpart_mode));
                    mix(static_cast<size_t>(key.exact_overlay_enabled));
                    mix(static_cast<size_t>(key.force_tile + 2));
                    return h;
                }
            };

            std::mutex &nativePrefillWorkspaceCacheMutex()
            {
                static std::mutex m;
                return m;
            }

            std::unordered_map<NativePrefillWorkspaceCacheKey,
                               NativePrefillWorkspaceBounds,
                               NativePrefillWorkspaceCacheKeyHash> &
            nativePrefillWorkspaceCache()
            {
                static std::unordered_map<NativePrefillWorkspaceCacheKey,
                                          NativePrefillWorkspaceBounds,
                                          NativePrefillWorkspaceCacheKeyHash>
                    cache;
                return cache;
            }

            NativePrefillWorkspaceBounds maxNativePrefillWorkspaceForRowsUpTo(
                uint8_t codebook_id,
                uint8_t arithmetic_policy_codebook_id,
                int max_m,
                int n,
                int k,
                int cuda_device_id,
                std::optional<NativeQuantisedWorkspaceHardware> hardware)
            {
                int force_tile = -1;
                cudaNativeQuantisedPrefill_getForceTile(&force_tile);

                const NativePrefillWorkspaceCacheKey key{
                    .codebook_id = codebook_id,
                    .arithmetic_policy_codebook_id =
                        arithmetic_policy_codebook_id,
                    .max_m = max_m,
                    .n = n,
                    .k = k,
                    .cuda_device_id = cuda_device_id,
                    .planning_hardware = hardware,
                    .bk256_mode = cudaNativeQuantisedPrefill_getBK256Mode(),
                    .canonical_kpart_mode =
                        cudaNativeQuantisedPrefill_getCanonicalKPartitionMode() ? 1 : 0,
                    .exact_overlay_enabled =
                        cudaNativeQuantisedPrefill_getExactOverlayEnabled() ? 1 : 0,
                    .force_tile = force_tile,
                };

                {
                    std::lock_guard<std::mutex> lock(nativePrefillWorkspaceCacheMutex());
                    auto &cache = nativePrefillWorkspaceCache();
                    auto it = cache.find(key);
                    if (it != cache.end())
                        return it->second;
                }

                NativePrefillWorkspaceBounds best;
                size_t canonical_kpart_partials_bytes = 0;
                int planned_k_partitions = 1;
                int planned_rows = 0;
                const bool complete = hardware
                    ? nativeQuantisedPrefillWorkspaceEnvelopeForHardware(codebook_id, arithmetic_policy_codebook_id,
                        max_m, n, k, *hardware, &canonical_kpart_partials_bytes, &planned_k_partitions, &planned_rows)
                    : cudaNativeQuantisedPrefill_getWorkspaceEnvelopeWithPolicy(codebook_id, arithmetic_policy_codebook_id,
                        max_m, n, k, cuda_device_id, &canonical_kpart_partials_bytes, &planned_k_partitions, &planned_rows);
                if (!complete)
                {
                    throw std::runtime_error(
                        "[CUDAQuantisedGemmKernel] NativeQuantised prefill "
                        "workspace-envelope planning failed [codebook=" +
                        std::to_string(static_cast<int>(codebook_id)) +
                        ", arithmetic_policy_codebook=" +
                        std::to_string(static_cast<int>(
                            arithmetic_policy_codebook_id)) +
                        ", max_M=" + std::to_string(max_m) +
                        ", N=" + std::to_string(n) +
                        ", K=" + std::to_string(k) +
                        ", cuda_device=" + std::to_string(cuda_device_id) +
                        ", exact_overlay=" +
                        std::to_string(key.exact_overlay_enabled) +
                        ", force_tile=" + std::to_string(key.force_tile) +
                        ", force_canonical_kpart=" +
                        std::to_string(key.canonical_kpart_mode) +
                        ", bk256_mode=" + std::to_string(key.bk256_mode) +
                        "]");
                }
                best.canonical_kpart_partials_bytes = std::max(
                    canonical_kpart_partials_bytes,
                    paddedCanonicalKpartBytes(
                        planned_rows,
                        n,
                        planned_k_partitions));
                best.canonical_kpart_rows = planned_rows;
                best.planned_k_partitions = planned_k_partitions;

                std::lock_guard<std::mutex> lock(nativePrefillWorkspaceCacheMutex());
                nativePrefillWorkspaceCache().emplace(key, best);
                return best;
            }

            template <typename T>
            bool uploadHostArrayToDevice(
                const std::vector<T> &host,
                T **device,
                int cuda_device_id)
            {
                *device = nullptr;
                if (host.empty())
                {
                    return true;
                }

                const size_t bytes = host.size() * sizeof(T);
                void *d_ptr = nullptr;
                if (!cudaQuantGemm_uploadRawBytes(host.data(), &d_ptr, bytes, cuda_device_id))
                {
                    return false;
                }
                *device = reinterpret_cast<T *>(d_ptr);
                return true;
            }

            void freeDeviceUploadNativeBuffers(
                CUDAPackedWeights::DeviceUpload &upload,
                int cuda_device_id)
            {
                if (upload.d_native_quantised)
                    cudaQuantGemm_freeDevice(upload.d_native_quantised, cuda_device_id);
                if (upload.d_native_scales)
                    cudaQuantGemm_freeDevice(upload.d_native_scales, cuda_device_id);
                if (upload.d_native_mins)
                    cudaQuantGemm_freeDevice(upload.d_native_mins, cuda_device_id);
                if (upload.d_native_emins)
                    cudaQuantGemm_freeDevice(upload.d_native_emins, cuda_device_id);

                upload.d_native_quantised = nullptr;
                upload.d_native_scales = nullptr;
                upload.d_native_mins = nullptr;
                upload.d_native_emins = nullptr;
            }

            bool uploadNativePackedWeights(
                const CUDAPackedWeights &packed,
                CUDAPackedWeights::DeviceUpload &upload,
                int cuda_device_id)
            {
                // The shared primary-plane uploader derives the exact live
                // extent: an odd one-byte E8M0 plane keeps its rounded storage
                // capacity but never sends the unused byte.
                void *d_scales = nullptr;
                const bool scales_uploaded = cudaQuantGemm_uploadPrimaryPlane(
                    packed.native_codebook_id,
                    static_cast<size_t>(packed.N) * packed.native_blocks_per_row, 1,
                    packed.native_scales.data(), packed.native_scales.size() * sizeof(uint16_t),
                    &d_scales, cuda_device_id) == 0;
                upload.d_native_scales = static_cast<uint16_t *>(d_scales);
                if (!scales_uploaded ||
                    !uploadHostArrayToDevice(packed.native_quantised, &upload.d_native_quantised, cuda_device_id) ||
                    !uploadHostArrayToDevice(packed.native_mins, &upload.d_native_mins, cuda_device_id) ||
                    !uploadHostArrayToDevice(packed.native_emins, &upload.d_native_emins, cuda_device_id))
                {
                    freeDeviceUploadNativeBuffers(upload, cuda_device_id);
                    return false;
                }

                return true;
            }

            bool runSelectedBlockwiseBackend(
                const int8_t * /*d_A_int8*/,
                const int8_t * /*d_weights_int8*/,
                const int8_t * /*d_weights_int8_tc_blocked*/,
                int32_t * /*d_partial_int32*/,
                float * /*d_C_fp32*/,
                const float * /*d_scales_A_blockwise*/,
                const float * /*d_scales_B*/,
                int /*m*/, int /*n*/, int /*k*/,
                float /*alpha*/, float /*beta*/,
                const float * /*d_C_existing*/,
                const float * /*d_bias*/,
                int /*cuda_device_id*/,
                void * /*stream*/)
            {
                // TC/CUTLASS fallback paths have been removed.
                // NativeQuantised is the only CUDA GEMM path.
                LOG_ERROR("[CUDAQuantisedGemmKernel] Blockwise TC/CUTLASS fallback called but has been removed. "
                          "NativeQuantised is now the only CUDA GEMM path.");
                return false;
            }

            // Returns true if a codebook has native quantised prefill support.
            bool nativeQuantisedPrefillSupportsCodebook(uint8_t cb)
            {
                switch (cb)
                {
                case 0:
                case 4:
                case kNativeQuantisedIQ4XSSourceScaleCodebook:
                case kNativeQuantisedMXFP4Codebook:
                case 5:
                case 6:
                case 7:
                case 8:
                case 9:
                case 10:
                case 11:
                case 12:
                case 13:
                case 14:
                case 15:
                case 16:
                case 17:
                case 19:
                case kNativeQuantisedQ2_0Codebook:
                    return true;
                default:
                    return false;
                }
            }

            bool nativeQuantisedUsesAsymmetricCorrection(uint8_t cb)
            {
                switch (cb)
                {
                case 5:  // Q4_1 / Q4_K
                case 7:  // Q5_1 / Q5_K
                case 16: // IQ1_S
                    return true;
                default:
                    return false;
                }
            }

            template <typename ImplT>
            bool canUseNativeQuantisedBlockwise(const ImplT *impl, int m, int k)
            {
                return impl &&
                       m > 0 &&
                       k > 0 &&
                       (k % 32) == 0 &&
                       impl->d_weights_native_quantised &&
                       impl->d_weights_native_scales &&
                       (m == 1
                            ? cudaNativeQuantisedGemvTuned_supportsCodebook(impl->native_codebook_id)
                            : nativeQuantisedPrefillSupportsCodebook(impl->native_codebook_id));
            }

            bool ensureNativeQuantisedIQGridTablesInitialized(uint8_t codebook_id, int cuda_device_id, const char *context)
            {
                const bool needs_iq_tables = nativeCodebookUsesSourceIQGrids(codebook_id);
                if (!needs_iq_tables)
                {
                    return true;
                }

                static std::mutex iq_table_mutex;
                static std::unordered_map<int, std::uint64_t>
                    iq_grid_runtime_generations;

                std::lock_guard<std::mutex> lock(iq_table_mutex);
                IBackend *const backend = getCUDABackend();
                const std::uint64_t runtime_generation = backend
                                                             ? backend->deviceRuntimeGeneration(
                                                                   cuda_device_id)
                                                             : 0u;
                if (runtime_generation == 0u)
                {
                    LOG_ERROR(
                        "[CUDAQuantisedGemmKernel] " << context
                        << " has no live CUDA runtime generation for device "
                        << cuda_device_id);
                    return false;
                }
                const auto initialized =
                    iq_grid_runtime_generations.find(cuda_device_id);
                if (initialized != iq_grid_runtime_generations.end() &&
                    initialized->second == runtime_generation)
                {
                    return true;
                }

                if (!cudaQuantGemm_setDevice(cuda_device_id))
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] " << context
                                                           << " failed to set CUDA device " << cuda_device_id
                                                           << " before IQ grid table initialization");
                    return false;
                }
                if (!cudaNativeQuantisedInitIQGridTables_tuned())
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] " << context
                                                           << " failed to initialize IQ grid tables for CUDA device "
                                                           << cuda_device_id);
                    return false;
                }

                iq_grid_runtime_generations[cuda_device_id] =
                    runtime_generation;
                return true;
            }

            template <typename ImplT>
            bool runNativeQuantisedBlockwiseIfSupported(
                const ImplT *impl,
                const int8_t *d_A_int8,
                int32_t *d_partial_int32,
                float *d_C_fp32,
                const float *d_scales_A_blockwise,
                int m, int n, int k,
                float alpha, float beta,
                const float *d_C_existing,
                const float *d_bias,
                int cuda_device_id,
                void *stream,
                CUDARowMajorWeights **rm_slot = nullptr,
                const int32_t *d_sums_A_blockwise = nullptr)
            {
                if (!impl || m <= 0 || k <= 0 || (k % 32) != 0)
                {
                    return false;
                }

                const uint8_t arithmetic_policy_codebook_id =
                    impl->native_source_identity.present
                        ? canonicalDeviceVnniCodebookId(
                              impl->native_source_identity.codebook_id)
                        : impl->native_codebook_id;

                if (!ensureNativeQuantisedIQGridTablesInitialized(
                        impl->native_codebook_id,
                        cuda_device_id,
                        "NativeQuantised blockwise route"))
                {
                    return false;
                }

                if (impl->d_weights_native_quantised &&
                    impl->d_weights_native_scales &&
                    m == 1)
                {
                    static std::once_flag native_quantised_decode_once;
                    std::call_once(native_quantised_decode_once, [&]()
                                   { LOG_DEBUG("[CUDAQuantisedGemmKernel] NativeQuantised tuned GEMV decode enabled for supported CUDA codebooks"); });

                    // Lazy-create per-device GEMV context (SM count, kpar partials)
                    if (!impl->gemv_ctx)
                        impl->gemv_ctx = cudaGemvContext_create(cuda_device_id);

                    const bool gemv_ok =
                        cudaNativeQuantisedGemvTuned_fp32_withPolicy(
                        d_A_int8,
                        impl->d_weights_native_quantised,
                        impl->nativeMetadataPlanes(),
                        d_C_fp32,
                        d_scales_A_blockwise,
                        n, k,
                        alpha, beta,
                        d_C_existing,
                        d_bias,
                        impl->native_codebook_id,
                        arithmetic_policy_codebook_id,
                        cuda_device_id,
                        stream,
                        impl->gemv_ctx,
                        rm_slot);
                    if (!gemv_ok)
                    {
                        cudaError_t le = cudaPeekAtLastError();
                        LOG_ERROR("[CUDAQuantisedGemmKernel] NativeQuantised GEMV dispatch failed"
                                  << " codebook=" << static_cast<int>(impl->native_codebook_id)
                                  << " M=" << m << " N=" << n << " K=" << k
                                  << " stream=" << stream
                                  << " cuda_error=" << cudaGetErrorName(le)
                                  << " (" << cudaGetErrorString(le) << ")"
                                  << " rowmajor_slot=" << (rm_slot && *rm_slot ? "present" : "absent"));
                    }
                    return gemv_ok;
                }

                // Unified native quantised prefill for all supported codebooks
                if (impl->d_weights_native_quantised &&
                    impl->d_weights_native_scales &&
                    nativeQuantisedPrefillSupportsCodebook(impl->native_codebook_id))
                {
                    static std::once_flag native_quantised_prefill_once;
                    std::call_once(native_quantised_prefill_once, [&]()
                                   { LOG_DEBUG("[CUDAQuantisedGemmKernel] NativeQuantised prefill kernel active (codebook " << static_cast<int>(impl->native_codebook_id) << ")"); });

                    // Lazy-create the per-device prefill context and SM-count cache.
                    if (!impl->prefill_ctx)
                        impl->prefill_ctx = cudaPrefillContext_create(cuda_device_id);

                    if (cudaNativeQuantisedPrefill_fp32_withPolicy(
                            d_A_int8,
                            impl->d_weights_native_quantised,
                            impl->nativeMetadataPlanes(),
                            d_C_fp32,
                            d_scales_A_blockwise,
                            d_sums_A_blockwise,
                            m, n, k,
                            alpha, beta,
                            d_C_existing,
                            d_bias,
                            impl->native_codebook_id,
                            arithmetic_policy_codebook_id,
                            cuda_device_id,
                            stream,
                            impl->prefill_ctx))
                    {
                        return true;
                    }

                    int tile_id = -99;
                    int k_partitions = -1;
                    int used_bk256 = 0;
                    int used_canonical_kpart = 0;
                    cudaNativeQuantisedPrefill_getLastLaunchSelection(
                        &tile_id,
                        &k_partitions,
                        &used_bk256,
                        &used_canonical_kpart);
                    LOG_ERROR("[CUDAQuantisedGemmKernel] NativeQuantised prefill kernel failed for codebook "
                              << static_cast<int>(impl->native_codebook_id)
                              << " M=" << m << " N=" << n << " K=" << k
                              << " tile_id=" << tile_id
                              << " k_partitions=" << k_partitions
                              << " bk256=" << used_bk256
                              << " canonical_kpart=" << used_canonical_kpart
                              << " (no fallback available — TC/CUTLASS paths have been removed)");
                }

                return false;
            }
        }

        // =====================================================================
        // Constructor / Destructor
        // =====================================================================

        CUDAQuantisedGemmKernel::CUDAQuantisedGemmKernel(const TensorBase *weights, int cuda_device_id)
            : weights_(weights),
              packed_(nullptr),
              cuda_device_id_(cuda_device_id),
              N_(0),
              K_(0),
              weights_converted_(false),
              owns_weight_memory_(true), // Legacy path owns weight memory
              impl_(std::make_unique<Impl>())
        {
            impl_->cuda_device_id = cuda_device_id_;
            if (!weights)
            {
                throw std::runtime_error("[CUDAQuantisedGemmKernel] Null weight tensor");
            }

            // Get dimensions
            N_ = weights->rows(); // Output features
            K_ = weights->cols(); // Input features

            // Validate it's a quantized type
            TensorType wt = weights->native_type();
            bool is_quantized = (wt == TensorType::IQ4_NL ||
                                 wt == TensorType::Q8_0 ||
                                 wt == TensorType::Q4_0 ||
                                 wt == TensorType::Q4_1 ||
                                 wt == TensorType::Q5_0 ||
                                 wt == TensorType::Q5_1 ||
                                 wt == TensorType::Q4_K ||
                                 wt == TensorType::Q5_K ||
                                 wt == TensorType::Q6_K ||
                                 wt == TensorType::Q8_K ||
                                 wt == TensorType::Q2_K ||
                                 wt == TensorType::Q3_K ||
                                 wt == TensorType::Q8_1 ||
                                 wt == TensorType::IQ4_XS ||
                                 wt == TensorType::IQ2_XXS ||
                                 wt == TensorType::IQ2_XS ||
                                 wt == TensorType::IQ3_XXS ||
                                 wt == TensorType::IQ2_S ||
                                 wt == TensorType::IQ3_S ||
                                 wt == TensorType::IQ1_S ||
                                 wt == TensorType::IQ1_M ||
                                 wt == TensorType::MXFP4 ||
                                 wt == TensorType::Q2_0);

            if (!is_quantized)
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Weight tensor must be quantized type, got: " +
                    std::to_string(static_cast<int>(wt)));
            }

            impl_->owns_weight_memory = true; // Legacy constructor owns weight memory

            const auto *unpackable = dynamic_cast<const IINT8Unpackable *>(weights);
            const NativeQuantisedFormatInfo *format =
                unpackable ? unpackable->vnniFormatInfo() : nullptr;
            if (!format)
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Quantized tensor has no NativeQuantised source identity");
            }
            impl_->native_source_identity = {
                .codebook_id = format->codebook_id,
                .is_superblock = format->is_superblock,
                .present = true,
            };

            LOG_TRACE("[CUDAQuantisedGemmKernel] Created (legacy) for " << N_ << "x" << K_
                                                                        << " quantized weights (type=" << static_cast<int>(wt)
                                                                        << ") on CUDA device " << cuda_device_id_);
        }

        CUDAQuantisedGemmKernel::CUDAQuantisedGemmKernel(CUDAPackedWeights *packed, int cuda_device_id)
            : weights_(nullptr),
              packed_(packed),
              cuda_device_id_(cuda_device_id),
              N_(0),
              K_(0),
              weights_converted_(false),  // Not yet uploaded to device
              owns_weight_memory_(false), // CUDAPackedWeights owns the memory
              impl_(std::make_unique<Impl>())
        {
            impl_->cuda_device_id = cuda_device_id_;
            if (!packed)
            {
                throw std::runtime_error("[CUDAQuantisedGemmKernel] Null packed weights");
            }

            N_ = static_cast<size_t>(packed->N);
            K_ = static_cast<size_t>(packed->K);

            impl_->owns_weight_memory = false; // Packed cache owns weight memory
            impl_->native_source_identity = packed->native_source_identity;
            if (!impl_->native_source_identity.present)
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Pre-packed weights lost NativeQuantised source identity");
            }

            LOG_TRACE("[CUDAQuantisedGemmKernel] Created (pre-packed) for " << N_ << "x" << K_
                                                                            << " INT8 weights on CUDA device " << cuda_device_id_);
        }

        CUDAQuantisedGemmKernel::CUDAQuantisedGemmKernel(
            int N, int K, int cuda_device_id,
            uint8_t *d_vnni, uint16_t *d_scales, uint16_t *d_mins, uint32_t *d_emins,
            uint8_t codebook_id, uint32_t blocks_per_row,
            std::shared_ptr<void> lifetime_owner,
            NativeQuantisedSourceIdentity source_identity,
            NativeQuantisedReusableDeviceAllocationFormat allocation_format,
            uint8_t metadata_layout)
            : weights_(nullptr),
              packed_(nullptr),
              lifetime_owner_(std::move(lifetime_owner)),
              cuda_device_id_(cuda_device_id),
              N_(static_cast<size_t>(N)),
              K_(static_cast<size_t>(K)),
              weights_converted_(true),   // Already on device
              owns_weight_memory_(false), // Shared batch allocation owns it
              impl_(std::make_unique<Impl>())
        {
            impl_->cuda_device_id = cuda_device_id_;
            impl_->d_weights_native_quantised = d_vnni;
            impl_->d_weights_native_scales = d_scales;
            impl_->d_weights_native_mins = d_mins;
            impl_->d_weights_native_emins = d_emins;
            impl_->native_codebook_id = codebook_id;
            impl_->native_blocks_per_row = blocks_per_row;
            if (!nativeQuantisedLayoutValid(codebook_id, metadata_layout) ||
                (metadata_layout && (!d_mins || d_emins || !d_scales ||
                    (native_quantised_superblock::superblockCodeInPayload(codebook_id) &&
                        reinterpret_cast<const void *>(d_scales) != d_vnni))))
                throw std::invalid_argument(
                    "[CUDAQuantisedGemmKernel] invalid metadata layout for prepared weights");
            impl_->native_metadata_layout = metadata_layout;
            const NativeQuantisedFormatInfo *source_format =
                source_identity.present
                    ? native_quantised_formats::forSourceIdentity(
                          source_identity.codebook_id,
                          source_identity.is_superblock)
                    : nullptr;
            if (!source_format ||
                !deviceVnniExecutionCompatibleWithSource(
                    *source_format, codebook_id) ||
                ((codebook_id == 11 ||
                  codebook_id == kNativeQuantisedIQ4XSSourceScaleCodebook) &&
                 d_mins == nullptr))
            {
                throw std::invalid_argument(
                    "[CUDAQuantisedGemmKernel] Direct device weights require an exact, "
                    "execution-compatible NativeQuantised source identity");
            }
            impl_->native_source_identity = source_identity;
            if (allocation_format.payload_bytes_per_block != 0)
            {
                const bool coded = cpu::native_quantised::migrationUsesSuperblockCodes(*source_format);
                if (coded != (metadata_layout != 0) || (coded &&
                    (allocation_format.payload_bytes_per_block != source_format->payload_bytes ||
                        !allocation_format.has_mins || allocation_format.has_emins)))
                    throw std::invalid_argument("[CUDAQuantisedGemmKernel] Reusable slot does not preserve the source's migration metadata layout");
                const auto execution_format = canonicalDeviceVnniFormat(*source_format);
                if (codebook_id != execution_format.codebook_id)
                    throw std::invalid_argument("Reusable slot requires the canonical NativeQuantised execution codebook");
                if (allocation_format.payload_bytes_per_block <
                        execution_format.payload_bytes_per_block ||
                    (execution_format.is_asymmetric &&
                     !allocation_format.has_mins) ||
                    (!coded && execution_format.has_emins &&
                     !allocation_format.has_emins))
                {
                    throw std::invalid_argument(
                        "[CUDAQuantisedGemmKernel] Reusable allocation cannot represent its live execution format");
                }
            }
            impl_->native_allocation_format = allocation_format;
            impl_->owns_weight_memory = false;

            LOG_TRACE("[CUDAQuantisedGemmKernel] Created (MoE batch) for " << N_ << "x" << K_
                                                                           << " on CUDA device " << cuda_device_id_);
        }

        CUDAQuantisedGemmKernel::~CUDAQuantisedGemmKernel() = default;

        // ---------------------------------------------------------------------
        // Exact worker-context resources are prepared cold and leased across
        // complete eager fork/join submission or whole native capture intervals.
        // Worker generation retirement owns their destruction.
        // ---------------------------------------------------------------------
        namespace
        {
            /**
             * @brief Publish a successful asynchronous CUDA tensor write.
             *
             * Tensor GEMM entry points are also composed directly by grouped
             * verifier and shared-expert pipelines, outside a stage wrapper
             * that could repair coherence afterward.  Publication therefore
             * belongs at the producer boundary: consumers on another stream
             * join this event, while a host observation performs the one
             * explicit D2H boundary required by an integration test.
             *
             * @param output Tensor whose device storage was written.
             * @param device_id CUDA ordinal that owns the storage.
             * @param stream Exact stream on which the final write was queued.
             */
            void publishCUDATensorWrite(
                TensorBase &output,
                int device_id,
                void *stream)
            {
                TransferEngine::publishDeviceWrite(
                    &output,
                    DeviceId::cuda(device_id),
                    stream);
            }

            /** @brief Borrow exact context resources for a complete fork/join interval. */
            GPUProjectionSubmission acquireCUDAPrefillSubmission(
                int ordinal, void *root)
            {
                cudaStreamCaptureStatus status{};
                if (!root || cudaStreamIsCapturing(static_cast<cudaStream_t>(root), &status) != cudaSuccess)
                    throw std::runtime_error("Cannot authenticate CUDA projection root capture status");
                auto owner = GPUDeviceContextPool::instance().retainNvidiaContext(ordinal);
                return owner->acquireProjectionSubmission(root, GPUProjectionSubmissionKind::Eager,
                        status != cudaStreamCaptureStatusNone);
            }
        } // namespace

        bool prepareNativeIQGridTablesCUDA(int device_ordinal)
        {
            return ensureNativeQuantisedIQGridTablesInitialized(11, device_ordinal,
                "Expert tier cold setup");
        }

        bool CUDAQuantisedGemmKernel::prepareFusedProjectionGraphCapture(
            size_t projection_count)
        {
            if (projection_count == 0)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel] Fused projection capture "
                          "preparation requires positive fan-out");
                return false;
            }
            if (isGraphCaptureActive())
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel] Fused projection resources "
                          "must be prepared before graph capture begins");
                return false;
            }

            GPUDeviceContextPool::instance().retainNvidiaContext(cuda_device_id_)
                ->prepareProjectionResources();
            return true;
        }

        void CUDAQuantisedGemmKernel::resetDynamicState()
        {
            if (!impl_)
                return;

            /*
             * Request/session reset must not destroy GEMM contexts. CUDA graph
             * executables capture kernel parameters by value, including pointers
             * to context-owned handles or workspace bindings used by the native
             * GEMV/prefill/cuBLAS paths. Those contexts are request-independent
             * resources and are released by Impl destruction or full KernelFactory
             * cache teardown. Keeping them alive lets preserved prefill graphs
             * replay correctly after clearCache(); workspace rebinding still
             * invalidates executable graph captures at the ForwardGraphCache layer.
             */
            gpu_stream_ = nullptr;
        }

        bool CUDAQuantisedGemmKernel::hasDynamicStateActive() const
        {
            return gpu_stream_ != nullptr;
        }

        bool CUDAQuantisedGemmKernel::weights_converted() const
        {
            /*
             * Prepared-weight CUDA kernels can be constructed directly from
             * model-lifetime WeightVRAMPool native-quantised descriptors.  The
             * resident descriptor pointers are the execution contract for
             * grouped MoE verifier kernels; weights_converted_ remains the
             * legacy lazy-upload flag for host-weight constructors.
             */
            return weights_converted_ ||
                   (impl_ &&
                    impl_->d_weights_native_quantised &&
                    impl_->d_weights_native_scales &&
                    N_ > 0 &&
                    K_ > 0 &&
                    impl_->native_blocks_per_row > 0 &&
                   nativeQuantisedPrefillSupportsCodebook(impl_->native_codebook_id));
        }

        void CUDAQuantisedGemmKernel::prepareWeights()
        {
            ensureWeightsConverted();
            if (!impl_ ||
                !cudaNativeQuantisedGemvTuned_policyRequiresRowMajor(
                    impl_->native_codebook_id,
                    static_cast<int>(N_),
                    static_cast<int>(K_)))
            {
                return;
            }

            void *const setup_stream =
                GPUDeviceContextPool::instance()
                    .getNvidiaContext(cuda_device_id_)
                    .defaultStream();
            prepareRowMajorWeights(setup_stream);
        }

        void CUDAQuantisedGemmKernel::prepareRowMajorWeights(void *stream)
        {
            ensureWeightsConverted();
            if (!impl_ || impl_->rowmajor)
                return;
            if (!stream)
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] ROWPAR preparation requires an explicit CUDA stream");
            }

            cudaStreamCaptureStatus capture_status =
                cudaStreamCaptureStatusNone;
            const cudaError_t capture_query = cudaStreamIsCapturing(
                static_cast<cudaStream_t>(stream),
                &capture_status);
            if (capture_query != cudaSuccess ||
                capture_status != cudaStreamCaptureStatusNone ||
                isGraphCaptureActive())
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] ROWPAR preparation is forbidden during graph capture");
            }

            impl_->rowmajor = cudaRowMajorWeights_createForCodebook(
                impl_->d_weights_native_quantised,
                impl_->nativeMetadataPlanes(),
                static_cast<int>(N_),
                static_cast<int>(K_),
                impl_->native_codebook_id,
                cuda_device_id_,
                stream);
            if (!impl_->rowmajor)
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Failed to prepare policy-required ROWPAR weights");
            }
        }

        WorkspaceRequirements CUDAQuantisedGemmKernel::q8ResidualCorrectionWorkspaceRequirements(int m, int n,
                                                                                                 int k) const
        {
            validateQ8ResidualCorrectionGeometry(m, n, k);
            NativeQuantisedSourceIdentity source;
            if (!weights_converted() || !impl_ || !exportNativeQuantisedSourceIdentity(source) ||
                n != static_cast<int>(N_) || k != static_cast<int>(K_))
                throw std::invalid_argument(
                    "TwoTerm CUDA requires already prepared original source and exact geometry");
            const DeviceNativeQuantisedMatrixDesc descriptor{
                .payload = impl_->d_weights_native_quantised,
                .scales = impl_->d_weights_native_scales,
                .mins = impl_->d_weights_native_mins,
                .emins = impl_->d_weights_native_emins,
                .n = n,
                .k = k,
                .blocks_per_row = impl_->native_blocks_per_row,
                .codebook_id = impl_->native_codebook_id,
                .allocation_payload_bytes_per_block = impl_->native_allocation_format.payload_bytes_per_block,
                .allocation_has_mins = static_cast<std::uint8_t>(impl_->native_allocation_format.has_mins),
                .allocation_has_emins = static_cast<std::uint8_t>(impl_->native_allocation_format.has_emins),
                .source_codebook_id = source.codebook_id,
                .source_is_superblock = static_cast<std::uint8_t>(source.is_superblock),
                .source_identity_present = static_cast<std::uint8_t>(source.present),
                .metadata_layout = impl_->native_metadata_layout};
            (void)requireQ8ResidualNativeMatrix(descriptor, m, n, k);
            if (q8ResidualNeedsIQTables(descriptor.codebook_id))
            {
                auto *backend = getCUDABackend();
                const auto generation = backend ? backend->deviceRuntimeGeneration(cuda_device_id_) : 0;
                if (!generation)
                    throw std::logic_error("TwoTerm CUDA IQ prepared source generation is unavailable");
                if (!isGraphCaptureActive())
                {
                    // Multiple cold graph builders may query this same prepared
                    // engine. Publish once; no execution path enters this guard.
                    std::call_once(impl_->residual_iq_once, [&] {
                        NativeEmbeddingIQTables tables;
                        if (!prepareNativeEmbeddingTablesCUDA(cuda_device_id_, TensorType::IQ3_S, tables))
                            throw std::logic_error("TwoTerm CUDA IQ table binding requires cold source setup");
                        if (backend->deviceRuntimeGeneration(cuda_device_id_) != generation)
                            throw std::logic_error("TwoTerm IQ backend generation changed during cold binding");
                        impl_->residual_iq_tables = tables;
                        impl_->residual_iq_generation.store(generation, std::memory_order_release);
                    });
                }
                // Capture never waits on cold setup or attempts table binding.
                // Acquire also makes the immutable pointer view safe to read.
                if (impl_->residual_iq_generation.load(std::memory_order_acquire) != generation)
                    throw std::logic_error("TwoTerm CUDA IQ declaration requires its original cold generation");
            }
            return gpuQ8ResidualCorrectionWorkspaceRequirements(m, n, k);
        }

        void CUDAQuantisedGemmKernel::multiply_q8_residual_corrected(const TensorBase *input,
                                                                     TensorBase *output, DeviceRowRange rows,
                                                                     int n, int k,
                                                                     DeviceWorkspaceManager *workspace)
        {
            validateQ8ResidualCorrectionGeometry(rows.physicalRows(), n, k);
            const DeviceId target = DeviceId::cuda(cuda_device_id_);
            if (!workspace || workspace->device() != target || !input || !output || input == output ||
                input->native_type() != TensorType::FP32 || output->native_type() != TensorType::FP32 ||
                output->isMapped() || n != static_cast<int>(N_) || k != static_cast<int>(K_) ||
                !weights_converted())
                throw std::invalid_argument("Two-term CUDA Q8 requires prepared FP32 tensor operands, exact "
                                            "participant workspace and immutable native weights");
            validateQ8ResidualTensorCapacities(rows.physicalRows(), n, k, input->numel(), output->numel());
            void *stream = gpu_stream_;
            if (!stream)
                throw std::invalid_argument("Two-term CUDA Q8 requires its exact producer stream");
            if (q8ResidualNeedsIQTables(impl_->native_codebook_id))
            {
                auto *backend = getCUDABackend();
                const auto generation = impl_->residual_iq_generation.load(std::memory_order_acquire);
                if (!backend || !generation || backend->deviceRuntimeGeneration(cuda_device_id_) != generation)
                    throw std::logic_error("TwoTerm CUDA IQ execution requires its original cold prepared generation");
            }
            DeviceNativeQuantisedMatrixDesc weights;
            if (!exportNativeQuantisedMatrixDesc(weights))
                throw std::logic_error("Prepared two-term CUDA Q8 source export failed");
            (void)requireQ8ResidualNativeMatrix(weights, rows.physicalRows(), n, k);
            TransferEngine::requireDeviceInput(const_cast<TensorBase *>(input), target, stream);
            TransferEngine::requireDeviceOutput(output, target, stream);
            const auto values = static_cast<std::size_t>(rows.physicalRows()) * k,
                       scales = values / 32 * sizeof(float);
            const auto requireBank = [&](const std::string &name, std::size_t bytes) -> void * {
                auto *pointer = workspace->getBuffer(name);
                if (!pointer || workspace->getBufferSize(name) < bytes)
                    throw std::logic_error(
                        "Two-term CUDA Q8 invocation lacks an admitted named activation bank");
                return pointer;
            };
            cudaQ8ResidualCorrectedProjection(
                {weights, rows, Q8ResidualQuantizerPolicy::CUDAFloatScaleNativeReciprocal,
                 static_cast<const float *>(input->gpu_data_ptr()),
                 static_cast<float *>(output->gpu_data_ptr()),
                 static_cast<signed char *>(requireBank(kGPUProjectionPrimaryQ8, values)),
                 static_cast<signed char *>(requireBank(kGPUProjectionResidualQ8, values)),
                 static_cast<float *>(requireBank(kGPUProjectionPrimaryQ8Scales, scales)),
                 static_cast<float *>(requireBank(kGPUProjectionResidualQ8Scales, scales))},
                stream, impl_->residual_iq_tables);
            publishCUDATensorWrite(*output, cuda_device_id_, stream);
        }

        /** @copydoc ITensorGemm::multiply_hc_down_projection */
        bool CUDAQuantisedGemmKernel::multiply_hc_down_projection(const HCDownProjectionInput& input,
            TensorBase* output,int n,int k,DeviceWorkspaceManager* workspace,const HCDownOutputPublication* output_publication)
        {
            const auto target=DeviceId::cuda(cuda_device_id_);
            (void)ExplicitGPUStream(gpu_stream_);
            if(!workspace||workspace->device()!=target||!workspace->isAllocated()||!output||output->isMapped()||
                input.normalized.native_type()!=TensorType::FP32||output->native_type()!=TensorType::FP32||
                &input.normalized==output||n!=static_cast<int>(N_)||k!=static_cast<int>(K_)||k<=0||k%32||
                input.normalized.numel()<static_cast<std::size_t>(k)||output->numel()<static_cast<std::size_t>(n))
                throw std::invalid_argument("HC-down publication requires original prepared plain ordinary M1 operands");
            if(output_publication)
                throw std::logic_error("HC-down reducer-output publication requires its separately installed typed implementation");
            DeviceNativeQuantisedMatrixDesc weights;
            if(!inspectPreparedNativeQuantisedMatrixDesc(weights))
                throw std::logic_error("HC-down publication requires its original already-prepared native source");
            (void)requireQ8ResidualNativeMatrix(weights,1,n,k);
            TransferEngine::requireDeviceInput(const_cast<TensorBase*>(&input.normalized),target,gpu_stream_);
            TransferEngine::requireDeviceOutput(output,target,gpu_stream_);
            auto* d_A_int8=static_cast<int8_t*>(workspace->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            auto* blockscales=static_cast<float*>(workspace->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            if(!d_A_int8||!blockscales||workspace->getBufferSize(GemmWorkspaceBuffers::QUANT_A)<static_cast<std::size_t>(k)||
                workspace->getBufferSize(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE)<static_cast<std::size_t>(k/32)*sizeof(float))
                throw std::logic_error("HC-down publication lost its original input scratch banks");
            if(input.publication) {
                input.publication->requireRead(input.normalized,*output,workspace,gpu_stream_);
                if(input.publication->codes()!=d_A_int8||input.publication->scales()!=blockscales)
                    throw std::logic_error("HC-down publication changed the original input bank binding");
            } else {
                if(!cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                    static_cast<const float*>(input.normalized.gpu_data_ptr()),d_A_int8,blockscales,1,k,cuda_device_id_,gpu_stream_))
                    return false;
            }
            if(!useCanonicalM1Decode())throw std::logic_error("HC-down SingleQ8 requires its original canonical CUDA M1 program");
            // The existing canonical method consumes the original explicit workspace.
            // Restore that borrowed host binding on every return/exception path.
            struct WorkspaceScope {
                DeviceWorkspaceManager*& slot;DeviceWorkspaceManager* previous;
                ~WorkspaceScope(){slot=previous;}
            } scope{workspace_,workspace_};
            workspace_=workspace;
            const bool success=multiply_quantized_m1_decode_gemv(d_A_int8,blockscales,
                static_cast<float*>(output->gpu_data_ptr()),nullptr,n,k,1.f,0.f,gpu_stream_);
            if(!success)return false;
            if(input.publication)input.publication->consumeRead();
            publishCUDATensorWrite(*output,cuda_device_id_,gpu_stream_);
            return true;
        }

        /** @brief Retain original native source admission while fusing HC input publication. */
        void CUDAQuantisedGemmKernel::multiply_q8_residual_corrected(HCResidualDownInput hc,
                                                                     TensorBase *output, DeviceRowRange rows,
                                                                     int n, int k,
                                                                     DeviceWorkspaceManager *workspace)
        {
            if(hc.prepublished)throw std::invalid_argument("HC reducer publication requires its original ROCm participant");
            const auto*input=&hc.raw;auto*activated=&hc.activated;
            validateHCResidualDownRows(rows,rows.physicalRows());
            validateQ8ResidualCorrectionGeometry(rows.physicalRows(), n, k);
            const DeviceId target = DeviceId::cuda(cuda_device_id_);
            if (!workspace || workspace->device() != target || !input || !output || input == output ||
                input->native_type() != TensorType::FP32 || output->native_type() != TensorType::FP32 ||
                output->isMapped() || n != static_cast<int>(N_) || k != static_cast<int>(K_) ||
                !weights_converted())
                throw std::invalid_argument("Two-term CUDA Q8 requires prepared FP32 tensor operands, exact "
                                            "participant workspace and immutable native weights");
            validateQ8ResidualTensorCapacities(rows.physicalRows(), n, k, input->numel(), output->numel());
            void *stream = gpu_stream_;
            if (!stream)
                throw std::invalid_argument("Two-term CUDA Q8 requires its exact producer stream");
            if (q8ResidualNeedsIQTables(impl_->native_codebook_id))
            {
                auto *backend = getCUDABackend();
                const auto generation = impl_->residual_iq_generation.load(std::memory_order_acquire);
                if (!backend || !generation || backend->deviceRuntimeGeneration(cuda_device_id_) != generation)
                    throw std::logic_error("TwoTerm CUDA IQ execution requires its original cold prepared generation");
            }
            DeviceNativeQuantisedMatrixDesc weights;
            if (!exportNativeQuantisedMatrixDesc(weights))
                throw std::logic_error("Prepared two-term CUDA Q8 source export failed");
            (void)requireQ8ResidualNativeMatrix(weights, rows.physicalRows(), n, k);
            TransferEngine::requireDeviceInput(const_cast<TensorBase *>(input), target, stream);
            if(activated==output||activated->native_type()!=TensorType::FP32||activated->isMapped()||
               activated->numel()<static_cast<std::size_t>(rows.physicalRows())*k)
                throw std::invalid_argument("HC GPU requires its retained prepared FP32 activation output");
            TransferEngine::requireDeviceOutput(activated,target,stream);
            TransferEngine::requireDeviceOutput(output, target, stream);
            if(hc.short_k_read) {
                const auto& read=*hc.short_k_read;
                if(read.normalized.native_type()!=TensorType::FP32||read.mixed.native_type()!=TensorType::FP32||
                   read.mixed.isMapped()||rows.physicalRows()!=1||n%4||
                   read.normalized.numel()<static_cast<std::size_t>(n)||read.mixed.numel()<static_cast<std::size_t>(n/4))
                    throw std::invalid_argument("HC short-K read requires complete original M1 FP32 branch/mixed operands");
                TransferEngine::requireDeviceInput(const_cast<TensorBase*>(&read.normalized),target,stream);
                TransferEngine::requireDeviceOutput(&read.mixed,target,stream);
            }
            const auto values = static_cast<std::size_t>(rows.physicalRows()) * k,
                       scales = values / 32 * sizeof(float);
            const auto requireBank = [&](const std::string &name, std::size_t bytes) -> void * {
                auto *pointer = workspace->getBuffer(name);
                if (!pointer || workspace->getBufferSize(name) < bytes)
                    throw std::logic_error(
                        "Two-term CUDA Q8 invocation lacks an admitted named activation bank");
                return pointer;
            };
            const GPUHCResidualDownPublication publication{
                {weights, rows, Q8ResidualQuantizerPolicy::CUDAFloatScaleNativeReciprocal,
                 static_cast<const float *>(input->gpu_data_ptr()),
                 static_cast<float *>(output->gpu_data_ptr()),
                 static_cast<signed char *>(requireBank(kGPUProjectionPrimaryQ8, values)),
                 static_cast<signed char *>(requireBank(kGPUProjectionResidualQ8, values)),
                 static_cast<float *>(requireBank(kGPUProjectionPrimaryQ8Scales, scales)),
                 static_cast<float *>(requireBank(kGPUProjectionResidualQ8Scales, scales))},
                 static_cast<float*>(activated->gpu_data_ptr())};
            if(hc.short_k_read) {
                const auto& read=*hc.short_k_read;
                cudaHCResidualShortKReadQ8Projection({publication,
                    static_cast<const float*>(read.normalized.gpu_data_ptr()),
                    static_cast<float*>(read.mixed.gpu_data_ptr())},stream);
                publishCUDATensorWrite(read.mixed, cuda_device_id_, stream);
            } else cudaHCResidualDownQ8Projection(publication,stream,impl_->residual_iq_tables);
            publishCUDATensorWrite(*activated, cuda_device_id_, stream);
            publishCUDATensorWrite(*output, cuda_device_id_, stream);
        }

        bool CUDAQuantisedGemmKernel::exportNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out)
        {
            out = {};
            try
            {
                ensureWeightsConverted();
            }
            catch (const std::exception &ex)
            {
                LOG_DEBUG("[CUDAQuantisedGemmKernel] Cannot export native-quantised descriptor: " << ex.what());
                return false;
            }

            return inspectPreparedNativeQuantisedMatrixDesc(out);
        }

        /** @copydoc ITensorGemm::inspectPreparedNativeQuantisedMatrixDesc */
        bool CUDAQuantisedGemmKernel::inspectPreparedNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out) const
        {
            out = {};
            if (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales ||
                N_ == 0 || K_ == 0 || impl_->native_blocks_per_row == 0 ||
                !nativeQuantisedPrefillSupportsCodebook(impl_->native_codebook_id))
            {
                return false;
            }

            out.payload = impl_->d_weights_native_quantised;
            out.scales = impl_->d_weights_native_scales;
            out.mins = impl_->d_weights_native_mins;
            out.emins = impl_->d_weights_native_emins;
            out.metadata_layout = impl_->native_metadata_layout;
            out.n = static_cast<int>(N_);
            out.k = static_cast<int>(K_);
            out.blocks_per_row = impl_->native_blocks_per_row;
            out.codebook_id = impl_->native_codebook_id;
            out.allocation_payload_bytes_per_block =
                impl_->native_allocation_format.payload_bytes_per_block;
            out.allocation_has_mins = static_cast<uint8_t>(
                impl_->native_allocation_format.has_mins);
            out.allocation_has_emins = static_cast<uint8_t>(
                impl_->native_allocation_format.has_emins);
            out.source_codebook_id = impl_->native_source_identity.codebook_id;
            out.source_is_superblock = static_cast<uint8_t>(
                impl_->native_source_identity.is_superblock);
            out.source_identity_present = static_cast<uint8_t>(
                impl_->native_source_identity.present);
            return out.valid();
        }

        bool CUDAQuantisedGemmKernel::exportNativeQuantisedSourceIdentity(
            NativeQuantisedSourceIdentity &out) const
        {
            if (!impl_ || !impl_->native_source_identity.present)
            {
                out = {};
                return false;
            }
            out = impl_->native_source_identity;
            return native_quantised_formats::forSourceIdentity(
                       out.codebook_id, out.is_superblock) != nullptr;
        }

        CUDAQuantisedGemmKernel::CUDAQuantisedGemmKernel(CUDAQuantisedGemmKernel &&other) noexcept
            : weights_(other.weights_),
              packed_(other.packed_),
              lifetime_owner_(std::move(other.lifetime_owner_)),
              cuda_device_id_(other.cuda_device_id_),
              N_(other.N_),
              K_(other.K_),
              weights_converted_(other.weights_converted_),
              owns_weight_memory_(other.owns_weight_memory_),
              impl_(std::move(other.impl_))
        {
            other.weights_ = nullptr;
            other.packed_ = nullptr;
            other.weights_converted_ = false;
            other.owns_weight_memory_ = false;
        }

        CUDAQuantisedGemmKernel &CUDAQuantisedGemmKernel::operator=(CUDAQuantisedGemmKernel &&other) noexcept
        {
            if (this != &other)
            {
                weights_ = other.weights_;
                packed_ = other.packed_;
                lifetime_owner_ = std::move(other.lifetime_owner_);
                cuda_device_id_ = other.cuda_device_id_;
                N_ = other.N_;
                K_ = other.K_;
                weights_converted_ = other.weights_converted_;
                owns_weight_memory_ = other.owns_weight_memory_;
                impl_ = std::move(other.impl_);

                other.weights_ = nullptr;
                other.packed_ = nullptr;
                other.weights_converted_ = false;
                other.owns_weight_memory_ = false;
            }
            return *this;
        }

        std::unique_ptr<ITensorGemm::VerifierKernelModeScope>
        CUDAQuantisedGemmKernel::beginVerifierDecodeEquivalentScope(
            std::optional<DeviceRowRange> rows)
        {
            return std::make_unique<ScopedNativeQuantisedDecodeEquivalentDispatch>(rows);
        }

        std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>
        CUDAQuantisedGemmKernel::beginOutputPartitionEquivalenceScope(
            int actual_output_columns,
            int serial_partition_columns)
        {
            if (actual_output_columns <= 0 ||
                serial_partition_columns <= 0 ||
                actual_output_columns != static_cast<int>(N_) ||
                serial_partition_columns > actual_output_columns)
            {
                throw std::invalid_argument(
                    "[CUDAQuantisedGemmKernel] Invalid replicated-output serial partition contract");
            }
            return std::make_unique<ScopedNativeQuantisedSerialPartition>(
                serial_partition_columns);
        }

        std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>
        CUDAQuantisedGemmKernel::beginOriginalOutputSliceScope(const OriginalOutputSlice &slice)
        {
            slice.require(this, static_cast<int>(N_), static_cast<int>(K_));
            if (slice.device() != DeviceId::cuda(cuda_device_id_))
                throw std::invalid_argument("Original output slice belongs to a foreign CUDA endpoint");
            if (!impl_ || !(impl_->d_weights_native_quantised && impl_->d_weights_native_scales) ||
                !impl_->native_source_identity.present)
                throw std::invalid_argument("Original output slice requires ready source-authenticated native quantized weights");
            return std::make_unique<ScopedNativeQuantisedSerialPartition>(slice.policyColumns());
        }

        // =====================================================================
        // Weight conversion: Any quantized format → INT8 + scales
        // =====================================================================

        void CUDAQuantisedGemmKernel::ensureWeightsConverted()
        {
            LOG_TRACE("[CUDAQuantisedGemmKernel::ensureWeightsConverted] Entry: N_=" << N_ << " K_=" << K_
                                                                                     << " weights_converted_=" << weights_converted_
                                                                                     << " d_native_quantised=" << (impl_ ? (void *)impl_->d_weights_native_quantised : nullptr)
                                                                                     << " d_native_scales=" << (impl_ ? (void *)impl_->d_weights_native_scales : nullptr));
            if (weights_converted_)
            {
                return;
            }

            // Pre-packed path: upload from CUDAPackedWeights
            if (packed_)
            {
                std::lock_guard<std::mutex> lock(packed_->upload_mutex);

                auto upload_it = packed_->device_uploads.find(cuda_device_id_);
                if (upload_it == packed_->device_uploads.end())
                {
                    CUDAPackedWeights::DeviceUpload upload;

                    // NativeQuantised is the only CUDA GEMM path.
                    // No Int8Expanded or TC-blocked weights are uploaded.
                    static std::once_flag vnni_only_once;
                    std::call_once(vnni_only_once, [&]()
                                   { LOG_DEBUG("[CUDAQuantisedGemmKernel] NativeQuantised-only mode (codebook "
                                               << static_cast<int>(packed_->native_codebook_id) << ")"); });

                    if (!uploadNativePackedWeights(*packed_, upload, cuda_device_id_))
                    {
                        throw std::runtime_error("[CUDAQuantisedGemmKernel] Failed to upload pre-packed native buffers");
                    }

                    auto emplaced = packed_->device_uploads.emplace(cuda_device_id_, upload);
                    upload_it = emplaced.first;
                }

                const auto &upload = upload_it->second;
                packed_->d_native_quantised = upload.d_native_quantised;
                packed_->d_native_scales = upload.d_native_scales;
                packed_->d_native_mins = upload.d_native_mins;
                packed_->d_native_emins = upload.d_native_emins;
                packed_->cuda_device_id = cuda_device_id_;
                packed_->uploaded = true;

                impl_->d_weights_native_quantised = upload.d_native_quantised;
                impl_->d_weights_native_scales = upload.d_native_scales;
                impl_->d_weights_native_mins = upload.d_native_mins;
                impl_->d_weights_native_emins = upload.d_native_emins;
                impl_->native_codebook_id = packed_->native_codebook_id;
                impl_->native_blocks_per_row = packed_->native_blocks_per_row;
                impl_->native_source_identity = packed_->native_source_identity;
                weights_converted_ = true;

                // Release host-side packing buffers — data is now on GPU.
                // This saves ~2× the quantized weight size of host memory.
                // Only safe when this packed_ won't be uploaded to additional devices;
                // we check device_uploads.size() == 1 as a proxy (TP shards have
                // separate packed_ per shard, so this is typically the only device).
                if (packed_->device_uploads.size() <= 1)
                {
                    const size_t freed_bytes =
                        packed_->native_quantised.capacity() +
                        packed_->native_scales.capacity() * sizeof(uint16_t) +
                        packed_->native_mins.capacity() * sizeof(uint16_t) +
                        packed_->native_emins.capacity() * sizeof(uint32_t);
                    packed_->native_quantised.clear();
                    packed_->native_quantised.shrink_to_fit();
                    packed_->native_scales.clear();
                    packed_->native_scales.shrink_to_fit();
                    packed_->native_mins.clear();
                    packed_->native_mins.shrink_to_fit();
                    packed_->native_emins.clear();
                    packed_->native_emins.shrink_to_fit();
                    if (freed_bytes > 0)
                    {
                        LOG_DEBUG("[CUDAQuantisedGemmKernel] Released host packing buffers: "
                                  << (freed_bytes / (1024 * 1024)) << " MB");
                    }
                }

                LOG_DEBUG("[CUDAQuantisedGemmKernel] Using cached pre-packed weights on CUDA:" << cuda_device_id_);
                return;
            }

            // Legacy path: convert from raw tensor
            LOG_DEBUG("[CUDAQuantisedGemmKernel] Converting weights to INT8 (legacy path)...");

            if (!weights_)
            {
                throw std::runtime_error("[CUDAQuantisedGemmKernel] No weights or packed data available");
            }

            // Get dequantized FP32 from tensor
            const float *h_weights_fp32 = weights_->data();
            if (!h_weights_fp32)
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Failed to get FP32 data from weight tensor");
            }

            // DEBUG: Print first few weight values to verify slicing
            if (N_ == 64 && K_ == 896) // This is the K weight shape for LOCAL TP
            {
                LOG_DEBUG("[CUDAQuantisedGemmKernel DEBUG] K weight N=" << N_ << " K=" << K_
                                                                        << " device=" << cuda_device_id_
                                                                        << " first 5 weights[0]: " << h_weights_fp32[0] << ", "
                                                                        << h_weights_fp32[1] << ", " << h_weights_fp32[2] << ", "
                                                                        << h_weights_fp32[3] << ", " << h_weights_fp32[4]);
            }

            CUDAPackedWeights legacy_packed;
            if (!packWeightsToCUDA(weights_, legacy_packed))
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Failed to pack converted weights");
            }

            // Upload native quantised weights to device (NativeQuantised-only, no Int8Expanded upload)
            if (!uploadNativePackedWeights(legacy_packed, legacy_packed.device_uploads[cuda_device_id_], cuda_device_id_))
            {
                throw std::runtime_error("[CUDAQuantisedGemmKernel] Failed to upload converted native buffers");
            }

            impl_->d_weights_native_quantised = legacy_packed.device_uploads[cuda_device_id_].d_native_quantised;
            impl_->d_weights_native_scales = legacy_packed.device_uploads[cuda_device_id_].d_native_scales;
            impl_->d_weights_native_mins = legacy_packed.device_uploads[cuda_device_id_].d_native_mins;
            impl_->d_weights_native_emins = legacy_packed.device_uploads[cuda_device_id_].d_native_emins;
            impl_->native_codebook_id = legacy_packed.native_codebook_id;
            impl_->native_blocks_per_row = legacy_packed.native_blocks_per_row;
            impl_->native_source_identity = legacy_packed.native_source_identity;

            weights_converted_ = true;
            LOG_DEBUG("[CUDAQuantisedGemmKernel] Weight conversion complete (legacy)");
        }

        void CUDAQuantisedGemmKernel::validateWorkspace() const
        {
            // Kernels REQUIRE workspace - no internal buffer allocation
            if (!hasWorkspace())
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Workspace not bound. Kernels require pre-allocated "
                    "workspace buffers via bindWorkspace(). Call bindWorkspace() with a "
                    "DeviceWorkspaceManager that has allocated the buffers from getWorkspaceRequirements().");
            }

            // Validate required buffers exist
            if (!workspace_->hasBuffer(GemmWorkspaceBuffers::QUANT_A))
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Workspace missing required buffer: " +
                    std::string(GemmWorkspaceBuffers::QUANT_A));
            }
            if (!workspace_->hasBuffer(GemmWorkspaceBuffers::SCALES_A))
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Workspace missing required buffer: " +
                    std::string(GemmWorkspaceBuffers::SCALES_A));
            }
            if (!workspace_->hasBuffer(GemmWorkspaceBuffers::ACC_INT32))
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Workspace missing required buffer: " +
                    std::string(GemmWorkspaceBuffers::ACC_INT32));
            }
            if (!workspace_->hasBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE))
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Workspace missing required buffer: " +
                    std::string(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            }
            if (!workspace_->hasBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE))
            {
                throw std::runtime_error(
                    "[CUDAQuantisedGemmKernel] Workspace missing required buffer: " +
                    std::string(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE));
            }

            LOG_TRACE("[CUDAQuantisedGemmKernel::validateWorkspace] Workspace validated"
                      << " A_int8=" << workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A)
                      << " scales_A=" << workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A)
                      << " scales_A_blockwise=" << workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE)
                      << " sums_A_blockwise=" << workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE)
                      << " C_int32=" << workspace_->getBuffer(GemmWorkspaceBuffers::ACC_INT32));

            if (!impl_->prefill_ctx)
            {
                impl_->prefill_ctx = cudaPrefillContext_create(cuda_device_id_);
            }
            if (!impl_->gemv_ctx)
            {
                impl_->gemv_ctx = cudaGemvContext_create(cuda_device_id_);
            }
            if (impl_->gemv_ctx)
            {
                if (!workspace_->hasBuffer(
                        GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS))
                {
                    throw std::runtime_error(
                        "[CUDAQuantisedGemmKernel] Workspace is missing the "
                        "required persistent serial/grouped KPAR arena: " +
                        std::string(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
                }

                auto *kpar_partials = static_cast<float *>(
                    workspace_->getBuffer(
                        GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS));
                const size_t kpar_partials_bytes =
                    workspace_->getBufferSize(
                        GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS);
                if (!kpar_partials || kpar_partials_bytes == 0)
                {
                    throw std::runtime_error(
                        "[CUDAQuantisedGemmKernel] Persistent serial/grouped "
                        "KPAR arena has no device storage");
                }

                cudaGemvContext_bindWorkspace(
                    impl_->gemv_ctx,
                    kpar_partials,
                    kpar_partials_bytes);
            }
            if (impl_->prefill_ctx)
            {
                float *canonical_kpart_partials = nullptr;
                size_t canonical_kpart_partials_bytes = 0;
                if (workspace_->hasBuffer(
                        GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS))
                {
                    canonical_kpart_partials = static_cast<float *>(
                        workspace_->getBuffer(
                            GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS));
                    canonical_kpart_partials_bytes = workspace_->getBufferSize(
                        GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS);
                }

                cudaPrefillContext_bindWorkspace(
                    impl_->prefill_ctx,
                    canonical_kpart_partials,
                    canonical_kpart_partials_bytes);
            }
        }

        void CUDAQuantisedGemmKernel::bindConcurrentNativePrefillScratch(
            int m,
            int n,
            int k,
            int stream_idx) const
        {
            if (!impl_ || !impl_->prefill_ctx || !workspace_ || m <= 1)
                return;

            size_t canonical_kpart_bytes = 0;
            int planned_k_partitions = 1;
            if (!cudaNativeQuantisedPrefill_getWorkspacePlan(
                    impl_->native_codebook_id,
                    m,
                    n,
                    k,
                    cuda_device_id_,
                    &canonical_kpart_bytes,
                    &planned_k_partitions))
            {
                return;
            }

            canonical_kpart_bytes = std::max(
                canonical_kpart_bytes,
                paddedCanonicalKpartBytes(m, n, planned_k_partitions));
            if (canonical_kpart_bytes == 0)
                return;

            if (stream_idx < 0 || stream_idx >= kCudaConcurrentPrefillWorkspaceSlots)
            {
                throw std::runtime_error(
                    "[ConcurrentPrefill] NativeQuantised scratch stream slot " +
                    std::to_string(stream_idx) + " is outside the declared workspace slot range");
            }

            void *buffer = workspace_->getBuffer(
                GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS);
            const size_t total_bytes = workspace_->getBufferSize(
                GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS);
            const AlignedWorkspaceSlices slices(
                total_bytes, kCudaConcurrentPrefillWorkspaceSlots, alignof(float));
            const size_t slot_bytes = slices.strideBytes();
            const size_t required_total =
                canonical_kpart_bytes *
                static_cast<size_t>(kCudaConcurrentPrefillWorkspaceSlots);
            if (!buffer || total_bytes < required_total ||
                slot_bytes < canonical_kpart_bytes)
            {
                throw std::runtime_error(
                    "[ConcurrentPrefill] canonical public-M1 K-partition "
                    "workspace is missing or undersized: need total " +
                    std::to_string(required_total) + " bytes (" +
                    std::to_string(canonical_kpart_bytes) +
                    " per slot), have " + std::to_string(total_bytes) +
                    " [M=" + std::to_string(m) +
                    ", N=" + std::to_string(n) +
                    ", K=" + std::to_string(k) +
                    ", codebook=" + std::to_string(static_cast<int>(
                        impl_->native_codebook_id)) +
                    ", k_partitions=" + std::to_string(planned_k_partitions) +
                    ", stream_idx=" + std::to_string(stream_idx) +
                    ", slots=" + std::to_string(
                        kCudaConcurrentPrefillWorkspaceSlots) + "]");
            }
            auto *canonical_kpart_ptr = reinterpret_cast<float *>(
                slices.slice(buffer, stream_idx, canonical_kpart_bytes).data());

            cudaPrefillContext_bindWorkspace(
                impl_->prefill_ctx,
                canonical_kpart_ptr,
                slot_bytes);
        }

        void CUDAQuantisedGemmKernel::bindConcurrentNativeDecodeScratch(
            int m,
            int n,
            int k,
            int stream_idx,
            int projection_count) const
        {
            if (!impl_ || !impl_->gemv_ctx || !workspace_ || m <= 0)
                return;

            if (projection_count < 2)
            {
                throw std::runtime_error(
                    "[ConcurrentDecode] NativeQuantised GEMV projection count " +
                    std::to_string(projection_count) + " is outside the declared workspace slot range");
            }

            const int active_slots =
                std::min(projection_count, kCudaConcurrentDecodeWorkspaceSlots);

            if (stream_idx < 0 || stream_idx >= active_slots)
            {
                throw std::runtime_error(
                    "[ConcurrentDecode] NativeQuantised GEMV stream slot " +
                    std::to_string(stream_idx) + " is outside the declared workspace slot range");
            }

            const int rows = std::max(1, std::min(m, 4));
            const int k_groups = (k + 31) / 32;
            int required_partitions = k_groups;
            if (impl_ && (k % 32) == 0 && cuda_device_id_ >= 0)
            {
                const auto &inventory = cudaHardwareMetadata();
                if (static_cast<size_t>(cuda_device_id_) < inventory.size())
                {
                    const uint8_t policy_codebook = impl_->native_source_identity.present
                        ? canonicalDeviceVnniCodebookId(impl_->native_source_identity.codebook_id)
                        : impl_->native_codebook_id;
                    int uses_ordered_reducer = 1;
                    int planned_k_partitions = k_groups;
                    if (cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                            policy_codebook, n, k, inventory.at(cuda_device_id_).sm_count,
                            &uses_ordered_reducer, &planned_k_partitions))
                    {
                        required_partitions = uses_ordered_reducer == 0
                            ? 0
                            : std::max(1, std::min(k_groups, planned_k_partitions));
                    }
                }
            }
            const size_t required_bytes =
                static_cast<size_t>(required_partitions) * static_cast<size_t>(rows) *
                static_cast<size_t>(n) * sizeof(float);
            if (required_bytes == 0)
                return;

            float *partials = nullptr;
            size_t slot_bytes = 0;
            if (stream_idx == 0)
            {
                void *buffer = workspace_->getBuffer(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS);
                slot_bytes = workspace_->getBufferSize(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS);
                if (!buffer || slot_bytes < required_bytes)
                {
                    throw std::runtime_error(
                        "[ConcurrentDecode] " +
                        std::string(GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS) +
                        " workspace is missing or undersized for stream slot 0: need " +
                        std::to_string(required_bytes) + " bytes, have " +
                        std::to_string(slot_bytes));
                }
                partials = static_cast<float *>(buffer);
            }
            else
            {
                void *buffer = workspace_->getBuffer(
                    GemmWorkspaceBuffers::CUDA_CONCURRENT_DECODE_GEMV_KPAR_PARTIALS);
                const size_t total_bytes = workspace_->getBufferSize(
                    GemmWorkspaceBuffers::CUDA_CONCURRENT_DECODE_GEMV_KPAR_PARTIALS);
                const int extra_slots = active_slots - 1;
                // Other stages may enlarge this shared name using a different
                // stream count. Partition complete FP32 elements, preserving
                // alignment without allocating or disabling side streams.
                const AlignedWorkspaceSlices slices(
                    total_bytes, extra_slots, alignof(float));
                slot_bytes = slices.strideBytes();
                if (!buffer || slot_bytes < required_bytes ||
                    stream_idx > extra_slots)
                {
                    throw std::runtime_error(
                        "[ConcurrentDecode] " +
                        std::string(GemmWorkspaceBuffers::CUDA_CONCURRENT_DECODE_GEMV_KPAR_PARTIALS) +
                        " workspace is missing or undersized for stream slot " +
                        std::to_string(stream_idx) + ": need " +
                        std::to_string(required_bytes) + " bytes, have " +
                        std::to_string(slot_bytes));
                }

                partials = reinterpret_cast<float *>(
                    slices.slice(buffer, stream_idx - 1, required_bytes).data());
            }

            cudaGemvContext_bindWorkspace(
                impl_->gemv_ctx,
                partials,
                slot_bytes);
        }

        // =====================================================================
        // ITensorGemm interface - multiply_tensor() PRIMARY ENTRY POINT
        // =====================================================================

        bool CUDAQuantisedGemmKernel::multiply_tensor(
            const TensorBase *A, TensorBase *C,
            bool transpose_B,
            float alpha, float beta,
            const TensorBase *bias,
            const IMPIContext *mpi_ctx,
            int device_idx,
            DeviceWorkspaceManager *workspace,
            int activation_row_offset)
        {
            (void)bias; // TODO: Implement bias support
            if (!A || !C)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_tensor] Null input or output tensor");
                return false;
            }

            int m = static_cast<int>(A->rows());
            int n = static_cast<int>(N_);
            int k = static_cast<int>(K_);

            return multiply_tensor(A, C, m, n, k, transpose_B, alpha, beta, bias, mpi_ctx, device_idx, workspace, activation_row_offset);
        }

        bool CUDAQuantisedGemmKernel::multiply_tensor(
            const TensorBase *A, TensorBase *C,
            int m, int n, int k,
            bool /*transpose_B*/,
            float alpha, float beta,
            const TensorBase *bias,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/,
            DeviceWorkspaceManager *workspace,
            int activation_row_offset)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            // Use passed workspace if provided, otherwise fall back to bound workspace
            DeviceWorkspaceManager *effective_ws = workspace ? workspace : workspace_;
            if (effective_ws != workspace_)
            {
                // Temporarily use passed workspace for this call
                DeviceWorkspaceManager *saved_ws = workspace_;
                workspace_ = effective_ws;
                bool result = multiply_tensor_impl(A, C, m, n, k, alpha, beta, bias, activation_row_offset);
                workspace_ = saved_ws;
                return result;
            }
            return multiply_tensor_impl(A, C, m, n, k, alpha, beta, bias, activation_row_offset);
        }

        bool CUDAQuantisedGemmKernel::multiply_tensor_impl(
            const TensorBase *A, TensorBase *C,
            int m, int n, int k,
            float alpha, float beta,
            const TensorBase *bias,
            int activation_row_offset)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            if (!A || !C)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_tensor] Null input or output tensor");
                return false;
            }

            // Coherence handled automatically by DeviceGraphExecutor

            // Ensure weights are converted
            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");

            /*
             * Tensor-level calls may need a final device-to-device copy when
             * logits or other outputs are backed by host-mapped memory.  Keep
             * that post-GEMM copy on the same explicit stream captured before
             * any child GEMM can race with request-scoped dynamic-state reset.
             */
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_tensor] "
                          "CUDA tensor GEMM requires an explicit CUDA stream");
                return false;
            }

            /*
             * Tensor kernels never own placement. The graph executor or a
             * direct-kernel harness prepares storage first; this boundary only
             * validates exact residency and joins the producer event.
             */
            const DeviceId target_device = DeviceId::cuda(cuda_device_id_);
            TransferEngine::requireDeviceInput(
                const_cast<TensorBase *>(A),
                target_device,
                execution_stream);
            if (beta != 0.0f)
                TransferEngine::requireDeviceInput(
                    C, target_device, execution_stream);
            else
                TransferEngine::requireDeviceOutput(
                    C, target_device, execution_stream);

            // Type dispatch based on A and C types
            TensorType a_type = A->native_type();
            TensorType c_type = C->native_type();

            // =================================================================
            // MAPPED OUTPUT REDIRECT: Detect host-mapped FP32 output memory.
            // Mapped memory (used for logits) causes PCIe-speed scattered writes
            // (~12 GB/s) instead of HBM-speed writes (~900 GB/s on RTX 3090).
            // Fix: redirect kernel output to HBM workspace, then bulk DMA.
            // =================================================================
            const bool output_is_mapped = (c_type == TensorType::FP32) && C->isMapped();
            float *d_mapped_output = nullptr; // original mapped pointer for DMA copy

            if (a_type == TensorType::Q8_1 && c_type == TensorType::FP32)
            {
                // Q8_1 → FP32: Use Q8_1 blocks directly
                auto *q8_tensor = dynamic_cast<const Q8_1Tensor *>(A);
                if (!q8_tensor)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] Failed to cast A to Q8_1Tensor");
                    return false;
                }

                auto *fp32_tensor = dynamic_cast<FP32Tensor *>(C);
                if (!fp32_tensor)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] Failed to cast C to FP32Tensor");
                    return false;
                }

                // Get device pointers
                const Q8_1Block *d_A_q8 = static_cast<const Q8_1Block *>(q8_tensor->gpu_data_ptr());
                float *d_C = static_cast<float *>(fp32_tensor->gpu_data_ptr());

                if (!d_A_q8 || !d_C)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] A and C must be on GPU");
                    return false;
                }

                // Redirect mapped output to HBM workspace
                if (output_is_mapped)
                {
                    validateWorkspace();
                    d_mapped_output = d_C;
                    d_C = static_cast<float *>(workspace_->getBuffer(tempCFp32BufferName()));
                    static std::once_flag q8_mapped_once;
                    std::call_once(q8_mapped_once, [&]()
                                   { LOG_WARN("[CUDAQuantisedGemmKernel] Q8→FP32 MAPPED REDIRECT: M=" << m << " N=" << n
                                                                                                      << " mapped_ptr=" << d_mapped_output << " -> workspace=" << d_C
                                                                                                      << " (" << (static_cast<size_t>(m) * n * 4 / 1024) << " KB)"); });
                }

                bool success = multiply_q8_to_fp32(d_A_q8, d_C, m, n, k, alpha, beta);

                // Bulk DMA from HBM workspace to mapped output
                if (success && output_is_mapped)
                {
                    success = cudaQuantGemm_copyDeviceToDeviceAsync(
                        d_mapped_output, d_C,
                        static_cast<size_t>(m) * n,
                        cuda_device_id_, execution_stream);
                }
                if (success)
                    publishCUDATensorWrite(*C, cuda_device_id_, execution_stream);
                return success;
            }
            else if (a_type == TensorType::FP32 && c_type == TensorType::FP32)
            {
                // FP32 → FP32: Quantize activations on-the-fly
                const float *d_A = static_cast<const float *>(A->gpu_data_ptr());
                float *d_C = static_cast<float *>(C->gpu_data_ptr());

                if (!d_A || !d_C)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] A and C must be on GPU");
                    return false;
                }

                // Redirect mapped output to HBM workspace
                if (output_is_mapped)
                {
                    validateWorkspace();
                    d_mapped_output = d_C;
                    d_C = static_cast<float *>(workspace_->getBuffer(tempCFp32BufferName()));
                    static std::once_flag fp32_mapped_once;
                    std::call_once(fp32_mapped_once, [&]()
                                   { LOG_WARN("[CUDAQuantisedGemmKernel] FP32→FP32 MAPPED REDIRECT: M=" << m << " N=" << n
                                                                                                        << " mapped_ptr=" << d_mapped_output << " -> workspace=" << d_C
                                                                                                        << " (" << (static_cast<size_t>(m) * n * 4 / 1024) << " KB)"); });
                }

                // Apply activation row offset
                if (activation_row_offset > 0)
                {
                    d_A += static_cast<size_t>(activation_row_offset) * k;
                }

                // Extract bias pointer if present
                const float *d_bias = bias ? static_cast<const float *>(bias->gpu_data_ptr()) : nullptr;

                bool success;
                if (d_bias)
                {
                    success = multiply_fp32_to_fp32_with_bias(d_A, d_C, d_bias, m, n, k, alpha, beta);
                }
                else
                {
                    success = multiply_fp32_to_fp32(d_A, d_C, m, n, k, alpha, beta);
                }

                // Bulk DMA from HBM workspace to mapped output
                if (success && output_is_mapped)
                {
                    success = cudaQuantGemm_copyDeviceToDeviceAsync(
                        d_mapped_output, d_C,
                        static_cast<size_t>(m) * n,
                        cuda_device_id_, execution_stream);
                }
                if (success)
                    publishCUDATensorWrite(*C, cuda_device_id_, execution_stream);
                return success;
            }
            else if (a_type == TensorType::Q8_1 && c_type == TensorType::Q8_1)
            {
                // Q8_1 → Q8_1: Fused requantization
                auto *q8_A = dynamic_cast<const Q8_1Tensor *>(A);
                auto *q8_C = dynamic_cast<Q8_1Tensor *>(C);
                if (!q8_A || !q8_C)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] Failed to cast tensors");
                    return false;
                }

                const Q8_1Block *d_A_q8 = static_cast<const Q8_1Block *>(q8_A->gpu_data_ptr());
                Q8_1Block *d_C_q8 = static_cast<Q8_1Block *>(q8_C->gpu_data_ptr());

                bool success = multiply_q8_to_q8(d_A_q8, d_C_q8, m, n, k);
                if (success)
                    publishCUDATensorWrite(*C, cuda_device_id_, execution_stream);
                return success;
            }
            else if (a_type == TensorType::FP32 && c_type == TensorType::Q8_1)
            {
                // FP32 → Q8_1: Quantize input, fused requant output
                const float *d_A = static_cast<const float *>(A->gpu_data_ptr());
                auto *q8_C = dynamic_cast<Q8_1Tensor *>(C);
                if (!q8_C)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] Failed to cast C to Q8_1Tensor");
                    return false;
                }

                Q8_1Block *d_C_q8 = static_cast<Q8_1Block *>(q8_C->gpu_data_ptr());

                bool success = multiply_fp32_to_q8(d_A, d_C_q8, m, n, k);
                if (success)
                    publishCUDATensorWrite(*C, cuda_device_id_, execution_stream);
                return success;
            }
            else
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_tensor] Unsupported type combination: A="
                          << static_cast<int>(a_type) << ", C=" << static_cast<int>(c_type));
                return false;
            }
        }

        // =====================================================================
        // ITensorGemm interface - multiply_fused_tensor() for TensorBase API
        // =====================================================================

        bool CUDAQuantisedGemmKernel::multiply_fused_tensor(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k,
            const IMPIContext * /*mpi_ctx*/,
            DeviceWorkspaceManager *workspace)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            for (const auto &projection : projections)
            {
                projection.requireOriginalOutputSlice(k);
                auto original_scope = projection.beginOriginalOutputSliceScope();
            }

            // Use passed workspace if provided, otherwise fall back to bound workspace
            DeviceWorkspaceManager *effective_ws = workspace ? workspace : workspace_;
            if (effective_ws != workspace_)
            {
                // Temporarily use passed workspace for this call
                DeviceWorkspaceManager *saved_ws = workspace_;
                workspace_ = effective_ws;
                bool result = multiply_fused_tensor_impl(input, projections, m, k);
                workspace_ = saved_ws;
                return result;
            }
            return multiply_fused_tensor_impl(input, projections, m, k);
        }

        bool CUDAQuantisedGemmKernel::multiply_fused_verifier_rows_decode_equivalent(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k,
            const IMPIContext *mpi_ctx,
            DeviceWorkspaceManager *workspace)
        {
            if (m < 1)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel] grouped verifier projection requires M>=1, got M="
                          << m);
                return false;
            }
            auto decode_equivalent_dispatch = beginVerifierDecodeEquivalentScope();
            return multiply_fused_tensor(input, projections, m, k, mpi_ctx, workspace);
        }

        bool CUDAQuantisedGemmKernel::multiply_fused_tensor_impl(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            if (!input || projections.empty())
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Null input or empty projections");
                return false;
            }

            if (m <= 0 || k <= 0)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Invalid dimensions: m=" << m << " k=" << k);
                return false;
            }

            /*
             * Capture the caller's stream once for this fused transaction.  The
             * KernelFactory dynamic-state reset is request-scoped and may run
             * on a sibling LocalTP worker while this projection group is still
             * executing.  From this point on, decode-equivalent MTP publication
             * must use the captured stream value instead of rereading the
             * mutable gpu_stream_ member that resetDynamicState() clears.
             */
            void *execution_stream = gpu_stream_;

            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] "
                          "Fused CUDA projection launch requires an explicit CUDA stream");
                return false;
            }
            cudaQuantGemm_setDevice(cuda_device_id_);
            DeviceId target_device = DeviceId::cuda(cuda_device_id_);

            // Step 1: join the input producer to this exact fused stream.
            TransferEngine::requireDeviceInput(
                const_cast<TensorBase *>(input),
                target_device,
                execution_stream);

            auto publish_projection_outputs = [&]()
            {
                for (const auto &projection : projections)
                {
                    if (!projection.output)
                    {
                        throw std::logic_error(
                            "Successful CUDA fused projection has a null output tensor");
                    }
                    publishCUDATensorWrite(
                        *projection.output,
                        cuda_device_id_,
                        execution_stream);
                }
            };

            const float *d_input = nullptr;
            if (input->native_type() == TensorType::FP32)
            {
                auto *fp32_input = dynamic_cast<FP32Tensor *>(const_cast<TensorBase *>(input));
                if (!fp32_input)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Failed to cast input to FP32Tensor");
                    return false;
                }
                // Coherence handled automatically by DeviceGraphExecutor
                d_input = static_cast<const float *>(fp32_input->gpu_data_ptr());
                // NOTE: Don't log fp32_input->data() here - it triggers D2H transfer!
                LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Input GPU ptr=" << d_input);
            }
            else
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Unsupported input type: "
                          << static_cast<int>(input->native_type()));
                return false;
            }

            if (!d_input)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Input has no GPU data");
                return false;
            }

            const bool explicit_small_m_verifier =
                explicitSmallMVerifierScopeActive() && (m > 1 || countedVerifierRows(m));
            if (explicit_small_m_verifier)
            {
                LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M verifier GEMV path M="
                          << m << " projections=" << projections.size());

                if (!execution_stream)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M verifier GEMV path requires an explicit CUDA stream");
                    return false;
                }

                struct SmallMProjectionBinding
                {
                    CUDAQuantisedGemmKernel *kernel = nullptr;
                    float *output = nullptr;
                    const float *bias = nullptr;
                    int n = 0;
                    const char *name = nullptr;
                    const TensorProjectionDesc *projection = nullptr; ///< Borrowed immutable member through this call.
                };

                std::vector<SmallMProjectionBinding> bindings;
                bindings.reserve(projections.size());

                for (size_t i = 0; i < projections.size(); ++i)
                {
                    const auto &proj = projections[i];
                    auto original_scope = proj.beginOriginalOutputSliceScope();
                    if (!proj.kernel || !proj.output)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                  << i << " has null kernel or output");
                        return false;
                    }

                    auto *cuda_kernel = dynamic_cast<CUDAQuantisedGemmKernel *>(proj.kernel);
                    if (!cuda_kernel)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                  << i << " kernel is not CUDAQuantisedGemmKernel");
                        return false;
                    }

                    auto *fp32_output = dynamic_cast<FP32Tensor *>(proj.output);
                    if (!fp32_output)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                  << i << " output is not FP32Tensor");
                        return false;
                    }

                    float *d_output = static_cast<float *>(fp32_output->gpu_data_ptr());
                    if (!d_output)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                  << i << " output has no GPU data");
                        return false;
                    }

                    const float *d_bias = nullptr;
                    if (proj.bias)
                    {
                        const TensorBase *bias_tensor = proj.bias;
                        if (auto *slice = dynamic_cast<const TensorSlice *>(proj.bias))
                            bias_tensor = slice->inner();

                        auto *fp32_bias = dynamic_cast<FP32Tensor *>(const_cast<TensorBase *>(bias_tensor));
                        if (!fp32_bias)
                        {
                            LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                      << i << " bias is not FP32Tensor");
                            return false;
                        }

                        auto current_dev = fp32_bias->current_device();
                        if (current_dev.has_value() &&
                            current_dev->is_gpu() &&
                            current_dev.value() != target_device)
                        {
                            LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                      << i << " bias is on " << current_dev->to_string()
                                      << " but CUDA:" << cuda_device_id_ << " is required");
                            return false;
                        }
                        TransferEngine::requireDeviceInput(
                            fp32_bias, target_device, execution_stream);
                        d_bias = static_cast<const float *>(fp32_bias->gpu_data_ptr());
                    }

                    cuda_kernel->setGPUStream(execution_stream);
                    cuda_kernel->validateWorkspace();
                    cuda_kernel->ensureWeightsConverted();
                    if (!canUseNativeQuantisedBlockwise(cuda_kernel->impl_.get(), 1, k))
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M projection "
                                  << i << " does not support native-quantised decode-equivalent GEMV"
                                  << " codebook="
                                  << (cuda_kernel->impl_
                                          ? std::to_string(static_cast<int>(cuda_kernel->impl_->native_codebook_id))
                                          : std::string("unknown"))
                                  << " N=" << proj.n << " K=" << k);
                        return false;
                    }

                    bindings.push_back(SmallMProjectionBinding{
                        cuda_kernel,
                        d_output,
                        d_bias,
                        proj.n,
                        proj.name, &proj});
                }

                /*
                 * The verifier publication path is a true grouped implementation:
                 * one activation-quantize pass writes an [M,K] Q8_1 activation
                 * matrix, and each projection consumes all verifier rows through
                 * the grouped small-M native-quantised GEMV.  The all-format CUDA
                 * regression compares every produced row to the public M=1 decode
                 * entry point, so this route stays in production only while it is
                 * decode-equivalent rather than merely "close enough".
                 */
                validateWorkspace();
                int8_t *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
                float *d_scales_A_blockwise =
                    static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
                if (!d_A_int8 || !d_scales_A_blockwise)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Small-M verifier workspace missing quantized activation buffers");
                    return false;
                }

                if (!cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                        d_input,
                        d_A_int8,
                        d_scales_A_blockwise,
                        m,
                        k,
                        cuda_device_id_,
                        execution_stream))
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] "
                              "Small-M verifier grouped activation quantization failed");
                    return false;
                }

                /**
                 * Grouped verifier projections use one production schedule:
                 * concurrent launches on persistent streams. Stream zero uses
                 * the ordinary KPAR arena; the other streams use the bounded
                 * side-stream arena declared by the fused stage before graph
                 * capture. An explicit debug-policy opt-out may request the
                 * ordered schedule, but missing production workspace is fatal
                 * rather than an invisible performance fallback.
                 */
                enum class GroupedVerifierProjectionSchedule
                {
                    OrderedOnRootStream,
                    ConcurrentOnPersistentStreams,
                };

                struct VerifierScratchSlot
                {
                    void *arena = nullptr;
                    size_t arena_bytes = 0;
                    int stream_index = 0;
                    size_t required_bytes = 0;
                    size_t desired_bytes = 0;
                    size_t granted_bytes = 0;
                    size_t offset_bytes = 0;
                };

                struct VerifierProjectionPlan
                {
                    int stream_index = 0;
                    bool uses_ordered_reducer = false;
                    size_t required_bytes = 0;
                    size_t slot_index = 0;
                };

                GroupedVerifierProjectionSchedule verifier_schedule =
                    GroupedVerifierProjectionSchedule::OrderedOnRootStream;
                std::vector<VerifierScratchSlot> scratch_slots;
                std::vector<VerifierProjectionPlan> projection_plans(
                    bindings.size());
                std::optional<GPUProjectionSubmission> verifier_submission;
                const GPUProjectionResourceView *verifier_pool = nullptr;

                if (debugEnv().gemm.cuda_concurrent_decode &&
                    bindings.size() >= 2)
                {
                    verifier_submission.emplace(acquireCUDAPrefillSubmission(cuda_device_id_, execution_stream));
                    const auto &pool = verifier_submission->resources();
                    verifier_pool = &pool;
                    const int active_streams = std::min(
                        static_cast<int>(bindings.size()), pool.count);

                    const int sm_count = cudaHardwareMetadata().at(cuda_device_id_).sm_count;

                    bool complete_plan = true;
                    for (size_t pi = 0; pi < bindings.size(); ++pi)
                    {
                        auto &binding = bindings[pi];
                        auto original_scope = binding.projection->beginOriginalOutputSliceScope();
                        auto &plan = projection_plans[pi];
                        plan.stream_index =
                            static_cast<int>(pi) % active_streams;

                        const uint8_t policy_codebook =
                            binding.kernel->impl_->native_source_identity.present
                                ? canonicalDeviceVnniCodebookId(
                                      binding.kernel->impl_
                                          ->native_source_identity.codebook_id)
                                : binding.kernel->impl_->native_codebook_id;
                        int uses_ordered_reducer = 0;
                        int k_partitions = 0;
                        if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                                policy_codebook,
                                binding.n,
                                k,
                                sm_count,
                                &uses_ordered_reducer,
                                &k_partitions))
                        {
                            throw std::runtime_error(
                                "[GroupedVerifier] Missing canonical M=1 "
                                "scratch policy for projection " +
                                std::to_string(pi));
                        }

                        plan.uses_ordered_reducer =
                            uses_ordered_reducer != 0;
                        if (!plan.uses_ordered_reducer)
                            continue;

                        const int scratch_rows =
                            nativeQuantisedPersistentVerifierWorkspaceRows(
                                m, binding.n, k);
                        const size_t bytes_per_row =
                            static_cast<size_t>(k_partitions) *
                            static_cast<size_t>(binding.n) * sizeof(float);
                        plan.required_bytes =
                            static_cast<size_t>(scratch_rows) * bytes_per_row;

                        const char *arena_name =
                            plan.stream_index == 0
                                ? GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS
                                : GemmWorkspaceBuffers::
                                      CUDA_CONCURRENT_DECODE_GEMV_KPAR_PARTIALS;
                        void *arena =
                            binding.kernel->workspace_->getBuffer(arena_name);
                        const size_t arena_bytes =
                            binding.kernel->workspace_->getBufferSize(arena_name);
                        if (!arena || plan.required_bytes == 0)
                        {
                            complete_plan = false;
                            break;
                        }

                        // Large-M decode-equivalent shifted prefill (e.g. M=512,
                        // TP=2 K/V width N=256) may use an ordered KPAR schedule
                        // whose persistent workspace arena already holds far more
                        // than the 16-row minimum. Request up to full-M bytes so
                        // available arena headroom avoids fragmenting the captured
                        // graph into dozens of tiny KPAR/reduce tiles.
                        const size_t full_m_bytes =
                            (bytes_per_row > 0 &&
                             static_cast<size_t>(m) <= arena_bytes / bytes_per_row)
                                ? static_cast<size_t>(m) * bytes_per_row
                                : arena_bytes;
                        const size_t desired_bytes =
                            std::max(plan.required_bytes, full_m_bytes);

                        auto slot = std::find_if(
                            scratch_slots.begin(),
                            scratch_slots.end(),
                            [&](const VerifierScratchSlot &candidate)
                            {
                                return candidate.arena == arena &&
                                       candidate.stream_index ==
                                           plan.stream_index;
                            });
                        if (slot == scratch_slots.end())
                        {
                            scratch_slots.push_back(VerifierScratchSlot{
                                arena,
                                arena_bytes,
                                plan.stream_index,
                                plan.required_bytes,
                                desired_bytes,
                                plan.required_bytes,
                                0});
                            plan.slot_index = scratch_slots.size() - 1;
                        }
                        else
                        {
                            slot->required_bytes = std::max(
                                slot->required_bytes,
                                plan.required_bytes);
                            slot->desired_bytes = std::max(
                                slot->desired_bytes,
                                desired_bytes);
                            slot->granted_bytes = slot->required_bytes;
                            plan.slot_index = static_cast<size_t>(
                                std::distance(scratch_slots.begin(), slot));
                        }
                    }

                    /*
                     * Lay out slots independently inside each physical arena.
                     * Projections assigned to the same persistent stream may
                     * reuse a slot because their launches are ordered there.
                     */
                    constexpr size_t kScratchAlignment = 256;
                    for (size_t si = 0;
                         complete_plan && si < scratch_slots.size(); ++si)
                    {
                        auto &slot = scratch_slots[si];
                        size_t cursor = 0;
                        for (size_t previous = 0; previous < si; ++previous)
                        {
                            const auto &prior = scratch_slots[previous];
                            if (prior.arena != slot.arena)
                                continue;
                            cursor = std::max(
                                cursor,
                                prior.offset_bytes + prior.required_bytes);
                        }
                        cursor = (cursor + kScratchAlignment - 1) &
                                 ~(kScratchAlignment - 1);
                        slot.offset_bytes = cursor;
                        if (cursor > slot.arena_bytes ||
                            slot.required_bytes > slot.arena_bytes - cursor)
                        {
                            complete_plan = false;
                        }
                    }

                    if (!complete_plan)
                    {
                        throw std::runtime_error(
                            "[GroupedVerifier] Concurrent projection scratch "
                            "is missing or undersized; the workspace family "
                            "must declare every side-stream KPAR slice before "
                            "capture");
                    }

                    // Expand slots within each pre-bound physical arena up to
                    // their full-M desired_bytes without allocating any extra
                    // memory or violating alignment/non-overlap invariants.
                    std::vector<void *> visited_arenas;
                    for (size_t si = 0; si < scratch_slots.size(); ++si)
                    {
                        void *const arena = scratch_slots[si].arena;
                        if (std::find(visited_arenas.begin(),
                                      visited_arenas.end(),
                                      arena) != visited_arenas.end())
                            continue;
                        visited_arenas.push_back(arena);

                        std::vector<size_t> arena_slots;
                        for (size_t sj = si; sj < scratch_slots.size(); ++sj)
                            if (scratch_slots[sj].arena == arena)
                                arena_slots.push_back(sj);

                        const size_t arena_bytes =
                            scratch_slots[arena_slots.front()].arena_bytes;
                        bool any_expand = false;
                        for (size_t idx : arena_slots)
                            if (scratch_slots[idx].desired_bytes >
                                scratch_slots[idx].required_bytes)
                                any_expand = true;
                        if (!any_expand)
                            continue;

                        size_t sim_cursor = 0;
                        bool desired_fits = true;
                        for (size_t pos = 0; pos < arena_slots.size(); ++pos)
                        {
                            const auto &s = scratch_slots[arena_slots[pos]];
                            if (pos > 0)
                                sim_cursor =
                                    (sim_cursor + kScratchAlignment - 1) &
                                    ~(kScratchAlignment - 1);
                            if (sim_cursor > arena_bytes ||
                                s.desired_bytes > arena_bytes - sim_cursor)
                            {
                                desired_fits = false;
                                break;
                            }
                            sim_cursor += s.desired_bytes;
                        }

                        if (desired_fits)
                        {
                            for (size_t idx : arena_slots)
                                scratch_slots[idx].granted_bytes =
                                    scratch_slots[idx].desired_bytes;
                        }
                        else if (arena_slots.size() == 1)
                        {
                            auto &s = scratch_slots[arena_slots.front()];
                            s.granted_bytes =
                                std::min(s.desired_bytes, arena_bytes);
                        }
                        else
                        {
                            const auto &last_slot =
                                scratch_slots[arena_slots.back()];
                            size_t slack =
                                arena_bytes -
                                (last_slot.offset_bytes +
                                 last_slot.required_bytes);
                            while (slack >= kScratchAlignment)
                            {
                                std::vector<size_t> needy_positions;
                                for (size_t pos = 0; pos < arena_slots.size();
                                     ++pos)
                                {
                                    const auto &s =
                                        scratch_slots[arena_slots[pos]];
                                    if (s.granted_bytes < s.desired_bytes)
                                        needy_positions.push_back(pos);
                                }
                                if (needy_positions.empty())
                                    break;
                                size_t share =
                                    (slack / needy_positions.size()) &
                                    ~(kScratchAlignment - 1);
                                if (share == 0)
                                    share = slack & ~(kScratchAlignment - 1);
                                size_t granted_round = 0;
                                for (size_t pos : needy_positions)
                                {
                                    auto &s = scratch_slots[arena_slots[pos]];
                                    size_t add = std::min(
                                        s.desired_bytes - s.granted_bytes,
                                        std::min(share, slack));
                                    if (pos + 1 < arena_slots.size())
                                        add &= ~(kScratchAlignment - 1);
                                    if (add == 0)
                                        continue;
                                    s.granted_bytes += add;
                                    slack -= add;
                                    granted_round += add;
                                }
                                if (granted_round == 0)
                                    break;
                            }
                        }

                        size_t cursor = 0;
                        for (size_t pos = 0; pos < arena_slots.size(); ++pos)
                        {
                            auto &s = scratch_slots[arena_slots[pos]];
                            if (pos > 0)
                                cursor = (cursor + kScratchAlignment - 1) &
                                         ~(kScratchAlignment - 1);
                            if (cursor > arena_bytes ||
                                s.granted_bytes > arena_bytes - cursor)
                            {
                                throw std::logic_error(
                                    "[GroupedVerifier] Expanded KPAR scratch "
                                    "layout overflowed physical arena");
                            }
                            s.offset_bytes = cursor;
                            cursor += s.granted_bytes;
                        }
                    }
                    verifier_schedule =
                        GroupedVerifierProjectionSchedule::
                            ConcurrentOnPersistentStreams;
                }

                auto launch_projection = [&](int pi, void *projection_stream)
                {
                    const auto &binding = bindings[static_cast<size_t>(pi)];
                    auto original_scope = binding.projection->beginOriginalOutputSliceScope();
                    void *saved_stream = binding.kernel->getGPUStream();
                    binding.kernel->setGPUStream(projection_stream);
                    const bool projection_ok = binding.kernel->multiply_quantized_small_m_gemv(
                        d_A_int8,
                        d_scales_A_blockwise,
                        binding.output,
                        binding.bias,
                        m,
                        binding.n,
                        k,
                        1.0f,
                        0.0f,
                        true,
                        projection_stream);
                    binding.kernel->setGPUStream(saved_stream);

                    if (!projection_ok)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] "
                                  "Grouped small-M native-quantised GEMV failed for projection "
                                  << pi << " (" << (binding.name ? binding.name : "unnamed") << ")");
                        return false;
                    }
                    return true;
                };

                if (verifier_schedule ==
                    GroupedVerifierProjectionSchedule::
                        ConcurrentOnPersistentStreams)
                {
                    if (!verifier_pool)
                        throw std::logic_error(
                            "Concurrent grouped verifier schedule has no "
                            "persistent stream pool");

                    const int active_streams = std::min(
                        static_cast<int>(bindings.size()),
                        verifier_pool->count);
                    if (!cudaQuantGemm_recordEvent(
                            verifier_pool->quant_ready, execution_stream))
                    {
                        throw std::runtime_error(
                            "[GroupedVerifier] Failed to publish quantized "
                            "activations to projection streams");
                    }
                    for (int si = 0; si < active_streams; ++si)
                    {
                        if (!cudaQuantGemm_streamWaitEvent(
                                verifier_pool->streams[si],
                                verifier_pool->quant_ready))
                        {
                            throw std::runtime_error(
                                "[GroupedVerifier] Projection stream failed "
                                "to wait for quantized activations");
                        }
                    }

                    for (int pi = 0;
                         pi < static_cast<int>(bindings.size()); ++pi)
                    {
                        const auto &plan =
                            projection_plans[static_cast<size_t>(pi)];
                        auto &binding = bindings[static_cast<size_t>(pi)];
                        if (plan.uses_ordered_reducer)
                        {
                            const auto &slot =
                                scratch_slots[plan.slot_index];
                            auto *slice = reinterpret_cast<float *>(
                                static_cast<std::byte *>(slot.arena) +
                                slot.offset_bytes);
                            cudaGemvContext_bindWorkspace(
                                binding.kernel->impl_->gemv_ctx,
                                slice,
                                slot.granted_bytes);
                        }
                        if (!launch_projection(
                                pi,
                                verifier_pool->streams[plan.stream_index]))
                        {
                            return false;
                        }
                    }

                    for (int si = 0; si < active_streams; ++si)
                    {
                        if (!cudaQuantGemm_recordEvent(
                                verifier_pool->completion[si],
                                verifier_pool->streams[si]) ||
                            !cudaQuantGemm_streamWaitEvent(
                                execution_stream,
                                verifier_pool->completion[si]))
                        {
                            throw std::runtime_error(
                                "[GroupedVerifier] Failed to join a projection "
                                "producer to the root publication stream");
                        }
                    }
                }
                else
                {
                    for (int pi = 0;
                         pi < static_cast<int>(bindings.size()); ++pi)
                    {
                        if (!launch_projection(pi, execution_stream))
                            return false;
                    }
                }

                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cuda_native_quantised_small_m_fused_projection_calls",
                        1.0,
                        "gemm",
                        "cuda:" + std::to_string(cuda_device_id_),
                        PerfStatsCollector::Tags{
                            {"m", std::to_string(m)},
                            {"k", std::to_string(k)},
                            {"projections", std::to_string(projections.size())},
                            {"route", "specialized"},
                            {"projection_schedule",
                             verifier_schedule ==
                                     GroupedVerifierProjectionSchedule::
                                         ConcurrentOnPersistentStreams
                                 ? "concurrent"
                                 : "ordered"}});
                }

                publish_projection_outputs();
                return true;
            }

            // Step 2: Validate workspace and get buffer pointers
            // Use this kernel's workspace for quantized activations (shared across all projections)
            validateWorkspace();
            int8_t *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));

            // Ensure the LEADING kernel's weights are converted before checking
            // blockwise eligibility. canUseNativeQuantisedBlockwise() reads impl_->
            // d_weights_native_quantised which is only populated after ensureWeightsConverted().
            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");

            bool needs_block_sums = (m > 1) && nativeQuantisedUsesAsymmetricCorrection(impl_->native_codebook_id);
            if (m > 1)
            {
                for (const auto &proj : projections)
                {
                    auto *cuda_kernel = dynamic_cast<CUDAQuantisedGemmKernel *>(proj.kernel);
                    if (!cuda_kernel)
                        continue;
                    cuda_kernel->ensureWeightsConverted();
                    if (cuda_kernel->impl_ &&
                        nativeQuantisedUsesAsymmetricCorrection(cuda_kernel->impl_->native_codebook_id))
                    {
                        needs_block_sums = true;
                    }
                }
            }

            // Use blockwise quantization for prefill and for decode when a native
            // payload GEMV path is available.
            const bool use_blockwise = (k % 32 == 0) && (m > 1 || canUseNativeQuantisedBlockwise(impl_.get(), m, k));
            float *d_scales_A_blockwise = nullptr;
            int32_t *d_sums_A_blockwise = nullptr;

            if (!use_blockwise)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] K=" << k
                                                                                << " not divisible by 32; NativeQuantised requires K%32==0");
                return false;
            }

            {
                d_scales_A_blockwise = static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
                d_sums_A_blockwise = needs_block_sums
                                         ? static_cast<int32_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE))
                                         : nullptr;
                LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Blockwise quantizing activations once, m=" << m << " k=" << k);

                // Blockwise quantize activations ONCE (shared across all projections)
                const bool quantized = d_sums_A_blockwise
                                           ? cudaQuantGemm_quantizeActivationsBlockwiseWithSumsScoped(
                                                 d_input, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise,
                                                 m, k, cuda_device_id_, execution_stream)
                                           : cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                                                 d_input, d_A_int8, d_scales_A_blockwise,
                                                 m, k, cuda_device_id_, execution_stream);
                if (!quantized)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Blockwise activation quantization failed");
                    return false;
                }
            }

            // Prefill concurrency is an output-schedule choice and therefore
            // cannot change any projection's canonical K reduction. Small M is
            // excluded only because separate stream launches are uneconomical
            // there; it is not a correctness or determinism fallback.
            const bool prefill_concurrent_eligible = use_blockwise && m > 16 &&
                                                     projections.size() >= 2 &&
                                                     debugEnv().gemm.cuda_concurrent_prefill;

            // Decode concurrency: m == 1 GEMV projections (e.g. the GDN q/k/v/z and the
            // tiny alpha/beta gates) dispatched on separate streams so the small,
            // latency-bound gate GEMVs overlap the larger qkv read instead of running
            // strictly serially. Gated separately from prefill (LLAMINAR_CUDA_CONCURRENT_DECODE)
            // because this is single-device decode only. The GEMV path ignores the INT32
            // accumulator scratch, but KPAR reductions still need per-stream FP32
            // partial arenas declared by the fused stage that knows projection fan-out.
            const bool decode_concurrent_eligible = use_blockwise && m == 1 &&
                                                    projections.size() >= 2 &&
                                                    debugEnv().gemm.cuda_concurrent_decode;

            const bool concurrent_eligible = prefill_concurrent_eligible || decode_concurrent_eligible;
            const bool concurrent_decode = decode_concurrent_eligible;

            // Stream/event creation is illegal while a graph capture is active.
            // Fused projection stages provision the shared pool through their
            // CaptureOnly prepareGraphLaunch() contract. The accessor retains a
            // fail-closed check for direct kernel callers and eager execution.
            const bool concurrent_safe = concurrent_eligible;

            if (concurrent_safe)
            {
                const int num_proj = static_cast<int>(projections.size());
                if (!concurrent_decode && num_proj > kCudaConcurrentPrefillWorkspaceSlots)
                {
                    throw std::runtime_error(
                        "[ConcurrentPrefill] Quantized prefill supports at most " +
                        std::to_string(kCudaConcurrentPrefillWorkspaceSlots) +
                        " concurrent projections with workspace-backed INT32 accumulators; got " +
                        std::to_string(num_proj));
                }
                auto projection_submission = acquireCUDAPrefillSubmission(cuda_device_id_, execution_stream);
                const auto &pool = projection_submission.resources();

                /*
                 * The projection streams fork from `execution_stream` by
                 * waiting on `quant_ready`.  Join every optional bias producer
                 * to that root stream before recording the fork event.  This
                 * makes the exact dependency DAG
                 *
                 *   bias producer -> root stream -> quant_ready -> side stream
                 *
                 * explicit for eager execution and for one monolithic native
                 * graph capture.  Asking TransferEngine to join a bias directly
                 * to a side stream after beginCapture() is both too late for an
                 * external event and inconsistent with the capture ledger's
                 * root-stream ownership.
                 */
                for (int pi = 0; pi < num_proj; ++pi)
                {
                    const auto &projection = projections[pi];
                    if (!projection.bias)
                        continue;

                    const TensorBase *bias_tensor = projection.bias;
                    if (auto *slice =
                            dynamic_cast<const TensorSlice *>(projection.bias))
                    {
                        bias_tensor = slice->inner();
                    }

                    auto *fp32_bias = dynamic_cast<FP32Tensor *>(
                        const_cast<TensorBase *>(bias_tensor));
                    if (!fp32_bias)
                    {
                        throw std::runtime_error(
                            "[ConcurrentGemm] Projection " +
                            std::to_string(pi) + " bias is not FP32Tensor");
                    }

                    const auto current_device = fp32_bias->current_device();
                    if (current_device.has_value() &&
                        current_device->is_gpu() &&
                        current_device.value() != target_device)
                    {
                        throw std::runtime_error(
                            "[ConcurrentGemm] Projection " +
                            std::to_string(pi) + " bias is resident on " +
                            current_device->to_string() + " instead of " +
                            target_device.toString());
                    }

                    TransferEngine::requireDeviceInput(
                        fp32_bias,
                        target_device,
                        execution_stream);
                    if (!fp32_bias->gpu_data_ptr())
                    {
                        throw std::runtime_error(
                            "[ConcurrentGemm] Projection " +
                            std::to_string(pi) +
                            " bias has no device storage after root-stream join");
                    }
                }

                // Record event after quantization completes on main stream
                if (!cudaQuantGemm_recordEvent(pool.quant_ready, execution_stream))
                    throw std::runtime_error("CUDA projection fork publication failed");

                for (int pi = 0; pi < num_proj; ++pi)
                {
                    const auto &proj = projections[pi];
                    auto original_scope = proj.beginOriginalOutputSliceScope();
                    auto *cuda_kernel = dynamic_cast<CUDAQuantisedGemmKernel *>(proj.kernel);
                    if (!cuda_kernel || !proj.output)
                    {
                        throw std::runtime_error(
                            "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                            " has null kernel or output — cannot continue inference");
                    }

                    const int n = proj.n;
                    cuda_kernel->ensureWeightsConverted();

                    // Use separate workspace accumulator slots instead of hidden per-stream
                    // cudaMalloc scratch. Slot 0 reuses the normal ACC_INT32 buffer; slots
                    // 1..N come from CUDA_CONCURRENT_PREFILL_ACC_INT32.
                    int stream_idx = pi % pool.count;
                    size_t acc_elements = static_cast<size_t>(m) * static_cast<size_t>(n);
                    // The decode (m == 1) GEMV path ignores the INT32 accumulator entirely
                    // (it reduces directly into FP32 via the per-kernel GEMV context), so we
                    // skip accumulator selection there.
                    int32_t *proj_d_C_int32 = nullptr;
                    if (concurrent_decode)
                    {
                        if (!cuda_kernel->workspace_)
                        {
                            throw std::runtime_error(
                                "[ConcurrentDecode] Projection " + std::to_string(pi) +
                                " has no bound workspace for GEMV context binding");
                        }
                        cuda_kernel->validateWorkspace();
                        cuda_kernel->bindConcurrentNativeDecodeScratch(m, n, k, stream_idx, num_proj);
                    }
                    else
                    {
                        if (!cuda_kernel->workspace_)
                        {
                            throw std::runtime_error(
                                "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                                " has no bound workspace for concurrent accumulator selection");
                        }

                        if (stream_idx == 0)
                        {
                            proj_d_C_int32 = static_cast<int32_t *>(
                                cuda_kernel->workspace_->getBuffer(GemmWorkspaceBuffers::ACC_INT32));
                            const size_t acc_bytes =
                                cuda_kernel->workspace_->getBufferSize(GemmWorkspaceBuffers::ACC_INT32);
                            const size_t needed_bytes = acc_elements * sizeof(int32_t);
                            if (!proj_d_C_int32 || acc_bytes < needed_bytes)
                            {
                                throw std::runtime_error(
                                    "[ConcurrentPrefill] ACC_INT32 workspace is missing or undersized for projection " +
                                    std::to_string(pi) + ": need " + std::to_string(needed_bytes) +
                                    " bytes, have " + std::to_string(acc_bytes));
                            }
                        }
                        else
                        {
                            void *extra_buffer = cuda_kernel->workspace_->getBuffer(
                                GemmWorkspaceBuffers::CUDA_CONCURRENT_PREFILL_ACC_INT32);
                            const size_t extra_bytes = cuda_kernel->workspace_->getBufferSize(
                                GemmWorkspaceBuffers::CUDA_CONCURRENT_PREFILL_ACC_INT32);
                            const AlignedWorkspaceSlices slices(
                                extra_bytes, kCudaConcurrentPrefillExtraAccumulatorSlots,
                                alignof(int32_t));
                            const size_t extra_slot_bytes = slices.strideBytes();
                            const size_t needed_bytes = acc_elements * sizeof(int32_t);
                            if (!extra_buffer || extra_slot_bytes < needed_bytes ||
                                stream_idx > kCudaConcurrentPrefillExtraAccumulatorSlots)
                            {
                                throw std::runtime_error(
                                    "[ConcurrentPrefill] " +
                                    std::string(GemmWorkspaceBuffers::CUDA_CONCURRENT_PREFILL_ACC_INT32) +
                                    " workspace is missing or undersized for projection " +
                                    std::to_string(pi) + ": need slot " +
                                    std::to_string(needed_bytes) + " bytes, have " +
                                    std::to_string(extra_slot_bytes) + " bytes");
                            }

                            proj_d_C_int32 = reinterpret_cast<int32_t *>(
                                slices.slice(extra_buffer, stream_idx - 1, needed_bytes).data());
                        }

                        cuda_kernel->validateWorkspace();
                        cuda_kernel->bindConcurrentNativePrefillScratch(m, n, k, stream_idx);
                    }

                    auto *fp32_output = dynamic_cast<FP32Tensor *>(proj.output);
                    if (!fp32_output)
                    {
                        throw std::runtime_error(
                            "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                            " output is not FP32Tensor — cannot continue inference");
                    }
                    float *d_output = static_cast<float *>(fp32_output->gpu_data_ptr());
                    if (!d_output)
                    {
                        throw std::runtime_error(
                            "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                            " output has no GPU data — cannot continue inference");
                    }

                    const float *d_bias = nullptr;
                    if (proj.bias)
                    {
                        const TensorBase *bias_tensor = proj.bias;
                        if (auto *slice = dynamic_cast<const TensorSlice *>(proj.bias))
                            bias_tensor = slice->inner();

                        auto *fp32_bias = dynamic_cast<FP32Tensor *>(const_cast<TensorBase *>(bias_tensor));
                        if (!fp32_bias)
                        {
                            throw std::runtime_error(
                                "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                                " bias is not FP32Tensor");
                        }
                        auto current_dev = fp32_bias->current_device();
                        if (current_dev.has_value() &&
                            current_dev->is_gpu() &&
                            current_dev.value() != target_device)
                        {
                            throw std::runtime_error(
                                "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                                " bias is resident on " + current_dev->to_string() +
                                " instead of CUDA:" + std::to_string(cuda_device_id_));
                        }
                        d_bias = static_cast<const float *>(fp32_bias->gpu_data_ptr());
                        if (!d_bias)
                        {
                            throw std::runtime_error(
                                "[ConcurrentPrefill] Projection " +
                                std::to_string(pi) +
                                " bias lost its prejoined device storage");
                        }
                    }

                    // stream_idx already computed above for scratch allocation

                    // This stream waits for quantization to complete
                    if (!cudaQuantGemm_streamWaitEvent(pool.streams[stream_idx], pool.quant_ready))
                        throw std::runtime_error("CUDA projection stream dependency publication failed");

                    // If reusing a stream, wait for its previous work
                    if (pi >= pool.count)
                        if (!cudaQuantGemm_streamWaitEvent(pool.streams[stream_idx], pool.completion[stream_idx]))
                        throw std::runtime_error("CUDA projection stream dependency publication failed");

                    LOG_TRACE("[ConcurrentPrefill] Projection " << pi
                                                                << " (" << (proj.name ? proj.name : "?")
                                                                << ") M=" << m << " N=" << n << " K=" << k
                                                                << " on stream " << stream_idx);

                    bool proj_ok = runNativeQuantisedBlockwiseIfSupported(
                        cuda_kernel->impl_.get(),
                        d_A_int8, proj_d_C_int32, d_output, d_scales_A_blockwise,
                        m, n, k, 1.0f, 0.0f, nullptr, d_bias,
                        cuda_device_id_, pool.streams[stream_idx],
                        nullptr,
                        nativeQuantisedUsesAsymmetricCorrection(cuda_kernel->impl_->native_codebook_id)
                            ? d_sums_A_blockwise
                            : nullptr);

                    if (!proj_ok)
                    {
                        throw std::runtime_error(
                            "[ConcurrentPrefill] Projection " + std::to_string(pi) +
                            " (" + std::string(proj.name ? proj.name : "?") +
                            ") kernel launch failed on stream " + std::to_string(stream_idx) +
                            " — cannot continue inference");
                    }

                    if (!cudaQuantGemm_recordEvent(pool.completion[stream_idx], pool.streams[stream_idx]))
                        throw std::runtime_error("CUDA projection completion publication failed");
                }

                // All projections dispatched — main stream waits for completion
                for (int si = 0; si < std::min(num_proj, pool.count); ++si)
                {
                    if (!cudaQuantGemm_streamWaitEvent(execution_stream, pool.completion[si]))
                        throw std::runtime_error("CUDA projection stream dependency publication failed");
                }
                /*
                 * This counter is the executable proof that an integration
                 * test reached the real persistent side-stream fan-out. A
                 * concurrency test that merely enables the policy but falls
                 * through to sequential projection dispatch is not evidence.
                 */
                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cuda_fused_projection_stream_pool_calls",
                        1.0,
                        "gemm",
                        "cuda:" + std::to_string(cuda_device_id_),
                        PerfStatsCollector::Tags{
                            {"mode", concurrent_decode ? "decode" : "prefill"},
                            {"m", std::to_string(m)},
                            {"k", std::to_string(k)},
                            {"projections", std::to_string(num_proj)},
                            {"streams", std::to_string(
                                 std::min(num_proj, pool.count))}});
                }
                LOG_TRACE("[ConcurrentPrefill] All " << num_proj << " projections dispatched concurrently");
                publish_projection_outputs();
                return true;
            }

            // Step 5: Execute each projection using the SHARED quantized activations (sequential fallback)
            bool all_success = true;
            for (size_t i = 0; i < projections.size() && all_success; ++i)
            {
                const auto &proj = projections[i];
                auto original_scope = proj.beginOriginalOutputSliceScope();
                if (!proj.kernel || !proj.output)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Projection " << i << " has null kernel or output");
                    all_success = false;
                    break;
                }

                // Get the CUDA kernel for this projection
                auto *cuda_kernel = dynamic_cast<CUDAQuantisedGemmKernel *>(proj.kernel);
                if (!cuda_kernel)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Projection " << i
                                                                                             << " kernel is not a CUDAQuantisedGemmKernel");
                    all_success = false;
                    break;
                }

                const int n = proj.n;
                LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Projection " << i
                                                                                         << " (" << (proj.name ? proj.name : "unnamed") << "): m=" << m << " n=" << n << " k=" << k);

                // Ensure the projection's weights are converted
                cuda_kernel->ensureWeightsConverted();

                // Validate this projection's workspace is bound and get its d_C_int32 buffer
                cuda_kernel->validateWorkspace();
                int32_t *proj_d_C_int32 = static_cast<int32_t *>(
                    cuda_kernel->workspace_->getBuffer(GemmWorkspaceBuffers::ACC_INT32));

                // Ensure output tensor is on device
                if (proj.output->native_type() != TensorType::FP32)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Projection " << i
                                                                                             << " output must be FP32, got " << static_cast<int>(proj.output->native_type()));
                    all_success = false;
                    break;
                }

                auto *fp32_output = dynamic_cast<FP32Tensor *>(proj.output);
                if (!fp32_output)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Failed to cast output to FP32Tensor");
                    all_success = false;
                    break;
                }

                // Coherence handled automatically by DeviceGraphExecutor
                float *d_output = static_cast<float *>(fp32_output->gpu_data_ptr());
                if (!d_output)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Output has no GPU data for projection " << i);
                    all_success = false;
                    break;
                }

                // Get bias pointer if present (needed for both CUTLASS and blockwise paths)
                const float *d_bias = nullptr;
                if (proj.bias)
                {
                    if (proj.bias->native_type() != TensorType::FP32)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Projection " << i
                                                                                                 << " bias must be FP32, got " << static_cast<int>(proj.bias->native_type()));
                        all_success = false;
                        break;
                    }

                    // Handle TensorSlice - unwrap to get inner FP32Tensor
                    const TensorBase *bias_tensor = proj.bias;
                    bool was_slice = false;
                    const void *slice_ptr = nullptr;
                    if (auto *slice = dynamic_cast<const TensorSlice *>(proj.bias))
                    {
                        slice_ptr = slice;
                        bias_tensor = slice->inner();
                        was_slice = true;
                    }

                    auto *fp32_bias = dynamic_cast<FP32Tensor *>(const_cast<TensorBase *>(bias_tensor));
                    if (!fp32_bias)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Failed to cast bias to FP32Tensor"
                                  << " | was_slice=" << was_slice
                                  << " | bias_tensor=" << bias_tensor
                                  << " | native_type=" << static_cast<int>(bias_tensor->native_type()));
                        all_success = false;
                        break;
                    }

                    // Check if bias is already on the correct CUDA device
                    // In multi-GPU scenarios, each device should have its own bias tensor clone
                    // (created during weight preloading via WeightPreloader::uploadNonGemmWeights)
                    DeviceId target_device = DeviceId::cuda(cuda_device_id_);
                    auto current_dev = fp32_bias->current_device();

                    if (current_dev.has_value() &&
                        current_dev->is_gpu() &&
                        current_dev.value() != target_device)
                    {
                        // Tensor is on a DIFFERENT GPU - this is a multi-GPU race condition!
                        // Each device must own its own bias tensor clone.
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] MULTI-GPU CONFLICT: Bias tensor is on "
                                  << current_dev->to_string() << " but we need CUDA:" << cuda_device_id_
                                  << ". Ensure WeightPreloader::uploadNonGemmWeights() was called for this device.");
                        all_success = false;
                        break;
                    }
                    TransferEngine::requireDeviceInput(
                        fp32_bias, target_device, execution_stream);
                    d_bias = static_cast<const float *>(fp32_bias->gpu_data_ptr());

                    if (!d_bias)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Bias has no GPU data for projection " << i
                                                                                                                          << " | was_slice=" << was_slice
                                                                                                                          << " | slice_ptr=" << slice_ptr
                                                                                                                          << " | fp32_bias=" << fp32_bias
                                                                                                                          << " | numel=" << fp32_bias->numel()
                                                                                                                          << " | host_data=" << fp32_bias->data()
                                                                                                                          << " | device_valid=" << fp32_bias->deviceValid()
                                                                                                                          << " | device=" << (fp32_bias->current_device().has_value() ? fp32_bias->current_device()->to_string() : "none"));
                        all_success = false;
                        break;
                    }
                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Projection " << i
                                                                                             << " using bias ptr=" << static_cast<const void *>(d_bias));
                }

                if (use_blockwise)
                {
                    const bool trace_fused = debugEnv().gemm.cuda_fused_gemm_trace;

                    // Diagnostic: checksum weight data to detect weight corruption
                    if (trace_fused && cuda_kernel->impl_)
                    {
                        cudaStreamSynchronize(static_cast<cudaStream_t>(execution_stream));
                        const void *wt_ptr = cuda_kernel->impl_->d_weights_native_quantised;
                        if (wt_ptr)
                        {
                            const int wt_bytes = 1024;
                            std::vector<uint8_t> wt_host(wt_bytes);
                            cudaMemcpy(wt_host.data(), wt_ptr,
                                       wt_bytes, cudaMemcpyDeviceToHost);
                            uint64_t wt_hash = 0;
                            for (int wi = 0; wi < wt_bytes; ++wi)
                                wt_hash = wt_hash * 31 + wt_host[wi];
                            LOG_WARN("[GEMM_WEIGHTS] proj=" << i
                                                            << " name=" << (proj.name ? proj.name : "?")
                                                            << " wt_hash=" << wt_hash
                                                            << " d_output=" << static_cast<void *>(d_output));
                        }
                    }

                    if (m == 1 && useCanonicalM1Decode())
                    {
                        const bool canonical_ok = cuda_kernel->multiply_quantized_m1_decode_gemv(
                            d_A_int8,
                            d_scales_A_blockwise,
                            d_output,
                            d_bias,
                            n,
                            k,
                            1.0f,
                            0.0f,
                            execution_stream);
                        if (!canonical_ok)
                        {
                            LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] Canonical M=1 decode GEMV failed for projection "
                                      << i << " (" << (proj.name ? proj.name : "unnamed") << ")");
                            all_success = false;
                            break;
                        }

                        if (trace_fused)
                        {
                            LOG_WARN("[GEMM_PATH] proj=" << i
                                                         << " name=" << (proj.name ? proj.name : "?")
                                                         << " backend=canonical_m1_small_m"
                                                         << " m=" << m << " n=" << n << " k=" << k
                                                         << " output=" << static_cast<void *>(d_output));
                        }
                        continue;
                    }

                    const bool used_native = runNativeQuantisedBlockwiseIfSupported(
                        cuda_kernel->impl_.get(),
                        d_A_int8,
                        proj_d_C_int32,
                        d_output,
                        d_scales_A_blockwise,
                        m, n, k,
                        1.0f, 0.0f,
                        nullptr,
                        d_bias,
                        cuda_device_id_, execution_stream,
                        nullptr,
                        nativeQuantisedUsesAsymmetricCorrection(cuda_kernel->impl_->native_codebook_id)
                            ? d_sums_A_blockwise
                            : nullptr);

                    if (trace_fused)
                    {
                        LOG_WARN("[GEMM_PATH] proj=" << i
                                                     << " name=" << (proj.name ? proj.name : "?")
                                                     << " backend=" << (used_native ? "native_quantised" : "fallback_blockwise")
                                                     << " m=" << m << " n=" << n << " k=" << k
                                                     << " output=" << static_cast<void *>(d_output)
                                                     << " acc=" << static_cast<void *>(proj_d_C_int32));
                    }

                    if (used_native)
                    {
                        // Diagnostic: checksum output after GEMM to detect corruption source.
                        // NOTE: cudaStreamSynchronize is ILLEGAL during stream capture and
                        // would leave the capture stream in an error state, failing the
                        // next projection's GEMV with a sticky cudaErrorStreamCaptureUnsupported.
                        // Only sync when the trace is explicitly requested — callers using
                        // LLAMINAR_CUDA_FUSED_GEMM_TRACE must not be running under capture.
                        if (trace_fused)
                        {
                            cudaStreamSynchronize(static_cast<cudaStream_t>(execution_stream));
                            const size_t total = static_cast<size_t>(m) * n;
                            std::vector<float> host_all(total);
                            cudaMemcpy(host_all.data(), d_output, total * sizeof(float),
                                       cudaMemcpyDeviceToHost);
                            double sum = 0;
                            float abs_max = 0;
                            for (size_t ci = 0; ci < total; ++ci)
                            {
                                sum += static_cast<double>(host_all[ci]);
                                float a = std::fabs(host_all[ci]);
                                if (a > abs_max)
                                    abs_max = a;
                            }
                            LOG_WARN("[GEMM_DIAG] proj=" << i
                                                         << " name=" << (proj.name ? proj.name : "?")
                                                         << " m=" << m << " n=" << n << " k=" << k
                                                         << " total=" << total
                                                         << " fullsum=" << std::fixed << std::setprecision(6) << sum
                                                         << " absmax=" << abs_max
                                                         << " first4=[" << host_all[0] << "," << host_all[1]
                                                         << "," << host_all[2] << "," << host_all[3] << "]");
                        }
                        continue;
                    }

                    // NativeQuantised is the only path — no TC/CUTLASS fallback.
                    LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fused_tensor] NativeQuantised GEMM failed for projection " << i
                                                                                                                        << " (no fallback available)");
                    all_success = false;
                    break;
                }

#ifdef LLAMINAR_DEBUG_GEMM_VALUES
                // Debug: Log output values after scaling - EXPENSIVE, guarded by compile flag
                // CRITICAL: cudaMemcpy(D2H) on default stream is illegal during graph capture
                if (d_output && m > 0 && n > 0)
                {
                    size_t copy_count = std::min(static_cast<size_t>(m) * static_cast<size_t>(n), static_cast<size_t>(8));
                    std::vector<float> h_output(copy_count);
                    cudaQuantGemm_copyDeviceToHost(h_output.data(), d_output, h_output.size(), cuda_device_id_);
                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fused_tensor] " << (proj.name ? proj.name : "unnamed")
                                                                                  << " output[0:4]=" << h_output[0] << "," << (h_output.size() > 1 ? h_output[1] : 0.f) << ","
                                                                                  << (h_output.size() > 2 ? h_output[2] : 0.f) << "," << (h_output.size() > 3 ? h_output[3] : 0.f));
                }
#endif
            }

            if (all_success)
                publish_projection_outputs();
            return all_success;
        }

        // =====================================================================
        // Internal dispatch methods
        // =====================================================================

        bool CUDAQuantisedGemmKernel::multiply_q8_to_fp32(
            const Q8_1Block * /*d_A_q8*/, float * /*d_C*/,
            int /*m*/, int /*n*/, int /*k*/,
            float /*alpha*/, float /*beta*/)
        {
            // TODO: Implement Q8_1 direct path
            // For now, this would need to extract int8 data from Q8_1 blocks
            LOG_ERROR("[CUDAQuantisedGemmKernel] Q8_1→FP32 path not yet implemented");
            return false;
        }

        bool CUDAQuantisedGemmKernel::multiply_q8_to_q8(
            const Q8_1Block * /*d_A_q8*/, Q8_1Block * /*d_C_q8*/,
            int /*m*/, int /*n*/, int /*k*/)
        {
            // TODO: Implement Q8_1→Q8_1 fused requant path
            LOG_ERROR("[CUDAQuantisedGemmKernel] Q8_1→Q8_1 path not yet implemented");
            return false;
        }

        bool CUDAQuantisedGemmKernel::multiply_with_fused_swiglu(
            const float *d_gate, const float *d_up,
            float *d_C,
            int m, int n, int k,
            float alpha, float beta)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] m=" << m << " n=" << n << " k=" << k);

            validateWorkspace();

            int8_t *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));

            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] "
                          "Fused SwiGLU launch requires an explicit CUDA stream");
                return false;
            }
            cudaQuantGemm_setDevice(cuda_device_id_);

            const bool verifier_small_m =
                explicitSmallMVerifierScopeActive() &&
                (m > 1 || countedVerifierRows(m)) &&
                (k % 32 == 0) &&
                canUseNativeQuantisedBlockwise(impl_.get(), 1, k);
            const bool use_blockwise =
                (k % 32 == 0) &&
                (verifier_small_m || m > 1 || canUseNativeQuantisedBlockwise(impl_.get(), m, k));

            if (use_blockwise)
            {
                float *d_scales_A_blockwise = static_cast<float *>(
                    workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
                int32_t *d_sums_A_blockwise =
                    (!verifier_small_m && m > 1 && nativeQuantisedUsesAsymmetricCorrection(impl_->native_codebook_id))
                        ? static_cast<int32_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE))
                        : nullptr;

                if (verifier_small_m)
                {
                    if (beta != 0.0f)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] "
                                  "Decode-equivalent verifier rows do not support beta accumulation");
                        return false;
                    }

                    /*
                     * Quantized FFN-down uses the same grouped verifier
                     * contract as projections: compute silu(gate)*up and
                     * quantize all verifier rows in one kernel, then consume the
                     * resulting [M,K] activation matrix with the grouped
                     * small-M native-quantised GEMV.  The regression suite compares
                     * every row against M=1 serial decode, so this grouped route
                     * must be mathematically identical, not just close.
                     */
                    if (!cudaOps_fused_swiglu_quantize_blockwiseScoped(
                            d_gate,
                            d_up,
                            d_A_int8,
                            d_scales_A_blockwise,
                            m,
                            k,
                            cuda_device_id_,
                            execution_stream))
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] "
                                  "Verifier grouped fused SwiGLU+quantize failed");
                        return false;
                    }

                    if (!multiply_quantized_small_m_gemv(
                            d_A_int8,
                            d_scales_A_blockwise,
                            d_C,
                            nullptr,
                            m,
                            n,
                            k,
                            alpha,
                            0.0f,
                            true,
                            execution_stream))
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] "
                                  "Verifier grouped small-M down GEMV failed");
                        return false;
                    }

                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] "
                              "Complete (grouped small-M decode-equivalent SwiGLU/down)");
                    return true;
                }

                // Fused SwiGLU + blockwise quantization: replaces separate SwiGLU + quant kernels
                const bool quantized = d_sums_A_blockwise
                                           ? cudaOps_fused_swiglu_quantize_blockwise_with_sumsScoped(
                                                 d_gate, d_up, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise,
                                                 m, k, cuda_device_id_, execution_stream)
                                           : cudaOps_fused_swiglu_quantize_blockwiseScoped(
                                                 d_gate, d_up, d_A_int8, d_scales_A_blockwise,
                                                 m, k, cuda_device_id_, execution_stream);
                if (!quantized)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] Fused SwiGLU+quantize failed");
                    return false;
                }

                if (m == 1 && useCanonicalM1Decode())
                {
                    /*
                     * Fused SwiGLU/down is the first FFN stage whose output can
                     * diverge after otherwise bitwise-identical MTP verifier
                     * rows.  The generic NativeQuantised blockwise route may select a
                     * fast GEMV dispatch family whose first launch and later
                     * launch differ by a few ULPs for Qwen3.6-sized FFN-down
                     * matrices.  Feed the already-quantized SwiGLU activation
                     * through the same canonical direct M=1 GEMV helper used by
                     * projection decode so serial replay has a single oracle.
                     */
                    if (!multiply_quantized_m1_decode_gemv(
                            d_A_int8,
                            d_scales_A_blockwise,
                            d_C,
                            nullptr,
                            n,
                            k,
                            alpha,
                            beta,
                            execution_stream))
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel] Fused SwiGLU canonical M=1 NativeQuantised GEMV failed");
                        return false;
                    }

                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] Complete (canonical M=1 native GEMV)");
                    return true;
                }

                const float *d_C_existing = (beta != 0.0f) ? d_C : nullptr;

                // Try native quantised blockwise path (GEMV for decode)
                if (runNativeQuantisedBlockwiseIfSupported(
                        impl_.get(),
                        d_A_int8, nullptr, d_C, d_scales_A_blockwise,
                        m, n, k, alpha, beta, d_C_existing, nullptr,
                        cuda_device_id_, execution_stream,
                        impl_ ? &impl_->rowmajor : nullptr,
                        d_sums_A_blockwise))
                {
                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] Complete (native GEMV)");

                    // Diagnostic: checksum FFN_DOWN output (NativeQuantised path)
                    if (debugEnv().gemm.cuda_fused_gemm_trace)
                    {
                        cudaStreamSynchronize(static_cast<cudaStream_t>(execution_stream));
                        const size_t total = static_cast<size_t>(m) * n;
                        std::vector<float> host_all(total);
                        cudaMemcpy(host_all.data(), d_C, total * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        double sum = 0;
                        float abs_max = 0;
                        for (size_t ci = 0; ci < total; ++ci)
                        {
                            sum += static_cast<double>(host_all[ci]);
                            float a = std::fabs(host_all[ci]);
                            if (a > abs_max)
                                abs_max = a;
                        }
                        LOG_WARN("[GEMM_SWIGLU] m=" << m << " n=" << n << " k=" << k
                                                    << " total=" << total
                                                    << " fullsum=" << std::fixed << std::setprecision(6) << sum
                                                    << " absmax=" << abs_max
                                                    << " first4=[" << host_all[0] << "," << host_all[1]
                                                    << "," << host_all[2] << "," << host_all[3] << "]");
                    }
                    return true;
                }

                // NativeQuantised is the only path — no TC/CUTLASS fallback.
                LOG_ERROR("[CUDAQuantisedGemmKernel] Fused SwiGLU NativeQuantised GEMM failed (no fallback available)");
                return false;
            }

            // Fallback: row-wise path (K not divisible by 32).
            // Compute SwiGLU into a temp buffer, then use standard quantize + GEMM.
            // This is rare (Qwen K=18944 is divisible by 32).
            LOG_WARN("[CUDAQuantisedGemmKernel::multiply_with_fused_swiglu] "
                     "Falling back to non-fused path (K="
                     << k << " not divisible by 32)");
            return false;
        }

        bool CUDAQuantisedGemmKernel::multiply_tensor_with_fused_swiglu(
            const TensorBase *gate, const TensorBase *up,
            TensorBase *output,
            int m, int n, int k,
            float alpha,
            float beta,
            DeviceWorkspaceManager *workspace)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            DeviceWorkspaceManager *effective_ws = workspace ? workspace : workspace_;
            if (effective_ws != workspace_)
            {
                DeviceWorkspaceManager *saved_ws = workspace_;
                workspace_ = effective_ws;
                const bool result = multiply_tensor_with_fused_swiglu(
                    gate, up, output, m, n, k, alpha, beta, nullptr);
                workspace_ = saved_ws;
                return result;
            }

            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_tensor_with_fused_swiglu] "
                          "Fused SwiGLU tensor GEMM requires an explicit CUDA stream");
                return false;
            }
            const DeviceId target_device = DeviceId::cuda(cuda_device_id_);
            TransferEngine::requireDeviceInput(
                const_cast<TensorBase *>(gate),
                target_device,
                execution_stream);
            TransferEngine::requireDeviceInput(
                const_cast<TensorBase *>(up),
                target_device,
                execution_stream);
            if (beta != 0.0f)
                TransferEngine::requireDeviceInput(
                    output, target_device, execution_stream);
            else
                TransferEngine::requireDeviceOutput(
                    output, target_device, execution_stream);

            // Get device pointers (tensors must already be on GPU via DeviceGraphExecutor coherence)
            const float *d_gate = static_cast<const float *>(gate->gpu_data_ptr());
            const float *d_up = static_cast<const float *>(up->gpu_data_ptr());
            float *d_C = static_cast<float *>(output->gpu_data_ptr());

            if (!d_gate || !d_up || !d_C)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_tensor_with_fused_swiglu] "
                          "Null GPU pointer: gate="
                          << (void *)d_gate
                          << " up=" << (void *)d_up << " C=" << (void *)d_C);
                return false;
            }

            const bool success =
                multiply_with_fused_swiglu(d_gate, d_up, d_C, m, n, k, alpha, beta);
            if (success)
                publishCUDATensorWrite(*output, cuda_device_id_, execution_stream);
            return success;
        }

        bool CUDAQuantisedGemmKernel::multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
            const TensorBase *gate, const TensorBase *up,
            TensorBase *output,
            int m, int n, int k,
            float alpha,
            float beta,
            DeviceWorkspaceManager *workspace)
        {
            if (m < 1)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel] grouped verifier SwiGLU requires M>=1, got M="
                          << m);
                return false;
            }
            auto decode_equivalent_dispatch = beginVerifierDecodeEquivalentScope();
            return multiply_tensor_with_fused_swiglu(
                gate, up, output, m, n, k, alpha, beta, workspace);
        }

        bool CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_small_m_gemv(
            const float *d_A, float *d_C, const float *d_bias,
            int m, int n, int k,
            float alpha, float beta)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            if (!d_A || !d_C)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_small_m_gemv] Null input or output");
                return false;
            }
            if (m <= 0 || n <= 0 || k <= 0)
            {
                return false;
            }
            if ((k % 32) != 0)
            {
                return false;
            }

            validateWorkspace();
            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");

            /*
             * Capture the stream once before quantizing rows.  This helper is
             * used by verifier publication tests and can run while a sibling
             * LocalTP worker reaches request cleanup, so every launch in the
             * helper must use the same stream value even if resetDynamicState()
             * clears gpu_stream_ before the final GEMV dispatch.
             */
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_small_m_gemv] "
                          "Small-M verifier GEMV requires an explicit CUDA stream");
                return false;
            }

            if (!canUseNativeQuantisedBlockwise(impl_.get(), 1, k))
            {
                return false;
            }

            int8_t *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            float *d_scales_A_blockwise =
                static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));

            if (!cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                    d_A,
                    d_A_int8,
                    d_scales_A_blockwise,
                    m,
                    k,
                    cuda_device_id_,
                    execution_stream))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_small_m_gemv] Blockwise activation quantization failed");
                return false;
            }

            return multiply_quantized_small_m_gemv(
                d_A_int8,
                d_scales_A_blockwise,
                d_C,
                d_bias,
                m,
                n,
                k,
                alpha,
                beta,
                true,
                execution_stream);
        }

        bool CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv(
            const int8_t *d_A_int8,
            const float *d_scales_A_blockwise,
            float *d_C,
            const float *d_bias,
            int m, int n, int k,
            float alpha, float beta,
            bool use_specialized_small_m_kernel,
            void *execution_stream)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            if (!d_A_int8 || !d_scales_A_blockwise || !d_C)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv] Null input, scale, or output");
                return false;
            }
            if (m <= 0 || n <= 0 || k <= 0 || (k % 32) != 0)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv] Invalid dimensions: M="
                          << m << " N=" << n << " K=" << k);
                return false;
            }
            void *stream_handle = execution_stream ? execution_stream : gpu_stream_;
            if (!stream_handle)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv] "
                          "NativeQuantised small-M GEMV requires an explicit CUDA stream");
                return false;
            }

            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");
            const uint8_t arithmetic_policy_codebook_id =
                impl_->native_source_identity.present
                    ? canonicalDeviceVnniCodebookId(
                          impl_->native_source_identity.codebook_id)
                    : impl_->native_codebook_id;
            if (!canUseNativeQuantisedBlockwise(impl_.get(), 1, k))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv] NativeQuantised GEMV unsupported for codebook "
                          << static_cast<int>(impl_->native_codebook_id)
                          << " N=" << n << " K=" << k);
                return false;
            }
            if (!ensureNativeQuantisedIQGridTablesInitialized(
                    impl_->native_codebook_id,
                    cuda_device_id_,
                    "NativeQuantised small-M route"))
            {
                return false;
            }

            auto record_small_m_route = [&](const char *route)
            {
                if (!PerfStatsCollector::isDomainEnabled("kernel"))
                    return;

                PerfStatsCollector::addCounter(
                    "kernel",
                    "cuda_native_quantised_small_m_calls",
                    1.0,
                    "gemm",
                    "cuda:" + std::to_string(cuda_device_id_),
                    PerfStatsCollector::Tags{
                        {"m", std::to_string(m)},
                        {"codebook", std::to_string(static_cast<int>(impl_->native_codebook_id))},
                        {"n", std::to_string(n)},
                        {"k", std::to_string(k)},
                        {"route", route}});

            };

            if (!use_specialized_small_m_kernel)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv] "
                          "Rowwise small-M replay has been retired; grouped specialized NativeQuantised is required");
                return false;
            }

            if (!impl_->gemv_ctx)
                impl_->gemv_ctx = cudaGemvContext_create(cuda_device_id_);

            auto launch_small_m = [&]
            {
                /*
                 * Canonical serial M=1 decode intentionally passes no lazy
                 * row-major weight slot: large-K generated KPAR shapes must
                 * keep their fixed two-phase reduction instead of changing to
                 * ROWPAR after an auxiliary transpose happens to exist.  The
                 * grouped verifier must make the same dispatch decision for
                 * every row. It remains one economical runtime-M launch; only
                 * the incompatible ROWPAR promotion is suppressed while the
                 * explicit decode-equivalent scope is active. An explicit
                 * trainer sweep may consume its setup-prepared ROWPAR view;
                 * dispatch still rejects a missing view and never creates one.
                 */
                CUDARowMajorWeights **rowmajor_slot =
                    explicitSmallMVerifierScopeActive() &&
                            !cudaNativeQuantisedGemvSweep_isActive()
                        ? nullptr
                        : (impl_ ? &impl_->rowmajor : nullptr);
                return cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy(
                    d_A_int8,
                    impl_->d_weights_native_quantised,
                    impl_->nativeMetadataPlanes(),
                    d_C,
                    d_scales_A_blockwise,
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                    beta != 0.0f ? d_C : nullptr,
                    d_bias,
                    impl_->native_codebook_id,
                    arithmetic_policy_codebook_id,
                    cuda_device_id_,
                    stream_handle,
                    impl_->gemv_ctx,
                    rowmajor_slot,
                    VerifierKernelModeScope::rowsFor(m));
            };

            /*
             * The grouped verifier entry point batches rows, but each row must
             * inherit the family, tile, and fixed K-partition contract of public
             * M=1 decode. The scope changes dispatch identity only; both paths
             * use the same ordered publication implementation.
             */
            // The public verifier scope owns both adapter and raw policy.
            const bool ok = launch_small_m();
            if (!ok)
            {
                if (cudaNativeQuantisedGemvSweep_isActive())
                {
                    return false;
                }

                cudaError_t le = cudaPeekAtLastError();
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_small_m_gemv] NativeQuantised small-M GEMV failed"
                          << " M=" << m
                          << " codebook=" << static_cast<int>(impl_->native_codebook_id)
                          << " N=" << n << " K=" << k
                          << " stream=" << stream_handle
                          << " cuda_error=" << cudaGetErrorName(le)
                          << " (" << cudaGetErrorString(le) << ")"
                          << " rowmajor_slot=" << (impl_ && impl_->rowmajor ? "present" : "absent"));
                return false;
            }

            record_small_m_route("specialized");
            return true;
        }

        bool CUDAQuantisedGemmKernel::multiply_quantized_m1_decode_gemv(
            const int8_t *d_A_int8,
            const float *d_scales_A_blockwise,
            float *d_C,
            const float *d_bias,
            int n, int k,
            float alpha, float beta,
            void *execution_stream)
        {
            if (!useCanonicalM1Decode())
                return false;
            if (!d_A_int8 || !d_scales_A_blockwise || !d_C || n <= 0 || k <= 0 || (k % 32) != 0)
                return false;
            if (beta != 0.0f)
                return false;
            void *stream_handle = execution_stream ? execution_stream : gpu_stream_;
            if (!stream_handle)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_m1_decode_gemv] "
                          "Canonical M=1 decode GEMV requires an explicit CUDA stream");
                return false;
            }

            validateWorkspace();
            ensureWeightsConverted();
            const uint8_t arithmetic_policy_codebook_id =
                impl_->native_source_identity.present
                    ? canonicalDeviceVnniCodebookId(
                          impl_->native_source_identity.codebook_id)
                    : impl_->native_codebook_id;
            if (!canUseNativeQuantisedBlockwise(impl_.get(), 1, k))
                return false;

            if (!ensureNativeQuantisedIQGridTablesInitialized(
                    impl_->native_codebook_id,
                    cuda_device_id_,
                    "NativeQuantised canonical M=1 route"))
            {
                return false;
            }

            /*
             * Serial decode already has the exact numerical contract the MTP
             * verifier must preserve.  Launching through the raw M=1 generated
             * route avoids the padded small-M scratch/copy transaction that
             * produced one-ULP repeat drift in Q4_0 focused tests.
             *
             * The canonical verifier oracle keeps its null row-major slot, so
             * merely preparing an auxiliary view cannot change its dispatch.
             * Explicit trainer sweeps may consume a setup-prepared ROWPAR view,
             * matching grouped diagnostics. A missing view remains a hard miss:
             * the dispatcher never allocates or transposes weights here.
             */
            CUDARowMajorWeights **rowmajor_slot =
                cudaNativeQuantisedGemvSweep_isActive() ? &impl_->rowmajor : nullptr;
            ScopedNativeQuantisedGemvDecodeEquivalentM1Config decode_equivalent_m1_scope;
            const bool ok = cudaNativeQuantisedGemvTuned_fp32_withPolicy(
                d_A_int8,
                impl_->d_weights_native_quantised,
                impl_->nativeMetadataPlanes(),
                d_C,
                d_scales_A_blockwise,
                n,
                k,
                alpha,
                beta,
                nullptr,
                d_bias,
                impl_->native_codebook_id,
                arithmetic_policy_codebook_id,
                cuda_device_id_,
                stream_handle,
                impl_->gemv_ctx,
                rowmajor_slot);
            if (!ok)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_quantized_m1_decode_gemv] "
                          "Canonical M=1 decode GEMV failed"
                          << " codebook=" << static_cast<int>(impl_->native_codebook_id)
                          << " N=" << n << " K=" << k);
                return false;
            }

            if (PerfStatsCollector::isDomainEnabled("kernel"))
            {
                PerfStatsCollector::addCounter(
                    "kernel",
                    "cuda_native_quantised_m1_canonical_decode_calls",
                    1.0,
                    "gemm",
                    "cuda:" + std::to_string(cuda_device_id_),
                    PerfStatsCollector::Tags{
                        {"codebook", std::to_string(static_cast<int>(impl_->native_codebook_id))},
                        {"n", std::to_string(n)},
                        {"k", std::to_string(k)}});
            }

            return true;
        }

        CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus
        CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax(
            const TensorBase *hidden_states,
            TensorBase *pairs_output,
            int n,
            int k,
            int activation_row_offset,
            int vocab_offset,
            const TensorBase *bias,
            float *partial_vals_device,
            int32_t *partial_idxs_device,
            int partial_capacity,
            uint32_t *completion_counter_device,
            DeviceWorkspaceManager *workspace)
        {
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Requires an explicit non-null CUDA stream");
                return FusedShardLocalArgmaxStatus::Error;
            }

            DeviceWorkspaceManager *ws = workspace ? workspace : workspace_;
            DeviceWorkspaceManager *saved_workspace = workspace_;
            if (ws && ws != workspace_)
                workspace_ = ws;
            auto restore_workspace = [&](void *)
            {
                if (ws && ws != saved_workspace)
                    workspace_ = saved_workspace;
            };
            std::unique_ptr<void, decltype(restore_workspace)> workspace_restore_guard(
                (ws && ws != saved_workspace) ? static_cast<void *>(this) : nullptr,
                restore_workspace);

            if (!hidden_states || !pairs_output ||
                n <= 0 || k <= 0 ||
                static_cast<size_t>(n) != N_ || static_cast<size_t>(k) != K_ ||
                activation_row_offset < 0 || vocab_offset < 0 ||
                !partial_vals_device || !partial_idxs_device ||
                partial_capacity < 1 || !completion_counter_device)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Invalid arguments");
                return FusedShardLocalArgmaxStatus::Error;
            }

            if (hidden_states->native_type() != TensorType::FP32 ||
                pairs_output->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Requires FP32 hidden and pairs tensors");
                return FusedShardLocalArgmaxStatus::Error;
            }
            const size_t need_input_bytes =
                (static_cast<size_t>(activation_row_offset) + 1u) * static_cast<size_t>(k) * sizeof(float);
            if (hidden_states->size_bytes() < need_input_bytes || pairs_output->size_bytes() < 2u * sizeof(float))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Tensor storage smaller than declared geometry");
                return FusedShardLocalArgmaxStatus::Error;
            }

            ensureWeightsConverted();
            if (bias != nullptr ||
                countedVerifierRows(1) ||
                explicitSmallMVerifierScopeActive() ||
                !impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales ||
                (impl_->native_codebook_id != 8u && impl_->native_codebook_id != 19u) ||
                !canUseNativeQuantisedBlockwise(impl_.get(), 1, k) ||
                n < 32768 || k < 2048 || (k & 31) != 0)
            {
                return FusedShardLocalArgmaxStatus::GeneralRequired;
            }

            validateWorkspace();
            auto *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            auto *d_scales_A_blockwise =
                static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            if (!d_A_int8 || !d_scales_A_blockwise)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Missing workspace QUANT_A / SCALES_A_BLOCKWISE");
                return FusedShardLocalArgmaxStatus::Error;
            }

            const DeviceId target_device = DeviceId::cuda(cuda_device_id_);
            TransferEngine::requireDeviceInput(const_cast<TensorBase *>(hidden_states), target_device, execution_stream);
            TransferEngine::requireDeviceOutput(pairs_output, target_device, execution_stream);

            const float *d_input = static_cast<const float *>(hidden_states->gpu_data_ptr());
            float *d_pairs = static_cast<float *>(pairs_output->gpu_data_ptr());
            if (!d_input || !d_pairs)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Missing device storage for hidden or pairs tensor");
                return FusedShardLocalArgmaxStatus::Error;
            }
            if (activation_row_offset > 0)
                d_input += static_cast<size_t>(activation_row_offset) * static_cast<size_t>(k);

            if (!cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                    d_input, d_A_int8, d_scales_A_blockwise, 1, k,
                    cuda_device_id_, execution_stream))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Activation quantization failed");
                return FusedShardLocalArgmaxStatus::Error;
            }

            const uint8_t arithmetic_policy_codebook_id =
                impl_->native_source_identity.present
                    ? canonicalDeviceVnniCodebookId(impl_->native_source_identity.codebook_id)
                    : impl_->native_codebook_id;
            const int launch_rc = cudaNativeQuantisedGemv_m1_fused_shard_local_argmax_fp32(
                d_A_int8,
                impl_->d_weights_native_quantised,
                impl_->nativeMetadataPlanes(),
                d_scales_A_blockwise,
                n,
                k,
                vocab_offset,
                impl_->native_codebook_id,
                arithmetic_policy_codebook_id,
                partial_vals_device,
                partial_idxs_device,
                partial_capacity,
                completion_counter_device,
                d_pairs,
                cuda_device_id_,
                execution_stream);
            if (launch_rc == 1)
            {
                publishCUDATensorWrite(*pairs_output, cuda_device_id_, execution_stream);
                return FusedShardLocalArgmaxStatus::FusedLaunched;
            }
            if (launch_rc == 0)
                return FusedShardLocalArgmaxStatus::GeneralRequired;

            LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_m1_fused_shard_local_argmax] Fused Q6_K/Q8_0 argmax launch failed");
            return FusedShardLocalArgmaxStatus::Error;
        }

        uint8_t CUDAQuantisedGemmKernel::nativeCodebookId() const noexcept
        {
            return impl_ ? impl_->native_codebook_id : 0u;
        }

        std::optional<LMHeadShadowSourceDescriptor>
        CUDAQuantisedGemmKernel::queryLMHeadShadowSource()
        {
            ensureWeightsConverted();
            if (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales ||
                N_ == 0 || K_ == 0 ||
                N_ > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                K_ > static_cast<size_t>(std::numeric_limits<int>::max()))
            {
                return std::nullopt;
            }

            const auto planes = impl_->nativeMetadataPlanes();
            LMHeadShadowSourceDescriptor desc{};
            desc.N = static_cast<int>(N_);
            desc.K = static_cast<int>(K_);
            desc.native_codebook_id = impl_->native_codebook_id;
            desc.arithmetic_policy_codebook_id =
                impl_->native_source_identity.present
                    ? canonicalDeviceVnniCodebookId(impl_->native_source_identity.codebook_id)
                    : impl_->native_codebook_id;
            desc.native_metadata_layout = impl_->native_metadata_layout;
            desc.native_meta_coded = planes.coded();
            desc.superblock_phase = planes.superblock_phase;
            desc.code_bit_shift = planes.code_bit_shift;
            desc.bm_native_pay = impl_->d_weights_native_quantised;
            desc.bm_native_pri = planes.primary;
            desc.bm_native_sec = static_cast<const std::uint16_t *>(planes.secondary);

            if (desc.native_codebook_id == kLMHeadShadowCodebookQ6_K && !planes.secondary)
                return std::nullopt;
            if (!desc.eligible() || !canUseNativeQuantisedBlockwise(impl_.get(), 1, desc.K))
                return std::nullopt;
            return desc;
        }

        bool CUDAQuantisedGemmKernel::buildLMHeadShadowWeights(
            const LMHeadShadowMutableDeviceView &dst_view,
            void *stream)
        {
            if (!stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::buildLMHeadShadowWeights] Requires an explicit non-null CUDA stream");
                return false;
            }
            ensureWeightsConverted();
            if (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::buildLMHeadShadowWeights] Missing prepared NativeQuantised weights");
                return false;
            }
            if (!dst_view.asConstView().valid() ||
                static_cast<size_t>(dst_view.N) != N_ ||
                static_cast<size_t>(dst_view.K) != K_ ||
                dst_view.native_codebook_id != impl_->native_codebook_id)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::buildLMHeadShadowWeights] Destination shadow view mismatches kernel geometry/codebook");
                return false;
            }
            return cudaLMHeadShadow_buildWeights(
                impl_->d_weights_native_quantised,
                impl_->nativeMetadataPlanes(),
                dst_view,
                cuda_device_id_,
                stream);
        }

        LMHeadShadowLaunchStatus CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed(
            const TensorBase *hidden_states,
            TensorBase *seed_pair_out,
            int n,
            int k,
            int activation_row_offset,
            int vocab_offset,
            const TensorBase *bias,
            const LMHeadShadowDeviceView &shadow,
            const LMHeadShadowLaunchWorkspace &ws,
            DeviceWorkspaceManager *workspace)
        {
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Requires an explicit non-null CUDA stream");
                return LMHeadShadowLaunchStatus::Error;
            }

            DeviceWorkspaceManager *active_ws = workspace ? workspace : workspace_;
            DeviceWorkspaceManager *saved_workspace = workspace_;
            if (active_ws && active_ws != workspace_)
                workspace_ = active_ws;
            auto restore_workspace = [&](void *)
            {
                if (active_ws && active_ws != saved_workspace)
                    workspace_ = saved_workspace;
            };
            std::unique_ptr<void, decltype(restore_workspace)> workspace_restore_guard(
                (active_ws && active_ws != saved_workspace) ? static_cast<void *>(this) : nullptr,
                restore_workspace);

            if (!hidden_states || !seed_pair_out ||
                n <= 0 || k <= 0 ||
                static_cast<size_t>(n) != N_ || static_cast<size_t>(k) != K_ ||
                activation_row_offset < 0 || vocab_offset < 0 ||
                !shadow.valid() || !ws.valid())
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Invalid arguments");
                return LMHeadShadowLaunchStatus::Error;
            }
            if (hidden_states->native_type() != TensorType::FP32 ||
                seed_pair_out->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Requires FP32 hidden and seed_pair tensors");
                return LMHeadShadowLaunchStatus::Error;
            }
            const size_t need_input_bytes =
                (static_cast<size_t>(activation_row_offset) + 1u) * static_cast<size_t>(k) * sizeof(float);
            if (hidden_states->size_bytes() < need_input_bytes ||
                seed_pair_out->size_bytes() < 2u * sizeof(float))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Tensor storage smaller than declared geometry");
                return LMHeadShadowLaunchStatus::Error;
            }

            ensureWeightsConverted();
            if (bias != nullptr ||
                countedVerifierRows(1) ||
                explicitSmallMVerifierScopeActive() ||
                !impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales ||
                shadow.N != n || shadow.K != k ||
                shadow.native_codebook_id != impl_->native_codebook_id ||
                !canUseNativeQuantisedBlockwise(impl_.get(), 1, k))
            {
                return LMHeadShadowLaunchStatus::Ineligible;
            }

            const DeviceId target_device = DeviceId::cuda(cuda_device_id_);
            TransferEngine::requireDeviceInput(const_cast<TensorBase *>(hidden_states), target_device, execution_stream);
            TransferEngine::requireDeviceOutput(seed_pair_out, target_device, execution_stream);

            const float *d_input = static_cast<const float *>(hidden_states->gpu_data_ptr());
            float *d_seed_pair = static_cast<float *>(seed_pair_out->gpu_data_ptr());
            if (!d_input || !d_seed_pair)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Missing device storage for hidden or seed pair");
                return LMHeadShadowLaunchStatus::Error;
            }
            if (activation_row_offset > 0)
                d_input += static_cast<size_t>(activation_row_offset) * static_cast<size_t>(k);

            if (!cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                    d_input, ws.d_A_int8, ws.d_scales_A_blockwise, 1, k,
                    cuda_device_id_, execution_stream))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Activation quantization failed");
                return LMHeadShadowLaunchStatus::Error;
            }

            const int launch_rc = cudaLMHeadShadow_pass1AndSeed1(
                ws.d_A_int8,
                ws.d_scales_A_blockwise,
                shadow,
                ws,
                vocab_offset,
                d_seed_pair,
                cuda_device_id_,
                execution_stream);
            if (launch_rc == 1)
            {
                publishCUDATensorWrite(*seed_pair_out, cuda_device_id_, execution_stream);
                return LMHeadShadowLaunchStatus::Launched;
            }
            if (launch_rc == 0)
                return LMHeadShadowLaunchStatus::Ineligible;

            LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowScreenAndSeed] Pass 1 / Seed 1 launch failed");
            return LMHeadShadowLaunchStatus::Error;
        }

        LMHeadShadowLaunchStatus CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine(
            const TensorBase *gathered_seed_pairs,
            TensorBase *final_pair_out,
            int n,
            int k,
            int seed_participants,
            int gather_offset_floats,
            int vocab_offset,
            const LMHeadShadowDeviceView &shadow,
            const LMHeadShadowLaunchWorkspace &ws,
            DeviceWorkspaceManager *workspace)
        {
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine] Requires an explicit non-null CUDA stream");
                return LMHeadShadowLaunchStatus::Error;
            }

            DeviceWorkspaceManager *active_ws = workspace ? workspace : workspace_;
            DeviceWorkspaceManager *saved_workspace = workspace_;
            if (active_ws && active_ws != workspace_)
                workspace_ = active_ws;
            auto restore_workspace = [&](void *)
            {
                if (active_ws && active_ws != saved_workspace)
                    workspace_ = saved_workspace;
            };
            std::unique_ptr<void, decltype(restore_workspace)> workspace_restore_guard(
                (active_ws && active_ws != saved_workspace) ? static_cast<void *>(this) : nullptr,
                restore_workspace);

            if (!gathered_seed_pairs || !final_pair_out ||
                n <= 0 || k <= 0 ||
                static_cast<size_t>(n) != N_ || static_cast<size_t>(k) != K_ ||
                seed_participants < 1 || gather_offset_floats < 0 || vocab_offset < 0 ||
                !shadow.valid() || !ws.valid())
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine] Invalid arguments");
                return LMHeadShadowLaunchStatus::Error;
            }
            if (gathered_seed_pairs->native_type() != TensorType::FP32 ||
                final_pair_out->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine] Requires FP32 seed/output tensors");
                return LMHeadShadowLaunchStatus::Error;
            }
            const size_t need_seed_bytes =
                (static_cast<size_t>(gather_offset_floats) +
                 2u * static_cast<size_t>(seed_participants)) *
                sizeof(float);
            if (gathered_seed_pairs->size_bytes() < need_seed_bytes ||
                final_pair_out->size_bytes() < 2u * sizeof(float))
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine] Tensor storage smaller than declared geometry");
                return LMHeadShadowLaunchStatus::Error;
            }

            ensureWeightsConverted();
            if (countedVerifierRows(1) ||
                explicitSmallMVerifierScopeActive() ||
                !impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales ||
                shadow.N != n || shadow.K != k ||
                shadow.native_codebook_id != impl_->native_codebook_id ||
                !canUseNativeQuantisedBlockwise(impl_.get(), 1, k))
            {
                return LMHeadShadowLaunchStatus::Ineligible;
            }

            const DeviceId target_device = DeviceId::cuda(cuda_device_id_);
            TransferEngine::requireDeviceInput(const_cast<TensorBase *>(gathered_seed_pairs), target_device, execution_stream);
            TransferEngine::requireDeviceOutput(final_pair_out, target_device, execution_stream);

            const float *d_gathered_seeds = static_cast<const float *>(gathered_seed_pairs->gpu_data_ptr());
            float *d_final_pair = static_cast<float *>(final_pair_out->gpu_data_ptr());
            if (!d_gathered_seeds || !d_final_pair)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine] Missing device storage for seed/output pair");
                return LMHeadShadowLaunchStatus::Error;
            }

            const int launch_rc = cudaLMHeadShadow_compactAndRefine(
                ws.d_A_int8,
                ws.d_scales_A_blockwise,
                d_gathered_seeds,
                seed_participants,
                gather_offset_floats,
                shadow,
                ws,
                vocab_offset,
                d_final_pair,
                cuda_device_id_,
                execution_stream);
            if (launch_rc == 1)
            {
                publishCUDATensorWrite(*final_pair_out, cuda_device_id_, execution_stream);
                return LMHeadShadowLaunchStatus::Launched;
            }
            if (launch_rc == 0)
                return LMHeadShadowLaunchStatus::Ineligible;

            LOG_ERROR("[CUDAQuantisedGemmKernel::launchLMHeadShadowCompactAndRefine] Compact / Pass 2 launch failed");
            return LMHeadShadowLaunchStatus::Error;
        }

        bool CUDAQuantisedGemmKernel::multiply_fp32_to_fp32(
            const float *d_A, float *d_C,
            int m, int n, int k,
            float alpha, float beta)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32] m=" << m << " n=" << n << " k=" << k
                                                                            << " alpha=" << alpha << " beta=" << beta
                                                                            << " d_A=" << static_cast<const void *>(d_A)
                                                                            << " d_C=" << static_cast<void *>(d_C));

            // Validate workspace is bound (REQUIRED - kernels don't do internal allocation)
            validateWorkspace();

            // Get workspace buffer pointers
            int8_t *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            int32_t *d_C_int32 = static_cast<int32_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::ACC_INT32));

            // Ensure weights converted
            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");

            /*
             * All launches in this public GEMM transaction must use the same
             * stream.  KernelFactory::resetAllDynamicState() is allowed to
             * clear the member stream at request boundaries, and LocalTP
             * workers can reach that boundary at slightly different wall-clock
             * times.  Capturing here prevents a later branch from accidentally
             * falling onto a null/default stream after earlier work was queued.
             */
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32] "
                          "CUDA GEMM requires an explicit CUDA stream");
                return false;
            }

            if (explicitSmallMVerifierScopeActive() && (m > 1 || countedVerifierRows(m)))
            {
                if (multiply_fp32_to_fp32_small_m_gemv(
                        d_A, d_C, nullptr, m, n, k, alpha, beta))
                {
                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32] Complete (small-M row-wise native payload GEMV)");
                    return true;
                }

                if (cudaNativeQuantisedGemvSweep_isActive())
                {
                    // Training sweeps must fail closed for grouped runtime-M. Falling
                    // through to the generic M>1 GEMM path would time a
                    // different kernel family while labelling the CSV row as
                    // the requested small-M candidate.
                    return false;
                }
            }

            // Use blockwise quantization for prefill and for decode when a native
            // payload GEMV path is available.
            const bool use_blockwise =
                (k % 32 == 0) &&
                (m > 1 || canUseNativeQuantisedBlockwise(impl_.get(), m, k));

            if (use_blockwise)
            {
                float *d_scales_A_blockwise = static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
                int32_t *d_sums_A_blockwise =
                    (m > 1 && nativeQuantisedUsesAsymmetricCorrection(impl_->native_codebook_id))
                        ? static_cast<int32_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE))
                        : nullptr;

                // Step 1: Blockwise quantize activations
                const bool quantized = d_sums_A_blockwise
                                           ? cudaQuantGemm_quantizeActivationsBlockwiseWithSumsScoped(
                                                 d_A, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise,
                                                 m, k, cuda_device_id_, execution_stream)
                                           : cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                                                 d_A, d_A_int8, d_scales_A_blockwise,
                                                 m, k, cuda_device_id_, execution_stream);
                if (!quantized)
                {
                    LOG_ERROR("[CUDAQuantisedGemmKernel] Blockwise activation quantization failed");
                    return false;
                }

                const float *d_C_existing = (beta != 0.0f) ? d_C : nullptr;
                if (m == 1 && useCanonicalM1Decode())
                {
                    if (multiply_quantized_m1_decode_gemv(
                            d_A_int8,
                            d_scales_A_blockwise,
                            d_C,
                            nullptr,
                            n,
                            k,
                            alpha,
                            beta,
                            execution_stream))
                    {
                        LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32] Complete (canonical M=1 decode GEMV)");
                        return true;
                    }

                    LOG_ERROR("[CUDAQuantisedGemmKernel] Canonical M=1 native-quantised decode GEMV failed");
                    return false;
                }

                if (runNativeQuantisedBlockwiseIfSupported(
                        impl_.get(),
                        d_A_int8,
                        d_C_int32,
                        d_C,
                        d_scales_A_blockwise,
                        m, n, k,
                        alpha, beta,
                        d_C_existing,
                        nullptr,
                        cuda_device_id_, execution_stream,
                        impl_ ? &impl_->rowmajor : nullptr,
                        d_sums_A_blockwise))
                {
                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32] Complete (native payload GEMV)");
                    return true;
                }

                // NativeQuantised-only mode: no INT8 expanded fallback.
                LOG_ERROR("[CUDAQuantisedGemmKernel] NativeQuantised GEMM failed (no fallback available)");
                return false;
            }

            // K not divisible by 32 — no blockwise path available.
            LOG_ERROR("[CUDAQuantisedGemmKernel] K=" << k << " not divisible by 32; "
                                                             "NativeQuantised requires K%32==0 and row-wise CUTLASS has been removed");
            return false;
        }

        bool CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_with_bias(
            const float *d_A, float *d_C, const float *d_bias,
            int m, int n, int k,
            float alpha, float beta)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            // Validate workspace is bound (REQUIRED - kernels don't do internal allocation)
            validateWorkspace();

            // Get workspace buffer pointers
            int8_t *d_A_int8 = static_cast<int8_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            int32_t *d_C_int32 = static_cast<int32_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::ACC_INT32));

            // Ensure weights converted
            ensureWeightsConverted();
            if (currentProjectionRowWork(m) && (!impl_ || !impl_->d_weights_native_quantised || !impl_->d_weights_native_scales))
                throw std::invalid_argument("Decode projection work requires the prepared all-codebook NativeQuantised route");

            /*
             * Bias and non-bias FP32 paths share the same stream lifetime
             * contract: snapshot the explicit stage stream once and never
             * consult the mutable gpu_stream_ member after work begins.
             */
            void *execution_stream = gpu_stream_;
            if (!execution_stream)
            {
                LOG_ERROR("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_with_bias] "
                          "CUDA GEMM with bias requires an explicit CUDA stream");
                return false;
            }

            if (explicitSmallMVerifierScopeActive() &&
                (m > 1 || countedVerifierRows(m)) &&
                multiply_fp32_to_fp32_small_m_gemv(
                    d_A, d_C, d_bias, m, n, k, alpha, beta))
            {
                LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_with_bias] Complete (small-M row-wise native payload GEMV)");
                return true;
            }

            // Use blockwise quantization whenever K is block-aligned.
            const bool use_blockwise =
                (k % 32 == 0);

            if (use_blockwise)
            {
                float *d_scales_A_blockwise = static_cast<float *>(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
                int32_t *d_sums_A_blockwise =
                    (m > 1 && nativeQuantisedUsesAsymmetricCorrection(impl_->native_codebook_id))
                        ? static_cast<int32_t *>(workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE))
                        : nullptr;

                // Step 1: Blockwise quantize activations
                {
                    CUDA_KERNEL_PROFILE_SCOPE_STREAM(CUDAKernelType::QUANTIZE_ACTIVATIONS, execution_stream);
                    const bool quantized = d_sums_A_blockwise
                                               ? cudaQuantGemm_quantizeActivationsBlockwiseWithSumsScoped(
                                                     d_A, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise,
                                                     m, k, cuda_device_id_, execution_stream)
                                               : cudaQuantGemm_quantizeActivationsBlockwiseScoped(
                                                     d_A, d_A_int8, d_scales_A_blockwise,
                                                     m, k, cuda_device_id_, execution_stream);
                    if (!quantized)
                    {
                        LOG_ERROR("[CUDAQuantisedGemmKernel] Blockwise activation quantization failed");
                        return false;
                    }
                }

                const float *d_C_existing = (beta != 0.0f) ? d_C : nullptr;
                if (m == 1 && useCanonicalM1Decode())
                {
                    if (multiply_quantized_m1_decode_gemv(
                            d_A_int8,
                            d_scales_A_blockwise,
                            d_C,
                            d_bias,
                            n,
                            k,
                            alpha,
                            beta,
                            execution_stream))
                    {
                        LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_with_bias] Complete (canonical M=1 decode GEMV)");
                        return true;
                    }

                    LOG_ERROR("[CUDAQuantisedGemmKernel] Canonical M=1 native-quantised decode GEMV with bias failed");
                    return false;
                }

                if (runNativeQuantisedBlockwiseIfSupported(
                        impl_.get(),
                        d_A_int8,
                        d_C_int32,
                        d_C,
                        d_scales_A_blockwise,
                        m, n, k,
                        alpha, beta,
                        d_C_existing,
                        d_bias,
                        cuda_device_id_, execution_stream,
                        impl_ ? &impl_->rowmajor : nullptr,
                        d_sums_A_blockwise))
                {
                    LOG_TRACE("[CUDAQuantisedGemmKernel::multiply_fp32_to_fp32_with_bias] Complete (native payload GEMV)");
                    return true;
                }

                // NativeQuantised is the only path — no TC/CUTLASS fallback.
                LOG_ERROR("[CUDAQuantisedGemmKernel] NativeQuantised GEMM with bias failed (no fallback available)");
                return false;
            }

            // K not divisible by 32 — no blockwise path available.
            LOG_ERROR("[CUDAQuantisedGemmKernel] K=" << k << " not divisible by 32; "
                                                             "NativeQuantised requires K%32==0 and row-wise CUTLASS has been removed");
            return false;
        }

        bool CUDAQuantisedGemmKernel::multiply_fp32_to_q8(
            const float * /*d_A*/, Q8_1Block * /*d_C_q8*/,
            int /*m*/, int /*n*/, int /*k*/)
        {
            // TODO: Implement FP32→Q8_1 fused requant path
            LOG_ERROR("[CUDAQuantisedGemmKernel] FP32→Q8_1 path not yet implemented");
            return false;
        }

        // =====================================================================
        // Activation-activation GEMM (not supported)
        // =====================================================================

        bool CUDAQuantisedGemmKernel::multiply_activations(
            const float * /*A*/, const float * /*B*/, float * /*C*/,
            int /*m*/, int /*n*/, int /*k*/,
            bool /*transpose_B*/,
            float /*alpha*/, float /*beta*/,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/)
        {
            LOG_ERROR("[CUDAQuantisedGemmKernel] multiply_activations not supported - use dedicated attention kernel");
            return false;
        }

        bool CUDAQuantisedGemmKernel::multiply_activations_strided(
            const float * /*A*/, const float * /*B*/, float * /*C*/,
            int /*m*/, int /*n*/, int /*k*/,
            int /*lda*/, int /*ldb*/, int /*ldc*/,
            bool /*transpose_B*/,
            float /*alpha*/, float /*beta*/,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/)
        {
            LOG_ERROR("[CUDAQuantisedGemmKernel] multiply_activations_strided not supported - use dedicated attention kernel");
            return false;
        }

        // =====================================================================
        // ITensorKernel interface
        // =====================================================================

        bool CUDAQuantisedGemmKernel::supports_device(int device_idx) const
        {
            if (device_idx < 0)
            {
                return false; // CPU not supported
            }

            const auto &dm = DeviceManager::instance();
            if (static_cast<size_t>(device_idx) >= dm.devices().size())
            {
                return false;
            }

            const auto &dev = dm.devices()[device_idx];
            return (dev.type == ComputeBackendType::GPU_CUDA && dev.device_id == cuda_device_id_);
        }

        // =====================================================================
        // IKernelSnapshotCapable interface
        // =====================================================================

        KernelSnapshotInfo CUDAQuantisedGemmKernel::getKernelSnapshotInfo() const
        {
            return KernelSnapshotInfo::gemm()
                .withInput("A", "input activations [m, k]", KernelBufferDtype::FP32)
                .withWeight("B", "quantized weight matrix [n, k] (converted to INT8)", KernelBufferDtype::INT8)
                .withOutput("C", "output matrix [m, n]", KernelBufferDtype::FP32)
                .withScalar("N", "output features", KernelBufferDtype::INT32)
                .withScalar("K", "input features", KernelBufferDtype::INT32)
                .withScalar("cuda_device_id", "CUDA device ID", KernelBufferDtype::INT32)
                .withScalar("weights_converted", "whether weights are converted to INT8", KernelBufferDtype::INT32);
        }

        // =====================================================================
        // IWorkspaceConsumer Interface Implementation
        // =====================================================================

        WorkspaceRequirements CUDAQuantisedGemmKernel::getWorkspaceRequirements(
            int m, int n, int k) const
        {
            if (n == 0) n = static_cast<int>(N_);
            if (k == 0) k = static_cast<int>(K_);
            bool has_native_codebook = false;
            uint8_t native_codebook_id = 0;
            uint8_t native_arithmetic_policy_codebook_id = 0;
            if (packed_)
            {
                native_codebook_id = packed_->native_codebook_id;
                native_arithmetic_policy_codebook_id =
                    packed_->native_source_identity.present
                        ? canonicalDeviceVnniCodebookId(
                              packed_->native_source_identity.codebook_id)
                        : native_codebook_id;
                has_native_codebook = true;
            }
            else if (weights_converted_ && impl_ && impl_->d_weights_native_quantised)
            {
                native_codebook_id = impl_->native_codebook_id;
                native_arithmetic_policy_codebook_id =
                    impl_->native_source_identity.present
                        ? canonicalDeviceVnniCodebookId(
                              impl_->native_source_identity.codebook_id)
                        : native_codebook_id;
                has_native_codebook = true;
            }
            else if (weights_)
            {
                if (const auto *unpackable = dynamic_cast<const IINT8Unpackable *>(weights_))
                {
                    if (const auto *info = unpackable->vnniFormatInfo())
                    {
                        native_codebook_id = canonicalDeviceVnniCodebookId(*info);
                        native_arithmetic_policy_codebook_id =
                            canonicalDeviceVnniCodebookId(info->codebook_id);
                        has_native_codebook = true;
                    }
                }
            }

            std::optional<quantized_gemm_workspace::NativeCodebooks> native;
            if (has_native_codebook)
                native = {native_codebook_id, native_arithmetic_policy_codebook_id};
            if ((packed_ || (weights_converted_ && impl_ && impl_->d_weights_native_quantised)) &&
                cuda_device_id_ >= 0)
            {
                const auto hardware = NativeQuantisedWorkspaceHardware::checked(
                    cuda_device_id_, cudaHardwareMetadata().at(cuda_device_id_).sm_count);
                return quantized_gemm_workspace::projectionRequirements(m, n, k, hardware, native);
            }
            return quantized_gemm_workspace::projectionRequirements(m, n, k, cuda_device_id_, native);
        }

        WorkspaceRequirements CUDAQuantisedGemmKernel::getSingleProjectionWorkspaceRequirements(
            int m, int n, int k) const
        {
            if (n == 0) n = static_cast<int>(N_);
            if (k == 0) k = static_cast<int>(K_);
            bool has_native_codebook = false;
            uint8_t native_codebook_id = 0;
            uint8_t native_arithmetic_policy_codebook_id = 0;
            if (packed_)
            {
                native_codebook_id = packed_->native_codebook_id;
                native_arithmetic_policy_codebook_id =
                    packed_->native_source_identity.present
                        ? canonicalDeviceVnniCodebookId(
                              packed_->native_source_identity.codebook_id)
                        : native_codebook_id;
                has_native_codebook = true;
            }
            else if (weights_converted_ && impl_ && impl_->d_weights_native_quantised)
            {
                native_codebook_id = impl_->native_codebook_id;
                native_arithmetic_policy_codebook_id =
                    impl_->native_source_identity.present
                        ? canonicalDeviceVnniCodebookId(
                              impl_->native_source_identity.codebook_id)
                        : native_codebook_id;
                has_native_codebook = true;
            }
            else if (weights_)
            {
                if (const auto *unpackable = dynamic_cast<const IINT8Unpackable *>(weights_))
                {
                    if (const auto *info = unpackable->vnniFormatInfo())
                    {
                        native_codebook_id = canonicalDeviceVnniCodebookId(*info);
                        native_arithmetic_policy_codebook_id =
                            canonicalDeviceVnniCodebookId(info->codebook_id);
                        has_native_codebook = true;
                    }
                }
            }

            std::optional<quantized_gemm_workspace::NativeCodebooks> native;
            if (has_native_codebook)
                native = {native_codebook_id, native_arithmetic_policy_codebook_id};
            if ((packed_ || (weights_converted_ && impl_ && impl_->d_weights_native_quantised)) &&
                cuda_device_id_ >= 0)
            {
                const auto hardware = NativeQuantisedWorkspaceHardware::checked(
                    cuda_device_id_, cudaHardwareMetadata().at(cuda_device_id_).sm_count);
                return quantized_gemm_workspace::projectionRequirements(
                    m, n, k, hardware, native, /*allow_concurrent_prefill=*/false);
            }
            return quantized_gemm_workspace::projectionRequirements(
                m, n, k, cuda_device_id_, native, /*allow_concurrent_prefill=*/false);
        }

        void CUDAQuantisedGemmKernel::appendFusedProjectionWorkspaceRequirements(
            WorkspaceRequirements &requirements, int m, std::span<const int> projection_columns, int k) const
        {
            quantized_gemm_workspace::appendFusedProjectionRequirements(requirements, m, projection_columns, k);
        }

        /** @brief Compose one shared runtime/planning BOM; bound facts never consult global metadata. */
        static WorkspaceRequirements projectionRequirementsForHardwareBinding(
            int m, int n, int k, int device_ordinal,
            std::optional<quantized_gemm_workspace::NativeCodebooks> native,
            std::optional<NativeQuantisedWorkspaceHardware> hardware,
            bool allow_concurrent_prefill = true)
        {
            if (m <= 0 || n <= 0 || k <= 0 || device_ordinal < 0 ||
                m > std::numeric_limits<int>::max() - 127 || k > std::numeric_limits<int>::max() - 31)
                throw std::invalid_argument("CUDA projection workspace requires representable positive geometry");
            WorkspaceRequirements reqs;

            // Native prefill kernels execute row tiles up to 128 rows. Edge
            // tiles guard logical output writes, but their scratch paths share
            // the same buffers as full tiles. Size by tile-padded M so a short
            // prompt cannot leave the CUDA workspace under-provisioned while
            // keeping active/bucket sizing for the rest of the graph.
            const bool deterministic_m1 = (m == 1 && useCanonicalM1Decode());
            const int workspace_m = deterministic_m1 ? 2 : ((m > 1) ? ((m + 127) & ~127) : m);

            // INT8 path needs quantization + accumulator buffers
            size_t quant_a_bytes = static_cast<size_t>(workspace_m) * k * sizeof(int8_t);
            size_t scales_a_bytes = static_cast<size_t>(workspace_m) * sizeof(float);
            // NativeQuantised owns its ordered FP32 reduction and needs one INT32 chunk.
            constexpr size_t partial_chunk_blocks = 1;
            size_t acc_int32_bytes = static_cast<size_t>(workspace_m) * n * partial_chunk_blocks * sizeof(int32_t);
            size_t concurrent_prefill_acc_bytes = allow_concurrent_prefill
                ? static_cast<size_t>(kCudaConcurrentPrefillExtraAccumulatorSlots) * acc_int32_bytes
                : 0u;

            reqs.buffers.push_back({GemmWorkspaceBuffers::QUANT_A, quant_a_bytes, 256, true});
            reqs.buffers.push_back({GemmWorkspaceBuffers::SCALES_A, scales_a_bytes, 256, true});
            reqs.buffers.push_back({
                GemmWorkspaceBuffers::ACC_INT32,
                acc_int32_bytes,
                256,
                true,
                WorkspaceExecutionRegime::PrefillOnly});
            if (allow_concurrent_prefill)
            {
                reqs.buffers.push_back({GemmWorkspaceBuffers::CUDA_CONCURRENT_PREFILL_ACC_INT32,
                                        concurrent_prefill_acc_bytes,
                                        256,
                                        true,
                                        WorkspaceExecutionRegime::PrefillOnly});
            }

            // Blockwise activation quantization scales: one float per 32-element block
            size_t num_blocks_per_row = static_cast<size_t>((k + 31) / 32);
            size_t scales_a_blockwise_bytes = static_cast<size_t>(workspace_m) * num_blocks_per_row * sizeof(float);
            size_t sums_a_blockwise_bytes = static_cast<size_t>(workspace_m) * num_blocks_per_row * sizeof(int32_t);
            reqs.buffers.push_back({GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, scales_a_blockwise_bytes, 256, true});
            reqs.buffers.push_back({
                GemmWorkspaceBuffers::SUMS_A_BLOCKWISE,
                sums_a_blockwise_bytes,
                256,
                true,
                WorkspaceExecutionRegime::PrefillOnly});

            // FP32 output workspace for mapped memory redirect
            // When output is host-mapped (e.g., logits), scattered GPU writes go over PCIe.
            // This buffer provides an HBM target; we bulk-DMA to mapped memory after.
            // Standalone projections (!allow_concurrent_prefill) and wide vocabulary heads
            // guard edge tiles to m*n elements, avoiding 128-row padding blowup.
            size_t temp_c_fp32_bytes =
                static_cast<size_t>((!allow_concurrent_prefill || n >= 65536) ? m : workspace_m) * n * sizeof(float);
            reqs.buffers.push_back({GemmWorkspaceBuffers::TEMP_C_FP32, temp_c_fp32_bytes, 256, true});

            const bool has_native_codebook = native.has_value();
            const uint8_t native_codebook_id = native ? native->execution : 0;
            const uint8_t native_arithmetic_policy_codebook_id = native ? native->arithmetic : 0;

            if (has_native_codebook && workspace_m > 1)
            {
                const NativePrefillWorkspaceBounds prefill_bounds =
                    maxNativePrefillWorkspaceForRowsUpTo(
                        native_codebook_id,
                        native_arithmetic_policy_codebook_id,
                        m,
                        n,
                        k,
                        device_ordinal, hardware);
                const size_t prefill_scratch_slots = allow_concurrent_prefill
                    ? concurrentPrefillScratchSlotsForM(m)
                    : 1ULL;

                if (prefill_bounds.canonical_kpart_partials_bytes > 0)
                {
                    reqs.buffers.push_back({GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS,
                                            prefill_bounds.canonical_kpart_partials_bytes * prefill_scratch_slots,
                                            256,
                                            true,
                                            WorkspaceExecutionRegime::PrefillOnly});
                }
                LOG_TRACE("[CUDAQuantisedGemmKernel::getWorkspaceRequirements] NativeQuantised prefill plan: codebook="
                          << static_cast<int>(native_codebook_id)
                          << " arithmetic_policy_codebook="
                          << static_cast<int>(
                                 native_arithmetic_policy_codebook_id)
                          << " max_rows=" << m
                          << " canonical_kpart_rows="
                          << prefill_bounds.canonical_kpart_rows
                          << " k_partitions="
                          << prefill_bounds.planned_k_partitions
                          << " canonical_kpart_partials="
                          << (prefill_bounds.canonical_kpart_partials_bytes / 1024)
                          << "KB");
            }

            /*
             * GEMV KPAR partials are needed by public M=1 decode and by
             * grouped MTP verifier rows even when this workspace was originally
             * sized for a larger prefill call. Prepared kernels are cached
             * across prefill/decode phase boundaries, so a workspace that only
             * declares large-M prefill scratch can otherwise leave the later
             * canonical decode GEMV with no reduction arena.
             */
            /*
             * This sizing call receives the prompt bucket during graph
             * planning, but GEMV K-partials belong only to serial decode and
             * grouped verifier execution. Keep one persistent verifier tile;
             * runtime M values beyond that tile are processed by the grouped
             * launcher in several device kernels using the same arena.
             */
            const int gemv_workspace_m =
                nativeQuantisedPersistentVerifierWorkspaceRows(m, n, k);
            if (gemv_workspace_m > 0)
            {
                const int k_groups = (k + 31) / 32;
                size_t kpar_bytes =
                    static_cast<size_t>(k_groups) * static_cast<size_t>(gemv_workspace_m) * n * sizeof(float);
                if (hardware.has_value() && native.has_value() && (k % 32) == 0 &&
                    (!allow_concurrent_prefill || n >= 65536))
                {
                    if (const auto observed = hardware->observedSMCount(); observed && *observed > 0)
                    {
                        int uses_ordered_reducer = 1;
                        int planned_k_partitions = k_groups;
                        if (cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                                native->arithmetic,
                                n,
                                k,
                                *observed,
                                &uses_ordered_reducer,
                                &planned_k_partitions))
                        {
                            if (uses_ordered_reducer == 0)
                            {
                                // Direct/wide canonical M=1 policies have kb=1, but grouped
                                // TensorCoreMma16 two-phase verifiers (e.g., IndependentCount or
                                // smaller-K LM heads) still stage one K-partition across verifier
                                // rows before ordered reduction. Size to exact 1 * planned_rows * N.
                                const int planned_rows = std::min(m, kDefaultNativeQuantisedVerifierRowCapacity);
                                const size_t planned_bytes =
                                    static_cast<size_t>(std::max(1, planned_rows)) *
                                    static_cast<size_t>(n) * sizeof(float);
                                kpar_bytes = std::min(kpar_bytes, planned_bytes);
                            }
                            else if (planned_k_partitions > 0 && planned_k_partitions < k_groups)
                            {
                                // Canonical KPAR schedules use exact planned_k_partitions (e.g.
                                // P=2 for TP-sharded LM head N=124160, not k_groups=80). Size to
                                // the exact runtime partition count across verifier rows.
                                const int planned_rows = std::min(m, kDefaultNativeQuantisedVerifierRowCapacity);
                                const size_t planned_bytes =
                                    static_cast<size_t>(planned_k_partitions) *
                                    static_cast<size_t>(planned_rows) *
                                    static_cast<size_t>(n) * sizeof(float);
                                kpar_bytes = std::min(kpar_bytes, planned_bytes);
                            }
                        }
                    }
                }
                reqs.buffers.push_back({
                    GemmWorkspaceBuffers::GEMV_KPAR_PARTIALS,
                    kpar_bytes,
                    256,
                    true,
                    WorkspaceExecutionRegime::CompactDecodeOnly});
            }

            LOG_TRACE("[CUDAQuantisedGemmKernel::getWorkspaceRequirements] INT8 path: "
                      << "quant_a=" << (quant_a_bytes / 1024) << "KB, "
                      << "scales_a=" << (scales_a_bytes) << "B, "
                      << "scales_a_blockwise=" << (scales_a_blockwise_bytes) << "B, "
                      << "acc=" << (acc_int32_bytes / 1024) << "KB"
                      << ", concurrent_acc=" << (concurrent_prefill_acc_bytes / 1024) << "KB"
                      << " (chunk_blocks=" << partial_chunk_blocks << ")"
                      << ", temp_c_fp32=" << (temp_c_fp32_bytes / 1024) << "KB");

            return reqs;
        }

        WorkspaceRequirements quantized_gemm_workspace::projectionRequirements(
            int m, int n, int k, int device_ordinal, std::optional<NativeCodebooks> native,
            bool allow_concurrent_prefill)
        {
            return projectionRequirementsForHardwareBinding(
                m, n, k, device_ordinal, native, std::nullopt, allow_concurrent_prefill);
        }

        WorkspaceRequirements quantized_gemm_workspace::projectionRequirements(
            int m, int n, int k, const NativeQuantisedWorkspaceHardware &hardware,
            std::optional<NativeCodebooks> native, bool allow_concurrent_prefill)
        {
            return projectionRequirementsForHardwareBinding(
                m, n, k, hardware.deviceOrdinal(), native, hardware, allow_concurrent_prefill);
        }

        void quantized_gemm_workspace::appendFusedProjectionRequirements(
            WorkspaceRequirements &requirements,
            int m,
            std::span<const int> projection_columns,
            int k)
        {
            if (m <= 0 || projection_columns.size() <= 1)
                return;
            if (k <= 0)
            {
                throw std::invalid_argument(
                    "CUDA fused verifier workspace requires positive K");
            }

            const size_t stream_count = std::min(
                projection_columns.size(),
                static_cast<size_t>(kCudaConcurrentDecodeWorkspaceSlots));
            std::array<size_t, kCudaConcurrentDecodeWorkspaceSlots>
                stream_bytes{};
            const size_t k_groups = static_cast<size_t>((k + 31) / 32);

            for (size_t projection = 0;
                 projection < projection_columns.size(); ++projection)
            {
                const int columns = projection_columns[projection];
                if (columns <= 0)
                {
                    throw std::invalid_argument(
                        "CUDA fused verifier projection widths must be positive");
                }
                const int rows = nativeQuantisedPersistentVerifierWorkspaceRows(
                    m, columns, k);
                if (rows <= 0)
                    continue;

                const size_t width = static_cast<size_t>(columns);
                const size_t row_count = static_cast<size_t>(rows);
                if (k_groups > std::numeric_limits<size_t>::max() / row_count ||
                    k_groups * row_count >
                        std::numeric_limits<size_t>::max() / width ||
                    k_groups * row_count * width >
                        std::numeric_limits<size_t>::max() / sizeof(float))
                {
                    throw std::overflow_error(
                        "CUDA fused verifier workspace size overflow");
                }
                const size_t bytes =
                    k_groups * row_count * width * sizeof(float);
                const size_t stream = projection % stream_count;
                stream_bytes[stream] = std::max(stream_bytes[stream], bytes);
            }

            /*
             * Stream zero owns the ordinary serial arena. Side streams share
             * one compact-decode descriptor whose aligned slices are selected
             * by the runtime planner. A later projection reusing a stream is
             * ordered behind that stream's completion event and therefore only
             * needs the maximum slot for that stream, not another allocation.
             */
            constexpr size_t kScratchAlignment = 256;
            size_t side_bytes = 0;
            for (size_t stream = 1; stream < stream_count; ++stream)
            {
                const size_t aligned =
                    (side_bytes + kScratchAlignment - 1) &
                    ~(kScratchAlignment - 1);
                if (aligned < side_bytes ||
                    stream_bytes[stream] >
                        std::numeric_limits<size_t>::max() - aligned)
                {
                    throw std::overflow_error(
                        "CUDA fused verifier side-stream workspace overflow");
                }
                side_bytes = aligned + stream_bytes[stream];
            }
            if (side_bytes == 0)
                return;

            requirements.buffers.push_back({
                GemmWorkspaceBuffers::
                    CUDA_CONCURRENT_DECODE_GEMV_KPAR_PARTIALS,
                side_bytes,
                kScratchAlignment,
                true,
                WorkspaceExecutionRegime::CompactDecodeOnly});
        }

        void CUDAQuantisedGemmKernel::bindWorkspace(DeviceWorkspaceManager *workspace)
        {
            if (workspace_ && workspace_ != workspace)
            {
                resetDynamicState();
            }
            workspace_ = workspace;
            if (workspace)
            {
                LOG_TRACE("[CUDAQuantisedGemmKernel] Bound workspace manager at " << (void *)workspace
                                                                                  << ", entering managed mode");
            }
            else
            {
                LOG_TRACE("[CUDAQuantisedGemmKernel] Unbound workspace, returning to legacy mode");
            }
        }

        bool CUDAQuantisedGemmKernel::hasWorkspace() const
        {
            return workspace_ != nullptr;
        }

        DeviceWorkspaceManager *CUDAQuantisedGemmKernel::getWorkspace() const
        {
            return workspace_;
        }

    } // namespace cuda
} // namespace llaminar2

extern "C" bool cudaNativeEmbeddingIQTableView(int, llaminar2::NativeEmbeddingIQTables *);

namespace llaminar2
{
    bool prepareNativeIQGridViewCUDA(int ordinal, NativeEmbeddingIQTables &tables)
    {
        tables = {};
        if (ordinal < 0 || isGraphCaptureActive()) return false;
        if (!cuda::ensureNativeQuantisedIQGridTablesInitialized(11, ordinal, "prepareNativeIQGridViewCUDA")) return false;
        return cudaNativeEmbeddingIQTableView(ordinal, &tables);
    }

    /**
     * @brief Prepare a source-embedding view through the existing IQ table authority.
     * @param ordinal Device whose backend runtime generation owns the grids.
     * @param source_type Original source codebook; table-free formats return an empty view.
     * @param tables Output non-owning immutable addresses used by retained lookup graphs.
     * @return False for capture-time preparation or a failed existing-owner publication.
     */
    bool prepareNativeEmbeddingTablesCUDA(
        int ordinal, TensorType source_type, NativeEmbeddingIQTables &tables)
    {
        tables = {};
        if (ordinal < 0 || isGraphCaptureActive()) return false;
        switch (source_type)
        {
        case TensorType::IQ1_S: case TensorType::IQ1_M:
        case TensorType::IQ2_XXS: case TensorType::IQ2_XS: case TensorType::IQ2_S:
        case TensorType::IQ3_XXS: case TensorType::IQ3_S:
            break;
        default:
            return true;
        }
        // This function belongs to setup. Even warm symbol lookup is not a
        // replay operation, and a late factory must never initialize codebooks.
        return prepareNativeIQGridViewCUDA(ordinal, tables);
    }
}
