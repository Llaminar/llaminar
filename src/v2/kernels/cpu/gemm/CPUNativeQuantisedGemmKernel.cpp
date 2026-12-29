/**
 * @file CPUNativeQuantisedGemmKernel.cpp
 * @brief Out-of-line implementation of CPUNativeQuantisedGemmKernel and its RAII scopes.
 *
 * Isolates the templated AVX2/AVX512/NEON GEMV kernels (`CPUNativeQuantisedGemv.h`,
 * `CPUQ8ResidualCorrection.h`, `CPUNativeQuantisedWeightPacker.h`, `SIMDHelpers.h`)
 * into a single compiled translation unit instead of re-parsing them in every caller.
 */

#include "CPUNativeQuantisedGemmKernel.h"
#include "CPUNativeQuantisedFastRepack.h"
#include "CPUNativeQuantisedPackedWeightsSIMD.h"
#include "CPUNativeQuantisedWeightPacker.h"
#include "CPUNativeQuantisedGemv.h"
#include "CPUNativeQuantisedCodebookPanelsAVX512.h"
#include "CPUNativeQuantisedCodebookPanelsAVX2.h"
#include "CPUNativeQuantisedCodebookPanelsAMX.h"
#include "CPUNativeQuantisedSingleThread.h"
#include "CPUQ8ResidualCorrection.h"
#include "tensors/TensorClasses.h"
#include "tensors/TensorFactory.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "utils/Logger.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>
#include <type_traits>
#include <chrono>

namespace llaminar2::cpu::native_quantised
{
    namespace
    {
        /**
         * @brief 64-byte-aligned persistent per-thread scratch slab for CPU native-quantised kernels.
         *
         * Retains a single monotonically grown 64-byte-aligned allocation per calling thread so
         * activation sideband and fallback scratch buffers incur zero hot-path reallocations and
         * release cleanly at thread exit without `std::vector` backing.
         */
        template <typename T>
        class PersistentAlignedScratch final
        {
            static_assert(std::is_trivially_destructible_v<T>);
        public:
            PersistentAlignedScratch() = default;
            ~PersistentAlignedScratch() { reset(); }
            PersistentAlignedScratch(const PersistentAlignedScratch &) = delete;
            PersistentAlignedScratch &operator=(const PersistentAlignedScratch &) = delete;

            [[nodiscard]] T *ensure(size_t count) noexcept
            {
                if (count == 0 || count <= cap_)
                    return ptr_;
                const size_t bytes = (count * sizeof(T) + 63u) & ~size_t(63u);
                void *raw = ::operator new(bytes, std::align_val_t{64}, std::nothrow);
                if (!raw)
                    return nullptr;
                reset();
                ptr_ = static_cast<T *>(raw);
                cap_ = bytes / sizeof(T);
                return ptr_;
            }

            void reset() noexcept
            {
                if (ptr_)
                {
                    ::operator delete(ptr_, std::align_val_t{64});
                    ptr_ = nullptr;
                    cap_ = 0;
                }
            }

        private:
            T *ptr_ = nullptr;
            size_t cap_ = 0;
        };
    } // namespace

#if defined(__AVX2__) || (defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__))
    namespace
    {
        void recordPrefillNativeL1PanelLaunch(
            const CPUNativeQuantisedPackedWeights &packed,
            int m,
            int policy_n,
            const char *isa_name,
            int row_tile,
            const char *task_grid,
            int k_tile_blocks,
            int k_tiles,
            int parallel_tasks,
            int workers) noexcept
        {
            if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
                PerfStatsCollector::isDomainEnabled("kernel"))
            {
                try
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_native_quantised_prefill_gemm_launch",
                        1.0,
                        "gemm",
                        {},
                        PerfStatsCollector::Tags{
                            {"m", std::to_string(m)},
                            {"n", std::to_string(packed.N)},
                            {"policy_n", std::to_string(policy_n)},
                            {"k", std::to_string(packed.K)},
                            {"codebook", std::to_string(packed.codebook_id)},
                            {"build_isa", compiledNativeQuantisedBuildISAName()},
                            {"isa", isa_name},
                            {"route", "l1_codebook_panel"},
                            {"row_tile", std::to_string(row_tile)},
                            {"requested_policy", "Auto"},
                            {"effective_policy", "L1CodebookPanel"},
                            {"n_block_chunks", "1"},
                            {"task_grid", task_grid},
                            {"k_tile_blocks", std::to_string(k_tile_blocks)},
                            {"k_tiles", std::to_string(k_tiles)},
                            {"parallel_tasks", std::to_string(parallel_tasks)},
                            {"reduction_tasks", "0"},
                            {"threads", std::to_string(workers)},
                        });
                }
                catch (...)
                {
                }
            }
        }
    } // namespace
#endif

#if defined(__AVX2__)
    namespace
    {
        inline bool supportsDensePrefillL1AVX2(const CPUNativeQuantisedPackedWeights &packed) noexcept
        {
            return codebook_panels_avx2::supportsCodebookPanelAVX2(packed);
        }

        bool tryPrefillNativeL1MultiProjectionAVX2(
            const float *A_fp32,
            Q8_1Block *shared_q8,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept;

        bool tryPrefillNativeL1SwiGLUDownAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *gate_fp32,
            const float *up_fp32,
            Q8_1Block *shared_q8,
            float *output_fp32,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            int policy_n) noexcept;

        bool tryVerifierPreqMultiProjectionAVX2(
            const Q8_1Block *shared_q8,
            int live_rows,
            int k,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept;

        template <bool HasHCActivation>
        bool tryPrefillTwoTermQ8PanelAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *input,
            float *activated,
            float *output,
            DeviceRowRange rows,
            std::span<Q8_1Block> primary,
            std::span<Q8_1Block> residual);
    } // namespace
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    namespace
    {
        inline bool supportsDensePrefillL1AVX512(const CPUNativeQuantisedPackedWeights &packed) noexcept
        {
            return (packed.usesSignedInt8SingleScale() && !packed.is_asymmetric) ||
                   codebook_panels::supportsCodebookPanelAVX512(packed) ||
                   codebook_panels_amx::canUseCodebookPanelAMX(packed, ISALevel::AVX512);
        }

        bool tryPrefillNativeL1MultiProjectionAVX512(
            const float *A_fp32,
            Q8_1Block *shared_q8,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept;

        bool tryPrefillNativeL1SwiGLUDownAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *gate_fp32,
            const float *up_fp32,
            Q8_1Block *shared_q8,
            float *output_fp32,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            int policy_n) noexcept;

        bool tryVerifierPreqMultiProjectionAMX(
            const Q8_1Block *shared_q8,
            int live_rows,
            int k,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept;

        template <bool HasHCActivation>
        bool tryPrefillTwoTermQ8PanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *input,
            float *activated,
            float *output,
            DeviceRowRange rows,
            std::span<Q8_1Block> primary,
            std::span<Q8_1Block> residual);
    } // namespace
#endif

    CPUNativeQuantisedOutputPartitionEquivalenceScope::CPUNativeQuantisedOutputPartitionEquivalenceScope(
        int serial_partition_n)
        : previous_(cpuNativeQuantisedSerialOutputPartitionN())
    {
        setCPUNativeQuantisedSerialOutputPartitionN(serial_partition_n);
    }

    CPUNativeQuantisedOutputPartitionEquivalenceScope::~CPUNativeQuantisedOutputPartitionEquivalenceScope()
    {
        setCPUNativeQuantisedSerialOutputPartitionN(previous_);
    }

    CPUNativeQuantisedOriginalOutputSliceScope::CPUNativeQuantisedOriginalOutputSliceScope(
        const OriginalOutputSlice &slice)
        : previous_{detail::originalOutputSlicePolicy().physical_n,
                    detail::originalOutputSlicePolicy().policy_n},
          previous_serial_(cpuNativeQuantisedSerialOutputPartitionN())
    {
        detail::originalOutputSlicePolicy() = {slice.physicalColumns(), slice.policyColumns()};
        setCPUNativeQuantisedSerialOutputPartitionN(slice.policyColumns());
    }

    static_assert(
        CPUNativeQuantisedGemmKernel::kMaxBatchedPrequantizedProjections ==
        NativeQuantisedFusedRowsPlan::capacity,
        "Batched prequantized projection capacity must match NativeQuantisedFusedRowsPlan::capacity");

    CPUNativeQuantisedOriginalOutputSliceScope::~CPUNativeQuantisedOriginalOutputSliceScope()
    {
        setCPUNativeQuantisedSerialOutputPartitionN(previous_serial_);
        detail::originalOutputSlicePolicy() = {previous_.physical_columns, previous_.policy_columns};
    }

#if defined(__aarch64__) && defined(__ARM_NEON)
    /**
     * @brief Publish one semantic launch record per distinct executed native schedule.
     *
     * Installed as the native launcher's observer. The record family and its
     * 21 tags are shared with the x86 launcher, so
     * PerfStats consumers read one schema. Identity is geometry and policy,
     * never the member's ordinal in a transient bundle: identical members
     * share one key and contribute their multiplicity as observations.
     * Shared-row I8MM members report isa NEON_I8MM and a grouped_neon_i8mm_*
     * route, proving row-pair SMMLA ran; their lone rows report the SDOT leaf.
     * @param descriptors Complete executed members.
     * @param count Positive member count.
     * @param plan The native schedule the launcher executed.
     * @param tasks Producer tasks per member, from the bound batches.
     * @param dot Native dot instruction used for the bundle.
     */
    inline void recordNativeNEONFusedLaunches(const FusedVerifierRowsDesc *descriptors, int count,
        const NativeQuantisedFusedRowsPlan &plan, const std::array<std::int64_t, NativeQuantisedFusedRowsPlan::capacity> &tasks,
        multi_scale::NEONByteDot dot)
    {
        if (!PerfStatsCollector::isDomainEnabled("kernel") || (omp_in_parallel() && omp_get_thread_num() != 0))
            return;
        std::vector<std::pair<PerfStatsCollector::Tags, std::uint64_t>> groups;
        groups.reserve(std::size_t(count));
        for (int p = 0; p < count; ++p)
        {
            const auto &d = descriptors[p];
            const int rows = plan.rows[p];
            const bool panel = plan.panels[p];
            const int tile = rows == 1 ? 1 : (plan.tiles[p] == NEONProjectionRowTile::Pair ? 2 : 4);
            // A lone I8MM row executes the SDOT leaf; shared-row tiles run SMMLA pairs.
            const bool row_pairs = dot == multi_scale::NEONByteDot::I8MM && rows > 1;
            const char *isa = row_pairs ? "NEON_I8MM"
                : dot == multi_scale::NEONByteDot::ASIMD ? "NEON" : "NEON_DOTPROD";
            const char *effective_verifier = rows == 1 ? verifierRowsPolicyName(d.verifier_schedule)
                : (tile == 2 ? verifierRowsPolicyName(VerifierRowsPolicy::Pairwise)
                             : verifierRowsPolicyName(VerifierRowsPolicy::WideRows));
            PerfStatsCollector::Tags tags{
                {"m", std::to_string(rows)}, {"n", std::to_string(d.N)},
                {"policy_n", std::to_string(d.policy_n ? d.policy_n : cpuNativeQuantisedSerialEquivalentPolicyN(d.N))},
                {"k", std::to_string(d.packed->K)}, {"codebook", std::to_string(d.packed->codebook_id)},
                {"purpose", projectionRowsPurposeName(d.purpose)},
                {"isa", isa},
                // ARM register-K tiles traverse full K: one K tile per output owner.
                {"k_tiles", "1"}, {"k_tile_blocks", std::to_string(d.packed->blocks_per_row)},
                {"ambient_n_block_chunks", std::to_string(plan.chunks[p])},
                {"n_block_chunks", std::to_string(plan.chunks[p])},
                {"requested_decode_policy", decodeSchedulePolicyName(d.decode_schedule)},
                {"effective_decode_policy", "Nbc" + std::to_string(plan.chunks[p])},
                {"requested_verifier_policy", verifierRowsPolicyName(d.verifier_schedule)},
                {"effective_verifier_policy", effective_verifier},
                {"physical_row_tile", std::to_string(tile)},
                {"route", panel ? "prefill_neon_packed_panel_rows"
                    : rows == 1 ? "decode_neon_full_k_row"
                    : row_pairs ? (tile == 2 ? "grouped_neon_i8mm_pair_rows" : "grouped_neon_i8mm_four_rows")
                    : (tile == 2 ? "grouped_neon_full_k_pair_rows" : "grouped_neon_full_k_four_rows")},
                {"task_grid", panel ? "n_chunk_all_rows" : "row_tile_n_block"},
                {"producer_tasks", std::to_string(tasks[p])},
                {"reduction_tasks", "0"},
                {"bundle_scheduler", "layer_global_full_k"}};
            const auto found = std::find_if(groups.begin(), groups.end(),
                [&](const auto &group) { return group.first == tags; });
            if (found == groups.end()) groups.emplace_back(std::move(tags), 1u);
            else ++found->second;
        }
        for (const auto &[tags, observations] : groups)
            PerfStatsCollector::addCounter("kernel", "cpu_native_quantised_fused_verifier_rows_projection_launch",
                PerfStatsCollector::CounterObservationBatch{
                    .observations = observations, .value = static_cast<double>(observations)},
                "gemm", "cpu", tags);
    }

    /** Installs the PerfStats publisher in every core program that can issue a native launch. */
    inline const bool kNativeNEONFusedLaunchEvidenceInstalled =
        (nativeNEONFusedLaunchObserver().store(&recordNativeNEONFusedLaunches, std::memory_order_release), true);
#endif

    CPUNativeQuantisedGemmKernel::CPUNativeQuantisedGemmKernel(const TensorBase *weights,
                                     int row_start, int row_end,
                                     CPUProjectionNumericalPolicy numerical_policy,
                                     CPUWeightStoragePlacement placement)
        : numerical_policy_(numerical_policy)
{
        if (!packWeightsCPUNativeQuantised(weights, packed_, row_start, row_end,
                                      placement))
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] Failed to pack weights");
            valid_ = false;
            return;
        }
        packed_.numerical_policy = numerical_policy_;
        valid_ = true;

        LOG_TRACE("[CPUNativeQuantisedGemmKernel] Packed "
                  << packed_.N << "×" << packed_.K
                  << " weights (codebook=" << (int)packed_.codebook_id
                  << ", payload=" << packed_.payload_bytes << " B/block"
                  << ", asymmetric=" << packed_.is_asymmetric
                  << ", permanent_interleaved=true)");
    }

    CPUNativeQuantisedGemmKernel::CPUNativeQuantisedGemmKernel(
        CPUNativeQuantisedPackedWeights &&packed,
        CPUProjectionNumericalPolicy numerical_policy)
        : packed_(std::move(packed)),
          valid_(packed_.hasInterleavedData()),
          numerical_policy_(numerical_policy)
{
        packed_.numerical_policy = numerical_policy_;
        packed_.releaseSourcePayload();
        if (!valid_)
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] Pre-packed CPU_NATIVE_QUANTISED weights are missing eager interleaved data");
    }

    WorkspaceRequirements CPUNativeQuantisedGemmKernel::getWorkspaceRequirements(int m, int, int k) const
{
        const int columns = k > 0 ? k : packed_.K;
        auto requirements = CPUProjectionWorkspaceContract::prepared(packed_.preparedFootprint(),
            packed_.codebook_id, {.rows = m, .n = packed_.N, .k = packed_.K,
                .serial_n = cpuNativeQuantisedSerialEquivalentPolicyN(packed_.N),
                .workers = nativeQuantisedInvocationWorkerCount(),
                .execution = CPUExecutionGeometry::local(), .numerical_policy = numerical_policy_});
        // An explicit wider input bank may be shared with another serial
        // projection; it cannot shrink this engine's physical requirement.
        if (columns != packed_.K) requirements.merge(cpuProjectionQ8WorkspaceRequirements(m, columns));
        return requirements;
    }

    void CPUNativeQuantisedGemmKernel::appendOutputAccumulationWorkspaceRequirements(
        WorkspaceRequirements &requirements, int m, int n) const
{
        requirements.merge(cpuProjectionFP32WorkspaceRequirements(
            kCPUProjectionProduct, m, n > 0 ? n : packed_.N));
    }

    WorkspaceRequirements CPUNativeQuantisedGemmKernel::q8ResidualCorrectionWorkspaceRequirements(int m,int n,int k) const
{
        cpu::native_quantised::validateCPUQ8ResidualSource(packed_,m,n,k);
        return cpuQ8ResidualCorrectionWorkspaceRequirements(m,n,k);
    }

    void CPUNativeQuantisedGemmKernel::multiply_q8_residual_corrected(const TensorBase*input,TensorBase*output,DeviceRowRange rows,
        int n,int k,DeviceWorkspaceManager*workspace)
{
        cpu::native_quantised::validateCPUQ8ResidualSource(packed_,rows.physicalRows(),n,k);
        requireAdmittedNativeQuantisedWeights(packed_);
        if(!input||!output||input->native_type()!=TensorType::FP32||output->native_type()!=TensorType::FP32||
            !input->isHostValid()||!output->isHostValid())
            throw std::invalid_argument("Two-term CPU Q8 requires prepared host-owned FP32 tensors");
        validateQ8ResidualTensorCapacities(rows.physicalRows(),n,k,input->numel(),output->numel());
        auto primary=CPUInvocationWorkspace::require<Q8_1Block>(workspace,kCPUProjectionQ8,cpuProjectionQ8Blocks(rows.physicalRows(),k));
        auto residual=CPUInvocationWorkspace::require<Q8_1Block>(workspace,kCPUProjectionResidualQ8,cpuProjectionQ8Blocks(rows.physicalRows(),k));
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (activeISALevel() >= ISALevel::AVX512 && !omp_in_parallel() &&
            codebook_panels::supportsCodebookPanelAVX512(packed_) &&
            tryPrefillTwoTermQ8PanelAVX512<false>(
                packed_, input->data(), nullptr, output->mutable_data(), rows, primary, residual))
        {
            return;
        }
#endif
#if defined(__AVX2__)
        if (activeISALevel() == ISALevel::AVX2 && !omp_in_parallel() &&
            codebook_panels_avx2::supportsCodebookPanelAVX2(packed_) &&
            tryPrefillTwoTermQ8PanelAVX2<false>(
                packed_, input->data(), nullptr, output->mutable_data(), rows, primary, residual))
        {
            return;
        }
#endif
        cpuQ8ResidualCorrectedProjection(packed_,input->data(),output->mutable_data(),rows,primary,residual);
    }

    void CPUNativeQuantisedGemmKernel::multiply_q8_residual_corrected(HCResidualDownInput hc,TensorBase*output,DeviceRowRange rows,
        int n,int k,DeviceWorkspaceManager*workspace)
{
        const auto*input=&hc.raw;auto*activated=&hc.activated;
        validateHCResidualDownRows(rows,rows.physicalRows());
        cpu::native_quantised::validateCPUQ8ResidualSource(packed_,rows.physicalRows(),n,k);
        requireAdmittedNativeQuantisedWeights(packed_);
        if(!input||!output||input->native_type()!=TensorType::FP32||output->native_type()!=TensorType::FP32||
            !input->isHostValid()||!output->isHostValid())
            throw std::invalid_argument("Two-term CPU Q8 requires prepared host-owned FP32 tensors");
        validateQ8ResidualTensorCapacities(rows.physicalRows(),n,k,input->numel(),output->numel());
        auto primary=CPUInvocationWorkspace::require<Q8_1Block>(workspace,kCPUProjectionQ8,cpuProjectionQ8Blocks(rows.physicalRows(),k));
        auto residual=CPUInvocationWorkspace::require<Q8_1Block>(workspace,kCPUProjectionResidualQ8,cpuProjectionQ8Blocks(rows.physicalRows(),k));
        if(activated==output||activated->native_type()!=TensorType::FP32||!activated->isHostValid()||
           activated->numel()<static_cast<std::size_t>(rows.physicalRows())*k)
            throw std::invalid_argument("HC CPU requires its prepared FP32 activation output");
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (activeISALevel() >= ISALevel::AVX512 && !omp_in_parallel() &&
            codebook_panels::supportsCodebookPanelAVX512(packed_) &&
            tryPrefillTwoTermQ8PanelAVX512<true>(
                packed_, input->data(), activated->mutable_data(), output->mutable_data(), rows, primary, residual))
        {
            return;
        }
#endif
#if defined(__AVX2__)
        if (activeISALevel() == ISALevel::AVX2 && !omp_in_parallel() &&
            codebook_panels_avx2::supportsCodebookPanelAVX2(packed_) &&
            tryPrefillTwoTermQ8PanelAVX2<true>(
                packed_, input->data(), activated->mutable_data(), output->mutable_data(), rows, primary, residual))
        {
            return;
        }
#endif
        cpuHCResidualDownQ8Projection(packed_,input->data(),activated->mutable_data(),output->mutable_data(),rows,primary,residual);
    }

    bool CPUNativeQuantisedGemmKernel::supports_device(int device_idx) const
{
        return device_idx == -1; // CPU only
    }

    bool CPUNativeQuantisedGemmKernel::exportNativeQuantisedSourceIdentity(
        NativeQuantisedSourceIdentity &out) const
{
        if (!valid_)
        {
            out = {};
            return false;
        }
        out = {
            .codebook_id = packed_.codebook_id,
            .is_superblock = packed_.is_superblock,
            .present = true,
        };
        return native_quantised_formats::forSourceIdentity(
                   out.codebook_id, out.is_superblock) != nullptr;
    }

    std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>
    CPUNativeQuantisedGemmKernel::beginOutputPartitionEquivalenceScope(
        int actual_output_columns,
        int serial_partition_columns)
{
        if (actual_output_columns <= 0 ||
            serial_partition_columns <= 0 ||
            actual_output_columns != packed_.N ||
            serial_partition_columns > actual_output_columns)
        {
            throw std::invalid_argument(
                "[CPUNativeQuantisedGemmKernel] Invalid replicated-output serial partition contract");
        }
        return std::make_unique<
            CPUNativeQuantisedOutputPartitionEquivalenceScope>(
            serial_partition_columns);
    }

    std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>
    CPUNativeQuantisedGemmKernel::beginOriginalOutputSliceScope(const OriginalOutputSlice &slice)
{
        slice.require(this, packed_.N, packed_.K);
        if (slice.device() != DeviceId::cpu())
            throw std::invalid_argument("Original output slice belongs to a foreign CPU endpoint");
        return std::make_unique<CPUNativeQuantisedOriginalOutputSliceScope>(slice);
    }

    bool CPUNativeQuantisedGemmKernel::multiply_tensor(
        const TensorBase *A, TensorBase *C,
        int m, int n, int k,
        bool transpose_B,
        float alpha, float beta,
        const TensorBase *bias,
        const IMPIContext *mpi_ctx,
        int device_idx,
        DeviceWorkspaceManager *workspace,
        int activation_row_offset)
{
        (void)transpose_B;
        (void)mpi_ctx;
        (void)workspace;

        if (!valid_ || device_idx != -1)
            return false;

        if (n != packed_.N || k != packed_.K)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] Dimension mismatch: "
                      << "requested n=" << n << " k=" << k
                      << " packed N=" << packed_.N << " K=" << packed_.K);
            return false;
        }

        requireAdmittedNativeQuantisedWeights(packed_);

        const auto projection_work=projectionWorkFor(m);
        const auto *work=projection_work?&*projection_work:nullptr;
        if(work&&m!=1)throw std::invalid_argument("CPU ordinary query work requires explicit M1 arithmetic");
        if(work&&!CPUProjectionRowGrid(m,work).beginWorkshare())return true;
        const float *A_data = A->data() + static_cast<size_t>(activation_row_offset) * k;
        float *C_data = C->mutable_data();

        const auto activation_storage = q8Workspace(workspace, m, k);
        const auto product_storage = productWorkspace(workspace, m, n, beta);
        const auto partial_storage = partialWorkspace(workspace, m);

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const auto &tile_override = debugEnv().cpu_vnni;
        const bool amx_dense_ready =
            codebook_panels_amx::canUseCodebookPanelAMX(packed_, activeISALevel()) ||
            codebook_panels::supportsCodebookPanelAVX512(packed_);
        if (!work && m >= (amx_dense_ready ? 3 : 16) && alpha == 1.0f && beta == 0.0f &&
            activeISALevel() >= ISALevel::AVX512 &&
            supportsDensePrefillL1AVX512(packed_) &&
            tile_override.n_block_chunks <= 0 &&
            tile_override.k_tile_blocks <= 0 &&
            tile_override.m_unroll <= 0)
        {
            const float *bias_data = bias ? bias->data() : nullptr;
            const CPUNativeQuantisedPackedWeights *const packed_ptrs[1] = {&packed_};
            float *const out_ptrs[1] = {C_data};
            const float *const bias_ptrs[1] = {bias_data};
            const int policy_ns[1] = {cpuNativeQuantisedSerialEquivalentPolicyN(n)};
            if (tryPrefillNativeL1MultiProjectionAVX512(
                    A_data, activation_storage.data(), m, k, numerical_policy_,
                    packed_ptrs, out_ptrs, bias_ptrs, policy_ns, 1))
            {
                return true;
            }
        }
#endif
#if defined(__AVX2__)
        {
            const auto &tile_override_avx2 = debugEnv().cpu_vnni;
            if (!work && m >= 3 && alpha == 1.0f && beta == 0.0f &&
                activeISALevel() == ISALevel::AVX2 &&
                supportsDensePrefillL1AVX2(packed_) &&
                tile_override_avx2.n_block_chunks <= 0 &&
                tile_override_avx2.k_tile_blocks <= 0 &&
                tile_override_avx2.m_unroll <= 0)
            {
                const float *bias_data = bias ? bias->data() : nullptr;
                const CPUNativeQuantisedPackedWeights *const packed_ptrs[1] = {&packed_};
                float *const out_ptrs[1] = {C_data};
                const float *const bias_ptrs[1] = {bias_data};
                const int policy_ns[1] = {cpuNativeQuantisedSerialEquivalentPolicyN(n)};
                if (tryPrefillNativeL1MultiProjectionAVX2(
                        A_data, activation_storage.data(), m, k, numerical_policy_,
                        packed_ptrs, out_ptrs, bias_ptrs, policy_ns, 1))
                {
                    return true;
                }
            }
        }
#endif

        multiply_native_quantised_with_epilogue(
            packed_, A_data, C_data, m, n, alpha, beta,
            activation_storage, product_storage, partial_storage,work);

        // Apply bias epilogue: C[m, j] += bias[j]
        if (bias)
        {
            const float *bias_data = bias->data();
            apply_bias_epilogue(C_data, bias_data, m, n, n,work);
        }

        return true;
    }

    bool CPUNativeQuantisedGemmKernel::prepareSingleRowRetainedBinding(
        const TensorBase *A,
        TensorBase *C,
        TensorBase *hc_activated,
        int n,
        int k,
        bool two_term,
        DeviceWorkspaceManager *workspace,
        RetainedSingleRowBinding &out,
        int serial_partition_n) const
    {
        out = {};
        if (!valid_ ||
            !A || !C || !workspace ||
            n != packed_.N || k != packed_.K ||
            A->native_type() != TensorType::FP32 || C->native_type() != TensorType::FP32 ||
            !A->isHostValid() || !C->isHostValid() ||
            A->numel() < static_cast<size_t>(k) || C->numel() < static_cast<size_t>(n))
        {
            return false;
        }
        if (serial_partition_n < 0 || serial_partition_n > packed_.N)
            return false;

        out.input = A->data();
        out.output = C->mutable_data();
        out.serial_partition_n = serial_partition_n;
        out.two_term = two_term;
        if (!out.input || !out.output)
            return false;

        if (!two_term)
        {
            std::optional<CPUNativeQuantisedOutputPartitionEquivalenceScope> partition_scope;
            if (serial_partition_n > 0)
                partition_scope.emplace(serial_partition_n);
            out.q8_primary = q8Workspace(workspace, 1, k);
            out.partials = partialWorkspace(workspace, 1);
            return !out.q8_primary.empty();
        }

        validateCPUQ8ResidualSource(packed_, 1, n, k);
        validateQ8ResidualTensorCapacities(1, n, k, A->numel(), C->numel());
        out.q8_primary = CPUInvocationWorkspace::require<Q8_1Block>(
            workspace, kCPUProjectionQ8, cpuProjectionQ8Blocks(1, k));
        out.q8_residual = CPUInvocationWorkspace::require<Q8_1Block>(
            workspace, kCPUProjectionResidualQ8, cpuProjectionQ8Blocks(1, k));
        if (hc_activated)
        {
            if (hc_activated == C ||
                hc_activated->native_type() != TensorType::FP32 ||
                !hc_activated->isHostValid() ||
                hc_activated->numel() < static_cast<size_t>(k))
            {
                return false;
            }
            out.hc_activated = hc_activated->mutable_data();
            if (!out.hc_activated)
                return false;
        }
        return true;
    }

    void CPUNativeQuantisedGemmKernel::executeSingleRowInTeam(
        const RetainedSingleRowBinding &binding) const
    {
        std::optional<CPUNativeQuantisedOutputPartitionEquivalenceScope> partition_scope;
        if (binding.serial_partition_n > 0)
            partition_scope.emplace(binding.serial_partition_n);

        if (!binding.two_term)
        {
            gemv_native_quantised(
                packed_,
                binding.input,
                binding.output,
                binding.partials,
                binding.q8_primary);
            return;
        }

        if (binding.hc_activated)
        {
            cpuHCResidualDownQ8Projection(
                packed_,
                binding.input,
                binding.hc_activated,
                binding.output,
                DeviceRowRange::fullyActive(1),
                binding.q8_primary,
                binding.q8_residual);
            return;
        }

        cpuQ8ResidualCorrectedProjection(
            packed_,
            binding.input,
            binding.output,
            DeviceRowRange::fullyActive(1),
            binding.q8_primary,
            binding.q8_residual);
    }

    const CPUNativeQuantisedPackedWeights *
    CPUNativeQuantisedGemmKernel::exportCPUNativeQuantisedPackedWeights() const
{
        return valid_ ? &packed_ : nullptr;
    }

    std::span<std::uint8_t>
    CPUNativeQuantisedGemmKernel::exportRetiredCPUNativeQuantisedStorage() noexcept
{
        if (!valid_ || packed_.native_interleaved.empty())
            return {};
        return packed_.native_interleaved.retainedSlotRoot();
    }

    std::span<std::uint8_t> CPUNativeQuantisedGemmKernel::beginRetiredCPUNativeQuantisedRewrite() noexcept
{
        if (!valid_ || packed_.native_interleaved.empty())
            return {};
        return packed_.native_interleaved.beginRewrite();
    }

    void CPUNativeQuantisedGemmKernel::admitCPUNativeQuantisedPublication()
{
        if (!valid_)
            throw std::logic_error("Retired CPU NativeQuantised engine cannot publish weights");
        if (!packed_.publicationSealed())
        {
            // The arrival wrote live columns only; the publisher defines the
            // final chunk's padding in the same generation, then seals.
            packed_.normalizePaddingMetadata();
            packed_.sealPublication();
        }
    }

    std::unique_ptr<IPackedWeights> CPUNativeQuantisedGemmKernel::detachWeights()
{
        if (!valid_)
            return nullptr;

        auto result = std::make_unique<CPUPackedWeights>(std::move(packed_));

        // Invalidate kernel
        packed_ = CPUNativeQuantisedPackedWeights{};
        valid_ = false;
        return result;
    }

    std::unique_ptr<IPackedWeights> CPUNativeQuantisedGemmKernel::cloneWeights() const
{
        if (!valid_)
            return nullptr;

        return std::make_unique<CPUPackedWeights>(packed_);
    }

    std::unique_ptr<IPackedWeights> CPUNativeQuantisedGemmKernel::cloneWeightsTo(CPUWeightStoragePlacement destination) const
{
        if (!valid_)
            return nullptr;
        // Read-only wrapper is unnecessary: destination copying operates
        // on a metadata view and never transfers this engine's storage.
        return CPUPackedWeights::copyTo(packed_, destination);
    }

    bool CPUNativeQuantisedGemmKernel::attachWeights(std::unique_ptr<IPackedWeights> weights)
{
        if (!weights || weights->format() != PackedWeightsFormat::CPU_NATIVE_QUANTISED)
            return false;

        auto *cpu_packed = dynamic_cast<CPUPackedWeights *>(weights.get());
        if (!cpu_packed)
            return false;

        // Portable cross-backend records may carry an additional native
        // block section.  CPU attachment consumes only the eager
        // interleaved representation and lets the wrapper release the
        // unneeded cross-backend section after this move.
        packed_ = cpu_packed->takePacked();
        packed_.numerical_policy = numerical_policy_;
        packed_.releaseSourcePayload();
        if (!packed_.hasInterleavedData())
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] Attached CPU_NATIVE_QUANTISED weights have no eager interleaved data");
            packed_ = CPUNativeQuantisedPackedWeights{};
            return false;
        }
        // Attachment publishes received or detached bytes to execution.
        try
        {
            if (!packed_.publicationSealed())
                packed_.sealPublication();
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] Attached CPU_NATIVE_QUANTISED weights failed metadata admission: " << error.what());
            packed_ = CPUNativeQuantisedPackedWeights{};
            return false;
        }

        valid_ = true;
        return true;
    }

    void CPUNativeQuantisedGemmKernel::releaseWeights()
{
        {
            std::lock_guard<std::mutex> lock(retained_lm_head_shadow_slab_mutex_);
            retained_lm_head_shadow_slab_.reset();
        }
        {
            CPUNativeQuantisedPackedWeights empty;
            packed_ = std::move(empty);
        }
        valid_ = false;
    }

    size_t CPUNativeQuantisedGemmKernel::packedWeightBytes() const
{
        if (!valid_)
            return 0;
        return packed_.native_interleaved.size() +
               packed_.payload.size() +
               packed_.int8_flat.size();
    }

    bool CPUNativeQuantisedGemmKernel::canReleaseSourceWeightTensor() const
{
        return valid_ && !packed_.native_interleaved.empty();
    }

    bool CPUNativeQuantisedGemmKernel::multiply_tensor_with_fused_swiglu(
        const TensorBase *gate,
        const TensorBase *up,
        TensorBase *output,
        int m, int n, int k,
        float alpha, float beta,
        DeviceWorkspaceManager *workspace)
{
        (void)workspace;
        if (!valid_)
            return false;
        if (!gate || !up || !output)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused SwiGLU received null tensor");
            return false;
        }
        if (m <= 0 || n <= 0 || k <= 0)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused SwiGLU invalid dimensions m="
                      << m << " n=" << n << " k=" << k);
            return false;
        }
        if (packed_.N != n || packed_.K != k)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused SwiGLU dimension mismatch: packed N="
                      << packed_.N << " K=" << packed_.K << ", call n=" << n
                      << " k=" << k);
            return false;
        }
        const size_t input_size = static_cast<size_t>(m) * static_cast<size_t>(k);
        const size_t output_size = static_cast<size_t>(m) * static_cast<size_t>(n);
        if (gate->numel() < input_size || up->numel() < input_size || output->numel() < output_size)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused SwiGLU tensor capacity mismatch: gate="
                      << gate->numel() << " up=" << up->numel() << " output=" << output->numel()
                      << ", required input=" << input_size << " output=" << output_size);
            return false;
        }

        requireAdmittedNativeQuantisedWeights(packed_);

        const float *gate_fp32 = gate->data();
        const float *up_fp32 = up->data();
        float *output_fp32 = output->mutable_data();

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const auto &tile_override = debugEnv().cpu_vnni;
        const bool swiglu_amx_or_panel =
            codebook_panels_amx::canUseCodebookPanelAMX(packed_, activeISALevel()) ||
            codebook_panels::supportsCodebookPanelAVX512(packed_);
        if (m >= (swiglu_amx_or_panel ? 3 : 16) && alpha == 1.0f && beta == 0.0f && (k % 16) == 0 &&
            activeISALevel() >= ISALevel::AVX512 &&
            supportsDensePrefillL1AVX512(packed_) &&
            tile_override.n_block_chunks <= 0 &&
            tile_override.k_tile_blocks <= 0 &&
            tile_override.m_unroll <= 0)
        {
            auto shared_q8 = q8Workspace(workspace, m, k);
            (void)partialWorkspace(workspace, m);
            if (tryPrefillNativeL1SwiGLUDownAVX512(
                    packed_, gate_fp32, up_fp32, shared_q8.data(), output_fp32,
                    m, k, numerical_policy_,
                    cpuNativeQuantisedSerialEquivalentPolicyN(n)))
            {
                return true;
            }
        }
#endif
#if defined(__AVX2__)
        {
            const auto &tile_override_avx2 = debugEnv().cpu_vnni;
            if (m >= 3 && alpha == 1.0f && beta == 0.0f && (k % 16) == 0 &&
                activeISALevel() == ISALevel::AVX2 &&
                supportsDensePrefillL1AVX2(packed_) &&
                tile_override_avx2.n_block_chunks <= 0 &&
                tile_override_avx2.k_tile_blocks <= 0 &&
                tile_override_avx2.m_unroll <= 0)
            {
                auto shared_q8 = q8Workspace(workspace, m, k);
                (void)partialWorkspace(workspace, m);
                if (tryPrefillNativeL1SwiGLUDownAVX2(
                        packed_, gate_fp32, up_fp32, shared_q8.data(), output_fp32,
                        m, k, numerical_policy_,
                        cpuNativeQuantisedSerialEquivalentPolicyN(n)))
                {
                    return true;
                }
            }
        }
#endif

        // Apply SwiGLU to get the GEMM input: temp = silu(gate) * up  [m, k]

        // Participants can share weights, but never this live intermediate.
        // The arena owns the admitted tile before inference starts.
        auto swiglu_scratch = CPUInvocationWorkspace::require<float>(
            workspace, kCPUSwiGLUInput, input_size);

        // M=1 decode: use serial SwiGLU to avoid OMP fork/join overhead.
        // For MoE experts with intermediate=512, the 512-element SwiGLU
        // takes ~0.1µs in SIMD vs ~6µs OMP barrier cost.
        if (numerical_policy_ ==
            CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            if (m == 1)
            {
                primitives::compute_swiglu_gpu_aligned_expert_serial(
                    gate_fp32,
                    up_fp32,
                    swiglu_scratch.data(),
                    static_cast<int>(input_size));
            }
            else
            {
                primitives::compute_swiglu_gpu_aligned_expert(
                    gate_fp32,
                    up_fp32,
                    swiglu_scratch.data(),
                    static_cast<int>(input_size));
            }
        }
        else if (m == 1)
        {
            primitives::compute_swiglu_serial(
                gate_fp32,
                up_fp32,
                swiglu_scratch.data(),
                static_cast<int>(input_size));
        }
        else
        {
            primitives::compute_swiglu(
                gate_fp32,
                up_fp32,
                swiglu_scratch.data(),
                static_cast<int>(input_size));
        }

        multiply_native_quantised_with_epilogue(
            packed_, swiglu_scratch.data(), output_fp32, m, n, alpha, beta,
            q8Workspace(workspace, m, k), productWorkspace(workspace, m, n, beta),
            partialWorkspace(workspace, m));
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
        const TensorBase *gate,
        const TensorBase *up,
        TensorBase *output,
        int m, int n, int k,
        float alpha, float beta,
        DeviceWorkspaceManager *workspace)
{
        (void)workspace;
        if (!valid_ || !gate || !up || !output || m < 1 || n <= 0 || k <= 0)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier SwiGLU rejected: valid="
                      << valid_ << " gate=" << (gate != nullptr)
                      << " up=" << (up != nullptr)
                      << " output=" << (output != nullptr)
                      << " m=" << m << " n=" << n << " k=" << k);
            return false;
        }
        if (alpha != 1.0f || beta != 0.0f)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier SwiGLU only supports alpha=1,beta=0; got alpha="
                      << alpha << " beta=" << beta);
            return false;
        }
        if (packed_.N != n || packed_.K != k)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier SwiGLU dimension mismatch: packed N="
                      << packed_.N << " K=" << packed_.K << ", call n=" << n << " k=" << k);
            return false;
        }

        const size_t input_size = static_cast<size_t>(m) * static_cast<size_t>(k);
        const size_t output_size = static_cast<size_t>(m) * static_cast<size_t>(n);
        if (gate->numel() < input_size || up->numel() < input_size || output->numel() < output_size)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier SwiGLU tensor capacity mismatch");
            return false;
        }

        const int live_rows = verifierLiveRows(m);
        // The arena remains admitted for physical m, including empty calls.
        auto swiglu_scratch = CPUInvocationWorkspace::require<float>(
            workspace, kCPUSwiGLUInput, input_size);
        auto shared_q8 = q8Workspace(workspace, m, k);
        (void)partialWorkspace(workspace, m);
        const auto live_input_size = static_cast<size_t>(live_rows) * k;
        const float *gate_fp32 = gate->data();
        const float *up_fp32 = up->data();
        float *output_fp32 = output->mutable_data();
        if (!gate_fp32 || !up_fp32 || !output_fp32)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier SwiGLU requires FP32 host tensors");
            return false;
        }

        if (live_rows == 0) return true;
        const bool perf_enabled =
            PerfStatsCollector::isDomainEnabled("kernel");
        auto perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                       : PerfStatsCollector::Clock::time_point{};
        if (numerical_policy_ ==
            CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            primitives::compute_swiglu_gpu_aligned_expert(
                gate_fp32,
                up_fp32,
                swiglu_scratch.data(),
                static_cast<int>(live_input_size));
        }
        else
        {
            primitives::compute_swiglu(
                gate_fp32,
                up_fp32,
                swiglu_scratch.data(),
                static_cast<int>(live_input_size));
        }
        recordVerifierTiming(
            "cpu_native_quantised_verifier_swiglu_compute",
            perf_start,
            live_rows,
            n,
            k,
            1);

        const int K_blocks = (k + 31) / 32;
        perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                  : PerfStatsCollector::Clock::time_point{};
        quantize_activations_to_q8_1(
            swiglu_scratch.data(),
            shared_q8.data(),
            live_rows,
            k,
            K_blocks,
            numerical_policy_);
        recordVerifierTiming(
            "cpu_native_quantised_verifier_activation_quantize",
            perf_start,
            live_rows,
            n,
            k,
            1);

        perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                  : PerfStatsCollector::Clock::time_point{};
        // One verifier row belongs to the existing decode schedule, not
        // the M>=2 grouped policy table. Consume the already-published Q8
        // bank once; no tensor API reentry or activation requantization.
        if (live_rows == 1)
            gemv_native_quantised_preq(packed_, shared_q8.data(), output_fp32,
                partialWorkspace(workspace, m));
        else
        {
            bool handled_amx = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (live_rows >= 3 && activeISALevel() >= ISALevel::AVX512)
            {
                const CPUNativeQuantisedPackedWeights *const packed_ptrs[1] = {&packed_};
                float *const out_ptrs[1] = {output_fp32};
                const float *const bias_ptrs[1] = {nullptr};
                const int policy_ns[1] = {cpuNativeQuantisedSerialEquivalentPolicyN(n)};
                handled_amx = tryVerifierPreqMultiProjectionAMX(
                    shared_q8.data(), live_rows, k,
                    packed_ptrs, out_ptrs, bias_ptrs, policy_ns, 1);
            }
#endif
#if defined(__AVX2__)
            if (!handled_amx && live_rows >= 3 && activeISALevel() == ISALevel::AVX2)
            {
                const CPUNativeQuantisedPackedWeights *const packed_ptrs[1] = {&packed_};
                float *const out_ptrs[1] = {output_fp32};
                const float *const bias_ptrs[1] = {nullptr};
                const int policy_ns[1] = {cpuNativeQuantisedSerialEquivalentPolicyN(n)};
                handled_amx = tryVerifierPreqMultiProjectionAVX2(
                    shared_q8.data(), live_rows, k,
                    packed_ptrs, out_ptrs, bias_ptrs, policy_ns, 1);
            }
#endif
            if (!handled_amx)
            {
                VerifierRowsPolicy swiglu_policy = VerifierRowsPolicy::Auto;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                // Only select full-K WideRows when N has enough 64-col chunks (>= 2*workers)
                // to saturate all cores without wave-tail starvation; smaller N stays on Auto.
                if (live_rows >= 3 && activeISALevel() >= ISALevel::AVX512)
                {
                    const int workers = nativeQuantisedInvocationWorkerCount();
                    const int n_chunks = (n + 63) / 64;
                    if (n_chunks >= workers * 2)
                    {
                        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(n);
                        const auto cfg = serialTileConfigForPackedMatrix(packed_, policy_n, k, workers);
                        if (!nativeQuantisedUsesKPartitions(cfg.k_tiles))
                            swiglu_policy = VerifierRowsPolicy::WideRows;
                    }
                }
#endif
                gemm_native_quantised_preq_decode_equivalent_rows(
                    packed_, shared_q8.data(), output_fp32,
                    partialWorkspace(workspace, m), live_rows, n,
                    ISAPath::AUTO, swiglu_policy);
            }
        }
        recordVerifierTiming(
            "cpu_native_quantised_verifier_swiglu_down_gemv",
            perf_start,
            live_rows,
            n,
            k,
            1);
        if (PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_grouped_verifier_swiglu_down_calls",
                1.0,
                "gemm",
                "cpu",
                PerfStatsCollector::Tags{
                    {"m", std::to_string(live_rows)},
                    {"n", std::to_string(n)},
                    {"k", std::to_string(k)}});
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::supports_fused_projection() const
{
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::multiply_fused_tensor(
        const TensorBase *input,
        const std::vector<TensorProjectionDesc> &projections,
        int m, int k,
        const IMPIContext *mpi_ctx,
        DeviceWorkspaceManager *workspace)
{
        (void)mpi_ctx;
        (void)workspace;
        for (const auto &projection : projections)
            projection.requireOriginalOutputSlice(k);

        constexpr size_t kMaxFusedProjections = NativeQuantisedFusedRowsPlan::capacity;
        if (!valid_ || !input || m <= 0 || k <= 0 ||
            k != packed_.K || projections.empty() ||
            projections.size() > kMaxFusedProjections)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused projection rejected: valid="
                      << valid_ << " input=" << (input != nullptr)
                      << " m=" << m << " k=" << k
                      << " packed_k=" << packed_.K
                      << " projections=" << projections.size());
            return false;
        }

        const float *input_data = input->data();
        if (!input_data || input->numel() < static_cast<size_t>(m) * k)
            return false;

        std::array<CPUNativeQuantisedGemmKernel *, kMaxFusedProjections>
            vnni_kernels = {};
        std::array<float *, kMaxFusedProjections> outputs = {};
        std::array<const float *, kMaxFusedProjections> biases = {};
        for (size_t i = 0; i < projections.size(); ++i)
        {
            const auto &projection = projections[i];
            auto *vnni = dynamic_cast<CPUNativeQuantisedGemmKernel *>(
                projection.kernel);
            if (!vnni || !vnni->valid_ || !projection.output ||
                projection.n <= 0 || vnni->packed_.K != k ||
                vnni->packed_.N != projection.n ||
                projection.output->numel() <
                    static_cast<size_t>(m) * projection.n ||
                (projection.bias &&
                 projection.bias->numel() < static_cast<size_t>(projection.n)))
            {
                LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused projection contract "
                          "mismatch at index " << i);
                return false;
            }

            requireAdmittedNativeQuantisedWeights(vnni->packed_);
            vnni_kernels[i] = vnni;
            outputs[i] = projection.output->mutable_data();
            biases[i] = projection.bias ? projection.bias->data() : nullptr;
            if (!outputs[i] || (projection.bias && !biases[i]))
                return false;
        }

        const int K_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) /
                             Q8_1Block::BLOCK_SIZE;
        auto shared_q8 = q8Workspace(workspace, m, k);

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const auto &tile_override = debugEnv().cpu_vnni;
        if (m >= 3 && activeISALevel() >= ISALevel::AVX512 &&
            tile_override.n_block_chunks <= 0 &&
            tile_override.k_tile_blocks <= 0 &&
            tile_override.m_unroll <= 0)
        {
            bool all_supported = true;
            std::array<const CPUNativeQuantisedPackedWeights *, kMaxFusedProjections> packed_ptrs{};
            std::array<int, kMaxFusedProjections> policy_ns{};
            for (size_t i = 0; i < projections.size(); ++i)
            {
                const auto &p = vnni_kernels[i]->packed_;
                if (!supportsDensePrefillL1AVX512(p))
                {
                    all_supported = false;
                    break;
                }
                packed_ptrs[i] = &p;
                policy_ns[i] = projections[i].original_output_slice
                    ? projections[i].original_output_slice->policyColumns()
                    : cpuNativeQuantisedSerialEquivalentPolicyN(projections[i].n);
            }
            if (all_supported &&
                tryPrefillNativeL1MultiProjectionAVX512(
                    input_data, shared_q8.data(), m, k, numerical_policy_,
                    packed_ptrs.data(), outputs.data(), biases.data(),
                    policy_ns.data(), static_cast<int>(projections.size())))
            {
                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_native_quantised_small_m_fused_projection_calls",
                        1.0,
                        "gemm",
                        "cpu",
                        PerfStatsCollector::Tags{
                            {"m", std::to_string(m)},
                            {"k", std::to_string(k)},
                            {"projections", std::to_string(projections.size())}});
                }
                return true;
            }
        }
#endif
#if defined(__AVX2__)
        {
            const auto &tile_override_avx2 = debugEnv().cpu_vnni;
            if (m >= 3 && activeISALevel() == ISALevel::AVX2 &&
                tile_override_avx2.n_block_chunks <= 0 &&
                tile_override_avx2.k_tile_blocks <= 0 &&
                tile_override_avx2.m_unroll <= 0)
            {
                bool all_supported = true;
                std::array<const CPUNativeQuantisedPackedWeights *, kMaxFusedProjections> packed_ptrs{};
                std::array<int, kMaxFusedProjections> policy_ns{};
                for (size_t i = 0; i < projections.size(); ++i)
                {
                    const auto &p = vnni_kernels[i]->packed_;
                    if (!supportsDensePrefillL1AVX2(p))
                    {
                        all_supported = false;
                        break;
                    }
                    packed_ptrs[i] = &p;
                    policy_ns[i] = projections[i].original_output_slice
                        ? projections[i].original_output_slice->policyColumns()
                        : cpuNativeQuantisedSerialEquivalentPolicyN(projections[i].n);
                }
                if (all_supported &&
                    tryPrefillNativeL1MultiProjectionAVX2(
                        input_data, shared_q8.data(), m, k, numerical_policy_,
                        packed_ptrs.data(), outputs.data(), biases.data(),
                        policy_ns.data(), static_cast<int>(projections.size())))
                {
                    if (PerfStatsCollector::isDomainEnabled("kernel"))
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            "cpu_native_quantised_small_m_fused_projection_calls",
                            1.0,
                            "gemm",
                            "cpu",
                            PerfStatsCollector::Tags{
                                {"m", std::to_string(m)},
                                {"k", std::to_string(k)},
                                {"projections", std::to_string(projections.size())}});
                    }
                    return true;
                }
            }
        }
#endif

        quantize_activations_to_q8_1(
            input_data,
            shared_q8.data(),
            m,
            k,
            K_blocks,
            numerical_policy_);

        if (m == 1)
        {
            std::array<FusedGemvDesc, kMaxFusedProjections> descriptors = {};
            for (size_t i = 0; i < projections.size(); ++i)
            {
                descriptors[i] = {
                    .packed = &vnni_kernels[i]->packed_,
                    .output = outputs[i],
                    .bias = biases[i],
                    .N = projections[i].n,
                    .policy_n = projections[i].original_output_slice
                        ? projections[i].original_output_slice->policyColumns() : 0,
                };
            }
            gemv_native_quantised_fused_preq(
                shared_q8.data(),
                descriptors.data(),
                fusedPartialWorkspace(workspace),
                static_cast<int>(projections.size()));
            return true;
        }

        for (size_t i = 0; i < projections.size(); ++i)
        {
            auto original_scope = projections[i].beginOriginalOutputSliceScope();
            gemm_native_quantised_preq(
                vnni_kernels[i]->packed_,
                shared_q8.data(),
                outputs[i],
                vnni_kernels[i]->partialWorkspace(workspace, m),
                m,
                projections[i].n);
            if (biases[i])
            {
                apply_bias_epilogue(
                    outputs[i],
                    biases[i],
                    m,
                    projections[i].n,
                    projections[i].n);
            }
        }
        if (PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_small_m_fused_projection_calls",
                1.0,
                "gemm",
                "cpu",
                PerfStatsCollector::Tags{
                    {"m", std::to_string(m)},
                    {"k", std::to_string(k)},
                    {"projections", std::to_string(projections.size())}});
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::multiply_fused_verifier_rows_decode_equivalent(
        const TensorBase *input,
        const std::vector<TensorProjectionDesc> &projections,
        int m, int k,
        const IMPIContext *mpi_ctx,
        DeviceWorkspaceManager *workspace)
{
        (void)mpi_ctx;
        (void)workspace;

        for (const auto &projection : projections)
            projection.requireOriginalOutputSlice(k);

        constexpr size_t kMaxGroupedProjections = NativeQuantisedFusedRowsPlan::capacity;
        if (!valid_ || !input || m < 1 || k <= 0 || k != packed_.K ||
            projections.empty() ||
            projections.size() > kMaxGroupedProjections)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier projection rejected: valid="
                      << valid_ << " input=" << (input != nullptr)
                      << " m=" << m << " k=" << k
                      << " projections=" << projections.size());
            return false;
        }

        const auto projection_work=projectionWorkFor(m);
        const auto *work=projection_work?&*projection_work:nullptr;
        // Query work is one prepared projection. Fused bundles retain their
        // existing no-work contract; do not advertise an unwired work mode.
        if(work&&projections.size()!=1)
            throw std::invalid_argument("CPU query row work requires one prepared projection, without fused bundle");
        const float *input_data = input->data();
        if (!input_data || input->numel() < static_cast<size_t>(m) * k)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier projection rejected: input has no complete host FP32 rows");
            return false;
        }

        std::array<CPUNativeQuantisedGemmKernel *, kMaxGroupedProjections>
            vnni_kernels = {};
        std::array<float *, kMaxGroupedProjections> outputs = {};
        std::array<const float *, kMaxGroupedProjections> biases = {};
        // Validate every descriptor before quantization or projection writes,
        // matching the ordinary fused contract. Compute consumes packed.N/K,
        // so the advertised dimensions cannot substitute smaller capacities.
        for (size_t i = 0; i < projections.size(); ++i)
        {
            const auto &proj = projections[i];
            auto *vnni = dynamic_cast<CPUNativeQuantisedGemmKernel *>(proj.kernel);
            if (!vnni || !vnni->valid_ || !proj.output || proj.n <= 0 ||
                vnni->packed_.K != k || vnni->packed_.N != proj.n ||
                proj.output->numel() < static_cast<size_t>(m) * proj.n ||
                (proj.bias && proj.bias->numel() < static_cast<size_t>(proj.n)))
            {
                LOG_ERROR("[CPUNativeQuantisedGemmKernel] grouped verifier projection rejected at projection "
                          << i << ": native_quantised=" << (vnni != nullptr)
                          << " valid=" << (vnni ? vnni->valid_ : false)
                          << " output=" << (proj.output != nullptr)
                          << " n=" << proj.n);
                return false;
            }

            requireAdmittedNativeQuantisedWeights(vnni->packed_);
            vnni_kernels[i] = vnni;
        }
        for (size_t i = 0; i < projections.size(); ++i)
        {
            const auto &proj = projections[i];
            outputs[i] = proj.output->mutable_data();
            biases[i] = proj.bias ? proj.bias->data() : nullptr;
            if (!outputs[i] || (proj.bias && !biases[i]))
                return false;
        }

        std::array<FusedVerifierRowsDesc, kMaxGroupedProjections>
            fused_descs = {};
        for (size_t i = 0; i < projections.size(); ++i)
        {
            const auto &proj = projections[i];
            float *out_data = outputs[i];

            fused_descs[i] = {
                &vnni_kernels[i]->packed_,
                out_data,
                biases[i],
                proj.n,
                proj.n};
            fused_descs[i].policy_n = proj.original_output_slice
                ? proj.original_output_slice->policyColumns() : 0;
        }

        const int live_rows = work ? m : verifierLiveRows(m);
        auto shared_q8 = q8Workspace(workspace, m, k);
        if (projections.size() == 1)
        {
            auto original_scope = projections.front().beginOriginalOutputSliceScope();
            (void)vnni_kernels.front()->partialWorkspace(workspace, m);
        }
        std::span<float> fused_partials;
        if (projections.size() >= 2)
        {
            fused_partials = fusedPartialWorkspace(workspace);
            // The complete physical admission and current live plan share
            // original per-leaf policy_n; neither may overrun this arena.
            const auto descriptors = std::span<const FusedVerifierRowsDesc>(
                fused_descs.data(), projections.size());
            const auto physical_plan = planNativeQuantisedFusedRows(
                descriptors, m, nativeQuantisedInvocationWorkerCount(), ISAPath::AUTO);
            auto required = physical_plan.sharedPartialFloats();
            if (live_rows > 0 && live_rows != m)
            {
                const auto live_plan = planNativeQuantisedFusedRows(
                    descriptors, live_rows, nativeQuantisedInvocationWorkerCount(), ISAPath::AUTO);
                required = std::max(required, live_plan.sharedPartialFloats());
            }
            if (fused_partials.size() < required)
                throw std::runtime_error("CPU fused projection requires admitted ordered-partial storage");
        }
        if(live_rows==0) {
            (void)llaminar::v2::beginWorkshare(false);
            return true;
        }
        if(work&&!CPUProjectionRowGrid(m,work).beginWorkshare())return true;

        const bool perf_enabled =
            PerfStatsCollector::isDomainEnabled("kernel");
        auto perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                       : PerfStatsCollector::Clock::time_point{};

        const int K_blocks = (k + 31) / 32;
        quantize_activations_to_q8_1(
            input_data,
            shared_q8.data(),
            live_rows,
            k,
            K_blocks,
            numerical_policy_,work);
        recordVerifierTiming(
            "cpu_native_quantised_verifier_projection_activation_quantize",
            perf_start,
            live_rows,
            /*n=*/0,
            k,
            static_cast<int>(projections.size()));

        /*
         * Multi-projection verifier path.
         *
         * GDN/QKV verifier graphs commonly have several projections fed by
         * the same runtime-M hidden-state rows. The older implementation ran
         * one grouped-row GEMV per projection, which was correct but paid
         * an OpenMP team entry and scheduling cost for every projection.
         * This fused descriptor path keeps the exact M=1 decode chunk math
         * and schedules every projection under one OpenMP team.
         */
        if (projections.size() >= 2)
        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (!work && live_rows >= 3 && activeISALevel() >= ISALevel::AVX512)
            {
                std::array<const CPUNativeQuantisedPackedWeights *, kMaxGroupedProjections> amx_packed{};
                std::array<int, kMaxGroupedProjections> amx_policy_ns{};
                for (size_t i = 0; i < projections.size(); ++i)
                {
                    amx_packed[i] = fused_descs[i].packed;
                    amx_policy_ns[i] = fused_descs[i].policy_n > 0
                        ? fused_descs[i].policy_n
                        : cpuNativeQuantisedSerialEquivalentPolicyN(projections[i].n);
                }
                perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                          : PerfStatsCollector::Clock::time_point{};
                if (tryVerifierPreqMultiProjectionAMX(
                        shared_q8.data(), live_rows, k,
                        amx_packed.data(), outputs.data(), biases.data(),
                        amx_policy_ns.data(), static_cast<int>(projections.size())))
                {
                    recordVerifierTiming(
                        "cpu_native_quantised_verifier_projection_fused_gemv",
                        perf_start,
                        live_rows,
                        /*n=*/0,
                        k,
                        static_cast<int>(projections.size()));
                    if (PerfStatsCollector::isDomainEnabled("kernel"))
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            "cpu_native_quantised_fused_grouped_verifier_projection_calls",
                            1.0,
                            "gemm",
                            "cpu",
                            PerfStatsCollector::Tags{
                                {"m", std::to_string(live_rows)},
                                {"k", std::to_string(k)},
                                {"projections", std::to_string(projections.size())}});
                    }
                    return true;
                }
            }
            if (live_rows >= 3 && activeISALevel() >= ISALevel::AVX512)
            {
                const int workers = nativeQuantisedInvocationWorkerCount();
                for (size_t i = 0; i < projections.size(); ++i)
                {
                    if (fused_descs[i].verifier_schedule == VerifierRowsPolicy::Auto &&
                        fused_descs[i].packed)
                    {
                        const auto &p = *fused_descs[i].packed;
                        const int n_chunks = (p.N + 63) / 64;
                        if (n_chunks >= workers * 2)
                        {
                            const int policy_n = fused_descs[i].policy_n > 0 ? fused_descs[i].policy_n : p.N;
                            const auto cfg = serialTileConfigForPackedMatrix(p, policy_n, p.K, workers);
                            if (!nativeQuantisedUsesKPartitions(cfg.k_tiles))
                                fused_descs[i].verifier_schedule = VerifierRowsPolicy::WideRows;
                        }
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if (!work && live_rows >= 3 && activeISALevel() == ISALevel::AVX2)
            {
                std::array<const CPUNativeQuantisedPackedWeights *, kMaxGroupedProjections> avx2_packed{};
                std::array<int, kMaxGroupedProjections> avx2_policy_ns{};
                for (size_t i = 0; i < projections.size(); ++i)
                {
                    avx2_packed[i] = fused_descs[i].packed;
                    avx2_policy_ns[i] = fused_descs[i].policy_n > 0
                        ? fused_descs[i].policy_n
                        : cpuNativeQuantisedSerialEquivalentPolicyN(projections[i].n);
                }
                perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                          : PerfStatsCollector::Clock::time_point{};
                if (tryVerifierPreqMultiProjectionAVX2(
                        shared_q8.data(), live_rows, k,
                        avx2_packed.data(), outputs.data(), biases.data(),
                        avx2_policy_ns.data(), static_cast<int>(projections.size())))
                {
                    recordVerifierTiming(
                        "cpu_native_quantised_verifier_projection_fused_gemv",
                        perf_start,
                        live_rows,
                        /*n=*/0,
                        k,
                        static_cast<int>(projections.size()));
                    if (PerfStatsCollector::isDomainEnabled("kernel"))
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            "cpu_native_quantised_fused_grouped_verifier_projection_calls",
                            1.0,
                            "gemm",
                            "cpu",
                            PerfStatsCollector::Tags{
                                {"m", std::to_string(live_rows)},
                                {"k", std::to_string(k)},
                                {"projections", std::to_string(projections.size())}});
                    }
                    return true;
                }
            }
#endif
            perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                      : PerfStatsCollector::Clock::time_point{};
            if (gemm_native_quantised_fused_verifier_rows_preq(
                    shared_q8.data(),
                    fused_descs.data(),
                    fused_partials,
                    static_cast<int>(projections.size()),
                    live_rows,
                    K_blocks))
            {
                recordVerifierTiming(
                    "cpu_native_quantised_verifier_projection_fused_gemv",
                    perf_start,
                    live_rows,
                    /*n=*/0,
                    k,
                    static_cast<int>(projections.size()));
                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_native_quantised_fused_grouped_verifier_projection_calls",
                        1.0,
                        "gemm",
                        "cpu",
                        PerfStatsCollector::Tags{
                            {"m", std::to_string(live_rows)},
                            {"k", std::to_string(k)},
                            {"projections", std::to_string(projections.size())}});
                }
                return true;
            }

            LOG_ERROR("[CPUNativeQuantisedGemmKernel] fused grouped verifier "
                      "kernel rejected an advertised multi-projection "
                      "NativeQuantised contract");
            recordVerifierTiming(
                "cpu_native_quantised_verifier_projection_fused_gemv_rejected",
                perf_start,
                live_rows,
                /*n=*/0,
                k,
                static_cast<int>(projections.size()));

            return false;
        }

        for (size_t i = 0; i < projections.size(); ++i)
        {
            auto *vnni = vnni_kernels[i];
            const auto &proj = projections[i];
            auto original_scope = proj.beginOriginalOutputSliceScope();
            float *out_data = outputs[i];

            perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                      : PerfStatsCollector::Clock::time_point{};
            bool bias_applied_in_amx = false;
            // The single-descriptor M1 transaction uses its actual
            // prepared decode scheduler. Multi-row transactions retain
            // the grouped scheduler and its unchanged M>=2 contract.
            if (live_rows == 1)
                gemv_native_quantised_preq(vnni->packed_, shared_q8.data(), out_data,
                    vnni->partialWorkspace(workspace, m));
            else
            {
                bool handled_amx = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (!work && live_rows >= 3 && activeISALevel() >= ISALevel::AVX512)
                {
                    const CPUNativeQuantisedPackedWeights *const packed_ptrs[1] = {&vnni->packed_};
                    float *const out_ptrs[1] = {out_data};
                    const float *const bias_ptrs[1] = {biases[i]};
                    const int policy_ns[1] = {cpuNativeQuantisedSerialEquivalentPolicyN(vnni->packed_.N)};
                    handled_amx = tryVerifierPreqMultiProjectionAMX(
                        shared_q8.data(), live_rows, k,
                        packed_ptrs, out_ptrs, bias_ptrs, policy_ns, 1);
                    bias_applied_in_amx = handled_amx;
                }
#endif
#if defined(__AVX2__)
                if (!handled_amx && !work && live_rows >= 3 && activeISALevel() == ISALevel::AVX2)
                {
                    const CPUNativeQuantisedPackedWeights *const packed_ptrs[1] = {&vnni->packed_};
                    float *const out_ptrs[1] = {out_data};
                    const float *const bias_ptrs[1] = {biases[i]};
                    const int policy_ns[1] = {cpuNativeQuantisedSerialEquivalentPolicyN(vnni->packed_.N)};
                    handled_amx = tryVerifierPreqMultiProjectionAVX2(
                        shared_q8.data(), live_rows, k,
                        packed_ptrs, out_ptrs, bias_ptrs, policy_ns, 1);
                    bias_applied_in_amx = handled_amx;
                }
#endif
                if (!handled_amx)
                {
                    VerifierRowsPolicy proj_policy = VerifierRowsPolicy::Auto;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (live_rows >= 3 && activeISALevel() >= ISALevel::AVX512 && !work)
                    {
                        const int workers = nativeQuantisedInvocationWorkerCount();
                        const int n_chunks = (vnni->packed_.N + 63) / 64;
                        if (n_chunks >= workers * 2)
                        {
                            const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(vnni->packed_.N);
                            const auto cfg = serialTileConfigForPackedMatrix(
                                vnni->packed_, policy_n, vnni->packed_.K, workers);
                            if (!nativeQuantisedUsesKPartitions(cfg.k_tiles))
                                proj_policy = VerifierRowsPolicy::WideRows;
                        }
                    }
#endif
                    gemm_native_quantised_preq_decode_equivalent_rows(
                        vnni->packed_, shared_q8.data(), out_data,
                        vnni->partialWorkspace(workspace, m), live_rows, proj.n,
                        ISAPath::AUTO, proj_policy, true, 0, work);
                }
            }
            recordVerifierTiming(
                "cpu_native_quantised_verifier_projection_per_gemv",
                perf_start,
                live_rows,
                proj.n,
                k,
                1);

            if (proj.bias && !bias_applied_in_amx)
            {
                apply_bias_epilogue(out_data, biases[i], live_rows, proj.n, proj.n,work);
            }
        }

        if (PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_grouped_verifier_projection_calls",
                1.0,
                "gemm",
                "cpu",
                PerfStatsCollector::Tags{
                    {"m", std::to_string(live_rows)},
                    {"k", std::to_string(k)},
                    {"projections", std::to_string(projections.size())}});
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::multiply_batched_preq_decode_equivalent(
        const BatchedPrequantizedProjectionDesc *descriptors,
        int descriptor_count,
        int k,
        std::span<float> partial_storage,
        FusedOutputJobOwnership job_ownership)
{
        if (!descriptors || descriptor_count <= 0 ||
            descriptor_count > kMaxBatchedPrequantizedProjections ||
            k <= 0)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] batched pre-quantized "
                      "projection received invalid geometry: descriptors="
                      << descriptor_count << " k=" << k);
            return false;
        }

        // The maximum stack capacity already belongs to this invocation.
        // Standard non-allocating placement array-new starts exactly the
        // live contiguous objects; no heap allocation or array cookie is
        // permitted by this void* placement overload. Default member
        // initializers still establish every field of every live object.
        // Trivial destruction lets their lifetimes end with this backing.
        static_assert(std::is_trivially_destructible_v<FusedVerifierRowsDesc>);
        alignas(FusedVerifierRowsDesc) std::array<std::byte,
            sizeof(FusedVerifierRowsDesc) * kMaxBatchedPrequantizedProjections>
            fused_descriptor_storage;
        auto *const fused_descriptors = ::new (static_cast<void*>(fused_descriptor_storage.data()))
            FusedVerifierRowsDesc[static_cast<size_t>(descriptor_count)];
        int total_rows = 0;
        int max_rows = 0;
        for (int projection = 0;
             projection < descriptor_count;
             ++projection)
        {
            const auto &source = descriptors[projection];
            CPUNativeQuantisedGemmKernel *kernel = source.kernel;
            if (!kernel || !kernel->valid_ || !source.input_q8 ||
                !source.output || source.rows <= 0 || source.n <= 0 ||
                source.ldc < source.n ||
                !source.output_rows.matches(source.output, source.ldc, source.n, source.rows) ||
                kernel->packed_.K != k ||
                kernel->packed_.N != source.n)
            {
                LOG_ERROR("[CPUNativeQuantisedGemmKernel] batched pre-quantized "
                          "projection contract mismatch at descriptor "
                          << projection);
                return false;
            }

            // The explicit three-row mechanism has no singleton/pair alias.
            // Validate the entire source set before any output is touched.
            if (source.verifier_schedule == VerifierRowsPolicy::OrderedThreeRows && source.rows < 3)
            {
                LOG_ERROR("[CPUNativeQuantisedGemmKernel] OrderedThreeRows requires at least three rows at descriptor "
                          << projection);
                return false;
            }

            fused_descriptors[static_cast<size_t>(projection)] = fusedPrequantizedDescriptor(source);
            total_rows += source.rows;
            max_rows = std::max(max_rows, source.rows);
        }

        const bool team_observer =
            !omp_in_parallel() || omp_get_thread_num() == 0;
        const bool perf_enabled =
            team_observer &&
            PerfStatsCollector::isDomainEnabled("kernel");
        const auto perf_start = perf_enabled
                                    ? PerfStatsCollector::Clock::now()
                                    : PerfStatsCollector::Clock::time_point{};
        const int blocks_per_row =
            (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        if (!gemm_native_quantised_fused_verifier_rows_preq(
                nullptr,
                fused_descriptors,
                partial_storage,
                descriptor_count,
                /*default_rows unused by explicit descriptors=*/1,
                blocks_per_row, ISAPath::AUTO, job_ownership))
        {
            return false;
        }

        // Guard before constructing strings/maps: addCounter's own guard
        // cannot prevent allocations while evaluating its arguments.
        if (perf_enabled)
        {
            recordVerifierTiming(
                "cpu_native_quantised_batched_preq_decode_equivalent",
                perf_start,
                total_rows,
                descriptor_count,
                k,
                descriptor_count);
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_batched_preq_decode_equivalent_calls",
                1.0,
                "gemm",
                "cpu",
                {{"descriptors", std::to_string(descriptor_count)},
                 {"total_rows", std::to_string(total_rows)},
                 {"max_rows", std::to_string(max_rows)},
                 {"k", std::to_string(k)},
                 {"team_lifetime", "layer_phase"}});
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::execute_moe_grouped_ffn_transaction_preq_decode_equivalent(
        const BatchedPrequantizedProjectionDesc *gate_up_descriptors,
        int gate_up_count,
        int hidden_width,
        const float *gate_rows,
        const float *up_rows,
        Q8_1Block *activation_q8,
        int route_rows,
        int intermediate,
        int activation_blocks_per_row,
        const BatchedPrequantizedProjectionDesc *down_descriptors,
        int down_count,
        std::span<float> partial_storage,
        FusedOutputJobOwnership gate_up_ownership,
        FusedOutputJobOwnership down_ownership,
        std::optional<GroupedDownRouteOrder> down_route_order,
        float swiglu_limit)
{
        if (!gate_up_descriptors || gate_up_count <= 0 ||
            !down_descriptors || down_count <= 0 ||
            !gate_rows || !up_rows || !activation_q8 ||
            hidden_width <= 0 || route_rows <= 0 || intermediate <= 0 ||
            activation_blocks_per_row <= 0)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] MoE verifier transaction "
                      "received an incomplete descriptor or buffer contract");
            return false;
        }

        auto validate_bundle = [](const BatchedPrequantizedProjectionDesc *descriptors,
                                  int count,
                                  int expected_k,
                                  const char *phase) -> bool
        {
            if (count > kMaxBatchedPrequantizedProjections)
                return false;
            for (int projection = 0; projection < count; ++projection)
            {
                const auto &source = descriptors[projection];
                CPUNativeQuantisedGemmKernel *kernel = source.kernel;
                if (!kernel || !kernel->valid_ || !source.input_q8 ||
                    !source.output || source.rows <= 0 || source.n <= 0 ||
                    source.ldc < source.n ||
                    !source.output_rows.matches(source.output, source.ldc, source.n, source.rows) ||
                    kernel->packed_.K != expected_k ||
                    kernel->packed_.N != source.n)
                {
                    LOG_ERROR("[CPUNativeQuantisedGemmKernel] MoE grouped FFN "
                              << phase << " descriptor " << projection
                              << " violates the eager pre-quantized contract");
                    return false;
                }
            }
            return true;
        };
        if (!validate_bundle(
                gate_up_descriptors,
                gate_up_count,
                hidden_width,
                "gate/up") ||
            !validate_bundle(
                down_descriptors,
                down_count,
                intermediate,
                "down"))
        {
            return false;
        }

        requireDisjointIndexedBatchedOutputs({gate_up_descriptors, static_cast<size_t>(gate_up_count)});
        const std::span down_bundle{down_descriptors, static_cast<size_t>(down_count)};
        if (down_route_order)
            requireGroupedDownRoutePartition(down_bundle, route_rows, *down_route_order);
        else
            requireDisjointIndexedBatchedOutputs(down_bundle);

        // Both explicit phases must be legal before gate/up can mutate any
        // payload. The same original planner is used again under the actual
        // team; no alternate eligibility model or arithmetic is introduced.
        requireBatchedOutputJobOwnership(gate_up_descriptors, gate_up_count, gate_up_ownership);
        requireBatchedOutputJobOwnership(down_descriptors, down_count, down_ownership);

        std::atomic<bool> transaction_ok{true};
        auto execute_participant = [&]()
        {
            if (!multiply_batched_preq_decode_equivalent(
                    gate_up_descriptors,
                    gate_up_count,
                    hidden_width, partial_storage, gate_up_ownership))
            {
                transaction_ok.store(false, std::memory_order_relaxed);
            }

            swiglu_quantize_activations_to_q8_1(
                gate_rows,
                up_rows,
                activation_q8,
                route_rows,
                intermediate,
                activation_blocks_per_row,
                gate_up_descriptors[0].kernel->numerical_policy_,
                swiglu_limit);

            if (!multiply_batched_preq_decode_equivalent(
                    down_descriptors,
                    down_count,
                    intermediate, partial_storage, down_ownership))
            {
                transaction_ok.store(false, std::memory_order_relaxed);
            }
        };
        OMP_WORKSHARE_REGION(execute_participant);

        const bool completed =
            transaction_ok.load(std::memory_order_relaxed);
        if (!completed)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] MoE verifier transaction "
                      "failed inside its stable OpenMP team");
            return false;
        }

        if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
            PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_moe_grouped_ffn_transactions",
                1.0,
                "gemm",
                "cpu",
                {{"gate_up_descriptors", std::to_string(gate_up_count)},
                 {"down_descriptors", std::to_string(down_count)},
                 {"route_rows", std::to_string(route_rows)},
                 {"hidden_width", std::to_string(hidden_width)},
                 {"intermediate", std::to_string(intermediate)},
                 {"team_lifetime", "complete_moe_ffn"}});
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::multiply_fused_router_q8_hidden_grouped_decode_equivalent(
        const Q8_1Block *input_q8,
        const std::vector<TensorProjectionDesc> &projections,
        int m,
        int k,
        std::span<float> partial_storage)
{
        for (const auto &projection : projections)
            projection.requireOriginalOutputSlice(k);

        constexpr size_t kMaxRouterQ8Projections = NativeQuantisedFusedRowsPlan::capacity;
        if (!valid_ || !input_q8 || m < 1 || k <= 0 ||
            projections.empty() ||
            projections.size() > kMaxRouterQ8Projections)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel] router-Q8 projection rejected: valid="
                      << valid_ << " input_q8=" << (input_q8 != nullptr)
                      << " m=" << m << " k=" << k
                      << " projections=" << projections.size());
            return false;
        }

        const int K_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) /
                             Q8_1Block::BLOCK_SIZE;
        std::array<CPUNativeQuantisedGemmKernel *, kMaxRouterQ8Projections>
            vnni_kernels = {};
        for (size_t i = 0; i < projections.size(); ++i)
        {
            const auto &projection = projections[i];
            auto *vnni = dynamic_cast<CPUNativeQuantisedGemmKernel *>(projection.kernel);
            if (!vnni || !vnni->valid_ || !projection.output ||
                projection.n <= 0 || vnni->packed_.K != k ||
                vnni->packed_.N != projection.n)
            {
                LOG_ERROR("[CPUNativeQuantisedGemmKernel] router-Q8 projection "
                          "contract mismatch at index "
                          << i);
                return false;
            }
            vnni_kernels[i] = vnni;
        }

        const bool perf_enabled =
            PerfStatsCollector::isDomainEnabled("kernel");
        const auto perf_start = perf_enabled
                                    ? PerfStatsCollector::Clock::now()
                                    : PerfStatsCollector::Clock::time_point{};

        if (m == 1)
        {
            std::array<FusedGemvDesc, kMaxRouterQ8Projections>
                descriptors = {};
            for (size_t i = 0; i < projections.size(); ++i)
            {
                const auto &projection = projections[i];
                auto &descriptor = descriptors[i];
                descriptor.policy_n = projection.original_output_slice
                    ? projection.original_output_slice->policyColumns() : 0;
                descriptor.packed = &vnni_kernels[i]->packed_;
                descriptor.output = projection.output->mutable_data();
                descriptor.bias = projection.bias ? projection.bias->data() : nullptr;
                descriptor.N = projection.n;
                if (!descriptor.output || (projection.bias && !descriptor.bias))
                    return false;
            }
            gemv_native_quantised_fused_preq(
                input_q8,
                descriptors.data(),
                partial_storage,
                static_cast<int>(projections.size()));
        }
        else
        {
            std::array<FusedVerifierRowsDesc, kMaxRouterQ8Projections>
                descriptors = {};
            for (size_t i = 0; i < projections.size(); ++i)
            {
                const auto &projection = projections[i];
                float *output = projection.output->mutable_data();
                const float *bias = projection.bias ? projection.bias->data() : nullptr;
                if (!output || (projection.bias && !bias))
                    return false;
                descriptors[i] = {
                    &vnni_kernels[i]->packed_,
                    output,
                    bias,
                    projection.n,
                    projection.n};
                descriptors[i].policy_n = projection.original_output_slice
                    ? projection.original_output_slice->policyColumns() : 0;
            }

            if (!gemm_native_quantised_fused_verifier_rows_preq(
                    input_q8,
                    descriptors.data(),
                    partial_storage,
                    static_cast<int>(projections.size()),
                    m,
                    K_blocks))
            {
                LOG_ERROR("[CPUNativeQuantisedGemmKernel] router-Q8 fused verifier "
                          "kernel rejected an advertised NativeQuantised contract");
                return false;
            }
        }

        recordVerifierTiming(
            "cpu_native_quantised_router_q8_reused_projection_gemv",
            perf_start,
            m,
            /*n=*/0,
            k,
            static_cast<int>(projections.size()));
        if (perf_enabled)
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_router_q8_grouped_decode_equivalent_projection_calls",
                1.0,
                "gemm",
                "cpu",
                {{"m", std::to_string(m)},
                 {"k", std::to_string(k)},
                 {"projections", std::to_string(projections.size())},
                 {"path", m == 1 ? "decode" : "grouped_rows"}});
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::multiply_fused_expert_down(
        const FusedExpertDownDesc *descs, int num_descs,
        int m, int k, DeviceWorkspaceManager *workspace)
{
        if (!descs || m != 1 || num_descs < 1 ||
            num_descs > kMaxBatchedPrequantizedProjections || k <= 0)
            return false;

        // Verify all kernels are CPUNativeQuantisedGemmKernel
        for (int i = 0; i < num_descs; ++i)
        {
            auto *vnni = dynamic_cast<CPUNativeQuantisedGemmKernel *>(descs[i].kernel);
            if (!vnni || !vnni->valid_ || !descs[i].input ||
                !descs[i].output || descs[i].n <= 0 ||
                vnni->packed_.K != k || vnni->packed_.N != descs[i].n)
                return false;
        }

        const int K_blocks = (k + 31) / 32;

        // Quantize each expert's FP32 input to Q8_1
        // Use a contiguous buffer for all experts' Q8_1 blocks
        auto multi_q8 = q8Workspace(workspace, num_descs, k);

        auto quantize_inputs = [&]() {
            for (int i = 0; i < num_descs; ++i)
            {
                auto *vnni = static_cast<CPUNativeQuantisedGemmKernel *>(
                    descs[i].kernel);
                Q8_1Block *A_q8 = multi_q8.data() + static_cast<size_t>(i) * K_blocks;
                const float *input_data = descs[i].input;
                int kb = 0;
#if defined(__AVX512F__)
                for (; kb + 1 < K_blocks; kb += 2)
                    quantizeTwoActivationBlocks(
                        input_data + kb * 32,
                        A_q8[kb],
                        A_q8[kb + 1],
                        vnni->numerical_policy_);
#endif
                for (; kb < K_blocks; ++kb)
                    quantizeActivationBlock(
                        input_data + kb * 32,
                        A_q8[kb],
                        std::min(32, k - kb * 32),
                        vnni->numerical_policy_);
            }
        };
        // One retained team shares the complete distinct-input bank.
        // Publish it once, then let every worker enter the fused launcher.
        if (omp_in_parallel())
        {
#pragma omp single
            { quantize_inputs(); }
        }
        else
            quantize_inputs();

        std::array<FusedGemvMultiInputDesc,
                   kMaxBatchedPrequantizedProjections>
            mi_descs = {};
        for (int i = 0; i < num_descs; ++i)
        {
            auto *vnni = static_cast<CPUNativeQuantisedGemmKernel *>(descs[i].kernel);
            auto &d = mi_descs[static_cast<size_t>(i)];
            d.A_q8 = multi_q8.data() + static_cast<size_t>(i) * K_blocks;
            d.packed = &vnni->packed_;
            d.output = descs[i].output;
            d.N = descs[i].n;
        }

        // Single OMP region with nowait between expert projections
        gemv_fused_multi_input_preq(
            mi_descs.data(),
                fusedPartialWorkspace(workspace),
            num_descs);

        if (PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_fused_expert_down_calls",
                1.0,
                "gemm",
                "cpu",
                PerfStatsCollector::Tags{
                    {"m", std::to_string(m)},
                    {"k", std::to_string(k)},
                    {"experts", std::to_string(num_descs)}});
        }

        return true;
    }

    void CPUNativeQuantisedGemmKernel::requireGroupedDownRoutePartition(
        std::span<const BatchedPrequantizedProjectionDesc> projections,
        int route_rows, const GroupedDownRouteOrder &order)
{
        const auto destinations = order.expert_major_destinations;
        if (destinations.size() != static_cast<size_t>(route_rows) ||
            order.local_to_expert.size() != destinations.size())
            throw std::invalid_argument("Grouped Down requires a complete live route order");

        const auto &first = projections.front();
        size_t offset = 0;
        for (const auto &projection : projections)
        {
            const auto indices = projection.output_rows.indexBytes();
            const auto rows = static_cast<size_t>(projection.rows);
            if (projection.output != first.output || projection.ldc != first.ldc ||
                rows > destinations.size() - offset || indices.data != destinations.data() + offset ||
                indices.size != rows * sizeof(int))
                throw std::invalid_argument("Grouped Down descriptors do not partition one output bank");
            offset += rows;
        }
        if (offset != destinations.size())
            throw std::invalid_argument("Grouped Down descriptors do not cover the live route order");

        const auto destination_to_local = order.destination_to_local;
        for (size_t expert_row = 0; expert_row < destinations.size(); ++expert_row)
        {
            int local_slot = destinations[expert_row];
            if (!destination_to_local.empty())
            {
                if (static_cast<size_t>(local_slot) >= destination_to_local.size())
                    throw std::invalid_argument("Grouped Down names a destination outside the original route order");
                local_slot = destination_to_local[local_slot];
            }
            if (static_cast<size_t>(local_slot) >= order.local_to_expert.size() ||
                order.local_to_expert[local_slot] != static_cast<int>(expert_row))
                throw std::invalid_argument("Grouped Down destinations do not have unique original owners");
        }
    }

    void CPUNativeQuantisedGemmKernel::requireDisjointIndexedBatchedOutputs(
        std::span<const BatchedPrequantizedProjectionDesc> projections)
{
        if (std::none_of(projections.begin(), projections.end(),
                [](const auto &projection) { return static_cast<bool>(projection.output_rows); }))
            return;

        struct Cursor
        {
            const BatchedPrequantizedProjectionDesc *projection;
            float *address;
            int row;
        };
        std::array<Cursor, kMaxBatchedPrequantizedProjections> cursors;
        auto end = cursors.begin();
        for (const auto &projection : projections)
            *end++ = {&projection, projection.output_rows.rowAddress(
                projection.output, projection.ldc, 0), 0};
        const auto later = [](const Cursor &left, const Cursor &right) {
            return reinterpret_cast<std::uintptr_t>(left.address) >
                reinterpret_cast<std::uintptr_t>(right.address);
        };
        std::make_heap(cursors.begin(), end, later);
        storage_proof::Bytes previous;
        while (end != cursors.begin())
        {
            std::pop_heap(cursors.begin(), end, later);
            auto &cursor = *--end;
            const auto &projection = *cursor.projection;
            const storage_proof::Bytes current{cursor.address, static_cast<size_t>(projection.n) * sizeof(float)};
            storage_proof::requireDisjoint(previous, current);
            previous = current;
            if (++cursor.row != projection.rows)
            {
                cursor.address = projection.output_rows.rowAddress(projection.output, projection.ldc, cursor.row);
                std::push_heap(cursors.begin(), ++end, later);
            }
        }
    }

    FusedVerifierRowsDesc CPUNativeQuantisedGemmKernel::fusedPrequantizedDescriptor(const BatchedPrequantizedProjectionDesc &source)
{
        return {
            .packed = &source.kernel->packed_,
            .output = source.output,
            .bias = source.bias,
            .N = source.n,
            .ldc = source.ldc,
            .rows = source.rows,
            .input = source.input_q8,
            .decode_schedule = DecodeSchedulePolicy::Auto,
            .verifier_schedule = source.rows > 1
                ? source.verifier_schedule
                : VerifierRowsPolicy::Auto,
            .purpose = source.purpose,
            .output_rows = source.output_rows,
        };
    }

    void CPUNativeQuantisedGemmKernel::requireBatchedOutputJobOwnership(const BatchedPrequantizedProjectionDesc *descriptors,
        int count, FusedOutputJobOwnership ownership)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
        // The native ARM schedule owns N directly; only Auto/Current exist.
        (void)descriptors; (void)count;
        requireNativeNEONFusedOutputJobOwnership(ownership);
#else
        (void)fusedOutputJobOwnershipName(ownership);
        if (ownership == FusedOutputJobOwnership::Current || ownership == FusedOutputJobOwnership::Auto) return;
        alignas(FusedVerifierRowsDesc) std::array<std::byte,
            sizeof(FusedVerifierRowsDesc) * kMaxBatchedPrequantizedProjections> descriptor_storage;
        auto *const fused = ::new (static_cast<void *>(descriptor_storage.data()))
            FusedVerifierRowsDesc[static_cast<size_t>(count)];
        for (int member = 0; member < count; ++member)
            fused[member] = fusedPrequantizedDescriptor(descriptors[member]);
        alignas(FusedVerifierRowsPlan) std::array<std::byte,
            sizeof(FusedVerifierRowsPlan) * kMaxBatchedPrequantizedProjections> plan_storage;
        detail::NativeQuantisedFusedRowsLiveView live_plan(plan_storage, static_cast<size_t>(count));
        const auto bundle = detail::fillNativeQuantisedFusedRowsPlans(
            live_plan.mutableProjections(), {fused, static_cast<size_t>(count)},
            1, nativeQuantisedInvocationWorkerCount());
        detail::requireFusedOutputJobOwnership(ownership,
            {fused, static_cast<size_t>(count)}, live_plan.projections(), bundle.partial_route);
#endif
    }

    std::optional<ProjectionRowWork> CPUNativeQuantisedGemmKernel::projectionWorkFor(int physicalRows)
{
        const auto *scoped=currentProjectionRowWork(physicalRows);
        if(!scoped)return std::nullopt;
        auto work=*scoped;
        if(const auto *requests=ITensorGemm::VerifierKernelModeScope::requestsFor(physicalRows))
            work=work.withInheritedRequests(*requests);
        else if(const auto *prefix=ITensorGemm::VerifierKernelModeScope::prefixForFloating(physicalRows))
            work=work.withInheritedPrefix(*prefix);
        (void)CPUProjectionRowGrid(physicalRows,&work);
        return work;
    }

    int CPUNativeQuantisedGemmKernel::verifierLiveRows(int physical_rows)
{
        const auto* rows = ITensorGemm::VerifierKernelModeScope::rowsFor(physical_rows);
        if (!rows) return physical_rows;
        const int count = rows->countOwner() ? *rows->countOwner() : rows->countCapacity();
        const int live = rows->activeRowsFor(count);
        if (live < 0)
            throw std::invalid_argument("CPU verifier live count exceeds its admitted row extent");
        return live;
    }

    std::span<float> CPUNativeQuantisedGemmKernel::fusedPartialWorkspace(DeviceWorkspaceManager *workspace)
{
        return CPUInvocationWorkspace::available<float>(workspace, kCPUProjectionPartials);
    }

    std::span<float> CPUNativeQuantisedGemmKernel::productWorkspace(DeviceWorkspaceManager *workspace, int rows, int columns, float beta)
{
        if (beta == 0.f) return {};
        return CPUInvocationWorkspace::require<float>(workspace, kCPUProjectionProduct,
            CPUInvocationWorkspace::multiply(static_cast<size_t>(rows), static_cast<size_t>(columns)));
    }

    std::span<float> CPUNativeQuantisedGemmKernel::partialWorkspace(DeviceWorkspaceManager *workspace, int rows) const
{
        return CPUInvocationWorkspace::require<float>(workspace, kCPUProjectionPartials,
            nativeQuantisedProjectionPartialFloats(packed_, rows));
    }

    std::span<Q8_1Block> CPUNativeQuantisedGemmKernel::q8Workspace(DeviceWorkspaceManager *workspace, int rows, int columns)
{
        return CPUInvocationWorkspace::require<Q8_1Block>(workspace, kCPUProjectionQ8,
            cpuProjectionQ8Blocks(rows, columns));
    }

    void CPUNativeQuantisedGemmKernel::recordVerifierTiming(
        const char *name,
        PerfStatsCollector::Clock::time_point start,
        int m,
        int n,
        int k,
        int projections)
{
        if (!PerfStatsCollector::isDomainEnabled("kernel"))
            return;

        const auto end = PerfStatsCollector::Clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        PerfStatsCollector::Tags tags{
            {"m", std::to_string(m)},
            {"k", std::to_string(k)},
            {"projections", std::to_string(projections)}};
        if (n > 0)
            tags.emplace("n", std::to_string(n));
        PerfStatsCollector::recordTimingNs(
            "kernel",
            name ? name : "cpu_native_quantised_verifier_unknown",
            ns > 0 ? static_cast<uint64_t>(ns) : 0,
            "gemm",
            "cpu",
            std::move(tags));
    }


#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    namespace
    {
        constexpr int kPrefillQ8HalfStripMaxRows = 48;
        constexpr int kPrefillQ8HalfKbBlock = 64;

        // Inlined zero-vzeroupper AVX-512 two-block Q8_1 quantizer with fused A_u8 (^0x80)
        // and FP32 scale publication. Strictly 0-ULP bit-identical to quantizeTwoActivationBlocks
        // for both GPUAlignedExpert and BackendNative policies.
        [[gnu::always_inline]] inline void quantizeTwoBlocksU8PrefillAVX512(
            const float *__restrict__ src,
            Q8_1Block &first,
            Q8_1Block &second,
            uint8_t *__restrict__ u8_first,
            uint8_t *__restrict__ u8_second,
            int16_t *__restrict__ low_first,
            int16_t *__restrict__ low_second,
            float *__restrict__ dr_first,
            float *__restrict__ dr_second,
            CPUProjectionNumericalPolicy policy) noexcept
        {
            const __m128i sign8 = _mm_set1_epi8(static_cast<char>(-128));
            if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                const __m512 v0 = _mm512_loadu_ps(src + 0);
                const __m512 v1 = _mm512_loadu_ps(src + 16);
                const __m512 v2 = _mm512_loadu_ps(src + 32);
                const __m512 v3 = _mm512_loadu_ps(src + 48);

                const float max0 = _mm512_reduce_max_ps(
                    _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
                const float max1 = _mm512_reduce_max_ps(
                    _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3)));

                uint32_t mb0 = 0, mb1 = 0;
                std::memcpy(&mb0, &max0, sizeof(mb0));
                std::memcpy(&mb1, &max1, sizeof(mb1));
                const float raw0 = ((mb0 & 0x7fffffffu) != 0u)
                    ? (max0 * MoEProjectionNumericalContract::q8_scale_multiplier)
                    : 1.0f;
                const float raw1 = ((mb1 & 0x7fffffffu) != 0u)
                    ? (max1 * MoEProjectionNumericalContract::q8_scale_multiplier)
                    : 1.0f;

                const __m128 raw_pair = _mm_set_ps(1.0f, 1.0f, raw1, raw0);
                const __m128 clamped_pair = _mm_min_ps(
                    _mm_max_ps(raw_pair, _mm_set1_ps(0x1p-24f)),
                    _mm_set1_ps(65504.0f));
                const uint32_t d_packed = static_cast<uint32_t>(_mm_cvtsi128_si32(
                    _mm_cvtps_ph(clamped_pair, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                const uint16_t d0 = static_cast<uint16_t>(d_packed & 0xffffu);
                const uint16_t d1 = static_cast<uint16_t>(d_packed >> 16u);

                const __m512 vmin = _mm512_set1_ps(-127.0f);
                const __m512 vmax = _mm512_set1_ps(127.0f);
                const __m512 vinv0 = _mm512_set1_ps(cpu::prepared_half_reciprocal::reciprocal(d0));
                const __m512 vinv1 = _mm512_set1_ps(cpu::prepared_half_reciprocal::reciprocal(d1));

                const __m512i q0 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v0, vinv0))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m512i q1 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v1, vinv0))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m512i q2 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v2, vinv1))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m512i q3 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v3, vinv1))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

                const __m128i b0 = _mm512_cvtepi32_epi8(q0);
                const __m128i b1 = _mm512_cvtepi32_epi8(q1);
                const __m128i b2 = _mm512_cvtepi32_epi8(q2);
                const __m128i b3 = _mm512_cvtepi32_epi8(q3);

                first.d = d0;
                _mm_storeu_si128(reinterpret_cast<__m128i *>(first.qs), b0);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(first.qs + 16), b1);

                second.d = d1;
                _mm_storeu_si128(reinterpret_cast<__m128i *>(second.qs), b2);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(second.qs + 16), b3);

                if (low_first)
                {
                    const int low0 = _mm512_reduce_add_epi32(q0);
                    const int hi0 = _mm512_reduce_add_epi32(q1);
                    const int low1 = _mm512_reduce_add_epi32(q2);
                    const int hi1 = _mm512_reduce_add_epi32(q3);
                    first.sum_qs = static_cast<int16_t>(low0 + hi0);
                    second.sum_qs = static_cast<int16_t>(low1 + hi1);
                    *low_first = static_cast<int16_t>(low0);
                    *low_second = static_cast<int16_t>(low1);
                }
                else
                {
                    first.sum_qs = static_cast<int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1)));
                    second.sum_qs = static_cast<int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q2, q3)));
                }

                if (u8_first)
                {
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(u8_first), _mm_xor_si128(b0, sign8));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(u8_first + 16), _mm_xor_si128(b1, sign8));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(u8_second), _mm_xor_si128(b2, sign8));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(u8_second + 16), _mm_xor_si128(b3, sign8));
                }
                if (dr_first)
                {
                    const __m128 dr_pair = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_packed)));
                    *dr_first = _mm_cvtss_f32(dr_pair);
                    *dr_second = _mm_cvtss_f32(_mm_shuffle_ps(dr_pair, dr_pair, 1));
                }
                return;
            }
            simd::quantize_two_blocks_avx512(src, first, second);
            if (low_first)
            {
                *low_first = static_cast<int16_t>(q6k_detail::activationLowHalfSum(first));
                *low_second = static_cast<int16_t>(q6k_detail::activationLowHalfSum(second));
            }
            if (u8_first)
            {
                const __m256i sign8_256 = _mm256_set1_epi8(static_cast<char>(-128));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(u8_first),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(first.qs)), sign8_256));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(u8_second),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(second.qs)), sign8_256));
            }
            if (dr_first)
            {
                *dr_first = nativeQuantisedFP16ScaleToFP32(first.d);
                *dr_second = nativeQuantisedFP16ScaleToFP32(second.d);
            }
        }

        inline void computeQ8ChunkSumW128AVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int kb_start,
            int kb_end,
            int32_t (*sum_w)[64]) noexcept
        {
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const __m512i ones = _mm512_set1_epi8(1);
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
                __m512i s2 = _mm512_setzero_si512(), s3 = _mm512_setzero_si512();
                for (int g = 0; g < 8; ++g)
                {
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                    s0 = _mm512_dpbusd_epi32(s0, ones, _mm512_load_si512(gp + 0));
                    s1 = _mm512_dpbusd_epi32(s1, ones, _mm512_load_si512(gp + 64));
                    s2 = _mm512_dpbusd_epi32(s2, ones, _mm512_load_si512(gp + 128));
                    s3 = _mm512_dpbusd_epi32(s3, ones, _mm512_load_si512(gp + 192));
                }
                const int idx = kb - kb_start;
                _mm512_store_si512(sum_w[idx] + 0, _mm512_slli_epi32(s0, 7));
                _mm512_store_si512(sum_w[idx] + 16, _mm512_slli_epi32(s1, 7));
                _mm512_store_si512(sum_w[idx] + 32, _mm512_slli_epi32(s2, 7));
                _mm512_store_si512(sum_w[idx] + 48, _mm512_slli_epi32(s3, 7));
            }
        }

        // Flipped-operand Q8_0 AVX-512 kernel (R=1..6 x 2 ZMM, 0 ZMM spills): consumes
        // pre-flipped unsigned activations (a ^ 0x80), precomputed FP32 scales, and per-chunk
        // weight-sum offsets to eliminate weight vpxord, per-block FP16 decode/NaN branches,
        // and cross-core 128B/256B half-chunk spatial-prefetch waste.
        template <CPUProjectionNumericalPolicy Policy, int R>
        inline void gemm_q8_avx512_fullchunk_u8_rows_impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const uint8_t *A_u8_rows,
            const float *dr_rows,
            size_t kb_stride,
            const int32_t (*sum_w)[64],
            int sum_w_kb0,
            float (*tile)[64],
            int chunk,
            int zh,
            int kb0,
            int kb1,
            bool first) noexcept
        {
            static_assert(R >= 1 && R <= 6);
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t z_byte_off = static_cast<size_t>(zh) * 128u;
            const int col_off = zh * 32;

            const uint8_t *ap[R];
            const float *dp[R];
            __m512 fp0[R], fp1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                ap[r] = A_u8_rows + static_cast<size_t>(r) * kb_stride * 32u;
                dp[r] = dr_rows + static_cast<size_t>(r) * kb_stride;
                fp0[r] = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[r] + col_off + 0);
                fp1[r] = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[r] + col_off + 16);
            }

            for (int kb = kb0; kb < kb1; ++kb)
            {
                const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                __m512i i0[R], i1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    i0[r] = _mm512_setzero_si512();
                    i1[r] = _mm512_setzero_si512();
                }

                for (int g = 0; g < 8; ++g)
                {
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + z_byte_off;
                    const __m512i b0 = _mm512_load_si512(gp + 0);
                    const __m512i b1 = _mm512_load_si512(gp + 64);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t w;
                        std::memcpy(&w, ap[r] + static_cast<size_t>(kb) * 32u + static_cast<size_t>(g) * 4u, 4);
                        const __m512i a_bc = _mm512_set1_epi32(w);
                        i0[r] = _mm512_dpbusd_epi32(i0[r], a_bc, b0);
                        i1[r] = _mm512_dpbusd_epi32(i1[r], a_bc, b1);
                    }
                }

                const uint16_t *const sc_ptr =
                    reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + col_off;
                const __m512 s0 = loadScales512(packed, sc_ptr + 0);
                const __m512 s1 = loadScales512(packed, sc_ptr + 16);
                const __m512i sw0 = _mm512_load_si512(sum_w[kb - sum_w_kb0] + col_off + 0);
                const __m512i sw1 = _mm512_load_si512(sum_w[kb - sum_w_kb0] + col_off + 16);
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const float dr = dp[r][kb];
                    fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], sw0), s0, dr, Policy);
                    fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], sw1), s1, dr, Policy);
                }
            }

#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                _mm512_store_ps(tile[r] + col_off + 0, fp0[r]);
                _mm512_store_ps(tile[r] + col_off + 16, fp1[r]);
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        __attribute__((noinline)) void gemm_q8_avx512_fullchunk_u8_kspan(
            const CPUNativeQuantisedPackedWeights &packed,
            const uint8_t *A_u8_strip,
            const float *dr_strip,
            int strip_rows,
            size_t kb_stride,
            const int32_t (*precomp_sum_w)[64],
            int precomp_kb0,
            float (*tile)[64],
            int chunk,
            int num_halves,
            int kb_start,
            int kb_end) noexcept
        {
            alignas(64) int32_t local_sum_w[kPrefillQ8HalfKbBlock][64];
            for (int kb0 = kb_start; kb0 < kb_end; kb0 += kPrefillQ8HalfKbBlock)
            {
                const int kb1 = std::min(kb0 + kPrefillQ8HalfKbBlock, kb_end);
                const bool first = (kb0 == kb_start);
                const int32_t (*sw_ptr)[64] = precomp_sum_w;
                int sw_kb0 = precomp_kb0;
                if (!sw_ptr)
                {
                    computeQ8ChunkSumW128AVX512(packed, chunk, kb0, kb1, local_sum_w);
                    sw_ptr = local_sum_w;
                    sw_kb0 = kb0;
                }
                for (int zh = 0; zh < num_halves; ++zh)
                {
                    int rr = 0;
                    for (; rr + 6 <= strip_rows; rr += 6)
                    {
                        gemm_q8_avx512_fullchunk_u8_rows_impl<Policy, 6>(
                            packed, A_u8_strip + static_cast<size_t>(rr) * kb_stride * 32u,
                            dr_strip + static_cast<size_t>(rr) * kb_stride,
                            kb_stride, sw_ptr, sw_kb0, tile + rr, chunk, zh, kb0, kb1, first);
                    }
                    const int rem = strip_rows - rr;
                    if (rem == 5)
                        gemm_q8_avx512_fullchunk_u8_rows_impl<Policy, 5>(
                            packed, A_u8_strip + static_cast<size_t>(rr) * kb_stride * 32u,
                            dr_strip + static_cast<size_t>(rr) * kb_stride,
                            kb_stride, sw_ptr, sw_kb0, tile + rr, chunk, zh, kb0, kb1, first);
                    else if (rem == 4)
                        gemm_q8_avx512_fullchunk_u8_rows_impl<Policy, 4>(
                            packed, A_u8_strip + static_cast<size_t>(rr) * kb_stride * 32u,
                            dr_strip + static_cast<size_t>(rr) * kb_stride,
                            kb_stride, sw_ptr, sw_kb0, tile + rr, chunk, zh, kb0, kb1, first);
                    else if (rem == 3)
                        gemm_q8_avx512_fullchunk_u8_rows_impl<Policy, 3>(
                            packed, A_u8_strip + static_cast<size_t>(rr) * kb_stride * 32u,
                            dr_strip + static_cast<size_t>(rr) * kb_stride,
                            kb_stride, sw_ptr, sw_kb0, tile + rr, chunk, zh, kb0, kb1, first);
                    else if (rem == 2)
                        gemm_q8_avx512_fullchunk_u8_rows_impl<Policy, 2>(
                            packed, A_u8_strip + static_cast<size_t>(rr) * kb_stride * 32u,
                            dr_strip + static_cast<size_t>(rr) * kb_stride,
                            kb_stride, sw_ptr, sw_kb0, tile + rr, chunk, zh, kb0, kb1, first);
                    else if (rem == 1)
                        gemm_q8_avx512_fullchunk_u8_rows_impl<Policy, 1>(
                            packed, A_u8_strip + static_cast<size_t>(rr) * kb_stride * 32u,
                            dr_strip + static_cast<size_t>(rr) * kb_stride,
                            kb_stride, sw_ptr, sw_kb0, tile + rr, chunk, zh, kb0, kb1, first);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        inline void foldFullChunkPartitionAVX512(
            float (*total)[64],
            const float (*part)[64],
            int strip_rows,
            int num_halves) noexcept
        {
            const int cols = num_halves * 32;
            for (int rr = 0; rr < strip_rows; ++rr)
            {
                for (int c = 0; c < cols; c += 16)
                {
                    const __m512 t = _mm512_load_ps(total[rr] + c);
                    const __m512 p = _mm512_load_ps(part[rr] + c);
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        _mm512_store_ps(total[rr] + c, addOrderedAVX512(t, p));
                    else
                        _mm512_store_ps(total[rr] + c, _mm512_add_ps(t, p));
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        __attribute__((noinline)) void gemm_q8_avx512_l1_fullchunk_u8_band(
            const CPUNativeQuantisedPackedWeights &packed,
            const uint8_t *A_u8_band,
            const float *dr_band,
            int band_rows,
            int k_blocks,
            float *dst_band,
            size_t dst_ldc,
            const float *bias_chunk,
            int chunk,
            int k_tiles,
            int bpt,
            int cols_in_chunk) noexcept
        {
            const size_t kb_stride = static_cast<size_t>(k_blocks);
            const size_t col_offset = static_cast<size_t>(chunk) * 64u;
            const int num_halves = (cols_in_chunk > 32) ? 2 : 1;
            alignas(64) int32_t sum_w_full[kPrefillQ8HalfKbBlock][64];
            const int32_t (*precomp_sw)[64] = nullptr;
            if (k_blocks <= kPrefillQ8HalfKbBlock)
            {
                computeQ8ChunkSumW128AVX512(packed, chunk, 0, k_blocks, sum_w_full);
                precomp_sw = sum_w_full;
            }
            alignas(64) float total[kPrefillQ8HalfStripMaxRows][64];
            alignas(64) float part[kPrefillQ8HalfStripMaxRows][64];

            for (int sub = 0; sub < band_rows; sub += kPrefillQ8HalfStripMaxRows)
            {
                const int sr = std::min(kPrefillQ8HalfStripMaxRows, band_rows - sub);
                const uint8_t *const a_sub = A_u8_band + static_cast<size_t>(sub) * kb_stride * 32u;
                const float *const d_sub = dr_band + static_cast<size_t>(sub) * kb_stride;

                if (k_tiles <= 1)
                {
                    gemm_q8_avx512_fullchunk_u8_kspan<Policy>(
                        packed, a_sub, d_sub, sr, kb_stride, precomp_sw, 0,
                        total, chunk, num_halves, 0, k_blocks);
                }
                else
                {
                    for (int kt = 0; kt < k_tiles; ++kt)
                    {
                        const int kb_start = std::min(kt * bpt, k_blocks);
                        const int kb_end = std::min(kb_start + bpt, k_blocks);
                        if (kb_start >= kb_end)
                        {
                            if (kt == 0)
                            {
                                for (int rr = 0; rr < sr; ++rr)
                                    std::memset(total[rr], 0, static_cast<size_t>(num_halves) * 32u * sizeof(float));
                            }
                            else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                const __m512 z = _mm512_setzero_ps();
                                const int cols = num_halves * 32;
                                for (int rr = 0; rr < sr; ++rr)
                                    for (int c = 0; c < cols; c += 16)
                                        _mm512_store_ps(total[rr] + c, addOrderedAVX512(_mm512_load_ps(total[rr] + c), z));
                            }
                            continue;
                        }
                        float (*dst_tile)[64] = (kt == 0) ? total : part;
                        gemm_q8_avx512_fullchunk_u8_kspan<Policy>(
                            packed, a_sub, d_sub, sr, kb_stride, precomp_sw, 0,
                            dst_tile, chunk, num_halves, kb_start, kb_end);
                        if (kt > 0)
                            foldFullChunkPartitionAVX512<Policy>(total, part, sr, num_halves);
                    }
                }

                if (cols_in_chunk == 64)
                {
                    if (bias_chunk)
                    {
                        const __m512 bv0 = _mm512_loadu_ps(bias_chunk + 0);
                        const __m512 bv1 = _mm512_loadu_ps(bias_chunk + 16);
                        const __m512 bv2 = _mm512_loadu_ps(bias_chunk + 32);
                        const __m512 bv3 = _mm512_loadu_ps(bias_chunk + 48);
                        for (int rr = 0; rr < sr; ++rr)
                        {
                            float *dst = dst_band + static_cast<size_t>(sub + rr) * dst_ldc + col_offset;
                            _mm512_storeu_ps(dst + 0, _mm512_add_ps(_mm512_load_ps(total[rr] + 0), bv0));
                            _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(total[rr] + 16), bv1));
                            _mm512_storeu_ps(dst + 32, _mm512_add_ps(_mm512_load_ps(total[rr] + 32), bv2));
                            _mm512_storeu_ps(dst + 48, _mm512_add_ps(_mm512_load_ps(total[rr] + 48), bv3));
                        }
                    }
                    else
                    {
                        for (int rr = 0; rr < sr; ++rr)
                        {
                            float *dst = dst_band + static_cast<size_t>(sub + rr) * dst_ldc + col_offset;
                            _mm512_storeu_ps(dst + 0, _mm512_load_ps(total[rr] + 0));
                            _mm512_storeu_ps(dst + 16, _mm512_load_ps(total[rr] + 16));
                            _mm512_storeu_ps(dst + 32, _mm512_load_ps(total[rr] + 32));
                            _mm512_storeu_ps(dst + 48, _mm512_load_ps(total[rr] + 48));
                        }
                    }
                }
                else
                {
                    for (int rr = 0; rr < sr; ++rr)
                    {
                        float *dst = dst_band + static_cast<size_t>(sub + rr) * dst_ldc + col_offset;
                        if (bias_chunk)
                        {
                            for (int c = 0; c < cols_in_chunk; ++c)
                                dst[c] = total[rr][c] + bias_chunk[c];
                        }
                        else
                        {
                            std::memcpy(dst, total[rr], static_cast<size_t>(cols_in_chunk) * sizeof(float));
                        }
                    }
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy, int R>
        inline void gemm_q8_avx512_halfchunk_rows_impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *A_q8_rows,
            size_t kb_stride_q8,
            float (*tile)[32],
            int chunk,
            int zbase,
            int kb0,
            int kb1,
            bool first) noexcept
        {
            static_assert(R >= 1 && R <= 6);
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t z_byte_off = static_cast<size_t>(zbase) * 64u;
            const int sc_off = zbase * 16;

            const Q8_1Block *rp[R];
            __m512 fp0[R], fp1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                rp[r] = A_q8_rows + static_cast<size_t>(r) * kb_stride_q8;
                fp0[r] = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[r] + 0);
                fp1[r] = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[r] + 16);
            }

            const __m512i sign_bit = _mm512_set1_epi8(-128);
            for (int kb = kb0; kb < kb1; ++kb)
            {
                const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                __m512i i0[R], i1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    i0[r] = _mm512_setzero_si512();
                    i1[r] = _mm512_setzero_si512();
                }

                for (int g = 0; g < 8; ++g)
                {
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + z_byte_off;
                    const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit);
                    const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t w;
                        std::memcpy(&w, rp[r][kb].qs + g * 4, 4);
                        const __m512i a_bc = _mm512_set1_epi32(w);
                        i0[r] = _mm512_dpbusd_epi32(i0[r], b0, a_bc);
                        i1[r] = _mm512_dpbusd_epi32(i1[r], b1, a_bc);
                    }
                }

                const uint16_t *const sc_ptr =
                    reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + sc_off;
                const __m512 s0 = loadScales512(packed, sc_ptr + 0);
                const __m512 s1 = loadScales512(packed, sc_ptr + 16);
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const Q8_1Block &ar = rp[r][kb];
                    const __m512i ub = _mm512_set1_epi32(static_cast<int32_t>(ar.sum_qs) * 128);
                    const float dr = nativeQuantisedFP16ScaleToFP32(ar.d);
                    fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], ub), s0, dr, Policy);
                    fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], ub), s1, dr, Policy);
                }
            }

#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                _mm512_store_ps(tile[r] + 0, fp0[r]);
                _mm512_store_ps(tile[r] + 16, fp1[r]);
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        __attribute__((noinline)) void gemm_q8_avx512_halfchunk_kspan(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *A_q8_strip,
            int strip_rows,
            size_t kb_stride_q8,
            float (*tile)[32],
            int chunk,
            int zbase,
            int kb_start,
            int kb_end) noexcept
        {
            for (int kb0 = kb_start; kb0 < kb_end; kb0 += kPrefillQ8HalfKbBlock)
            {
                const int kb1 = std::min(kb0 + kPrefillQ8HalfKbBlock, kb_end);
                const bool first = (kb0 == kb_start);
                int rr = 0;
                for (; rr + 6 <= strip_rows; rr += 6)
                {
                    gemm_q8_avx512_halfchunk_rows_impl<Policy, 6>(
                        packed, A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8,
                        kb_stride_q8, tile + rr, chunk, zbase, kb0, kb1, first);
                }
                const int rem = strip_rows - rr;
                if (rem == 5)
                    gemm_q8_avx512_halfchunk_rows_impl<Policy, 5>(
                        packed, A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8,
                        kb_stride_q8, tile + rr, chunk, zbase, kb0, kb1, first);
                else if (rem == 4)
                    gemm_q8_avx512_halfchunk_rows_impl<Policy, 4>(
                        packed, A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8,
                        kb_stride_q8, tile + rr, chunk, zbase, kb0, kb1, first);
                else if (rem == 3)
                    gemm_q8_avx512_halfchunk_rows_impl<Policy, 3>(
                        packed, A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8,
                        kb_stride_q8, tile + rr, chunk, zbase, kb0, kb1, first);
                else if (rem == 2)
                    gemm_q8_avx512_halfchunk_rows_impl<Policy, 2>(
                        packed, A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8,
                        kb_stride_q8, tile + rr, chunk, zbase, kb0, kb1, first);
                else if (rem == 1)
                    gemm_q8_avx512_halfchunk_rows_impl<Policy, 1>(
                        packed, A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8,
                        kb_stride_q8, tile + rr, chunk, zbase, kb0, kb1, first);
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        inline void foldHalfChunkPartitionAVX512(
            float (*total)[32],
            const float (*part)[32],
            int strip_rows) noexcept
        {
            for (int rr = 0; rr < strip_rows; ++rr)
            {
                const __m512 t0 = _mm512_load_ps(total[rr] + 0);
                const __m512 t1 = _mm512_load_ps(total[rr] + 16);
                const __m512 p0 = _mm512_load_ps(part[rr] + 0);
                const __m512 p1 = _mm512_load_ps(part[rr] + 16);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm512_store_ps(total[rr] + 0, addOrderedAVX512(t0, p0));
                    _mm512_store_ps(total[rr] + 16, addOrderedAVX512(t1, p1));
                }
                else
                {
                    _mm512_store_ps(total[rr] + 0, _mm512_add_ps(t0, p0));
                    _mm512_store_ps(total[rr] + 16, _mm512_add_ps(t1, p1));
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        __attribute__((noinline)) void gemm_q8_avx512_l1_halfchunk_band(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *A_q8_band,
            int band_rows,
            int k_blocks,
            float *dst_band,
            size_t dst_ldc,
            const float *bias_half,
            int chunk,
            int zbase,
            int k_tiles,
            int bpt,
            int cols_in_half) noexcept
        {
            const size_t kb_stride_q8 = static_cast<size_t>(k_blocks);
            const size_t col_offset = static_cast<size_t>(chunk) * 64u + static_cast<size_t>(zbase) * 16u;
            alignas(64) float total[kPrefillQ8HalfStripMaxRows][32];
            alignas(64) float part[kPrefillQ8HalfStripMaxRows][32];

            for (int sub = 0; sub < band_rows; sub += kPrefillQ8HalfStripMaxRows)
            {
                const int sr = std::min(kPrefillQ8HalfStripMaxRows, band_rows - sub);
                const Q8_1Block *const a_sub = A_q8_band + static_cast<size_t>(sub) * kb_stride_q8;

                if (k_tiles <= 1)
                {
                    gemm_q8_avx512_halfchunk_kspan<Policy>(
                        packed, a_sub, sr, kb_stride_q8, total, chunk, zbase, 0, k_blocks);
                }
                else
                {
                    for (int kt = 0; kt < k_tiles; ++kt)
                    {
                        const int kb_start = std::min(kt * bpt, k_blocks);
                        const int kb_end = std::min(kb_start + bpt, k_blocks);
                        if (kb_start >= kb_end)
                        {
                            if (kt == 0)
                            {
                                for (int rr = 0; rr < sr; ++rr)
                                    std::memset(total[rr], 0, 32u * sizeof(float));
                            }
                            else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                const __m512 z = _mm512_setzero_ps();
                                for (int rr = 0; rr < sr; ++rr)
                                {
                                    _mm512_store_ps(total[rr] + 0, addOrderedAVX512(_mm512_load_ps(total[rr] + 0), z));
                                    _mm512_store_ps(total[rr] + 16, addOrderedAVX512(_mm512_load_ps(total[rr] + 16), z));
                                }
                            }
                            continue;
                        }
                        float (*dst_tile)[32] = (kt == 0) ? total : part;
                        gemm_q8_avx512_halfchunk_kspan<Policy>(
                            packed, a_sub, sr, kb_stride_q8, dst_tile, chunk, zbase, kb_start, kb_end);
                        if (kt > 0)
                            foldHalfChunkPartitionAVX512<Policy>(total, part, sr);
                    }
                }

                if (cols_in_half == 32)
                {
                    if (bias_half)
                    {
                        const __m512 bv0 = _mm512_loadu_ps(bias_half + 0);
                        const __m512 bv1 = _mm512_loadu_ps(bias_half + 16);
                        for (int rr = 0; rr < sr; ++rr)
                        {
                            float *dst = dst_band + static_cast<size_t>(sub + rr) * dst_ldc + col_offset;
                            _mm512_storeu_ps(dst + 0, _mm512_add_ps(_mm512_load_ps(total[rr] + 0), bv0));
                            _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(total[rr] + 16), bv1));
                        }
                    }
                    else
                    {
                        for (int rr = 0; rr < sr; ++rr)
                        {
                            float *dst = dst_band + static_cast<size_t>(sub + rr) * dst_ldc + col_offset;
                            _mm512_storeu_ps(dst + 0, _mm512_load_ps(total[rr] + 0));
                            _mm512_storeu_ps(dst + 16, _mm512_load_ps(total[rr] + 16));
                        }
                    }
                }
                else
                {
                    for (int rr = 0; rr < sr; ++rr)
                    {
                        float *dst = dst_band + static_cast<size_t>(sub + rr) * dst_ldc + col_offset;
                        if (bias_half)
                        {
                            for (int c = 0; c < cols_in_half; ++c)
                                dst[c] = total[rr][c] + bias_half[c];
                        }
                        else
                        {
                            std::memcpy(dst, total[rr], static_cast<size_t>(cols_in_half) * sizeof(float));
                        }
                    }
                }
            }
        }

        struct PrefillQ8HalfProjMeta
        {
            const CPUNativeQuantisedPackedWeights *packed = nullptr;
            float *output = nullptr;
            const float *bias = nullptr;
            int half_chunks = 0;
            int prefix_half_chunks = 0;
            int full_chunks = 0;
            int prefix_full_chunks = 0;
            int k_tiles = 1;
            int bpt = 1;
            bool is_sym_q8 = false;
            bool needs_low_sum = false;
            bool needs_q5_sum = false;
            bool needs_qsums = false;
            bool use_amx = false;
            bool use_nt_store = false;
        };

        void runPrefillNativeFullChunkBundleInTeam(
            const Q8_1Block *shared_q8,
            const uint8_t *a_u8,
            const int16_t *low_all,
            const float *dr_all,
            int m,
            int k_blocks,
            const PrefillQ8HalfProjMeta *metas,
            int num_projections,
            int total_full_chunks,
            int row_bands,
            const codebook_panels_amx::PrepackedAMXInputView *prepacked_a = nullptr,
            const int16_t *q5_all = nullptr,
            const std::array<int16_t, 4> *qsums_all = nullptr) noexcept
        {
#if LLAMINAR_COMPILED_WITH_AMX
            codebook_panels_amx::AMXWorkerRegionGuard amx_worker_guard;
#endif
            const bool tile_aligned_bands = (prepacked_a != nullptr && prepacked_a->a_q8 != nullptr);
            const int total_tiles = (m + 15) >> 4;
            const int eff_bands = tile_aligned_bands ? std::min(row_bands, std::max(1, total_tiles)) : row_bands;
            const int total_tasks = total_full_chunks * eff_bands;
            const int base_band = m / eff_bands;
            const int rem_band = m % eff_bands;
            const int base_tiles = total_tiles / eff_bands;
            const int rem_tiles = total_tiles % eff_bands;
            bool any_nt = false;
            for (int p = 0; p < num_projections; ++p)
                any_nt = any_nt || metas[p].use_nt_store;

#pragma omp for schedule(dynamic, 1) nowait
            for (int task = 0; task < total_tasks; ++task)
            {
                const int chunk_global = task / eff_bands;
                const int band = task % eff_bands;
                int row_begin = 0;
                int band_rows = 0;
                int band_tile_begin = 0;
                if (tile_aligned_bands)
                {
                    band_tile_begin = band * base_tiles + std::min(band, rem_tiles);
                    const int band_tiles = base_tiles + (band < rem_tiles ? 1 : 0);
                    row_begin = band_tile_begin * 16;
                    band_rows = std::min(m - row_begin, band_tiles * 16);
                }
                else
                {
                    row_begin = band * base_band + std::min(band, rem_band);
                    band_rows = base_band + (band < rem_band ? 1 : 0);
                }
                if (band_rows <= 0)
                    continue;

                int p = 0;
                while (p + 1 < num_projections && chunk_global >= metas[p + 1].prefix_full_chunks)
                    ++p;
                const auto &meta = metas[p];
                const int chunk = chunk_global - meta.prefix_full_chunks;
                const int col_start = chunk * 64;
                const int cols_in_chunk = std::min(64, meta.packed->N - col_start);
                if (cols_in_chunk <= 0)
                    continue;

                const size_t blk_offset = static_cast<size_t>(row_begin) * static_cast<size_t>(k_blocks);
                const float *const dr_band = dr_all ? (dr_all + blk_offset) : nullptr;
                float *const dst_band =
                    meta.output + static_cast<size_t>(row_begin) * static_cast<size_t>(meta.packed->N);
                const float *const bias_chunk = meta.bias ? (meta.bias + col_start) : nullptr;

#if LLAMINAR_COMPILED_WITH_AMX
                if (meta.use_amx)
                {
                    const Q8_1Block *const q8_band = shared_q8 + blk_offset;
                    const int16_t *const low_band = (meta.needs_low_sum && low_all) ? (low_all + blk_offset) : nullptr;
                    codebook_panels_amx::PrepackedAMXInputView band_prepacked{};
                    const codebook_panels_amx::PrepackedAMXInputView *pre_ptr = nullptr;
                    if (tile_aligned_bands)
                    {
                        band_prepacked = *prepacked_a;
                        band_prepacked.row_tile_offset = prepacked_a->row_tile_offset + band_tile_begin;
                        band_prepacked.total_rows = band_rows;
                        pre_ptr = &band_prepacked;
                    }
                    codebook_panels_amx::runCodebookContiguousBandPanelAMX(
                        *meta.packed, q8_band, low_band, dr_band, band_rows, k_blocks, dst_band,
                        static_cast<size_t>(meta.packed->N), bias_chunk,
                        chunk, meta.k_tiles, meta.bpt, cols_in_chunk,
                        meta.use_nt_store && cols_in_chunk == 64, pre_ptr);
                    continue;
                }
#endif
                if (meta.is_sym_q8)
                {
                    const uint8_t *const a_band = a_u8 + blk_offset * 32u;
                    if (meta.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        gemm_q8_avx512_l1_fullchunk_u8_band<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                            *meta.packed, a_band, dr_band, band_rows, k_blocks, dst_band,
                            static_cast<size_t>(meta.packed->N), bias_chunk,
                            chunk, meta.k_tiles, meta.bpt, cols_in_chunk);
                    }
                    else
                    {
                        gemm_q8_avx512_l1_fullchunk_u8_band<CPUProjectionNumericalPolicy::BackendNative>(
                            *meta.packed, a_band, dr_band, band_rows, k_blocks, dst_band,
                            static_cast<size_t>(meta.packed->N), bias_chunk,
                            chunk, meta.k_tiles, meta.bpt, cols_in_chunk);
                    }
                }
                else
                {
                    const Q8_1Block *const q8_band = shared_q8 + blk_offset;
                    const int16_t *const low_band = (meta.needs_low_sum && low_all) ? (low_all + blk_offset) : nullptr;
                    const int16_t *const q5_band = (meta.needs_q5_sum && q5_all) ? (q5_all + blk_offset) : nullptr;
                    const std::array<int16_t, 4> *const qsums_band =
                        (meta.needs_qsums && qsums_all) ? (qsums_all + blk_offset) : nullptr;
                    codebook_panels::runCodebookContiguousBandPanelAVX512(
                        *meta.packed, q8_band, low_band, dr_band, band_rows, k_blocks, dst_band,
                        static_cast<size_t>(meta.packed->N), bias_chunk,
                        chunk, meta.k_tiles, meta.bpt, cols_in_chunk,
                        meta.use_nt_store && cols_in_chunk == 64,
                        q5_band, qsums_band);
                }
            }
            if (any_nt)
                _mm_sfence();
#pragma omp barrier
        }

        int choosePrefillFullChunkRowBands(
            int m, int total_full_chunks, int workers, bool any_panel,
            bool any_amx = false, int k_blocks = 0) noexcept
        {
            if (any_amx && k_blocks > 0)
            {
                if (total_full_chunks <= 0)
                    return 1;
                const size_t eff_l2 = std::max<size_t>(
                    size_t{256u * 1024u}, codebook_panels_amx::detectedCacheSizesAMX().l2_bytes);
                const int slice_kb = std::min(k_blocks, 32);
                const size_t bytes_per_tile_slice = static_cast<size_t>(slice_kb) * 576u;
                const size_t a_slice_bytes = static_cast<size_t>((m + 15) >> 4) * bytes_per_tile_slice;
                const int l2_slice_band = std::clamp(
                    static_cast<int>((eff_l2 / 2u) / bytes_per_tile_slice) * 16, 32, 512);
                const int l2_bands =
                    (total_full_chunks >= std::max(1, workers) * 4 && a_slice_bytes > (eff_l2 / 2u) && m > l2_slice_band)
                        ? ((m + l2_slice_band - 1) / l2_slice_band)
                        : 1;
                if (workers <= 1)
                    return l2_bands;
                const int target_tasks = workers * 2;
                const int parallel_bands = (total_full_chunks >= target_tasks)
                    ? 1
                    : ((target_tasks + total_full_chunks - 1) / total_full_chunks);
                const int min_band = std::max(16, std::min(l2_slice_band, 64) / 2);
                const int max_by_rows = std::max(1, m / min_band);
                return std::clamp(std::max(l2_bands, parallel_bands), 1, max_by_rows);
            }
            if (!any_amx && any_panel && k_blocks > 0)
            {
                if (total_full_chunks <= 0)
                    return 1;
                const size_t eff_l2 = std::max<size_t>(
                    size_t{256u * 1024u}, avx512_cache_plan::detectedCacheSizesAVX512().l2_bytes);
                const int slice_kb = std::min(k_blocks, 16);
                const size_t bytes_per_row_slice = static_cast<size_t>(slice_kb) * 40u;
                const size_t a_slice_bytes = static_cast<size_t>(m) * bytes_per_row_slice;
                const int l2_slice_band = std::clamp(
                    (static_cast<int>((eff_l2 / 2u) / bytes_per_row_slice) / 6) * 6, 24, 512);
                const int l2_bands =
                    (total_full_chunks >= std::max(1, workers) * 4 && a_slice_bytes > (eff_l2 / 2u) && m > l2_slice_band)
                        ? ((m + l2_slice_band - 1) / l2_slice_band)
                        : 1;
                if (workers <= 1)
                    return l2_bands;
                const int target_tasks = workers * 2;
                const int parallel_bands = (total_full_chunks >= target_tasks)
                    ? 1
                    : ((target_tasks + total_full_chunks - 1) / total_full_chunks);
                const int min_band = std::max(12, std::min(l2_slice_band, 48) / 2);
                const int max_by_rows = std::max(1, m / min_band);
                return std::clamp(std::max(l2_bands, parallel_bands), 1, max_by_rows);
            }
            if (workers <= 1 || total_full_chunks <= 0)
                return 1;
            const int target_tasks = workers * (any_panel ? 2 : 4);
            if (total_full_chunks >= target_tasks)
                return 1;
            const int desired = (target_tasks + total_full_chunks - 1) / total_full_chunks;
            const int max_by_rows = std::max(1, m / (any_panel ? 36 : 24));
            return std::clamp(desired, 1, max_by_rows);
        }

        void runPrefillQ8HalfChunkBundleInTeam(
            const Q8_1Block *shared_q8,
            int m,
            int k_blocks,
            const PrefillQ8HalfProjMeta *metas,
            int num_projections,
            int total_half_chunks,
            int row_bands) noexcept
        {
            const int total_tasks = total_half_chunks * row_bands;
            const int base_band = m / row_bands;
            const int rem_band = m % row_bands;

#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < total_tasks; ++task)
            {
                const int hc_global = task / row_bands;
                const int band = task % row_bands;
                const int row_begin = band * base_band + std::min(band, rem_band);
                const int band_rows = base_band + (band < rem_band ? 1 : 0);
                if (band_rows <= 0)
                    continue;

                int p = 0;
                while (p + 1 < num_projections && hc_global >= metas[p + 1].prefix_half_chunks)
                    ++p;
                const auto &meta = metas[p];
                const int hc_local = hc_global - meta.prefix_half_chunks;
                const int chunk = hc_local >> 1;
                const int zbase = (hc_local & 1) << 1;
                const int col_start = hc_local * 32;
                const int cols_in_half = std::min(32, meta.packed->N - col_start);
                if (cols_in_half <= 0)
                    continue;

                const Q8_1Block *const a_band =
                    shared_q8 + static_cast<size_t>(row_begin) * static_cast<size_t>(k_blocks);
                float *const dst_band =
                    meta.output + static_cast<size_t>(row_begin) * static_cast<size_t>(meta.packed->N);
                const float *const bias_half = meta.bias ? (meta.bias + col_start) : nullptr;
                if (meta.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    gemm_q8_avx512_l1_halfchunk_band<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                        *meta.packed, a_band, band_rows, k_blocks, dst_band,
                        static_cast<size_t>(meta.packed->N), bias_half,
                        chunk, zbase, meta.k_tiles, meta.bpt, cols_in_half);
                }
                else
                {
                    gemm_q8_avx512_l1_halfchunk_band<CPUProjectionNumericalPolicy::BackendNative>(
                        *meta.packed, a_band, band_rows, k_blocks, dst_band,
                        static_cast<size_t>(meta.packed->N), bias_half,
                        chunk, zbase, meta.k_tiles, meta.bpt, cols_in_half);
                }
            }
        }

        int choosePrefillQ8RowBands(int m, int total_half_chunks, int workers) noexcept
        {
            if (workers <= 1 || total_half_chunks <= 0)
                return 1;
            const int target_tasks = workers * 3;
            if (total_half_chunks >= target_tasks)
                return 1;
            const int desired = (target_tasks + total_half_chunks - 1) / total_half_chunks;
            const int max_by_rows = std::max(1, m / 15);
            return std::clamp(desired, 1, max_by_rows);
        }

        bool tryPrefillNativeL1MultiProjectionAVX512(
            const float *A_fp32,
            Q8_1Block *shared_q8,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept
        {
            constexpr int kMaxProjs = static_cast<int>(NativeQuantisedFusedRowsPlan::capacity);
            const bool amx_ready = codebook_panels_amx::canUseAMXInt8(ISALevel::AVX512);
            if (!A_fp32 || !shared_q8 || m < 3 || k <= 0 ||
                num_projections <= 0 || num_projections > kMaxProjs)
            {
                return false;
            }
            const bool in_team = ::llaminar::v2::inLexicalWorkshare();
            const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            std::array<PrefillQ8HalfProjMeta, NativeQuantisedFusedRowsPlan::capacity> metas{};
            int total_half_chunks = 0;
            int total_full_chunks = 0;
            bool any_q8_u8 = false;
            bool any_panel = false;
            bool any_amx = false;
            bool any_low_sum = false;
            bool any_q5_sum = false;
            bool any_qsums = false;
            for (int p = 0; p < num_projections; ++p)
            {
                const auto *packed = packed_ptrs[p];
                if (!packed || !packed->hasInterleavedData() || !outputs[p] ||
                    packed->K != k || packed->blocks_per_row != k_blocks)
                {
                    return false;
                }
                const bool use_amx =
                    amx_ready &&
                    codebook_panels_amx::supportsCodebookPanelAMX(*packed) &&
                    m >= codebook_panels_amx::codebookPanelMinRowsAMX(*packed);
                const int panel_min_m = (num_projections == 1)
                    ? codebook_panels::codebookPanelMinPrefillRowsAVX512(*packed)
                    : 3;
                const bool is_panel =
                    !use_amx &&
                    codebook_panels::supportsCodebookPanelAVX512(*packed) &&
                    m >= panel_min_m;
                const bool is_sym_q8 =
                    !use_amx && !is_panel &&
                    packed->usesSignedInt8SingleScale() && !packed->is_asymmetric;
                if (!use_amx && !is_sym_q8 && !is_panel)
                    return false;
                const bool needs_low = use_amx
                    ? codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*packed)
                    : (is_panel && codebook_panels::codebookPanelNeedsLowHalfSumAVX512(*packed));
                const bool needs_q5 = is_panel && codebook_panels::codebookPanelNeedsQ5SumAVX512(*packed);
                const bool needs_qs = is_panel && codebook_panels::codebookPanelNeedsQuarterSumAVX512(*packed);
                any_q8_u8 = any_q8_u8 || is_sym_q8;
                any_panel = any_panel || is_panel || use_amx;
                any_amx = any_amx || use_amx;
                any_low_sum = any_low_sum || needs_low;
                any_q5_sum = any_q5_sum || needs_q5;
                any_qsums = any_qsums || needs_qs;

                const auto serial_cfg = serialTileConfigForPackedMatrix(
                    *packed, policy_ns[p], packed->K, workers);
                const int k_tiles = nativeQuantisedUsesKPartitions(serial_cfg.k_tiles)
                    ? serial_cfg.k_tiles : 1;
                const int bpt = (k_blocks + k_tiles - 1) / k_tiles;
                const int hc = (packed->N + 31) / 32;
                const int fc = (packed->N + 63) / 64;
                const bool use_nt = use_amx
                    ? codebook_panels_amx::shouldUseNTStoreAMX(m, static_cast<size_t>(packed->N), outputs[p])
                    : (is_panel &&
                       avx512_cache_plan::shouldUseNTStoreAVX512(m, static_cast<size_t>(packed->N), outputs[p]));
                metas[static_cast<size_t>(p)] = PrefillQ8HalfProjMeta{
                    .packed = packed,
                    .output = outputs[p],
                    .bias = biases[p],
                    .half_chunks = hc,
                    .prefix_half_chunks = total_half_chunks,
                    .full_chunks = fc,
                    .prefix_full_chunks = total_full_chunks,
                    .k_tiles = k_tiles,
                    .bpt = bpt,
                    .is_sym_q8 = is_sym_q8,
                    .needs_low_sum = needs_low,
                    .needs_q5_sum = needs_q5,
                    .needs_qsums = needs_qs,
                    .use_amx = use_amx,
                    .use_nt_store = use_nt,
                };
                total_half_chunks += hc;
                total_full_chunks += fc;
            }
            if (total_half_chunks <= 0)
                return false;
            if (!any_panel && m < 16)
                return false;

            const int full_row_bands = choosePrefillFullChunkRowBands(
                m, total_full_chunks, workers, any_panel, any_amx, k_blocks);
            const int amx_num_tiles = (m + 15) >> 4;
            bool any_amx_needs_sum = false;
            if (any_amx)
            {
                for (int p = 0; p < num_projections; ++p)
                {
                    if (metas[static_cast<size_t>(p)].use_amx &&
                        codebook_panels_amx::codebookPanelNeedsSumAMX(*metas[static_cast<size_t>(p)].packed))
                    {
                        any_amx_needs_sum = true;
                        break;
                    }
                }
            }
            struct TeamScratchPtrs
            {
                uint8_t *a_u8 = nullptr;
                int16_t *low = nullptr;
                float *dr = nullptr;
                int16_t *q5 = nullptr;
                std::array<int16_t, 4> *qsums = nullptr;
                int8_t *amx_a = nullptr;
                float *amx_sa = nullptr;
                float *amx_sf = nullptr;
                float *amx_ssa = nullptr;
                int32_t *amx_s0 = nullptr;
                int32_t *amx_s1 = nullptr;
                bool ok = true;
            };
            auto ensure_scratch = [&]() noexcept -> TeamScratchPtrs
            {
                thread_local PersistentAlignedScratch<uint8_t> a_u8_storage;
                thread_local PersistentAlignedScratch<int16_t> low_storage;
                thread_local PersistentAlignedScratch<float> dr_storage;
                thread_local PersistentAlignedScratch<int16_t> q5_storage;
                thread_local PersistentAlignedScratch<std::array<int16_t, 4>> qsums_storage;
                thread_local PersistentAlignedScratch<int8_t> amx_a_storage;
                thread_local PersistentAlignedScratch<float> amx_sa_storage;
                thread_local PersistentAlignedScratch<float> amx_sf_storage;
                thread_local PersistentAlignedScratch<float> amx_ssa_storage;
                thread_local PersistentAlignedScratch<int32_t> amx_s0_storage;
                thread_local PersistentAlignedScratch<int32_t> amx_s1_storage;
                TeamScratchPtrs out{};
                const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
                if (any_q8_u8 && !(out.a_u8 = a_u8_storage.ensure(total_blocks * 32u))) { out.ok = false; return out; }
                if (any_low_sum && !(out.low = low_storage.ensure(total_blocks))) { out.ok = false; return out; }
                if (any_q5_sum && !(out.q5 = q5_storage.ensure(total_blocks))) { out.ok = false; return out; }
                if (any_qsums && !(out.qsums = qsums_storage.ensure(total_blocks))) { out.ok = false; return out; }
                if (!(out.dr = dr_storage.ensure(total_blocks))) { out.ok = false; return out; }
                if (any_amx)
                {
                    const size_t nblk = static_cast<size_t>(amx_num_tiles) * static_cast<size_t>(k_blocks);
                    out.amx_a = amx_a_storage.ensure(nblk * 512u);
                    out.amx_sa = amx_sa_storage.ensure(nblk * 16u);
                    if (any_amx_needs_sum)
                    {
                        out.amx_sf = amx_sf_storage.ensure(nblk * 16u);
                        out.amx_ssa = amx_ssa_storage.ensure(nblk * 16u);
                    }
                    if (any_low_sum)
                    {
                        out.amx_s0 = amx_s0_storage.ensure(nblk * 16u);
                        out.amx_s1 = amx_s1_storage.ensure(nblk * 16u);
                    }
                }
                return out;
            };
            TeamScratchPtrs sp{};
            if (in_team)
            {
#pragma omp single copyprivate(sp)
                {
                    sp = ensure_scratch();
                }
            }
            else
            {
                sp = ensure_scratch();
            }
            if (!sp.ok)
                return false;
            const codebook_panels_amx::PrepackedAMXInputView prepacked_view{
                sp.amx_a, sp.amx_sa, sp.amx_sf, sp.amx_ssa, sp.amx_s0, sp.amx_s1,
                m, k_blocks, 0
            };
            const PrefillQ8HalfProjMeta *const metas_ptr = metas.data();
            auto run_all = [=]()
            {
                const __m256i sign8_256 = _mm256_set1_epi8(static_cast<char>(-128));
#pragma omp for schedule(static)
                for (int row = 0; row < m; ++row)
                {
                    const float *const src_row = A_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                    const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(k_blocks);
                    Q8_1Block *const dst_row = shared_q8 + blk_off;
                    uint8_t *const u8_row = sp.a_u8 ? (sp.a_u8 + blk_off * 32u) : nullptr;
                    int16_t *const low_row = sp.low ? (sp.low + blk_off) : nullptr;
                    float *const dr_row = sp.dr ? (sp.dr + blk_off) : nullptr;
                    int16_t *const q5_row = sp.q5 ? (sp.q5 + blk_off) : nullptr;
                    std::array<int16_t, 4> *const qsums_row = sp.qsums ? (sp.qsums + blk_off) : nullptr;
                    int kb = 0;
                    for (; (kb + 2) * 32 <= k; kb += 2)
                    {
                        quantizeTwoBlocksU8PrefillAVX512(
                            src_row + kb * 32,
                            dst_row[kb],
                            dst_row[kb + 1],
                            u8_row ? (u8_row + static_cast<size_t>(kb) * 32u) : nullptr,
                            u8_row ? (u8_row + static_cast<size_t>(kb + 1) * 32u) : nullptr,
                            low_row ? (low_row + kb) : nullptr,
                            low_row ? (low_row + kb + 1) : nullptr,
                            dr_row ? (dr_row + kb) : nullptr,
                            dr_row ? (dr_row + kb + 1) : nullptr,
                            act_policy);
                    }
                    for (; kb < k_blocks; ++kb)
                    {
                        quantizeActivationBlock(src_row + kb * 32, dst_row[kb], std::min(32, k - kb * 32), act_policy);
                        if (low_row)
                            low_row[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_row[kb]));
                        if (u8_row)
                        {
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i *>(u8_row + static_cast<size_t>(kb) * 32u),
                                _mm256_xor_si256(
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_row[kb].qs)),
                                    sign8_256));
                        }
                        if (dr_row)
                            dr_row[kb] = nativeQuantisedFP16ScaleToFP32(dst_row[kb].d);
                    }
                    if (q5_row)
                    {
                        for (int b = 0; b < k_blocks; ++b)
                            q5_row[b] = static_cast<int16_t>(q5::sumQ8(dst_row[b].qs));
                    }
                    if (qsums_row)
                    {
                        for (int b = 0; b < k_blocks; ++b)
                        {
                            const auto qs = activationQuarterSums(dst_row[b].qs);
                            qsums_row[b] = {
                                static_cast<int16_t>(qs[0]), static_cast<int16_t>(qs[1]),
                                static_cast<int16_t>(qs[2]), static_cast<int16_t>(qs[3])
                            };
                        }
                    }
                }
                // Implicit barrier publishes shared_q8 / a_u8 / low / dr / q5 / qsums across all workers.
                if (sp.amx_a)
                {
#pragma omp for schedule(static)
                    for (int t = 0; t < amx_num_tiles; ++t)
                    {
                        const int r0 = t * 16;
                        const int tr = std::min(16, m - r0);
                        const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(k_blocks);
                        const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
                        codebook_panels_amx::packAMXContiguousTile(
                            shared_q8 + src_off,
                            sp.low ? (sp.low + src_off) : nullptr,
                            sp.dr ? (sp.dr + src_off) : nullptr,
                            tr, k_blocks, static_cast<size_t>(k_blocks),
                            sp.amx_a + dst_blk * 512u,
                            sp.amx_sa + dst_blk * 16u,
                            sp.amx_sf ? (sp.amx_sf + dst_blk * 16u) : nullptr,
                            sp.amx_ssa ? (sp.amx_ssa + dst_blk * 16u) : nullptr,
                            sp.amx_s0 ? (sp.amx_s0 + dst_blk * 16u) : nullptr,
                            sp.amx_s1 ? (sp.amx_s1 + dst_blk * 16u) : nullptr);
                    }
                }
                runPrefillNativeFullChunkBundleInTeam(
                    shared_q8, sp.a_u8, sp.low, sp.dr, m, k_blocks, metas_ptr, num_projections,
                    total_full_chunks, full_row_bands,
                    sp.amx_a ? &prepacked_view : nullptr,
                    sp.q5, sp.qsums);
            };
            if (!in_team || omp_get_thread_num() == 0)
            {
                for (int p = 0; p < num_projections; ++p)
                {
                    const auto &meta = metas[static_cast<size_t>(p)];
                    recordPrefillNativeL1PanelLaunch(
                        *meta.packed,
                        m,
                        policy_ns[p],
                        meta.use_amx ? "AMX" : "AVX512",
                        meta.use_amx ? 16 : 6,
                        "full_chunk_row_bands",
                        meta.bpt,
                        meta.k_tiles,
                        meta.full_chunks * full_row_bands,
                        workers);
                }
            }
            OMP_WORKSHARE_REGION(run_all);
            return true;
        }

        bool tryVerifierPreqMultiProjectionAMX(
            const Q8_1Block *shared_q8,
            int live_rows,
            int k,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept
        {
            constexpr int kMaxProjs = static_cast<int>(NativeQuantisedFusedRowsPlan::capacity);
            if (!shared_q8 || live_rows < 3 || k < 512 ||
                num_projections <= 0 || num_projections > kMaxProjs || omp_in_parallel())
            {
                return false;
            }
            const bool amx_ready = codebook_panels_amx::canUseAMXInt8(ISALevel::AVX512);
            const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            std::array<PrefillQ8HalfProjMeta, NativeQuantisedFusedRowsPlan::capacity> metas{};
            int total_full_chunks = 0;
            bool any_q8_u8 = false;
            bool any_avx512_panel = false;
            bool any_amx = false;
            bool any_amx_iq1m = false;
            bool any_amx_needs_sum = false;
            bool any_amx_needs_low = false;
            bool any_low_sum = false;
            bool any_q5_sum = false;
            bool any_qsums = false;

            for (int p = 0; p < num_projections; ++p)
            {
                const auto *packed = packed_ptrs[p];
                if (!packed || !packed->hasInterleavedData() || !outputs[p] ||
                    packed->K != k || packed->blocks_per_row != k_blocks)
                {
                    return false;
                }
                const bool use_amx =
                    amx_ready &&
                    codebook_panels_amx::supportsCodebookPanelAMX(*packed) &&
                    live_rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*packed);
                const int panel_min_m = (num_projections == 1)
                    ? codebook_panels::codebookPanelMinPrefillRowsAVX512(*packed)
                    : 3;
                const bool is_panel =
                    !use_amx &&
                    codebook_panels::supportsCodebookPanelAVX512(*packed) &&
                    live_rows >= panel_min_m;
                const bool is_sym_q8 =
                    !use_amx && !is_panel &&
                    packed->usesSignedInt8SingleScale() && !packed->is_asymmetric;
                if (!use_amx && !is_panel && !is_sym_q8)
                    return false;

                const bool needs_low = use_amx
                    ? codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*packed)
                    : (is_panel && codebook_panels::codebookPanelNeedsLowHalfSumAVX512(*packed));
                const bool needs_q5 = is_panel && codebook_panels::codebookPanelNeedsQ5SumAVX512(*packed);
                const bool needs_qs = is_panel && codebook_panels::codebookPanelNeedsQuarterSumAVX512(*packed);
                any_q8_u8 = any_q8_u8 || is_sym_q8;
                any_avx512_panel = any_avx512_panel || is_panel;
                any_amx = any_amx || use_amx;
                any_low_sum = any_low_sum || needs_low;
                any_q5_sum = any_q5_sum || needs_q5;
                any_qsums = any_qsums || needs_qs;
                if (use_amx)
                {
                    if (codebook_panels_amx::classifyCodebookPanelAMX(*packed) ==
                        codebook_panels_amx::PanelCodebookKindAMX::IQ1_M)
                    {
                        any_amx_iq1m = true;
                    }
                    if (codebook_panels_amx::codebookPanelNeedsSumAMX(*packed))
                        any_amx_needs_sum = true;
                    if (needs_low)
                        any_amx_needs_low = true;
                }

                const auto serial_cfg = serialTileConfigForPackedMatrix(
                    *packed, policy_ns[p], packed->K, workers);
                if (nativeQuantisedUsesKPartitions(serial_cfg.k_tiles))
                    return false;
                const int k_tiles = 1;
                const int bpt = k_blocks;
                const int hc = (packed->N + 31) / 32;
                const int fc = (packed->N + 63) / 64;
                const bool use_nt = use_amx
                    ? codebook_panels_amx::shouldUseNTStoreAMX(live_rows, static_cast<size_t>(packed->N), outputs[p])
                    : (is_panel &&
                       avx512_cache_plan::shouldUseNTStoreAVX512(live_rows, static_cast<size_t>(packed->N), outputs[p]));
                metas[static_cast<size_t>(p)] = PrefillQ8HalfProjMeta{
                    .packed = packed,
                    .output = outputs[p],
                    .bias = biases[p],
                    .half_chunks = hc,
                    .prefix_half_chunks = 0,
                    .full_chunks = fc,
                    .prefix_full_chunks = total_full_chunks,
                    .k_tiles = k_tiles,
                    .bpt = bpt,
                    .is_sym_q8 = is_sym_q8,
                    .needs_low_sum = needs_low,
                    .needs_q5_sum = needs_q5,
                    .needs_qsums = needs_qs,
                    .use_amx = use_amx,
                    .use_nt_store = use_nt,
                };
                total_full_chunks += fc;
            }
            if (total_full_chunks <= 0)
                return false;
            if (!any_amx && !any_avx512_panel && live_rows < 16)
                return false;

            const bool need_non_prepacked = any_q8_u8 || any_avx512_panel || any_amx_iq1m;
            const bool need_low_array = need_non_prepacked && any_low_sum;
            const size_t total_blocks = static_cast<size_t>(live_rows) * static_cast<size_t>(k_blocks);

            uint8_t *a_u8_ptr = nullptr;
            int16_t *low_ptr = nullptr;
            float *dr_ptr = nullptr;
            int16_t *q5_ptr = nullptr;
            std::array<int16_t, 4> *qsums_ptr = nullptr;
            if (need_non_prepacked)
            {
                thread_local PersistentAlignedScratch<uint8_t> ver_u8_storage;
                thread_local PersistentAlignedScratch<int16_t> ver_low_storage;
                thread_local PersistentAlignedScratch<float> ver_dr_storage;
                thread_local PersistentAlignedScratch<int16_t> ver_q5_storage;
                thread_local PersistentAlignedScratch<std::array<int16_t, 4>> ver_qsums_storage;
                if (any_q8_u8)
                {
                    a_u8_ptr = ver_u8_storage.ensure(total_blocks * 32u);
                    if (!a_u8_ptr)
                        return false;
                }
                if (need_low_array)
                {
                    low_ptr = ver_low_storage.ensure(total_blocks);
                    if (!low_ptr)
                        return false;
                }
                dr_ptr = ver_dr_storage.ensure(total_blocks);
                if (!dr_ptr)
                    return false;
                if (any_q5_sum)
                {
                    q5_ptr = ver_q5_storage.ensure(total_blocks);
                    if (!q5_ptr)
                        return false;
                }
                if (any_qsums)
                {
                    qsums_ptr = ver_qsums_storage.ensure(total_blocks);
                    if (!qsums_ptr)
                        return false;
                }
            }

            const int amx_num_tiles = (live_rows + 15) >> 4;
            int8_t *amx_a_ptr = nullptr;
            float *amx_sa_ptr = nullptr;
            float *amx_sf_ptr = nullptr;
            float *amx_ssa_ptr = nullptr;
            int32_t *amx_s0_ptr = nullptr;
            int32_t *amx_s1_ptr = nullptr;
            if (any_amx)
            {
                thread_local PersistentAlignedScratch<int8_t> ver_amx_a_storage;
                thread_local PersistentAlignedScratch<float> ver_amx_sa_storage;
                thread_local PersistentAlignedScratch<float> ver_amx_sf_storage;
                thread_local PersistentAlignedScratch<float> ver_amx_ssa_storage;
                thread_local PersistentAlignedScratch<int32_t> ver_amx_s0_storage;
                thread_local PersistentAlignedScratch<int32_t> ver_amx_s1_storage;
                const size_t nblk = static_cast<size_t>(amx_num_tiles) * static_cast<size_t>(k_blocks);
                amx_a_ptr = ver_amx_a_storage.ensure(nblk * 512u);
                amx_sa_ptr = ver_amx_sa_storage.ensure(nblk * 16u);
                if (!amx_a_ptr || !amx_sa_ptr)
                    return false;
                if (any_amx_needs_sum)
                {
                    amx_sf_ptr = ver_amx_sf_storage.ensure(nblk * 16u);
                    amx_ssa_ptr = ver_amx_ssa_storage.ensure(nblk * 16u);
                    if (!amx_sf_ptr || !amx_ssa_ptr)
                        return false;
                }
                if (any_amx_needs_low)
                {
                    amx_s0_ptr = ver_amx_s0_storage.ensure(nblk * 16u);
                    amx_s1_ptr = ver_amx_s1_storage.ensure(nblk * 16u);
                    if (!amx_s0_ptr || !amx_s1_ptr)
                        return false;
                }
            }

            const int full_row_bands = choosePrefillFullChunkRowBands(
                live_rows, total_full_chunks, workers, any_avx512_panel || any_amx, any_amx, k_blocks);
            const codebook_panels_amx::PrepackedAMXInputView prepacked_view{
                amx_a_ptr, amx_sa_ptr, amx_sf_ptr, amx_ssa_ptr, amx_s0_ptr, amx_s1_ptr,
                live_rows, k_blocks, 0
            };
            const PrefillQ8HalfProjMeta *const metas_ptr = metas.data();

            auto run_all = [=]()
            {
                if (need_non_prepacked)
                {
                    const __m256i sign8_256 = _mm256_set1_epi8(static_cast<char>(-128));
#pragma omp for schedule(static)
                    for (int row = 0; row < live_rows; ++row)
                    {
                        const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(k_blocks);
                        const Q8_1Block *const src_row = shared_q8 + blk_off;
                        uint8_t *const u8_row = a_u8_ptr ? (a_u8_ptr + blk_off * 32u) : nullptr;
                        int16_t *const low_row = low_ptr ? (low_ptr + blk_off) : nullptr;
                        float *const dr_row = dr_ptr ? (dr_ptr + blk_off) : nullptr;
                        int16_t *const q5_row = q5_ptr ? (q5_ptr + blk_off) : nullptr;
                        std::array<int16_t, 4> *const qsums_row = qsums_ptr ? (qsums_ptr + blk_off) : nullptr;
                        for (int kb = 0; kb < k_blocks; ++kb)
                        {
                            if (dr_row)
                                dr_row[kb] = nativeQuantisedFP16ScaleToFP32(src_row[kb].d);
                            if (low_row)
                                low_row[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(src_row[kb]));
                            if (q5_row)
                                q5_row[kb] = static_cast<int16_t>(q5::sumQ8(src_row[kb].qs));
                            if (qsums_row)
                            {
                                const auto qs = activationQuarterSums(src_row[kb].qs);
                                qsums_row[kb] = {
                                    static_cast<int16_t>(qs[0]), static_cast<int16_t>(qs[1]),
                                    static_cast<int16_t>(qs[2]), static_cast<int16_t>(qs[3])
                                };
                            }
                            if (u8_row)
                            {
                                _mm256_storeu_si256(
                                    reinterpret_cast<__m256i *>(u8_row + static_cast<size_t>(kb) * 32u),
                                    _mm256_xor_si256(
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src_row[kb].qs)),
                                        sign8_256));
                            }
                        }
                    }
                }
                if (amx_a_ptr)
                {
#pragma omp for schedule(static)
                    for (int t = 0; t < amx_num_tiles; ++t)
                    {
                        const int r0 = t * 16;
                        const int tr = std::min(16, live_rows - r0);
                        const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(k_blocks);
                        const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
                        codebook_panels_amx::packAMXContiguousTile(
                            shared_q8 + src_off,
                            low_ptr ? (low_ptr + src_off) : nullptr,
                            dr_ptr ? (dr_ptr + src_off) : nullptr,
                            tr, k_blocks, static_cast<size_t>(k_blocks),
                            amx_a_ptr + dst_blk * 512u,
                            amx_sa_ptr + dst_blk * 16u,
                            amx_sf_ptr ? (amx_sf_ptr + dst_blk * 16u) : nullptr,
                            amx_ssa_ptr ? (amx_ssa_ptr + dst_blk * 16u) : nullptr,
                            amx_s0_ptr ? (amx_s0_ptr + dst_blk * 16u) : nullptr,
                            amx_s1_ptr ? (amx_s1_ptr + dst_blk * 16u) : nullptr);
                    }
                }
                runPrefillNativeFullChunkBundleInTeam(
                    shared_q8, a_u8_ptr, low_ptr, dr_ptr, live_rows, k_blocks, metas_ptr, num_projections,
                    total_full_chunks, full_row_bands,
                    amx_a_ptr ? &prepacked_view : nullptr,
                    q5_ptr, qsums_ptr);
            };
            for (int p = 0; p < num_projections; ++p)
            {
                const auto &meta = metas[static_cast<size_t>(p)];
                recordPrefillNativeL1PanelLaunch(
                    *meta.packed,
                    live_rows,
                    policy_ns[p],
                    meta.use_amx ? "AMX" : "AVX512",
                    meta.use_amx ? 16 : 6,
                    "verifier_full_chunk_row_bands",
                    meta.bpt,
                    meta.k_tiles,
                    meta.full_chunks * full_row_bands,
                    workers);
            }
            OMP_WORKSHARE_REGION(run_all);
            return true;
        }

        bool tryPrefillNativeL1SwiGLUDownAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *gate_fp32,
            const float *up_fp32,
            Q8_1Block *shared_q8,
            float *output_fp32,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            int policy_n) noexcept
        {
            const bool use_fullchunk_team = !omp_in_parallel();
            const bool use_amx =
                use_fullchunk_team &&
                codebook_panels_amx::canUseCodebookPanelAMX(packed, ISALevel::AVX512) &&
                m >= codebook_panels_amx::codebookPanelMinRowsAMX(packed);
            const bool is_panel =
                !use_amx && use_fullchunk_team &&
                codebook_panels::supportsCodebookPanelAVX512(packed) &&
                m >= codebook_panels::codebookPanelMinPrefillRowsAVX512(packed);
            const bool is_sym_q8 =
                !use_amx && !is_panel &&
                packed.usesSignedInt8SingleScale() && !packed.is_asymmetric;
            if (!packed.hasInterleavedData() || !gate_fp32 || !up_fp32 || !shared_q8 || !output_fp32 ||
                m < 3 || (!use_amx && !is_panel && (m < 16 || !is_sym_q8)) || k <= 0 || packed.K != k)
            {
                return false;
            }
            const bool needs_low = use_amx
                ? codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(packed)
                : (is_panel && codebook_panels::codebookPanelNeedsLowHalfSumAVX512(packed));
            const bool needs_q5 = is_panel && codebook_panels::codebookPanelNeedsQ5SumAVX512(packed);
            const bool needs_qs = is_panel && codebook_panels::codebookPanelNeedsQuarterSumAVX512(packed);
            const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            if (packed.blocks_per_row != k_blocks)
                return false;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            const auto serial_cfg = serialTileConfigForPackedMatrix(packed, policy_n, packed.K, workers);
            const int k_tiles = nativeQuantisedUsesKPartitions(serial_cfg.k_tiles) ? serial_cfg.k_tiles : 1;
            const int bpt = (k_blocks + k_tiles - 1) / k_tiles;
            const int hc = (packed.N + 31) / 32;
            const int fc = (packed.N + 63) / 64;
            if (hc <= 0)
                return false;

            const bool use_nt = use_amx
                ? codebook_panels_amx::shouldUseNTStoreAMX(m, static_cast<size_t>(packed.N), output_fp32)
                : (is_panel &&
                   avx512_cache_plan::shouldUseNTStoreAVX512(m, static_cast<size_t>(packed.N), output_fp32));
            const PrefillQ8HalfProjMeta meta{
                .packed = &packed,
                .output = output_fp32,
                .bias = nullptr,
                .half_chunks = hc,
                .prefix_half_chunks = 0,
                .full_chunks = fc,
                .prefix_full_chunks = 0,
                .k_tiles = k_tiles,
                .bpt = bpt,
                .is_sym_q8 = is_sym_q8,
                .needs_low_sum = needs_low,
                .needs_q5_sum = needs_q5,
                .needs_qsums = needs_qs,
                .use_amx = use_amx,
                .use_nt_store = use_nt,
            };
            uint8_t *a_u8_ptr = nullptr;
            int16_t *low_ptr = nullptr;
            float *dr_ptr = nullptr;
            int16_t *q5_ptr = nullptr;
            std::array<int16_t, 4> *qsums_ptr = nullptr;
            if (use_fullchunk_team)
            {
                thread_local PersistentAlignedScratch<uint8_t> sw_u8_storage;
                thread_local PersistentAlignedScratch<int16_t> sw_low_storage;
                thread_local PersistentAlignedScratch<float> sw_dr_storage;
                thread_local PersistentAlignedScratch<int16_t> sw_q5_storage;
                thread_local PersistentAlignedScratch<std::array<int16_t, 4>> sw_qsums_storage;
                const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
                if (!use_amx && is_sym_q8)
                {
                    a_u8_ptr = sw_u8_storage.ensure(total_blocks * 32u);
                    if (!a_u8_ptr)
                        return false;
                }
                if (needs_low)
                {
                    low_ptr = sw_low_storage.ensure(total_blocks);
                    if (!low_ptr)
                        return false;
                }
                dr_ptr = sw_dr_storage.ensure(total_blocks);
                if (!dr_ptr)
                    return false;
                if (needs_q5)
                {
                    q5_ptr = sw_q5_storage.ensure(total_blocks);
                    if (!q5_ptr)
                        return false;
                }
                if (needs_qs)
                {
                    qsums_ptr = sw_qsums_storage.ensure(total_blocks);
                    if (!qsums_ptr)
                        return false;
                }
            }
            const int full_row_bands = choosePrefillFullChunkRowBands(
                m, fc, workers, is_panel || use_amx, use_amx, k_blocks);
            const int half_row_bands = choosePrefillQ8RowBands(m, hc, workers);
            const int amx_num_tiles = (m + 15) >> 4;
            const bool amx_needs_sum = use_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(packed);
            int8_t *amx_a_ptr = nullptr;
            float *amx_sa_ptr = nullptr;
            float *amx_sf_ptr = nullptr;
            float *amx_ssa_ptr = nullptr;
            int32_t *amx_s0_ptr = nullptr;
            int32_t *amx_s1_ptr = nullptr;
            if (use_fullchunk_team && use_amx)
            {
                thread_local PersistentAlignedScratch<int8_t> sw_amx_a_storage;
                thread_local PersistentAlignedScratch<float> sw_amx_sa_storage;
                thread_local PersistentAlignedScratch<float> sw_amx_sf_storage;
                thread_local PersistentAlignedScratch<float> sw_amx_ssa_storage;
                thread_local PersistentAlignedScratch<int32_t> sw_amx_s0_storage;
                thread_local PersistentAlignedScratch<int32_t> sw_amx_s1_storage;
                const size_t nblk = static_cast<size_t>(amx_num_tiles) * static_cast<size_t>(k_blocks);
                amx_a_ptr = sw_amx_a_storage.ensure(nblk * 512u);
                amx_sa_ptr = sw_amx_sa_storage.ensure(nblk * 16u);
                if (amx_needs_sum)
                {
                    amx_sf_ptr = sw_amx_sf_storage.ensure(nblk * 16u);
                    amx_ssa_ptr = sw_amx_ssa_storage.ensure(nblk * 16u);
                }
                if (needs_low)
                {
                    amx_s0_ptr = sw_amx_s0_storage.ensure(nblk * 16u);
                    amx_s1_ptr = sw_amx_s1_storage.ensure(nblk * 16u);
                }
            }
            const codebook_panels_amx::PrepackedAMXInputView prepacked_view{
                amx_a_ptr, amx_sa_ptr, amx_sf_ptr, amx_ssa_ptr, amx_s0_ptr, amx_s1_ptr,
                m, k_blocks, 0
            };
            auto run_all = [=, &meta]()
            {
                const __m256i sign8_256 = _mm256_set1_epi8(static_cast<char>(-128));
#pragma omp for schedule(static)
                for (int row = 0; row < m; ++row)
                {
                    const float *const g_row = gate_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                    const float *const u_row = up_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                    const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(k_blocks);
                    Q8_1Block *const dst_row = shared_q8 + blk_off;
                    uint8_t *const u8_row = a_u8_ptr ? (a_u8_ptr + blk_off * 32u) : nullptr;
                    int16_t *const low_row = low_ptr ? (low_ptr + blk_off) : nullptr;
                    float *const dr_row = dr_ptr ? (dr_ptr + blk_off) : nullptr;
                    int16_t *const q5_row = q5_ptr ? (q5_ptr + blk_off) : nullptr;
                    std::array<int16_t, 4> *const qsums_row = qsums_ptr ? (qsums_ptr + blk_off) : nullptr;
                    alignas(64) float swiglu_chunk[64];
                    for (int c = 0; c < k; c += 64)
                    {
                        const int cols = std::min(64, k - c);
                        if (act_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            primitives::compute_swiglu_gpu_aligned_expert_serial(g_row + c, u_row + c, swiglu_chunk, cols);
                        else
                            primitives::compute_swiglu_serial(g_row + c, u_row + c, swiglu_chunk, cols);
                        const int kb = c / 32;
                        if (cols == 64)
                        {
                            quantizeTwoBlocksU8PrefillAVX512(
                                swiglu_chunk,
                                dst_row[kb],
                                dst_row[kb + 1],
                                u8_row ? (u8_row + static_cast<size_t>(kb) * 32u) : nullptr,
                                u8_row ? (u8_row + static_cast<size_t>(kb + 1) * 32u) : nullptr,
                                low_row ? (low_row + kb) : nullptr,
                                low_row ? (low_row + kb + 1) : nullptr,
                                dr_row ? (dr_row + kb) : nullptr,
                                dr_row ? (dr_row + kb + 1) : nullptr,
                                act_policy);
                        }
                        else
                        {
                            const int n_b = (cols + 31) / 32;
                            for (int b = 0; b < n_b; ++b)
                            {
                                quantizeActivationBlock(
                                    swiglu_chunk + b * 32, dst_row[kb + b], std::min(32, cols - b * 32), act_policy);
                                if (low_row)
                                    low_row[kb + b] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_row[kb + b]));
                                if (u8_row)
                                {
                                    _mm256_storeu_si256(
                                        reinterpret_cast<__m256i *>(u8_row + static_cast<size_t>(kb + b) * 32u),
                                        _mm256_xor_si256(
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_row[kb + b].qs)),
                                            sign8_256));
                                }
                                if (dr_row)
                                    dr_row[kb + b] = nativeQuantisedFP16ScaleToFP32(dst_row[kb + b].d);
                            }
                        }
                    }
                    if (q5_row)
                    {
                        for (int b = 0; b < k_blocks; ++b)
                            q5_row[b] = static_cast<int16_t>(q5::sumQ8(dst_row[b].qs));
                    }
                    if (qsums_row)
                    {
                        for (int b = 0; b < k_blocks; ++b)
                        {
                            const auto qs = activationQuarterSums(dst_row[b].qs);
                            qsums_row[b] = {
                                static_cast<int16_t>(qs[0]), static_cast<int16_t>(qs[1]),
                                static_cast<int16_t>(qs[2]), static_cast<int16_t>(qs[3])
                            };
                        }
                    }
                }
                // Implicit barrier publishes SwiGLU Q8 / u8 / low / dr / q5 / qsums rows across all workers.
                if (use_fullchunk_team && amx_a_ptr)
                {
#pragma omp for schedule(static)
                    for (int t = 0; t < amx_num_tiles; ++t)
                    {
                        const int r0 = t * 16;
                        const int tr = std::min(16, m - r0);
                        const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(k_blocks);
                        const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
                        codebook_panels_amx::packAMXContiguousTile(
                            shared_q8 + src_off,
                            low_ptr ? (low_ptr + src_off) : nullptr,
                            dr_ptr ? (dr_ptr + src_off) : nullptr,
                            tr, k_blocks, static_cast<size_t>(k_blocks),
                            amx_a_ptr + dst_blk * 512u,
                            amx_sa_ptr + dst_blk * 16u,
                            amx_sf_ptr ? (amx_sf_ptr + dst_blk * 16u) : nullptr,
                            amx_ssa_ptr ? (amx_ssa_ptr + dst_blk * 16u) : nullptr,
                            amx_s0_ptr ? (amx_s0_ptr + dst_blk * 16u) : nullptr,
                            amx_s1_ptr ? (amx_s1_ptr + dst_blk * 16u) : nullptr);
                    }
                }
                if (use_fullchunk_team)
                {
                    runPrefillNativeFullChunkBundleInTeam(
                        shared_q8, a_u8_ptr, low_ptr, dr_ptr, m, k_blocks, &meta, 1, fc, full_row_bands,
                        amx_a_ptr ? &prepacked_view : nullptr,
                        q5_ptr, qsums_ptr);
                }
                else
                {
                    runPrefillQ8HalfChunkBundleInTeam(shared_q8, m, k_blocks, &meta, 1, hc, half_row_bands);
                }
            };
            recordPrefillNativeL1PanelLaunch(
                packed,
                m,
                policy_n,
                use_amx ? "AMX" : "AVX512",
                use_amx ? 16 : (use_fullchunk_team ? 6 : 8),
                use_fullchunk_team ? "full_chunk_row_bands" : "half_chunk_row_bands",
                bpt,
                k_tiles,
                use_fullchunk_team ? (fc * full_row_bands) : (hc * half_row_bands),
                workers);
            OMP_WORKSHARE_REGION(run_all);
            return true;
        }

        /**
         * @brief 0-ULP AVX-512 paneled prefill for TwoTermQ8 (`multiply_q8_residual_corrected`).
         *
         * Unpacks non-Q8 (`Q6_K`, `Q4_K`, `Q5_K`, `IQ*`, etc.) weights 1.0x per 64-col chunk
         * across all `2 * band_rows` primary+residual rows (instead of `ceil(live/2)` re-unpacks
         * in `cpuQ8ResidualProjectionWorkshare`), preserving exact 0-ULP bit-identity with
         * `cpuQ8ResidualCorrectedProjection` / `cpuHCResidualDownQ8Projection` including finiteness
         * checks, HC residual-down activation, and unpartitioned K-order (`k_tiles=1`).
         */
        template <bool HasHCActivation>
        bool tryPrefillTwoTermQ8PanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *input,
            float *activated,
            float *output,
            DeviceRowRange rows,
            std::span<Q8_1Block> primary,
            std::span<Q8_1Block> residual)
        {
            const int physical = rows.physicalRows();
            const int n = packed.N;
            const int k = packed.K;
            const int bpr = packed.blocks_per_row;
            validateCPUQ8ResidualSource(packed, physical, n, k);
            const auto needed = cpuProjectionQ8Blocks(physical, k);
            if (!input || !output || input == output ||
                primary.size() < needed || residual.size() < needed ||
                primary.data() == residual.data())
            {
                throw std::invalid_argument(
                    "Two-term CPU Q8 requires distinct prepared operands and complete admitted primary/residual banks");
            }
            const std::array writes{
                Q8ResidualStorageSpan{output, static_cast<std::size_t>(physical) * static_cast<std::size_t>(n) * sizeof(float), alignof(float)},
                Q8ResidualStorageSpan{primary.data(), needed * sizeof(Q8_1Block), alignof(Q8_1Block)},
                Q8ResidualStorageSpan{residual.data(), needed * sizeof(Q8_1Block), alignof(Q8_1Block)}};
            const std::array reads{
                Q8ResidualStorageSpan{input, static_cast<std::size_t>(physical) * static_cast<std::size_t>(k) * sizeof(float), alignof(float)},
                Q8ResidualStorageSpan{packed.interleavedBase(), interleavedWorkspaceSize(packed), 1},
                Q8ResidualStorageSpan{rows.countOwner(), rows.countOwner() ? sizeof(std::int32_t) : 0, alignof(std::int32_t)},
                Q8ResidualStorageSpan{&packed, sizeof(packed), alignof(CPUNativeQuantisedPackedWeights)}};
            validateQ8ResidualStorage(writes, reads);
            if constexpr (HasHCActivation)
            {
                const auto bytes = static_cast<std::size_t>(physical) * static_cast<std::size_t>(k) * sizeof(float);
                const std::array activationWrites{Q8ResidualStorageSpan{activated, bytes, alignof(float)}};
                const std::array activationReads{
                    Q8ResidualStorageSpan{input, activated == input ? 0 : bytes, alignof(float)},
                    reads[1], reads[2], reads[3], writes[0], writes[1], writes[2]};
                if (!activated)
                    throw std::invalid_argument("HC CPU requires its retained activation output");
                validateQ8ResidualStorage(activationWrites, activationReads);
            }

            const int live = rows.activeRowsFor(rows.countOwner() ? *rows.countOwner() : rows.countCapacity());
            if (live < 0)
                throw std::invalid_argument("Two-term CPU Q8 live count exceeds retained capacity");
            if (live == 0)
                return true;
            const bool use_amx =
                codebook_panels_amx::canUseCodebookPanelAMX(packed, ISALevel::AVX512) &&
                (live * 2) >= codebook_panels_amx::codebookPanelMinRowsAMX(packed) &&
                live >= 4 && !omp_in_parallel();
            if (!use_amx && (live < 4 || omp_in_parallel() || !codebook_panels::supportsCodebookPanelAVX512(packed)))
                return false;

            const bool needs_low = use_amx
                ? codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(packed)
                : codebook_panels::codebookPanelNeedsLowHalfSumAVX512(packed);
            const bool amx_needs_sum = use_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(packed);
            const int full_chunks = (n + 63) / 64;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            int row_bands = choosePrefillFullChunkRowBands(
                live * 2, full_chunks, workers, /*any_panel=*/true, use_amx, bpr);
            const bool use_nt = use_amx &&
                codebook_panels_amx::shouldUseNTStoreAMX(live, static_cast<size_t>(n), output);
            const int amx_pair_tiles = use_amx ? ((live + 7) >> 3) : 0;
            if (use_amx)
                row_bands = std::min(row_bands, std::max(1, amx_pair_tiles));
            const int total_tasks = full_chunks * row_bands;
            const int base_band = live / row_bands;
            const int rem_band = live % row_bands;
            const int base_ptiles = use_amx ? (amx_pair_tiles / row_bands) : 0;
            const int rem_ptiles = use_amx ? (amx_pair_tiles % row_bands) : 0;
            const int pub_width = HasHCActivation ? qwen4exp::cpu_detail::vectorWidth() : 1;

            float *dr_ptr = nullptr;
            int16_t *low_ptr = nullptr;
            if (!use_amx)
            {
                thread_local PersistentAlignedScratch<float> tt_dr_storage;
                thread_local PersistentAlignedScratch<int16_t> tt_low_storage;
                const size_t total_pair_blocks = static_cast<size_t>(live) * 2u * static_cast<size_t>(bpr);
                dr_ptr = tt_dr_storage.ensure(total_pair_blocks);
                if (!dr_ptr)
                    return false;
                if (needs_low)
                {
                    low_ptr = tt_low_storage.ensure(total_pair_blocks);
                    if (!low_ptr)
                        return false;
                }
            }

            int8_t *amx_a_ptr = nullptr;
            float *amx_sa_ptr = nullptr;
            float *amx_sf_ptr = nullptr;
            float *amx_ssa_ptr = nullptr;
            int32_t *amx_s0_ptr = nullptr;
            int32_t *amx_s1_ptr = nullptr;
            if (use_amx)
            {
                thread_local PersistentAlignedScratch<int8_t> tt_amx_a_storage;
                thread_local PersistentAlignedScratch<float> tt_amx_sa_storage;
                thread_local PersistentAlignedScratch<float> tt_amx_sf_storage;
                thread_local PersistentAlignedScratch<float> tt_amx_ssa_storage;
                thread_local PersistentAlignedScratch<int32_t> tt_amx_s0_storage;
                thread_local PersistentAlignedScratch<int32_t> tt_amx_s1_storage;
                const size_t nblk = static_cast<size_t>(amx_pair_tiles) * static_cast<size_t>(bpr);
                amx_a_ptr = tt_amx_a_storage.ensure(nblk * 512u);
                amx_sa_ptr = tt_amx_sa_storage.ensure(nblk * 16u);
                if (!amx_a_ptr || !amx_sa_ptr)
                    return false;
                if (amx_needs_sum)
                {
                    amx_sf_ptr = tt_amx_sf_storage.ensure(nblk * 16u);
                    amx_ssa_ptr = tt_amx_ssa_storage.ensure(nblk * 16u);
                    if (!amx_sf_ptr || !amx_ssa_ptr)
                        return false;
                }
                if (needs_low)
                {
                    amx_s0_ptr = tt_amx_s0_storage.ensure(nblk * 16u);
                    amx_s1_ptr = tt_amx_s1_storage.ensure(nblk * 16u);
                    if (!amx_s0_ptr || !amx_s1_ptr)
                        return false;
                }
            }

            Q8_1Block *const primary_ptr = primary.data();
            Q8_1Block *const residual_ptr = residual.data();
            const CPUNativeQuantisedPackedWeights *const packed_ptr = &packed;
            std::atomic<bool> failed{false};

            auto run_work = [&]()
            {
#if LLAMINAR_COMPILED_WITH_AMX
                if (use_amx)
                {
                    const __m256i zero256 = _mm256_setzero_si256();
#pragma omp for schedule(static)
                    for (int pt = 0; pt < amx_pair_tiles; ++pt)
                    {
                        const int r0 = pt * 8;
                        const int pr = std::min(8, live - r0);
                        const int m_tile = pr * 2;
                        const size_t dst_blk = static_cast<size_t>(pt) * static_cast<size_t>(bpr);
                        int8_t *const ta = amx_a_ptr + dst_blk * 512u;
                        float *const tsa = amx_sa_ptr + dst_blk * 16u;
                        float *const tsf = amx_sf_ptr ? (amx_sf_ptr + dst_blk * 16u) : nullptr;
                        float *const tssa = amx_ssa_ptr ? (amx_ssa_ptr + dst_blk * 16u) : nullptr;
                        int32_t *const ts0 = amx_s0_ptr ? (amx_s0_ptr + dst_blk * 16u) : nullptr;
                        int32_t *const ts1 = amx_s1_ptr ? (amx_s1_ptr + dst_blk * 16u) : nullptr;

                        for (int p = 0; p < pr; ++p)
                        {
                            const int row = r0 + p;
                            const size_t base_elem = static_cast<size_t>(row) * static_cast<size_t>(k);
                            if constexpr (HasHCActivation)
                            {
                                qwen4exp::cpu_detail::residualDownChannels(
                                    input + base_elem, activated + base_elem, 0, k, pub_width);
                            }
                            const float *const src_row = HasHCActivation ? (activated + base_elem) : (input + base_elem);
                            const size_t row_blk_off = static_cast<size_t>(row) * static_cast<size_t>(bpr);
                            bool row_failed = false;
                            for (int block = 0; block < bpr; ++block)
                            {
                                Q8_1Block &p_blk = primary_ptr[row_blk_off + static_cast<size_t>(block)];
                                Q8_1Block &r_blk = residual_ptr[row_blk_off + static_cast<size_t>(block)];
                                if (!quantizeTwoTermQ8BlockChecked(
                                        src_row + static_cast<size_t>(block) * 32u,
                                        p_blk, r_blk, packed_ptr->numerical_policy, true))
                                {
                                    row_failed = true;
                                    continue;
                                }
                                const size_t idx_p = static_cast<size_t>(block) * 16u + static_cast<size_t>(2 * p);
                                const size_t idx_r = idx_p + 1u;
                                _mm256_storeu_si256(
                                    reinterpret_cast<__m256i *>(ta + idx_p * 32u),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p_blk.qs)));
                                _mm256_storeu_si256(
                                    reinterpret_cast<__m256i *>(ta + idx_r * 32u),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r_blk.qs)));
                                const float sa_p = nativeQuantisedFP16ScaleToFP32(p_blk.d);
                                const float sa_r = nativeQuantisedFP16ScaleToFP32(r_blk.d);
                                tsa[idx_p] = sa_p;
                                tsa[idx_r] = sa_r;
                                if (tsf)
                                {
                                    const float sf_p = static_cast<float>(p_blk.sum_qs);
                                    const float sf_r = static_cast<float>(r_blk.sum_qs);
                                    tsf[idx_p] = sf_p;
                                    tsf[idx_r] = sf_r;
                                    tssa[idx_p] = sf_p * sa_p;
                                    tssa[idx_r] = sf_r * sa_r;
                                }
                                if (ts0)
                                {
                                    const int s0_p = q6k_detail::activationLowHalfSum(p_blk);
                                    const int s0_r = q6k_detail::activationLowHalfSum(r_blk);
                                    ts0[idx_p] = s0_p;
                                    ts1[idx_p] = static_cast<int>(p_blk.sum_qs) - s0_p;
                                    ts0[idx_r] = s0_r;
                                    ts1[idx_r] = static_cast<int>(r_blk.sum_qs) - s0_r;
                                }
                            }
                            if (row_failed)
                                failed.store(true, std::memory_order_relaxed);
                        }
                        if (m_tile < 16)
                        {
                            for (int block = 0; block < bpr; ++block)
                            {
                                for (int r = m_tile; r < 16; ++r)
                                {
                                    const size_t idx = static_cast<size_t>(block) * 16u + static_cast<size_t>(r);
                                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(ta + idx * 32u), zero256);
                                    tsa[idx] = 0.0f;
                                    if (tsf)
                                    {
                                        tsf[idx] = 0.0f;
                                        tssa[idx] = 0.0f;
                                    }
                                    if (ts0)
                                    {
                                        ts0[idx] = 0;
                                        ts1[idx] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                else
#endif
                {
#pragma omp for schedule(static)
                    for (int row = 0; row < live; ++row)
                    {
                        const size_t base_elem = static_cast<size_t>(row) * static_cast<size_t>(k);
                        if constexpr (HasHCActivation)
                        {
                            qwen4exp::cpu_detail::residualDownChannels(
                                input + base_elem, activated + base_elem, 0, k, pub_width);
                        }
                        const float *const src_row = HasHCActivation ? (activated + base_elem) : (input + base_elem);
                        const size_t row_blk_off = static_cast<size_t>(row) * static_cast<size_t>(bpr);
                        const size_t pair_blk_off = static_cast<size_t>(row) * 2u * static_cast<size_t>(bpr);
                        bool row_failed = false;
                        for (int block = 0; block < bpr; ++block)
                        {
                            Q8_1Block &p_blk = primary_ptr[row_blk_off + static_cast<size_t>(block)];
                            Q8_1Block &r_blk = residual_ptr[row_blk_off + static_cast<size_t>(block)];
                            if (!quantizeTwoTermQ8BlockChecked(
                                    src_row + static_cast<size_t>(block) * 32u,
                                    p_blk, r_blk, packed_ptr->numerical_policy, true))
                            {
                                row_failed = true;
                                continue;
                            }
                            dr_ptr[pair_blk_off + static_cast<size_t>(block)] =
                                nativeQuantisedFP16ScaleToFP32(p_blk.d);
                            dr_ptr[pair_blk_off + static_cast<size_t>(bpr + block)] =
                                nativeQuantisedFP16ScaleToFP32(r_blk.d);
                            if (low_ptr)
                            {
                                low_ptr[pair_blk_off + static_cast<size_t>(block)] =
                                    static_cast<int16_t>(q6k_detail::activationLowHalfSum(p_blk));
                                low_ptr[pair_blk_off + static_cast<size_t>(bpr + block)] =
                                    static_cast<int16_t>(q6k_detail::activationLowHalfSum(r_blk));
                            }
                        }
                        if (row_failed)
                            failed.store(true, std::memory_order_relaxed);
                    }
                }
                // Implicit barrier publishes primary, residual, AMX/aux buffers, and failed flag.

                if (failed.load(std::memory_order_relaxed))
                    return;

#if LLAMINAR_COMPILED_WITH_AMX
                if (use_amx)
                {
                    codebook_panels_amx::AMXWorkerRegionGuard amx_worker_guard;
#pragma omp for schedule(static) nowait
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int chunk = task / row_bands;
                        const int band = task % row_bands;
                        const int band_ptile_begin = band * base_ptiles + std::min(band, rem_ptiles);
                        const int band_ptiles = base_ptiles + (band < rem_ptiles ? 1 : 0);
                        const int row_begin = band_ptile_begin * 8;
                        const int band_rows = std::min(live - row_begin, band_ptiles * 8);
                        if (band_rows <= 0)
                            continue;
                        const int col_start = chunk * 64;
                        const int valid = std::min(64, n - col_start);
                        if (valid <= 0)
                            continue;
                        const size_t roff = static_cast<size_t>(row_begin) * static_cast<size_t>(bpr);
                        const codebook_panels_amx::PrepackedAMXInputView band_prepacked{
                            amx_a_ptr, amx_sa_ptr, amx_sf_ptr, amx_ssa_ptr, amx_s0_ptr, amx_s1_ptr,
                            band_rows * 2, bpr, band_ptile_begin
                        };
                        codebook_panels_amx::runCodebookTwoTermChunkPanelAMX(
                            *packed_ptr,
                            primary_ptr + roff,
                            residual_ptr + roff,
                            output + static_cast<size_t>(row_begin) * static_cast<size_t>(n),
                            static_cast<size_t>(n),
                            band_rows,
                            chunk,
                            valid,
                            nullptr,
                            nullptr,
                            use_nt && valid == 64,
                            &band_prepacked);
                    }
                    return;
                }
#endif

                thread_local PersistentAlignedScratch<const Q8_1Block *> row_ptrs_scratch;
                thread_local PersistentAlignedScratch<const float *> scale_ptrs_scratch;
                thread_local PersistentAlignedScratch<const int16_t *> low_ptrs_scratch;
                thread_local PersistentAlignedScratch<codebook_panels::AlignedPanelChunkRow> out_buf_scratch;

#pragma omp for schedule(dynamic, 1)
                for (int task = 0; task < total_tasks; ++task)
                {
                    const int chunk = task / row_bands;
                    const int band = task % row_bands;
                    const int row_begin = band * base_band + std::min(band, rem_band);
                    const int band_rows = base_band + (band < rem_band ? 1 : 0);
                    if (band_rows <= 0)
                        continue;

                    const int col_start = chunk * 64;
                    const int valid = std::min(64, n - col_start);
                    if (valid <= 0)
                        continue;

                    const int pair_rows = band_rows * 2;
                    const size_t pair_sz = static_cast<size_t>(pair_rows);
                    const Q8_1Block **const row_ptrs = row_ptrs_scratch.ensure(pair_sz);
                    const float **const scale_ptrs = scale_ptrs_scratch.ensure(pair_sz);
                    const int16_t **const low_ptrs = low_ptr ? low_ptrs_scratch.ensure(pair_sz) : nullptr;
                    auto *const out_buf = out_buf_scratch.ensure(pair_sz);
                    if (!row_ptrs || !scale_ptrs || (low_ptr && !low_ptrs) || !out_buf)
                    {
                        failed.store(true, std::memory_order_relaxed);
                        continue;
                    }

                    for (int r = 0; r < band_rows; ++r)
                    {
                        const int gr = row_begin + r;
                        const size_t roff = static_cast<size_t>(gr) * static_cast<size_t>(bpr);
                        const size_t poff = static_cast<size_t>(gr) * 2u * static_cast<size_t>(bpr);
                        row_ptrs[static_cast<size_t>(2 * r)] = primary_ptr + roff;
                        row_ptrs[static_cast<size_t>(2 * r + 1)] = residual_ptr + roff;
                        scale_ptrs[static_cast<size_t>(2 * r)] = dr_ptr + poff;
                        scale_ptrs[static_cast<size_t>(2 * r + 1)] = dr_ptr + poff + static_cast<size_t>(bpr);
                        if (low_ptr)
                        {
                            low_ptrs[static_cast<size_t>(2 * r)] = low_ptr + poff;
                            low_ptrs[static_cast<size_t>(2 * r + 1)] = low_ptr + poff + static_cast<size_t>(bpr);
                        }
                    }

                    auto *out_rows = reinterpret_cast<float (*)[codebook_panels::kPanelChunkCols]>(out_buf);
                    // Unpartitioned K (k_tiles=1, bpt=bpr) matches cpuNativeResidualChunk bit-for-bit.
                    codebook_panels::runCodebookStripChunkPanelAVX512(
                        *packed_ptr,
                        row_ptrs,
                        pair_rows,
                        out_rows,
                        chunk,
                        bpr,
                        /*k_tiles=*/1,
                        /*bpt=*/bpr,
                        low_ptr ? low_ptrs : nullptr,
                        scale_ptrs);

                    const size_t ldc = static_cast<size_t>(n);
                    if (valid == 64)
                    {
                        for (int r = 0; r < band_rows; ++r)
                        {
                            float *dst = output + static_cast<size_t>(row_begin + r) * ldc + col_start;
                            const float *p0 = out_rows[2 * r];
                            const float *p1 = out_rows[2 * r + 1];
                            _mm512_storeu_ps(dst + 0,  _mm512_add_ps(_mm512_load_ps(p0 + 0),  _mm512_load_ps(p1 + 0)));
                            _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(p0 + 16), _mm512_load_ps(p1 + 16)));
                            _mm512_storeu_ps(dst + 32, _mm512_add_ps(_mm512_load_ps(p0 + 32), _mm512_load_ps(p1 + 32)));
                            _mm512_storeu_ps(dst + 48, _mm512_add_ps(_mm512_load_ps(p0 + 48), _mm512_load_ps(p1 + 48)));
                        }
                    }
                    else
                    {
                        for (int r = 0; r < band_rows; ++r)
                        {
                            float *dst = output + static_cast<size_t>(row_begin + r) * ldc + col_start;
                            const float *p0 = out_rows[2 * r];
                            const float *p1 = out_rows[2 * r + 1];
                            for (int col = 0; col < valid; col += 8)
                            {
                                storeNativeQuantisedLiveAVX2(
                                    dst, valid, col,
                                    _mm256_add_ps(_mm256_load_ps(p0 + col), _mm256_load_ps(p1 + col)));
                            }
                        }
                    }
                }
                if (use_nt)
                    _mm_sfence();
            };
            OMP_WORKSHARE_REGION(run_work);
            if (failed.load(std::memory_order_relaxed))
            {
                throw std::invalid_argument(
                    "Two-term CPU Q8 activation is nonfinite or its native primary half scale overflows");
            }
            return true;
        }

        template <CPUProjectionNumericalPolicy Policy>
        inline void gemm_unsigned_int8_avx512_l1_strip_chunk_impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *A_q8_strip,
            int strip_rows,
            int k_blocks_stride,
            float *dst_base,
            size_t dst_row_stride_floats,
            int chunk,
            int kb_start,
            int kb_end,
            int cols) noexcept
        {
            constexpr int kMaxStripRows = 48;
            constexpr int kKbBlock = 8; // 8 k-blocks = 16 KiB weights, fits in 32 KiB L1d alongside 12 KiB tile.
            alignas(64) float tile[kMaxStripRows][64];

            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t kb_stride_q8 = static_cast<size_t>(k_blocks_stride);

            for (int kb0 = kb_start; kb0 < kb_end; kb0 += kKbBlock)
            {
                const int kb1 = std::min(kb0 + kKbBlock, kb_end);
                const bool first = (kb0 == kb_start);
                int rr = 0;

                // 3row x 4z: 12 FP32 + 12 INT32 accumulators + 3 broadcasts + 1 weight = 28 ZMMs (zero spills),
                // 4:1 vpdpbusd:vpbroadcastd reuse and 100% L1d-hot weights across all strip rows.
                for (; rr + 3 <= strip_rows; rr += 3)
                {
                    const Q8_1Block *r0 = A_q8_strip + static_cast<size_t>(rr + 0) * kb_stride_q8;
                    const Q8_1Block *r1 = A_q8_strip + static_cast<size_t>(rr + 1) * kb_stride_q8;
                    const Q8_1Block *r2 = A_q8_strip + static_cast<size_t>(rr + 2) * kb_stride_q8;
                    __m512 fp00 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 0);
                    __m512 fp01 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 16);
                    __m512 fp02 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 32);
                    __m512 fp03 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 48);
                    __m512 fp10 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 0);
                    __m512 fp11 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 16);
                    __m512 fp12 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 32);
                    __m512 fp13 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 48);
                    __m512 fp20 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 0);
                    __m512 fp21 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 16);
                    __m512 fp22 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 32);
                    __m512 fp23 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 2] + 48);

                    for (int kb = kb0; kb < kb1; ++kb)
                    {
                        const Q8_1Block &a0 = r0[kb], &a1 = r1[kb], &a2 = r2[kb];
                        const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                        __m512i i00 = _mm512_setzero_si512(), i01 = _mm512_setzero_si512();
                        __m512i i02 = _mm512_setzero_si512(), i03 = _mm512_setzero_si512();
                        __m512i i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512();
                        __m512i i12 = _mm512_setzero_si512(), i13 = _mm512_setzero_si512();
                        __m512i i20 = _mm512_setzero_si512(), i21 = _mm512_setzero_si512();
                        __m512i i22 = _mm512_setzero_si512(), i23 = _mm512_setzero_si512();

                        const __m512i sign_bit = _mm512_set1_epi8(-128);
                        for (int g = 0; g < 8; ++g)
                        {
                            int32_t w0, w1, w2;
                            std::memcpy(&w0, a0.qs + g * 4, 4);
                            std::memcpy(&w1, a1.qs + g * 4, 4);
                            std::memcpy(&w2, a2.qs + g * 4, 4);
                            const __m512i a0_bc = _mm512_set1_epi32(w0);
                            const __m512i a1_bc = _mm512_set1_epi32(w1);
                            const __m512i a2_bc = _mm512_set1_epi32(w2);
                            const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;

                            const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit);
                            i00 = _mm512_dpbusd_epi32(i00, b0, a0_bc);
                            i10 = _mm512_dpbusd_epi32(i10, b0, a1_bc);
                            i20 = _mm512_dpbusd_epi32(i20, b0, a2_bc);

                            const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
                            i01 = _mm512_dpbusd_epi32(i01, b1, a0_bc);
                            i11 = _mm512_dpbusd_epi32(i11, b1, a1_bc);
                            i21 = _mm512_dpbusd_epi32(i21, b1, a2_bc);

                            const __m512i b2 = _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit);
                            i02 = _mm512_dpbusd_epi32(i02, b2, a0_bc);
                            i12 = _mm512_dpbusd_epi32(i12, b2, a1_bc);
                            i22 = _mm512_dpbusd_epi32(i22, b2, a2_bc);

                            const __m512i b3 = _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit);
                            i03 = _mm512_dpbusd_epi32(i03, b3, a0_bc);
                            i13 = _mm512_dpbusd_epi32(i13, b3, a1_bc);
                            i23 = _mm512_dpbusd_epi32(i23, b3, a2_bc);
                        }
                        const __m512i ub0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                        const __m512i ub1 = _mm512_set1_epi32(static_cast<int32_t>(a1.sum_qs) * 128);
                        const __m512i ub2 = _mm512_set1_epi32(static_cast<int32_t>(a2.sum_qs) * 128);
                        const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride);
                        const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                        const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                        const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d);

                        const __m512 s0 = loadScales512(packed, sc_ptr + 0);
                        fp00 = accumulateSingleScaleBlockAVX512(fp00, _mm512_sub_epi32(i00, ub0), s0, d0, Policy);
                        fp10 = accumulateSingleScaleBlockAVX512(fp10, _mm512_sub_epi32(i10, ub1), s0, d1, Policy);
                        fp20 = accumulateSingleScaleBlockAVX512(fp20, _mm512_sub_epi32(i20, ub2), s0, d2, Policy);

                        const __m512 s1 = loadScales512(packed, sc_ptr + 16);
                        fp01 = accumulateSingleScaleBlockAVX512(fp01, _mm512_sub_epi32(i01, ub0), s1, d0, Policy);
                        fp11 = accumulateSingleScaleBlockAVX512(fp11, _mm512_sub_epi32(i11, ub1), s1, d1, Policy);
                        fp21 = accumulateSingleScaleBlockAVX512(fp21, _mm512_sub_epi32(i21, ub2), s1, d2, Policy);

                        const __m512 s2 = loadScales512(packed, sc_ptr + 32);
                        fp02 = accumulateSingleScaleBlockAVX512(fp02, _mm512_sub_epi32(i02, ub0), s2, d0, Policy);
                        fp12 = accumulateSingleScaleBlockAVX512(fp12, _mm512_sub_epi32(i12, ub1), s2, d1, Policy);
                        fp22 = accumulateSingleScaleBlockAVX512(fp22, _mm512_sub_epi32(i22, ub2), s2, d2, Policy);

                        const __m512 s3 = loadScales512(packed, sc_ptr + 48);
                        fp03 = accumulateSingleScaleBlockAVX512(fp03, _mm512_sub_epi32(i03, ub0), s3, d0, Policy);
                        fp13 = accumulateSingleScaleBlockAVX512(fp13, _mm512_sub_epi32(i13, ub1), s3, d1, Policy);
                        fp23 = accumulateSingleScaleBlockAVX512(fp23, _mm512_sub_epi32(i23, ub2), s3, d2, Policy);
                    }
                    _mm512_store_ps(tile[rr + 0] + 0, fp00); _mm512_store_ps(tile[rr + 0] + 16, fp01);
                    _mm512_store_ps(tile[rr + 0] + 32, fp02); _mm512_store_ps(tile[rr + 0] + 48, fp03);
                    _mm512_store_ps(tile[rr + 1] + 0, fp10); _mm512_store_ps(tile[rr + 1] + 16, fp11);
                    _mm512_store_ps(tile[rr + 1] + 32, fp12); _mm512_store_ps(tile[rr + 1] + 48, fp13);
                    _mm512_store_ps(tile[rr + 2] + 0, fp20); _mm512_store_ps(tile[rr + 2] + 16, fp21);
                    _mm512_store_ps(tile[rr + 2] + 32, fp22); _mm512_store_ps(tile[rr + 2] + 48, fp23);
                }

                // 2-row tail in exact same 4z pass
                if (rr + 2 <= strip_rows)
                {
                    const Q8_1Block *r0 = A_q8_strip + static_cast<size_t>(rr + 0) * kb_stride_q8;
                    const Q8_1Block *r1 = A_q8_strip + static_cast<size_t>(rr + 1) * kb_stride_q8;
                    __m512 fp00 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 0);
                    __m512 fp01 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 16);
                    __m512 fp02 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 32);
                    __m512 fp03 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 0] + 48);
                    __m512 fp10 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 0);
                    __m512 fp11 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 16);
                    __m512 fp12 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 32);
                    __m512 fp13 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr + 1] + 48);
                    for (int kb = kb0; kb < kb1; ++kb)
                    {
                        const Q8_1Block &a0 = r0[kb], &a1 = r1[kb];
                        const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                        __m512i i00 = _mm512_setzero_si512(), i01 = _mm512_setzero_si512();
                        __m512i i02 = _mm512_setzero_si512(), i03 = _mm512_setzero_si512();
                        __m512i i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512();
                        __m512i i12 = _mm512_setzero_si512(), i13 = _mm512_setzero_si512();
                        const __m512i sign_bit = _mm512_set1_epi8(-128);
                        for (int g = 0; g < 8; ++g)
                        {
                            int32_t w0, w1;
                            std::memcpy(&w0, a0.qs + g * 4, 4);
                            std::memcpy(&w1, a1.qs + g * 4, 4);
                            const __m512i a0_bc = _mm512_set1_epi32(w0);
                            const __m512i a1_bc = _mm512_set1_epi32(w1);
                            const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                            const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit);
                            i00 = _mm512_dpbusd_epi32(i00, b0, a0_bc); i10 = _mm512_dpbusd_epi32(i10, b0, a1_bc);
                            const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
                            i01 = _mm512_dpbusd_epi32(i01, b1, a0_bc); i11 = _mm512_dpbusd_epi32(i11, b1, a1_bc);
                            const __m512i b2 = _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit);
                            i02 = _mm512_dpbusd_epi32(i02, b2, a0_bc); i12 = _mm512_dpbusd_epi32(i12, b2, a1_bc);
                            const __m512i b3 = _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit);
                            i03 = _mm512_dpbusd_epi32(i03, b3, a0_bc); i13 = _mm512_dpbusd_epi32(i13, b3, a1_bc);
                        }
                        const __m512i ub0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                        const __m512i ub1 = _mm512_set1_epi32(static_cast<int32_t>(a1.sum_qs) * 128);
                        const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride);
                        const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                        const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                        const __m512 s0 = loadScales512(packed, sc_ptr + 0);
                        fp00 = accumulateSingleScaleBlockAVX512(fp00, _mm512_sub_epi32(i00, ub0), s0, d0, Policy);
                        fp10 = accumulateSingleScaleBlockAVX512(fp10, _mm512_sub_epi32(i10, ub1), s0, d1, Policy);
                        const __m512 s1 = loadScales512(packed, sc_ptr + 16);
                        fp01 = accumulateSingleScaleBlockAVX512(fp01, _mm512_sub_epi32(i01, ub0), s1, d0, Policy);
                        fp11 = accumulateSingleScaleBlockAVX512(fp11, _mm512_sub_epi32(i11, ub1), s1, d1, Policy);
                        const __m512 s2 = loadScales512(packed, sc_ptr + 32);
                        fp02 = accumulateSingleScaleBlockAVX512(fp02, _mm512_sub_epi32(i02, ub0), s2, d0, Policy);
                        fp12 = accumulateSingleScaleBlockAVX512(fp12, _mm512_sub_epi32(i12, ub1), s2, d1, Policy);
                        const __m512 s3 = loadScales512(packed, sc_ptr + 48);
                        fp03 = accumulateSingleScaleBlockAVX512(fp03, _mm512_sub_epi32(i03, ub0), s3, d0, Policy);
                        fp13 = accumulateSingleScaleBlockAVX512(fp13, _mm512_sub_epi32(i13, ub1), s3, d1, Policy);
                    }
                    _mm512_store_ps(tile[rr + 0] + 0, fp00); _mm512_store_ps(tile[rr + 0] + 16, fp01);
                    _mm512_store_ps(tile[rr + 0] + 32, fp02); _mm512_store_ps(tile[rr + 0] + 48, fp03);
                    _mm512_store_ps(tile[rr + 1] + 0, fp10); _mm512_store_ps(tile[rr + 1] + 16, fp11);
                    _mm512_store_ps(tile[rr + 1] + 32, fp12); _mm512_store_ps(tile[rr + 1] + 48, fp13);
                    rr += 2;
                }

                // 1-row tail
                if (rr < strip_rows)
                {
                    const Q8_1Block *r0 = A_q8_strip + static_cast<size_t>(rr) * kb_stride_q8;
                    __m512 fp00 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 0);
                    __m512 fp01 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 16);
                    __m512 fp02 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 32);
                    __m512 fp03 = first ? _mm512_setzero_ps() : _mm512_load_ps(tile[rr] + 48);
                    for (int kb = kb0; kb < kb1; ++kb)
                    {
                        const Q8_1Block &a0 = r0[kb];
                        const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                        __m512i i00 = _mm512_setzero_si512(), i01 = _mm512_setzero_si512();
                        __m512i i02 = _mm512_setzero_si512(), i03 = _mm512_setzero_si512();
                        const __m512i sign_bit = _mm512_set1_epi8(-128);
                        for (int g = 0; g < 8; ++g)
                        {
                            int32_t w0;
                            std::memcpy(&w0, a0.qs + g * 4, 4);
                            const __m512i a0_bc = _mm512_set1_epi32(w0);
                            const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                            i00 = _mm512_dpbusd_epi32(i00, _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit), a0_bc);
                            i01 = _mm512_dpbusd_epi32(i01, _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit), a0_bc);
                            i02 = _mm512_dpbusd_epi32(i02, _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit), a0_bc);
                            i03 = _mm512_dpbusd_epi32(i03, _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit), a0_bc);
                        }
                        const __m512i ub0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                        const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride);
                        const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                        fp00 = accumulateSingleScaleBlockAVX512(fp00, _mm512_sub_epi32(i00, ub0), loadScales512(packed, sc_ptr + 0), d0, Policy);
                        fp01 = accumulateSingleScaleBlockAVX512(fp01, _mm512_sub_epi32(i01, ub0), loadScales512(packed, sc_ptr + 16), d0, Policy);
                        fp02 = accumulateSingleScaleBlockAVX512(fp02, _mm512_sub_epi32(i02, ub0), loadScales512(packed, sc_ptr + 32), d0, Policy);
                        fp03 = accumulateSingleScaleBlockAVX512(fp03, _mm512_sub_epi32(i03, ub0), loadScales512(packed, sc_ptr + 48), d0, Policy);
                    }
                    _mm512_store_ps(tile[rr] + 0, fp00); _mm512_store_ps(tile[rr] + 16, fp01);
                    _mm512_store_ps(tile[rr] + 32, fp02); _mm512_store_ps(tile[rr] + 48, fp03);
                }
            }

            const size_t copy_bytes = static_cast<size_t>(cols) * sizeof(float);
            for (int rr = 0; rr < strip_rows; ++rr)
                std::memcpy(dst_base + static_cast<size_t>(rr) * dst_row_stride_floats, tile[rr], copy_bytes);
        }

        template <CPUProjectionNumericalPolicy Policy>
        inline void gemm_6row_unsigned_int8_2z_sum_pairs_impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *a0_row, const Q8_1Block *a1_row,
            const Q8_1Block *a2_row, const Q8_1Block *a3_row,
            const Q8_1Block *a4_row, const Q8_1Block *a5_row,
            float *out0, float *out1, float *out2,
            int chunk, int kb_start, int kb_end) noexcept
        {
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const int combined_columns = packed.N - chunk * 64;

            for (int zbase = 0; zbase < 4; zbase += 2)
            {
                __m512 fp0_0 = _mm512_setzero_ps(), fp0_1 = _mm512_setzero_ps();
                __m512 fp1_0 = _mm512_setzero_ps(), fp1_1 = _mm512_setzero_ps();
                __m512 fp2_0 = _mm512_setzero_ps(), fp2_1 = _mm512_setzero_ps();
                __m512 fp3_0 = _mm512_setzero_ps(), fp3_1 = _mm512_setzero_ps();
                __m512 fp4_0 = _mm512_setzero_ps(), fp4_1 = _mm512_setzero_ps();
                __m512 fp5_0 = _mm512_setzero_ps(), fp5_1 = _mm512_setzero_ps();

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const Q8_1Block &a0 = a0_row[kb], &a1 = a1_row[kb];
                    const Q8_1Block &a2 = a2_row[kb], &a3 = a3_row[kb];
                    const Q8_1Block &a4 = a4_row[kb], &a5 = a5_row[kb];
                    const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;

                    __m512i i0_0 = _mm512_setzero_si512(), i0_1 = _mm512_setzero_si512();
                    __m512i i1_0 = _mm512_setzero_si512(), i1_1 = _mm512_setzero_si512();
                    __m512i i2_0 = _mm512_setzero_si512(), i2_1 = _mm512_setzero_si512();
                    __m512i i3_0 = _mm512_setzero_si512(), i3_1 = _mm512_setzero_si512();
                    __m512i i4_0 = _mm512_setzero_si512(), i4_1 = _mm512_setzero_si512();
                    __m512i i5_0 = _mm512_setzero_si512(), i5_1 = _mm512_setzero_si512();

                    const __m512i sign_bit = _mm512_set1_epi8(-128);
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w0, w1, w2, w3, w4, w5;
                        std::memcpy(&w0, a0.qs + g * 4, 4); std::memcpy(&w1, a1.qs + g * 4, 4);
                        std::memcpy(&w2, a2.qs + g * 4, 4); std::memcpy(&w3, a3.qs + g * 4, 4);
                        std::memcpy(&w4, a4.qs + g * 4, 4); std::memcpy(&w5, a5.qs + g * 4, 4);
                        const __m512i a0_bc = _mm512_set1_epi32(w0), a1_bc = _mm512_set1_epi32(w1);
                        const __m512i a2_bc = _mm512_set1_epi32(w2), a3_bc = _mm512_set1_epi32(w3);
                        const __m512i a4_bc = _mm512_set1_epi32(w4), a5_bc = _mm512_set1_epi32(w5);
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + static_cast<size_t>(zbase) * 64u;
                        const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
                        i0_0 = _mm512_dpbusd_epi32(i0_0, b0, a0_bc); i1_0 = _mm512_dpbusd_epi32(i1_0, b0, a1_bc);
                        i2_0 = _mm512_dpbusd_epi32(i2_0, b0, a2_bc); i3_0 = _mm512_dpbusd_epi32(i3_0, b0, a3_bc);
                        i4_0 = _mm512_dpbusd_epi32(i4_0, b0, a4_bc); i5_0 = _mm512_dpbusd_epi32(i5_0, b0, a5_bc);
                        const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
                        i0_1 = _mm512_dpbusd_epi32(i0_1, b1, a0_bc); i1_1 = _mm512_dpbusd_epi32(i1_1, b1, a1_bc);
                        i2_1 = _mm512_dpbusd_epi32(i2_1, b1, a2_bc); i3_1 = _mm512_dpbusd_epi32(i3_1, b1, a3_bc);
                        i4_1 = _mm512_dpbusd_epi32(i4_1, b1, a4_bc); i5_1 = _mm512_dpbusd_epi32(i5_1, b1, a5_bc);
                    }
                    const __m512i u0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                    const __m512i u1 = _mm512_set1_epi32(static_cast<int32_t>(a1.sum_qs) * 128);
                    const __m512i u2 = _mm512_set1_epi32(static_cast<int32_t>(a2.sum_qs) * 128);
                    const __m512i u3 = _mm512_set1_epi32(static_cast<int32_t>(a3.sum_qs) * 128);
                    const __m512i u4 = _mm512_set1_epi32(static_cast<int32_t>(a4.sum_qs) * 128);
                    const __m512i u5 = _mm512_set1_epi32(static_cast<int32_t>(a5.sum_qs) * 128);
                    const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + zbase * 16;
                    const __m512 sc0 = loadScales512(packed, sc_ptr);
                    const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d), d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                    const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d), d3 = nativeQuantisedFP16ScaleToFP32(a3.d);
                    const float d4 = nativeQuantisedFP16ScaleToFP32(a4.d), d5 = nativeQuantisedFP16ScaleToFP32(a5.d);

                    fp0_0 = accumulateSingleScaleBlockAVX512(fp0_0, _mm512_sub_epi32(i0_0, u0), sc0, d0, Policy);
                    fp0_1 = accumulateSingleScaleBlockAVX512(fp0_1, _mm512_sub_epi32(i0_1, u0), sc1, d0, Policy);
                    fp1_0 = accumulateSingleScaleBlockAVX512(fp1_0, _mm512_sub_epi32(i1_0, u1), sc0, d1, Policy);
                    fp1_1 = accumulateSingleScaleBlockAVX512(fp1_1, _mm512_sub_epi32(i1_1, u1), sc1, d1, Policy);
                    fp2_0 = accumulateSingleScaleBlockAVX512(fp2_0, _mm512_sub_epi32(i2_0, u2), sc0, d2, Policy);
                    fp2_1 = accumulateSingleScaleBlockAVX512(fp2_1, _mm512_sub_epi32(i2_1, u2), sc1, d2, Policy);
                    fp3_0 = accumulateSingleScaleBlockAVX512(fp3_0, _mm512_sub_epi32(i3_0, u3), sc0, d3, Policy);
                    fp3_1 = accumulateSingleScaleBlockAVX512(fp3_1, _mm512_sub_epi32(i3_1, u3), sc1, d3, Policy);
                    fp4_0 = accumulateSingleScaleBlockAVX512(fp4_0, _mm512_sub_epi32(i4_0, u4), sc0, d4, Policy);
                    fp4_1 = accumulateSingleScaleBlockAVX512(fp4_1, _mm512_sub_epi32(i4_1, u4), sc1, d4, Policy);
                    fp5_0 = accumulateSingleScaleBlockAVX512(fp5_0, _mm512_sub_epi32(i5_0, u5), sc0, d5, Policy);
                    fp5_1 = accumulateSingleScaleBlockAVX512(fp5_1, _mm512_sub_epi32(i5_1, u5), sc1, d5, Policy);
                }
                storeNativeQuantisedLiveAVX512(out0, combined_columns, zbase * 16, _mm512_add_ps(fp0_0, fp1_0));
                storeNativeQuantisedLiveAVX512(out0, combined_columns, (zbase + 1) * 16, _mm512_add_ps(fp0_1, fp1_1));
                storeNativeQuantisedLiveAVX512(out1, combined_columns, zbase * 16, _mm512_add_ps(fp2_0, fp3_0));
                storeNativeQuantisedLiveAVX512(out1, combined_columns, (zbase + 1) * 16, _mm512_add_ps(fp2_1, fp3_1));
                storeNativeQuantisedLiveAVX512(out2, combined_columns, zbase * 16, _mm512_add_ps(fp4_0, fp5_0));
                storeNativeQuantisedLiveAVX512(out2, combined_columns, (zbase + 1) * 16, _mm512_add_ps(fp4_1, fp5_1));
            }
        }
    } // namespace
#endif

#if defined(__AVX2__)
    namespace
    {
        template <typename T>
        using PersistentAlignedScratchAVX2 = PersistentAlignedScratch<T>;

        struct PrefillPanelProjMetaAVX2
        {
            const CPUNativeQuantisedPackedWeights *packed = nullptr;
            float *output = nullptr;
            const float *bias = nullptr;
            int full_chunks = 0;
            int prefix_full_chunks = 0;
            int k_tiles = 1;
            int bpt = 1;
            bool needs_low_sum = false;
        };

        int choosePrefillFullChunkRowBandsAVX2(
            int m, int k_blocks, int total_full_chunks, int workers, bool is_q8_direct = false) noexcept
        {
            (void)is_q8_direct;
            if (total_full_chunks <= 0)
                return 1;
            const size_t eff_l2 = std::max<size_t>(
                size_t{128u * 1024u}, codebook_panels_avx2::detectedCacheSizesAVX2().l2_bytes);
            const int slice_kb = std::min(std::max(1, k_blocks), 16);
            const size_t bytes_per_row_slice = static_cast<size_t>(slice_kb) * 40u;
            const size_t a_slice_bytes = static_cast<size_t>(m) * bytes_per_row_slice;
            const int l2_slice_band = std::clamp(
                (static_cast<int>((eff_l2 / 2u) / bytes_per_row_slice) / 4) * 4, 16, 512);
            const int l2_bands =
                (total_full_chunks >= std::max(1, workers) * 4 && a_slice_bytes > (eff_l2 / 2u) && m > l2_slice_band)
                    ? ((m + l2_slice_band - 1) / l2_slice_band)
                    : 1;
            if (workers <= 1)
                return l2_bands;
            const int target_tasks = workers * 2;
            const int parallel_bands = (total_full_chunks >= target_tasks)
                ? 1
                : ((target_tasks + total_full_chunks - 1) / total_full_chunks);
            const int min_band = std::max(8, std::min(l2_slice_band, 64) / 2);
            const int max_by_rows = std::max(1, m / min_band);
            return std::clamp(std::max(l2_bands, parallel_bands), 1, max_by_rows);
        }

        void runPrefillNativeFullChunkBundleInTeamAVX2(
            const Q8_1Block *shared_q8,
            const int16_t *low_all,
            const float *dr_all,
            int m,
            int k_blocks,
            const PrefillPanelProjMetaAVX2 *metas,
            int num_projections,
            int total_full_chunks,
            int row_bands) noexcept
        {
            const int total_tasks = total_full_chunks * row_bands;
            const int base_band = m / row_bands;
            const int rem_band = m % row_bands;

#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < total_tasks; ++task)
            {
                const int chunk_global = task / row_bands;
                const int band = task % row_bands;
                const int row_begin = band * base_band + std::min(band, rem_band);
                const int band_rows = base_band + (band < rem_band ? 1 : 0);
                if (band_rows <= 0)
                    continue;

                int p = 0;
                while (p + 1 < num_projections && chunk_global >= metas[p + 1].prefix_full_chunks)
                    ++p;
                const auto &meta = metas[p];
                const int chunk = chunk_global - meta.prefix_full_chunks;
                const int col_start = chunk * 64;
                const int cols_in_chunk = std::min(64, meta.packed->N - col_start);
                if (cols_in_chunk <= 0)
                    continue;

                const size_t blk_offset = static_cast<size_t>(row_begin) * static_cast<size_t>(k_blocks);
                const Q8_1Block *const q8_band = shared_q8 + blk_offset;
                const int16_t *const low_band = (meta.needs_low_sum && low_all) ? (low_all + blk_offset) : nullptr;
                const float *const dr_band = dr_all ? (dr_all + blk_offset) : nullptr;
                float *const dst_band =
                    meta.output + static_cast<size_t>(row_begin) * static_cast<size_t>(meta.packed->N);
                const float *const bias_chunk = meta.bias ? (meta.bias + col_start) : nullptr;

                codebook_panels_avx2::runCodebookContiguousBandPanelAVX2(
                    *meta.packed, q8_band, low_band, dr_band, band_rows, k_blocks, dst_band,
                    static_cast<size_t>(meta.packed->N), bias_chunk,
                    chunk, meta.k_tiles, meta.bpt, cols_in_chunk, m);
            }
        }

        bool tryPrefillNativeL1MultiProjectionAVX2(
            const float *A_fp32,
            Q8_1Block *shared_q8,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept
        {
            constexpr int kMaxProjs = static_cast<int>(NativeQuantisedFusedRowsPlan::capacity);
            if (!A_fp32 || !shared_q8 || m < 3 || k <= 0 ||
                num_projections <= 0 || num_projections > kMaxProjs)
            {
                return false;
            }
            const bool in_team = ::llaminar::v2::inLexicalWorkshare();
            const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            std::array<PrefillPanelProjMetaAVX2, NativeQuantisedFusedRowsPlan::capacity> metas{};
            int total_full_chunks = 0;
            bool any_low_sum = false;
            for (int p = 0; p < num_projections; ++p)
            {
                const auto *packed = packed_ptrs[p];
                if (!packed || !packed->hasInterleavedData() || !outputs[p] ||
                    packed->K != k || packed->blocks_per_row != k_blocks ||
                    !codebook_panels_avx2::supportsCodebookPanelAVX2(*packed) ||
                    m < codebook_panels_avx2::codebookPanelMinRowsAVX2(*packed))
                {
                    return false;
                }
                const bool needs_low = codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(*packed);
                any_low_sum = any_low_sum || needs_low;
                const auto serial_cfg = serialTileConfigForPackedMatrix(*packed, policy_ns[p], packed->K, workers);
                const int k_tiles = nativeQuantisedUsesKPartitions(serial_cfg.k_tiles) ? serial_cfg.k_tiles : 1;
                const int bpt = (k_blocks + k_tiles - 1) / k_tiles;
                const int fc = (packed->N + 63) / 64;
                metas[static_cast<size_t>(p)] = PrefillPanelProjMetaAVX2{
                    .packed = packed,
                    .output = outputs[p],
                    .bias = biases[p],
                    .full_chunks = fc,
                    .prefix_full_chunks = total_full_chunks,
                    .k_tiles = k_tiles,
                    .bpt = bpt,
                    .needs_low_sum = needs_low,
                };
                total_full_chunks += fc;
            }
            if (total_full_chunks <= 0)
                return false;

            struct TeamScratchPtrsAVX2 { int16_t *low = nullptr; float *dr = nullptr; bool ok = true; };
            auto ensure_scratch = [&]() noexcept -> TeamScratchPtrsAVX2
            {
                thread_local PersistentAlignedScratchAVX2<int16_t> low_storage;
                thread_local PersistentAlignedScratchAVX2<float> dr_storage;
                TeamScratchPtrsAVX2 out{};
                const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
                if (any_low_sum && !(out.low = low_storage.ensure(total_blocks))) { out.ok = false; return out; }
                if (!(out.dr = dr_storage.ensure(total_blocks))) { out.ok = false; return out; }
                return out;
            };
            TeamScratchPtrsAVX2 sp{};
            if (in_team)
            {
#pragma omp single copyprivate(sp)
                {
                    sp = ensure_scratch();
                }
            }
            else
            {
                sp = ensure_scratch();
            }
            if (!sp.ok)
                return false;

            const bool any_q8_direct = (metas[0].packed != nullptr) &&
                (codebook_panels_avx2::classifyCodebookPanelAVX2(*metas[0].packed) ==
                 codebook_panels_avx2::PanelCodebookKindAVX2::Q8_Direct);
            const int row_bands = choosePrefillFullChunkRowBandsAVX2(
                m, k_blocks, total_full_chunks, workers, any_q8_direct);
            const PrefillPanelProjMetaAVX2 *const metas_ptr = metas.data();
            auto run_all = [=]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < m; ++row)
                {
                    const float *const src_row = A_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                    const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(k_blocks);
                    Q8_1Block *const dst_row = shared_q8 + blk_off;
                    int16_t *const low_row = sp.low ? (sp.low + blk_off) : nullptr;
                    float *const dr_row = sp.dr + blk_off;
                    for (int kb = 0; kb < k_blocks; ++kb)
                    {
                        quantizeActivationBlock(src_row + kb * 32, dst_row[kb], std::min(32, k - kb * 32), act_policy);
                        if (low_row)
                            low_row[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_row[kb]));
                        dr_row[kb] = nativeQuantisedFP16ScaleToFP32(dst_row[kb].d);
                    }
                }
                // Implicit barrier publishes shared_q8 / low / dr across all workers.
                runPrefillNativeFullChunkBundleInTeamAVX2(
                    shared_q8, sp.low, sp.dr, m, k_blocks, metas_ptr, num_projections,
                    total_full_chunks, row_bands);
            };
            if (!in_team || omp_get_thread_num() == 0)
            {
                for (int p = 0; p < num_projections; ++p)
                {
                    const auto &meta = metas[static_cast<size_t>(p)];
                    recordPrefillNativeL1PanelLaunch(
                        *meta.packed,
                        m,
                        policy_ns[p],
                        "AVX2",
                        4,
                        "full_chunk_row_bands",
                        meta.bpt,
                        meta.k_tiles,
                        meta.full_chunks * row_bands,
                        workers);
                }
            }
            OMP_WORKSHARE_REGION(run_all);
            return true;
        }

        bool tryPrefillNativeL1SwiGLUDownAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *gate_fp32,
            const float *up_fp32,
            Q8_1Block *shared_q8,
            float *output_fp32,
            int m,
            int k,
            CPUProjectionNumericalPolicy act_policy,
            int policy_n) noexcept
        {
            if (!packed.hasInterleavedData() || !gate_fp32 || !up_fp32 || !shared_q8 || !output_fp32 ||
                m < 3 || k <= 0 || omp_in_parallel() || packed.K != k ||
                !codebook_panels_avx2::supportsCodebookPanelAVX2(packed) ||
                m < codebook_panels_avx2::codebookPanelMinRowsAVX2(packed))
            {
                return false;
            }
            const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            if (packed.blocks_per_row != k_blocks)
                return false;
            const bool needs_low = codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(packed);
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            const auto serial_cfg = serialTileConfigForPackedMatrix(packed, policy_n, packed.K, workers);
            const int k_tiles = nativeQuantisedUsesKPartitions(serial_cfg.k_tiles) ? serial_cfg.k_tiles : 1;
            const int bpt = (k_blocks + k_tiles - 1) / k_tiles;
            const int fc = (packed.N + 63) / 64;
            if (fc <= 0)
                return false;

            const PrefillPanelProjMetaAVX2 meta{
                .packed = &packed,
                .output = output_fp32,
                .bias = nullptr,
                .full_chunks = fc,
                .prefix_full_chunks = 0,
                .k_tiles = k_tiles,
                .bpt = bpt,
                .needs_low_sum = needs_low,
            };
            thread_local PersistentAlignedScratchAVX2<int16_t> sw_low_storage;
            thread_local PersistentAlignedScratchAVX2<float> sw_dr_storage;
            const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
            int16_t *low_ptr = nullptr;
            if (needs_low)
            {
                low_ptr = sw_low_storage.ensure(total_blocks);
                if (!low_ptr)
                    return false;
            }
            float *const dr_ptr = sw_dr_storage.ensure(total_blocks);
            if (!dr_ptr)
                return false;

            const bool is_q8_direct =
                (codebook_panels_avx2::classifyCodebookPanelAVX2(packed) ==
                 codebook_panels_avx2::PanelCodebookKindAVX2::Q8_Direct);
            const int row_bands = choosePrefillFullChunkRowBandsAVX2(m, k_blocks, fc, workers, is_q8_direct);
            auto run_all = [=, &meta]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < m; ++row)
                {
                    const float *const g_row = gate_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                    const float *const u_row = up_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                    const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(k_blocks);
                    Q8_1Block *const dst_row = shared_q8 + blk_off;
                    int16_t *const low_row = low_ptr ? (low_ptr + blk_off) : nullptr;
                    float *const dr_row = dr_ptr + blk_off;
                    alignas(32) float swiglu_chunk[64];
                    for (int c = 0; c < k; c += 64)
                    {
                        const int cols = std::min(64, k - c);
                        if (act_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            primitives::compute_swiglu_gpu_aligned_expert_serial(g_row + c, u_row + c, swiglu_chunk, cols);
                        else
                            primitives::compute_swiglu_serial(g_row + c, u_row + c, swiglu_chunk, cols);
                        const int kb = c / 32;
                        const int n_b = (cols + 31) / 32;
                        for (int b = 0; b < n_b; ++b)
                        {
                            quantizeActivationBlock(
                                swiglu_chunk + b * 32, dst_row[kb + b], std::min(32, cols - b * 32), act_policy);
                            if (low_row)
                                low_row[kb + b] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_row[kb + b]));
                            dr_row[kb + b] = nativeQuantisedFP16ScaleToFP32(dst_row[kb + b].d);
                        }
                    }
                }
                // Implicit barrier publishes SwiGLU Q8 / low / dr rows across all workers.
                runPrefillNativeFullChunkBundleInTeamAVX2(
                    shared_q8, low_ptr, dr_ptr, m, k_blocks, &meta, 1, fc, row_bands);
            };
            recordPrefillNativeL1PanelLaunch(
                packed,
                m,
                policy_n,
                "AVX2",
                4,
                "full_chunk_row_bands",
                bpt,
                k_tiles,
                fc * row_bands,
                workers);
            OMP_WORKSHARE_REGION(run_all);
            return true;
        }

        bool tryVerifierPreqMultiProjectionAVX2(
            const Q8_1Block *shared_q8,
            int live_rows,
            int k,
            const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
            float *const *outputs,
            const float *const *biases,
            const int *policy_ns,
            int num_projections) noexcept
        {
            constexpr int kMaxProjs = static_cast<int>(NativeQuantisedFusedRowsPlan::capacity);
            const auto &tile_override = debugEnv().cpu_vnni;
            if (!shared_q8 || live_rows < 3 || k < 512 || omp_in_parallel() ||
                num_projections <= 0 || num_projections > kMaxProjs ||
                tile_override.n_block_chunks > 0 ||
                tile_override.k_tile_blocks > 0 ||
                tile_override.m_unroll > 0)
            {
                return false;
            }
            const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            std::array<PrefillPanelProjMetaAVX2, NativeQuantisedFusedRowsPlan::capacity> metas{};
            int total_full_chunks = 0;
            bool any_low_sum = false;
            for (int p = 0; p < num_projections; ++p)
            {
                const auto *packed = packed_ptrs[p];
                if (!packed || !packed->hasInterleavedData() || !outputs[p] ||
                    packed->K != k || packed->blocks_per_row != k_blocks ||
                    !codebook_panels_avx2::supportsCodebookPanelAVX2(*packed) ||
                    live_rows < codebook_panels_avx2::codebookPanelMinRowsAVX2(*packed))
                {
                    return false;
                }
                const auto serial_cfg = serialTileConfigForPackedMatrix(*packed, policy_ns[p], packed->K, workers);
                if (nativeQuantisedUsesKPartitions(serial_cfg.k_tiles))
                    return false;
                const bool needs_low = codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(*packed);
                any_low_sum = any_low_sum || needs_low;
                const int fc = (packed->N + 63) / 64;
                metas[static_cast<size_t>(p)] = PrefillPanelProjMetaAVX2{
                    .packed = packed,
                    .output = outputs[p],
                    .bias = biases[p],
                    .full_chunks = fc,
                    .prefix_full_chunks = total_full_chunks,
                    .k_tiles = 1,
                    .bpt = k_blocks,
                    .needs_low_sum = needs_low,
                };
                total_full_chunks += fc;
            }
            if (total_full_chunks <= 0)
                return false;

            thread_local PersistentAlignedScratchAVX2<int16_t> ver_low_storage;
            thread_local PersistentAlignedScratchAVX2<float> ver_dr_storage;
            const size_t total_blocks = static_cast<size_t>(live_rows) * static_cast<size_t>(k_blocks);
            int16_t *low_ptr = nullptr;
            if (any_low_sum)
            {
                low_ptr = ver_low_storage.ensure(total_blocks);
                if (!low_ptr)
                    return false;
            }
            float *const dr_ptr = ver_dr_storage.ensure(total_blocks);
            if (!dr_ptr)
                return false;

            const bool any_q8_direct = (metas[0].packed != nullptr) &&
                (codebook_panels_avx2::classifyCodebookPanelAVX2(*metas[0].packed) ==
                 codebook_panels_avx2::PanelCodebookKindAVX2::Q8_Direct);
            const int row_bands = choosePrefillFullChunkRowBandsAVX2(
                live_rows, k_blocks, total_full_chunks, workers, any_q8_direct);
            const PrefillPanelProjMetaAVX2 *const metas_ptr = metas.data();
            auto run_all = [=]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < live_rows; ++row)
                {
                    const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(k_blocks);
                    const Q8_1Block *const src_row = shared_q8 + blk_off;
                    int16_t *const low_row = low_ptr ? (low_ptr + blk_off) : nullptr;
                    float *const dr_row = dr_ptr + blk_off;
                    for (int kb = 0; kb < k_blocks; ++kb)
                    {
                        if (low_row)
                            low_row[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(src_row[kb]));
                        dr_row[kb] = nativeQuantisedFP16ScaleToFP32(src_row[kb].d);
                    }
                }
                // Implicit barrier publishes low / dr across all workers.
                runPrefillNativeFullChunkBundleInTeamAVX2(
                    shared_q8, low_ptr, dr_ptr, live_rows, k_blocks, metas_ptr, num_projections,
                    total_full_chunks, row_bands);
            };
            for (int p = 0; p < num_projections; ++p)
            {
                const auto &meta = metas[static_cast<size_t>(p)];
                recordPrefillNativeL1PanelLaunch(
                    *meta.packed,
                    live_rows,
                    policy_ns[p],
                    "AVX2",
                    4,
                    "verifier_preq_panel",
                    k_blocks,
                    1,
                    meta.full_chunks * row_bands,
                    workers);
            }
            OMP_WORKSHARE_REGION(run_all);
            return true;
        }

        template <bool HasHCActivation>
        bool tryPrefillTwoTermQ8PanelAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const float *input,
            float *activated,
            float *output,
            DeviceRowRange rows,
            std::span<Q8_1Block> primary,
            std::span<Q8_1Block> residual)
        {
            const int physical = rows.physicalRows();
            const int n = packed.N;
            const int k = packed.K;
            const int bpr = packed.blocks_per_row;
            validateCPUQ8ResidualSource(packed, physical, n, k);
            const auto needed = cpuProjectionQ8Blocks(physical, k);
            if (!input || !output || input == output ||
                primary.size() < needed || residual.size() < needed ||
                primary.data() == residual.data())
            {
                throw std::invalid_argument(
                    "Two-term CPU Q8 requires distinct prepared operands and complete admitted primary/residual banks");
            }
            const std::array writes{
                Q8ResidualStorageSpan{output, static_cast<std::size_t>(physical) * static_cast<std::size_t>(n) * sizeof(float), alignof(float)},
                Q8ResidualStorageSpan{primary.data(), needed * sizeof(Q8_1Block), alignof(Q8_1Block)},
                Q8ResidualStorageSpan{residual.data(), needed * sizeof(Q8_1Block), alignof(Q8_1Block)}};
            const std::array reads{
                Q8ResidualStorageSpan{input, static_cast<std::size_t>(physical) * static_cast<std::size_t>(k) * sizeof(float), alignof(float)},
                Q8ResidualStorageSpan{packed.interleavedBase(), interleavedWorkspaceSize(packed), 1},
                Q8ResidualStorageSpan{rows.countOwner(), rows.countOwner() ? sizeof(std::int32_t) : 0, alignof(std::int32_t)},
                Q8ResidualStorageSpan{&packed, sizeof(packed), alignof(CPUNativeQuantisedPackedWeights)}};
            validateQ8ResidualStorage(writes, reads);
            if constexpr (HasHCActivation)
            {
                const auto bytes = static_cast<std::size_t>(physical) * static_cast<std::size_t>(k) * sizeof(float);
                const std::array activationWrites{Q8ResidualStorageSpan{activated, bytes, alignof(float)}};
                const std::array activationReads{
                    Q8ResidualStorageSpan{input, activated == input ? 0 : bytes, alignof(float)},
                    reads[1], reads[2], reads[3], writes[0], writes[1], writes[2]};
                if (!activated)
                    throw std::invalid_argument("HC CPU requires its retained activation output");
                validateQ8ResidualStorage(activationWrites, activationReads);
            }

            const int live = rows.activeRowsFor(rows.countOwner() ? *rows.countOwner() : rows.countCapacity());
            if (live < 0)
                throw std::invalid_argument("Two-term CPU Q8 live count exceeds retained capacity");
            if (live == 0)
                return true;
            if (live < 4 || omp_in_parallel() || !codebook_panels_avx2::supportsCodebookPanelAVX2(packed))
                return false;

            const bool needs_low = codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(packed);
            const int full_chunks = (n + 63) / 64;
            const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
            const bool is_q8_direct =
                (codebook_panels_avx2::classifyCodebookPanelAVX2(packed) ==
                 codebook_panels_avx2::PanelCodebookKindAVX2::Q8_Direct);
            const int row_bands = choosePrefillFullChunkRowBandsAVX2(live * 2, bpr, full_chunks, workers, is_q8_direct);
            const int total_tasks = full_chunks * row_bands;
            const int base_band = live / row_bands;
            const int rem_band = live % row_bands;
            const int pub_width = HasHCActivation ? qwen4exp::cpu_detail::vectorWidth() : 1;

            thread_local PersistentAlignedScratchAVX2<float> tt_dr_storage;
            thread_local PersistentAlignedScratchAVX2<int16_t> tt_low_storage;
            const size_t total_pair_blocks = static_cast<size_t>(live) * 2u * static_cast<size_t>(bpr);
            float *const dr_ptr = tt_dr_storage.ensure(total_pair_blocks);
            if (!dr_ptr)
                return false;
            int16_t *low_ptr = nullptr;
            if (needs_low)
            {
                low_ptr = tt_low_storage.ensure(total_pair_blocks);
                if (!low_ptr)
                    return false;
            }

            Q8_1Block *const primary_ptr = primary.data();
            Q8_1Block *const residual_ptr = residual.data();
            const CPUNativeQuantisedPackedWeights *const packed_ptr = &packed;
            std::atomic<bool> failed{false};

            auto run_work = [&]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < live; ++row)
                {
                    const size_t base_elem = static_cast<size_t>(row) * static_cast<size_t>(k);
                    if constexpr (HasHCActivation)
                    {
                        qwen4exp::cpu_detail::residualDownChannels(
                            input + base_elem, activated + base_elem, 0, k, pub_width);
                    }
                    const float *const src_row = HasHCActivation ? (activated + base_elem) : (input + base_elem);
                    const size_t row_blk_off = static_cast<size_t>(row) * static_cast<size_t>(bpr);
                    const size_t pair_blk_off = static_cast<size_t>(row) * 2u * static_cast<size_t>(bpr);
                    bool row_failed = false;
                    for (int block = 0; block < bpr; ++block)
                    {
                        Q8_1Block &p_blk = primary_ptr[row_blk_off + static_cast<size_t>(block)];
                        Q8_1Block &r_blk = residual_ptr[row_blk_off + static_cast<size_t>(block)];
                        if (!quantizeTwoTermQ8BlockChecked(
                                src_row + static_cast<size_t>(block) * 32u,
                                p_blk, r_blk, packed_ptr->numerical_policy, true))
                        {
                            row_failed = true;
                            continue;
                        }
                        dr_ptr[pair_blk_off + static_cast<size_t>(block)] =
                            nativeQuantisedFP16ScaleToFP32(p_blk.d);
                        dr_ptr[pair_blk_off + static_cast<size_t>(bpr + block)] =
                            nativeQuantisedFP16ScaleToFP32(r_blk.d);
                        if (low_ptr)
                        {
                            low_ptr[pair_blk_off + static_cast<size_t>(block)] =
                                static_cast<int16_t>(q6k_detail::activationLowHalfSum(p_blk));
                            low_ptr[pair_blk_off + static_cast<size_t>(bpr + block)] =
                                static_cast<int16_t>(q6k_detail::activationLowHalfSum(r_blk));
                        }
                    }
                    if (row_failed)
                        failed.store(true, std::memory_order_relaxed);
                }

                if (failed.load(std::memory_order_relaxed))
                    return;

                thread_local PersistentAlignedScratchAVX2<const Q8_1Block *> row_ptrs_scratch;
                thread_local PersistentAlignedScratchAVX2<const float *> scale_ptrs_scratch;
                thread_local PersistentAlignedScratchAVX2<const int16_t *> low_ptrs_scratch;
                thread_local PersistentAlignedScratchAVX2<codebook_panels_avx2::AlignedPanelChunkRowAVX2> out_buf_scratch;

#pragma omp for schedule(dynamic, 1)
                for (int task = 0; task < total_tasks; ++task)
                {
                    const int chunk = task / row_bands;
                    const int band = task % row_bands;
                    const int row_begin = band * base_band + std::min(band, rem_band);
                    const int band_rows = base_band + (band < rem_band ? 1 : 0);
                    if (band_rows <= 0)
                        continue;

                    const int col_start = chunk * 64;
                    const int valid = std::min(64, n - col_start);
                    if (valid <= 0)
                        continue;

                    const int pair_rows = band_rows * 2;
                    const size_t pair_sz = static_cast<size_t>(pair_rows);
                    const Q8_1Block **const row_ptrs = row_ptrs_scratch.ensure(pair_sz);
                    const float **const scale_ptrs = scale_ptrs_scratch.ensure(pair_sz);
                    const int16_t **const low_ptrs = low_ptr ? low_ptrs_scratch.ensure(pair_sz) : nullptr;
                    auto *const out_buf = out_buf_scratch.ensure(pair_sz);
                    if (!row_ptrs || !scale_ptrs || (low_ptr && !low_ptrs) || !out_buf)
                    {
                        failed.store(true, std::memory_order_relaxed);
                        continue;
                    }

                    for (int r = 0; r < band_rows; ++r)
                    {
                        const int gr = row_begin + r;
                        const size_t roff = static_cast<size_t>(gr) * static_cast<size_t>(bpr);
                        const size_t poff = static_cast<size_t>(gr) * 2u * static_cast<size_t>(bpr);
                        row_ptrs[static_cast<size_t>(2 * r)] = primary_ptr + roff;
                        row_ptrs[static_cast<size_t>(2 * r + 1)] = residual_ptr + roff;
                        scale_ptrs[static_cast<size_t>(2 * r)] = dr_ptr + poff;
                        scale_ptrs[static_cast<size_t>(2 * r + 1)] = dr_ptr + poff + static_cast<size_t>(bpr);
                        if (low_ptr)
                        {
                            low_ptrs[static_cast<size_t>(2 * r)] = low_ptr + poff;
                            low_ptrs[static_cast<size_t>(2 * r + 1)] = low_ptr + poff + static_cast<size_t>(bpr);
                        }
                    }

                    auto *out_rows = reinterpret_cast<float (*)[codebook_panels_avx2::kPanelChunkCols]>(out_buf);
                    codebook_panels_avx2::runCodebookStripChunkPanelAVX2(
                        *packed_ptr, row_ptrs, pair_rows, out_rows, chunk, bpr,
                        /*k_tiles=*/1, /*bpt=*/bpr, low_ptr ? low_ptrs : nullptr, scale_ptrs, 0, valid);

                    const size_t ldc = static_cast<size_t>(n);
                    if (valid == 64)
                    {
                        const bool use_nt = (band_rows >= 16) &&
                            codebook_panels_avx2::shouldUseNTStoreAVX2(live, ldc, output + col_start);
                        for (int r = 0; r < band_rows; ++r)
                        {
                            float *dst = output + static_cast<size_t>(row_begin + r) * ldc + col_start;
                            const float *p0 = out_rows[2 * r];
                            const float *p1 = out_rows[2 * r + 1];
                            for (int s = 0; s < 8; ++s)
                            {
                                const __m256 sum = _mm256_add_ps(_mm256_load_ps(p0 + s * 8), _mm256_load_ps(p1 + s * 8));
                                if (use_nt) _mm256_stream_ps(dst + s * 8, sum);
                                else _mm256_storeu_ps(dst + s * 8, sum);
                            }
                        }
                        if (use_nt)
                            _mm_sfence();
                    }
                    else
                    {
                        for (int r = 0; r < band_rows; ++r)
                        {
                            float *dst = output + static_cast<size_t>(row_begin + r) * ldc + col_start;
                            const float *p0 = out_rows[2 * r];
                            const float *p1 = out_rows[2 * r + 1];
                            for (int col = 0; col < valid; col += 8)
                            {
                                storeNativeQuantisedLiveAVX2(
                                    dst, valid, col,
                                    _mm256_add_ps(_mm256_load_ps(p0 + col), _mm256_load_ps(p1 + col)));
                            }
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(run_work);
            if (failed.load(std::memory_order_relaxed))
            {
                throw std::invalid_argument(
                    "Two-term CPU Q8 activation is nonfinite or its native primary half scale overflows");
            }
            return true;
        }
    } // namespace
#endif

    void gemm_unsigned_int8_avx512_l1_strip_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_strip,
        int strip_rows,
        int k_blocks_stride,
        float *dst_base,
        size_t dst_row_stride_floats,
        int chunk,
        int kb_start,
        int kb_end,
        int cols) noexcept
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemm_unsigned_int8_avx512_l1_strip_chunk_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, A_q8_strip, strip_rows, k_blocks_stride, dst_base, dst_row_stride_floats, chunk, kb_start, kb_end, cols);
        else
            gemm_unsigned_int8_avx512_l1_strip_chunk_impl<CPUProjectionNumericalPolicy::BackendNative>(
                packed, A_q8_strip, strip_rows, k_blocks_stride, dst_base, dst_row_stride_floats, chunk, kb_start, kb_end, cols);
#else
        (void)packed; (void)A_q8_strip; (void)strip_rows; (void)k_blocks_stride;
        (void)dst_base; (void)dst_row_stride_floats; (void)chunk; (void)kb_start; (void)kb_end; (void)cols;
#endif
    }

    void gemm_6row_unsigned_int8_2z_sum_pairs(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *p0, const Q8_1Block *r0,
        const Q8_1Block *p1, const Q8_1Block *r1,
        const Q8_1Block *p2, const Q8_1Block *r2,
        float *out0, float *out1, float *out2,
        int chunk, int kb_start, int kb_end) noexcept
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemm_6row_unsigned_int8_2z_sum_pairs_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, p0, r0, p1, r1, p2, r2, out0, out1, out2, chunk, kb_start, kb_end);
        else
            gemm_6row_unsigned_int8_2z_sum_pairs_impl<CPUProjectionNumericalPolicy::BackendNative>(
                packed, p0, r0, p1, r1, p2, r2, out0, out1, out2, chunk, kb_start, kb_end);
#else
        (void)packed; (void)p0; (void)r0; (void)p1; (void)r1; (void)p2; (void)r2;
        (void)out0; (void)out1; (void)out2; (void)chunk; (void)kb_start; (void)kb_end;
#endif
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    namespace
    {
        template <CPUProjectionNumericalPolicy Policy>
        inline void gemm_6row_unsigned_int8_2z_direct_impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *a0_row, const Q8_1Block *a1_row, const Q8_1Block *a2_row,
            const Q8_1Block *a3_row, const Q8_1Block *a4_row, const Q8_1Block *a5_row,
            float *out0, float *out1, float *out2,
            float *out3, float *out4, float *out5,
            int chunk, int kb_start, int kb_end, int columns) noexcept
        {
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);

            for (int zbase = 0; zbase < 4; zbase += 2)
            {
                if (zbase * 16 >= columns)
                    break;
                __m512 fp0_0 = _mm512_setzero_ps(), fp0_1 = _mm512_setzero_ps();
                __m512 fp1_0 = _mm512_setzero_ps(), fp1_1 = _mm512_setzero_ps();
                __m512 fp2_0 = _mm512_setzero_ps(), fp2_1 = _mm512_setzero_ps();
                __m512 fp3_0 = _mm512_setzero_ps(), fp3_1 = _mm512_setzero_ps();
                __m512 fp4_0 = _mm512_setzero_ps(), fp4_1 = _mm512_setzero_ps();
                __m512 fp5_0 = _mm512_setzero_ps(), fp5_1 = _mm512_setzero_ps();

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const Q8_1Block &a0 = a0_row[kb], &a1 = a1_row[kb], &a2 = a2_row[kb];
                    const Q8_1Block &a3 = a3_row[kb], &a4 = a4_row[kb], &a5 = a5_row[kb];
                    const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;

                    __m512i i0_0 = _mm512_setzero_si512(), i0_1 = _mm512_setzero_si512();
                    __m512i i1_0 = _mm512_setzero_si512(), i1_1 = _mm512_setzero_si512();
                    __m512i i2_0 = _mm512_setzero_si512(), i2_1 = _mm512_setzero_si512();
                    __m512i i3_0 = _mm512_setzero_si512(), i3_1 = _mm512_setzero_si512();
                    __m512i i4_0 = _mm512_setzero_si512(), i4_1 = _mm512_setzero_si512();
                    __m512i i5_0 = _mm512_setzero_si512(), i5_1 = _mm512_setzero_si512();

                    const __m512i sign_bit = _mm512_set1_epi8(-128);
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w0, w1, w2, w3, w4, w5;
                        std::memcpy(&w0, a0.qs + g * 4, 4); std::memcpy(&w1, a1.qs + g * 4, 4);
                        std::memcpy(&w2, a2.qs + g * 4, 4); std::memcpy(&w3, a3.qs + g * 4, 4);
                        std::memcpy(&w4, a4.qs + g * 4, 4); std::memcpy(&w5, a5.qs + g * 4, 4);
                        const __m512i a0_bc = _mm512_set1_epi32(w0), a1_bc = _mm512_set1_epi32(w1);
                        const __m512i a2_bc = _mm512_set1_epi32(w2), a3_bc = _mm512_set1_epi32(w3);
                        const __m512i a4_bc = _mm512_set1_epi32(w4), a5_bc = _mm512_set1_epi32(w5);
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + static_cast<size_t>(zbase) * 64u;
                        const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
                        i0_0 = _mm512_dpbusd_epi32(i0_0, b0, a0_bc); i1_0 = _mm512_dpbusd_epi32(i1_0, b0, a1_bc);
                        i2_0 = _mm512_dpbusd_epi32(i2_0, b0, a2_bc); i3_0 = _mm512_dpbusd_epi32(i3_0, b0, a3_bc);
                        i4_0 = _mm512_dpbusd_epi32(i4_0, b0, a4_bc); i5_0 = _mm512_dpbusd_epi32(i5_0, b0, a5_bc);
                        const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
                        i0_1 = _mm512_dpbusd_epi32(i0_1, b1, a0_bc); i1_1 = _mm512_dpbusd_epi32(i1_1, b1, a1_bc);
                        i2_1 = _mm512_dpbusd_epi32(i2_1, b1, a2_bc); i3_1 = _mm512_dpbusd_epi32(i3_1, b1, a3_bc);
                        i4_1 = _mm512_dpbusd_epi32(i4_1, b1, a4_bc); i5_1 = _mm512_dpbusd_epi32(i5_1, b1, a5_bc);
                    }
                    const __m512i u0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                    const __m512i u1 = _mm512_set1_epi32(static_cast<int32_t>(a1.sum_qs) * 128);
                    const __m512i u2 = _mm512_set1_epi32(static_cast<int32_t>(a2.sum_qs) * 128);
                    const __m512i u3 = _mm512_set1_epi32(static_cast<int32_t>(a3.sum_qs) * 128);
                    const __m512i u4 = _mm512_set1_epi32(static_cast<int32_t>(a4.sum_qs) * 128);
                    const __m512i u5 = _mm512_set1_epi32(static_cast<int32_t>(a5.sum_qs) * 128);
                    const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + zbase * 16;
                    const __m512 sc0 = loadScales512(packed, sc_ptr);
                    const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d), d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                    const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d), d3 = nativeQuantisedFP16ScaleToFP32(a3.d);
                    const float d4 = nativeQuantisedFP16ScaleToFP32(a4.d), d5 = nativeQuantisedFP16ScaleToFP32(a5.d);

                    fp0_0 = accumulateSingleScaleBlockAVX512(fp0_0, _mm512_sub_epi32(i0_0, u0), sc0, d0, Policy);
                    fp0_1 = accumulateSingleScaleBlockAVX512(fp0_1, _mm512_sub_epi32(i0_1, u0), sc1, d0, Policy);
                    fp1_0 = accumulateSingleScaleBlockAVX512(fp1_0, _mm512_sub_epi32(i1_0, u1), sc0, d1, Policy);
                    fp1_1 = accumulateSingleScaleBlockAVX512(fp1_1, _mm512_sub_epi32(i1_1, u1), sc1, d1, Policy);
                    fp2_0 = accumulateSingleScaleBlockAVX512(fp2_0, _mm512_sub_epi32(i2_0, u2), sc0, d2, Policy);
                    fp2_1 = accumulateSingleScaleBlockAVX512(fp2_1, _mm512_sub_epi32(i2_1, u2), sc1, d2, Policy);
                    fp3_0 = accumulateSingleScaleBlockAVX512(fp3_0, _mm512_sub_epi32(i3_0, u3), sc0, d3, Policy);
                    fp3_1 = accumulateSingleScaleBlockAVX512(fp3_1, _mm512_sub_epi32(i3_1, u3), sc1, d3, Policy);
                    fp4_0 = accumulateSingleScaleBlockAVX512(fp4_0, _mm512_sub_epi32(i4_0, u4), sc0, d4, Policy);
                    fp4_1 = accumulateSingleScaleBlockAVX512(fp4_1, _mm512_sub_epi32(i4_1, u4), sc1, d4, Policy);
                    fp5_0 = accumulateSingleScaleBlockAVX512(fp5_0, _mm512_sub_epi32(i5_0, u5), sc0, d5, Policy);
                    fp5_1 = accumulateSingleScaleBlockAVX512(fp5_1, _mm512_sub_epi32(i5_1, u5), sc1, d5, Policy);
                }
                const int col0 = zbase * 16;
                const int col1 = (zbase + 1) * 16;
                _mm512_storeu_ps(out0 + col0, fp0_0); _mm512_storeu_ps(out0 + col1, fp0_1);
                _mm512_storeu_ps(out1 + col0, fp1_0); _mm512_storeu_ps(out1 + col1, fp1_1);
                _mm512_storeu_ps(out2 + col0, fp2_0); _mm512_storeu_ps(out2 + col1, fp2_1);
                _mm512_storeu_ps(out3 + col0, fp3_0); _mm512_storeu_ps(out3 + col1, fp3_1);
                _mm512_storeu_ps(out4 + col0, fp4_0); _mm512_storeu_ps(out4 + col1, fp4_1);
                _mm512_storeu_ps(out5 + col0, fp5_0); _mm512_storeu_ps(out5 + col1, fp5_1);
            }
        }
    } // namespace
#endif

    void gemm_6row_unsigned_int8_2z_direct(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *r0, const Q8_1Block *r1, const Q8_1Block *r2,
        const Q8_1Block *r3, const Q8_1Block *r4, const Q8_1Block *r5,
        float *out0, float *out1, float *out2,
        float *out3, float *out4, float *out5,
        int chunk, int kb_start, int kb_end, int columns) noexcept
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemm_6row_unsigned_int8_2z_direct_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, r0, r1, r2, r3, r4, r5, out0, out1, out2, out3, out4, out5, chunk, kb_start, kb_end, columns);
        else
            gemm_6row_unsigned_int8_2z_direct_impl<CPUProjectionNumericalPolicy::BackendNative>(
                packed, r0, r1, r2, r3, r4, r5, out0, out1, out2, out3, out4, out5, chunk, kb_start, kb_end, columns);
#else
        (void)packed; (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)r5;
        (void)out0; (void)out1; (void)out2; (void)out3; (void)out4; (void)out5;
        (void)chunk; (void)kb_start; (void)kb_end; (void)columns;
#endif
    }

    bool CPUNativeQuantisedGemmKernel::multiply_lm_head_verifier_rows_cpu(
        const TensorBase *input,
        TensorBase *output,
        int physical_m,
        int live_rows,
        int n,
        int k,
        const TensorBase *bias,
        int serial_partition_n,
        DeviceWorkspaceManager *workspace) const
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (activeISALevel() >= ISALevel::AVX512)
        {
        if (!input || !output || live_rows < 2 || physical_m < live_rows ||
            n != packed_.N || k != packed_.K ||
            input->native_type() != TensorType::FP32 ||
            output->native_type() != TensorType::FP32)
            return false;
        const int workers = nativeQuantisedInvocationWorkerCount();
        const int policy_n = serial_partition_n > 0 ? serial_partition_n : n;
        const auto cfg = serialTileConfigForPackedMatrix(packed_, policy_n, k, workers);
        if (nativeQuantisedUsesKPartitions(cfg.k_tiles))
            return false;

        requireAdmittedNativeQuantisedWeights(packed_);
        const float *input_fp32 = static_cast<const float *>(input->raw_data());
        float *output_fp32 = static_cast<float *>(output->raw_mutable_data());
        if (!input_fp32 || !output_fp32)
            return false;
        const float *bias_fp32 = bias ? static_cast<const float *>(bias->raw_data()) : nullptr;

        const int K_blocks = packed_.blocks_per_row;
        auto shared_q8 = q8Workspace(workspace, physical_m, k);
        quantize_activations_to_q8_1(
            input_fp32, shared_q8.data(), live_rows, k, K_blocks, numerical_policy_);

        const Q8_1Block *const q8_all = shared_q8.data();
        const int n_chunks = (n + 63) / 64;
        const bool is_q6k = packed_.encoding == CPUNativeQuantisedEncoding::Q6KNativeDualScale;
        const bool is_q8_direct =
            packed_.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
            !packed_.is_superblock && !packed_.is_asymmetric &&
            packed_.usesSignedInt8SingleScale();

#if LLAMINAR_COMPILED_WITH_AMX
        if (codebook_panels_amx::canUseCodebookPanelAMX(packed_, activeISALevel()) &&
            live_rows >= codebook_panels_amx::codebookPanelMinRowsAMX(packed_))
        {
            const bool needs_low = codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(packed_);
            const bool use_nt = codebook_panels_amx::shouldUseNTStoreAMX(
                live_rows, static_cast<size_t>(n), output_fp32);
            const CPUNativeQuantisedPackedWeights *const packed_ptr = &packed_;
            const bool already_in_parallel = omp_in_parallel() != 0;
            const int lm_tiles = (live_rows + 15) >> 4;
            const size_t lm_nblk = static_cast<size_t>(lm_tiles) * static_cast<size_t>(K_blocks);
            thread_local PersistentAlignedScratch<int8_t> lm_amx_a;
            thread_local PersistentAlignedScratch<float> lm_amx_sa;
            thread_local PersistentAlignedScratch<float> lm_amx_sf;
            thread_local PersistentAlignedScratch<float> lm_amx_ssa;
            thread_local PersistentAlignedScratch<int32_t> lm_amx_s0;
            thread_local PersistentAlignedScratch<int32_t> lm_amx_s1;
            int8_t *const a_ptr = lm_amx_a.ensure(lm_nblk * 512u);
            float *const sa_ptr = lm_amx_sa.ensure(lm_nblk * 16u);
            float *const sf_ptr = lm_amx_sf.ensure(lm_nblk * 16u);
            float *const ssa_ptr = lm_amx_ssa.ensure(lm_nblk * 16u);
            int32_t *const s0_ptr = needs_low ? lm_amx_s0.ensure(lm_nblk * 16u) : nullptr;
            int32_t *const s1_ptr = needs_low ? lm_amx_s1.ensure(lm_nblk * 16u) : nullptr;
            const codebook_panels_amx::PrepackedAMXInputView lm_prepacked{
                a_ptr, sa_ptr, sf_ptr, ssa_ptr, s0_ptr, s1_ptr, live_rows, K_blocks, 0
            };
            auto pack_tile = [&](int t)
            {
                const int r0 = t * 16;
                const int tr = std::min(16, live_rows - r0);
                const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(K_blocks);
                const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(K_blocks);
                codebook_panels_amx::packAMXContiguousTile(
                    q8_all + src_off, nullptr, nullptr, tr, K_blocks, static_cast<size_t>(K_blocks),
                    a_ptr + dst_blk * 512u, sa_ptr + dst_blk * 16u,
                    sf_ptr + dst_blk * 16u, ssa_ptr + dst_blk * 16u,
                    s0_ptr ? (s0_ptr + dst_blk * 16u) : nullptr,
                    s1_ptr ? (s1_ptr + dst_blk * 16u) : nullptr);
            };
            auto work = [&]()
            {
                codebook_panels_amx::AMXWorkerRegionGuard amx_worker_guard;
                if (a_ptr)
                {
                    if (already_in_parallel)
                    {
                        for (int t = 0; t < lm_tiles; ++t)
                            pack_tile(t);
                    }
                    else
                    {
#pragma omp for schedule(static)
                        for (int t = 0; t < lm_tiles; ++t)
                            pack_tile(t);
                    }
                }
#pragma omp for schedule(static)
                for (int chunk = 0; chunk < n_chunks; ++chunk)
                {
                    const int col_start = chunk * 64;
                    const int cols = std::min(64, n - col_start);
                    const float *const bias_chunk = bias_fp32 ? (bias_fp32 + col_start) : nullptr;
                    codebook_panels_amx::runCodebookContiguousBandPanelAMX(
                        *packed_ptr, q8_all, nullptr, nullptr, live_rows, K_blocks,
                        output_fp32, static_cast<size_t>(n), bias_chunk,
                        chunk, /*k_tiles=*/1, /*bpt=*/K_blocks, cols,
                        use_nt && cols == 64, a_ptr ? &lm_prepacked : nullptr);
                }
                if (use_nt)
                    _mm_sfence();
            };
            OMP_WORKSHARE_REGION(work);
            return true;
        }
#endif
        if (codebook_panels::supportsCodebookPanelAVX512(packed_) &&
            live_rows >= codebook_panels::codebookPanelMinPrefillRowsAVX512(packed_))
        {
            const bool needs_low = codebook_panels::codebookPanelNeedsLowHalfSumAVX512(packed_);
            const bool needs_q5 = codebook_panels::codebookPanelNeedsQ5SumAVX512(packed_);
            const bool needs_qs = codebook_panels::codebookPanelNeedsQuarterSumAVX512(packed_);
            const bool use_nt = avx512_cache_plan::shouldUseNTStoreAVX512(
                live_rows, static_cast<size_t>(n), output_fp32);
            const int row_bands = choosePrefillFullChunkRowBands(
                live_rows, n_chunks, workers, /*any_panel=*/true, /*any_amx=*/false, K_blocks);
            const bool already_in_parallel = omp_in_parallel() != 0;
            const size_t total_blks = static_cast<size_t>(live_rows) * static_cast<size_t>(K_blocks);
            thread_local PersistentAlignedScratch<float> lm_avx512_dr;
            thread_local PersistentAlignedScratch<int16_t> lm_avx512_low;
            thread_local PersistentAlignedScratch<int16_t> lm_avx512_q5;
            thread_local PersistentAlignedScratch<std::array<int16_t, 4>> lm_avx512_qsums;
            float *const dr_ptr = lm_avx512_dr.ensure(total_blks);
            int16_t *const low_ptr = needs_low ? lm_avx512_low.ensure(total_blks) : nullptr;
            int16_t *const q5_ptr = needs_q5 ? lm_avx512_q5.ensure(total_blks) : nullptr;
            std::array<int16_t, 4> *const qsums_ptr = needs_qs ? lm_avx512_qsums.ensure(total_blks) : nullptr;
            const CPUNativeQuantisedPackedWeights *const packed_ptr = &packed_;
            const int total_tasks = n_chunks * row_bands;
            const int base_band = live_rows / row_bands;
            const int rem_band = live_rows % row_bands;
            auto fill_aux_row = [&](int row)
            {
                const size_t off = static_cast<size_t>(row) * static_cast<size_t>(K_blocks);
                const Q8_1Block *const src_row = q8_all + off;
                float *const dr_row = dr_ptr ? (dr_ptr + off) : nullptr;
                int16_t *const low_row = low_ptr ? (low_ptr + off) : nullptr;
                int16_t *const q5_row = q5_ptr ? (q5_ptr + off) : nullptr;
                std::array<int16_t, 4> *const qsums_row = qsums_ptr ? (qsums_ptr + off) : nullptr;
                for (int kb = 0; kb < K_blocks; ++kb)
                {
                    if (dr_row)
                        dr_row[kb] = nativeQuantisedFP16ScaleToFP32(src_row[kb].d);
                    if (low_row)
                        low_row[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(src_row[kb]));
                    if (q5_row)
                        q5_row[kb] = static_cast<int16_t>(q5::sumQ8(src_row[kb].qs));
                    if (qsums_row)
                    {
                        const auto qs = activationQuarterSums(src_row[kb].qs);
                        qsums_row[kb] = {
                            static_cast<int16_t>(qs[0]), static_cast<int16_t>(qs[1]),
                            static_cast<int16_t>(qs[2]), static_cast<int16_t>(qs[3])
                        };
                    }
                }
            };
            auto work = [&]()
            {
                if (dr_ptr || low_ptr || q5_ptr || qsums_ptr)
                {
                    if (already_in_parallel)
                    {
                        for (int row = 0; row < live_rows; ++row)
                            fill_aux_row(row);
                    }
                    else
                    {
#pragma omp for schedule(static)
                        for (int row = 0; row < live_rows; ++row)
                            fill_aux_row(row);
                    }
                }
#pragma omp for schedule(dynamic, 1)
                for (int task = 0; task < total_tasks; ++task)
                {
                    const int chunk = task / row_bands;
                    const int band = task % row_bands;
                    const int row_begin = band * base_band + std::min(band, rem_band);
                    const int band_rows = base_band + (band < rem_band ? 1 : 0);
                    if (band_rows <= 0)
                        continue;
                    const int col_start = chunk * 64;
                    const int cols = std::min(64, n - col_start);
                    if (cols <= 0)
                        continue;
                    const size_t blk_off = static_cast<size_t>(row_begin) * static_cast<size_t>(K_blocks);
                    const float *const bias_chunk = bias_fp32 ? (bias_fp32 + col_start) : nullptr;
                    codebook_panels::runCodebookContiguousBandPanelAVX512(
                        *packed_ptr, q8_all + blk_off,
                        low_ptr ? (low_ptr + blk_off) : nullptr,
                        dr_ptr ? (dr_ptr + blk_off) : nullptr,
                        band_rows, K_blocks,
                        output_fp32 + static_cast<size_t>(row_begin) * static_cast<size_t>(n),
                        static_cast<size_t>(n), bias_chunk,
                        chunk, /*k_tiles=*/1, /*bpt=*/K_blocks, cols,
                        use_nt && cols == 64,
                        q5_ptr ? (q5_ptr + blk_off) : nullptr,
                        qsums_ptr ? (qsums_ptr + blk_off) : nullptr);
                }
                if (use_nt)
                    _mm_sfence();
            };
            OMP_WORKSHARE_REGION(work);
            return true;
        }

        if (is_q6k)
        {
            const int row_tiles = (live_rows + 7) / 8;
            const int total_tasks = row_tiles * n_chunks;
            auto work = [&]()
            {
#pragma omp for schedule(static)
                for (int task = 0; task < total_tasks; ++task)
                {
                    const int chunk = task / row_tiles;
                    const int r0 = (task % row_tiles) * 8;
                    const int rows = std::min(8, live_rows - r0);
                    const int n_start = chunk * 64;
                    const int n_cols = std::min(64, n - n_start);
                    alignas(64) float tail[8][64];
                    const Q8_1Block *act[8] = {};
                    float *dst[8] = {};
                    for (int r = 0; r < rows; ++r)
                    {
                        act[r] = q8_all + static_cast<size_t>(r0 + r) * K_blocks;
                        dst[r] = (n_cols == 64)
                            ? (output_fp32 + static_cast<size_t>(r0 + r) * n + n_start)
                            : tail[r];
                    }
                    auto run_q6 = [&]<std::size_t R>() {
                        std::array<const Q8_1Block *, R> a_arr{};
                        std::array<float *, R> d_arr{};
                        for (std::size_t i = 0; i < R; ++i) { a_arr[i] = act[i]; d_arr[i] = dst[i]; }
                        gemmQ6KNativeMultiStripAVX512Chunk<R>(packed_, a_arr, d_arr, chunk, 0, K_blocks, false);
                    };
                    switch (rows)
                    {
                    case 8: run_q6.template operator()<8>(); break;
                    case 7: run_q6.template operator()<7>(); break;
                    case 6: run_q6.template operator()<6>(); break;
                    case 5: run_q6.template operator()<5>(); break;
                    case 4: run_q6.template operator()<4>(); break;
                    case 3: run_q6.template operator()<3>(); break;
                    case 2: gemmQ6KNativeTwoRowsAVX512Chunk(packed_, act[0], act[1], dst[0], dst[1], chunk, 0, K_blocks, false); break;
                    default: gemv_native_quantised_avx512_chunk_non_nibble(packed_, act[0], dst[0], chunk, 0, K_blocks); break;
                    }
                    if (n_cols < 64)
                    {
                        for (int r = 0; r < rows; ++r)
                            std::memcpy(output_fp32 + static_cast<size_t>(r0 + r) * n + n_start,
                                        tail[r], static_cast<size_t>(n_cols) * sizeof(float));
                    }
                }
            };
            OMP_WORKSHARE_REGION(work);
        }
        else if (is_q8_direct)
        {
            const int row_tiles = (live_rows + 5) / 6;
            const int total_tasks = row_tiles * n_chunks;
            auto work = [&]()
            {
#pragma omp for schedule(static)
                for (int task = 0; task < total_tasks; ++task)
                {
                    const int chunk = task / row_tiles;
                    const int r0 = (task % row_tiles) * 6;
                    const int rows = std::min(6, live_rows - r0);
                    const int n_start = chunk * 64;
                    const int n_cols = std::min(64, n - n_start);
                    alignas(64) float tail[6][64];
                    const Q8_1Block *act[6] = {};
                    float *dst[6] = {};
                    for (int r = 0; r < rows; ++r)
                    {
                        act[r] = q8_all + static_cast<size_t>(r0 + r) * K_blocks;
                        dst[r] = (n_cols == 64)
                            ? (output_fp32 + static_cast<size_t>(r0 + r) * n + n_start)
                            : tail[r];
                    }
                    if (rows == 6)
                        gemm_6row_unsigned_int8_2z_direct(
                            packed_, act[0], act[1], act[2], act[3], act[4], act[5],
                            dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], chunk, 0, K_blocks, n_cols);
                    else if (rows == 5)
                    {
                        alignas(64) float dummy5[64];
                        gemm_6row_unsigned_int8_2z_direct(
                            packed_, act[0], act[1], act[2], act[3], act[4], act[0],
                            dst[0], dst[1], dst[2], dst[3], dst[4], dummy5, chunk, 0, K_blocks, n_cols);
                    }
                    else if (rows == 4)
                        gemm_4row_non_nibble_2z_chunk(
                            packed_, act[0], act[1], act[2], act[3],
                            dst[0], dst[1], dst[2], dst[3], chunk, 0, K_blocks, false, n_cols);
                    else if (rows == 3)
                        gemm_3row_non_nibble_2z_chunk(
                            packed_, act[0], act[1], act[2], dst[0], dst[1], dst[2], chunk, 0, K_blocks, false);
                    else if (rows == 2)
                        gemm_2row_non_nibble_chunk(
                            packed_, act[0], act[1], dst[0], dst[1], chunk, 0, K_blocks, false);
                    else
                        gemv_native_quantised_avx512_chunk_non_nibble(
                            packed_, act[0], dst[0], chunk, 0, K_blocks);
                    if (n_cols < 64)
                    {
                        for (int r = 0; r < rows; ++r)
                            std::memcpy(output_fp32 + static_cast<size_t>(r0 + r) * n + n_start,
                                        tail[r], static_cast<size_t>(n_cols) * sizeof(float));
                    }
                }
            };
            OMP_WORKSHARE_REGION(work);
        }
        else
        {
            gemm_native_quantised_preq_decode_equivalent_rows(
                packed_, q8_all, output_fp32,
                partialWorkspace(workspace, physical_m), live_rows, n,
                ISAPath::AUTO, VerifierRowsPolicy::WideRows, /*publish_verifier_route=*/false);
        }

        if (bias_fp32)
            apply_bias_epilogue(output_fp32, bias_fp32, live_rows, n, n);
        return true;
        }
#endif
#if defined(__AVX2__)
        if (activeISALevel() == ISALevel::AVX2 &&
            input && output && live_rows >= 2 && physical_m >= live_rows &&
            n == packed_.N && k == packed_.K &&
            input->native_type() == TensorType::FP32 &&
            output->native_type() == TensorType::FP32 &&
            codebook_panels_avx2::supportsCodebookPanelAVX2(packed_))
        {
            const int workers = nativeQuantisedInvocationWorkerCount();
            const int policy_n = serial_partition_n > 0 ? serial_partition_n : n;
            const auto cfg = serialTileConfigForPackedMatrix(packed_, policy_n, k, workers);
            if (!nativeQuantisedUsesKPartitions(cfg.k_tiles))
            {
                requireAdmittedNativeQuantisedWeights(packed_);
                const float *input_fp32 = static_cast<const float *>(input->raw_data());
                float *output_fp32 = static_cast<float *>(output->raw_mutable_data());
                if (!input_fp32 || !output_fp32)
                    return false;
                const float *bias_fp32 = bias ? static_cast<const float *>(bias->raw_data()) : nullptr;
                const int K_blocks = packed_.blocks_per_row;
                auto shared_q8 = q8Workspace(workspace, physical_m, k);
                const bool needs_low = codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(packed_);
                Q8_1Block *const q8_all = shared_q8.data();
                const int n_chunks = (n + 63) / 64;
                const CPUNativeQuantisedPackedWeights *const packed_ptr = &packed_;
                const CPUProjectionNumericalPolicy policy = numerical_policy_;
                auto work = [&]()
                {
#pragma omp for schedule(static)
                    for (int row = 0; row < live_rows; ++row)
                    {
                        const float *const src_row = input_fp32 + static_cast<size_t>(row) * static_cast<size_t>(k);
                        const size_t boff = static_cast<size_t>(row) * static_cast<size_t>(K_blocks);
                        Q8_1Block *const dst_row = q8_all + boff;
                        for (int kb = 0; kb < K_blocks; ++kb)
                            quantizeActivationBlock(src_row + kb * 32, dst_row[kb], std::min(32, k - kb * 32), policy);
                    }
                    // Thread-private persistent aligned aux arrays computed after the q8_all
                    // barrier so this path is 100% race-free both standalone and inside a
                    // retained OMP team.
                    thread_local PersistentAlignedScratchAVX2<float> lm_dr_storage;
                    thread_local PersistentAlignedScratchAVX2<int16_t> lm_low_storage;
                    const size_t total_blk = static_cast<size_t>(live_rows) * static_cast<size_t>(K_blocks);
                    const float *dr_ptr = nullptr;
                    const int16_t *low_ptr = nullptr;
                    bool use_panel = (live_rows >= 3);
                    if (use_panel)
                    {
                        float *const dr_buf = lm_dr_storage.ensure(total_blk);
                        int16_t *const low_buf = needs_low ? lm_low_storage.ensure(total_blk) : nullptr;
                        if (dr_buf && (!needs_low || low_buf))
                        {
                            for (size_t i = 0; i < total_blk; ++i)
                            {
                                dr_buf[i] = nativeQuantisedFP16ScaleToFP32(q8_all[i].d);
                                if (needs_low)
                                    low_buf[i] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(q8_all[i]));
                            }
                            dr_ptr = dr_buf;
                            low_ptr = low_buf;
                        }
                        else
                        {
                            use_panel = false;
                        }
                    }
#pragma omp for schedule(static)
                    for (int chunk = 0; chunk < n_chunks; ++chunk)
                    {
                        const int col_start = chunk * 64;
                        const int cols = std::min(64, n - col_start);
                        const float *const bias_chunk = bias_fp32 ? (bias_fp32 + col_start) : nullptr;
                        if (use_panel)
                        {
                            codebook_panels_avx2::runCodebookContiguousBandPanelAVX2(
                                *packed_ptr, q8_all, low_ptr, dr_ptr, live_rows, K_blocks,
                                output_fp32, static_cast<size_t>(n), bias_chunk,
                                chunk, /*k_tiles=*/1, /*bpt=*/K_blocks, cols);
                        }
                        else
                        {
                            alignas(32) float out_buf[2][64];
                            for (int r0 = 0; r0 < live_rows; r0 += 2)
                            {
                                const int batch = std::min(2, live_rows - r0);
                                const Q8_1Block *ptrs[2] = {
                                    q8_all + static_cast<size_t>(r0) * static_cast<size_t>(K_blocks),
                                    (batch > 1)
                                        ? (q8_all + static_cast<size_t>(r0 + 1) * static_cast<size_t>(K_blocks))
                                        : (q8_all + static_cast<size_t>(r0) * static_cast<size_t>(K_blocks)),
                                };
                                CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                                    *packed_ptr, ptrs, batch, out_buf, chunk, cols, 1, K_blocks, ISALevel::AVX2);
                                for (int r = 0; r < batch; ++r)
                                {
                                    float *dst = output_fp32 + static_cast<size_t>(r0 + r) * static_cast<size_t>(n) + col_start;
                                    if (bias_chunk)
                                    {
                                        for (int c = 0; c < cols; ++c)
                                            dst[c] = out_buf[r][c] + bias_chunk[c];
                                    }
                                    else
                                    {
                                        std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                                    }
                                }
                            }
                        }
                    }
                };
                OMP_WORKSHARE_REGION(work);
                return true;
            }
        }
#endif
        (void)input; (void)output; (void)physical_m; (void)live_rows;
        (void)n; (void)k; (void)bias; (void)serial_partition_n; (void)workspace;
        return false;
    }

    std::unique_ptr<CPUNativeQuantisedGemmKernel>
    CPUNativeQuantisedGemmKernel::createPreallocatedSlot(
        const NativeQuantisedFormatInfo &fmt,
        int n,
        int k,
        CPUWeightStoragePlacement placement,
        CPUProjectionNumericalPolicy numerical_policy)
    {
        CPUNativeQuantisedPackedWeights packed;
        initializeNativeWindowOutput(fmt, n, k, placement, packed);
        packed.numerical_policy = numerical_policy;
        {
            auto bytes = packed.native_interleaved.beginRewrite();
            std::memset(bytes.data(), 0, bytes.size());
            packed.normalizePaddingMetadata();
            packed.sealPublication();
        }
        return std::make_unique<CPUNativeQuantisedGemmKernel>(
            std::move(packed), numerical_policy);
    }

    void CPUNativeQuantisedGemmKernel::repackInPlaceFromRawNative(
        TensorType original_type,
        int n,
        int k,
        std::span<const std::byte> raw_native_bytes,
        std::span<std::byte> repack_scratch,
        bool allow_omp)
    {
        const NativeQuantisedFormatInfo *fmt =
            native_quantised_formats::forQuantType(tensorTypeName(original_type));
        if (!fmt)
        {
            throw std::invalid_argument(
                "repackInPlaceFromRawNative: unsupported native quantised type");
        }
        if (n <= 0 || k <= 0 || packed_.N != n || packed_.K != k ||
            packed_.codebook_id != fmt->codebook_id ||
            packed_.is_superblock != fmt->is_superblock ||
            packed_.is_asymmetric != fmt->is_asymmetric ||
            packed_.encoding != preparedEncodingForSource(*fmt))
        {
            throw std::invalid_argument(
                "repackInPlaceFromRawNative: slot geometry or format mismatch");
        }
        const size_t group_elems = nativeQuantisedSourceBlockElements(*fmt);
        const size_t group_bytes = native_block_bytes_for_format(fmt->codebook_id, fmt->is_superblock);
        if (group_elems == 0 || group_bytes == 0 || (static_cast<size_t>(k) % group_elems) != 0)
        {
            throw std::invalid_argument(
                "repackInPlaceFromRawNative: K is not aligned to source quant group width");
        }
        const size_t row_bytes = (static_cast<size_t>(k) / group_elems) * group_bytes;
        const size_t expected_raw_bytes = static_cast<size_t>(n) * row_bytes;
        if (raw_native_bytes.size() != expected_raw_bytes)
        {
            throw std::invalid_argument(
                "repackInPlaceFromRawNative: raw byte span length does not match matrix geometry");
        }
        const size_t groups_per_row = static_cast<size_t>(k) / group_elems;
        const auto scratch_layout = NativePackGroupScratch::checked(*fmt);
        const size_t per_row_scratch = groups_per_row * scratch_layout.bytes;
        if (per_row_scratch == 0 || repack_scratch.size() < per_row_scratch)
        {
            throw std::invalid_argument(
                "repackInPlaceFromRawNative: caller scratch buffer is undersized");
        }

        bool used_fast_path = false;
        {
            auto interleaved = packed_.native_interleaved.beginRewrite();
            used_fast_path = tryFastRepackInPlaceFromRawNative(
                original_type, n, k, raw_native_bytes, packed_, interleaved, allow_omp);
        }
        if (!used_fast_path)
        {
            const int max_chunk_rows = static_cast<int>(
                std::min<size_t>(64u, repack_scratch.size() / per_row_scratch));
            const int blocks_per_row = k / 32;

            // Repack in 64-row chunks (aligned to N_chunks) directly into our preallocated
            // PMA-leased native_interleaved buffer with zero heap allocations.
            for (int row = 0; row < n; row += max_chunk_rows)
            {
                const int chunk_rows = std::min(max_chunk_rows, n - row);
                const auto window_bytes = raw_native_bytes.subspan(
                    static_cast<size_t>(row) * row_bytes,
                    static_cast<size_t>(chunk_rows) * row_bytes);
                TensorFactory::visitNativeWeightWindow(
                    original_type,
                    static_cast<size_t>(chunk_rows),
                    static_cast<size_t>(k),
                    window_bytes,
                    [&](const TensorBase &source)
                    {
                        const auto *codec = dynamic_cast<const IINT8Unpackable *>(&source);
                        if (!codec)
                            throw std::logic_error("repackInPlaceFromRawNative: source window missing codec");
                        appendNativeWeightGroups(
                            *codec,
                            *fmt,
                            k,
                            /*source_row=*/0,
                            /*source_kb=*/0,
                            chunk_rows,
                            blocks_per_row,
                            /*destination_row=*/row,
                            /*destination_kb=*/0,
                            repack_scratch,
                            packed_,
                            allow_omp);
                    });
            }
        }
        packed_.normalizePaddingMetadata();
        packed_.sealPublication();
        valid_ = true;
    }

    void CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(
        const float *input_fp32,
        Q8_1Block *q8_out,
        int m,
        int k,
        CPUProjectionNumericalPolicy act_policy)
    {
        if (!input_fp32 || !q8_out || m <= 0 || k <= 0)
            return;
        const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        quantize_activations_to_q8_1(input_fp32, q8_out, m, k, k_blocks, act_policy);
    }

    namespace
    {
        template <typename T>
        T *ensureTeamSharedScratch(PersistentAlignedScratch<T> &storage, std::size_t needed) noexcept
        {
            T *ptr = nullptr;
            if (::llaminar::v2::inLexicalWorkshare())
            {
#pragma omp single copyprivate(ptr)
                {
                    ptr = storage.ensure(needed);
                }
            }
            else
            {
                ptr = storage.ensure(needed);
            }
            return ptr;
        }
    } // namespace

    bool CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
        const Q8_1Block *q8_input,
        int m,
        int k,
        const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
        float *const *outputs,
        int num_projections,
        bool verifier_serial_mode,
        std::span<float> partial_scratch)
    {
        if (!q8_input || !packed_ptrs || !outputs || m <= 0 || k <= 0 || num_projections <= 0)
            return false;
        const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
        constexpr int kSliceMax = 32;

        thread_local PersistentAlignedScratch<float> fallback_partials;
        auto ensurePartials = [&](std::size_t needed) -> std::span<float> {
            if (needed <= partial_scratch.size())
                return partial_scratch;
            float *buf = ensureTeamSharedScratch(fallback_partials, needed);
            return buf ? std::span<float>(buf, needed) : std::span<float>{};
        };

        if (m == 1)
        {
            if (num_projections == 1)
            {
                const auto *p = packed_ptrs[0];
                if (!p || !outputs[0] || p->K != k || p->blocks_per_row != k_blocks)
                    return false;
                const auto cfg = serialTileConfigForPackedMatrix(*p, p->N, p->K, workers);
                const std::size_t needed = nativeQuantisedUsesKPartitions(cfg.k_tiles)
                    ? (static_cast<std::size_t>(cfg.k_tiles) * static_cast<std::size_t>(p->N))
                    : 0u;
                gemv_native_quantised_preq(*p, q8_input, outputs[0], ensurePartials(needed));
                return true;
            }
            for (int base = 0; base < num_projections; base += kSliceMax)
            {
                const int cnt = std::min(kSliceMax, num_projections - base);
                std::array<FusedGemvDesc, kSliceMax> descs{};
                std::array<FusedVerifierRowsDesc, kSliceMax> plan_descs{};
                for (int i = 0; i < cnt; ++i)
                {
                    const auto *p = packed_ptrs[base + i];
                    if (!p || !outputs[base + i] || p->K != k || p->blocks_per_row != k_blocks)
                        return false;
                    descs[static_cast<std::size_t>(i)] = FusedGemvDesc{
                        .packed = p, .output = outputs[base + i], .bias = nullptr, .N = p->N, .policy_n = 0};
                    plan_descs[static_cast<std::size_t>(i)] = FusedVerifierRowsDesc{
                        .packed = p, .output = outputs[base + i], .bias = nullptr, .N = p->N, .ldc = p->N};
                }
                const auto plan = planNativeQuantisedFusedRows(
                    std::span<const FusedVerifierRowsDesc>(plan_descs.data(), static_cast<std::size_t>(cnt)),
                    1, workers);
                gemv_native_quantised_fused_preq(
                    q8_input, descs.data(), ensurePartials(plan.sharedPartialFloats()), cnt);
            }
            return true;
        }

        if (verifier_serial_mode)
        {
            for (int base = 0; base < num_projections; base += kSliceMax)
            {
                const int cnt = std::min(kSliceMax, num_projections - base);
                std::array<FusedVerifierRowsDesc, kSliceMax> descs{};
                for (int i = 0; i < cnt; ++i)
                {
                    const auto *p = packed_ptrs[base + i];
                    if (!p || !outputs[base + i] || p->K != k || p->blocks_per_row != k_blocks)
                        return false;
                    descs[static_cast<std::size_t>(i)] = FusedVerifierRowsDesc{
                        .packed = p, .output = outputs[base + i], .bias = nullptr, .N = p->N, .ldc = p->N};
                }
                const auto plan = planNativeQuantisedFusedRows(
                    std::span<const FusedVerifierRowsDesc>(descs.data(), static_cast<std::size_t>(cnt)),
                    m, workers);
                if (!gemm_native_quantised_fused_verifier_rows_preq(
                        q8_input, descs.data(), ensurePartials(plan.sharedPartialFloats()),
                        cnt, m, k_blocks, ISAPath::AUTO))
                {
                    return false;
                }
            }
            return true;
        }

        for (int i = 0; i < num_projections; ++i)
        {
            const auto *p = packed_ptrs[i];
            if (!p || !outputs[i] || p->K != k || p->blocks_per_row != k_blocks)
                return false;
            const auto cfg = serialTileConfigForPackedMatrix(*p, p->N, p->K, workers);
            const std::size_t k_part_need = nativeQuantisedUsesKPartitions(cfg.k_tiles)
                ? (static_cast<std::size_t>(m) * static_cast<std::size_t>(cfg.k_tiles) * static_cast<std::size_t>(p->N))
                : 0u;
            const std::size_t panel_need = static_cast<std::size_t>(workers) * 65536u;
            gemm_native_quantised_preq(*p, q8_input, outputs[i],
                ensurePartials(std::max(k_part_need, panel_need)), m, p->N);
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
        const Q8_1Block *const *q8_inputs,
        int k,
        const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
        float *const *outputs,
        int num_projections,
        std::span<float> partial_scratch)
    {
        if (!q8_inputs || !packed_ptrs || !outputs || k <= 0 || num_projections <= 0)
            return false;
        const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
        constexpr int kSliceMax = 32;

        thread_local PersistentAlignedScratch<float> fallback_partials;
        auto ensurePartials = [&](std::size_t needed) -> std::span<float> {
            if (needed <= partial_scratch.size())
                return partial_scratch;
            float *buf = ensureTeamSharedScratch(fallback_partials, needed);
            return buf ? std::span<float>(buf, needed) : std::span<float>{};
        };

        if (num_projections == 1)
        {
            const auto *p = packed_ptrs[0];
            if (!p || !q8_inputs[0] || !outputs[0] || p->K != k || p->blocks_per_row != k_blocks)
                return false;
            const auto cfg = serialTileConfigForPackedMatrix(*p, p->N, p->K, workers);
            const std::size_t needed = nativeQuantisedUsesKPartitions(cfg.k_tiles)
                ? (static_cast<std::size_t>(cfg.k_tiles) * static_cast<std::size_t>(p->N))
                : 0u;
            gemv_native_quantised_preq(*p, q8_inputs[0], outputs[0], ensurePartials(needed));
            return true;
        }

        for (int base = 0; base < num_projections; base += kSliceMax)
        {
            const int cnt = std::min(kSliceMax, num_projections - base);
            std::array<FusedGemvMultiInputDesc, kSliceMax> descs{};
            std::array<FusedVerifierRowsDesc, kSliceMax> plan_descs{};
            for (int i = 0; i < cnt; ++i)
            {
                const auto *p = packed_ptrs[base + i];
                if (!p || !q8_inputs[base + i] || !outputs[base + i] || p->K != k || p->blocks_per_row != k_blocks)
                    return false;
                descs[static_cast<std::size_t>(i)] = FusedGemvMultiInputDesc{
                    .A_q8 = q8_inputs[base + i], .packed = p, .output = outputs[base + i], .N = p->N};
                plan_descs[static_cast<std::size_t>(i)] = FusedVerifierRowsDesc{
                    .packed = p, .output = outputs[base + i], .bias = nullptr, .N = p->N, .ldc = p->N,
                    .input = q8_inputs[base + i]};
            }
            const auto plan = planNativeQuantisedFusedRows(
                std::span<const FusedVerifierRowsDesc>(plan_descs.data(), static_cast<std::size_t>(cnt)),
                1, workers);
            gemv_fused_multi_input_preq(descs.data(), ensurePartials(plan.sharedPartialFloats()), cnt);
        }
        return true;
    }

    bool CPUNativeQuantisedGemmKernel::projectRawMulti(
        const float *input_fp32,
        int m,
        int k,
        const CPUNativeQuantisedPackedWeights *const *packed_ptrs,
        float *const *outputs,
        int num_projections,
        bool verifier_serial_mode,
        Q8_1Block *q8_scratch,
        std::span<float> partial_scratch,
        CPUProjectionNumericalPolicy act_policy)
    {
        if (!input_fp32 || !packed_ptrs || !outputs || m <= 0 || k <= 0 || num_projections <= 0)
            return false;
        const int k_blocks = (k + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        thread_local PersistentAlignedScratch<Q8_1Block> fallback_q8;
        Q8_1Block *q8_buf = q8_scratch;
        if (!q8_buf)
        {
            const std::size_t need = static_cast<std::size_t>(m) * static_cast<std::size_t>(k_blocks);
            q8_buf = ensureTeamSharedScratch(fallback_q8, need);
            if (!q8_buf)
                return false;
        }

        if (!verifier_serial_mode && m >= 3 && num_projections <= 32)
        {
            std::array<const float *, 32> zero_biases{};
            std::array<int, 32> policy_ns{};
            for (int i = 0; i < num_projections; ++i)
            {
                if (!packed_ptrs[i] || !outputs[i])
                    return false;
                policy_ns[static_cast<std::size_t>(i)] = packed_ptrs[i]->N;
            }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            {
                const auto &tile_override = debugEnv().cpu_vnni;
                if (activeISALevel() >= ISALevel::AVX512 &&
                    tile_override.n_block_chunks <= 0 &&
                    tile_override.k_tile_blocks <= 0 &&
                    tile_override.m_unroll <= 0)
                {
                    bool all_ok = true;
                    for (int i = 0; i < num_projections; ++i)
                        if (!supportsDensePrefillL1AVX512(*packed_ptrs[i]))
                        {
                            all_ok = false;
                            break;
                        }
                    if (all_ok &&
                        tryPrefillNativeL1MultiProjectionAVX512(
                            input_fp32, q8_buf, m, k, act_policy,
                            packed_ptrs, outputs, zero_biases.data(), policy_ns.data(), num_projections))
                    {
                        return true;
                    }
                }
            }
#endif
#if defined(__AVX2__)
            {
                const auto &tile_override = debugEnv().cpu_vnni;
                if (activeISALevel() == ISALevel::AVX2 &&
                    tile_override.n_block_chunks <= 0 &&
                    tile_override.k_tile_blocks <= 0 &&
                    tile_override.m_unroll <= 0)
                {
                    bool all_ok = true;
                    for (int i = 0; i < num_projections; ++i)
                        if (!supportsDensePrefillL1AVX2(*packed_ptrs[i]))
                        {
                            all_ok = false;
                            break;
                        }
                    if (all_ok &&
                        tryPrefillNativeL1MultiProjectionAVX2(
                            input_fp32, q8_buf, m, k, act_policy,
                            packed_ptrs, outputs, zero_biases.data(), policy_ns.data(), num_projections))
                    {
                        return true;
                    }
                }
            }
#endif
        }

        quantize_activations_to_q8_1(input_fp32, q8_buf, m, k, k_blocks, act_policy);
        return projectPrequantizedMulti(
            q8_buf, m, k, packed_ptrs, outputs, num_projections, verifier_serial_mode, partial_scratch);
    }

    bool CPUNativeQuantisedGemmKernel::projectPrequantizedSingleThread(
        const Q8_1Block *q8_input,
        int m,
        int k,
        const CPUNativeQuantisedPackedWeights &packed,
        float *output,
        bool caller_holds_amx_guard) noexcept
    {
        return detail::projectPrequantizedSingleThreadImpl(
            q8_input, m, k, packed, output, caller_holds_amx_guard);
    }

} // namespace llaminar2::cpu::native_quantised
