/**
 * @file CPUNativeNEONGemv.h
 * @brief Native ARM implementation of the canonical CPU prepared-projection API.
 *
 * The CPU factory, prepared owners, workspace names and request coordinates are
 * unchanged. Synchronous NEON batches consume the published interleaved bank;
 * ordinary rows own full-K chains and experts own their canonical ordered
 * tree. Deep prefill can reuse transient weight panels from the participant's
 * admitted worker slab. No expanded weights survive the call; no x86 intrinsic,
 * row inference replay, allocation or coherence publication belongs here.
 */
#pragma once
#include "CPUNativeQuantisedExecutionContract.h"
#include "CPUNativeQuantisedPackedWeights.h"
#include "CPUNativeNEONProjectionBatch.h"
#include "CPUNativeNEONPackedPrefill.h"
#include "CPUNativeNEONExactOverlay.h"
#include "CPUNativeQuantisedScalarReference.h"
#include "CPUProjectionQ8Publication.h"
#include "execution/moe/DeviceMoERuntimeABI.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace llaminar2::cpu::native_quantised
{
    namespace neon_execution
    {
        /** @brief Resolve one authenticated instruction family before worksharing.
         * @param path Explicit native ISA or automatic process policy.
         * @return Native signed-byte dot family, never a diagnostic/scalar path.
         * @throws std::invalid_argument For a foreign, uncompiled or non-native route.
         */
        inline multi_scale::NEONByteDot instruction(ISAPath path)
        {
            requireNativeQuantisedISAPath(path);
            const auto active = activeISALevel();
            if (path == ISAPath::NEON || (path == ISAPath::AUTO && active == ISALevel::NEON))
                return multi_scale::NEONByteDot::ASIMD;
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
            // The I8MM envelope keeps the DotProd arithmetic level. Automatic
            // selection takes its row-pair family; explicit SDOT stays a real leaf.
            if (path == ISAPath::NEON_I8MM || (path == ISAPath::AUTO && active == ISALevel::NEONDotProd))
            {
                ARMCPUCapabilities::native().require(ARMCPUFeature::DotProd);
                ARMCPUCapabilities::native().require(ARMCPUFeature::IntegerMatMul);
                return multi_scale::NEONByteDot::I8MM;
            }
#endif
#if defined(__ARM_FEATURE_DOTPROD)
            if (path == ISAPath::NEON_DOTPROD || (path == ISAPath::AUTO && active == ISALevel::NEONDotProd))
            {
                ARMCPUCapabilities::native().require(ARMCPUFeature::DotProd);
                return multi_scale::NEONByteDot::DotProd;
            }
#endif
            throw std::invalid_argument("Native ARM projection requires an admitted native execution ISA");
        }

        /** @brief Validate metadata without reading payloads or consulting local cache state.
         * @param packed Actual source/encoding/arithmetic descriptor.
         * @param rows Positive physical row capacity.
         * @param stride Physical output row stride, at least N.
         * @throws std::invalid_argument For incomplete geometry/source/policy metadata.
         */
        inline void geometry(const CPUNativeQuantisedPackedWeights &packed, int rows, int stride)
        {
            if (rows <= 0 || packed.N <= 0 || packed.K <= 0 || stride < packed.N ||
                std::int64_t(packed.N_padded) != (std::int64_t(packed.N) + 63) / 64 * 64 ||
                std::int64_t(packed.blocks_per_row) != (std::int64_t(packed.K) + 31) / 32 ||
                !native_quantised_formats::forSourceIdentity(packed.codebook_id, packed.is_superblock) ||
                (packed.numerical_policy != CPUProjectionNumericalPolicy::BackendNative &&
                 packed.numerical_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert) ||
                (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert && packed.K % 32 != 0))
                throw std::invalid_argument("Native ARM projection requires exact positive source/policy geometry");
        }

        /** @brief Select physical shared-row width independently of the K arithmetic.
         * @param requested Explicit physical native reuse or automatic total policy.
         * @return Native two/four-row tile, including bounded useful tails.
         * @throws std::invalid_argument For an x86-only or unknown candidate.
         */
        inline NEONProjectionRowTile rowTile(VerifierRowsPolicy requested)
        {
            switch (requested)
            {
            case VerifierRowsPolicy::Auto:
            case VerifierRowsPolicy::WideRows: return NEONProjectionRowTile::Four;
            case VerifierRowsPolicy::Pairwise: return NEONProjectionRowTile::Pair;
            default: throw std::invalid_argument("ARM grouped projection requires a native Pairwise/WideRows candidate");
            }
        }

        /** @brief Resolve native physical N ownership without borrowing x86 timing labels.
         * @param requested Automatic, explicit Nbc, or the M1 diagnostic ownership oracle.
         * @return Positive adjacent 64-column chunks per task.
         */
        inline int nChunks(DecodeSchedulePolicy requested)
        {
            if (requested == DecodeSchedulePolicy::Auto || requested == DecodeSchedulePolicy::FrozenSerialOracle) return 1;
            return decodeScheduleNBlockChunks(requested);
        }

        /** @brief Resolve the automatic native schedule for one actual invocation.
         * @param packed Actual prepared source identity and geometry.
         * @param rows Positive physical M.
         * @param policy_n Authenticated serial-equivalent N, or zero for the caller scope's.
         * @param workers Planned worker budget, or zero for this invocation's team.
         * @return Exact measured overlay for this key, otherwise the total policy.
         */
        inline NativeNEONSchedule automatic(const CPUNativeQuantisedPackedWeights &packed, int rows,
            int policy_n = 0, int workers = 0)
        {
            return resolveNativeNEONSchedule(packed.codebook_id, packed.is_superblock,
                policy_n ? policy_n : cpuNativeQuantisedSerialEquivalentPolicyN(packed.N), packed.K, rows,
                workers ? workers : nativeQuantisedInvocationWorkerCount());
        }

        /** @brief Build checked whole-bank spans from one actual retained prepared owner.
         * @param packed Actual immutable prepared owner; no deferred workspace binding.
         * @param input Persistent original-order Q8 rows.
         * @param output Exclusive original-order live output bank.
         * @param rows Physical M capacity.
         * @param stride Original physical output row stride.
         * @param tile Explicit native row reuse.
         * @param chunks Positive adjacent column chunks per owner.
         * @param work Optional immutable original request publication.
         * @param bias Optional complete immutable bias row.
         * @param output_rows Optional checked original output coordinates.
         * @return Allocation-free borrowed native binding.
         */
        inline CPUNativeNEONProjectionBatch bind(const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *input, float *output, int rows, int stride, NEONProjectionRowTile tile,
            int chunks, const ProjectionRowWork *work = nullptr, const float *bias = nullptr,
            CPUProjectionOutputRows output_rows = {})
        {
            geometry(packed, rows, stride);
            if (!input || !output || !output_rows.matches(output, stride, packed.N, rows))
                throw std::invalid_argument("Native ARM projection requires retained input/output storage");
            const auto output_extent = static_cast<std::size_t>(
                output_rows.rowAddress(output, stride, rows - 1) - output) + packed.N;
            storage_proof::requireDisjoint({output, output_extent * sizeof(float)},
                {&packed, sizeof(packed)});
            return CPUNativeNEONProjectionBatch::bind(packed.readView(),
                {input, std::size_t(rows) * packed.blocks_per_row},
                {output, output_extent}, rows, stride, tile, work,
                bias ? std::span<const float>(bias, packed.N) : std::span<const float>{}, chunks, output_rows);
        }

        /** @brief Execute a complete native binding after one ISA decision.
         * @param batch Bound original-coordinate synchronous operation.
         * @param dot Authenticated native integer instruction family.
         */
        inline void execute(const CPUNativeNEONProjectionBatch &batch, multi_scale::NEONByteDot dot)
        {
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
            if (dot == multi_scale::NEONByteDot::I8MM) return batch.execute<multi_scale::NEONByteDot::I8MM>();
#endif
#if defined(__ARM_FEATURE_DOTPROD)
            if (dot == multi_scale::NEONByteDot::DotProd) return batch.execute<multi_scale::NEONByteDot::DotProd>();
#endif
            if (dot != multi_scale::NEONByteDot::ASIMD)
                throw std::invalid_argument("Native ARM projection instruction is unknown or outside this compiler envelope");
            batch.execute<multi_scale::NEONByteDot::ASIMD>();
        }

        /** @return Existing team width, including a serialized team, or the new team's budget. */
        inline int packedPrefillWorkers() noexcept
        { return llaminar::v2::inLexicalWorkshare() ? omp_get_num_threads() : omp_get_max_threads(); }

        /**
         * @brief Shared source/team rule of both packed-panel prefill routes.
         * @param w Actual prepared source and arithmetic identity.
         * @param rows Physical rows of this projection.
         * @param workers Width of the team that will execute the projection.
         * @param minimum_rows The route's measured row domain.
         * @return Whether the projection streams transient packed panels.
         */
        inline bool panelEligible(const CPUNativeQuantisedPackedWeights &w, int rows, int workers, int minimum_rows) noexcept
        {
            if (rows < minimum_rows) return false;
            const auto encoding = w.preparedFootprint().encoding;
            if (!neon_panel::supports(encoding, w.codebook_id, w.is_asymmetric)) return false;
            // Parallel Q5_0 loses at deep prefill even with smaller column jobs.
            // Its cheaper on-demand decoder keeps the ordinary row-grid work
            // sharing for parallel teams. Its one panel slot can still serve a
            // serialized retained team without rebinding the stage.
            return workers == neon_panel::projectionWorkers(encoding, workers);
        }

        /**
         * @brief Decide the dense ordinary-prefill panel route for one source, row extent and team.
         * @param w Actual prepared source and arithmetic identity.
         * @param rows Physical rows of the projection.
         * @param workers Width of the team that will execute the projection.
         * @return Whether the projection streams transient packed panels.
         */
        inline bool usesPackedPrefill(const CPUNativeQuantisedPackedWeights &w, int rows, int workers) noexcept
        { return panelEligible(w, rows, workers, neon_panel::min_rows); }

        /**
         * @brief Decide the panel route of one ordinary-prefill member of a pooled launch.
         * @param w Actual prepared source and arithmetic identity.
         * @param rows The member's own physical rows (one routed expert's rows).
         * @param workers Width of the team that executes the whole launch.
         * @return Whether the member streams transient packed panels.
         * @details Members share one workshare, so the pooled domain starts at
         * neon_panel::min_pooled_rows rather than the dense domain's min_rows.
         */
        inline bool usesPooledPackedPrefill(const CPUNativeQuantisedPackedWeights &w, int rows, int workers) noexcept
        { return panelEligible(w, rows, workers, neon_panel::min_pooled_rows); }

        /** @return Whether this source, row extent and the current/new team use transient packed panels. */
        inline bool usesPackedPrefill(const CPUNativeQuantisedPackedWeights &w, int rows) noexcept
        { return usesPackedPrefill(w, rows, packedPrefillWorkers()); }

        /** @brief Launch an admitted panel binding with the invocation's native dot family. */
        inline void executePacked(const CPUNativeNEONPackedPrefill &binding, multi_scale::NEONByteDot dot)
        {
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
            if (dot == multi_scale::NEONByteDot::I8MM) return binding.execute<multi_scale::NEONByteDot::I8MM>();
#endif
#if defined(__ARM_FEATURE_DOTPROD)
            if (dot == multi_scale::NEONByteDot::DotProd) return binding.execute<multi_scale::NEONByteDot::DotProd>();
#endif
            if (dot != multi_scale::NEONByteDot::ASIMD)
                throw std::invalid_argument("Native ARM packed prefill requires its admitted dot family");
            binding.execute<multi_scale::NEONByteDot::ASIMD>();
        }

        /** @brief Publish original FP32 rows and project them within one retained/new team.
         * @param packed Retained canonical prepared owner.
         * @param input Original host-owned FP32 rows.
         * @param output Exclusive live FP32 output bank.
         * @param rows Physical row capacity, not useful row count.
         * @param stride Original output row stride.
         * @param activation Caller-owned admitted persistent Q8 workspace.
         * @param work Optional original-coordinate row publication.
         * @param partial Caller-owned per-worker slab for eligible prefill invocations.
         */
        inline void full(const CPUNativeQuantisedPackedWeights &packed, const float *input, float *output,
            int rows, int stride, std::span<Q8_1Block> activation, const ProjectionRowWork *work = nullptr,
            std::span<float> partial = {})
        {
            geometry(packed, rows, stride);
            const CPUProjectionRowGrid grid(rows, work);
            if (!grid.beginWorkshare()) return;
            if (!input || activation.size() < std::size_t(rows) * packed.blocks_per_row)
                throw std::invalid_argument("Native ARM projection requires its admitted physical-M Q8 workspace");
            const auto used_q8_bytes = std::size_t(rows) * packed.blocks_per_row * sizeof(Q8_1Block);
            const storage_proof::Bytes writes{activation.data(), used_q8_bytes};
            const auto view = packed.readView();
            storage_proof::requireDisjoint(writes, {input, std::size_t(rows) * packed.K * sizeof(float)});
            storage_proof::requireDisjoint(writes, {view.bytes().data(), view.bytes().size()});
            storage_proof::requireDisjoint(writes, {&packed, sizeof(packed)});
            storage_proof::requireOriginalWorkReadOnly(writes, work);
            const auto dot = instruction(ISAPath::AUTO);
            const auto schedule = automatic(packed, rows);
            const auto batch = bind(packed, activation.data(), output, rows, stride,
                schedule.tile, schedule.n_block_chunks, work);
            std::optional<CPUNativeNEONPackedPrefill> panel;
            if (usesPackedPrefill(packed, rows))
            {
                storage_proof::requireDisjoint({partial.data(), partial.size_bytes()},
                    {input, std::size_t(rows) * packed.K * sizeof(float)});
                panel.emplace(CPUNativeNEONPackedPrefill::bind(batch, partial, packedPrefillWorkers()));
            }
            auto run = [&] {
                quantize_activations_to_q8_1(input, activation.data(), rows, packed.K, packed.blocks_per_row,
                    packed.numerical_policy, work);
                if (panel) return executePacked(*panel, dot);
                execute(batch, dot);
            };
            OMP_WORKSHARE_REGION(run);
        }

        /** @brief Test bounded byte aliases without forming overflowing end addresses.
         * @param a First original storage root.
         * @param an First live byte extent.
         * @param b Second original root.
         * @param bn Second live byte extent.
         * @return Whether nonempty byte ranges intersect.
         */
        inline bool overlaps(const void *a, std::size_t an, const void *b, std::size_t bn) noexcept
        {
            if (!an || !bn) return false;
            const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
            return x <= y ? y - x < an : x - y < bn;
        }
    }

    /** @brief Resolve the slab one dense projection invocation borrows.
     * @param packed Actual source/arithmetic geometry.
     * @param rows Physical invocation row capacity.
     * @return Zero outside the dense packed prefill domain; otherwise exact FP32 slab units.
     */
    inline std::size_t nativeQuantisedProjectionPartialFloats(const CPUNativeQuantisedPackedWeights &packed, int rows)
    {
        neon_execution::geometry(packed, rows, packed.N);
        const auto encoding = packed.preparedFootprint().encoding;
        return neon_panel::invocationFloats(encoding, packed.codebook_id, packed.is_asymmetric, rows, packed.K,
            neon_panel::projectionWorkers(encoding, neon_execution::packedPrefillWorkers()), packed.numerical_policy);
    }

    /** @brief This prepared member's contribution to an admitted serial/fused slab.
     * @param packed Actual source/arithmetic geometry.
     * @param rows Physical row capacity of the member (or of the declaring stage).
     * @return Zero outside every panel domain; covers pooled ordinary-prefill members
     *         from neon_panel::min_pooled_rows rows, matching the stage declaration.
     */
    inline std::size_t nativeQuantisedProjectionPartialEnvelopeFloats(const CPUNativeQuantisedPackedWeights &packed, int rows)
    {
        neon_execution::geometry(packed, rows, packed.N);
        const auto encoding = packed.preparedFootprint().encoding;
        return neon_panel::workspaceFloats(encoding, packed.codebook_id, packed.is_asymmetric, rows, packed.K,
            neon_panel::projectionWorkers(encoding, neon_execution::packedPrefillWorkers()), packed.numerical_policy);
    }

    /** @brief Execute the canonical native M1 prequantized entrypoint.
     * @param packed Retained prepared source.
     * @param input Complete original Q8 K row.
     * @param output Exclusive N-value destination.
     * @param partial_storage Existing ABI bank; ARM needs no shared partials.
     * @param isa_path Explicit native or automatic ISA.
     * @param schedule_override Physical N ownership only.
     */
    inline void gemv_native_quantised_preq(const CPUNativeQuantisedPackedWeights &packed, const Q8_1Block *input,
        float *output, std::span<float> partial_storage, ISAPath isa_path = ISAPath::AUTO,
        DecodeSchedulePolicy schedule_override = DecodeSchedulePolicy::Auto)
    {
        (void)partial_storage;
        const auto dot = neon_execution::instruction(isa_path);
        (void)cpuNativeQuantisedSerialEquivalentPolicyN(packed.N);
        // Auto consults the exact overlay; the M1 oracle and explicit Nbc
        // candidates keep their forced physical ownership.
        const int chunks = schedule_override == DecodeSchedulePolicy::Auto
            ? neon_execution::automatic(packed, 1).n_block_chunks
            : neon_execution::nChunks(schedule_override);
        const auto batch = neon_execution::bind(packed, input, output, 1, packed.N,
            NEONProjectionRowTile::Four, chunks);
        neon_execution::execute(batch, dot);
    }

    /** @brief Execute grouped decode through native shared-row tiles, never M1 replay.
     * @param packed Retained prepared source and arithmetic.
     * @param input Original physical-M Q8 bank.
     * @param output Exclusive output with original row stride.
     * @param partial_storage Existing ABI bank; no shared partials required on ARM.
     * @param rows Positive physical M.
     * @param stride Physical output stride in floats.
     * @param isa_path Explicit native or automatic ISA.
     * @param policy Native physical row reuse candidate.
     * @param publish_verifier_route Existing telemetry intent, not arithmetic policy.
     * @param chunks Zero for total native policy, otherwise positive exact N ownership.
     * @param work Optional original row/frontier publication.
     */
    inline void gemm_native_quantised_preq_decode_equivalent_rows(const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *input, float *output, std::span<float> partial_storage, int rows, int stride,
        ISAPath isa_path = ISAPath::AUTO, VerifierRowsPolicy policy = VerifierRowsPolicy::Auto,
        bool publish_verifier_route = true, int chunks = 0, const ProjectionRowWork *work = nullptr)
    {
        (void)partial_storage; (void)publish_verifier_route;
        requireNativeQuantisedISAPath(isa_path);
        neon_execution::geometry(packed, rows, stride);
        if (chunks < 0) throw std::invalid_argument("Native ARM N ownership cannot be negative");
        (void)cpuNativeQuantisedSerialEquivalentPolicyN(packed.N);
        const CPUProjectionRowGrid grid(rows, work);
        if (!grid.beginWorkshare()) return;
        // Auto takes the exact overlay (or total policy) for this physical M;
        // explicit row candidates and explicit N ownership stay forced.
        const auto schedule = neon_execution::automatic(packed, rows);
        const auto tile = policy == VerifierRowsPolicy::Auto ? schedule.tile : neon_execution::rowTile(policy);
        const int n_chunks = chunks ? chunks
            : (policy == VerifierRowsPolicy::Auto ? schedule.n_block_chunks : 1);
        const auto batch = neon_execution::bind(packed, input, output, rows, stride, tile, n_chunks, work);
        neon_execution::execute(batch, neon_execution::instruction(isa_path));
    }

    /** @brief Ordinary native prefill retains the exact same per-row arithmetic.
     * @param packed Retained prepared source.
     * @param input Original physical-M Q8 bank.
     * @param output Exclusive physical output.
     * @param partial_storage Persistent worker scratch for admitted packed prefill.
     * @param rows Positive physical M.
     * @param stride Original output row stride.
     * @param isa_path Explicit native or automatic ISA.
     * @param policy Explicit native row candidate or automatic selection.
     * @param schedule Explicit native prefill reuse; unsupported x86 candidates fail.
     * @param chunks Positive exact N ownership or zero for total native policy.
     * @param work Optional original row publication.
     */
    inline void gemm_native_quantised_preq(const CPUNativeQuantisedPackedWeights &packed, const Q8_1Block *input,
        float *output, std::span<float> partial_storage, int rows, int stride,
        ISAPath isa_path = ISAPath::AUTO, VerifierRowsPolicy policy = VerifierRowsPolicy::Auto,
        PrefillSchedulePolicy schedule = PrefillSchedulePolicy::Auto, int chunks = 0,
        const ProjectionRowWork *work = nullptr)
    {
        if (schedule == PrefillSchedulePolicy::TwoRowPairGrid)
        {
            if (policy != VerifierRowsPolicy::Auto && policy != VerifierRowsPolicy::Pairwise)
                throw std::invalid_argument("Native ARM prefill row candidates conflict");
            policy = VerifierRowsPolicy::Pairwise;
        }
        else if (schedule == PrefillSchedulePolicy::FourRowGrid)
        {
            if (policy != VerifierRowsPolicy::Auto && policy != VerifierRowsPolicy::WideRows)
                throw std::invalid_argument("Native ARM prefill row candidates conflict");
            policy = VerifierRowsPolicy::WideRows;
        }
        else if (schedule != PrefillSchedulePolicy::Auto)
            throw std::invalid_argument("ARM prefill requires native shared-row grid ownership");
        if (schedule == PrefillSchedulePolicy::Auto && policy == VerifierRowsPolicy::Auto && chunks == 0 &&
            neon_execution::usesPackedPrefill(packed, rows))
        {
            requireNativeQuantisedISAPath(isa_path);
            neon_execution::geometry(packed, rows, stride);
            (void)cpuNativeQuantisedSerialEquivalentPolicyN(packed.N);
            if (!CPUProjectionRowGrid(rows, work).beginWorkshare()) return;
            const auto dot = neon_execution::instruction(isa_path);
            const auto batch = neon_execution::bind(packed, input, output, rows, stride, NEONProjectionRowTile::Pair, 1, work);
            const auto panel = CPUNativeNEONPackedPrefill::bind(batch, partial_storage, neon_execution::packedPrefillWorkers());
            return neon_execution::executePacked(panel, dot);
        }
        gemm_native_quantised_preq_decode_equivalent_rows(packed, input, output, partial_storage,
            rows, stride, isa_path, policy, false, chunks, work);
    }

    /** @brief Canonical FP32 M1 publication and native projection over admitted scratch.
     * @param packed Actual prepared source.
     * @param input Original FP32 K row.
     * @param output Exclusive N-value destination.
     * @param partial_storage Existing ABI bank, unused on ARM.
     * @param activation_storage Admitted persistent complete Q8 input bank.
     */
    inline void gemv_native_quantised(const CPUNativeQuantisedPackedWeights &packed, const float *input,
        float *output, std::span<float> partial_storage, std::span<Q8_1Block> activation_storage)
    { (void)partial_storage; neon_execution::full(packed, input, output, 1, packed.N, activation_storage); }

    /** @brief Canonical ordinary FP32 prefill over original physical rows.
     * @param packed Actual prepared source.
     * @param input Original FP32 row-major matrix.
     * @param output Exclusive strided destination.
     * @param partial_storage Persistent worker scratch for admitted packed prefill.
     * @param rows Positive physical M.
     * @param stride Original output stride.
     * @param activation_storage Participant-owned admitted complete Q8 bank.
     */
    inline void gemm_native_quantised(const CPUNativeQuantisedPackedWeights &packed, const float *input,
        float *output, std::span<float> partial_storage, int rows, int stride, std::span<Q8_1Block> activation_storage)
    { neon_execution::full(packed, input, output, rows, stride, activation_storage, nullptr, partial_storage); }

    /** @brief Add immutable bias after every native row's complete K result.
     * @param output Exclusive original physical destination.
     * @param bias Retained immutable N-value bias row.
     * @param rows Physical row capacity.
     * @param columns Live columns per row.
     * @param stride Original output row stride.
     * @param work Optional original row publication.
     */
    inline void apply_bias_epilogue(float *output, const float *bias, int rows, int columns, int stride,
        const ProjectionRowWork *work = nullptr)
    {
        const CPUProjectionRowGrid grid(rows, work);
        if (columns <= 0 || stride < columns || !output || !bias)
            throw std::invalid_argument("Native ARM bias requires exact positive retained geometry");
        if (!grid.beginWorkshare()) return;
        auto add = [&] {
#pragma omp for schedule(static)
            for (int row = 0; row < rows; ++row)
            {
                if (!grid.active(row)) continue;
                auto *destination = output + std::size_t(row) * stride;
                int column = 0;
                for (; column + 4 <= columns; column += 4)
                    vst1q_f32(destination + column, vaddq_f32(vld1q_f32(destination + column), vld1q_f32(bias + column)));
                for (; column < columns; ++column) destination[column] += bias[column];
            }
        };
        OMP_WORKSHARE_REGION(add);
    }

    /** @brief Canonical BLAS epilogue over one complete native product, not serial row replay.
     * @param packed Retained prepared source.
     * @param input Original FP32 rows.
     * @param output Exclusive destination and optional prior beta addend.
     * @param rows Original physical M.
     * @param columns Exact prepared N and output stride.
     * @param alpha Product scale.
     * @param beta Prior-output scale.
     * @param activation Admitted persistent Q8 input bank.
     * @param product Admitted distinct product bank when beta is nonzero.
     * @param partial Persistent worker scratch for admitted packed prefill.
     * @param work Optional original row publication.
     */
    inline void multiply_native_quantised_with_epilogue(const CPUNativeQuantisedPackedWeights &packed,
        const float *input, float *output, int rows, int columns, float alpha, float beta,
        std::span<Q8_1Block> activation, std::span<float> product, std::span<float> partial,
        const ProjectionRowWork *work = nullptr)
    {
        neon_execution::geometry(packed, rows, columns);
        if (columns != packed.N) throw std::invalid_argument("Native ARM BLAS epilogue requires the exact prepared output width");
        const CPUProjectionRowGrid grid(rows, work);
        if (!grid.beginWorkshare()) return;
        const auto elements = std::size_t(rows) * columns;
        if (!output) throw std::invalid_argument("Native ARM BLAS output is missing");
        storage_proof::requireOriginalWorkReadOnly({output, elements * sizeof(float)}, work);
        storage_proof::requireDisjoint({output, elements * sizeof(float)}, {&packed, sizeof(packed)});
        if (beta != 0.0f)
        {
            if (product.size() < elements || !product.data() ||
                neon_execution::overlaps(product.data(), elements * sizeof(float), output, elements * sizeof(float)) ||
                neon_execution::overlaps(output, elements * sizeof(float), activation.data(), activation.size_bytes()) ||
                neon_execution::overlaps(output, elements * sizeof(float), packed.readView().bytes().data(), packed.readView().bytes().size()))
                throw std::invalid_argument("Native ARM beta epilogue requires distinct admitted retained banks");
        }
        float *destination = beta == 0.0f ? output : product.data();
        if (beta != 0.0f && neon_execution::usesPackedPrefill(packed, rows))
            storage_proof::requireDisjoint({partial.data(), partial.size_bytes()}, {output, elements * sizeof(float)});
        neon_execution::full(packed, input, destination, rows, columns, activation, work, partial);
        if (beta == 0.0f && alpha == 1.0f) return;
        auto epilogue = [&] {
#pragma omp for schedule(static)
            for (int row = 0; row < rows; ++row)
            {
                if (!grid.active(row)) continue;
                const auto offset = std::size_t(row) * columns;
                int column = 0;
                // Canonical CPU BLAS epilogue on every ISA: alpha*product
                // alone, or fma(alpha, product, round(beta*prior)).
                for (; column + 4 <= columns; column += 4)
                {
                    const auto product_values = vld1q_f32(destination + offset + column);
                    const auto result = beta == 0.0f
                        ? vmulq_n_f32(product_values, alpha)
                        : vfmaq_n_f32(persistRoundedNEON(vmulq_n_f32(vld1q_f32(output + offset + column), beta)),
                              product_values, alpha);
                    vst1q_f32(output + offset + column, result);
                }
                for (; column < columns; ++column)
                {
                    output[offset + column] = beta == 0.0f
                        ? device_fp32_contract::multiply(destination[offset + column], alpha)
                        : std::fma(alpha, destination[offset + column],
                              device_fp32_contract::multiply(output[offset + column], beta));
                }
            }
        };
        OMP_WORKSHARE_REGION(epilogue);
    }

    /**
     * @brief Bounded native fused planning, with no payload reads.
     *
     * Register-tile members need no shared memory. Ordinary-prefill members
     * (typed Prefill purpose, automatic schedules) whose source admits the
     * dense prefill route's packed panels take that program here from two
     * rows up (neon_panel::min_pooled_rows): each decodes a weight panel once
     * per four-column strip into a worker slot of the invocation's admitted
     * projection slab and reuses it for all of the member's rows. Every panel
     * member of one launch uses one uniform slot stride, so concurrently
     * running members never share a slot.
     */
    struct NativeQuantisedFusedRowsPlan
    {
        static constexpr int capacity = 2 * (moe_runtime_abi::kMaxExperts + 1);
        int count = 0; ///< Number of complete independent projections.
        std::array<int, capacity> rows{}; ///< Original per-projection physical row capacity.
        std::array<int, capacity> chunks{}; ///< Exact physical N ownership per task.
        std::array<NEONProjectionRowTile, capacity> tiles{}; ///< Native shared-row reuse.
        std::array<bool, capacity> panels{}; ///< Members executed as packed-panel chunk tasks.
        std::size_t panel_slot_floats = 0; ///< Uniform worker slot stride over every panel member; zero without panels.
        int panel_workers = 0; ///< Admitted panel slots (the planned team width); zero without panels.
        /** @return Worker-slot slab demand of the panel members in FP32 units; zero for register-only bundles. */
        constexpr std::size_t sharedPartialFloats() const noexcept
        { return std::size_t(panel_workers) * panel_slot_floats; }
    };

    /**
     * @brief Admit an output-job ownership request on the native ARM schedule.
     * @param ownership Typed request from the shared batched-projection ABI.
     * @throws std::invalid_argument For an unknown value or an explicit x86 control.
     * @details ARM physical N ownership is already selected by the native schedule
     * (plan.chunks), so Auto and Current name that existing mapping. Contiguous and
     * PanelBlocks are x86 diagnostic job layouts with no NEON implementation; an
     * explicit request is rejected before any payload write, never reinterpreted.
     */
    inline void requireNativeNEONFusedOutputJobOwnership(FusedOutputJobOwnership ownership)
    {
        (void)fusedOutputJobOwnershipName(ownership);
        if (ownership != FusedOutputJobOwnership::Auto && ownership != FusedOutputJobOwnership::Current)
            throw std::invalid_argument(std::string("Native ARM fused rows do not implement explicit output-job ownership ") +
                fusedOutputJobOwnershipName(ownership));
    }

    /** @brief Resolve independent native bundle geometry without reading any operand data.
     * @param descriptors Actual prepared metadata and original physical output geometry.
     * @param rows Default positive physical M for members without an explicit row count.
     * @param workers Actual positive participant worker budget.
     * @param isa_path Explicit native or automatic ISA envelope.
     * @return Bounded native schedule with zero shared partial demand.
     */
    inline NativeQuantisedFusedRowsPlan planNativeQuantisedFusedRows(std::span<const FusedVerifierRowsDesc> descriptors,
        int rows, int workers, ISAPath isa_path = ISAPath::AUTO)
    {
        requireNativeQuantisedISAPath(isa_path);
        if (descriptors.empty() || descriptors.size() > NativeQuantisedFusedRowsPlan::capacity || rows <= 0 || workers <= 0)
            throw std::invalid_argument("Native ARM fused plan requires complete descriptors and positive rows/workers");
        NativeQuantisedFusedRowsPlan plan;
        plan.count = static_cast<int>(descriptors.size());
        int blocks = 0;
        for (int p = 0; p < plan.count; ++p)
        {
            const auto &d = descriptors[p];
            // MTP verifier rows are ordinary serial-equivalent rows on ARM: the
            // purpose selects evidence identity, never a different arithmetic tree.
            if (!d.packed || d.rows < 0 || d.N != d.packed->N || d.policy_n < 0 ||
                (d.purpose != ProjectionRowsPurpose::Decode && d.purpose != ProjectionRowsPurpose::Prefill &&
                 d.purpose != ProjectionRowsPurpose::MTPVerifier))
                throw std::invalid_argument("Native ARM fused descriptor has incomplete original geometry");
            plan.rows[p] = d.rows ? d.rows : rows;
            neon_execution::geometry(*d.packed, plan.rows[p], d.ldc);
            if (!d.output_rows.matches(d.output, d.ldc, d.N, plan.rows[p]))
                throw std::invalid_argument("Native ARM fused descriptors require exact indexed destinations");
            if (blocks && blocks != d.packed->blocks_per_row)
                throw std::invalid_argument("Native ARM fused members require the same physical K width");
            blocks = d.packed->blocks_per_row;
            if (d.policy_n == 0) (void)cpuNativeQuantisedSerialEquivalentPolicyN(d.N);
            // An ordinary-prefill member takes the dense prefill entry's
            // packed-panel program whenever its source, rows and team admit it
            // (pooled domain: two rows up, see neon_panel::min_pooled_rows).
            // Decode/MTP purposes and explicit candidates keep tiles.
            plan.panels[p] = d.purpose == ProjectionRowsPurpose::Prefill &&
                d.verifier_schedule == VerifierRowsPolicy::Auto && d.decode_schedule == DecodeSchedulePolicy::Auto &&
                neon_execution::usesPooledPackedPrefill(*d.packed, plan.rows[p], workers);
            if (plan.panels[p])
            {
                // The panel consumes row pairs over whole 64-column chunks.
                plan.tiles[p] = NEONProjectionRowTile::Pair;
                plan.chunks[p] = 1;
                plan.panel_slot_floats = std::max(plan.panel_slot_floats,
                    neon_panel::workerFloats(plan.rows[p], d.packed->K, d.packed->numerical_policy));
                continue;
            }
            const auto schedule = neon_execution::automatic(*d.packed, plan.rows[p], d.policy_n, workers);
            plan.tiles[p] = d.verifier_schedule == VerifierRowsPolicy::Auto
                ? schedule.tile : neon_execution::rowTile(d.verifier_schedule);
            plan.chunks[p] = d.decode_schedule == DecodeSchedulePolicy::Auto
                ? schedule.n_block_chunks : neon_execution::nChunks(d.decode_schedule);
        }
        if (plan.panel_slot_floats)
        {
            if (plan.panel_slot_floats > std::numeric_limits<std::size_t>::max() / sizeof(float) / std::size_t(workers))
                throw std::overflow_error("Native ARM fused panel workspace exceeds addressable storage");
            plan.panel_workers = workers;
        }
        return plan;
    }

    /**
     * @brief Observer of executed native fused launches.
     *
     * The launcher stays core-free, so it cannot publish PerfStats itself. The
     * core installs its publisher here once; core-free builds leave it absent.
     * Every launch passes through the launcher, so every launch is observed
     * exactly once whichever kernel entry point issued it.
     */
    using NativeNEONFusedLaunchObserver = void (*)(const FusedVerifierRowsDesc *descriptors, int count,
        const NativeQuantisedFusedRowsPlan &plan,
        const std::array<std::int64_t, NativeQuantisedFusedRowsPlan::capacity> &tasks,
        multi_scale::NEONByteDot dot);

    /** @return The process-wide launch observer slot; empty until the core installs its publisher. */
    inline std::atomic<NativeNEONFusedLaunchObserver> &nativeNEONFusedLaunchObserver() noexcept
    {
        static std::atomic<NativeNEONFusedLaunchObserver> observer{nullptr};
        return observer;
    }

    /** @brief Execute native fused members within one retained/new OpenMP team.
     * @param input Shared persistent Q8 bank, overridden by a member's explicit input.
     * @param descriptors Independent retained prepared/input/output descriptions.
     * @param partial_storage Invocation's admitted projection slab; only packed-panel
     *        (ordinary-prefill) members borrow worker slots of it, register tiles use none.
     * @param count Number of complete descriptors.
     * @param rows Default positive physical M.
     * @param blocks Exact complete Q8 blocks per row shared by all members.
     * @param isa_path Explicit native or automatic ISA.
     * @return True after successful native completion; invalid bundles throw, never select another implementation.
     * @throws std::invalid_argument Before any write for incomplete geometry, aliases, or a
     *         panel plan whose slab is short, misaligned, aliased, or narrower than the team.
     */
    inline bool gemm_native_quantised_fused_verifier_rows_preq(const Q8_1Block *input,
        const FusedVerifierRowsDesc *descriptors, std::span<float> partial_storage, int count,
        int rows, int blocks, ISAPath isa_path = ISAPath::AUTO,
        FusedOutputJobOwnership job_ownership = FusedOutputJobOwnership::Auto)
    {
        requireNativeNEONFusedOutputJobOwnership(job_ownership);
        if (!descriptors || count <= 0 || count > NativeQuantisedFusedRowsPlan::capacity || blocks <= 0)
            throw std::invalid_argument("Native ARM fused execution requires complete descriptor geometry");
        const auto plan = planNativeQuantisedFusedRows({descriptors, std::size_t(count)}, rows,
            nativeQuantisedInvocationWorkerCount(), isa_path);
        const auto dot = neon_execution::instruction(isa_path);
        std::array<std::optional<CPUNativeNEONProjectionBatch>, NativeQuantisedFusedRowsPlan::capacity> batches;
        // Packed-panel members: decode once per weight strip, reuse across the
        // member's rows. Bound below only after every member is admitted.
        std::array<std::optional<CPUNativeNEONPackedPrefill>, NativeQuantisedFusedRowsPlan::capacity> panels;
        for (int p = 0; p < count; ++p)
        {
            const auto &d = descriptors[p];
            if (d.packed->blocks_per_row != blocks)
                throw std::invalid_argument("Native ARM fused K width disagrees with its Q8 input declaration");
            batches[p].emplace(neon_execution::bind(*d.packed, d.input ? d.input : input, d.output,
                plan.rows[p], d.ldc, plan.tiles[p], plan.chunks[p], nullptr, d.bias, d.output_rows));
        }
        for (int p = 0; p < count; ++p)
        {
            const auto &d = descriptors[p];
            // A bundle denotes independent projections. A member's destination
            // cannot mutate any sibling input, weight, bias or destination.
            const auto output = d.outputEnvelope(plan.rows[p]);
            storage_proof::requireDisjoint(output, {descriptors, std::size_t(count) * sizeof(FusedVerifierRowsDesc)});
            for (int other = 0; other < count; ++other)
            {
                if (other == p) continue;
                const auto &s = descriptors[other];
                const auto other_rows = plan.rows[other];
                const auto view = s.packed->readView();
                storage_proof::requireDisjoint(output, {s.packed, sizeof(*s.packed)});
                storage_proof::requireDisjoint(output, s.output_rows.indexBytes());
                if (storage_proof::overlaps(output, {s.input ? s.input : input,
                        std::size_t(other_rows) * blocks * sizeof(Q8_1Block)}) ||
                    storage_proof::overlaps(output, {view.bytes().data(), view.bytes().size()}) ||
                    (s.bias && storage_proof::overlaps(output, {s.bias, std::size_t(s.N) * sizeof(float)})))
                    throw std::invalid_argument("Native ARM fused destination aliases a sibling publication");
                if (other > p)
                    requireDisjointFusedProjectionOutputs(d, plan.rows[p], s, other_rows);
            }
        }
        if (plan.sharedPartialFloats())
        {
            // Worker w owns slab floats [w*stride, (w+1)*stride) for every panel
            // member. The slot index is the executing worker's team id, so the
            // team may not be wider than the admitted slot count.
            const std::span<float> slab = partial_storage.size() < plan.sharedPartialFloats()
                ? partial_storage : partial_storage.first(plan.sharedPartialFloats());
            // Tile members run concurrently with panel tasks, so the slab may
            // not alias any member's publication, not only the panel members'.
            const auto slab_bytes = slab.size_bytes();
            if (neon_execution::overlaps(slab.data(), slab_bytes, descriptors, std::size_t(count) * sizeof(FusedVerifierRowsDesc)))
                throw std::invalid_argument("Native ARM fused panel slab aliases its descriptors");
            for (int other = 0; other < count; ++other)
            {
                const auto &s = descriptors[other];
                const auto view = s.packed->readView();
                if (neon_execution::overlaps(slab.data(), slab_bytes, s.packed, sizeof(*s.packed)) ||
                    neon_execution::overlaps(slab.data(), slab_bytes, s.input ? s.input : input,
                        std::size_t(plan.rows[other]) * blocks * sizeof(Q8_1Block)) ||
                    neon_execution::overlaps(slab.data(), slab_bytes, view.bytes().data(), view.bytes().size()) ||
                    neon_execution::overlaps(slab.data(), slab_bytes, s.output,
                        (std::size_t(plan.rows[other] - 1) * s.ldc + s.N) * sizeof(float)) ||
                    (s.bias && neon_execution::overlaps(slab.data(), slab_bytes, s.bias, std::size_t(s.N) * sizeof(float))))
                    throw std::invalid_argument("Native ARM fused panel slab aliases a member publication");
            }
            for (int p = 0; p < count; ++p)
            {
                if (!plan.panels[p]) continue;
                panels[p].emplace(CPUNativeNEONPackedPrefill::bindPooled(*batches[p], partial_storage,
                    plan.panel_workers, plan.panel_slot_floats));
                panels[p]->requireTeam(neon_execution::packedPrefillWorkers());
            }
        }
        /*
         * Pool every member's independent (row tile, chunk group) tasks into
         * one dynamic workshare. Running members one after another put a team
         * barrier between them and left most workers idle on narrow members:
         * 35B-A3B decode fuses 16 routed gate/up projections of N=512 (8 tasks
         * each), i.e. 16 serial phases of 8 tasks on 20 workers. Each task
         * still writes only its own tile with the same full-K arithmetic, so
         * pooling changes no byte. A packed-panel member contributes one task
         * per 64-column chunk instead: it decodes each four-column strip once
         * into the worker's slot and consumes it for all of its rows. A routed
         * expert in prefill sees tens to hundreds of rows, so decoding native
         * payload per four-row tile (IQ3_S grid + signs at K=512) repeated the
         * decode up to 100 times per weight and made the down projection 65-75%
         * slower than the former expanded-INT8 layout.
         */
        std::array<std::int64_t, NativeQuantisedFusedRowsPlan::capacity + 1> first_task{};
        std::array<std::int64_t, NativeQuantisedFusedRowsPlan::capacity> member_tasks{};
        for (int p = 0; p < count; ++p)
        {
            member_tasks[p] = panels[p] ? panels[p]->taskCount() : batches[p]->taskCount();
            first_task[p + 1] = first_task[p] + member_tasks[p];
        }
        if (const auto observe = nativeNEONFusedLaunchObserver().load(std::memory_order_acquire))
            observe(descriptors, count, plan, member_tasks, dot);
        const std::int64_t total = first_task[count];
        if (!llaminar::v2::beginWorkshare(total > 0)) return true;
        auto pooled = [&]<multi_scale::NEONByteDot Instruction>() {
            auto workshare = [&] {
#pragma omp for schedule(dynamic, 1)
                for (std::int64_t task = 0; task < total; ++task)
                {
                    int p = 0;
                    while (task >= first_task[p + 1]) ++p;
                    if (panels[p]) panels[p]->template runTask<Instruction>(task - first_task[p]);
                    else batches[p]->template runTask<Instruction>(task - first_task[p]);
                }
            };
            OMP_WORKSHARE_REGION(workshare);
        };
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
        if (dot == multi_scale::NEONByteDot::I8MM)
        {
            ARMCPUCapabilities::native().require(ARMCPUFeature::DotProd);
            ARMCPUCapabilities::native().require(ARMCPUFeature::IntegerMatMul);
            pooled.template operator()<multi_scale::NEONByteDot::I8MM>();
            return true;
        }
#endif
#if defined(__ARM_FEATURE_DOTPROD)
        if (dot == multi_scale::NEONByteDot::DotProd)
        {
            ARMCPUCapabilities::native().require(ARMCPUFeature::DotProd);
            pooled.template operator()<multi_scale::NEONByteDot::DotProd>();
            return true;
        }
#endif
        if (dot != multi_scale::NEONByteDot::ASIMD)
            throw std::invalid_argument("Native ARM projection instruction is unknown or outside this compiler envelope");
        pooled.template operator()<multi_scale::NEONByteDot::ASIMD>();
        return true;
    }

    /** @brief Adapt serial shared-input descriptors into the same native fused authority.
     * @param input Complete retained shared Q8 K row.
     * @param descriptors Complete retained output/source members.
     * @param partial_storage Existing ABI bank, unused on ARM.
     * @param count Positive bounded member count.
     * @param isa_path Explicit native or automatic ISA.
     * @param schedule_override Physical N ownership candidate.
     */
    inline void gemv_native_quantised_fused_preq(const Q8_1Block *input, const FusedGemvDesc *descriptors,
        std::span<float> partial_storage, int count, ISAPath isa_path = ISAPath::AUTO,
        DecodeSchedulePolicy schedule_override = DecodeSchedulePolicy::Auto)
    {
        if (!descriptors || count <= 0 || count > NativeQuantisedFusedRowsPlan::capacity)
            throw std::invalid_argument("Native ARM fused M1 requires complete bounded members");
        std::array<FusedVerifierRowsDesc, NativeQuantisedFusedRowsPlan::capacity> members{};
        for (int p = 0; p < count; ++p)
        {
            const auto &d = descriptors[p];
            members[p] = {.packed = d.packed, .output = d.output, .bias = d.bias, .N = d.N, .ldc = d.N,
                .decode_schedule = schedule_override, .policy_n = d.policy_n};
        }
        if (!descriptors[0].packed) throw std::invalid_argument("Native ARM fused M1 has no prepared source");
        (void)gemm_native_quantised_fused_verifier_rows_preq(input, members.data(), partial_storage, count, 1,
            descriptors[0].packed->blocks_per_row, isa_path);
    }

    /** @brief Adapt independent expert inputs into the same native fused authority.
     * @param descriptors Members with original retained input pointers.
     * @param partial_storage Existing ABI bank, unused on ARM.
     * @param count Positive bounded member count.
     * @param isa_path Explicit native or automatic ISA.
     * @param schedule_override Physical N ownership candidate.
     */
    inline void gemv_fused_multi_input_preq(const FusedGemvMultiInputDesc *descriptors,
        std::span<float> partial_storage, int count, ISAPath isa_path = ISAPath::AUTO,
        DecodeSchedulePolicy schedule_override = DecodeSchedulePolicy::Auto)
    {
        if (!descriptors || count <= 0 || count > NativeQuantisedFusedRowsPlan::capacity)
            throw std::invalid_argument("Native ARM fused expert M1 requires complete bounded members");
        std::array<FusedVerifierRowsDesc, NativeQuantisedFusedRowsPlan::capacity> members{};
        for (int p = 0; p < count; ++p)
        {
            const auto &d = descriptors[p];
            members[p] = {.packed = d.packed, .output = d.output, .N = d.N, .ldc = d.N, .input = d.A_q8,
                .decode_schedule = schedule_override};
        }
        if (!descriptors[0].packed) throw std::invalid_argument("Native ARM expert M1 has no prepared source");
        (void)gemm_native_quantised_fused_verifier_rows_preq(nullptr, members.data(), partial_storage, count, 1,
            descriptors[0].packed->blocks_per_row, isa_path);
    }
} // namespace llaminar2::cpu::native_quantised
