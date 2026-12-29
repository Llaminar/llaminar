/**
 * @file CUDADeepSeekV4PrefillPostBindHelpers.cuh
 * @brief Shared packed-expert and dense-shared binders for prefill and draft post-attention TUs.
 */
#pragma once
#include "CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include "CUDADeepSeekV4PostAttentionBindHelpers.cuh"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"

namespace llaminar2::deepseek4::cuda
{
        /**
         * @brief Seal an exact local grouped expert work view.
         * @param b Prepared projection geometry and original graph arena banks.
         * @param counts, offsets Original expert-indexed data, with exactly `experts` descriptors addressable.
         * @param source Original token view (routed slots or shared token coordinates).
         * @param gate, up, down Original participant-local expert descriptor tables.
         * @param weights Existing original compact route weights, null for unweighted shared or a mapped raw F partial.
         * @param hiddenCodes, hiddenScales Admitted original per-token activation bank.
         * @param slots, experts, hidden Exact immutable slot/descriptor axes and original hidden width.
         */
        inline post_attention::NativeGroupedPostExperts bindPackedExperts(const PackedExpertPrefillBinding &b,
            const int *counts, const int *offsets, MoEGroupedSourceRows source,
            const DeviceNativeQuantisedMatrixDesc *gate, const DeviceNativeQuantisedMatrixDesc *up,
            const DeviceNativeQuantisedMatrixDesc *down, const float *weights, const std::int8_t *hiddenCodes,
            const float *hiddenScales, int slots, int experts, int hidden)
        {
            if (slots <= 0 || experts <= 0 || hidden <= 0 || b.intermediate <= 0 || b.intermediate % 32 ||
                !counts || !offsets || !gate || !up || !down || b.gateUpParts <= 0 || b.downParts <= 0)
                throw std::invalid_argument("DeepSeek-V4 post-attention has invalid original packed expert geometry");
            const auto directoryLayout = ::llaminar2::cuda::moe::GroupedImmaDirectoryStorage::forGeometry(slots, experts);
            const auto swiglu = static_cast<std::size_t>(slots) * b.intermediate;
            requirePostSpan(b.directory, directoryLayout.words(), "live expert directory");
            auto *const tiles = b.directory.data() + ::llaminar2::cuda::moe::GroupedImmaDirectoryStorage::kTileOffset;
            requirePostSpan(b.swigluCodes, swiglu, "SwiGLU codes");
            requirePostSpan(b.swigluScales, swiglu / 32u, "SwiGLU scales");
            requirePostSpan(b.output, static_cast<std::size_t>(slots) * hidden, "compact expert Down output");
            if (reinterpret_cast<std::uintptr_t>(b.swigluCodes.data()) % 16u)
                throw std::invalid_argument("DeepSeek-V4 resident expert SwiGLU codes require native 16-byte alignment");
            return {
                .groups = {counts, offsets, tiles, experts, slots},
                .live = {tiles, b.directory.data(), static_cast<unsigned>(directoryLayout.tileCapacity)},
                .gateUp = {hiddenCodes, hiddenScales, source, gate, up, b.swigluCodes.data(), b.swigluScales.data(),
                    b.intermediate, hidden, b.gateUpParts, b.activation.operandLimit()},
                .down = {b.swigluCodes.data(), b.swigluScales.data(), down, weights, b.output.data(),
                    hidden, b.intermediate, b.downParts},
            };
        }
        /**
         * @brief Authenticate the original shared FFN's native descriptors and serial K32 bank.
         * @param device Participant owning the projections and bound workspace.
         * @param s Original Gate/Up/Down sources, clamp and output banks.
         * @param rows,width Exact admitted row and model width geometry.
         * @param input Original normalized hidden bank.
         * @param combined,routed Separate result banks that must not alias shared Down.
         * @param fixedKDouble Counted device-only prefill on sm_90 selects the certified FP64
         *        fixed-K shared Gate/Up/Down policy; every other owner (colocated-CPU hosted
         *        prefill, the fixed draft) keeps the original FP32 chain.
         * @return Immutable shared projection operands for either local graph owner.
         */
        inline post_attention::NativeDenseSharedPrefill bindDenseSharedPrefill(DeviceId device, const DenseSharedPrefillBinding &s,
            int rows, int width, const float *input, const float *combined, const float *routed, bool fixedKDouble)
        {
            post_attention::NativeDenseSharedPrefill shared{};
            if (s.gate.columns <= 0 || s.gate.columns != s.up.columns || s.down.columns != width ||
                s.gate.output == s.up.output || s.down.output == s.gate.output || s.down.output == s.up.output ||
                s.down.output == combined || s.down.output == routed)
                throw std::invalid_argument("DeepSeek-V4 prefill lost its distinct original dense shared operands");
            shared.gateUp.input = input;
            shared.gateUp.reduction = static_cast<unsigned>(width);
            post_attention::wave::bindResidentProjection(shared.gateUp, device, s.gate.weights, s.gate.output, s.gate.columns, rows);
            post_attention::wave::bindResidentProjection(shared.gateUp, device, s.up.weights, s.up.output, s.up.columns, rows);
            shared.down.input = s.gate.output; // The Down leaf consumes both clamped operands via its own expression.
            shared.down.reduction = static_cast<unsigned>(s.gate.columns);
            post_attention::wave::bindResidentProjection(shared.down, device, s.down.weights, s.down.output, width, rows);
            shared.operandLimit = s.activation.operandLimit();
            if (fixedKDouble)
            {
                // Dense shared exists only under the counted row authority
                // (the exact verifier binds its native triplet instead).
                // Certified by the real KLD panel on device-only topologies only:
                // the colocated-CPU hosted lane failed the unchanged hosted gates.
                const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
                shared.gateUp.fixedKDouble =
                    deepseek4::deepSeekV4SharedFixedKSelected(fixedKDouble,
                        hardware.sm_major, hardware.sm_minor) && !shared.gateUp.packs;
                shared.down.fixedKDouble =
                    deepseek4::deepSeekV4SharedFixedKSelected(fixedKDouble,
                        hardware.sm_major, hardware.sm_minor) && !shared.down.packs;
            }
            if (shared.gateUp.packs || shared.down.packs)
            {
                const auto stride = std::max(shared.gateUp.packs ? width : 0, shared.down.packs ? s.gate.columns : 0);
                if (stride % 32 || reinterpret_cast<std::uintptr_t>(s.codes.data()) % 16u)
                    throw std::invalid_argument("DeepSeek-V4 dense shared prefill requires aligned original K32 scratch");
                const auto elements = static_cast<std::size_t>(rows) * stride;
                requirePostSpan(s.codes, elements, "dense shared K32 codes");
                requirePostSpan(s.scales, elements / 32u, "dense shared K32 scales");
                shared.bank = {s.codes.data(), s.scales.data()};
            }
            return shared;
        }

} // namespace llaminar2::deepseek4::cuda
