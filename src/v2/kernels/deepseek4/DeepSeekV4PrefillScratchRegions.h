/**
 * @file DeepSeekV4PrefillScratchRegions.h
 * @brief Typed workspace-alias region shared by the chunk-local DeepSeek-V4 prefill planes.
 *
 * Every member of this region is a participant-local prefill scratch plane
 * whose [first write, last read] interval lies inside exactly one captured
 * node of the strictly serial per-layer chain (d51/SEPARATE-LAUNCHES.md order,
 * one exact non-null capture stream per card):
 *   - `dsv4_prefill_ingress_split_bf16`      counted ingress node
 *   - `dsv4.prefill.decoded_kv`              counted attention node
 *   - `dsv4_prefill_output_split_bf16`       counted Wo node
 *   - `dsv4_prefill_post_rounded_bf16`       counted post node (router segment)
 * The canonical FP32 `moe_prefill_gate` is LIVE in the counted post as the
 * FP32 compact-Down operand and is read by the final fold
 * (MoEIntermediateShardPipeline.cpp:365-377, CUDAMoEKernelExecution.cpp:77,82,
 * Program.cuh:151) — its interval starts in the grouped phases, strictly after
 * the cooperative grid.sync() that retires the router scratch
 * (Prefix.cuh:126), so every plane above ends before the gate becomes live.
 * Decode and verifier participants run after the prefill family on the same
 * event-ordered stream, so this region never overlaps live bytes.
 *
 * Grouped BF16 activation also retires before compact Down writes the gate.
 * BF16 middle is live during both intervals and must not alias either bank.
 * Middle instead shares a separate region with the canonical floating Up
 * plane. The packed grouped member does not read or write that plane; other
 * members that do use it retire it within their own serial launches.
 */
#pragma once
#include "DeepSeekV4PrefillIngressWorkspace.h"
#include "DeepSeekV4PrefillOutputWorkspace.h"
#include "DeepSeekV4PrefillPostWorkspace.h"
#include "DeepSeekV4PrefillDecodedKV.h"
#include "execution/moe/MoEWorkspaceRequirements.h"

#include <cstdint>
#include <string>
#include <vector>

namespace llaminar2::deepseek4
{
    inline constexpr const char *kPrefillGateAnchor = MoEWorkspaceBuffers::PREFILL_GATE;

    /** @return Capture identity extended by the actual address bound for a scratch role. */
    [[nodiscard]] inline std::uint64_t mixPrefillScratchAddress(std::uint64_t signature, const void *address) noexcept
    {
        return (signature ^ reinterpret_cast<std::uintptr_t>(address)) * 1099511628211ull;
    }

    /** @return The complete alias set of the chunk-local prefill scratch region. */
    [[nodiscard]] inline std::vector<std::string> prefillLaunchScratchAliases()
    {
        return {kPrefillGateAnchor, kPrefillIngressSplitBank, kPrefillOutputSplitBank,
                kPrefillPostRoundedBank, kPrefillDecodedKVBank};
    }

    /** @brief Place the grouped-post activation and middle in disjoint components.
     * GateUp reads activation while writing middle; after its grid join, Down
     * reads middle while publishing compact Down into the retired activation's region.
     * Never add a cross-component alias: floating members use Up and Gate together.
     */
    inline void describeGroupedPostScratchLifetime(WorkspaceDescriptor &descriptor)
    {
        if (descriptor.name == kPrefillRoutedActivationBank)
            descriptor.alias_with = prefillLaunchScratchAliases();
        else if (descriptor.name == kPrefillRoutedMiddleBank)
            descriptor.alias_with = {MoEWorkspaceBuffers::PREFILL_UP};
    }
}
