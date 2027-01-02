/**
 * @file DeepSeekV4PrefillArithmetic.h
 * @brief Typed per-topology arithmetic policies of DeepSeek-V4 counted prefill waves.
 *
 * A policy names arithmetic that differs from the original FP32 chain and is
 * certified by the real frozen-history KLD panel only for the topologies that
 * select it. The graph owner chooses it from the admitted forward topology;
 * kernels never infer it from hardware or capacity alone.
 *
 * ONE authority for selection and durable identity: the pure functions below
 * are the rules the selector sites call (prefill output tiles, the post-attention
 * program, the ingress launch and the graph owner) AND the rules the prefix
 * fingerprint resolver composes. No second decision table exists; per-launch
 * facts (live row counts, packs, weight kind, row authority, draft mixing) stay
 * at the sites and enter the identity only as family-level contracts.
 */
#pragma once

#include "config/DeepSeekV4RoutedPrefillArithmetic.h"
#include "tensors/TensorType.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2::deepseek4
{
    /** @brief Graph owner's arithmetic policy for the prefill ingress projection waves. */
    enum class PrefillQueryArithmetic : std::uint8_t
    {
        OriginalFP32,             ///< Original resident FP32 chain (hosted lane, draft, verifier, decode).
        CountedHopperFixedKDouble, ///< FP64 fixed-K query tile; counted single-participant Hopper.
        CountedDenseTensorParallel ///< Split ingress on Hopper, original waves on other architectures.
    };

    /** @brief Participant-local post-attention boundary kind of one DeepSeek-V4 layer. */
    enum class PostAttentionBoundary : std::uint8_t
    {
        DeviceOnly,             ///< Resident complete-replica post program on the CUDA participant.
        ColocatedCPU,           ///< Serial colocated-CPU ticket: post program with hosted dispatch.
        LocalIntermediateShard  ///< Dense TP: local intermediate shard with explicit NCCL sums outside.
    };

    /** @brief Row authority of the forward whose arithmetic is certified. */
    enum class DeepSeekV4PrefillRowAuthority : std::uint8_t
    {
        CountedMainPrefill,  ///< Counted main-inference prefill rows (owner.count present).
        ExactVerifier        ///< Exact-verifier rows (fully active, no counted row owner).
    };
    // NOTE: no builder-config field identifies a draft-only config (the draft
    // forward role is the per-launch `!draftMixer` gate of the ingress launch;
    // the DSpark builder fields `cuda_prefill_tape_` and
    // `deepseek4::graphExtensionOrDefault(config_).verifier` both name the verifier family), so there
    // is NO Draft enumerator: draft lanes are covered by the config-level
    // family contract and are never claimed counted. Draft rows are never
    // archived; a draft family must be added if they ever are.

    /** @brief One resolved member of a prefill arithmetic role. */
    enum class DeepSeekV4PrefillMember : std::uint8_t
    {
        OriginalFP32,
        CountedHopperFixedKDouble,
        CountedHopperSplitOutput, ///< Dedicated BF16 Wo stage, whole-K FP32 accumulation.
        PreparedGeneralChain,  ///< Base-FFN prepared GEMM chain (no packed DSV4 post program).
        ExactVerifierTriplet,  ///< Exact-verifier native triplet (FP32 kept).
        CountedHopperSplitIngress, ///< All dense ingress roles; FP32 HC rounds original weights once.
    };

    /** @brief Whether this binary contains both dedicated sm_90a members. */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    inline constexpr bool kDeepSeekV4HopperSplitCompiled = true;
#else
    inline constexpr bool kDeepSeekV4HopperSplitCompiled = false;
#endif

    /** @brief Arithmetic of the compiled decoded member only; packed and decode members are unaffected. */
    enum class DecodedSparseQP : std::uint8_t { ThreeTerm, RoundedBF16 };

    /** @brief The one SM predicate of the counted fixed-K Hopper family. */
    constexpr bool deepSeekV4CountedHopperFixedKSelected(int sm_major, int sm_minor)
    {
        return sm_major == 9 && sm_minor == 0;
    }

    /** @brief Admission diagnostic for a Hopper device in a binary without the sm_90a members. */
    inline constexpr std::string_view kDeepSeekV4HopperSplitMissing =
        "DeepSeek V4: compute capability 9.0 needs the sm_90a Hopper prefill members, which this binary "
        "lacks; rebuild with an sm_90 CUDA target, CUDA >= 13.0 and CUTLASS >= 3.6";

    /**
     * @brief Whether a CUDA device of capability @p sm_major.@p sm_minor may run DeepSeek-V4.
     *
     * The published Hopper policy includes the sm_90a members. A binary without
     * them (old toolchain, or an architecture list without 90 that would reach
     * the device through PTX JIT) would run a different arithmetic family, so
     * admission rejects the device instead of substituting the original chain.
     */
    constexpr bool deepSeekV4DeviceAdmittedByBuild(bool hopper_split_compiled, int sm_major, int sm_minor)
    {
        return hopper_split_compiled || !deepSeekV4CountedHopperFixedKSelected(sm_major, sm_minor);
    }

    /** @brief Output role rule, as evaluated by the prefill output tiles. */
    constexpr bool deepSeekV4OutputFixedKSelected(bool count_present, int sm_major, int sm_minor)
    {
        return count_present && deepSeekV4CountedHopperFixedKSelected(sm_major, sm_minor);
    }

    /** @brief Counted Wo ownership derived from the graph's explicit FP32 sum. */
    enum class PrefillWoPlacement : std::uint8_t { LocalTensorParallel, WholeProjection };

    /** @brief Only a counted Hopper TP partial uses the RN-BF16 member. */
    constexpr DeepSeekV4PrefillMember deepSeekV4OutputArithmetic(bool count_present, PrefillWoPlacement placement,
        int sm_major, int sm_minor)
    {
        if (!deepSeekV4OutputFixedKSelected(count_present, sm_major, sm_minor))
            return DeepSeekV4PrefillMember::OriginalFP32;
        return kDeepSeekV4HopperSplitCompiled && placement == PrefillWoPlacement::LocalTensorParallel
            ? DeepSeekV4PrefillMember::CountedHopperSplitOutput
            : DeepSeekV4PrefillMember::CountedHopperFixedKDouble;
    }

    /** @brief Shared role rule, as evaluated by the post-attention program with its boundary fact. */
    constexpr bool deepSeekV4SharedFixedKSelected(bool device_only_boundary, int sm_major, int sm_minor)
    {
        return device_only_boundary && deepSeekV4CountedHopperFixedKSelected(sm_major, sm_minor);
    }

    /** @brief Query role rule, as evaluated by the ingress launch inside its policy and row gate. */
    constexpr bool deepSeekV4QueryFixedKSelected(
        PrefillQueryArithmetic arithmetic, int sm_major, int sm_minor)
    {
        return arithmetic == PrefillQueryArithmetic::CountedHopperFixedKDouble &&
            deepSeekV4CountedHopperFixedKSelected(sm_major, sm_minor);
    }

    /** @brief Graph-owner policy, also used by the pre-lookup identity resolver. */
    constexpr PrefillQueryArithmetic deepSeekV4QueryPrefillPolicy(PostAttentionBoundary boundary)
    {
        switch (boundary)
        {
        case PostAttentionBoundary::ColocatedCPU: return PrefillQueryArithmetic::OriginalFP32;
        case PostAttentionBoundary::LocalIntermediateShard:
            return kDeepSeekV4HopperSplitCompiled ? PrefillQueryArithmetic::CountedDenseTensorParallel
                                                 : PrefillQueryArithmetic::CountedHopperFixedKDouble;
        default: return PrefillQueryArithmetic::CountedHopperFixedKDouble;
        }
    }

    /** @brief Original projection representation before choosing a phase leaf. */
    enum class HopperIngressWeight : std::uint8_t { BF16, FP32, FP16, Packed, Unsupported };

    /** @brief Retained source codebooks with a canonical native Hopper leaf. */
    [[nodiscard]] constexpr bool isHopperIngressPackedSource(TensorType type) noexcept
    {
        switch (type)
        {
        case TensorType::Q4_0: case TensorType::Q4_1: case TensorType::Q4_K:
        case TensorType::Q5_0: case TensorType::Q5_1: case TensorType::Q5_K:
        case TensorType::Q6_K: case TensorType::Q3_K: case TensorType::Q2_K: case TensorType::Q2_0:
        case TensorType::IQ4_NL: case TensorType::IQ4_XS:
        case TensorType::IQ3_S: case TensorType::IQ3_XXS:
        case TensorType::IQ2_S: case TensorType::IQ2_XS: case TensorType::IQ2_XXS:
        case TensorType::IQ1_S: case TensorType::IQ1_M:
        case TensorType::Q8_0: case TensorType::Q8_1: case TensorType::Q8_K: case TensorType::MXFP4:
            return true;
        default: return false;
        }
    }

    [[nodiscard]] constexpr HopperIngressWeight hopperIngressSourceEncoding(TensorType type) noexcept
    {
        switch (type)
        {
        case TensorType::BF16: return HopperIngressWeight::BF16;
        case TensorType::FP32: return HopperIngressWeight::FP32;
        case TensorType::FP16: return HopperIngressWeight::FP16;
        default: return isHopperIngressPackedSource(type) ? HopperIngressWeight::Packed : HopperIngressWeight::Unsupported;
        }
    }

    /** @brief One architecture-family decision shared by cold admission, PMA and prefix identity. */
    constexpr bool deepSeekV4SplitIngressSelected(PrefillQueryArithmetic arithmetic, int sm_major, int sm_minor)
    {
        return kDeepSeekV4HopperSplitCompiled && arithmetic == PrefillQueryArithmetic::CountedDenseTensorParallel &&
            deepSeekV4CountedHopperFixedKSelected(sm_major, sm_minor);
    }

    /** @brief Typed facts the resolver needs; every field is available before the first lookup. */
    struct DeepSeekV4PrefillFacts
    {
        bool cuda = false;
        int sm_major = 0;
        int sm_minor = 0;
        PostAttentionBoundary boundary = PostAttentionBoundary::DeviceOnly;
        DeepSeekV4PrefillRowAuthority row_authority = DeepSeekV4PrefillRowAuthority::CountedMainPrefill;
        bool base_ffn = false; ///< No packed DSV4 post program (early-return family).
        CountedRoutedArithmetic routed_arithmetic = kDefaultCountedRoutedArithmetic;
    };

    /** @brief Immutable post arithmetic family shared by cold binding and pre-lookup identity. */
    enum class CountedPostArithmetic : std::uint8_t { Original, HopperTPRoundedRouter = 2 }; ///< Keep the captured router discriminator.

    /// One immutable arithmetic member is emitted in a backend image.
    inline constexpr auto kCountedPostInlineArithmetic = CountedPostArithmetic::HopperTPRoundedRouter;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr bool countedPostRoundsRouter(CountedPostArithmetic arithmetic)
    { return arithmetic == CountedPostArithmetic::HopperTPRoundedRouter; }

    constexpr CountedPostArithmetic deepSeekV4CountedPostArithmetic(const DeepSeekV4PrefillFacts &f)
    {
        return kDeepSeekV4HopperSplitCompiled && f.cuda && !f.base_ffn &&
            f.row_authority == DeepSeekV4PrefillRowAuthority::CountedMainPrefill &&
            f.boundary == PostAttentionBoundary::LocalIntermediateShard &&
            deepSeekV4CountedHopperFixedKSelected(f.sm_major, f.sm_minor)
            ? kCountedPostInlineArithmetic : CountedPostArithmetic::Original;
    }

    /** @brief Cold-resolved compute and selector pair; never carried in the original CUDA ABI. */
    enum class CountedRoutedPost : std::uint8_t { Original, HopperInlineExactQ8, HopperGroupedBF16 };

    constexpr bool hasGroupedRoutedPost(CountedRoutedPost member) noexcept
    {
        return member == CountedRoutedPost::HopperGroupedBF16;
    }
    inline constexpr unsigned kGroupedBF16PostThreads = 384;
    inline constexpr unsigned kGroupedBF16PostDynamicBytes = 200704; // three row images for the shared expert

    /** @brief Bound the resident grid by guaranteed work before the router has selected any experts.
     * Each live H4096 row supplies 1024 four-column lanes in the interior HC write or terminal
     * FP32 fold. Even a single row requires a full set of N256 shared Down tiles. All other
     * phases stride over their live tasks, including the as-yet-unknown expert directory.
     */
    [[nodiscard]]
#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned groupedPostLiveBlocks(unsigned rows, unsigned resident) noexcept
    {
        constexpr unsigned hidden = 4096, columnsPerCTA = 4 * kGroupedBF16PostThreads;
        constexpr unsigned downTiles = hidden / 256;
        if (!rows) return 0;
        const auto quads = (std::uint64_t{rows} * hidden + columnsPerCTA - 1) / columnsPerCTA;
        const auto useful = quads < downTiles ? downTiles : quads;
        return useful < resident ? static_cast<unsigned>(useful) : resident;
    }

    constexpr CountedRoutedPost deepSeekV4CountedRoutedPost(const DeepSeekV4PrefillFacts &f)
    {
        if (deepSeekV4CountedPostArithmetic(f) != kCountedPostInlineArithmetic)
            return CountedRoutedPost::Original;
        switch (f.routed_arithmetic)
        {
        case CountedRoutedArithmetic::ExactQ8: return CountedRoutedPost::HopperInlineExactQ8;
        case CountedRoutedArithmetic::GroupedBF16: return CountedRoutedPost::HopperGroupedBF16;
        }
        return CountedRoutedPost::Original;
    }

    inline constexpr std::string_view kDeepSeekV4InlineRouterValue = "counted-hopper-tp-mma-router-bf16-rn-whole-k-fp32-v1";
    inline constexpr std::string_view kDeepSeekV4OriginalRouterValue = "resident-bf16-router-fixed-order-fp32-v2";

    /** @brief Output member from the same rule the site calls (count present per row authority). */
    constexpr DeepSeekV4PrefillMember deepSeekV4OutputPrefillMember(const DeepSeekV4PrefillFacts &f)
    {
        if (!f.cuda || f.row_authority != DeepSeekV4PrefillRowAuthority::CountedMainPrefill)
            return DeepSeekV4PrefillMember::OriginalFP32; // no CUDA and ExactVerifier rows carry no counted owner.
        // The counted row authority supplies count_present = true; at the site
        // the per-launch owner.count pointer supplies it.
        const auto placement = !f.base_ffn && f.boundary == PostAttentionBoundary::LocalIntermediateShard
            ? PrefillWoPlacement::LocalTensorParallel : PrefillWoPlacement::WholeProjection;
        return deepSeekV4OutputArithmetic(true, placement, f.sm_major, f.sm_minor);
    }

    /** @brief Shared member: verifier triplet / base-FFN prepared chain / counted or original. */
    constexpr DeepSeekV4PrefillMember deepSeekV4SharedPrefillMember(const DeepSeekV4PrefillFacts &f)
    {
        if (f.row_authority == DeepSeekV4PrefillRowAuthority::ExactVerifier)
            return DeepSeekV4PrefillMember::ExactVerifierTriplet;
        if (f.base_ffn)
            return DeepSeekV4PrefillMember::PreparedGeneralChain;
        return deepSeekV4SharedFixedKSelected(
                   f.boundary != PostAttentionBoundary::ColocatedCPU, f.sm_major, f.sm_minor)
            ? DeepSeekV4PrefillMember::CountedHopperFixedKDouble
            : DeepSeekV4PrefillMember::OriginalFP32;
    }

    /** @brief Query member: same policy + rule functions the selector sites call. */
    constexpr DeepSeekV4PrefillMember deepSeekV4QueryPrefillMember(const DeepSeekV4PrefillFacts &f)
    {
        if (f.row_authority != DeepSeekV4PrefillRowAuthority::CountedMainPrefill)
            return DeepSeekV4PrefillMember::OriginalFP32;
        const auto policy = deepSeekV4QueryPrefillPolicy(f.boundary);
        if (deepSeekV4SplitIngressSelected(policy, f.sm_major, f.sm_minor))
            return DeepSeekV4PrefillMember::CountedHopperSplitIngress;
        return deepSeekV4QueryFixedKSelected(policy, f.sm_major, f.sm_minor)
            ? DeepSeekV4PrefillMember::CountedHopperFixedKDouble
            : DeepSeekV4PrefillMember::OriginalFP32;
    }

    /** @brief Field value name of one resolved role member (item i: arithmetic, never topology). */
    constexpr std::string_view deepSeekV4PrefillOutputValue(const DeepSeekV4PrefillMember member)
    {
        if (member == DeepSeekV4PrefillMember::CountedHopperSplitOutput)
            return {"counted-hopper-output-bf16-rn-whole-k-fp32-v4"};
        return member == DeepSeekV4PrefillMember::CountedHopperFixedKDouble
            ? std::string_view{"counted-hopper-bf16-fixed-k64-fp64-partitions-v2"}
            : std::string_view{"original-fp32-family-v2"};
    }

    constexpr std::string_view deepSeekV4PrefillSharedValue(
        const DeepSeekV4PrefillMember member, bool hosted_boundary)
    {
        switch (member)
        {
        case DeepSeekV4PrefillMember::CountedHopperFixedKDouble:
            return {"counted-hopper-bf16-fixed-k64-fp64-device-only-v2"};
        case DeepSeekV4PrefillMember::PreparedGeneralChain:
            return {"prepared-general-family-v2"};
        case DeepSeekV4PrefillMember::ExactVerifierTriplet:
            return {"exact-verifier-native-triplet-family-v2"};
        default:
            return hosted_boundary ? std::string_view{"original-fp32-colocated-cpu-family-v2"}
                                   : std::string_view{"original-fp32-family-v2"};
        }
    }

    constexpr std::string_view deepSeekV4PrefillQueryValue(
        const DeepSeekV4PrefillMember member, bool hosted_boundary)
    {
        // Preserve the historical field name for stable unaffected families.
        // This member authenticates every ingress role, including the query.
        if (member == DeepSeekV4PrefillMember::CountedHopperSplitIngress)
            return {"counted-hopper-ingress-bf16-rn-hc-bf16-rn-whole-k-fp32-v4"};
        if (member == DeepSeekV4PrefillMember::CountedHopperFixedKDouble)
            return {"counted-hopper-bf16-fixed-k64-fp64-v2"};
        return hosted_boundary ? std::string_view{"original-fp32-colocated-cpu-family-v2"}
                               : std::string_view{"original-fp32-family-v2"};
    }

    /** @brief ONE spelling of every valid family value (S8; used by the append authority). */
    constexpr bool deepSeekV4KnownPrefillArithmeticFamilyValue(std::string_view value)
    {
        return value == deepSeekV4PrefillOutputValue(DeepSeekV4PrefillMember::CountedHopperSplitOutput) ||
            value == deepSeekV4PrefillOutputValue(DeepSeekV4PrefillMember::CountedHopperFixedKDouble) ||
            value == deepSeekV4PrefillOutputValue(DeepSeekV4PrefillMember::OriginalFP32) ||
            value == deepSeekV4PrefillSharedValue(DeepSeekV4PrefillMember::CountedHopperFixedKDouble, false) ||
            value == deepSeekV4PrefillSharedValue(DeepSeekV4PrefillMember::PreparedGeneralChain, false) ||
            value == deepSeekV4PrefillSharedValue(DeepSeekV4PrefillMember::ExactVerifierTriplet, false) ||
            value == deepSeekV4PrefillSharedValue(DeepSeekV4PrefillMember::OriginalFP32, true) ||
            value == deepSeekV4PrefillSharedValue(DeepSeekV4PrefillMember::OriginalFP32, false) ||
            value == deepSeekV4PrefillQueryValue(DeepSeekV4PrefillMember::CountedHopperFixedKDouble, false) ||
            value == deepSeekV4PrefillQueryValue(DeepSeekV4PrefillMember::CountedHopperSplitIngress, false) ||
            value == deepSeekV4PrefillQueryValue(DeepSeekV4PrefillMember::OriginalFP32, true) ||
            value == deepSeekV4PrefillQueryValue(DeepSeekV4PrefillMember::OriginalFP32, false) ||
            value.rfind("mixed-v2:", 0) == 0;
    }


    /**
     * @brief Ordered-roster arithmetic contract: unanimous one value,
     * otherwise ``mixed-v2:`` + the per-participant values in roster order.
     * Symmetric across participants; device ordinals never enter the bytes.
     */
    inline std::string deepSeekV4RosterArithmeticContract(
        std::span<const std::string_view> ordered_values)
    {
        std::string result;
        if (ordered_values.empty())
            return result;
        bool unanimous = true;
        for (const auto value : ordered_values)
            unanimous = unanimous && value == ordered_values.front();
        if (unanimous)
            return std::string(ordered_values.front());
        result = "mixed-v2:";
        for (std::size_t index = 0; index < ordered_values.size(); ++index)
        {
            if (index)
                result.push_back(',');
            result.append(ordered_values[index]);
        }
        return result;
    }
    /** @brief Prefix identity of the compiled compressed Hopper TP replacement.
     * @details Unaffected rosters keep the previous fields byte-for-byte;
     * mixed CUDA rosters identify the unchanged ranks in TP order.
     */
    inline std::optional<std::string> deepSeekV4DecodedSparseQPFieldValue(std::span<const DeepSeekV4PrefillFacts> roster,
        DecodedSparseQP member, bool modelHasCompressedAttention)
    {
        if (member != DecodedSparseQP::RoundedBF16 || !modelHasCompressedAttention)
            return std::nullopt;
        bool applicable = false;
        std::vector<std::string_view> values;
        values.reserve(roster.size());
        for (const auto &f : roster)
        {
            if (!f.cuda) return std::nullopt;
            const bool usesDecoded = !f.base_ffn && f.row_authority == DeepSeekV4PrefillRowAuthority::CountedMainPrefill &&
                f.boundary == PostAttentionBoundary::LocalIntermediateShard && deepSeekV4CountedHopperFixedKSelected(f.sm_major, f.sm_minor);
            applicable |= usesDecoded;
            values.push_back(usesDecoded ? "counted-hopper-tp-compressed-rn-bf16-qp-ordered-f32-v1"
                                         : "sparse-three-term-qp-ordered-f32-v1");
        }
        if (!applicable) return std::nullopt;
        return deepSeekV4RosterArithmeticContract(values);
    }

    /** @brief Encode each selected counted routed family before the prefix-cache lookup.
     * Entirely unaffected rosters retain their existing key bytes.
     */
    inline std::optional<std::string> deepSeekV4PrefillRoutedArithmeticFieldValue(std::span<const DeepSeekV4PrefillFacts> roster)
    {
        std::vector<std::string_view> values;
        bool any = false;
        for (const auto &f : roster)
        {
            const auto member = deepSeekV4CountedRoutedPost(f);
            any |= hasGroupedRoutedPost(member);
            switch (member)
            {
            case CountedRoutedPost::HopperGroupedBF16:
                // Admission selects this entire arithmetic cohort together. The original
                // grouped-v1 used BF16 routed operands and FP32 residuals and reductions;
                // its archived states are incompatible even at identical bucket sizes.
                // Up to v2 layers without compressed keys summed their window in the scalar FP32 reader.
                values.push_back("counted-hopper-tp-q-e4m3-k128-sparse-bf16-hc-bf16-mxfp4-e4m3-down-bf16-"
                                 "ordered-f32-fused-wo-interior-ffn-native-bf16-sum-terminal-fp32-window-transposed-v4");
                break;
            case CountedRoutedPost::HopperInlineExactQ8:
                values.push_back("counted-hopper-tp-exact-q8-k32-routed-v1");
                break;
            case CountedRoutedPost::Original:
                values.push_back("original-routed-prefill-v1");
                break;
            }
        }
        if (!any) return std::nullopt;
        return deepSeekV4RosterArithmeticContract(values);
    }

    inline std::string deepSeekV4PrefillRouterArithmeticFieldValue(std::span<const DeepSeekV4PrefillFacts> roster)
    {
        bool any = false;
        std::vector<std::string_view> values;
        values.reserve(roster.size());
        for (const auto &f : roster)
        {
            if (!f.cuda) return {};
            const bool changed = countedPostRoundsRouter(deepSeekV4CountedPostArithmetic(f));
            any |= changed;
            values.push_back(changed ? kDeepSeekV4InlineRouterValue : kDeepSeekV4OriginalRouterValue);
        }
        return any ? deepSeekV4RosterArithmeticContract(values) : std::string{};
    }

    /**
     * @brief Compose the THREE legacy field roles for one admission family.
     * @param ordered_roster Facts in TP participant order (forRank(0..world-1));
     *        one entry for a single participant.
     * @return std::nullopt when the roster is empty or any participant is not
     * CUDA (the hook then appends nothing - CPU byte-identical behavior); else
     * the per-role field values: unanimous member name, or the ordered
     * ``mixed-v2:`` contract. The hosted flag is derived inside from the
     * boundary; the roster contract runs per role. This function is what the
     * fingerprint hook AND the device-free tests call.
     */
    inline std::optional<std::array<std::string, 3>> deepSeekV4PrefillArithmeticFieldValues(
        std::span<const DeepSeekV4PrefillFacts> ordered_roster)
    {
        if (ordered_roster.empty())
            return std::nullopt;
        for (const auto &facts : ordered_roster)
            if (!facts.cuda)
                return std::nullopt;
        const bool hosted =
            ordered_roster.front().boundary == PostAttentionBoundary::ColocatedCPU;
        const auto per_role = [&](auto member_of) -> std::string {
            std::vector<std::string_view> ordered;
            ordered.reserve(ordered_roster.size());
            for (const auto &facts : ordered_roster)
                ordered.push_back(member_of(facts));
            return deepSeekV4RosterArithmeticContract(ordered);
        };
        std::array<std::string, 3> values;
        values[0] = per_role([](const DeepSeekV4PrefillFacts &facts) {
            return deepSeekV4PrefillOutputValue(deepSeekV4OutputPrefillMember(facts));
        });
        values[1] = per_role([hosted](const DeepSeekV4PrefillFacts &facts) {
            return deepSeekV4PrefillSharedValue(deepSeekV4SharedPrefillMember(facts), hosted);
        });
        values[2] = per_role([hosted](const DeepSeekV4PrefillFacts &facts) {
            return deepSeekV4PrefillQueryValue(deepSeekV4QueryPrefillMember(facts), hosted);
        });
        return values;
    }


}
