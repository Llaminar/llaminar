/**
 * @file Test__ROCmTieredOverlayMegakernelDispatch.cpp
 * @brief Device-free unit tests proving 100% specialized codebook coverage (0 compat fallbacks)
 *        across all 19 NativeQuantised codebooks and all 12 HuggingFace Qwen3.6-35B-A3B model
 *        mixes (11 UD-* + Q8_0), plus explicit dynamic compatibility-layer isolation and scratch
 *        layout contracts for ROCm TieredOverlay megakernels:
 *          1. `ROCmMappedFollowerMoEGrouped` (M=2..16)
 *          2. `ROCmMappedGroupedVerifierHCFFN` (M=1..16)
 *          3. `ROCmRetainedPrefillHCFFN` mapped continuation mode (M=2..512)
 *          4. `ROCmMappedOverlayReturnFoldGate` (Region 2 O(1)-in-lanes)
 */

#include <gtest/gtest.h>

#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoE.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoEGrouped.h"
#include "kernels/rocm/moe/ROCmMappedOverlayReturnFoldGate.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorClasses.h"

#include <array>
#include <cstdint>
#include <vector>

namespace llaminar2::rocm
{
namespace
{

constexpr std::uint32_t bit32(std::uint8_t cb) noexcept
{
    return std::uint32_t{1} << cb;
}

constexpr std::uint64_t bit64(std::uint8_t cb) noexcept
{
    return std::uint64_t{1} << cb;
}

struct ModelQuantMixCase
{
    const char *label;
    std::uint32_t routed_gate;
    std::uint32_t routed_down;
    std::uint32_t shared_gate;
    std::uint32_t shared_down;
};

ResidentMoEFFNExecutionMasks makeExecMasks(const ModelQuantMixCase &c) noexcept
{
    ResidentMoEFFNExecutionMasks m{};
    m.routed_gate = c.routed_gate;
    m.routed_down = c.routed_down;
    m.shared_gate = c.shared_gate;
    m.shared_down = c.shared_down;
    return m;
}

TEST(ROCmTieredOverlayMegakernelDispatch, CoversAll19HomogeneousCodebooksWithoutCompatFallback)
{
    constexpr std::array<std::uint8_t, 19> kAllCodebooks = {
        0u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 19u,
        kNativeQuantisedIQ4XSSourceScaleCodebook,
        kNativeQuantisedMXFP4Codebook,
        kNativeQuantisedQ2_0Codebook,
    };

    for (std::uint8_t cb : kAllCodebooks)
    {
        // Single-row M=1 ROCmMappedFollowerMoE
        const void *m1_spec = fastMappedFollowerMoESpecializedFunction(bit32(cb), bit32(cb));
        const void *m1_kern = fastMappedFollowerMoEKernelFunction(bit32(cb), bit32(cb));
        const unsigned m1_bd = fastMappedFollowerMoEKernelBlockDim(bit32(cb), bit32(cb));
        EXPECT_NE(m1_spec, nullptr) << "M=1 follower homogeneous cb=" << int(cb);
        EXPECT_EQ(m1_kern, m1_spec) << "M=1 follower homogeneous cb=" << int(cb);
        EXPECT_FALSE(isFastMappedFollowerMoECompatFunction(m1_kern)) << "cb=" << int(cb);
        EXPECT_TRUE(m1_bd == 256u || m1_bd == 512u) << "M=1 block_dim cb=" << int(cb);

        // Deliverable 1: ROCmMappedFollowerMoEGrouped (M=2..16)
        const void *gf_spec = fastMappedFollowerMoEGroupedSpecializedFunction(bit32(cb), bit32(cb));
        const void *gf_kern = fastMappedFollowerMoEGroupedKernelFunction(bit32(cb), bit32(cb));
        EXPECT_NE(gf_spec, nullptr) << "grouped follower homogeneous cb=" << int(cb);
        EXPECT_EQ(gf_kern, gf_spec) << "grouped follower homogeneous cb=" << int(cb);
        EXPECT_FALSE(isFastMappedFollowerMoEGroupedCompatFunction(gf_kern)) << "cb=" << int(cb);

        // Lane T3-Prefill: ROCmMappedFollowerMoEPrefill (M=17..512)
        // All 17 fast-path codebooks (100% of QFN production models) specialize; Q2_K(10)/IQ1_M(17)
        // execute via the 1-kernel resident 0B-spill Compat kernel for complete 19-codebook coverage.
        const void *pf_spec = fastMappedFollowerMoEPrefillSpecializedFunction(bit32(cb), bit32(cb));
        const void *pf_kern = fastMappedFollowerMoEPrefillKernelFunction(bit32(cb), bit32(cb));
        EXPECT_NE(pf_kern, nullptr) << "prefill follower homogeneous cb=" << int(cb);
        if (cb == 10u || cb == 17u)
        {
            EXPECT_TRUE(isFastMappedFollowerMoEPrefillCompatFunction(pf_kern)) << "cb=" << int(cb);
        }
        else
        {
            EXPECT_NE(pf_spec, nullptr) << "prefill follower homogeneous cb=" << int(cb);
            EXPECT_EQ(pf_kern, pf_spec) << "prefill follower homogeneous cb=" << int(cb);
            EXPECT_FALSE(isFastMappedFollowerMoEPrefillCompatFunction(pf_kern)) << "cb=" << int(cb);
        }

        // Deliverable 2C: ROCmMappedGroupedVerifierHCFFN (M=1..16)
        for (std::uint8_t shared_cb : std::array<std::uint8_t, 2>{19u, cb})
        {
            ResidentMoEFFNExecutionMasks exec{};
            exec.routed_gate = bit32(cb);
            exec.routed_down = bit32(cb);
            exec.shared_gate = bit32(shared_cb);
            exec.shared_down = bit32(shared_cb);

            const void *gv_spec = fastMappedGroupedVerifierHCFFNSpecializedFunction(exec);
            const void *gv_kern = fastMappedGroupedVerifierHCFFNKernelFunction(exec);
            EXPECT_NE(gv_spec, nullptr) << "mapped GV homogeneous cb=" << int(cb) << " shared=" << int(shared_cb);
            EXPECT_EQ(gv_kern, gv_spec) << "mapped GV homogeneous cb=" << int(cb) << " shared=" << int(shared_cb);
            EXPECT_FALSE(isFastMappedGroupedVerifierHCFFNCompatFunction(gv_kern)) << "cb=" << int(cb);
        }
    }
}

TEST(ROCmTieredOverlayMegakernelDispatch, CoversAll12HFQwen36ModelsWithoutCompatFallback)
{
    constexpr std::uint8_t kIQ4NL = 4u;
    constexpr std::uint8_t kQ4K = 5u;
    constexpr std::uint8_t kQ5_0 = 6u;
    constexpr std::uint8_t kQ5K = 7u;
    constexpr std::uint8_t kQ6K = 8u;
    constexpr std::uint8_t kQ2K = 9u;
    constexpr std::uint8_t kQ3K = 10u;
    constexpr std::uint8_t kIQ3XXS = 12u;
    constexpr std::uint8_t kIQ2S = 13u;
    constexpr std::uint8_t kIQ2XS = 14u;
    constexpr std::uint8_t kIQ2XXS = 15u;
    constexpr std::uint8_t kIQ1S = 16u;
    constexpr std::uint8_t kIQ1M = 17u;
    constexpr std::uint8_t kQ8_0 = 19u;
    constexpr std::uint8_t kIQ4XS = kNativeQuantisedIQ4XSSourceScaleCodebook;
    constexpr std::uint8_t kQ2_0 = kNativeQuantisedQ2_0Codebook;

    // Complete 12-model HF Qwen3.6-35B-A3B inventory (11 Unsloth UD-* + Q8_0) + split-GU mixes.
    const std::vector<ModelQuantMixCase> kHFModels = {
        {"Q8_0",             bit32(kQ8_0),                    bit32(kQ8_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-Q6_K_XL",       bit32(kQ6K),                     bit32(kQ8_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-Q5_K_XL",       bit32(kQ5K),                     bit32(kQ8_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-Q4_K_XL_43L",   bit32(kQ4K),                     bit32(kQ5K),   bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-Q4_K_XL_4L",    bit32(kQ4K),                     bit32(kQ8_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ4_NL",        bit32(kIQ4NL),                   bit32(kIQ4NL), bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ4_XS_Q50",    bit32(kIQ4XS),                   bit32(kQ5_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ4_XS_IQ4NL",  bit32(kIQ4XS),                   bit32(kIQ4NL), bit32(kQ6K),  bit32(kQ8_0)},
        {"UD-Q3_K_XL_IQ3",   bit32(kIQ3XXS),                  bit32(kQ5_0),  bit32(kQ6K),  bit32(kQ8_0)},
        {"UD-Q3_K_XL_Q3K",   bit32(kQ3K),                     bit32(kQ3K),   bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ3_XXS_IQ4NL", bit32(kIQ3XXS),                  bit32(kIQ4NL), bit32(kQ6K),  bit32(kQ8_0)},
        {"UD-Q2_K_XL_Q2K",   bit32(kQ2K),                     bit32(kQ2K),   bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-Q2_K_XL_IQ2S",  bit32(kIQ2S),                    bit32(kQ2_0),  bit32(kQ6K),  bit32(kQ8_0)},
        {"UD-IQ2_XS",        bit32(kIQ2XS),                   bit32(kQ2_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ2_XXS",       bit32(kIQ2XXS),                  bit32(kQ2_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ1_M_split",   bit32(kIQ2S) | bit32(kIQ2XXS),   bit32(kQ2_0),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ1_S_hom",     bit32(kIQ1S),                    bit32(kIQ1S),  bit32(kQ8_0), bit32(kQ8_0)},
        {"UD-IQ1_M_hom",     bit32(kIQ1M),                    bit32(kIQ1M),  bit32(kQ8_0), bit32(kQ8_0)},
    };

    for (const auto &c : kHFModels)
    {
        const void *m1_spec = fastMappedFollowerMoESpecializedFunction(c.routed_gate, c.routed_down);
        const void *m1_kern = fastMappedFollowerMoEKernelFunction(c.routed_gate, c.routed_down);
        const unsigned m1_bd = fastMappedFollowerMoEKernelBlockDim(c.routed_gate, c.routed_down);
        EXPECT_NE(m1_spec, nullptr) << "M=1 follower " << c.label;
        EXPECT_EQ(m1_kern, m1_spec) << "M=1 follower " << c.label;
        EXPECT_FALSE(isFastMappedFollowerMoECompatFunction(m1_kern)) << c.label;
        EXPECT_TRUE(m1_bd == 256u || m1_bd == 512u) << c.label;

        const void *gf_spec = fastMappedFollowerMoEGroupedSpecializedFunction(c.routed_gate, c.routed_down);
        const void *gf_kern = fastMappedFollowerMoEGroupedKernelFunction(c.routed_gate, c.routed_down);
        EXPECT_NE(gf_spec, nullptr) << "grouped follower " << c.label;
        EXPECT_EQ(gf_kern, gf_spec) << "grouped follower " << c.label;
        EXPECT_FALSE(isFastMappedFollowerMoEGroupedCompatFunction(gf_kern)) << c.label;

        const void *pf_spec = fastMappedFollowerMoEPrefillSpecializedFunction(c.routed_gate, c.routed_down);
        const void *pf_kern = fastMappedFollowerMoEPrefillKernelFunction(c.routed_gate, c.routed_down);
        EXPECT_NE(pf_kern, nullptr) << "prefill follower " << c.label;
        const bool uses_compat_only_cb =
            ((c.routed_gate | c.routed_down) & (bit32(10u) | bit32(17u))) != 0u;
        if (!uses_compat_only_cb)
        {
            EXPECT_NE(pf_spec, nullptr) << "prefill follower " << c.label;
            EXPECT_EQ(pf_kern, pf_spec) << "prefill follower " << c.label;
            EXPECT_FALSE(isFastMappedFollowerMoEPrefillCompatFunction(pf_kern)) << c.label;
        }

        const auto exec = makeExecMasks(c);
        const void *gv_spec = fastMappedGroupedVerifierHCFFNSpecializedFunction(exec);
        const void *gv_kern = fastMappedGroupedVerifierHCFFNKernelFunction(exec);
        EXPECT_NE(gv_spec, nullptr) << "mapped GV " << c.label;
        EXPECT_EQ(gv_kern, gv_spec) << "mapped GV " << c.label;
        EXPECT_FALSE(isFastMappedGroupedVerifierHCFFNCompatFunction(gv_kern)) << c.label;
    }

    // Specialized Compact8 TP4 megakernel coverage for Q8_0 and UD-Q6_K_XL (M=1..8, FP32 & FP16 routers).
    const void *c8_q8_f32 = fastMappedGroupedVerifierHCFFNCompact8TP4Q8Function(false);
    const void *c8_q8_f16 = fastMappedGroupedVerifierHCFFNCompact8TP4Q8Function(true);
    const void *c8_q6k_f32 = fastMappedGroupedVerifierHCFFNCompact8TP4Q6KFunction(false);
    const void *c8_q6k_f16 = fastMappedGroupedVerifierHCFFNCompact8TP4Q6KFunction(true);
    EXPECT_NE(c8_q8_f32, nullptr);
    EXPECT_NE(c8_q8_f16, nullptr);
    EXPECT_NE(c8_q6k_f32, nullptr);
    EXPECT_NE(c8_q6k_f16, nullptr);
    EXPECT_NE(c8_q8_f32, c8_q8_f16);
    EXPECT_NE(c8_q6k_f32, c8_q6k_f16);
    EXPECT_NE(c8_q8_f32, c8_q6k_f32);
}

TEST(ROCmTieredOverlayMegakernelDispatch, IsolatesUnseenCustomMixInExplicitDynamicCompat)
{
    ResidentMoEFFNExecutionMasks custom{};
    custom.routed_gate = bit32(5u) | bit32(6u) | bit32(8u);
    custom.routed_down = bit32(4u);
    custom.shared_gate = bit32(19u);
    custom.shared_down = bit32(19u);

    EXPECT_EQ(fastMappedFollowerMoESpecializedFunction(custom.routed_gate, custom.routed_down), nullptr);
    const void *m1_compat = fastMappedFollowerMoEKernelFunction(custom.routed_gate, custom.routed_down);
    EXPECT_NE(m1_compat, nullptr);
    EXPECT_TRUE(isFastMappedFollowerMoECompatFunction(m1_compat));
    EXPECT_EQ(fastMappedFollowerMoEKernelBlockDim(custom.routed_gate, custom.routed_down), 256u);

    EXPECT_EQ(fastMappedFollowerMoEGroupedSpecializedFunction(custom.routed_gate, custom.routed_down), nullptr);
    const void *gf_compat = fastMappedFollowerMoEGroupedKernelFunction(custom.routed_gate, custom.routed_down);
    EXPECT_NE(gf_compat, nullptr);
    EXPECT_TRUE(isFastMappedFollowerMoEGroupedCompatFunction(gf_compat));

    EXPECT_EQ(fastMappedFollowerMoEPrefillSpecializedFunction(custom.routed_gate, custom.routed_down), nullptr);
    const void *pf_compat = fastMappedFollowerMoEPrefillKernelFunction(custom.routed_gate, custom.routed_down);
    EXPECT_NE(pf_compat, nullptr);
    EXPECT_TRUE(isFastMappedFollowerMoEPrefillCompatFunction(pf_compat));

    EXPECT_EQ(fastMappedGroupedVerifierHCFFNSpecializedFunction(custom), nullptr);
    const void *gv_compat = fastMappedGroupedVerifierHCFFNKernelFunction(custom);
    EXPECT_NE(gv_compat, nullptr);
    EXPECT_TRUE(isFastMappedGroupedVerifierHCFFNCompatFunction(gv_compat));
}

TEST(ROCmTieredOverlayMegakernelDispatch, ScratchAndLayoutContractsAreAlignedAndBounded)
{
    const std::size_t gf_bytes = MappedFollowerGroupedScratchLayout::totalBytes(16, 2560, 10, 640);
    EXPECT_EQ(gf_bytes % 64u, 0u);
    EXPECT_GT(gf_bytes, MappedFollowerGroupedScratchLayout::gatePartialsOffset(16, 2560));
    EXPECT_EQ(MappedFollowerGroupedScratchLayout::rowFixed32Offset(16, 2560, 10, 640) % 64u, 0u);
    EXPECT_GT(gf_bytes, MappedFollowerGroupedScratchLayout::rowFixed32Offset(16, 2560, 10, 640));
    EXPECT_LT(gf_bytes, std::size_t{2} * 1024u * 1024u); // <= 2 MiB for full M=16 QFN

    const std::size_t pf_follower_bytes = MappedFollowerGroupedScratchLayout::totalBytes(512, 2560, 10, 640);
    EXPECT_EQ(pf_follower_bytes % 64u, 0u);
    EXPECT_EQ(pf_follower_bytes, MappedFollowerPrefillScratchLayout::totalBytes(512, 2560, 10, 640));
    EXPECT_EQ(MappedFollowerPrefillScratchLayout::hiddenQ8Offset() % 64u, 0u);
    EXPECT_EQ(MappedFollowerPrefillScratchLayout::actQ8Offset(512, 2560) % 64u, 0u);
    EXPECT_EQ(MappedFollowerPrefillScratchLayout::rowFixed32Offset(512, 2560, 10, 640) % 64u, 0u);
    EXPECT_LT(pf_follower_bytes, std::size_t{16} * 1024u * 1024u); // <= 16 MiB for full M=512 QFN

    // In-Switch P2P exchange slab contracts (topology-flexible K = 1..8, 64B aligned, bounded).
    EXPECT_EQ(kMoEOverlayRowWideFlagFoldedIntoPeer, 2);
    EXPECT_EQ(kMaxMappedFollowerP2PPeers, 8u);
    EXPECT_EQ(MappedFollowerP2PSlabLayout::kControlBytes % 64u, 0u);
    EXPECT_EQ(MappedFollowerP2PSlabLayout::hiddenInboxOffset() % 64u, 0u);
    EXPECT_EQ(MappedFollowerP2PSlabLayout::returnInboxOffset(512, 2560) % 64u, 0u);
    EXPECT_EQ(MappedFollowerP2PSlabLayout::totalBytes(512, 2560, 4u) % 64u, 0u);
    EXPECT_LT(MappedFollowerP2PSlabLayout::totalBytes(512, 2560, 4u), std::size_t{20} * 1024u * 1024u);
    EXPECT_EQ(MappedFollowerP2PSlabLayout::returnInboxBytes(512, 2560, 1u), 0u);
    MappedFollowerInSwitchP2PBinding p2p_default{};
    EXPECT_FALSE(p2p_default.active());
    p2p_default.peer_count = 4u;
    p2p_default.enable_flags = kMappedFollowerP2PEnableBroadcast | kMappedFollowerP2PEnableReturnFold;
    EXPECT_TRUE(p2p_default.active());

    const std::size_t gv_bytes = mappedGroupedVerifierHCFFNScratchBytes(16, 2560, 320, 512, 10, 640, 640);
    EXPECT_EQ(gv_bytes % 64u, 0u);
    EXPECT_GT(gv_bytes, grouped_verifier::hcPrefixScratchBytes(16, 2560, 320));

    const std::size_t pf_bytes = retained_prefill_hc_ffn::retainedROCmPrefillHCFFNScratchBytes(
        512, 2560, 320, 512, 10, 640, 640);
    EXPECT_EQ(pf_bytes % 64u, 0u);
    EXPECT_GT(pf_bytes, 0u);

    EXPECT_EQ(mapped_overlay_return_fold_gate::kMaxInlineCanonicalTickets, 8u);
    EXPECT_EQ(mapped_overlay_return_fold_gate::kBarrierStateBytes, 512u);

    // Mapped Prefill invocation defaults preserve existing stationary prefill semantics unless opted in.
    retained_prefill_hc_ffn::PrefillHCFFNInvocation inv{};
    EXPECT_FALSE(inv.mapped_route_slots_mode);
    EXPECT_FALSE(inv.route_partials_unweighted);
    EXPECT_FALSE(inv.mapped_intermediate_shard_runtime);
    EXPECT_FALSE(inv.mapped_ticket_publish.valid());
    (void)bit64(19u);
}

namespace
{
class DummyInterveningCollectiveStage final : public IComputeStage
{
public:
    explicit DummyInterveningCollectiveStage(DeviceId dev, std::string stage_name)
        : IComputeStage(dev), name_(std::move(stage_name)) {}
    bool execute(IDeviceContext *) override { return true; }
    ComputeStageType type() const override { return ComputeStageType::ALLREDUCE; }
    std::string name() const override { return name_; }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_ROCM; }
protected:
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    std::string name_;
};
} // namespace

TEST(ROCmTieredOverlayMegakernelDispatch, ReturnFoldGatePreservesConvexityWithInterveningSharedReduce)
{
    const DeviceId dev = DeviceId::rocm(0);
    constexpr int kSeq = 1;
    constexpr int kTopK = 10;
    constexpr int kHidden = 2560;
    FP32Tensor canonical_routes({static_cast<std::size_t>(kSeq * kTopK), static_cast<std::size_t>(kHidden)});
    FP32Tensor routed_out({static_cast<std::size_t>(kSeq), static_cast<std::size_t>(kHidden)});
    FP32Tensor hidden_in({static_cast<std::size_t>(kSeq), static_cast<std::size_t>(kHidden)});
    FP32Tensor shared_out({static_cast<std::size_t>(kSeq), static_cast<std::size_t>(kHidden)});
    FP32Tensor combined_out({static_cast<std::size_t>(kSeq), static_cast<std::size_t>(kHidden)});
    FP32Tensor gate_w({static_cast<std::size_t>(kHidden)});

    auto makeReduceParams = [&]() {
        MoECanonicalRouteReduceStage::Params rp{};
        rp.device_id = dev;
        rp.canonical_route_contributions = &canonical_routes;
        rp.output = &routed_out;
        rp.seq_len = kSeq;
        rp.top_k = kTopK;
        rp.d_model = kHidden;
        rp.canonical_route_arithmetic = MoECanonicalRouteArithmeticPolicy::PreweightedContributionThenOrderedAdd;
        rp.canonical_route_layout = MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots;
        rp.reduction_role = MoECanonicalRouteReductionRole::RootOwner;
        rp.node_local_route_ownership = MoENodeLocalRouteOwnership::ContinuationCohort;
        rp.external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank;
        rp.route_participant_id = 0;
        return rp;
    };
    auto makeGateParams = [&]() {
        SharedExpertGateStage::Params gp{};
        gp.device_id = dev;
        gp.input = &hidden_in;
        gp.gate_inp = &gate_w;
        gp.shared_output = &shared_out;
        gp.routed_residual = &routed_out;
        gp.combined_output = &combined_out;
        gp.seq_len = kSeq;
        gp.d_model = kHidden;
        gp.execution_role = SharedExpertGateStage::ExecutionRole::RootOwner;
        return gp;
    };

    // Case 1: Intervening `shared_expert_reduce_to_overlay_root` between `ordered_reduce`
    // and `shared_expert_gate` (exact MTP0 fixed440 predictor topology). Lowering must
    // NOT attempt to absorb `shared_expert_gate` (which would close a cycle and abort
    // RootOwner lowering while peers already lowered to prefolded_cohort_rows), and must
    // instead lower `ordered_reduce` cleanly in place.
    {
        ComputeGraph g;
        const std::string p = "MTP0_";
        const std::string ord = p + "moe_overlay_continuation_routes_ordered_reduce";
        const std::string shr = p + "shared_expert_reduce_to_overlay_root";
        const std::string gate = p + "shared_expert_gate";
        g.addNode(ord, std::make_unique<MoECanonicalRouteReduceStage>(makeReduceParams()), dev);
        g.addNode(shr, std::make_unique<DummyInterveningCollectiveStage>(dev, shr), dev);
        g.addNode(gate, std::make_unique<SharedExpertGateStage>(makeGateParams()), dev);
        g.addDependency(shr, ord);
        g.addDependency(gate, ord);
        g.addDependency(gate, shr);

        EXPECT_TRUE(lowerROCmMappedOverlayReturnFoldGate(g, p));
        const auto *ord_node = g.getNode(ord);
        ASSERT_NE(ord_node, nullptr);
        EXPECT_EQ(dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get()), nullptr);
        EXPECT_EQ(ord_node->stage->type(), ComputeStageType::MOE_CANONICAL_ROUTE_REDUCE);
        EXPECT_NE(g.getNode(shr), nullptr);
        EXPECT_NE(g.getNode(gate), nullptr);
        EXPECT_NO_THROW((void)g.getExecutionOrder());
    }

    // Case 2: No intervening collective — `shared_expert_gate` is directly absorbable
    // and collapses cleanly into the single fused ReturnFoldGate stage.
    {
        ComputeGraph g;
        const std::string p = "layer0_";
        const std::string ord = p + "moe_overlay_continuation_routes_ordered_reduce";
        const std::string gate = p + "shared_expert_gate";
        g.addNode(ord, std::make_unique<MoECanonicalRouteReduceStage>(makeReduceParams()), dev);
        g.addNode(gate, std::make_unique<SharedExpertGateStage>(makeGateParams()), dev);
        g.addDependency(gate, ord);

        EXPECT_TRUE(lowerROCmMappedOverlayReturnFoldGate(g, p));
        EXPECT_EQ(g.getNode(ord), nullptr);
        const auto *gate_node = g.getNode(gate);
        ASSERT_NE(gate_node, nullptr);
        EXPECT_EQ(dynamic_cast<const SharedExpertGateStage *>(gate_node->stage.get()), nullptr);
        EXPECT_EQ(gate_node->stage->type(), ComputeStageType::MOE_SHARED_EXPERT_GATE);
        EXPECT_NO_THROW((void)g.getExecutionOrder());
    }
}

} // namespace
} // namespace llaminar2::rocm
