/**
 * @file Test__LMHeadShadowAdmission.cpp
 * @brief Device-free unit tests for Track 70 Certified Q4_0_L2opt shadow geometry and PMA BOM admission.
 *
 * Verifies exact 256-byte-aligned single-slab memory accounting for Q8_0 and Q6_K
 * (both superblock-coded and per-block upper bound), symmetric multi-GPU terminal
 * admission under PhysicalMemoryAuthority headroom, clean Standard1Pass sealing on
 * tight-VRAM plans (e.g. 4xMI50 UD-Q6_K_XL ~85 MiB free), ReuseCertifiedCompleteSet
 * residency credit, and LLAMINAR_LM_HEAD_SHADOW_SCREEN=0 override behavior.
 */
#include "kernels/common/LMHeadShadowScreenContract.h"
#include "planning/LMHeadShadowAdmission.h"
#include "utils/DebugEnv.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2::test
{
namespace
{
    struct EnvRestoreGuard
    {
        const char *name;
        std::optional<std::string> prev;

        explicit EnvRestoreGuard(const char *env_name) : name(env_name)
        {
            if (const char *v = std::getenv(name))
                prev = v;
        }
        ~EnvRestoreGuard()
        {
            if (prev.has_value())
                setenv(name, prev->c_str(), 1);
            else
                unsetenv(name);
        }
        void set(const char *val)
        {
            setenv(name, val, 1);
        }
    };

    ModelMemoryProfile makeProfile(const std::string &lm_head_quant, int vocab_size, int d_model, int layers = 48)
    {
        ModelMemoryProfile profile;
        profile.n_layers = layers;
        profile.d_model = d_model;
        profile.vocab_size = vocab_size;
        TensorSizeInfo out;
        out.name = "output.weight";
        out.quant_type = lm_head_quant;
        profile.tensors.push_back(out);
        return profile;
    }

    std::vector<DevicePlanConfig> makeTP4ROCmDevices(
        int vocab_local,
        int layers,
        std::size_t total_per_gpu,
        PreparedWeightAdmission admission = PreparedWeightAdmission{})
    {
        std::vector<DevicePlanConfig> devs;
        for (int i = 0; i < 4; ++i)
        {
            DevicePlanConfig cfg;
            cfg.device = DeviceId::rocm(i);
            cfg.world_rank = 0;
            cfg.device_total_bytes = total_per_gpu;
            cfg.device_free_bytes = total_per_gpu;
            cfg.shard_index = i;
            cfg.total_shards = 4;
            cfg.first_layer = 0;
            cfg.last_layer = layers - 1;
            cfg.execution_role = DeviceExecutionMemoryRole::ContinuationGraph;
            cfg.prepared_weight_admission = admission;
            (void)vocab_local;
            devs.push_back(cfg);
        }
        return devs;
    }

    PhysicalMemoryPlan makeBaseTP4Plan(std::size_t total_per_gpu, std::size_t used_per_gpu)
    {
        PhysicalMemoryPlanBuilder b;
        for (int i = 0; i < 4; ++i)
        {
            PhysicalMemoryResource r;
            r.world_rank = 0;
            r.device = DeviceId::rocm(i);
            r.total_bytes = total_per_gpu;
            r.admission_available_bytes = total_per_gpu;
            b.add(r, PhysicalMemoryOwner::PrimaryModelWeights, used_per_gpu);
        }
        return b.build();
    }
} // namespace

TEST(LMHeadShadowAdmissionTest, SingleSlabGeometryAlignmentAndByteAccounting)
{
    // Slimmed Q4_0_L2opt shadow slab (no redundant row-major copy; Pass 2 reads resident block-major weights).
    // Q8_0 on 4xMI50 (vocab_local=62080, d_model=2560 -> 80 blocks/row)
    const auto g_q8 = computeLMHeadShadowMemoryGeometry(62080, 2560, kLMHeadShadowCodebookQ8_0, false, 0u);
    ASSERT_TRUE(g_q8.valid());
    EXPECT_EQ(g_q8.blocks_per_row, 80);
    EXPECT_EQ(g_q8.shadow_q4_qs_bytes, 62080ull * 80ull * 16ull);
    EXPECT_EQ(g_q8.shadow_q4_ds_bytes, 62080ull * 80ull * 2ull);
    EXPECT_EQ(g_q8.shadow_radii_bytes, 62080ull * 2ull);
    EXPECT_EQ(g_q8.off_shadow_qs % 256u, 0u);
    EXPECT_EQ(g_q8.off_shadow_ds % 256u, 0u);
    EXPECT_EQ(g_q8.off_shadow_radii % 256u, 0u);
    EXPECT_EQ(g_q8.total_device_bytes % 256u, 0u);
    // ~85.4 MiB/GPU total (Q4_0 shadow+radii only; down from ~246.3 MiB/GPU!)
    EXPECT_GT(g_q8.total_device_bytes, 84ull * 1024ull * 1024ull);
    EXPECT_LT(g_q8.total_device_bytes, 87ull * 1024ull * 1024ull);

    // Q6_K Coded vs PerBlock on 2x3090 (vocab_local=124160, d_model=2560 -> ~170.75 MiB/GPU, down from ~436/493 MiB!)
    const auto g_q6_coded = computeLMHeadShadowMemoryGeometry(124160, 2560, kLMHeadShadowCodebookQ6_K, true, 0u);
    const auto g_q6_pb = computeLMHeadShadowMemoryGeometry(124160, 2560, kLMHeadShadowCodebookQ6_K, false, 0u);
    const auto g_q8_tp2 = computeLMHeadShadowMemoryGeometry(124160, 2560, kLMHeadShadowCodebookQ8_0, false, 0u);
    ASSERT_TRUE(g_q6_coded.valid());
    ASSERT_TRUE(g_q6_pb.valid());
    ASSERT_TRUE(g_q8_tp2.valid());
    EXPECT_EQ(g_q6_coded.superblocks_per_row, 10);
    EXPECT_EQ(g_q6_coded.total_device_bytes, g_q6_pb.total_device_bytes);
    EXPECT_EQ(g_q6_coded.total_device_bytes, g_q8_tp2.total_device_bytes);
    EXPECT_GT(g_q8_tp2.total_device_bytes, 170ull * 1024ull * 1024ull);
    EXPECT_LT(g_q8_tp2.total_device_bytes, 172ull * 1024ull * 1024ull);

    // Ineligible codebook or non-multiple-of-32 K fails geometry; small N/K fails descriptor eligibility
    EXPECT_FALSE(computeLMHeadShadowMemoryGeometry(62080, 2560, /*Q4_K=*/5u, false, 0u).valid());
    EXPECT_FALSE(computeLMHeadShadowMemoryGeometry(62080, 2561, kLMHeadShadowCodebookQ8_0, false, 0u).valid());
    EXPECT_FALSE(computeLMHeadShadowMemoryGeometry(0, 2560, kLMHeadShadowCodebookQ8_0, false, 0u).valid());
    EXPECT_FALSE((LMHeadShadowSourceDescriptor{.N = 8192, .K = 2560, .native_codebook_id = kLMHeadShadowCodebookQ8_0}).eligible());
    EXPECT_FALSE((LMHeadShadowSourceDescriptor{.N = 62080, .K = 1024, .native_codebook_id = kLMHeadShadowCodebookQ8_0}).eligible());
    EXPECT_TRUE((LMHeadShadowSourceDescriptor{.N = 62080, .K = 2560, .native_codebook_id = kLMHeadShadowCodebookQ8_0}).eligible());
}

TEST(LMHeadShadowAdmissionTest, AdmitsWhenHeadroomFitsAndSealsStandard1PassWhenTight)
{
    EnvRestoreGuard env("LLAMINAR_LM_HEAD_SHADOW_SCREEN");
    env.set("1");

    constexpr std::size_t k32GiB = 32ull * 1024ull * 1024ull * 1024ull;
    const auto profile = makeProfile("Q8_0", 248320, 2560, 48);
    const auto devs = makeTP4ROCmDevices(62080, 48, k32GiB);

    // 1. UD-Q4_K_XL on 4xMI50: ~4.4 GiB free per GPU -> MUST admit CertifiedQ4_0L2Opt and bill PMA BOM.
    const auto roomy_plan = makeBaseTP4Plan(k32GiB, k32GiB - 4ull * 1024ull * 1024ull * 1024ull);
    const auto roomy_sel = selectLMHeadShadowAdmission(profile, devs, roomy_plan);
    EXPECT_EQ(roomy_sel.policy, LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt);
    EXPECT_TRUE(roomy_sel.physical_plan.fits());
    EXPECT_GT(roomy_sel.max_per_device_bytes, 84ull * 1024ull * 1024ull);
    EXPECT_LT(roomy_sel.max_per_device_bytes, 88ull * 1024ull * 1024ull);
    for (int i = 0; i < 4; ++i)
    {
        const auto *base_bom = roomy_plan.find({0, DeviceId::rocm(i)});
        const auto *new_bom = roomy_sel.physical_plan.find({0, DeviceId::rocm(i)});
        ASSERT_NE(base_bom, nullptr);
        ASSERT_NE(new_bom, nullptr);
        EXPECT_GT(new_bom->incrementalBytes(), base_bom->incrementalBytes());
        EXPECT_EQ(new_bom->incrementalBytes() - base_bom->incrementalBytes(), roomy_sel.max_per_device_bytes);
    }

    // 2. UD-Q6_K_XL on 4xMI50: ~85 MiB free per GPU (< 85.4 MiB slab + 0.5 MiB ws + 64 MiB margin) -> MUST cleanly seal Standard1Pass!
    const auto tight_plan = makeBaseTP4Plan(k32GiB, k32GiB - 85ull * 1024ull * 1024ull);
    const auto tight_sel = selectLMHeadShadowAdmission(profile, devs, tight_plan);
    EXPECT_EQ(tight_sel.policy, LMHeadShadowScreenPolicy::Standard1Pass);
    EXPECT_TRUE(tight_sel.physical_plan.fits());
    EXPECT_EQ(tight_sel.max_per_device_bytes, 0u);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(tight_sel.physical_plan.find({0, DeviceId::rocm(i)})->incrementalBytes(),
                  tight_plan.find({0, DeviceId::rocm(i)})->incrementalBytes());
    }

    // 3. Asymmetric VRAM (1 of 4 GPUs tight) -> symmetric Standard1Pass across ALL participants!
    {
        PhysicalMemoryPlanBuilder b;
        for (int i = 0; i < 4; ++i)
        {
            PhysicalMemoryResource r;
            r.world_rank = 0;
            r.device = DeviceId::rocm(i);
            r.total_bytes = k32GiB;
            r.admission_available_bytes = k32GiB;
            const std::size_t free_bytes = (i == 2) ? (100ull * 1024ull * 1024ull)
                                                    : (4ull * 1024ull * 1024ull * 1024ull);
            b.add(r, PhysicalMemoryOwner::PrimaryModelWeights, k32GiB - free_bytes);
        }
        const auto asym_sel = selectLMHeadShadowAdmission(profile, devs, b.build());
        EXPECT_EQ(asym_sel.policy, LMHeadShadowScreenPolicy::Standard1Pass);
    }

    // 4. Empty (disabled) admission request cleanly seals Standard1Pass without billing PMA.
    const auto disabled_sel = selectLMHeadShadowAdmission(LMHeadShadowAdmissionRequest{}, roomy_plan);
    EXPECT_EQ(disabled_sel.policy, LMHeadShadowScreenPolicy::Standard1Pass);
    EXPECT_EQ(disabled_sel.max_per_device_bytes, 0u);

    // 5. Ineligible LM head codebook (e.g. Q4_K) seals Standard1Pass cleanly.
    const auto q4k_profile = makeProfile("Q4_K", 248320, 2560, 48);
    const auto q4k_sel = selectLMHeadShadowAdmission(q4k_profile, devs, roomy_plan);
    EXPECT_EQ(q4k_sel.policy, LMHeadShadowScreenPolicy::Standard1Pass);

    // 6. ReuseCertifiedCompleteSet credits already-resident shadow slab and bills only incremental workspace.
    const auto reuse_devs = makeTP4ROCmDevices(62080, 48, k32GiB, PreparedWeightAdmission::ReuseCertifiedCompleteSet);
    const auto reuse_sel = selectLMHeadShadowAdmission(profile, reuse_devs, tight_plan);
    EXPECT_EQ(reuse_sel.policy, LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt);
    EXPECT_TRUE(reuse_sel.physical_plan.fits());
    for (int i = 0; i < 4; ++i)
    {
        const auto delta = reuse_sel.physical_plan.find({0, DeviceId::rocm(i)})->incrementalBytes() -
                           tight_plan.find({0, DeviceId::rocm(i)})->incrementalBytes();
        EXPECT_LT(delta, 2ull * 1024ull * 1024ull); // Only workspace (~0.5 MiB) is incremental.
    }

    // 7. TieredOverlay pre-reservation: seals CertifiedQ4_0L2Opt without double-billing PMA,
    //    and rejects pre-reservation when any terminal GPU overlaps a fallback tier allocator.
    {
        auto req = buildLMHeadShadowAdmissionRequest(profile, devs);
        ASSERT_TRUE(req.eligible());
        const std::vector<PhysicalMemoryAllocatorIdentity> cpu_fallback{{0, DeviceId::cpu()}};
        EXPECT_TRUE(lmHeadShadowParticipantsExcludeAllocators(req, cpu_fallback));
        EXPECT_TRUE(lmHeadShadowShouldPreReserveAheadOfOverlayExperts(req, cpu_fallback));
        const std::vector<PhysicalMemoryAllocatorIdentity> gpu_fallback{{0, DeviceId::rocm(2)}};
        EXPECT_FALSE(lmHeadShadowParticipantsExcludeAllocators(req, gpu_fallback));
        EXPECT_FALSE(lmHeadShadowShouldPreReserveAheadOfOverlayExperts(req, gpu_fallback));

        // Q6_K LMHead must NOT pre-empt greedy preferred-tier experts (already has fast 1-launch
        // coalesced Q6_K fused-argmax), yet still admits cleanly when post-quota headroom fits!
        const auto q6_profile = makeProfile("Q6_K", 248320, 2560, 48);
        const auto q6_req = buildLMHeadShadowAdmissionRequest(q6_profile, devs);
        ASSERT_TRUE(q6_req.eligible());
        EXPECT_TRUE(lmHeadShadowParticipantsExcludeAllocators(q6_req, cpu_fallback));
        EXPECT_FALSE(lmHeadShadowShouldPreReserveAheadOfOverlayExperts(q6_req, cpu_fallback));
        const auto q6_roomy = selectLMHeadShadowAdmission(q6_req, roomy_plan);
        EXPECT_EQ(q6_roomy.policy, LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt);

        // Pre-reserved plan already carries shadow BOM; sealing with pre_reserved_in_base_plan=true
        // must NOT double-bill PMA even if greedy expert fill subsequently consumes all remaining headroom!
        PhysicalMemoryPlanBuilder packed(roomy_sel.physical_plan);
        for (int i = 0; i < 4; ++i)
        {
            const auto *bom = roomy_sel.physical_plan.find({0, DeviceId::rocm(i)});
            ASSERT_NE(bom, nullptr);
            const std::size_t rem = bom->resource().admission_available_bytes - bom->incrementalBytes();
            packed.add(bom->resource(), PhysicalMemoryOwner::PrimaryModelWeights, rem); // 0 MiB headroom left!
        }
        const auto zero_headroom_plan = packed.build();
        ASSERT_TRUE(zero_headroom_plan.fits());

        req.pre_reserved_in_base_plan = true;
        const auto sealed = selectLMHeadShadowAdmission(req, zero_headroom_plan);
        EXPECT_EQ(sealed.policy, LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt);
        EXPECT_TRUE(sealed.physical_plan.fits());
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_EQ(sealed.physical_plan.find({0, DeviceId::rocm(i)})->incrementalBytes(),
                      zero_headroom_plan.find({0, DeviceId::rocm(i)})->incrementalBytes());
        }

        // Unbilled base_plan with pre_reserved_in_base_plan=true must safely refuse to seal!
        const auto unbilled = selectLMHeadShadowAdmission(req, roomy_plan);
        EXPECT_EQ(unbilled.policy, LMHeadShadowScreenPolicy::Standard1Pass);
    }
}

} // namespace llaminar2::test
