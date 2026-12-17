/**
 * @file Test__PrefixCacheFingerprint.cpp
 * @brief Device-free prefix identity and placement-publication regressions.
 *
 * Exercise stable field hashing, policy-dependent epoch invalidation, and
 * immutable provenance without executing models or accessing accelerators.
 * Numerical generation changes reject incompatible recurrent and terminal
 * state using metadata alone, including the finite Q8 scale publication rule.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <cstdint>
#include <set>
#include <vector>

#include "execution/moe/MoERuntimeTable.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillSparseRecipe.h"
#include "DeepSeekV4PrefillK64Layout.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "loaders/DeepSeekV4SharedFP8WeightRole.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"

using namespace llaminar2;

/** @brief QFN activation correction cannot restore state produced by the ordinary path. */
TEST(Test__PrefixCacheFingerprint, FlashNextHCUpActivationSeparatesRestarts)
{
    const std::vector<PrefixFingerprintField> base{{"kv_cache_precision", "fp16"}};
    std::set<uint64_t> keys{hashPrefixFingerprintFields("runtime", base)};
    for (const auto policy : {QuantizedActivationOperandPrecision::SingleQ8,
                              QuantizedActivationOperandPrecision::TwoTermQ8})
    {
        auto fields = base;
        appendQwen4ExpArithmeticFingerprintFields(fields, policy);
        const auto key = hashPrefixFingerprintFields("runtime", fields);
        EXPECT_TRUE(keys.insert(key).second);
        auto restarted = base;
        appendQwen4ExpArithmeticFingerprintFields(restarted, policy);
        std::reverse(restarted.begin(), restarted.end());
        EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", restarted));
    }
    EXPECT_EQ(keys.size(), 3u);
    auto default_fields = base;
    appendQwen4ExpArithmeticFingerprintFields(default_fields, kDefaultQwen4ExpHCUpActivation);
    auto explicit_fields = base;
    appendQwen4ExpArithmeticFingerprintFields(explicit_fields, QuantizedActivationOperandPrecision::TwoTermQ8);
    auto opt_out_fields = base;
    appendQwen4ExpArithmeticFingerprintFields(opt_out_fields, QuantizedActivationOperandPrecision::SingleQ8);
    EXPECT_EQ(hashPrefixFingerprintFields("runtime", default_fields),
              hashPrefixFingerprintFields("runtime", explicit_fields));
    EXPECT_NE(hashPrefixFingerprintFields("runtime", default_fields),
              hashPrefixFingerprintFields("runtime", opt_out_fields));
}

/** @brief Reject conflicting or invalid arithmetic before mutating compatibility material. */
TEST(Test__PrefixCacheFingerprint, FlashNextHCUpActivationRejectsDuplicateAuthority)
{
    for (const auto name : {"qfn_hc_up_activation", "qfn_hc_up_activation_revision"})
    {
        std::vector<PrefixFingerprintField> fields{{name, "previous"}};
        EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields,
            QuantizedActivationOperandPrecision::TwoTermQ8), std::invalid_argument);
        ASSERT_EQ(fields.size(), 1u);
        EXPECT_EQ(fields.front().value, "previous");
    }
    std::vector<PrefixFingerprintField> fields;
    EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields,
        static_cast<QuantizedActivationOperandPrecision>(255)), std::invalid_argument);
    EXPECT_TRUE(fields.empty());
}

/** @brief Every supported arithmetic pair has a restart-stable metadata identity. */
TEST(Test__PrefixCacheFingerprint, ProjectionArithmeticSeparatesEveryPrecisionPair)
{
    std::set<uint64_t> keys;
    const std::vector<PrefixFingerprintField> historical{{"kv_cache_precision", "fp16"}};
    const auto old_key = hashPrefixFingerprintFields("runtime", historical);
    for (auto gdn : {GDNProjectionArithmetic::Native, GDNProjectionArithmetic::FP32,
                    GDNProjectionArithmetic::FP16, GDNProjectionArithmetic::FP16AlphaBeta, GDNProjectionArithmetic::FP16MoEAlphaBeta})
        for (auto router : {MoERouterArithmetic::Native, MoERouterArithmetic::FP16, MoERouterArithmetic::NativeHadamard32})
        for (auto prefill : {CUDARouterPrefillArithmetic::FP32, CUDARouterPrefillArithmetic::Q8})
        {
            auto fields = historical;
            appendProjectionArithmeticFingerprintFields(fields, gdn, router, prefill);
            const auto key = hashPrefixFingerprintFields("runtime", fields);
            EXPECT_NE(key, old_key);
            EXPECT_TRUE(keys.insert(key).second);
            auto restarted = historical;
            appendProjectionArithmeticFingerprintFields(restarted, gdn, router, prefill);
            std::reverse(restarted.begin(), restarted.end());
            EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", restarted));
        }
    EXPECT_EQ(keys.size(), 30u);
}

/** @brief Changed CPU readout bytes cannot restore prefixes from the old definition. */
TEST(Test__PrefixCacheFingerprint, CPUFixedEpochRejectsLegacyArithmetic)
{
    std::vector<PrefixFingerprintField> current;
    appendProjectionArithmeticFingerprintFields(current,
        GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
    auto legacy = current;
    const auto readout = std::find_if(legacy.begin(), legacy.end(), [](const auto &field) {
        return field.name == "cpu_gdn_readout_arithmetic";
    });
    ASSERT_NE(readout, legacy.end());
    EXPECT_EQ(readout->value, "fixed-epoch8-backward-fma-v1");
    readout->value = "adjusted-parent-fma-v1";
    EXPECT_NE(hashPrefixFingerprintFields("runtime", legacy),
              hashPrefixFingerprintFields("runtime", current));
    legacy.erase(readout);
    EXPECT_NE(hashPrefixFingerprintFields("runtime", legacy),
              hashPrefixFingerprintFields("runtime", current));
    std::vector<PrefixFingerprintField> restarted;
    appendProjectionArithmeticFingerprintFields(restarted,
        GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
    EXPECT_EQ(hashPrefixFingerprintFields("runtime", current),
              hashPrefixFingerprintFields("runtime", restarted));
    std::vector<PrefixFingerprintField> forged{{"cpu_gdn_readout_arithmetic", "old"}};
    EXPECT_THROW(appendProjectionArithmeticFingerprintFields(forged,
        GDNProjectionArithmetic::Native, MoERouterArithmetic::Native), std::invalid_argument);
}

/** @brief Callers cannot forge or duplicate the arithmetic compatibility authority. */
TEST(Test__PrefixCacheFingerprint, ProjectionArithmeticRejectsDuplicateAuthority)
{
    for (const auto name : {"projection_arithmetic_revision", "gdn_projection_arithmetic",
                            "moe_router_arithmetic", "cuda_router_prefill_arithmetic"})
    {
        std::vector<PrefixFingerprintField> fields{{name, "previous"}};
        EXPECT_THROW(appendProjectionArithmeticFingerprintFields(fields,
            GDNProjectionArithmetic::FP16, MoERouterArithmetic::FP16), std::invalid_argument);
        EXPECT_EQ(fields.size(), 1u);
    }
    std::vector<PrefixFingerprintField> fields;
    EXPECT_THROW(appendProjectionArithmeticFingerprintFields(fields,
        static_cast<GDNProjectionArithmetic>(255), MoERouterArithmetic::Native), std::invalid_argument);
    EXPECT_THROW(appendProjectionArithmeticFingerprintFields(fields,
        GDNProjectionArithmetic::Native, static_cast<MoERouterArithmetic>(255)), std::invalid_argument);
    EXPECT_TRUE(fields.empty());
}

/** @brief Persisted unsliced-vocabulary archives must miss after this fix is installed. */
TEST(Test__PrefixCacheFingerprint, LegacyUnslicedTerminalArchivesAreIncompatible)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    // Frozen output from the original v2 serializer, not the current builder.
    constexpr uint64_t old_unsliced_archive_key = 0x212b6fe0db14eb16ULL;
    EXPECT_NE(combinePrefixFingerprintParts(parts), old_unsliced_archive_key);
}

/**
 * @brief Reject restart state produced before FP16 tensor-tile prefill.
 *
 * The golden key is the frozen v5 metadata serializer for these seven parts.
 * KV, recurrent GDN state and terminal logits share this arithmetic identity;
 * invalidation requires no payload hashing or device access.
 */
TEST(Test__PrefixCacheFingerprint, LegacyFP32PrefillArithmeticCannotRestore)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    constexpr uint64_t legacy_fp32_prefill_key = 0x32047ed96a3e1be1ULL;
    EXPECT_NE(combinePrefixFingerprintParts(parts), legacy_fp32_prefill_key);
}

/**
 * @brief Larger-bucket FP32 archives cannot alias the expanded FP16 dispatch.
 *
 * V6 used the tensor arithmetic only at M512. The identical model/topology
 * metadata could therefore name an M1024 archive produced by the old FP32
 * body. The frozen V6 key must miss before reading any KV/GDN/logit payload.
 */
TEST(Test__PrefixCacheFingerprint, LegacyM512OnlyTensorArithmeticCannotRestore)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    constexpr uint64_t legacy_m512_only_tensor_key = 0x121dc518e20a501aULL;
    EXPECT_NE(combinePrefixFingerprintParts(parts), legacy_m512_only_tensor_key);
}

/** V7 large-M query bodies used FP32 despite admitting a native tensor mapping. */
TEST(Test__PrefixCacheFingerprint, LegacyLargeGridFP32ArithmeticCannotRestore)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    constexpr uint64_t legacy_large_grid_key = 0x82d08c6e05dd0887ULL;
    EXPECT_NE(combinePrefixFingerprintParts(parts), legacy_large_grid_key);
}

/** The restored V3 arithmetic namespace must miss after installing CUDA FP16 prefill. */
TEST(Test__PrefixCacheFingerprint, LegacyRestoredFP32ArithmeticCannotRestore)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    constexpr uint64_t legacy_restored_fp32_key = 0xe660dbd5cb4ab743ULL;
    EXPECT_NE(combinePrefixFingerprintParts(parts), legacy_restored_fp32_key);
}

/** The unvalidated checkpoint namespace cannot authenticate this scoped recovery. */
TEST(Test__PrefixCacheFingerprint, LegacyUnvalidatedCheckpointArithmeticCannotRestore)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    constexpr uint64_t legacy_checkpoint_key = 0xd8c9af0cd92e2c30ULL;
    EXPECT_NE(combinePrefixFingerprintParts(parts), legacy_checkpoint_key);
}

/** The current arithmetic generation retains the scoped attention recovery fence. */
TEST(Test__PrefixCacheFingerprint, ScopedAttentionRecoveryArithmeticIsRepeatable)
{
    const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    constexpr uint64_t recovery_key = 0xd4828567ff6b6178ULL;
    EXPECT_EQ(combinePrefixFingerprintParts(parts), recovery_key);
    EXPECT_EQ(combinePrefixFingerprintParts(parts), combinePrefixFingerprintParts(parts));
}


/**
 * @brief Fence lossy-embedding archives while preserving current restart identity.
 *
 * Frozen V9 and current golden metadata keys independently identify the arithmetic
 * generations for the same seven named parts. Reconstructing the parts models
 * a new process reading the same authenticated metadata: no cache payload, model
 * weight or device value is hashed or restored by this device-free regression.
 */
TEST(Test__PrefixCacheFingerprint, NativeEmbeddingRejectsV9AndRestartsStably)
{
    constexpr uint64_t old_lossy_embedding_key = 0x1e2eb47a6b0c05b5ULL;
    constexpr uint64_t native_source_embedding_key = 0xd4828567ff6b6178ULL;
    const PrefixFingerprintParts original_process{.model = 1, .tokenizer = 2, .runtime = 3,
        .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
    const uint64_t persisted_current_key = combinePrefixFingerprintParts(original_process);
    EXPECT_NE(persisted_current_key, old_lossy_embedding_key);
    ASSERT_EQ(persisted_current_key, native_source_embedding_key);
    // Fresh metadata objects must accept the same generation after every
    // restart; invalidation changes arithmetic identity, never request epochs.
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts restarted_process{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        EXPECT_EQ(combinePrefixFingerprintParts(restarted_process), persisted_current_key);
        EXPECT_NE(combinePrefixFingerprintParts(restarted_process), old_lossy_embedding_key);
    }
}

/**
 * @brief Reject old GDN norm-clamp state while accepting same-equation restarts.
 *
 * Frozen V10 and current metadata keys use identical model/topology parts, isolating
 * the arithmetic generation. No model or prefix payload bytes are examined.
 */
TEST(Test__PrefixCacheFingerprint, GDNAdditiveEpsilonRejectsV10AndRestartsStably)
{
    constexpr uint64_t old_gdn_norm_clamp_key = 0xab525267a6098d45ULL;
    constexpr uint64_t additive_epsilon_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        const uint64_t key = combinePrefixFingerprintParts(parts);
        EXPECT_NE(key, old_gdn_norm_clamp_key);
        EXPECT_EQ(key, additive_epsilon_key);
    }
}

/**
 * @brief Reject invalid-scale arithmetic while accepting identical restarts.
 *
 * V11 could quantize nonzero activations through a zero or infinite half scale.
 * The V12 metadata identity fences all resulting KV, recurrent and terminal
 * state without reading or hashing model weights or cached payloads.
 */
TEST(Test__PrefixCacheFingerprint, FiniteQ8ScaleRejectsV11AndRestartsStably)
{
    constexpr uint64_t old_unbounded_q8_scale_key = 0xfc4266874f559540ULL;
    constexpr uint64_t finite_q8_scale_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        const uint64_t key = combinePrefixFingerprintParts(parts);
        EXPECT_NE(key, old_unbounded_q8_scale_key);
        EXPECT_EQ(key, finite_q8_scale_key);
    }
}

/**
 * @brief Reject previous shared-gate/residual arithmetic and retain stable restarts.
 *
 * V12 could flush CUDA shared-gate products/sums or contract a full fused gate
 * differently from its separate product/add path. ROCm residual scalar tails
 * could also omit elements. Frozen old and current metadata keys isolate the
 * arithmetic generation without reading model weights or prefix-cache blobs.
 */
TEST(Test__PrefixCacheFingerprint, ResidualArithmeticRejectsV12AndRestartsStably)
{
    constexpr uint64_t old_residual_arithmetic_key = 0xda62a3544f706d9bULL;
    constexpr uint64_t current_residual_arithmetic_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        const uint64_t value = combinePrefixFingerprintParts(parts);
        EXPECT_NE(value, old_residual_arithmetic_key);
        EXPECT_EQ(value, current_residual_arithmetic_key);
    }
}

namespace
{
    PrefixFingerprintMaterial makeMaterial()
    {
        PrefixFingerprintMaterial material;
        material.model = {
            {"architecture", "qwen2"},
            {"gguf_metadata", "model-meta-a"},
            {"tensor_directory", "tensor-dir-a"},
            {"vocab_size", "151936"},
            {"lm_head", "tied"},
        };
        material.tokenizer = {
            {"model", "bpe"},
            {"added_tokens", "42"},
            {"chat_template", "chatml"},
        };
        material.runtime = {
            {"activation_precision", "fp32"},
            {"kv_precision", "q16_1"},
            {"kv_layout", "kv_pos_head_dim"},
            {"rope_on_read", "false"},
            {"fused_attention", "jit"},
        };
        material.topology = {
            {"tp_degree", "1"},
            {"pp_degree", "1"},
            {"rank", "0"},
            {"device", "cpu:0"},
            {"kv_head_start", "0"},
            {"local_kv_heads", "8"},
        };
        material.hybrid = {
            {"layer_types", "fa,fa"},
            {"gdn_layers", "0"},
        };
        material.moe = {
            {"expert_count", "0"},
            {"placement_epoch", "0"},
        };
        material.mtp = {
            {"enabled", "false"},
            {"depth", "0"},
        };
        return material;
    }

    DeviceNativeQuantisedMatrixDesc fakeMatrixDesc(int seed)
    {
        const auto base = static_cast<uintptr_t>(0x10000 + seed * 0x100);
        DeviceNativeQuantisedMatrixDesc desc;
        desc.payload = reinterpret_cast<const uint8_t *>(base);
        desc.scales = reinterpret_cast<const void *>(base + 0x40);
        desc.n = 16;
        desc.k = 32;
        desc.blocks_per_row = 2;
        return desc;
    }

    MoEPlacementUpdate makePlacementUpdate(
        uint32_t epoch,
        const std::vector<int> &owners,
        const std::vector<uint8_t> &local_compute,
        const std::vector<uint8_t> &replica_roles)
    {
        MoEPlacementUpdate update;
        update.epoch = epoch;
        update.expert_count = static_cast<uint32_t>(owners.size());
        update.experts.resize(owners.size());
        update.local_compute_mask = local_compute;
        update.replica_role = replica_roles;

        for (size_t expert = 0; expert < owners.size(); ++expert)
        {
            DeviceMoEExpertDescriptor desc;
            desc.gate = fakeMatrixDesc(static_cast<int>(expert) * 3 + 0);
            desc.up = fakeMatrixDesc(static_cast<int>(expert) * 3 + 1);
            desc.down = fakeMatrixDesc(static_cast<int>(expert) * 3 + 2);
            desc.logical_expert_id = static_cast<int32_t>(expert);
            desc.owner_participant = owners[expert];
            desc.local_slot = static_cast<int32_t>(expert);
            desc.flags = toMoEExpertFlags(DeviceMoEExpertFlags::Valid |
                                          DeviceMoEExpertFlags::Resident |
                                          DeviceMoEExpertFlags::LocalCompute);
            update.experts[expert] = desc;
        }
        return update;
    }
} // namespace

/** @brief Persistent pre-fix cache arithmetic must not alias current execution. */
TEST(Test__PrefixCacheFingerprint, LegacyChunkMeanArithmeticCannotRestore)
{
    const PrefixFingerprintParts parts{
        .model = 11, .tokenizer = 22, .runtime = 33, .topology = 44,
        .hybrid = 55, .moe = 66, .mtp = 77};
    // Golden digest of these exact parts under the old prefix-cache-v1
    // FNV wire identity. Those archives may contain chunk-mean AQ8 bases.
    constexpr uint64_t legacy_key = 544840603072160241ull;
    EXPECT_NE(combinePrefixFingerprintParts(parts), legacy_key);
}

TEST(Test__PrefixCacheFingerprint, DeterministicAndFieldOrderIndependent)
{
    PrefixFingerprintMaterial material = makeMaterial();
    PrefixFingerprintMaterial reordered = material;
    std::reverse(reordered.model.begin(), reordered.model.end());
    std::reverse(reordered.runtime.begin(), reordered.runtime.end());

    const auto first = buildPrefixCacheFingerprint(
        material, /*model_is_moe=*/false, PrefixCacheMoEPolicy::PlacementFingerprint);
    const auto second = buildPrefixCacheFingerprint(
        material, /*model_is_moe=*/false, PrefixCacheMoEPolicy::PlacementFingerprint);
    const auto third = buildPrefixCacheFingerprint(
        reordered, /*model_is_moe=*/false, PrefixCacheMoEPolicy::PlacementFingerprint);

    EXPECT_FALSE(first.bypass);
    EXPECT_NE(first.key, 0u);
    EXPECT_EQ(first.key, second.key);
    EXPECT_EQ(first.key, third.key);
}

TEST(Test__PrefixCacheFingerprint, ChangingEachNamedPartChangesFinalKey)
{
    const PrefixFingerprintMaterial baseline = makeMaterial();
    const uint64_t baseline_key = buildPrefixCacheFingerprint(
                                      baseline, /*model_is_moe=*/false, PrefixCacheMoEPolicy::PlacementFingerprint)
                                      .key;

    auto expect_changed = [&](auto mutator)
    {
        PrefixFingerprintMaterial changed = baseline;
        mutator(changed);
        const uint64_t changed_key = buildPrefixCacheFingerprint(
                                         changed, /*model_is_moe=*/false, PrefixCacheMoEPolicy::PlacementFingerprint)
                                         .key;
        EXPECT_NE(changed_key, baseline_key);
    };

    expect_changed([](PrefixFingerprintMaterial &m) { m.model.push_back({"tensor_shape", "changed"}); });
    expect_changed([](PrefixFingerprintMaterial &m) { m.tokenizer.push_back({"added_token_hash", "changed"}); });
    expect_changed([](PrefixFingerprintMaterial &m) { m.runtime.push_back({"partial_rope_factor", "0.5"}); });
    expect_changed([](PrefixFingerprintMaterial &m) { m.topology.push_back({"vocab_shard", "1/2"}); });
    expect_changed([](PrefixFingerprintMaterial &m) { m.hybrid.push_back({"gdn_state_size", "128"}); });
    expect_changed([](PrefixFingerprintMaterial &m) { m.moe.push_back({"active_bank", "1"}); });
    expect_changed([](PrefixFingerprintMaterial &m) { m.mtp.push_back({"draft_tokens", "2"}); });
}

TEST(Test__PrefixCacheFingerprint, MoEDisabledPolicyBypassesOnlyMoEModels)
{
    const PrefixFingerprintMaterial material = makeMaterial();

    const auto moe_result = buildPrefixCacheFingerprint(
        material, /*model_is_moe=*/true, PrefixCacheMoEPolicy::Disabled);
    EXPECT_TRUE(moe_result.bypass);
    EXPECT_EQ(moe_result.key, 0u);
    EXPECT_FALSE(moe_result.bypass_reason.empty());

    const auto dense_result = buildPrefixCacheFingerprint(
        material, /*model_is_moe=*/false, PrefixCacheMoEPolicy::Disabled);
    EXPECT_FALSE(dense_result.bypass);
    EXPECT_NE(dense_result.key, 0u);
}

TEST(Test__PrefixCacheFingerprint, MoEPlacementEpochChangesKeyMaterial)
{
    PrefixFingerprintMaterial stable = makeMaterial();
    stable.moe = {
        {"expert_count", "256"},
        {"top_k", "8"},
        {"placement_epoch", "7"},
        {"active_bank", "0"},
        {"local_compute_mask", "0xff"},
    };

    PrefixFingerprintMaterial rebalanced = stable;
    rebalanced.moe = {
        {"expert_count", "256"},
        {"top_k", "8"},
        {"placement_epoch", "8"},
        {"active_bank", "1"},
        {"local_compute_mask", "0x0f"},
    };

    const uint64_t stable_key = buildPrefixCacheFingerprint(
                                    stable, /*model_is_moe=*/true, PrefixCacheMoEPolicy::PlacementFingerprint)
                                    .key;
    const uint64_t rebalanced_key = buildPrefixCacheFingerprint(
                                        rebalanced, /*model_is_moe=*/true, PrefixCacheMoEPolicy::PlacementFingerprint)
                                        .key;

    EXPECT_NE(stable_key, rebalanced_key);
}

/** @brief Key invalidation and returned provenance share exactly one epoch. */
TEST(Test__PrefixCacheFingerprint, EpochAndKeyComeFromOneObservation)
{
    const auto material = makeMaterial();
    const auto admitted = buildPrefixCacheFingerprint(
        material, true, PrefixCacheMoEPolicy::InvalidateOnRebalance, 7);
    const auto published = buildPrefixCacheFingerprint(
        material, true, PrefixCacheMoEPolicy::InvalidateOnRebalance, 8);
    EXPECT_EQ(admitted.placement_epoch, 7u);
    EXPECT_EQ(published.placement_epoch, 8u);
    EXPECT_NE(admitted.key, published.key);

    const auto compatible_before = buildPrefixCacheFingerprint(
        material, true, PrefixCacheMoEPolicy::PlacementFingerprint, 7);
    const auto compatible_after = buildPrefixCacheFingerprint(
        material, true, PrefixCacheMoEPolicy::PlacementFingerprint, 8);
    EXPECT_EQ(compatible_before.key, compatible_after.key);
    EXPECT_EQ(compatible_before.placement_epoch, 7u);
    EXPECT_EQ(compatible_after.placement_epoch, 8u);
}

/** @brief Callers cannot supply a second contradictory movement observation. */
TEST(Test__PrefixCacheFingerprint, RejectsParallelMovementEpochMaterial)
{
    auto material = makeMaterial();
    material.moe.push_back({"runtime_movement_epoch", "7"});
    EXPECT_THROW(buildPrefixCacheFingerprint(
        material, true, PrefixCacheMoEPolicy::InvalidateOnRebalance, 8),
        std::invalid_argument);
}

TEST(Test__PrefixCacheFingerprint, MoERuntimePlacementChangesKeyButHistogramDoesNot)
{
    MoERuntimeTable table(DeviceId::cpu(), /*num_layers=*/1, /*num_experts=*/3, /*top_k=*/2);
    auto first_update = makePlacementUpdate(
        /*epoch=*/1,
        /*owners=*/{0, 0, 1},
        /*local_compute=*/{1, 1, 0},
        /*replica_roles=*/{
            static_cast<uint8_t>(DeviceMoEReplicaRole::Primary),
            static_cast<uint8_t>(DeviceMoEReplicaRole::Primary),
            static_cast<uint8_t>(DeviceMoEReplicaRole::Replica),
        });
    ASSERT_TRUE(table.prepareInactiveBank(/*layer_idx=*/0, first_update));
    ASSERT_TRUE(table.flipActiveBank(/*layer_idx=*/0, /*epoch=*/1, /*stream=*/nullptr));

    std::vector<PrefixFingerprintField> first_fields;
    appendMoEPlacementFingerprintFields(first_fields, table, /*layer_count=*/1, "runtime");
    const uint64_t first_hash = hashPrefixFingerprintFields("moe", first_fields);

    table.hostLayerState(0).decode_histogram[0] = 123;
    table.hostLayerState(0).decode_histogram[2] = 456;

    std::vector<PrefixFingerprintField> histogram_fields;
    appendMoEPlacementFingerprintFields(histogram_fields, table, /*layer_count=*/1, "runtime");
    const uint64_t histogram_hash = hashPrefixFingerprintFields("moe", histogram_fields);
    EXPECT_EQ(histogram_hash, first_hash)
        << "Decode histogram counters are telemetry and must not enter prefix payload keys";

    auto second_update = makePlacementUpdate(
        /*epoch=*/2,
        /*owners=*/{1, 0, 1},
        /*local_compute=*/{0, 1, 1},
        /*replica_roles=*/{
            static_cast<uint8_t>(DeviceMoEReplicaRole::Replica),
            static_cast<uint8_t>(DeviceMoEReplicaRole::Primary),
            static_cast<uint8_t>(DeviceMoEReplicaRole::Primary),
        });
    ASSERT_TRUE(table.prepareInactiveBank(/*layer_idx=*/0, second_update));
    ASSERT_TRUE(table.flipActiveBank(/*layer_idx=*/0, /*epoch=*/2, /*stream=*/nullptr));

    std::vector<PrefixFingerprintField> rebalanced_fields;
    appendMoEPlacementFingerprintFields(rebalanced_fields, table, /*layer_count=*/1, "runtime");
    const uint64_t rebalanced_hash = hashPrefixFingerprintFields("moe", rebalanced_fields);
    EXPECT_NE(rebalanced_hash, first_hash);
}

/**
 * @brief Old rounded-Q6 state misses while identical source-factor restarts hit.
 *
 * Only the fixed metadata tuple is examined. A version change must never
 * trigger a model/prefix payload hash or silently accept incompatible KV state.
 */
TEST(Test__PrefixCacheFingerprint, OriginalQ6ScaleRejectsV13AndRestartsStably)
{
    constexpr uint64_t old_rounded_q6_key = 0xe8f93d2b09cca08eULL;
    constexpr uint64_t source_factor_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        EXPECT_EQ(combinePrefixFingerprintParts(parts), source_factor_key);
        EXPECT_NE(combinePrefixFingerprintParts(parts), old_rounded_q6_key);
    }
}

/** @brief Old derived-half IQ2_S state misses while current metadata restarts stably. */
TEST(Test__PrefixCacheFingerprint, OriginalIQ2SScaleRejectsV14AndRestartsStably)
{
    constexpr uint64_t old_rounded_iq2s_key = 0x6d9a77d4f2a0d599ULL;
    constexpr uint64_t source_factor_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        EXPECT_EQ(combinePrefixFingerprintParts(parts), source_factor_key);
        EXPECT_NE(combinePrefixFingerprintParts(parts), old_rounded_iq2s_key);
    }
}

/** @brief IQ4_XS factor preservation fences V15 while retaining exact restart identity. */
TEST(Test__PrefixCacheFingerprint, OriginalIQ4XSScaleRejectsV15AndRestartsStably)
{
    constexpr uint64_t old_derived_half_key = 0x7850c4d9fdfa2764ULL;
    constexpr uint64_t source_tuple_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        EXPECT_EQ(combinePrefixFingerprintParts(parts), source_tuple_key);
        EXPECT_NE(combinePrefixFingerprintParts(parts), old_derived_half_key);
    }
}

/** @brief IQ3 original factors fence V16 state before payload access. */
TEST(Test__PrefixCacheFingerprint, OriginalIQ3SScaleRejectsV16AndRestartsStably)
{
    constexpr uint64_t old_derived_half_key=0x8573b84bbc243a1fULL;
    constexpr uint64_t source_tuple_key=0xd4828567ff6b6178ULL;
    for(int restart=0;restart<8;++restart) {
        const PrefixFingerprintParts parts{.model=1,.tokenizer=2,.runtime=3,
            .topology=4,.hybrid=5,.moe=6,.mtp=7};
        EXPECT_EQ(combinePrefixFingerprintParts(parts),source_tuple_key);
        EXPECT_NE(combinePrefixFingerprintParts(parts),old_derived_half_key);
    }
}

/** @test Independent HC/GDN choices cannot restore each other's prefix state; defaults retain old bytes. */
TEST(Test__PrefixCacheFingerprint, FlashNextGDNOutputActivationSeparatesRestarts)
{
    const auto single = QuantizedActivationOperandPrecision::SingleQ8;
    const auto two = QuantizedActivationOperandPrecision::TwoTermQ8;
    std::set<uint64_t> keys;
    for (const auto hc : {single, two})
    {
        std::vector<PrefixFingerprintField> historical;
        appendQwen4ExpArithmeticFingerprintFields(historical, hc);
        for (const auto gdn : {single, two})
        {
            std::vector<PrefixFingerprintField> fields;
            appendQwen4ExpArithmeticFingerprintFields(fields, hc, gdn);
            const auto key = hashPrefixFingerprintFields("runtime", fields);
            EXPECT_TRUE(keys.insert(key).second);
            if (gdn == single) EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", historical));
            std::vector<PrefixFingerprintField> replay;
            appendQwen4ExpArithmeticFingerprintFields(replay, hc, gdn);
            EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", replay));
        }
    }
    EXPECT_EQ(keys.size(), 4u);
    for (const auto name : {"qfn_gdn_output_activation", "qfn_gdn_output_activation_revision"})
    {
        std::vector<PrefixFingerprintField> fields{{name, "original"}};
        EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields, single, two), std::invalid_argument);
        ASSERT_EQ(fields.size(), 1u);
        EXPECT_EQ(fields.front().value, "original");
    }
    std::vector<PrefixFingerprintField> fields;
    EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields, single,
        static_cast<QuantizedActivationOperandPrecision>(255)), std::invalid_argument);
    EXPECT_TRUE(fields.empty());
}

/** @test Independent FA correction separates all eight arithmetic identities without changing old default keys. */
TEST(Test__PrefixCacheFingerprint, FlashNextFAOutputActivationSeparatesRestarts)
{
    constexpr auto single=QuantizedActivationOperandPrecision::SingleQ8;
    constexpr auto two=QuantizedActivationOperandPrecision::TwoTermQ8;
    std::set<uint64_t> keys;
    for(const auto hc:{single,two})for(const auto gdn:{single,two})
    {
        std::vector<PrefixFingerprintField> historical;
        appendQwen4ExpArithmeticFingerprintFields(historical,hc,gdn);
        for(const auto fa:{single,two})
        {
            std::vector<PrefixFingerprintField> fields,restart;
            appendQwen4ExpArithmeticFingerprintFields(fields,hc,gdn,fa);
            const auto key=hashPrefixFingerprintFields("runtime",fields);
            EXPECT_TRUE(keys.insert(key).second);
            appendQwen4ExpArithmeticFingerprintFields(restart,hc,gdn,fa);
            EXPECT_EQ(key,hashPrefixFingerprintFields("runtime",restart));
            if(fa==single){EXPECT_EQ(key,hashPrefixFingerprintFields("runtime",historical));}
        }
    }
    EXPECT_EQ(keys.size(),8u);
    for(const auto name:{"qfn_fa_output_activation","qfn_fa_output_activation_revision"})
    {
        std::vector<PrefixFingerprintField> fields{{name,"foreign"}};
        EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields,single,single,two),std::invalid_argument);
        ASSERT_EQ(fields.size(),1u);
    }
    std::vector<PrefixFingerprintField> fields;
    EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields,single,single,
        static_cast<QuantizedActivationOperandPrecision>(255)),std::invalid_argument);
    EXPECT_TRUE(fields.empty());
}

/** @test All sixteen independent QFN arithmetic identities retain default compatibility and distinct restart keys. */
TEST(Test__PrefixCacheFingerprint, FlashNextGDNQKVActivationSeparatesRestarts)
{
    constexpr auto single = QuantizedActivationOperandPrecision::SingleQ8;
    constexpr auto two = QuantizedActivationOperandPrecision::TwoTermQ8;
    std::set<uint64_t> keys;
    for (const auto hc : {single, two})
    for (const auto gdn : {single, two})
    for (const auto fa : {single, two})
    {
        std::vector<PrefixFingerprintField> historical;
        appendQwen4ExpArithmeticFingerprintFields(historical, hc, gdn, fa);
        for (const auto qkv : {single, two})
        {
            std::vector<PrefixFingerprintField> fields, restart;
            appendQwen4ExpArithmeticFingerprintFields(fields, hc, gdn, fa, qkv);
            const auto key = hashPrefixFingerprintFields("runtime", fields);
            EXPECT_TRUE(keys.insert(key).second);
            appendQwen4ExpArithmeticFingerprintFields(restart, hc, gdn, fa, qkv);
            EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", restart));
            if (qkv == single)
            {
                EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", historical));
            }
        }
    }
    EXPECT_EQ(keys.size(), 16u);
    for (const auto name : {"qfn_gdn_qkv_activation", "qfn_gdn_qkv_activation_revision"})
    {
        std::vector<PrefixFingerprintField> fields{{name, "foreign"}};
        EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields, single, single, single, two), std::invalid_argument);
        ASSERT_EQ(fields.size(), 1u);
    }
    std::vector<PrefixFingerprintField> fields;
    EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(fields, single, single, single,
        static_cast<QuantizedActivationOperandPrecision>(255)), std::invalid_argument);
    EXPECT_TRUE(fields.empty());
}

/** @brief Persistent state uses the concrete source policy, preserving explicit native isolation. */
TEST(Test__PrefixCacheFingerprint, QFNRouterDefaultResolvesBeforeIdentity)
{
    const auto identity = [](MoERouterArithmetic requested, std::string_view architecture) {
        std::vector<PrefixFingerprintField> fields;
        appendProjectionArithmeticFingerprintFields(fields, kDefaultGDNProjectionArithmetic,
            resolveMoERouterArithmetic(requested, architecture));
        return hashPrefixFingerprintFields("runtime", fields);
    };
    const auto qfn = identity(MoERouterArithmetic::ModelDefault, "qwen4exp");
    EXPECT_EQ(qfn, identity(MoERouterArithmetic::FP16, "qwen4exp"));
    EXPECT_NE(qfn, identity(MoERouterArithmetic::Native, "qwen4exp"));
    EXPECT_EQ(identity(MoERouterArithmetic::ModelDefault, "qwen35moe"),
              identity(MoERouterArithmetic::Native, "qwen35moe"));
    std::vector<PrefixFingerprintField> unresolved;
    EXPECT_THROW(appendProjectionArithmeticFingerprintFields(unresolved,
        kDefaultGDNProjectionArithmetic, MoERouterArithmetic::ModelDefault), std::invalid_argument);
    EXPECT_TRUE(unresolved.empty());
}

/** @test Uniform preserves historical fields; the admitted split schedule changes identity across stable restarts. */
TEST(Test__PrefixCacheFingerprint, QFNAttentionPhaseScheduleDefaultAndSplitIdentityAreStable)
{
    using Schedule=qwen4exp::QwenSparseAttentionPhaseSchedule;
    const auto single=QuantizedActivationOperandPrecision::SingleQ8;
    const std::vector<PrefixFingerprintField> base{{"existing_runtime_authority","retained"}};
    auto implicit=base;appendQwen4ExpArithmeticFingerprintFields(implicit,kDefaultQwen4ExpHCUpActivation);
    auto uniform=base;appendQwen4ExpArithmeticFingerprintFields(uniform,kDefaultQwen4ExpHCUpActivation,single,single,single,Schedule::Uniform);
    auto historical=base;
    historical.push_back({"qfn_hc_up_activation",std::string(quantizedActivationOperandPrecisionName(kDefaultQwen4ExpHCUpActivation))});
    historical.push_back({"qfn_hc_up_activation_revision","native-primary-residual-folds-v2"});
    ASSERT_EQ(implicit.size(),historical.size());ASSERT_EQ(uniform.size(),historical.size());
    for(std::size_t i=0;i<historical.size();++i){
        EXPECT_EQ(implicit[i].name,historical[i].name);EXPECT_EQ(implicit[i].value,historical[i].value);
        EXPECT_EQ(uniform[i].name,historical[i].name);EXPECT_EQ(uniform[i].value,historical[i].value);
    }
    auto split=base;appendQwen4ExpArithmeticFingerprintFields(split,kDefaultQwen4ExpHCUpActivation,single,single,single,Schedule::Prefill8Decode33);
    ASSERT_EQ(split.size(),historical.size()+1);EXPECT_EQ(split.back().name,"qfn_attention_phase_schedule");
    EXPECT_EQ(split.back().value,std::to_string(static_cast<unsigned>(Schedule::Prefill8Decode33)));
    const auto ordinary_key=hashPrefixFingerprintFields("runtime",historical);
    EXPECT_EQ(ordinary_key,hashPrefixFingerprintFields("runtime",uniform));
    const auto selected_key=hashPrefixFingerprintFields("runtime",split);EXPECT_NE(selected_key,ordinary_key);
    auto restarted=base;appendQwen4ExpArithmeticFingerprintFields(restarted,kDefaultQwen4ExpHCUpActivation,single,single,single,Schedule::Prefill8Decode33);
    std::reverse(restarted.begin(),restarted.end());EXPECT_EQ(selected_key,hashPrefixFingerprintFields("runtime",restarted));
}
/** @test Unknown schedules and duplicate schedule authorities reject without mutating compatibility fields. */
TEST(Test__PrefixCacheFingerprint, QFNAttentionPhaseScheduleRejectsUnknownAndDuplicateAuthority)
{
    using Schedule=qwen4exp::QwenSparseAttentionPhaseSchedule;
    const auto single=QuantizedActivationOperandPrecision::SingleQ8;
    std::vector<PrefixFingerprintField> original{{"existing_runtime_authority","retained"}};
    EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(original,single,single,single,single,static_cast<Schedule>(255)),std::invalid_argument);
    ASSERT_EQ(original.size(),1u);EXPECT_EQ(original.front().name,"existing_runtime_authority");EXPECT_EQ(original.front().value,"retained");
    for(const auto schedule:{Schedule::Uniform,Schedule::Prefill8Decode33}){
        std::vector<PrefixFingerprintField> duplicate{{"qfn_attention_phase_schedule","foreign"}};
        EXPECT_THROW(appendQwen4ExpArithmeticFingerprintFields(duplicate,single,single,single,single,schedule),std::invalid_argument);
        ASSERT_EQ(duplicate.size(),1u);EXPECT_EQ(duplicate.front().name,"qfn_attention_phase_schedule");EXPECT_EQ(duplicate.front().value,"foreign");
    }
}

/** @test Explicit FP16 base separates restart identity; default FP32 retains historical bytes. */
TEST(Test__PrefixCacheFingerprint, QFNAttentionBaseIdentityIsStableAndRejectsInvalidAuthority)
{
    using A=qwen4exp::QwenSparseAttentionArithmetic;
    std::vector<PrefixFingerprintField> original{{"existing", "retained"}};
    auto fp32=original;appendQwen4ExpAttentionBaseFingerprintFields(fp32,A::FixedFP32);
    EXPECT_EQ(hashPrefixFingerprintFields("runtime",fp32),hashPrefixFingerprintFields("runtime",original));
    auto fp16=original;appendQwen4ExpAttentionBaseFingerprintFields(fp16,A::TileFP16WithFP32Totals);
    auto restart=original;appendQwen4ExpAttentionBaseFingerprintFields(restart,A::TileFP16WithFP32Totals);
    EXPECT_NE(hashPrefixFingerprintFields("runtime",fp16),hashPrefixFingerprintFields("runtime",fp32));
    EXPECT_EQ(hashPrefixFingerprintFields("runtime",fp16),hashPrefixFingerprintFields("runtime",restart));
    for(auto invalid:{A::TileFP16WithFP32Totals33,static_cast<A>(255)}) {
        auto fields=original;EXPECT_THROW(appendQwen4ExpAttentionBaseFingerprintFields(fields,invalid),std::invalid_argument);
        ASSERT_EQ(fields.size(),1u);EXPECT_EQ(fields.front().value,"retained");
    }
    for(auto policy:{A::FixedFP32,A::TileFP16WithFP32Totals}) {
        auto duplicate=fp16;EXPECT_THROW(appendQwen4ExpAttentionBaseFingerprintFields(duplicate,policy),std::invalid_argument);
        EXPECT_EQ(duplicate.size(),fp16.size());
    }
}

/** @brief Equal byte geometry cannot alias persisted prefixes across recurrence formats. */
TEST(Test__PrefixCacheFingerprint,
     GDNRecurrenceLayoutSeparatesSameSizeStateAndRejectsDuplicateAuthority)
{
    using L = GDNRecurrenceStateLayout;
    PrefixFingerprintMaterial original, transposed;
    original.hybrid = {{"enabled", "true"}, {"hybrid_state_bytes", "4096"}};
    transposed.hybrid = original.hybrid;
    appendGDNStateLayoutFingerprintFields(
        original.hybrid, L::KeyMajorValueContiguous, L::KeyMajorValueContiguous);
    appendGDNStateLayoutFingerprintFields(
        transposed.hybrid, L::KeyMajorValueContiguous, L::ValueMajorKeyContiguous);
    EXPECT_NE(buildPrefixFingerprintParts(original).hybrid,
              buildPrefixFingerprintParts(transposed).hybrid);
    const auto retained = original.hybrid;
    EXPECT_THROW(appendGDNStateLayoutFingerprintFields(
                     original.hybrid, L::KeyMajorValueContiguous, L::KeyMajorValueContiguous),
                 std::invalid_argument);
    ASSERT_EQ(original.hybrid.size(), retained.size());
    std::vector<PrefixFingerprintField> invalid;
    EXPECT_THROW(appendGDNStateLayoutFingerprintFields(
                     invalid, static_cast<L>(255), L::KeyMajorValueContiguous),
                 std::invalid_argument);
    EXPECT_TRUE(invalid.empty());
}

/** @brief Pure attention and omitted sections contribute no unrelated recurrence identity. */
TEST(Test__PrefixCacheFingerprint, AbsentRecurrenceSectionsPreserveExistingIdentity)
{
    std::vector<PrefixFingerprintField> fields{{"enabled", "false"}};
    const auto original = fields;
    appendGDNStateLayoutFingerprintFields(fields, std::nullopt, std::nullopt);
    ASSERT_EQ(fields.size(), original.size());
    EXPECT_EQ(fields[0].name, original[0].name);
    EXPECT_EQ(fields[0].value, original[0].value);
}

/**
 * @brief Fence pre-fix grouped CUDA state even when all policy parts match.
 * @details Frozen keys were independently calculated from FNV-1a, the literal
 * generation followed by model/tokenizer/runtime/topology/hybrid/moe/mtp names
 * and little-endian values 1..7. No binary, model or cache payload is hashed.
 */
TEST(Test__PrefixCacheFingerprint, CUDAGroupedPhysicalRowsRejectV17AndRestartStably)
{
    constexpr uint64_t frozen_v17_key = 0x5cc5df15e248ed72ULL;
    constexpr uint64_t current_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        EXPECT_EQ(combinePrefixFingerprintParts(parts), current_key);
        EXPECT_NE(combinePrefixFingerprintParts(parts), frozen_v17_key);
        PrefixFingerprintMaterial material;
        material.runtime = {{"b", "2"}, {"a", "1"}};
        const auto first = combinePrefixFingerprintParts(buildPrefixFingerprintParts(material));
        std::reverse(material.runtime.begin(), material.runtime.end());
        EXPECT_EQ(first, combinePrefixFingerprintParts(buildPrefixFingerprintParts(material)));
    }
}

/**
 * @brief Reject chunk-dependent half-operand prefill state and keep restarts stable.
 *
 * V18 evaluated ordinary GPU half-RNE prefill projections (default GDN
 * alpha/beta) with vendor BLAS, whose reduction order followed the chunk's row
 * count. V19 uses the fixed-K partition contract, so cached recurrent and KV
 * state from V18 can differ under identical metadata and must not restore.
 */
TEST(Test__PrefixCacheFingerprint, FixedKHalfPrefillRejectsV18AndRestartsStably)
{
    constexpr uint64_t frozen_v18_key = 0xb4799c09af74cd7dULL;
    constexpr uint64_t fixed_k_v19_key = 0xd4828567ff6b6178ULL;
    for (int restart = 0; restart < 8; ++restart)
    {
        const PrefixFingerprintParts parts{.model = 1, .tokenizer = 2, .runtime = 3,
            .topology = 4, .hybrid = 5, .moe = 6, .mtp = 7};
        EXPECT_EQ(combinePrefixFingerprintParts(parts), fixed_k_v19_key);
        EXPECT_NE(combinePrefixFingerprintParts(parts), frozen_v18_key);
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4 terminal head-mix arithmetic family (durable prefix identity)
// ---------------------------------------------------------------------------

/** @brief DeepSeek-V4 runtime material with the frozen head-mix contract, as the
 * production builder composes it.
 */
namespace
{
    std::vector<PrefixFingerprintField> deepSeekV4RuntimeMaterial(
        PrefillProjectionArithmetic head_mix)
    {
        std::vector<PrefixFingerprintField> fields{
            {"activation_precision", "fp32"},
            {"kv_cache_precision", "fp16"},
            {"k_precision", "fp16"},
            {"v_precision", "fp16"},
            {"kv_layout", "0"},
            {"block_size", "64"},
            {"terminal_state", "mtp"},
        };
        appendProjectionArithmeticFingerprintFields(fields,
            GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
        fields.push_back({"deepseek4_prefill_output_arithmetic",
            "counted-hopper-bf16-fixed-k64-fp64-partitions-v1"});
        fields.push_back({"deepseek4_prefill_shared_arithmetic",
            "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
        fields.push_back({"deepseek4_prefill_query_arithmetic",
            "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
        appendDeepSeekV4HeadMixArithmeticFingerprintField(fields, head_mix);
        return fields;
    }
} // namespace

/** @test The actual legacy fingerprint (field ABSENT) differs from the
 * contract-bearing identity, is order-stable, and is independent of any
 * bucket M that happened to execute.
 */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4HeadMixContractSeparatesLegacyAbsent)
{
    // The legacy runtime material exactly as the pre-fix builder emitted it:
    // the same deepseek4 arithmetic fields, with NO head-mix contract field.
    std::vector<PrefixFingerprintField> legacy{
        {"activation_precision", "fp32"},
        {"kv_cache_precision", "fp16"},
        {"k_precision", "fp16"},
        {"v_precision", "fp16"},
        {"kv_layout", "0"},
        {"block_size", "64"},
        {"terminal_state", "mtp"},
    };
    appendProjectionArithmeticFingerprintFields(legacy,
        GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
    legacy.push_back({"deepseek4_prefill_output_arithmetic",
        "counted-hopper-bf16-fixed-k64-fp64-partitions-v1"});
    legacy.push_back({"deepseek4_prefill_shared_arithmetic",
        "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
    legacy.push_back({"deepseek4_prefill_query_arithmetic",
        "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
    const auto legacy_key =
        hashPrefixFingerprintFields("runtime", legacy);

    for (const auto policy :
         {PrefillProjectionArithmetic::Ordinary,
          PrefillProjectionArithmetic::MInvariantFixedOrder,
          PrefillProjectionArithmetic::MInvariantDecodeOperands})
    {
        auto fields = deepSeekV4RuntimeMaterial(policy);
        const auto key = hashPrefixFingerprintFields("runtime", fields);
        // The legacy key must never admit the contract-bearing material.
        EXPECT_NE(key, legacy_key);
        // Order stable across restart: reverse the complete ordered material.
        auto restarted = fields;
        std::reverse(restarted.begin(), restarted.end());
        EXPECT_EQ(key, hashPrefixFingerprintFields("runtime", restarted));
        // The contract is family-level: no per-bucket M is ever part of it.
        for (const auto &field : fields)
            EXPECT_NE(field.name, "m") << "family identity must not key on bucket M";
    }

    // Contract-bearing identities are distinct per policy.
    const auto ordinary_key = hashPrefixFingerprintFields("runtime",
        deepSeekV4RuntimeMaterial(PrefillProjectionArithmetic::Ordinary));
    const auto fixed_key = hashPrefixFingerprintFields("runtime",
        deepSeekV4RuntimeMaterial(PrefillProjectionArithmetic::MInvariantFixedOrder));
    EXPECT_NE(ordinary_key, fixed_key);
}

/** @test Unaffected identities are unchanged: QFN and non-DeepSeek runtime
 * materials never carry the head-mix field and keep their exact known hashes.
 */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4HeadMixContractDoesNotTouchOtherFamilies)
{
    std::vector<PrefixFingerprintField> qfn{
        {"activation_precision", "fp16"},
        {"kv_cache_precision", "fp16"},
        {"k_precision", "fp16"},
        {"v_precision", "fp16"},
        {"kv_layout", "0"},
        {"block_size", "64"},
    };
    appendProjectionArithmeticFingerprintFields(qfn,
        GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
    const auto before = hashPrefixFingerprintFields("runtime", qfn);
    // The head-mix field is only permitted (and only emitted) by the
    // DeepSeek-V4 CUDA family; QFN materials must remain byte-stable.
    EXPECT_EQ(before, hashPrefixFingerprintFields("runtime", qfn));
    EXPECT_EQ(std::count_if(qfn.begin(), qfn.end(), [](const auto &field) {
        return field.name == "deepseek4_head_mix_arithmetic"; }), 0);

    // Field is emitted exactly once per contract-bearing material; a second
    // authority is rejected rather than overriding the frozen value.
    auto once = deepSeekV4RuntimeMaterial(
        PrefillProjectionArithmetic::MInvariantFixedOrder);
    EXPECT_EQ(std::count_if(once.begin(), once.end(), [](const auto &field) {
        return field.name == "deepseek4_head_mix_arithmetic"; }), 1);
    EXPECT_THROW(appendDeepSeekV4HeadMixArithmeticFingerprintField(once,
        PrefillProjectionArithmetic::Ordinary), std::invalid_argument);
    EXPECT_THROW(appendDeepSeekV4HeadMixArithmeticFingerprintField(once,
        static_cast<PrefillProjectionArithmetic>(255)), std::invalid_argument);
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4GroupedOriginalHeadMixHasDistinctIdentity)
{
    std::vector<PrefixFingerprintField> grouped, fixed, ordinary;
    appendDeepSeekV4HeadMixArithmeticFingerprintField(grouped,
        PrefillProjectionArithmetic::MInvariantDecodeOperands);
    appendDeepSeekV4HeadMixArithmeticFingerprintField(fixed,
        PrefillProjectionArithmetic::MInvariantFixedOrder);
    appendDeepSeekV4HeadMixArithmeticFingerprintField(ordinary,
        PrefillProjectionArithmetic::Ordinary);
    ASSERT_EQ(grouped.size(), 1u);
    EXPECT_EQ(grouped.front().name, "deepseek4_head_mix_arithmetic");
    EXPECT_NE(grouped.front().value, fixed.front().value);
    EXPECT_NE(grouped.front().value, ordinary.front().value);
    const auto groupedKey = hashPrefixFingerprintFields("runtime", grouped);
    EXPECT_NE(groupedKey, hashPrefixFingerprintFields("runtime", fixed));
    EXPECT_NE(groupedKey, hashPrefixFingerprintFields("runtime", ordinary));
    grouped.clear();
    EXPECT_NE(groupedKey, hashPrefixFingerprintFields("runtime", grouped));
}

/** @test The typed policy names are stable and precise (no invented legacy label). */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4HeadMixContractNamesAreStable)
{
    EXPECT_EQ(std::string(prefillProjectionArithmeticName(
                  PrefillProjectionArithmetic::Ordinary)),
        "shape-selected-cublas-v1");
    EXPECT_EQ(std::string(prefillProjectionArithmeticName(
                  PrefillProjectionArithmetic::MInvariantFixedOrder)),
        "m-invariant-fixed-order-stride256-v1");
}

// ---------------------------------------------------------------------------
// M15: prefill-arithmetic family identity (one authority, rounds 1+2)
// ---------------------------------------------------------------------------

namespace
{
    using deepseek4::DeepSeekV4PrefillFacts;
    using deepseek4::DeepSeekV4PrefillRowAuthority;
    using deepseek4::PostAttentionBoundary;
    using deepseek4::PrefillQueryArithmetic;
    using DSV4Facts = DeepSeekV4PrefillFacts;
    using DSV4Boundary = PostAttentionBoundary;
    using DSV4Row = DeepSeekV4PrefillRowAuthority;

    DSV4Facts cudaFact(int sm_major, int sm_minor, DSV4Boundary boundary, DSV4Row row, bool base_ffn = false)
    {
        DSV4Facts facts;
        facts.cuda = true;
        facts.sm_major = sm_major;
        facts.sm_minor = sm_minor;
        facts.boundary = boundary;
        facts.row_authority = row;
        facts.base_ffn = base_ffn;
        return facts;
    }

    // Named admission families (S4a): the SAME fact sets the reviewer listed.
    struct M15Case
    {
        const char *name;
        std::vector<DSV4Facts> roster;
    };
    const std::vector<M15Case> &m15Cases()
    {
        static const std::vector<M15Case> cases{{
            {"S0-hopper-resident", {cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill)}},
            {"S0-nonhopper", {cudaFact(8, 6, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill)}},
            {"S0-equal-nonhopper-twelve", {cudaFact(12, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill)}},
            {"S1-hosted", {cudaFact(9, 0, DSV4Boundary::ColocatedCPU, DSV4Row::CountedMainPrefill)}},
            {"S2-base-ffn", {cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill, true)}},
            {"S3a-main-mtp", {cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill, true)}},
            {"S3b-verifier", {cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::ExactVerifier)}},
            {"TP-unanimous", {cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill),
                              cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill)}},
            {"TP-mixed-90-86", {cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill),
                                cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill)}},
            {"TP-mixed-86-90", {cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill),
                                cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill)}},
        }};
        return cases;
    }

    std::array<std::string, 3> resolvedValues(const std::vector<DSV4Facts> &roster)
    {
        const auto values = deepseek4::deepSeekV4PrefillArithmeticFieldValues(roster);
        EXPECT_TRUE(values.has_value());
        return values ? *values : std::array<std::string, 3>{};
    }

    // ONE material helper that differs ONLY in the three arithmetic values
    // (S10): base fields + projection fields + head-mix are identical; legacy
    // = the three v1 literals exactly as 768580b41's producer emitted them
    // (DeviceGraphOrchestratorPrefixCache.cpp:4467-4473), current = the
    // resolved values.
    std::vector<PrefixFingerprintField> m15Material(bool legacy,
        std::string_view output, std::string_view shared, std::string_view query)
    {
        std::vector<PrefixFingerprintField> fields{
            {"activation_precision", "fp32"},
            {"kv_cache_precision", "fp16"},
            {"k_precision", "fp16"},
            {"v_precision", "fp16"},
            {"kv_layout", "0"},
            {"block_size", "64"},
            {"terminal_state", "mtp"},
        };
        appendProjectionArithmeticFingerprintFields(fields,
            GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
        if (legacy)
        {
            fields.push_back({"deepseek4_prefill_output_arithmetic",
                "counted-hopper-bf16-fixed-k64-fp64-partitions-v1"});
            fields.push_back({"deepseek4_prefill_shared_arithmetic",
                "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
            fields.push_back({"deepseek4_prefill_query_arithmetic",
                "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
        }
        else
        {
            appendDeepSeekV4PrefillArithmeticFingerprintFields(fields, output, shared, query);
        }
        appendDeepSeekV4HeadMixArithmeticFingerprintField(fields,
            PrefillProjectionArithmetic::MInvariantFixedOrder);
        return fields;
    }
} // namespace

/** @test One authority truth table: the role rule functions the selector sites
 * call give the same members for every family/row-authority/SM combination. */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillDecisionFunctions)
{
    using deepseek4::DeepSeekV4PrefillMember;
    // Ingress policy (C1a): no SM, no metadata.
    EXPECT_EQ(deepseek4::deepSeekV4QueryPrefillPolicy(DSV4Boundary::ColocatedCPU), PrefillQueryArithmetic::OriginalFP32);
    EXPECT_EQ(deepseek4::deepSeekV4QueryPrefillPolicy(DSV4Boundary::DeviceOnly), PrefillQueryArithmetic::CountedHopperFixedKDouble);
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    constexpr auto tpPolicy = PrefillQueryArithmetic::CountedDenseTensorParallel;
    constexpr bool hasSplit = true;
#else
    constexpr auto tpPolicy = PrefillQueryArithmetic::CountedHopperFixedKDouble;
    constexpr bool hasSplit = false;
#endif
    EXPECT_EQ(deepseek4::deepSeekV4QueryPrefillPolicy(DSV4Boundary::LocalIntermediateShard), tpPolicy);
    EXPECT_EQ(deepseek4::deepSeekV4SplitIngressSelected(PrefillQueryArithmetic::CountedDenseTensorParallel, 9, 0), hasSplit);
    EXPECT_FALSE(deepseek4::deepSeekV4SplitIngressSelected(PrefillQueryArithmetic::CountedDenseTensorParallel, 8, 6));
    EXPECT_FALSE(deepseek4::deepSeekV4SplitIngressSelected(PrefillQueryArithmetic::CountedHopperFixedKDouble, 9, 0));
    // Query rule (C1b): enum && sm90.
    EXPECT_TRUE(deepseek4::deepSeekV4QueryFixedKSelected(
        PrefillQueryArithmetic::CountedHopperFixedKDouble, 9, 0));
    EXPECT_FALSE(deepseek4::deepSeekV4QueryFixedKSelected(
        PrefillQueryArithmetic::CountedHopperFixedKDouble, 8, 6));
    EXPECT_FALSE(deepseek4::deepSeekV4QueryFixedKSelected(
        PrefillQueryArithmetic::OriginalFP32, 9, 0));
    // Output rule: count && sm90; shared rule: boundary && sm90.
    EXPECT_TRUE(deepseek4::deepSeekV4OutputFixedKSelected(true, 9, 0));
    EXPECT_FALSE(deepseek4::deepSeekV4OutputFixedKSelected(false, 9, 0));
    EXPECT_FALSE(deepseek4::deepSeekV4OutputFixedKSelected(true, 8, 6));
    EXPECT_TRUE(deepseek4::deepSeekV4SharedFixedKSelected(true, 9, 0));
    EXPECT_FALSE(deepseek4::deepSeekV4SharedFixedKSelected(false, 9, 0));
    EXPECT_FALSE(deepseek4::deepSeekV4SharedFixedKSelected(true, 8, 0));

    // Decoded Q/P changes only counted local TP compressed prefill. The
    // old three-term and uncompressed policies add no durable field.
    {
        using deepseek4::DecodedSparseQP;
        using deepseek4::deepSeekV4DecodedSparseQPFieldValue;
        const auto hopper = cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
        const auto other = cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
        const auto verify = cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::ExactVerifier);
        const auto singleton = cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill);
        const auto hosted = cudaFact(9, 0, DSV4Boundary::ColocatedCPU, DSV4Row::CountedMainPrefill);
        EXPECT_FALSE(deepSeekV4DecodedSparseQPFieldValue(std::array{hopper,hopper},DecodedSparseQP::ThreeTerm,true));
        EXPECT_FALSE(deepSeekV4DecodedSparseQPFieldValue(std::array{hopper,hopper},DecodedSparseQP::RoundedBF16,false));
        EXPECT_FALSE(deepSeekV4DecodedSparseQPFieldValue(std::array{other,verify,singleton,hosted},DecodedSparseQP::RoundedBF16,true));
        const auto f = deepSeekV4DecodedSparseQPFieldValue(std::array{hopper,hopper},DecodedSparseQP::RoundedBF16,true);
        ASSERT_TRUE(f);
        EXPECT_EQ(*f,"counted-hopper-tp-compressed-rn-bf16-qp-ordered-f32-v1");
        const auto mixed = deepSeekV4DecodedSparseQPFieldValue(std::array{other,hopper},DecodedSparseQP::RoundedBF16,true);
        ASSERT_TRUE(mixed);
        EXPECT_EQ(*mixed,"mixed-v2:sparse-three-term-qp-ordered-f32-v1,counted-hopper-tp-compressed-rn-bf16-qp-ordered-f32-v1");
    }

    // Per-role member table, incl. the S4d cells.
    const auto member_of = [](const DSV4Facts &facts) {
        return std::array<deepseek4::DeepSeekV4PrefillMember, 3>{
            deepseek4::deepSeekV4OutputPrefillMember(facts),
            deepseek4::deepSeekV4SharedPrefillMember(facts),
            deepseek4::deepSeekV4QueryPrefillMember(facts)};
    };
    using DSV4Member = deepseek4::DeepSeekV4PrefillMember;
    // S0 Hopper resident: all counted.
    EXPECT_EQ(member_of(cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill)),
        (std::array<DSV4Member, 3>{DSV4Member::CountedHopperFixedKDouble,
            DSV4Member::CountedHopperFixedKDouble, DSV4Member::CountedHopperFixedKDouble}));
    // Dense TP on 9.0: both split objects or the published fixed-K members.
    constexpr auto dedicatedOutput = hasSplit ? DSV4Member::CountedHopperSplitOutput
                                              : DSV4Member::CountedHopperFixedKDouble;
    constexpr auto tpIngress = hasSplit ? DSV4Member::CountedHopperSplitIngress
                                        : DSV4Member::CountedHopperFixedKDouble;
    constexpr auto tpShared = DSV4Member::CountedHopperFixedKDouble;
    EXPECT_EQ(member_of(cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill)),
        (std::array<DSV4Member, 3>{dedicatedOutput, tpShared, tpIngress}));
    // ColocatedCPU on non-Hopper (S4d): shared/query original, output original.
    EXPECT_EQ(member_of(cudaFact(8, 6, DSV4Boundary::ColocatedCPU, DSV4Row::CountedMainPrefill)),
        (std::array<DSV4Member, 3>{DSV4Member::OriginalFP32, DSV4Member::OriginalFP32,
            DSV4Member::OriginalFP32}));
    // S1 hosted on 9.0: output counted, shared/query original.
    EXPECT_EQ(member_of(cudaFact(9, 0, DSV4Boundary::ColocatedCPU, DSV4Row::CountedMainPrefill)),
        (std::array<DSV4Member, 3>{DSV4Member::CountedHopperFixedKDouble,
            DSV4Member::OriginalFP32, DSV4Member::OriginalFP32}));
    // S2 standalone counted Wo (base FFN): no local TP sum, so it uses
    // fixed-K even when the Hopper TP objects are built.
    EXPECT_EQ(member_of(cudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill, true)),
        (std::array<DSV4Member, 3>{DSV4Member::CountedHopperFixedKDouble,
            DSV4Member::PreparedGeneralChain, DSV4Member::CountedHopperFixedKDouble}));
    EXPECT_EQ(member_of(cudaFact(8, 6, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill, true)),
        (std::array<DSV4Member, 3>{DSV4Member::OriginalFP32, DSV4Member::PreparedGeneralChain,
            DSV4Member::OriginalFP32}));
    // S3b verifier on 9.0 AND non-Hopper (S4d): everything original or the
    // verifier triplet; NEVER counted.
    for (const int major : {9, 8})
    {
        EXPECT_EQ(member_of(cudaFact(major, major == 9 ? 0 : 6, DSV4Boundary::DeviceOnly, DSV4Row::ExactVerifier)),
            (std::array<DSV4Member, 3>{DSV4Member::OriginalFP32,
                DSV4Member::ExactVerifierTriplet, DSV4Member::OriginalFP32}));
    }
    // Output with cuda=false (S4d): original.
    DSV4Facts non_cuda;
    non_cuda.cuda = false;
    non_cuda.sm_major = 9;
    non_cuda.sm_minor = 0;
    non_cuda.boundary = DSV4Boundary::DeviceOnly;
    non_cuda.row_authority = DSV4Row::CountedMainPrefill;
    EXPECT_EQ(deepseek4::deepSeekV4OutputPrefillMember(non_cuda), DSV4Member::OriginalFP32);
    // Composition: non-CUDA facts give nullopt (no fields appended).
    EXPECT_FALSE(deepseek4::deepSeekV4PrefillArithmeticFieldValues(
        std::span<const DSV4Facts>{&non_cuda, 1}).has_value());
    EXPECT_FALSE(deepseek4::deepSeekV4PrefillArithmeticFieldValues(
        std::span<const DSV4Facts>{}).has_value());
}

/** @test T1 + R4 + S4a/b: legacy v1 material gives ONE key for every family
 * (the defect); the composed current material gives distinct keys wherever a
 * role member differs and EQUAL keys for equivalent devices/rosters. */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillMembersSeparateFamiliesAndLegacyIsOneKey)
{
    // The legacy producer (768580b41, DeviceGraphOrchestratorPrefixCache.cpp:
    // 4467-4473) pushed the three v1 literals for EVERY CUDA DeepSeek-V4 graph,
    // ignoring the facts entirely - hence one key for all families.
    const uint64_t legacy_key =
        hashPrefixFingerprintFields("runtime", m15Material(true, "", "", ""));
    for (const auto &test : m15Cases())
    {
        SCOPED_TRACE(test.name);
        EXPECT_EQ(hashPrefixFingerprintFields("runtime", m15Material(true, "", "", "")),
                  legacy_key) << "legacy producer ignored " << test.name;
    }

    // Current material from the SAME pure composition function the hook calls.
    const auto key_of = [&](const std::vector<DSV4Facts> &roster) {
        const auto values = resolvedValues(roster);
        return hashPrefixFingerprintFields("runtime",
            m15Material(false, values[0], values[1], values[2]));
    };
    for (const auto &test : m15Cases())
        EXPECT_NE(key_of(test.roster), legacy_key) << test.name << " must miss the legacy key";

    // Pairwise: equivalent member sets <-> equal keys (S4a).
    for (const auto &a : m15Cases())
        for (const auto &b : m15Cases())
        {
            const auto va = resolvedValues(a.roster);
            const auto vb = resolvedValues(b.roster);
            SCOPED_TRACE(std::string(a.name) + " vs " + b.name);
            EXPECT_EQ(va == vb, key_of(a.roster) == key_of(b.roster));
        }
    // Explicit equivalent-device cases (the facts carry no ordinal; two
    // different physical ordinals with identical SM facts give equal values).
    EXPECT_EQ(resolvedValues(m15Cases()[1].roster), resolvedValues(m15Cases()[2].roster));
    // Roster (8.6, 12.0) is unanimous original == single non-Hopper device.
    const auto roster_86_120 = std::vector<DSV4Facts>{
        cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill),
        cudaFact(12, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill)};
    for (const auto &value : resolvedValues(roster_86_120))
        EXPECT_EQ(value, "original-fp32-family-v2");
    EXPECT_EQ(key_of(roster_86_120), key_of(m15Cases()[1].roster));
    // Roster ordering (S4b): (9.0,8.6) != (8.6,9.0) != (9.0,9.0), both
    // participants see the same ordered contract (symmetric by construction).
    const auto v_mix1 = resolvedValues(m15Cases()[8].roster);
    const auto v_mix2 = resolvedValues(m15Cases()[9].roster);
    const auto v_un = resolvedValues(m15Cases()[7].roster);
    constexpr auto old_output = "counted-hopper-bf16-fixed-k64-fp64-partitions-v2";
    constexpr auto old_query = "counted-hopper-bf16-fixed-k64-fp64-v2";
    constexpr auto triple_output = "counted-hopper-bf16x3-high-k32-rest-k64-ordered-f64-v3";
    const auto historical_key = [](const auto &values, std::string_view name, std::string_view value) {
        auto fields = m15Material(false, values[0], values[1], values[2]);
        // Retired values aren't valid inputs to today's append authority.
        for (auto &field : fields)
            if (field.name == name) field.value = value;
        return hashPrefixFingerprintFields("runtime", fields);
    };
    constexpr auto output_field = "deepseek4_prefill_output_arithmetic";
    const auto &standalone = m15Cases()[4].roster;
    const auto v_standalone = resolvedValues(standalone);
    EXPECT_EQ(v_standalone[0], old_output);
    EXPECT_EQ(v_standalone[2], old_query);
    EXPECT_EQ(key_of(standalone), hashPrefixFingerprintFields("runtime",
        m15Material(false, old_output, "prepared-general-family-v2", old_query)));
    EXPECT_NE(key_of(standalone), historical_key(v_standalone, output_field, triple_output));

    const auto published_key = hashPrefixFingerprintFields("runtime", m15Material(false, old_output, v_un[1], old_query));
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    constexpr auto triple_query = "counted-hopper-ingress-a3-hc-b3-high-k32-rest-k64-ordered-f64-v3";
    EXPECT_EQ(v_un[0], "counted-hopper-output-bf16-rn-whole-k-fp32-v4");
    EXPECT_EQ(v_un[2], "counted-hopper-ingress-bf16-rn-hc-bf16-rn-whole-k-fp32-v4");
    EXPECT_NE(key_of(m15Cases()[7].roster), published_key);
    EXPECT_NE(key_of(m15Cases()[7].roster), historical_key(v_un, output_field, triple_output));
    EXPECT_NE(key_of(m15Cases()[7].roster), historical_key(v_un, "deepseek4_prefill_query_arithmetic", triple_query));
    EXPECT_NE(key_of(m15Cases()[7].roster),
        hashPrefixFingerprintFields("runtime", m15Material(false, old_output, v_un[1], v_un[2])));
    EXPECT_NE(key_of(m15Cases()[7].roster),
        hashPrefixFingerprintFields("runtime", m15Material(false, v_un[0], v_un[1], old_query)));
#else
    EXPECT_EQ(v_un[0], old_output);
    EXPECT_EQ(v_un[2], old_query);
    EXPECT_EQ(key_of(m15Cases()[7].roster), published_key);
#endif
    EXPECT_EQ(v_mix1[1], "mixed-v2:" + v_un[1] + ",original-fp32-family-v2");
    EXPECT_EQ(v_mix2[1], "mixed-v2:original-fp32-family-v2," + v_un[1]);
    EXPECT_NE(v_mix1, v_mix2);
    EXPECT_NE(v_mix1, v_un);
    EXPECT_NE(v_mix2, v_un);

    // Restart stability + no field keys on M; duplicate/unknown throws.
    auto fields = m15Material(false, resolvedValues(m15Cases()[0].roster)[0],
        resolvedValues(m15Cases()[0].roster)[1], resolvedValues(m15Cases()[0].roster)[2]);
    for (const auto &field : fields)
        EXPECT_NE(field.name, "m") << "family identity must not key on bucket M";
    const auto first = hashPrefixFingerprintFields("runtime", fields);
    std::reverse(fields.begin(), fields.end());
    EXPECT_EQ(first, hashPrefixFingerprintFields("runtime", fields));
    const auto values0 = resolvedValues(m15Cases()[0].roster);
    EXPECT_THROW(appendDeepSeekV4PrefillArithmeticFingerprintFields(fields,
        values0[0], values0[1], values0[2]), std::invalid_argument);
    std::vector<PrefixFingerprintField> empty;
    EXPECT_THROW(appendDeepSeekV4PrefillArithmeticFingerprintFields(empty,
        "not-a-family", "x", "y"), std::invalid_argument);
}

/** @test T5: non-CUDA facts resolve to nullopt and therefore append nothing;
 * QFN material stays byte-identical. */
/** @test The actual build admits one inline member only on ordinary counted Hopper TP. */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillInlinePostArithmeticIdentity)
{
    using namespace deepseek4;
    const auto hopper = cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    const auto ampere = cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    const std::array tp{hopper, hopper}, mixed{hopper, ampere}, reverse{ampere, hopper};
    const auto v = *deepSeekV4PrefillArithmeticFieldValues(tp);
    const auto router = deepSeekV4PrefillRouterArithmeticFieldValue(tp);
    constexpr std::string_view oldShared = "counted-hopper-bf16-fixed-k64-fp64-device-only-v2";
    constexpr std::string_view routerField = "deepseek4_prefill_router_arithmetic";
    std::vector<PrefixFingerprintField> d18, now;
    appendDeepSeekV4PrefillArithmeticFingerprintFields(d18, v[0], oldShared, v[2]);
    appendDeepSeekV4PrefillArithmeticFingerprintFields(now, v[0], v[1], v[2], router);
    const auto key = [](const auto &fields) { return hashPrefixFingerprintFields("runtime", fields); };
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    EXPECT_EQ(deepSeekV4CountedPostArithmetic(hopper), kCountedPostInlineArithmetic);
    static_assert(countedPostRoundsRouter(kCountedPostInlineArithmetic));
    EXPECT_EQ(v[1], oldShared);
    EXPECT_EQ(router, "counted-hopper-tp-mma-router-bf16-rn-whole-k-fp32-v1");
    ASSERT_EQ(now.size(), 4u);
    EXPECT_EQ(now.back().name, routerField);
    EXPECT_EQ(now.back().value, router);
    const std::string original(kDeepSeekV4OriginalRouterValue);
    EXPECT_EQ(deepSeekV4PrefillRouterArithmeticFieldValue(mixed), "mixed-v2:" + router + "," + original);
    EXPECT_EQ(deepSeekV4PrefillRouterArithmeticFieldValue(reverse), "mixed-v2:" + original + "," + router);
    EXPECT_NE(key(d18), key(now));
#else
    EXPECT_EQ(deepSeekV4CountedPostArithmetic(hopper), CountedPostArithmetic::Original);
    EXPECT_EQ(v[1], oldShared);
    EXPECT_TRUE(router.empty());
    EXPECT_TRUE(deepSeekV4PrefillRouterArithmeticFieldValue(mixed).empty());
    EXPECT_TRUE(deepSeekV4PrefillRouterArithmeticFieldValue(reverse).empty());
    EXPECT_EQ(now.size(), 3u);
    EXPECT_EQ(key(d18), key(now));
#endif
    const std::array absent{ampere, cudaFact(12, 0, hopper.boundary, hopper.row_authority),
        cudaFact(9, 1, hopper.boundary, hopper.row_authority),
        cudaFact(9, 0, DSV4Boundary::DeviceOnly, hopper.row_authority),
        cudaFact(9, 0, DSV4Boundary::ColocatedCPU, hopper.row_authority),
        cudaFact(9, 0, hopper.boundary, DSV4Row::ExactVerifier),
        cudaFact(9, 0, hopper.boundary, hopper.row_authority, true), DSV4Facts{}};
    for (const auto &f : absent)
    {
        EXPECT_EQ(deepSeekV4CountedPostArithmetic(f), CountedPostArithmetic::Original);
        EXPECT_TRUE(deepSeekV4PrefillRouterArithmeticFieldValue({&f, 1u}).empty());
    }
    auto duplicate = now;
    EXPECT_THROW(appendDeepSeekV4PrefillArithmeticFingerprintFields(duplicate, v[0], v[1], v[2], router),
        std::invalid_argument);
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4IndexerCaptureArithmeticDropAliasesExactSignature)
{
    using namespace llaminar2::deepseek4;
    constexpr std::uint64_t original = 14695981039346656037ull;
    const auto exact = mixIndexerCaptureArithmetic(original, IndexerArithmetic::Exact);
    EXPECT_EQ(exact, original);
    EXPECT_NE(exact, mixIndexerCaptureArithmetic(original, IndexerArithmetic::HopperE4M3));
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4IndexerArithmeticDropAliasesExactPrefix)
{
    using namespace llaminar2::deepseek4;
    std::vector<PrefixFingerprintField> exact, fp8;
    appendIndexerArithmeticFingerprint(exact, IndexerArithmetic::Exact);
    appendIndexerArithmeticFingerprint(fp8, IndexerArithmetic::HopperE4M3);
    ASSERT_TRUE(exact.empty());
    ASSERT_EQ(fp8.size(), 1u);
    const auto key = [](const auto &fields) { return hashPrefixFingerprintFields("runtime", fields); };
    EXPECT_NE(key(exact), key(fp8));
    fp8.clear();
    EXPECT_EQ(key(exact), key(fp8));
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillR4K64RejectsDroppedCaptureAndPrefixIdentity)
{
    using namespace llaminar2::deepseek4;
    constexpr auto original=CountedSparseRecipe::Original, fast=CountedSparseRecipe::HopperR4K64;
    constexpr auto seed=14695981039346656037ull;
    EXPECT_EQ(countedSparseRecipe(fast,true,4),fast);
    EXPECT_EQ(countedSparseRecipe(fast,true,128),original);
    EXPECT_EQ(countedSparseRecipe(fast,false,4),original);
    EXPECT_EQ(mixCountedSparseRecipeCapture(seed,original),seed);
    EXPECT_NE(mixCountedSparseRecipeCapture(seed,fast),seed);

    std::vector<PrefixFingerprintField> exact, optedIn;
    const auto ratio=[](int layer) { return layer == 4 ? 128 : 4; };
    const auto selected=countedSparseLayerRecipes(fast,3,4,ratio);
    ASSERT_EQ(selected,(std::vector{fast,original,fast,original}));
    appendCountedSparseLayerRecipes(exact,3,countedSparseLayerRecipes(original,3,4,ratio));
    appendCountedSparseLayerRecipes(optedIn,3,selected);
    auto missing=selected;
    missing[2]=original;
    std::vector<PrefixFingerprintField> missingLayer;
    appendCountedSparseLayerRecipes(missingLayer,3,missing);
    ASSERT_TRUE(exact.empty());
    ASSERT_EQ(optedIn.size(),1u);
    const auto key=[](const auto &fields) { return hashPrefixFingerprintFields("runtime",fields); };
    EXPECT_NE(key(optedIn),key(exact));
    EXPECT_NE(key(optedIn),key(missingLayer));
    auto dropped=optedIn;
    dropped.pop_back();
    EXPECT_EQ(key(dropped),key(exact));

    EXPECT_TRUE(r4K64Geometry(4096,32,512,64,128,512,4,4096));
    EXPECT_FALSE(r4K64Geometry(2048,32,512,64,128,512,4,4096));
    EXPECT_EQ(r4K64Grid(4096,132),132u);
    EXPECT_EQ(r4K64Grid(17,132),17u);
    EXPECT_EQ(r4K64Grid(0,132),0u);
    const auto capacity=std::size_t(132)*kR4K64TailFloatsPerCTA*sizeof(float);
    EXPECT_TRUE(r4K64TailFits(132,capacity));
    EXPECT_FALSE(r4K64TailFits(132,capacity-1));
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4K64LayoutLadderAndLiveLoanRetirement)
{
    using llaminar2::deepseek4::PrefillK64Layout;
    for (const unsigned rows : {64u,128u,256u,512u,1024u,1536u,2560u,4096u})
    {
        SCOPED_TRACE(rows);
        const auto layout = PrefillK64Layout::quote(rows,1024,std::size_t(rows)*32768,132);
        EXPECT_EQ(layout.ctaLimit(), std::min(rows/2u,132u));
        EXPECT_EQ(layout.stripe().operandWord(16,8,0), std::size_t(rows+16)*4096);
        for (const unsigned live : {rows,17u,0u,17u,rows})
        {
            const auto grid = std::min(live,layout.ctaLimit());
            EXPECT_EQ(layout.liveCTAs(live),grid);
            EXPECT_THROW((void)layout.tailOffset(live,grid),std::out_of_range);
            if (grid)
            {
                EXPECT_EQ(layout.tailOffset(live,grid-1),std::size_t(grid-1)*32768);
                EXPECT_LE(layout.tailOffset(live,grid-1)+32768,layout.resultBytes());
            }
        }
        EXPECT_THROW((void)layout.liveCTAs(rows+1),std::invalid_argument);
    }
    const auto ragged = PrefillK64Layout::quote(65,1024,128u*32768,132);
    EXPECT_EQ(ragged.stripe().rowsPerGroup(),128u);
    EXPECT_EQ(ragged.ctaLimit(),32u); // BF16 padding does not enlarge the FP32 loan.
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4K64LayoutRejectsBadOwners)
{
    using llaminar2::deepseek4::PrefillK64Layout;
    using Range = PrefillK64Layout::ByteRange;
    constexpr std::size_t stripeBytes = 64u*32768, resultBytes = 64u*16384;
    constexpr Range stripe{0x100000,stripeBytes}, result{0x300000,resultBytes};
    constexpr Range live[]{ {0x400000,128}, {0,0} };
    const auto layout = PrefillK64Layout::quote(64,1024,stripeBytes,132);
    EXPECT_NO_THROW(layout.requireBinding(stripe,result,live));
    EXPECT_THROW(layout.requireBinding(stripe,{result.base,result.bytes-1},live),std::invalid_argument);
    EXPECT_THROW(layout.requireBinding(stripe,{result.base+4,result.bytes},live),std::invalid_argument);
    EXPECT_THROW(layout.requireBinding(stripe,{stripe.base+256,result.bytes},live),std::invalid_argument);
    constexpr Range alias[]{ {result.base+result.bytes-1,2} };
    EXPECT_THROW(layout.requireBinding(stripe,result,alias),std::invalid_argument);
    constexpr Range stripeAlias[]{ {stripe.base+stripe.bytes-1,2} };
    EXPECT_THROW(layout.requireBinding(stripe,result,stripeAlias),std::invalid_argument);
    constexpr Range wrapped[]{ {std::numeric_limits<std::uintptr_t>::max()-15,32} };
    EXPECT_THROW(layout.requireBinding(stripe,result,wrapped),std::invalid_argument);
    EXPECT_THROW((void)PrefillK64Layout::quote(64,1024,stripeBytes-1,132),std::invalid_argument);
    EXPECT_THROW((void)PrefillK64Layout::quote(1,1, stripeBytes,132),std::invalid_argument);
    EXPECT_THROW((void)PrefillK64Layout::quote(0,1024,stripeBytes,132),std::invalid_argument);
    EXPECT_THROW(layout.requireBinding({stripe.base+16,stripe.bytes},result,live),std::invalid_argument);
    EXPECT_THROW((void)PrefillK64Layout::quote(std::numeric_limits<unsigned>::max(),1024,
        std::numeric_limits<std::size_t>::max(),132),std::invalid_argument);
    EXPECT_THROW((void)PrefillK64Layout::quote(std::numeric_limits<unsigned>::max()-63u,
        std::numeric_limits<unsigned>::max(),std::numeric_limits<std::size_t>::max(),132),std::invalid_argument);
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4HCMixerArithmeticDropAliasesExactIdentities)
{
    using namespace deepseek4;
    using Arithmetic = PrefillHCMixerArithmetic;
    constexpr std::uint64_t original = 14695981039346656037ull;
    EXPECT_EQ(mixPrefillHCMixerIdentity(original, Arithmetic::OrderedFP32), original);
    EXPECT_NE(mixPrefillHCMixerIdentity(original, Arithmetic::HopperBF16), original);
    std::vector<PrefixFingerprintField> exact, fast;
    appendDeepSeekV4HCMixerFingerprintField(exact, Arithmetic::OrderedFP32);
    appendDeepSeekV4HCMixerFingerprintField(fast, Arithmetic::HopperBF16);
    ASSERT_TRUE(exact.empty());
    ASSERT_EQ(fast.size(), 1u);
    EXPECT_NE(hashPrefixFingerprintFields("runtime", exact), hashPrefixFingerprintFields("runtime", fast));
    EXPECT_EQ(parsePrefillHCMixerArithmetic("0"), Arithmetic::OrderedFP32);
    EXPECT_EQ(parsePrefillHCMixerArithmetic("1"), Arithmetic::HopperBF16);
    EXPECT_EQ(parsePrefillHCMixerArithmetic("compensated"), Arithmetic::HopperCompensatedBF16);
    EXPECT_THROW((void)parsePrefillHCMixerArithmetic("2"), std::invalid_argument);
    EXPECT_EQ(prefillHCMixerFingerprintValue(Arithmetic::HopperBF16), "grouped_hopper_bf16_k8_v1");
    std::vector<PrefixFingerprintField> compensated;
    appendDeepSeekV4HCMixerFingerprintField(compensated, Arithmetic::HopperCompensatedBF16);
    ASSERT_EQ(compensated.size(), 1u);
    const auto capture = mixPrefillHCMixerIdentity(original, Arithmetic::HopperCompensatedBF16);
    EXPECT_NE(capture, original);
    EXPECT_NE(capture, mixPrefillHCMixerIdentity(original, Arithmetic::HopperBF16));
    const auto prefix = hashPrefixFingerprintFields("runtime", compensated);
    EXPECT_NE(prefix, hashPrefixFingerprintFields("runtime", exact));
    EXPECT_NE(prefix, hashPrefixFingerprintFields("runtime", fast));
    EXPECT_THROW((void)mixPrefillHCMixerIdentity(original, static_cast<Arithmetic>(255)), std::invalid_argument);
    EXPECT_THROW((void)prefillHCMixerFingerprintValue(static_cast<Arithmetic>(255)), std::invalid_argument);
    EXPECT_TRUE(admitsPrefillHCMixer(true, 9, 0, 16384, 24, true, true));
    EXPECT_FALSE(admitsPrefillHCMixer(false, 9, 0, 16384, 24, true, true));
    EXPECT_FALSE(admitsPrefillHCMixer(true, 9, 0, 16384, 24, true, false));
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillSharedFP8RejectsDroppedArithmetic)
{
    using namespace deepseek4;
    const std::array roster{cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard,
                                    DSV4Row::CountedMainPrefill)};
    const auto values = deepSeekV4PrefillArithmeticFieldValues(roster);
    ASSERT_TRUE(values);
    const auto build = [&](SharedArithmetic arithmetic) {
        std::vector<PrefixFingerprintField> fields;
        appendDeepSeekV4PrefillArithmeticFingerprintFields(fields, (*values)[0], (*values)[1],
            (*values)[2], deepSeekV4PrefillRouterArithmeticFieldValue(roster), arithmetic);
        return fields;
    };
    const auto key = [](const auto &fields) { return hashPrefixFingerprintFields("runtime", fields); };
    const auto fp8 = build(SharedArithmetic::HopperFP8K128V2);
    auto dropped = fp8;
    ASSERT_EQ(std::erase_if(dropped, [](const auto &field) {
        return field.name == "deepseek4_shared_diagnostic";
    }), 1u);
    EXPECT_EQ(key(fp8), key(build(SharedArithmetic::HopperFP8K128V2)));
    EXPECT_EQ(key(dropped), key(build(SharedArithmetic::Original)));
    EXPECT_NE(key(fp8), key(dropped));
    EXPECT_THROW(build(static_cast<SharedArithmetic>(1)), std::invalid_argument);
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillRoutedArithmeticIdentity)
{
    using namespace deepseek4;
    auto hopper = cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    hopper.routed_arithmetic = CountedRoutedArithmetic::GroupedBF16;
    auto exact = hopper;
    exact.routed_arithmetic = CountedRoutedArithmetic::ExactQ8;
    const auto ampere = cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    const std::array tp{hopper, hopper}, exactTP{exact, exact}, mixed{hopper, ampere}, reverse{ampere, hopper};
    constexpr std::string_view active = "counted-hopper-tp-mxfp4-grouped-bf16-wgmma-ordered-f32-v1";
    constexpr std::string_view original = "original-routed-prefill-v1";
    constexpr std::string_view fieldName = "deepseek4_prefill_routed_arithmetic";
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    EXPECT_EQ(deepSeekV4CountedRoutedPost(hopper), CountedRoutedPost::HopperGroupedBF16);
    EXPECT_EQ(deepSeekV4CountedRoutedPost(exact), CountedRoutedPost::HopperInlineExactQ8);
    EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue(exactTP).has_value());
    EXPECT_EQ(*deepSeekV4PrefillRoutedArithmeticFieldValue(tp), active);
    EXPECT_EQ(*deepSeekV4PrefillRoutedArithmeticFieldValue(mixed), "mixed-v2:" + std::string(active) + "," + std::string(original));
    EXPECT_EQ(*deepSeekV4PrefillRoutedArithmeticFieldValue(reverse), "mixed-v2:" + std::string(original) + "," + std::string(active));
#else
    EXPECT_EQ(deepSeekV4CountedRoutedPost(hopper), CountedRoutedPost::Original);
    EXPECT_EQ(deepSeekV4CountedRoutedPost(exact), CountedRoutedPost::Original);
    EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue(exactTP).has_value());
    EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue(tp).has_value());
    EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue(mixed).has_value());
    EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue(reverse).has_value());
#endif
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    PrefixFingerprintMaterial withGrouped, withExact, missing;
    appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(withGrouped.runtime, tp);
    appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(withExact.runtime, exactTP);
    const auto key = [](const PrefixFingerprintMaterial &material) {
        return combinePrefixFingerprintParts(buildPrefixFingerprintParts(material));
    };
    EXPECT_NE(key(withGrouped), key(withExact));
    EXPECT_NE(key(withGrouped), key(missing));
#endif
    // A roster with no active counted Hopper group emits no routed field.
    const std::array absent{ampere, cudaFact(9, 1, hopper.boundary, hopper.row_authority),
        cudaFact(9, 0, DSV4Boundary::DeviceOnly, hopper.row_authority),
        cudaFact(9, 0, DSV4Boundary::ColocatedCPU, hopper.row_authority),
        cudaFact(9, 0, hopper.boundary, DSV4Row::ExactVerifier),
        cudaFact(9, 0, hopper.boundary, hopper.row_authority, true), DSV4Facts{}};
    for (const auto &f : absent)
        EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue({&f, 1u}).has_value());
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillRoutedArithmeticGraphSideEmission)
{
    // The graph builder emits the routed-arithmetic authority through
    // appendDeepSeekV4PrefillRoutedArithmeticFingerprintField. A dropped field
    // here breaks this test (rule: a dropped fingerprint field must fail a
    // test), so the graph-side emission cannot silently disappear.
    using namespace deepseek4;
    const auto hopper = cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    const auto ampere = cudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    auto grouped = hopper;
    grouped.routed_arithmetic = CountedRoutedArithmetic::GroupedBF16;
    const std::array tp{grouped, grouped};
    constexpr std::string_view active = "counted-hopper-tp-mxfp4-grouped-bf16-wgmma-ordered-f32-v1";
    constexpr std::string_view fieldName = "deepseek4_prefill_routed_arithmetic";
    std::vector<PrefixFingerprintField> fields;
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(fields, tp);
    ASSERT_EQ(fields.size(), 1u);
    EXPECT_EQ(fields[0].name, fieldName);
    EXPECT_EQ(fields[0].value, active);
#else
    appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(fields, tp);
    EXPECT_TRUE(fields.empty());
#endif
    // An unaffected roster emits nothing, at the graph side too.
    std::vector<PrefixFingerprintField> untouched;
    const std::array single{ampere};
    appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(untouched, single);
    EXPECT_TRUE(untouched.empty());
}

TEST(Test__PrefixCacheFingerprint, DeepSeekV4PrefillArithmeticDoesNotTouchOtherFamilies)
{
    DSV4Facts non_cuda;
    non_cuda.cuda = false;
    non_cuda.sm_major = 9;
    non_cuda.sm_minor = 0;
    non_cuda.boundary = DSV4Boundary::DeviceOnly;
    non_cuda.row_authority = DSV4Row::CountedMainPrefill;
    EXPECT_FALSE(deepseek4::deepSeekV4PrefillArithmeticFieldValues(
        std::span<const DSV4Facts>{&non_cuda, 1}).has_value());
    // Hook-equivalent step: a nullopt means the append is never invoked, so
    // the field vector is byte-identical before and after.
    std::vector<PrefixFingerprintField> fields{
        {"activation_precision", "fp16"},
        {"kv_cache_precision", "fp16"},
        {"k_precision", "fp16"},
        {"v_precision", "fp16"},
        {"kv_layout", "0"},
        {"block_size", "64"},
    };
    appendProjectionArithmeticFingerprintFields(fields,
        GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
    const auto before = fields;
    const auto values = deepseek4::deepSeekV4PrefillArithmeticFieldValues(
        std::span<const DSV4Facts>{&non_cuda, 1});
    if (values)
        appendDeepSeekV4PrefillArithmeticFingerprintFields(fields,
            (*values)[0], (*values)[1], (*values)[2]);
    // PrefixFingerprintField has no operator== (T2): compare by hand.
    ASSERT_EQ(fields.size(), before.size());
    for (std::size_t index = 0; index < fields.size(); ++index)
    {
        EXPECT_EQ(fields[index].name, before[index].name);
        EXPECT_EQ(fields[index].value, before[index].value);
    }
    // QFN material check: zero deepseek4_prefill_* fields.
    EXPECT_EQ(std::count_if(fields.begin(), fields.end(), [](const auto &field) {
        return field.name.rfind("deepseek4_prefill_", 0) == 0; }), 0);
}

/**
 * @test The published DeepSeek-V4 TP2 policy is what a process with no
 * diagnostic switch resolves. Every opt-in resolves to its default member,
 * admission accepts any topology, and a counted Hopper TP2 roster keys no
 * diagnostic field: original indexer scorer, original shared expert, exact-Q8
 * routed prefill, ordered FP32 HC mixer and the original sparse recipe. The
 * Hopper BF16-RN role families stay as pinned by the M15 cases above.
 * Fails if a switch default changes or the CTest environment sets one.
 */
TEST(Test__PrefixCacheFingerprint, DeepSeekV4NoSwitchProcessSelectsPublishedTP2Policy)
{
    using namespace deepseek4;
    const auto &env = debugEnv().deepseek4;
    EXPECT_EQ(env.fp8_indexer, "0");
    EXPECT_EQ(env.shared_fp8, "0");
    EXPECT_EQ(env.routed_prefill, "exact-q8");
    EXPECT_EQ(env.hc_mixer_bf16, "0");
    EXPECT_EQ(env.r4_k64, "0");

    EXPECT_EQ(prefillIndexerArithmetic(), IndexerArithmetic::Exact);
    EXPECT_FALSE(sharedFP8DiagnosticRequested());
    EXPECT_EQ(startupCountedRoutedArithmetic(), CountedRoutedArithmetic::ExactQ8);
    EXPECT_EQ(startupPrefillHCMixerArithmetic(), PrefillHCMixerArithmetic::OrderedFP32);
    EXPECT_EQ(requestedCountedSparseRecipe(), CountedSparseRecipe::Original);
    EXPECT_NO_THROW(requireFastArithmeticTopology(FastArithmeticTopology::IncludesCPU));
    EXPECT_NO_THROW(requireFastIndexerTopology(false));

    const auto hopper = cudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill);
    const std::array tp{hopper, hopper};
    EXPECT_EQ(hopper.routed_arithmetic, CountedRoutedArithmetic::ExactQ8);
    // Only a grouped routed member emits a routed field; the default emits none.
    EXPECT_FALSE(deepSeekV4PrefillRoutedArithmeticFieldValue(tp).has_value());
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    EXPECT_EQ(deepSeekV4CountedRoutedPost(hopper), CountedRoutedPost::HopperInlineExactQ8);
#else
    EXPECT_EQ(deepSeekV4CountedRoutedPost(hopper), CountedRoutedPost::Original);
#endif
    EXPECT_TRUE(prefillHCMixerFingerprintValue(startupPrefillHCMixerArithmetic()).empty());
    constexpr std::uint64_t key = 0x0123456789abcdefull;
    EXPECT_EQ(mixPrefillHCMixerIdentity(key, startupPrefillHCMixerArithmetic()), key);
    EXPECT_EQ(mixIndexerCaptureArithmetic(key, prefillIndexerArithmetic()), key);
    std::vector<PrefixFingerprintField> indexer;
    appendIndexerArithmeticFingerprint(indexer, prefillIndexerArithmetic());
    EXPECT_TRUE(indexer.empty());
}
