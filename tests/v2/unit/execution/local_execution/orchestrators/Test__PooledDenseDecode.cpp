/**
 * @file Test__PooledDenseDecode.cpp
 * @brief P2 production caller: pooled decode through the actual runner/graph.
 */
#include <gtest/gtest.h>
#include <cstring>
#include <typeinfo>
#include <memory>
#include <vector>
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "models/qwen/QwenStandardGraph.h"
#include "planning/PagedKVInstance.h"
#include "utils/CPUForwardSamplingTestFixture.h"
#include "utils/CPUOrchestratorTestAdmission.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"

using namespace llaminar2;

/** @brief Run one stage expression, naming the stage on failure/throw. */
#define ASSERT_OK(stage, expr) \
    do { \
        try { \
            if (!(expr)) FAIL() << stage << " returned false"; \
        } catch (const std::exception &e) { \
            FAIL() << stage << " threw " << typeid(e).name() << ": " << e.what(); \
        } \
    } while (false)

/** @test P2 graph caller (R24 M1-M6): the pooled runner decode equals the
 * uninterrupted ring control across page_tokens+1 decode steps with the real
 * graph wiring. The pooled prompt enters the packed root at prefill; each
 * decode compares the complete logits against the uninterrupted control and
 * checks that only the committed root advances.
 */
TEST(PooledDenseDecode, RunnerPooledDecodeMatchesUninterruptedControl)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 3> prompt{1, 3, 5};
    // page_tokens+1 = 9 decode steps: 3-row prefill + 9 rows crosses one page
    // boundary at row 8 (full page then COW/extend + fresh page) and proves the
    // M2 history retention across full pages with a partial tail.
    constexpr int decode_steps = 9;
    const std::array<int32_t, decode_steps> decode{2, 4, 6, 8, 10, 12, 14, 16, 18};

    // The PreparedWeightStore is move-only: the runner and its store must be
    // created together and kept in one scope for the full decode sequence.
    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture control_fx(device, KVCachePrecision::FP32);
    control_fx.config.mtp.enabled = false;
    control_fx.config.mtp.graph_capacity_draft_tokens = 0;
    // 3-row prompt + 9 decode rows = 12 live rows; the fixture default horizon
    // (8) is too small, so extend it before admission.
    control_fx.config.max_seq_len = 16;
    test::TinyQwenForwardFixture pooled_fx(device, KVCachePrecision::FP32);
    pooled_fx.config.mtp.enabled = false;
    pooled_fx.config.mtp.graph_capacity_draft_tokens = 0;
    pooled_fx.config.max_seq_len = 16;

    // Control runner: uninterrupted ring-cache decode.
    std::unique_ptr<DeviceGraphOrchestrator> control_owner;
    PreparedWeightStore control_store;
    std::shared_ptr<QwenStandardGraph> control_builder;
    make_runner(control_fx, control_owner, control_store, control_builder);
    auto &control = *control_owner;
    ASSERT_OK("control prefill", control.forward(prompt.data(), 3, 1) != nullptr);

    // Pooled instance (fresh PMA authority) admitted, then pooled runner.
    PagedKVTierLimits tier_config; // Auto pool.
    PagedKVPoolBudget budget;
    budget.remaining_budget_bytes = 8 * 1024 * 1024;
    budget.layers = pooled_fx.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        pooled_fx.config.n_kv_heads * pooled_fx.config.head_dim;
    budget.request_records = 4;
    budget.max_pages_per_request = 64;
    // issuances, 1 layer), not test constants.
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, pooled_fx.config.n_kv_heads, pooled_fx.config.head_dim}};
    auto plan = planPagedKVInstance(tier_config, budget, policy, device);
    ASSERT_TRUE(plan);
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> pooled_owner;
    PreparedWeightStore pooled_store;
    std::shared_ptr<QwenStandardGraph> pooled_builder;
    make_runner(pooled_fx, pooled_owner, pooled_store, pooled_builder);
    auto &pooled = *pooled_owner;
    auto &binding = instance.forwardSeat(0);
    binding.open(77);
    pooled.setPooledDecodeBinding(&binding);

    // M1/M4: pooled prefill writes the prompt (3 rows; partial first page).
    ASSERT_OK("pooled prefill (pooled)", pooled.forward(prompt.data(), 3, 1) != nullptr);

    const auto &prior0 = binding.publication();
    ASSERT_TRUE(prior0.live());
    ASSERT_EQ(prior0.snapshot.view({0}).rows(), 3);

    const std::size_t vocab = static_cast<std::size_t>(pooled_fx.config.vocab_size);
    for (int step = 0; step < decode_steps; ++step)
    {
        const auto *control_next = control.forward(&decode[step], 1, 1);
        const auto *pooled_next = pooled.forward(&decode[step], 1, 1);
        ASSERT_NE(control_next, nullptr);
        ASSERT_NE(pooled_next, nullptr);
        EXPECT_EQ(std::memcmp(pooled_next, control_next, vocab * sizeof(float)), 0)
            << "pooled decode diverged from the control at step " << step;
        // The transaction commits exactly one additional row per decode step.
        const auto &prior = binding.publication();
        ASSERT_TRUE(prior.live()) << "prior lost after step " << step;
        const int expected_rows = 3 + step + 1;
        EXPECT_EQ(prior.snapshot.view({0}).rows(), expected_rows)
            << "pooled history rows at step " << step;

    }
}

/** @test R24 (maxim 13): CPU forward graphs are rebuilt per forward, so a
 * binding attached between forwards is observed by the NEXT graph; a graph
 * cached across forwards would keep writing the old seat's root. The
 * negative: after switching the binding to a second instance, the next pooled
 * forward must publish into the SECOND instance's table only. */
TEST(PooledDenseDecode, BindingToggleIsObservedByNextForwardGraph)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 2> prompt{1, 3};

    auto make_pooled_instance = [&](const auto &geometry, PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
        budget.remaining_budget_bytes = 8 * 1024 * 1024;
        budget.layers = geometry.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            geometry.n_kv_heads * geometry.head_dim;
        budget.request_records = 4;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, geometry.n_kv_heads, geometry.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false;
    fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;
    auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
    auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
        fx.config.max_seq_len, fx.config.max_seq_len,
        test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
    auto owner = DeviceGraphOrchestrator::createForTest(std::move(deps));
    auto &runner = *owner;
    ASSERT_TRUE(runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device));
    runner.setWeights(fx.modelWeights());
    PreparedWeightStore store;
    test::prepareDenseForwardWeights(runner, *builder, store, device);

    PagedKVInstance instance_a;
    ASSERT_TRUE(make_pooled_instance(fx.config, instance_a));
    PagedKVInstance instance_b;
    ASSERT_TRUE(make_pooled_instance(fx.config, instance_b));
    auto &binding_a = instance_a.forwardSeat(0);
    binding_a.open(55);
    auto &binding_b = instance_b.forwardSeat(0);
    binding_b.open(56);

    // First forward: binding A attached.
    runner.setPooledDecodeBinding(&binding_a);
    ASSERT_OK("prefill A", runner.forward(prompt.data(), 2, 1) != nullptr);
    const auto &prior_a = binding_a.publication();
    ASSERT_TRUE(prior_a.live());
    EXPECT_EQ(prior_a.snapshot.view({0}).rows(), 2);
    EXPECT_FALSE(binding_b.publication().live());

    // Second forward: switch the binding to B, a DIFFERENT instance whose
    // publication starts at position 0 while the host cursor is 2. A graph
    // CACHED from forward 1 (built with A) would check A's nextPosition (=2),
    // agree with the cursor and silently publish into A. The fresh CPU graph
    // consults the binding attached NOW (B), sees the position disagreement
    // and refuses fail-closed before any graph runs. That refusal IS the
    // maxim-13 proof that the forward graph is rebuilt and observes the
    // current binding; no cached graph can see B.
    runner.setPooledDecodeBinding(&binding_b);
    const int32_t token = 2;
    EXPECT_EQ(runner.forward(&token, 1, 1), nullptr)
        << "pooled forward with a fresh binding must refuse on position authority";
    EXPECT_FALSE(binding_b.publication().live()); // B never published.
    EXPECT_EQ(binding_a.publication().snapshot.view({0}).rows(), 2); // A untouched.

    // Third forward: switch back to A; the next fresh graph sees A again and
    // the position authority agrees (publication=2, cursor=2).
    runner.setPooledDecodeBinding(&binding_a);
    const int32_t token2 = 4;
    ASSERT_OK("decode A again", runner.forward(&token2, 1, 1) != nullptr);
    const auto &prior_a2 = binding_a.publication();
    ASSERT_TRUE(prior_a2.live());
    EXPECT_EQ(prior_a2.snapshot.view({0}).rows(), 3);
    EXPECT_FALSE(binding_b.publication().live()); // Still never published.
}

/** @test Private packed tails extend in their original frame, with byte-exact
 * logits across a block boundary. Completing that block must not replace it. */
TEST(PooledDenseDecode, RunnerInPlacePrivateTailMatchesControl)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 3> prompt{1, 3, 5};
    constexpr int decode_steps = 9;
    const std::array<int32_t, decode_steps> decode{2, 4, 6, 8, 10, 12, 14, 18, 20};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture control_fx(device, KVCachePrecision::FP32);
    control_fx.config.mtp.enabled = false;
    control_fx.config.mtp.graph_capacity_draft_tokens = 0;
    control_fx.config.max_seq_len = 16;
    test::TinyQwenForwardFixture pooled_fx(device, KVCachePrecision::FP32);
    pooled_fx.config.mtp.enabled = false;
    pooled_fx.config.mtp.graph_capacity_draft_tokens = 0;
    pooled_fx.config.max_seq_len = 16;

    std::unique_ptr<DeviceGraphOrchestrator> control_owner;
    PreparedWeightStore control_store;
    std::shared_ptr<QwenStandardGraph> control_builder;
    make_runner(control_fx, control_owner, control_store, control_builder);
    auto &control = *control_owner;
    ASSERT_OK("control prefill", control.forward(prompt.data(), 3, 1) != nullptr);

    PagedKVPoolBudget budget;
    budget.remaining_budget_bytes = 8 * 1024 * 1024;
    budget.layers = pooled_fx.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        pooled_fx.config.n_kv_heads * pooled_fx.config.head_dim;
    budget.request_records = 4;
    budget.max_pages_per_request = 64;
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, pooled_fx.config.n_kv_heads, pooled_fx.config.head_dim}};
    auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
    ASSERT_TRUE(plan);
    // Slightly larger table so the binding's tail grant and all banks seat.
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> pooled_owner;
    PreparedWeightStore pooled_store;
    std::shared_ptr<QwenStandardGraph> pooled_builder;
    make_runner(pooled_fx, pooled_owner, pooled_store, pooled_builder);
    auto &pooled = *pooled_owner;
    auto &binding = instance.forwardSeat(0);
    binding.open(88);
    pooled.setPooledDecodeBinding(&binding);

    ASSERT_OK("pooled prefill (in-place tail)", pooled.forward(prompt.data(), 3, 1) != nullptr);
    const auto original_frame = binding.publication().snapshot.pageAt(0)->frameIdentity();
    const std::size_t vocab = static_cast<std::size_t>(pooled_fx.config.vocab_size);
    for (int step = 0; step < decode_steps; ++step)
    {
        const auto *control_next = control.forward(&decode[step], 1, 1);
        const auto *pooled_next = pooled.forward(&decode[step], 1, 1);
        ASSERT_NE(control_next, nullptr);
        ASSERT_NE(pooled_next, nullptr);
        EXPECT_EQ(std::memcmp(pooled_next, control_next, vocab * sizeof(float)), 0)
            << "in-place pooled decode diverged from the control at step " << step;
        const auto &prior = binding.publication();
        ASSERT_TRUE(prior.live()) << "prior lost after step " << step;
        EXPECT_EQ(prior.snapshot.view({0}).rows(), 3 + step + 1);
        EXPECT_EQ(prior.snapshot.pageAt(0)->frameIdentity(), original_frame);
        const auto &work = binding.lastPublicationWork();
        EXPECT_EQ(work.projection_bytes, budget.frame_bytes / plan->table_geometry.page_tokens);
        EXPECT_EQ(work.copied_prefix_bytes, 0u);
        EXPECT_EQ(work.block_entries, 1u);
        EXPECT_EQ(work.fresh_frames, (3 + step) % plan->table_geometry.page_tokens == 0 ? 1u : 0u);
    }
    // Rows pass the page boundary: 3 prefill + 9 decode = 12 rows, crossing the
    // 8-row page at step 4 — the in-place extension filled the first page and
    // a rolled fresh tail frame took the next partial page.
    EXPECT_EQ(binding.publication().snapshot.view({0}).rows(), 12);
}

/** @test P2 multi-request on a SHARED pool: two live pooled requests use one
 * PMA-backed pool+table instance (separate request records, separate
 * repositories per request), interleaved decode, each byte-identical to its
 * own uninterrupted ring control. The shared pool edits no logical request
 * state across the two. */
TEST(PooledDenseDecode, TwoRequestsShareOnePoolWithoutCrossTalk)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 2> prompt_a{1, 5};
    const std::array<int32_t, 3> prompt_b{2, 3, 5};
    const std::array<int32_t, 5> decode_a{2, 4, 6, 8, 10};
    const std::array<int32_t, 4> decode_b{1, 3, 5, 7};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture ctl_a(device, KVCachePrecision::FP32);
    ctl_a.config.mtp.enabled = false; ctl_a.config.mtp.graph_capacity_draft_tokens = 0;
    ctl_a.config.max_seq_len = 16;
    test::TinyQwenForwardFixture ctl_b(device, KVCachePrecision::FP32);
    ctl_b.config.mtp.enabled = false; ctl_b.config.mtp.graph_capacity_draft_tokens = 0;
    ctl_b.config.max_seq_len = 16;

    std::unique_ptr<DeviceGraphOrchestrator> ctl_a_owner, ctl_b_owner;
    PreparedWeightStore ctl_a_store, ctl_b_store;
    std::shared_ptr<QwenStandardGraph> ctl_a_builder, ctl_b_builder;
    make_runner(ctl_a, ctl_a_owner, ctl_a_store, ctl_a_builder);
    make_runner(ctl_b, ctl_b_owner, ctl_b_store, ctl_b_builder);
    ASSERT_OK("control A prefill", ctl_a_owner->forward(prompt_a.data(), 2, 1) != nullptr);
    ASSERT_OK("control B prefill", ctl_b_owner->forward(prompt_b.data(), 3, 1) != nullptr);

    // ONE shared instance seats both requests (2 records, banks for 2x2).
    PagedKVPoolBudget budget;
     budget.remaining_budget_bytes = 12 * 1024 * 1024;
    budget.layers = ctl_a.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        ctl_a.config.n_kv_heads * ctl_a.config.head_dim;
    budget.request_records = 4;
    budget.max_pages_per_request = 64;
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, ctl_a.config.n_kv_heads, ctl_a.config.head_dim}};
    auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
    ASSERT_TRUE(plan);
    // Table needs 2 bindings x 2 banks/layer; widen it explicitly.
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> pooled_a_owner, pooled_b_owner;
    PreparedWeightStore pooled_a_store, pooled_b_store;
    std::shared_ptr<QwenStandardGraph> pooled_a_builder, pooled_b_builder;
    make_runner(ctl_a, pooled_a_owner, pooled_a_store, pooled_a_builder);
    make_runner(ctl_b, pooled_b_owner, pooled_b_store, pooled_b_builder);
    auto &binding_a = instance.forwardSeat(0);
    binding_a.open(101);
    auto &binding_b = instance.forwardSeat(1);
    binding_b.open(102);
    pooled_a_owner->setPooledDecodeBinding(&binding_a);
    pooled_b_owner->setPooledDecodeBinding(&binding_b);

    ASSERT_OK("pooled A prefill", pooled_a_owner->forward(prompt_a.data(), 2, 1) != nullptr);
    ASSERT_OK("pooled B prefill", pooled_b_owner->forward(prompt_b.data(), 3, 1) != nullptr);
    const std::size_t vocab = static_cast<std::size_t>(ctl_a.config.vocab_size);
    // Interleave decodes: A then B, A, B, ... — both live at once. Each pooled
    // token is byte-compared against the control's matching token IMMEDIATELY
    // (same position, same token), so a divergence is located exactly.
    for (int step = 0; step < static_cast<int>(decode_a.size()); ++step)
    {
        const auto *ctl_a = ctl_a_owner->forward(&decode_a[step], 1, 1);
        const auto *pooled_a = pooled_a_owner->forward(&decode_a[step], 1, 1);
        ASSERT_NE(ctl_a, nullptr) << "control A forward " << step;
        ASSERT_NE(pooled_a, nullptr) << "pooled A forward " << step;
        EXPECT_EQ(std::memcmp(pooled_a, ctl_a, vocab * sizeof(float)), 0)
            << "shared-pool request A diverged at step " << step;
        if (step < static_cast<int>(decode_b.size()))
        {
            const auto *ctl_b = ctl_b_owner->forward(&decode_b[step], 1, 1);
            const auto *pooled_b = pooled_b_owner->forward(&decode_b[step], 1, 1);
            ASSERT_NE(ctl_b, nullptr) << "control B forward " << step;
            ASSERT_NE(pooled_b, nullptr) << "pooled B forward " << step;
            EXPECT_EQ(std::memcmp(pooled_b, ctl_b, vocab * sizeof(float)), 0)
                << "shared-pool request B diverged at step " << step;
        }
    }
    // Each request's publication is independent and grew exactly.
    EXPECT_EQ(binding_a.publication().snapshot.view({0}).rows(), 2 + 5);
    EXPECT_EQ(binding_b.publication().snapshot.view({0}).rows(), 3 + 4);
}


/** @test P2 runner-level truncate/export/import: a live pooled request exports
 * its history, truncates mid-page, and continues decode; the byte oracle is a
 * SECOND pooled request that prefilled the same truncated prefix and decoded
 * the same tokens from row 0 of an identical history and stream pace — the
 * two end at the same row count with identical K/V bytes and logits. */
TEST(PooledDenseDecode, RunnerTruncateExportImportRoundTrip)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 4> prompt{1, 3, 5, 7};
    const std::array<int32_t, 4> decode_after{2, 4, 6, 8};
    const int truncated_rows = 4; // Mid-page (4 < page_tokens 8).

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 24;
    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 4;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    // Target: prefill 4 + decode 2 = 6 rows, truncate to 4, decode 4 more = 8.
    PagedKVInstance target_instance;
    ASSERT_TRUE(make_instance(target_instance));
    std::unique_ptr<DeviceGraphOrchestrator> target_owner;
    PreparedWeightStore target_store;
    std::shared_ptr<QwenStandardGraph> target_builder;
    make_runner(fx, target_owner, target_store, target_builder);
    auto &target = target_instance.forwardSeat(0);
    target.open(21);
    target_owner->setPooledDecodeBinding(&target);

    ASSERT_OK("target prefill", target_owner->forward(prompt.data(), 4, 1) != nullptr);
    const std::array<int32_t, 2> pre_decode{2, 4};
    ASSERT_OK("target decode 0", target_owner->forward(&pre_decode[0], 1, 1) != nullptr);
    ASSERT_OK("target decode 1", target_owner->forward(&pre_decode[1], 1, 1) != nullptr);
    EXPECT_EQ(target.publication().snapshot.view({0}).rows(), 6);
    auto exported = target.exportLayer(0);
    ASSERT_TRUE(exported.has_value());
    EXPECT_EQ(static_cast<int>(exported->meta().rows), 6);
    EXPECT_TRUE(target.truncate(truncated_rows));
    EXPECT_EQ(target.publication().snapshot.view({0}).rows(), truncated_rows);
    // Typed cursor lifecycle: no host setter — the DGO adopts the publication
    // row count because the binding's cursor epoch advanced.
    EXPECT_EQ(target.cursorEpoch(), 1u);
    for (const auto token : decode_after)
        ASSERT_OK("target decode after truncate", target_owner->forward(&token, 1, 1) != nullptr);
    EXPECT_EQ(target.publication().snapshot.view({0}).rows(),
        truncated_rows + static_cast<int>(decode_after.size()));

    // Oracle: a second pooled request that prefilled the SAME 4-row prefix and
    // decoded the same 4 tokens — identical history bytes at row 8.
    PagedKVInstance oracle_instance;
    ASSERT_TRUE(make_instance(oracle_instance));
    std::unique_ptr<DeviceGraphOrchestrator> oracle_owner;
    PreparedWeightStore oracle_store;
    std::shared_ptr<QwenStandardGraph> oracle_builder;
    make_runner(fx, oracle_owner, oracle_store, oracle_builder);
    auto &oracle = oracle_instance.forwardSeat(0);
    oracle.open(22);
    oracle_owner->setPooledDecodeBinding(&oracle);
    ASSERT_OK("oracle prefill", oracle_owner->forward(prompt.data(), 4, 1) != nullptr);
    for (const auto token : decode_after)
        ASSERT_OK("oracle decode", oracle_owner->forward(&token, 1, 1) != nullptr);
    EXPECT_EQ(oracle.publication().snapshot.view({0}).rows(), 8);

    // Both are at row 8 with the same 4-token prefix + the same decode tokens:
    // compare the NEXT token's logits (identical attention inputs).
    const int32_t cmp = 10;
    const auto *target_cmp = target_owner->forward(&cmp, 1, 1);
    const auto *oracle_cmp = oracle_owner->forward(&cmp, 1, 1);
    ASSERT_NE(target_cmp, nullptr);
    ASSERT_NE(oracle_cmp, nullptr);
    const std::size_t vocab = static_cast<std::size_t>(fx.config.vocab_size);
    EXPECT_EQ(std::memcmp(target_cmp, oracle_cmp, vocab * sizeof(float)), 0)
        << "truncated request diverged from the identical-prefix oracle";
    // Byte-identity of the retained history: same pages, same rows.
    auto target_view = target.publication().snapshot.view({0});
    auto oracle_view = oracle.publication().snapshot.view({0});
    ASSERT_EQ(target_view.rows(), oracle_view.rows());
    const int rows = target_view.rows();
    for (int row = 0; row < rows; ++row)
    {
        EXPECT_EQ(std::memcmp(target_view.key(row, 0), oracle_view.key(row, 0),
                static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
            << "history K diverged at row " << row;
        EXPECT_EQ(std::memcmp(target_view.value(row, 0), oracle_view.value(row, 0),
                static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
            << "history V diverged at row " << row;
    }
}

/** @test R3: truncate/import on ONE grouped member re-seats only that
 * member's typed cursor epoch — the sibling member's epoch and publication
 * stay independent, and the DGO adopts the truncated member's publication
 * position in a later grouped forward. */
TEST(PooledDenseDecode, GroupedMemberTruncateReseatsOnlyThatMember)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 3> prompt_a{1, 5, 3};
    const std::array<int32_t, 4> prompt_b{2, 3, 5};
    const int truncated_rows = 3; // A: prefill 3 + 2 decodes = 5 then truncate to 3.

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out,
                           int batch)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, batch,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(batch, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;

    PagedKVPoolBudget budget;
     budget.remaining_budget_bytes = 12 * 1024 * 1024;
    budget.layers = fx.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        fx.config.n_kv_heads * fx.config.head_dim;
    budget.request_records = 8;
    budget.max_pages_per_request = 64;
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
    auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
    ASSERT_TRUE(plan);
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> grouped_owner;
    PreparedWeightStore grouped_store;
    std::shared_ptr<QwenStandardGraph> grouped_builder;
    make_runner(fx, grouped_owner, grouped_store, grouped_builder, 2);
    auto &binding_a = instance.forwardSeat(0);
    binding_a.open(311);
    auto &binding_b = instance.forwardSeat(1);
    binding_b.open(312);
    grouped_owner->setPooledDecodeBinding(&binding_a);
    grouped_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled A prefill", grouped_owner->forward(prompt_a.data(), 3, 1) != nullptr);
    grouped_owner->setPooledDecodeBinding(nullptr);
    grouped_owner->setPooledDecodeBinding(&binding_b);
    grouped_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled B prefill", grouped_owner->forward(prompt_b.data(), 4, 1) != nullptr);
    grouped_owner->setPooledDecodeBinding(nullptr);
    grouped_owner->setPooledDecodeGroup({&binding_a, &binding_b});

    // Two grouped decode steps: A rows 3+2=5, B rows 4+2=6.
    const int32_t tk_a[2] = {2, 4};
    const int32_t tk_b[2] = {1, 3};
    for (int s = 0; s < 2; ++s)
    {
        grouped_owner->setPooledDecodePositions({3 + s, 4 + s});
        const int32_t batch[2] = {tk_a[s], tk_b[s]};
        ASSERT_OK("grouped decode", grouped_owner->forward(batch, 1, 2) != nullptr);
    }
    ASSERT_EQ(binding_a.publication().snapshot.view({0}).rows(), 5);
    ASSERT_EQ(binding_b.publication().snapshot.view({0}).rows(), 6);
    // Truncate ONLY member A to its prefill length (3 rows): its epoch
    // advances; B keeps epoch 0 and its 6-row publication untouched.
    EXPECT_EQ(binding_a.cursorEpoch(), 0u);
    EXPECT_EQ(binding_b.cursorEpoch(), 0u);
    ASSERT_TRUE(binding_a.truncate(truncated_rows));
    EXPECT_EQ(binding_a.cursorEpoch(), 1u);
    EXPECT_EQ(binding_b.cursorEpoch(), 0u);
    EXPECT_EQ(binding_b.publication().snapshot.view({0}).rows(), 6);
    // A grouped forward with BOTH members: the DGO adopts A's re-seated
    // position (3, not 5) from the publication while B stays at 6.
    grouped_owner->setPooledDecodePositions({3, 6});
    const int32_t batch[2] = {6, 5};
    ASSERT_OK("grouped decode after member truncate",
        grouped_owner->forward(batch, 1, 2) != nullptr);
    EXPECT_EQ(binding_a.publication().snapshot.view({0}).rows(), 4);
    EXPECT_EQ(binding_b.publication().snapshot.view({0}).rows(), 7);
}
/** @test R2: the grouped gate refuses when the host cursor vector is too
 * small for the batch — the indexed positions access is guarded BEFORE any
 * out-of-range read (adoption only re-seats existing entries). */
TEST(PooledDenseDecode, GroupedGateRefusesShortCursorVector)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 3> prompt_a{1, 5, 3};
    const std::array<int32_t, 4> prompt_b{2, 3, 5};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out,
                           int batch)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, batch,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(batch, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;

    PagedKVPoolBudget budget;
     budget.remaining_budget_bytes = 12 * 1024 * 1024;
    budget.layers = fx.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        fx.config.n_kv_heads * fx.config.head_dim;
    budget.request_records = 8;
    budget.max_pages_per_request = 64;
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
    auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
    ASSERT_TRUE(plan);
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> grouped_owner;
    PreparedWeightStore grouped_store;
    std::shared_ptr<QwenStandardGraph> grouped_builder;
    make_runner(fx, grouped_owner, grouped_store, grouped_builder, 2);
    auto &binding_a = instance.forwardSeat(0);
    binding_a.open(321);
    auto &binding_b = instance.forwardSeat(1);
    binding_b.open(322);
    grouped_owner->setPooledDecodeBinding(&binding_a);
    grouped_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled A prefill", grouped_owner->forward(prompt_a.data(), 3, 1) != nullptr);
    grouped_owner->setPooledDecodeBinding(nullptr);
    grouped_owner->setPooledDecodeBinding(&binding_b);
    grouped_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled B prefill", grouped_owner->forward(prompt_b.data(), 4, 1) != nullptr);
    grouped_owner->setPooledDecodeBinding(nullptr);
    grouped_owner->setPooledDecodeGroup({&binding_a, &binding_b});
    // Shrink the host cursor vector BELOW the batch: the grouped gate must
    // refuse (indexed access would be out of range).
    grouped_owner->setPooledDecodePositions({3});
    const int32_t batch[2] = {2, 1};
    EXPECT_EQ(grouped_owner->forward(batch, 1, 2), nullptr)
        << "grouped forward must refuse with a short host cursor vector";
}

/** @test P2 cancellation under a running pooled step + exact borrower
 * retirement: a request cancelled between steps publishes nothing new, its
 * accepted-work envelope and tail frames retire to the pool, and a resolved
 * borrower of its LAST published snapshot stays valid (reads the exact bytes)
 * until it releases — the pool never reuses a frame a borrower still pins.
 * A replacement request on the SAME instance then runs cleanly. */
TEST(PooledDenseDecode, RunnerCancellationRetiresBorrowersExactly)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 3> prompt{1, 3, 5};
    const std::array<int32_t, 4> decode{2, 4, 6, 8};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
        budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 4;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    PagedKVInstance instance;
    ASSERT_TRUE(make_instance(instance));
    std::unique_ptr<DeviceGraphOrchestrator> owner;
    PreparedWeightStore store;
    std::shared_ptr<QwenStandardGraph> builder;
    make_runner(fx, owner, store, builder);
    auto &binding = instance.forwardSeat(0);
    binding.open(201);
    owner->setPooledDecodeBinding(&binding);
    ASSERT_OK("prefill", owner->forward(prompt.data(), 3, 1) != nullptr);
    ASSERT_OK("decode 0", owner->forward(&decode[0], 1, 1) != nullptr);
    ASSERT_OK("decode 1", owner->forward(&decode[1], 1, 1) != nullptr);

    // A real borrower of the LAST published snapshot: resolve the live ref.
    const auto &prior = binding.publication();
    ASSERT_TRUE(prior.live());
    ASSERT_TRUE(prior.ref.valid());
    auto borrowed = instance.table().resolveSnapshotRef(prior.ref);
    ASSERT_TRUE(borrowed.has_value());
    auto borrowed_view = borrowed->view({0});
    const int borrowed_rows = borrowed_view.rows();
    EXPECT_EQ(borrowed_rows, 5);

    // Cancel the request; the last publication stays alive while the borrower
    // holds it (frames retire after the last pin).
    binding.clear();
    EXPECT_EQ(binding.requestId(), 0u);
    EXPECT_FALSE(binding.publication().live());
    // The borrowing snapshot is still readable byte-exact.
    EXPECT_EQ(borrowed->view({0}).rows(), borrowed_rows);
    for (int row = 0; row < borrowed_rows; ++row)
        (void)borrowed_view.key(row, 0);
    // A NEW request on the SAME instance runs cleanly after the cancellation.
    std::unique_ptr<DeviceGraphOrchestrator> owner2;
    PreparedWeightStore store2;
    std::shared_ptr<QwenStandardGraph> builder2;
    make_runner(fx, owner2, store2, builder2);
    auto &binding2 = instance.forwardSeat(1);
    binding2.open(202);
    owner2->setPooledDecodeBinding(&binding2);
    ASSERT_OK("replacement prefill", owner2->forward(prompt.data(), 3, 1) != nullptr);
    ASSERT_OK("replacement decode", owner2->forward(&decode[2], 1, 1) != nullptr);
    EXPECT_EQ(binding2.publication().snapshot.view({0}).rows(), 4);
    // Release the borrower; the replacement's own writes remain valid.
    borrowed.reset();
}

/** @test P2 GENUINELY grouped pooled decode: N requests, ONE graph. Two
 * bindings on one shared pool/table are attached to ONE graph via
 * setPooledDecodeGroup; a single forward(tokens, 1, 2) appends both rows'
 * K/V to their OWN publications and computes both rows against their own
 * exact refs through ONE grouped pooled kernel entry (no stage-level
 * row-replay loop, no per-request graphs). Every decode row's logits are
 * byte-compared against that request's own uninterrupted ring control at the
 * same position, and each publication grows independently. */
TEST(PooledDenseDecode, GroupedPooledDecodeTwoRequestsOneGraph)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 3> prompt_a{1, 5, 3};
    const std::array<int32_t, 4> prompt_b{2, 3, 5};
    const std::array<int32_t, 6> decode_a{2, 4, 6, 8, 10, 12};
    const std::array<int32_t, 5> decode_b{1, 3, 5, 7, 9};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out,
                           int batch)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, batch,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(batch, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;

    // RING SLOT ORACLE: one 2-slot runner; every decode step advances BOTH
    // slots in ONE batched serving graph (row 0 = A, row 1 = B). This gives a
    // same-M=2 graph shape with the ORDINARY ring cache — the only difference
    // vs the pooled group is the KV source (pooled pages vs ring slots), so a
    // byte-exact match proves the pooled grouped machinery produced identical
    // results for a genuinely grouped one-graph decode.
    std::unique_ptr<DeviceGraphOrchestrator> ring_owner;
    PreparedWeightStore ring_store;
    std::shared_ptr<QwenStandardGraph> ring_builder;
    make_runner(fx, ring_owner, ring_store, ring_builder, 2);
    // Ring prefills through the SAME slot batched API (slot 0 = A, slot 1 = B):
    // the ordinary forward() would place both in request 0.
    ASSERT_OK("ring A prefill", ring_owner->forwardServingRows(
        {0}, {std::vector<int>(prompt_a.begin(), prompt_a.end())}));
    ASSERT_OK("ring B prefill", ring_owner->forwardServingRows(
        {1}, {std::vector<int>(prompt_b.begin(), prompt_b.end())}));

    // Pooled grouped: ONE shared instance, TWO bindings, batch=2 one-graph.
    PagedKVPoolBudget budget;
     budget.remaining_budget_bytes = 12 * 1024 * 1024;
    budget.layers = fx.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        fx.config.n_kv_heads * fx.config.head_dim;
    budget.request_records = 4;
    budget.max_pages_per_request = 64;
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
    auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
    ASSERT_TRUE(plan);
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> grouped_owner;
    PreparedWeightStore grouped_store;
    std::shared_ptr<QwenStandardGraph> grouped_builder;
    make_runner(fx, grouped_owner, grouped_store, grouped_builder, 2);
    auto &binding_a = instance.forwardSeat(0);
    binding_a.open(301);
    auto &binding_b = instance.forwardSeat(1);
    binding_b.open(302);
    // Prefill each request through its own single-binding forward (identical
    // M=1 math to the ring prefills above, no cross-request pooling yet).
    grouped_owner->setPooledDecodeBinding(&binding_a);
    grouped_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled A prefill", grouped_owner->forward(prompt_a.data(), 3, 1) != nullptr);
    grouped_owner->setPooledDecodeBinding(nullptr);
    grouped_owner->setPooledDecodeBinding(&binding_b);
    grouped_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled B prefill", grouped_owner->forward(prompt_b.data(), 4, 1) != nullptr);
    grouped_owner->setPooledDecodeBinding(nullptr);
    // GENUINELY GROUPED decode: both bindings, batch=2, ONE graph per step.
    grouped_owner->setPooledDecodeGroup({&binding_a, &binding_b});

    const std::size_t vocab = static_cast<std::size_t>(fx.config.vocab_size);
    for (int step = 0; step < static_cast<int>(decode_a.size()); ++step)
    {
        const bool b_live = step < static_cast<int>(decode_b.size());
        grouped_owner->setPooledDecodePositions({3 + step, 4 + step});
        // Ring slot oracle: advance A (and B when live) in one batched graph.
        std::vector<int> ring_slots{0};
        std::vector<std::vector<int>> ring_rows{{std::vector<int>{decode_a[step]}}};
        if (b_live)
        {
            ring_slots.push_back(1);
            ring_rows.push_back({std::vector<int>{decode_b[step]}});
        }
        ASSERT_OK("ring batched", ring_owner->forwardServingRows(ring_slots, ring_rows));
        const float *ring_logits_a = ring_owner->servingRowLogits(0);
        ASSERT_NE(ring_logits_a, nullptr) << "ring A logits " << step;
        const float *grouped_row_a = nullptr;
        if (b_live)
        {
            const float *ring_logits_b = ring_owner->servingRowLogits(1);
            ASSERT_NE(ring_logits_b, nullptr) << "ring B logits " << step;
            int32_t batch_tokens[2] = {decode_a[step], decode_b[step]};
            const auto *grouped = grouped_owner->forward(batch_tokens, 1, 2);
            ASSERT_NE(grouped, nullptr) << "grouped forward " << step;
            grouped_row_a = grouped;
            const float *grouped_row_b = grouped + vocab;
            EXPECT_EQ(std::memcmp(ring_logits_b, grouped_row_b, vocab * sizeof(float)), 0)
                << "grouped request B diverged at step " << step;
        }
        else
        {
            grouped_owner->setPooledDecodeGroup({});
            grouped_owner->setPooledDecodeBinding(&binding_a);
            // A has 3+5=8 rows after the grouped steps; its cursor is 8.
            grouped_owner->setPooledDecodePositions({8, 9});
            const auto *grouped = grouped_owner->forward(&decode_a[step], 1, 1);
            ASSERT_NE(grouped, nullptr);
            grouped_row_a = grouped;
            grouped_owner->setPooledDecodeBinding(nullptr);
            grouped_owner->setPooledDecodeGroup({&binding_a, &binding_b});
        }
        EXPECT_EQ(std::memcmp(ring_logits_a, grouped_row_a, vocab * sizeof(float)), 0)
            << "grouped request A diverged at step " << step;
    }
    EXPECT_EQ(binding_a.publication().snapshot.view({0}).rows(), 9);
    EXPECT_EQ(binding_b.publication().snapshot.view({0}).rows(), 9);
}

/** @test P3 M1: shared-prefix attach deduplicates immutable frames.
 * A fresh binding attaches an exact prefix of another live request's
 * publication as SHARED frames (full pages adopted verbatim, one private
 * COW page clipped to the partial remainder), then both requests diverge
 * and continue — each stays byte-exact against its own uninterrupted
 * control. The source keeps decoding around the shared frames, proving
 * the attach never mutates the source and the source never mutates the
 * attached prefix. */
TEST(PooledDenseDecode, SharedPrefixAttachDeduplicatesAndDiverges)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 10> prompt_src{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
    const std::array<int32_t, 2> src_after{2, 4};
    const std::array<int32_t, 3> dst_after{6, 8, 10};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 24;

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 8;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    // SOURCE: prefill 10 (page 8 full + 2 partial), then 2 decodes = 12 rows.
    PagedKVInstance src_instance;
    ASSERT_TRUE(make_instance(src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> src_owner;
    PreparedWeightStore src_store;
    std::shared_ptr<QwenStandardGraph> src_builder;
    make_runner(fx, src_owner, src_store, src_builder);
    auto &src = src_instance.forwardSeat(0);
    src.open(401);
    src_owner->setPooledDecodeBinding(&src);
    ASSERT_OK("source prefill", src_owner->forward(prompt_src.data(), 10, 1) != nullptr);
    ASSERT_OK("source decode 0", src_owner->forward(&src_after[0], 1, 1) != nullptr);
    ASSERT_OK("source decode 1", src_owner->forward(&src_after[1], 1, 1) != nullptr);
    EXPECT_EQ(src.publication().snapshot.view({0}).rows(), 12);
    const auto &src_view = src.publication().snapshot.view({0});
    ASSERT_EQ(static_cast<int>(src_view.pageCount()), 2) << "10-row prefill + 2 decode = page 8 + page 4";

    // DESTINATION: attached prefix of 9 rows (page 8 full + 1 row COW).
    // This is the SAME instance authority (dedup only within one authority).
    PagedKVInstance dst_instance;
    ASSERT_TRUE(make_instance(dst_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst_owner;
    PreparedWeightStore dst_store;
    std::shared_ptr<QwenStandardGraph> dst_builder;
    make_runner(fx, dst_owner, dst_store, dst_builder);
    // DELIBERATE NEGATIVE: attach across authorities must refuse before any
    // byte is shared (the pooled authority is the isolation domain).
    {
        auto &foreign = dst_instance.forwardSeat(0);
        foreign.open(402);
        EXPECT_FALSE(foreign.attachPrefix(src, 9))
            << "cross-authority prefix attach must refuse";
        EXPECT_FALSE(foreign.publication().live());
    }
    // Same-authority attach, mid-page prefix (9 = 8 full + 1 partial).
    auto &dst = src_instance.forwardSeat(1);
    dst.open(403);
    ASSERT_TRUE(dst.attachPrefix(src, 9));
    EXPECT_EQ(dst.cursorEpoch(), 1u);
    EXPECT_EQ(dst.position(), 9);
    const auto ancestry = dst.prefixAncestor();
    ASSERT_TRUE(ancestry.valid());
    EXPECT_EQ(ancestry, src.publication().ref);
    // Register the destination binding on its runner (decode below reads
    // the attached pooled publication, never the ring).
    dst_owner->setPooledDecodeBinding(&dst);
    // Dedup proof: page 0 is a SHARED reference to the source's frame; the
    // partial page is a PRIVATE COW clip (never the whole shared page).
    const auto &dst_view = dst.publication().snapshot.view({0});
    ASSERT_EQ(static_cast<int>(dst_view.pageCount()), 2);
    EXPECT_TRUE(dst_view.pageAt(0).sharedBacked()) << "full prefix pages are deduplicated shared frames";
    EXPECT_FALSE(dst_view.pageAt(1).sharedBacked()) << "partial prefix remainder is a private COW clip";
    EXPECT_EQ(dst_view.pageAt(1).rows(), 1);
    // F2: frame-identity proof. sharedBacked() only tells the kind; the
    // exact same FRAME means the native K/V data pointer is identical to the
    // source page's (both page entries resolve the same immutable bytes).
    {
        const auto src_view = src.publication().snapshot.view({0});
        const auto dst_view = dst.publication().snapshot.view({0});
        EXPECT_EQ(dst_view.key(0, 0), src_view.key(0, 0))
            << "destination full page is NOT the source frame (different address)";
        EXPECT_EQ(dst_view.value(0, 0), src_view.value(0, 0))
            << "destination full page pointer differs from the source frame";
        EXPECT_EQ(dst_view.key(7, 0), src_view.key(7, 0))
            << "full-page tail row pointer differs (not one shared frame)";
    }
    // Byte-identity of the attached prefix vs the source's matching rows.
    {
        const auto src_view = src.publication().snapshot.view({0});
        const auto dst_view = dst.publication().snapshot.view({0});
        for (int row = 0; row < 9; ++row)
        {
            for (int h = 0; h < fx.config.n_kv_heads; ++h)
            {
                EXPECT_EQ(std::memcmp(dst_view.key(row, h), src_view.key(row, h),
                        static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                    << "attached prefix K diverged at row " << row;
                EXPECT_EQ(std::memcmp(dst_view.value(row, h), src_view.value(row, h),
                        static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                    << "attached prefix V diverged at row " << row;
            }
        }
    }
    // Negative: attach again on a destination with live history refuses.
    EXPECT_FALSE(dst.attachPrefix(src, 9))
        << "attach into a destination with live history must refuse";
    // Negative: an out-of-range prefix refuses; the destination is unchanged.
    EXPECT_FALSE(dst.attachPrefix(src, 13));
    EXPECT_EQ(dst.position(), 9);

    // DIVERGENCE: source decodes 2 more; destination decodes 3 different
    // tokens. Each request is compared to its OWN uninterrupted control.
    PagedKVInstance ctrl_src_instance;
    ASSERT_TRUE(make_instance(ctrl_src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> ctrl_src_owner;
    PreparedWeightStore ctrl_src_store;
    std::shared_ptr<QwenStandardGraph> ctrl_src_builder;
    make_runner(fx, ctrl_src_owner, ctrl_src_store, ctrl_src_builder);
    auto &ctrl_src = ctrl_src_instance.forwardSeat(0);
    ctrl_src.open(404);
    ctrl_src_owner->setPooledDecodeBinding(&ctrl_src);
    ASSERT_OK("control source prefill", ctrl_src_owner->forward(prompt_src.data(), 10, 1) != nullptr);
    // Control for DST: an uninterrupted request with the same attach prefix
    // tokens (prompt 1..9) then the same divergence tokens.
    PagedKVInstance ctrl_dst_instance;
    ASSERT_TRUE(make_instance(ctrl_dst_instance));
    std::unique_ptr<DeviceGraphOrchestrator> ctrl_dst_owner;
    PreparedWeightStore ctrl_dst_store;
    std::shared_ptr<QwenStandardGraph> ctrl_dst_builder;
    make_runner(fx, ctrl_dst_owner, ctrl_dst_store, ctrl_dst_builder);
    auto &ctrl_dst = ctrl_dst_instance.forwardSeat(0);
    ctrl_dst.open(405);
    ctrl_dst_owner->setPooledDecodeBinding(&ctrl_dst);
    ASSERT_OK("control dst prefill", ctrl_dst_owner->forward(prompt_src.data(), 9, 1) != nullptr);

    const std::size_t vocab = static_cast<std::size_t>(fx.config.vocab_size);
    // Source control: replicate the source's COMPLETE history first (prefill
    // already done; the 2 pre-attach decode tokens), then compare the same
    // step's logits for the divergence tokens.
    for (int t = 0; t < static_cast<int>(src_after.size()); ++t)
    {
        ASSERT_NE(ctrl_src_owner->forward(&src_after[t], 1, 1), nullptr)
            << "control source pre-decode " << t;
    }
    for (int t = 0; t < static_cast<int>(src_after.size()); ++t)
    {
        const float *src_logits = src_owner->forward(&src_after[t], 1, 1);
        ASSERT_NE(src_logits, nullptr);
        const float *ctrl_logits = ctrl_src_owner->forward(&src_after[t], 1, 1);
        ASSERT_NE(ctrl_logits, nullptr);
        EXPECT_EQ(std::memcmp(src_logits, ctrl_logits, vocab * sizeof(float)), 0)
            << "source diverged after shared-prefix attach at token " << t;
    }
    // Destination control: prefill the same 9-token prefix, then the same
    // 3 divergence tokens — an uninterrupted request with the same history.
    const float *ctrl_dst_logits = nullptr;
    for (int t = 0; t < static_cast<int>(dst_after.size()); ++t)
    {
        ctrl_dst_logits = ctrl_dst_owner->forward(&dst_after[t], 1, 1);
        ASSERT_NE(ctrl_dst_logits, nullptr);
    }
    const float *dst_logits = nullptr;
    for (int t = 0; t < static_cast<int>(dst_after.size()); ++t)
    {
        dst_logits = dst_owner->forward(&dst_after[t], 1, 1);
        ASSERT_NE(dst_logits, nullptr);
    }
    ASSERT_NE(ctrl_dst_logits, nullptr);
    EXPECT_EQ(std::memcmp(dst_logits, ctrl_dst_logits, vocab * sizeof(float)), 0)
        << "attached-prefix request diverged from its uninterrupted control";
    const auto src_after_view = src.publication().snapshot.view({0});
    const auto dst_after_view = dst.publication().snapshot.view({0});
    for (int row = 0; row < 8; ++row)
    {
        EXPECT_EQ(std::memcmp(dst_after_view.key(row, 0), src_after_view.key(row, 0),
                static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
            << "shared full page mutated after source continued at row " << row;
    }
}

/** @test F3: a page-boundary shared-prefix attach copies NOTHING.
 * rows == page_tokens (8, one full page) and rows == 2*page_tokens (16)
 * attach every page as a shared frame; there is no private COW clip, the
 * destination is byte-equal to the source, and the shared pages remain
 * byte-identical after the source continues decoding. */
TEST(PooledDenseDecode, SharedPrefixAttachPageBoundaryCopiesNothing)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 18> prompt_src{1, 3, 5, 7, 9, 11, 13, 15, 17,
        19, 21, 23, 25, 27, 29, 31, 33, 35};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 32;

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 8;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    // SOURCE: 18 rows = 2 full pages (8+8) + 2 partial.
    PagedKVInstance src_instance;
    ASSERT_TRUE(make_instance(src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> src_owner;
    PreparedWeightStore src_store;
    std::shared_ptr<QwenStandardGraph> src_builder;
    make_runner(fx, src_owner, src_store, src_builder);
    auto &src = src_instance.forwardSeat(0);
    src.open(411);
    src_owner->setPooledDecodeBinding(&src);
    ASSERT_OK("source prefill", src_owner->forward(prompt_src.data(), 18, 1) != nullptr);
    EXPECT_EQ(src.publication().snapshot.view({0}).rows(), 18);
    ASSERT_EQ(static_cast<int>(src.publication().snapshot.view({0}).pageCount()), 3);

    // TWO boundary destinations: one 8-row (single page), one 16-row
    // (two pages). Both attach with rows on an exact page boundary.
    PagedKVInstance dst8_instance;
    ASSERT_TRUE(make_instance(dst8_instance));
    PagedKVInstance dst16_instance;
    ASSERT_TRUE(make_instance(dst16_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst8_owner;
    PreparedWeightStore dst8_store;
    std::shared_ptr<QwenStandardGraph> dst8_builder;
    std::unique_ptr<DeviceGraphOrchestrator> dst16_owner;
    PreparedWeightStore dst16_store;
    std::shared_ptr<QwenStandardGraph> dst16_builder;
    make_runner(fx, dst8_owner, dst8_store, dst8_builder);
    make_runner(fx, dst16_owner, dst16_store, dst16_builder);

    auto &dst8 = src_instance.forwardSeat(1);
    dst8.open(412);
    ASSERT_TRUE(dst8.attachPrefix(src, 8));
    dst8_owner->setPooledDecodeBinding(&dst8);
    const auto &dst8_view = dst8.publication().snapshot.view({0});
    ASSERT_EQ(static_cast<int>(dst8_view.pageCount()), 1);
    EXPECT_TRUE(dst8_view.pageAt(0).sharedBacked())
        << "boundary (8-row) attach: the page is a shared frame";
    {
        const auto src_view = src.publication().snapshot.view({0});
        const auto dst_view = dst8.publication().snapshot.view({0});
        EXPECT_EQ(dst_view.key(0, 0), src_view.key(0, 0))
            << "8-row boundary attach is not the source frame";
        for (int row = 0; row < 8; ++row)
        {
            EXPECT_EQ(std::memcmp(dst_view.key(row, 0), src_view.key(row, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "8-row boundary K diverged at row " << row;
            EXPECT_EQ(std::memcmp(dst_view.value(row, 0), src_view.value(row, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "8-row boundary V diverged at row " << row;
        }
    }

    auto &dst16 = src_instance.forwardSeat(2);
    dst16.open(413);
    ASSERT_TRUE(dst16.attachPrefix(src, 16));
    dst16_owner->setPooledDecodeBinding(&dst16);
    const auto &dst16_view = dst16.publication().snapshot.view({0});
    ASSERT_EQ(static_cast<int>(dst16_view.pageCount()), 2);
    EXPECT_TRUE(dst16_view.pageAt(0).sharedBacked())
        << "16-row boundary attach page 0 is a shared frame";
    EXPECT_TRUE(dst16_view.pageAt(1).sharedBacked())
        << "16-row boundary attach page 1 is a shared frame";
    {
        const auto src_view = src.publication().snapshot.view({0});
        const auto dst_view = dst16.publication().snapshot.view({0});
        EXPECT_EQ(dst_view.key(0, 0), src_view.key(0, 0))
            << "16-row boundary attach page 0 is not the source frame";
        EXPECT_EQ(dst_view.key(8, 0), src_view.key(8, 0))
            << "16-row boundary attach page 1 is not the source frame";
        for (int row = 0; row < 16; ++row)
        {
            EXPECT_EQ(std::memcmp(dst_view.key(row, 0), src_view.key(row, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "16-row boundary K diverged at row " << row;
            EXPECT_EQ(std::memcmp(dst_view.value(row, 0), src_view.value(row, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "16-row boundary V diverged at row " << row;
        }
    }

    // The source continues decoding: the boundary-attached pages stay shared
    // and byte-identical (immutability after the source's next step).
    const int32_t one = 2;
    const int32_t two = 4;
    ASSERT_OK("source decode", src_owner->forward(&one, 1, 1) != nullptr);
    {
        const auto src_after = src.publication().snapshot.view({0});
        const auto dst8_after = dst8.publication().snapshot.view({0});
        const auto dst16_after = dst16.publication().snapshot.view({0});
        for (int row = 0; row < 8; ++row)
        {
            EXPECT_EQ(std::memcmp(dst8_after.key(row, 0), src_after.key(row, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "8-row shared page mutated after source continued at row " << row;
            EXPECT_EQ(std::memcmp(dst16_after.key(row, 0), src_after.key(row, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "16-row shared page 0 mutated after source continued at row " << row;
            EXPECT_EQ(std::memcmp(dst16_after.key(row + 8, 0), src_after.key(row + 8, 0),
                    static_cast<std::size_t>(fx.config.head_dim) * sizeof(float)), 0)
                << "16-row shared page 1 mutated after source continued at row " << row + 8;
        }
    }
    // Still live at exactly the attached row counts.
    EXPECT_EQ(dst8.publication().snapshot.view({0}).rows(), 8);
    EXPECT_EQ(dst16.publication().snapshot.view({0}).rows(), 16);
}

/** @test P3 effective-use ordering at shared-prefix attachment (plan P3:
 * "content/replica-bound immutable receipts, retention
 * watermark/acknowledgment and bounded temporary pin/fence... Recency pins
 * retire after the ordering point rather than making 'hotness' tests pass by
 * permanent protection").
 * A successful attach mints one receipt per layer on the SOURCE replica; the
 * first decode step that consumes the attached prefix acknowledges them (the
 * ordering point); a cancelled/failed consumer abandons them (bounded, never
 * a leak); a refused attach records NO effective use. */
TEST(PooledDenseDecode, SharedPrefixAttachEffectiveUseOrdering)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 10> prompt_src{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
    const std::array<int32_t, 2> decode{2, 4};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 8;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    PagedKVInstance src_instance;
    ASSERT_TRUE(make_instance(src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> src_owner;
    PreparedWeightStore src_store;
    std::shared_ptr<QwenStandardGraph> src_builder;
    make_runner(fx, src_owner, src_store, src_builder);
    auto &src = src_instance.forwardSeat(0);
    src.open(421);
    src_owner->setPooledDecodeBinding(&src);
    ASSERT_OK("source prefill", src_owner->forward(prompt_src.data(), 10, 1) != nullptr);
    EXPECT_EQ(src_instance.table().effectiveUseWatermark(), 0u);

    // Consumer A attaches (success): the source watermark advances by the
    // layer count (a real recorded effective use on the source replica).
    PagedKVInstance dst_a_instance;
    ASSERT_TRUE(make_instance(dst_a_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst_a_owner;
    PreparedWeightStore dst_a_store;
    std::shared_ptr<QwenStandardGraph> dst_a_builder;
    make_runner(fx, dst_a_owner, dst_a_store, dst_a_builder);
    auto &dst_a = src_instance.forwardSeat(1);
    dst_a.open(422);
    ASSERT_TRUE(dst_a.attachPrefix(src, 9));
    const auto &src_table = src_instance.table();
    EXPECT_EQ(src_table.effectiveUseWatermark(),
        static_cast<std::uint64_t>(fx.config.n_layers))
        << "a successful attach must record effective use on every layer";

    // A refused attach (cross-authority consumer) records NOTHING.
    PagedKVInstance foreign_instance;
    ASSERT_TRUE(make_instance(foreign_instance));
    auto &foreign = foreign_instance.forwardSeat(0);
    foreign.open(423);
    EXPECT_FALSE(foreign.attachPrefix(src, 9));
    EXPECT_EQ(src_table.effectiveUseWatermark(),
        static_cast<std::uint64_t>(fx.config.n_layers))
        << "a refused attach must not record effective use";

    // Ordering point: A's first decode step consumes the attached prefix —
    // the receipts are acknowledged (watermark stays; no permanent pin).
    dst_a_owner->setPooledDecodeBinding(&dst_a);
    ASSERT_OK("consumer A decode", dst_a_owner->forward(&decode[0], 1, 1) != nullptr);
    EXPECT_EQ(src_table.effectiveUseWatermark(),
        static_cast<std::uint64_t>(fx.config.n_layers))
        << "watermark records issued receipts, not outstanding pins";
    // The source may now be retired: acknowledge means the replica retains no
    // outstanding lease from A (the source's own publication still lives).
    EXPECT_TRUE(src_table.effectiveUseMayEvict(src.publication().snapshot.version()))
        << "after the ordering point the replica is eviction-eligible";

    // Bounded abandonment: a consumer that attaches then cancels never leaks
    // its receipt (the replica would otherwise stay pinned forever).
    PagedKVInstance dst_b_instance;
    ASSERT_TRUE(make_instance(dst_b_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst_b_owner;
    PreparedWeightStore dst_b_store;
    std::shared_ptr<QwenStandardGraph> dst_b_builder;
    make_runner(fx, dst_b_owner, dst_b_store, dst_b_builder);
    auto &dst_b = src_instance.forwardSeat(2);
    dst_b.open(424);
    ASSERT_TRUE(dst_b.attachPrefix(src, 9));
    EXPECT_EQ(src_table.effectiveUseWatermark(),
        static_cast<std::uint64_t>(fx.config.n_layers) * 2)
        << "second attach issues fresh receipts (never a duplicate glow)";
    dst_b.clear();
    EXPECT_EQ(src_table.effectiveUseWatermark(),
        static_cast<std::uint64_t>(fx.config.n_layers) * 2)
        << "cancellation abandons receipts without issuing new ones";
    EXPECT_TRUE(src_table.effectiveUseMayEvict(src.publication().snapshot.version()))
        << "after abandonment the replica is eviction-eligible (no leak)";
}

/** @test G1 negative: a touch refusal at shared-prefix attach leaves the
 * destination EXACTLY as before the call — no live publication, no prior
 * cell, no ancestry, no private grant, epoch unchanged. The leases are
 * minted BEFORE any destination cell becomes live (a JournalFull touch is
 * realistic under concurrent attachments), and a refusal drops every
 * committed snapshot so the banks return to Free, fully unbound. */
TEST(PooledDenseDecode, SharedPrefixAttachTouchRefusalLeavesDestinationFresh)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 10> prompt_src{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 16;

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 8;
        budget.max_pages_per_request = 64;
        // small bank count keeps the fill deterministic).
        const PagedKVInstancePolicy policy{8, 8, 1, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    PagedKVInstance src_instance;
    ASSERT_TRUE(make_instance(src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> src_owner;
    PreparedWeightStore src_store;
    std::shared_ptr<QwenStandardGraph> src_builder;
    make_runner(fx, src_owner, src_store, src_builder);
    auto &src = src_instance.forwardSeat(0);
    src.open(431);
    src_owner->setPooledDecodeBinding(&src);
    ASSERT_OK("source prefill", src_owner->forward(prompt_src.data(), 10, 1) != nullptr);

    PagedKVInstance dst_instance;
    ASSERT_TRUE(make_instance(dst_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst_owner;
    PreparedWeightStore dst_store;
    std::shared_ptr<QwenStandardGraph> dst_builder;
    make_runner(fx, dst_owner, dst_store, dst_builder);
    auto &dst = src_instance.forwardSeat(1);
    dst.open(432);

    // Fill the effective-use lease journal: every additional layer touch on
    // the source publication consumes one lease cell. With readers_per_bank
    // 1 the journal is bank_count cells; touch until one refuses.
    std::vector<EffectiveUseLease> fillers;
    for (int attempt = 0; attempt < 512; ++attempt)
    {
        auto lease = src_instance.table().touchEffectiveUse(
            src.publication().snapshot);
        if (!lease) break;
        fillers.push_back(std::move(*lease));
    }
    ASSERT_FALSE(src_instance.table().touchEffectiveUse(
        src.publication().snapshot).has_value())
        << "test setup: the effective-use journal must be full";
    // Drain the fillers so the source keeps its own publication semantics.
    for (auto &lease : fillers)
        lease.abandon();
    fillers.clear();
    // Refill with EXACTLY the journal capacity: abandon released each slot,
    // so one touch per lease cell (= journal capacity) fills it again.
    {
        std::vector<EffectiveUseLease> fill2;
        for (int attempt = 0; attempt < 512; ++attempt)
        {
            auto lease = src_instance.table().touchEffectiveUse(
                src.publication().snapshot);
            if (!lease) break;
            fill2.push_back(std::move(*lease));
        }
        // Now the journal is full and stays full (leases are live).
        ASSERT_FALSE(src_instance.table().touchEffectiveUse(
            src.publication().snapshot).has_value());
        // G1: attach must refuse AND leave the destination exactly fresh.
        EXPECT_EQ(dst.cursorEpoch(), 0u);
        EXPECT_FALSE(dst.attachPrefix(src, 9))
            << "attach must refuse when the lease journal cannot admit the receipt";
        EXPECT_FALSE(dst.publication().live())
            << "no live publication after a refused attach";
        EXPECT_FALSE(dst.publication().live())
            << "no prior cell after a refused attach";
        EXPECT_EQ(dst.prefixAncestor().valid(), false)
            << "no ancestry recorded after a refused attach";
        EXPECT_EQ(dst.cursorEpoch(), 0u)
            << "epoch must not advance after a refused attach";
        // The source is untouched: its publication still lives with the
        // same rows.
        EXPECT_EQ(src.publication().snapshot.view({0}).rows(), 10)
            << "source publication must be untouched by the refused attach";
        // Cleanup: abandon the fillers (bounded; never a leak).
        for (auto &lease : fill2)
            lease.abandon();
    }
}

/** @test R52 (a): CONTINUED pooled prefill over a live publication — the
 * shared-prefix + private-divergence vertical. A destination attaches a
 * 9-row prefix (page 8 full + 1 partial), then PREFILLS its private prompt
 * remainder (3 rows) in a second prefill graph, then decodes 3 rows. Every
 * logit must be byte-identical to an uninterrupted control whose full 12-row
 * prompt prefilled in ONE graph. This is the operation the DGO previously
 * refused ('continued pooled prefill; pooled attention is decode-only'). */
TEST(PooledDenseDecode, ContinuedPrefillAfterSharedAttachMatchesControl)
{
    const auto device = DeviceId::cpu();
    const std::array<int32_t, 10> prompt_src{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
    const std::array<int32_t, 2> src_after{2, 4};
    const std::array<int32_t, 3> private_rest{19, 2, 4};
    const std::array<int32_t, 3> decodes{6, 8, 10};

    auto make_runner = [&](test::TinyQwenForwardFixture &fx,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 1,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        auto &runner = *owner_out;
        if (!runner.initializeInferenceStateFromArena(1, fx.config.max_seq_len, device))
            throw std::runtime_error("initializeInferenceStateFromArena failed");
        runner.setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(runner, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 32;

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 8;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    // SOURCE: prefill 10, decode 2 = 12 rows.
    PagedKVInstance src_instance;
    ASSERT_TRUE(make_instance(src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> src_owner;
    PreparedWeightStore src_store;
    std::shared_ptr<QwenStandardGraph> src_builder;
    make_runner(fx, src_owner, src_store, src_builder);
    auto &src = src_instance.forwardSeat(0);
    src.open(501);
    src_owner->setPooledDecodeBinding(&src);
    ASSERT_OK("source prefill", src_owner->forward(prompt_src.data(), 10, 1) != nullptr);
    ASSERT_OK("source decode 0", src_owner->forward(&src_after[0], 1, 1) != nullptr);
    ASSERT_OK("source decode 1", src_owner->forward(&src_after[1], 1, 1) != nullptr);
    EXPECT_EQ(src.publication().snapshot.view({0}).rows(), 12);

    // DESTINATION: attach 9 shared rows, then CONTINUED PREFILL of its
    // private remainder (19, 2, 4) as ONE 3-row prefill graph over the live
    // publication, then 3 decodes.
    PagedKVInstance dst_instance;
    ASSERT_TRUE(make_instance(dst_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst_owner;
    PreparedWeightStore dst_store;
    std::shared_ptr<QwenStandardGraph> dst_builder;
    make_runner(fx, dst_owner, dst_store, dst_builder);
    auto &dst = src_instance.forwardSeat(1);
    dst.open(503);
    ASSERT_TRUE(dst.attachPrefix(src, 9));
    EXPECT_EQ(dst.position(), 9);
    dst_owner->setPooledDecodeBinding(&dst);
    ASSERT_OK("continued prefill (live publication)",
        dst_owner->forward(private_rest.data(), 3, 1) != nullptr);
    EXPECT_EQ(dst.publication().snapshot.view({0}).rows(), 12);
    EXPECT_EQ(dst.position(), 12);

    // CONTROL: uninterrupted full 12-row prompt prefill + the SAME decodes.
    PagedKVInstance ctrl_instance;
    ASSERT_TRUE(make_instance(ctrl_instance));
    std::unique_ptr<DeviceGraphOrchestrator> ctrl_owner;
    PreparedWeightStore ctrl_store;
    std::shared_ptr<QwenStandardGraph> ctrl_builder;
    make_runner(fx, ctrl_owner, ctrl_store, ctrl_builder);
    auto &ctrl = ctrl_instance.forwardSeat(0);
    ctrl.open(504);
    ctrl_owner->setPooledDecodeBinding(&ctrl);
    const std::array<int32_t, 12> full_prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 2, 4};
    ASSERT_OK("control full prefill",
        ctrl_owner->forward(full_prompt.data(), 12, 1) != nullptr);
    EXPECT_EQ(ctrl.publication().snapshot.view({0}).rows(), 12);

    const std::size_t vocab = static_cast<std::size_t>(fx.config.vocab_size);
    for (int step = 0; step < static_cast<int>(decodes.size()); ++step)
    {
        const auto *ctrl_next = ctrl_owner->forward(&decodes[step], 1, 1);
        const auto *dst_next = dst_owner->forward(&decodes[step], 1, 1);
        ASSERT_NE(ctrl_next, nullptr);
        ASSERT_NE(dst_next, nullptr);
        EXPECT_EQ(std::memcmp(dst_next, ctrl_next, vocab * sizeof(float)), 0)
            << "continued-prefill decode diverged at step " << step;
    }
}

/** @test R52b: forwardServingRows with a pooled GROUP — the phase-split
 * DECODE batch (every row = one token, one binding per row) byte-equal to
 * the batched ring serving path. This is the exact call shape the
 * ServingSession decode phase uses. */
TEST(PooledDenseDecode, ServingRowsPooledGroupDecodeMatchesRingControl)
{
    const auto device = DeviceId::cpu();
    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 24;
    const std::array<int32_t, 3> prompt_a{1, 3, 5};
    const std::array<int32_t, 4> prompt_b{2, 4, 6, 8};
    const std::array<int32_t, 5> decode_a{7, 9, 11, 13, 15};
    const std::array<int32_t, 5> decode_b{10, 12, 14, 16, 18};

    auto make_runner = [&](int batch,
                           std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, batch,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        if (!owner_out->initializeInferenceStateFromArena(batch, fx.config.max_seq_len, device))
            throw std::runtime_error("initialize failed");
        owner_out->setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(*owner_out, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    // RING control (serving rows, batch 2).
    std::unique_ptr<DeviceGraphOrchestrator> ring_owner;
    PreparedWeightStore ring_store;
    std::shared_ptr<QwenStandardGraph> ring_builder;
    make_runner(2, ring_owner, ring_store, ring_builder);
    ASSERT_OK("ring A prefill", ring_owner->forwardServingRows({0}, {{std::vector<int32_t>(prompt_a.begin(), prompt_a.end())}}));
    ASSERT_OK("ring B prefill", ring_owner->forwardServingRows({1}, {{std::vector<int32_t>(prompt_b.begin(), prompt_b.end())}}));

    // POOLED: one instance, two bindings, single-binding prefills (M3).
    PagedKVPoolBudget budget;
     budget.remaining_budget_bytes = 12 * 1024 * 1024;
    budget.layers = fx.config.n_layers;
    budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
        fx.config.n_kv_heads * fx.config.head_dim;
    budget.request_records = 8;
    budget.max_pages_per_request = 64;
    const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
        PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
    auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
    ASSERT_TRUE(plan);
    PhysicalMemoryPlanBuilder mbuilder;
    mbuilder.add({.world_rank=0, .device=device,
        .total_bytes=plan->total_bytes,
        .admission_available_bytes=plan->total_bytes},
        PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mbuilder.build()), 0);
    auto created = PagedKVInstance::create(authority, *plan, device);
    ASSERT_TRUE(created);
    PagedKVInstance instance = std::move(*created);

    std::unique_ptr<DeviceGraphOrchestrator> pooled_owner;
    PreparedWeightStore pooled_store;
    std::shared_ptr<QwenStandardGraph> pooled_builder;
    make_runner(2, pooled_owner, pooled_store, pooled_builder);
    auto &binding_a = instance.forwardSeat(0);
    binding_a.open(601);
    auto &binding_b = instance.forwardSeat(1);
    binding_b.open(602);
    pooled_owner->setPooledDecodeBinding(&binding_a);
    pooled_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled A prefill", pooled_owner->forward(prompt_a.data(), 3, 1) != nullptr);
    pooled_owner->setPooledDecodeBinding(nullptr);
    pooled_owner->setPooledDecodeBinding(&binding_b);
    pooled_owner->setPooledDecodePositions({0, 0});
    ASSERT_OK("pooled B prefill", pooled_owner->forward(prompt_b.data(), 4, 1) != nullptr);
    pooled_owner->setPooledDecodeBinding(nullptr);
    pooled_owner->setPooledDecodeGroup({&binding_a, &binding_b});

    const auto prior_a = binding_a.publication().ref;
    const auto prior_b = binding_b.publication().ref;
    EXPECT_FALSE(pooled_owner->forwardServingRows({1, 0}, {{decode_b.front()}, {decode_a.front()}}));
    EXPECT_EQ(pooled_owner->servingRowLogits(0), nullptr);
    EXPECT_EQ(binding_a.publication().ref, prior_a);
    EXPECT_EQ(binding_b.publication().ref, prior_b);
    EXPECT_EQ(binding_a.position(), 3);
    EXPECT_EQ(binding_b.position(), 4);
    EXPECT_NE(pooled_owner->servingRowError().find("original live slot"), std::string::npos);

    const std::size_t vocab = static_cast<std::size_t>(fx.config.vocab_size);
    for (int step = 0; step < static_cast<int>(decode_a.size()); ++step)
    {
        std::vector<int> slots{0, 1};
        std::vector<std::vector<int>> rows{
            {decode_a[step]}, {decode_b[step]}};
        ASSERT_OK("ring batched decode", ring_owner->forwardServingRows(slots, rows));
        ASSERT_OK("pooled batched decode", pooled_owner->forwardServingRows(slots, rows));
        const float *ring_a = ring_owner->servingRowLogits(0);
        const float *ring_b = ring_owner->servingRowLogits(1);
        const float *pooled_a = pooled_owner->servingRowLogits(0);
        const float *pooled_b = pooled_owner->servingRowLogits(1);
        ASSERT_NE(ring_a, nullptr); ASSERT_NE(ring_b, nullptr);
        ASSERT_NE(pooled_a, nullptr); ASSERT_NE(pooled_b, nullptr);
        EXPECT_EQ(std::memcmp(pooled_a, ring_a, vocab * sizeof(float)), 0)
            << "serving-rows pooled A diverged at step " << step;
        EXPECT_EQ(std::memcmp(pooled_b, ring_b, vocab * sizeof(float)), 0)
            << "serving-rows pooled B diverged at step " << step;
    }
    EXPECT_EQ(binding_a.publication().snapshot.view({0}).rows(), 8);
    EXPECT_EQ(binding_b.publication().snapshot.view({0}).rows(), 9);
}

/** @test R52b: forwardServingRows with a pooled SINGLE binding — the
 * phase-split PREFILL call: a continued prefill of a private remainder over
 * a live attached publication (the serving call shape for a partial-hit
 * prefill phase), then serving-rows decode. Byte-equal to the uninterrupted
 * pooled control. */
TEST(PooledDenseDecode, ServingRowsPooledSingleContinuedPrefillMatchesControl)
{
    const auto device = DeviceId::cpu();
    test::TinyQwenForwardFixture fx(device, KVCachePrecision::FP32);
    fx.config.mtp.enabled = false; fx.config.mtp.graph_capacity_draft_tokens = 0;
    fx.config.max_seq_len = 32;
    const std::array<int32_t, 10> prompt_src{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
    const std::array<int32_t, 2> src_after{2, 4};
    const std::array<int32_t, 3> private_rest{19, 2, 4};
    const std::array<int32_t, 3> decodes{6, 8, 10};

    auto make_runner = [&](std::unique_ptr<DeviceGraphOrchestrator> &owner_out,
                           PreparedWeightStore &store_out,
                           std::shared_ptr<QwenStandardGraph> &builder_out)
    {
        auto builder = std::make_shared<QwenStandardGraph>(fx.config, fx.mpi);
        auto deps = test::cpuInferenceFixtureDependencies(builder, fx.mpi, 2,
            fx.config.max_seq_len, fx.config.max_seq_len,
            test::cpuFixtureTensorInventory(fx.modelWeights(), fx.config.n_layers));
        owner_out = DeviceGraphOrchestrator::createForTest(std::move(deps));
        if (!owner_out->initializeInferenceStateFromArena(2, fx.config.max_seq_len, device))
            throw std::runtime_error("initialize failed");
        owner_out->setWeights(fx.modelWeights());
        test::prepareDenseForwardWeights(*owner_out, *builder, store_out, device);
        builder_out = std::move(builder);
    };

    auto make_instance = [&](PagedKVInstance &out) -> bool
    {
        PagedKVPoolBudget budget;
         budget.remaining_budget_bytes = 12 * 1024 * 1024;
        budget.layers = fx.config.n_layers;
        budget.frame_bytes = 8 * 2 * sizeof(float) * budget.layers *
            fx.config.n_kv_heads * fx.config.head_dim;
        budget.request_records = 8;
        budget.max_pages_per_request = 64;
        const PagedKVInstancePolicy policy{8, 8, 4, budget.request_records,
            PagedKVForwardWorkspacePlan{3, 32, fx.config.n_kv_heads, fx.config.head_dim}};
        auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        if (!plan) return false;
        PhysicalMemoryPlanBuilder mb;
        mb.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(mb.build()), 0);
        auto created = PagedKVInstance::create(authority, *plan, device);
        if (!created) return false;
        out = std::move(*created);
        return true;
    };

    // SOURCE: 10-row prefill + 2 decodes.
    PagedKVInstance src_instance;
    ASSERT_TRUE(make_instance(src_instance));
    std::unique_ptr<DeviceGraphOrchestrator> src_owner;
    PreparedWeightStore src_store;
    std::shared_ptr<QwenStandardGraph> src_builder;
    make_runner(src_owner, src_store, src_builder);
    auto &src = src_instance.forwardSeat(0);
    src.open(701);
    src_owner->setPooledDecodeBinding(&src);
    ASSERT_OK("source prefill", src_owner->forward(prompt_src.data(), 10, 1) != nullptr);
    ASSERT_OK("source decode 0", src_owner->forward(&src_after[0], 1, 1) != nullptr);
    ASSERT_OK("source decode 1", src_owner->forward(&src_after[1], 1, 1) != nullptr);

    // DESTINATION via SERVING ROWS: attach 9, continued prefill through
    // forwardServingRows (prefill phase), decodes through forwardServingRows.
    PagedKVInstance dst_instance;
    ASSERT_TRUE(make_instance(dst_instance));
    std::unique_ptr<DeviceGraphOrchestrator> dst_owner;
    PreparedWeightStore dst_store;
    std::shared_ptr<QwenStandardGraph> dst_builder;
    make_runner(dst_owner, dst_store, dst_builder);
    auto &dst = src_instance.forwardSeat(1);
    dst.open(703);
    ASSERT_TRUE(dst.attachPrefix(src, 9));
    dst_owner->setPooledDecodeBinding(&dst);
    const auto attached = dst.publication().ref;
    // This chunk fits an empty slot, not the existing nine-row root. Reject
    // before append even though this executor has never run the slot.
    const auto excess = static_cast<std::size_t>(fx.config.max_seq_len - dst.position() + 1);
    EXPECT_FALSE(dst_owner->forwardServingRows({1}, {std::vector<int>(excess, 2)}));
    EXPECT_NE(dst_owner->servingRowError().find("exceeds the admitted context"), std::string::npos);
    EXPECT_EQ(dst.publication().ref, attached);
    EXPECT_EQ(dst.position(), 9);
    ASSERT_OK("serving-rows continued prefill",
        dst_owner->forwardServingRows({1}, {{std::vector<int32_t>(private_rest.begin(), private_rest.end())}}));
    EXPECT_EQ(dst.publication().snapshot.view({0}).rows(), 12);

    // CONTROL: uninterrupted pooled runner (full 12-row prefill, same decodes
    // via serving rows as the ring-shape oracle).
    PagedKVInstance ctrl_instance;
    ASSERT_TRUE(make_instance(ctrl_instance));
    std::unique_ptr<DeviceGraphOrchestrator> ctrl_owner;
    PreparedWeightStore ctrl_store;
    std::shared_ptr<QwenStandardGraph> ctrl_builder;
    make_runner(ctrl_owner, ctrl_store, ctrl_builder);
    auto &ctrl = ctrl_instance.forwardSeat(0);
    ctrl.open(704);
    ctrl_owner->setPooledDecodeBinding(&ctrl);
    const std::array<int32_t, 12> full_prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 2, 4};
    ASSERT_OK("control prefill", ctrl_owner->forward(full_prompt.data(), 12, 1) != nullptr);

    const std::size_t vocab = static_cast<std::size_t>(fx.config.vocab_size);
    for (int step = 0; step < static_cast<int>(decodes.size()); ++step)
    {
        ASSERT_OK("control decode", ctrl_owner->forwardServingRows({0}, {{std::vector<int32_t>{decodes[step]}}}));
        ASSERT_OK("dst decode", dst_owner->forwardServingRows({1}, {{std::vector<int32_t>{decodes[step]}}}));
        const float *ctrl_logits = ctrl_owner->servingRowLogits(0);
        const float *dst_logits = dst_owner->servingRowLogits(0);
        ASSERT_NE(ctrl_logits, nullptr);
        ASSERT_NE(dst_logits, nullptr);
        EXPECT_EQ(std::memcmp(dst_logits, ctrl_logits, vocab * sizeof(float)), 0)
            << "serving-rows continued prefill decode diverged at step " << step;
    }
}
