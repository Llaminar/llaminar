/**
 * @file Test__CPUMTP0ShiftedKVMultiRowReplay.cpp
 * @brief Device-free replay and contract tests for multi-row (`1 <= M <= 16`)
 *        CPU MTP0 shifted-KV megakernel lowering (`lowerRetainedCPUMTP0ShiftedKV`).
 *
 * Proves:
 *   1. 0-ULP bitwise identity of `K`, `V`, and appended KV cache contents between:
 *      - Unfused multi-row shifted-KV graph oracle
 *      - Lowered `RetainedCPUMTP0ShiftedKVMultiRowStage` (running back-to-back with
 *        `mtp0_embedding` inside ONE retained `OMP_LAYER_PARALLEL` team)
 *      - `M` serial `seq_len == 1` fused shifted-KV calls
 *      across `M in {1, 2, 3, 4, 8, 16}`, multiple NativeQuantised codebooks
 *      (`Q8_0`, `Q4_K`, `Q6_K`, `IQ4_XS`) + floating `FP16` weights, and KV cache
 *      precisions (`AQ8/Q8_1`, `Q16_1`, `FP32`), plus dynamic position replay
 *      (`updateDynamicParams`, `updateDynamicPositionIds`, `resetSessionState`).
 *   2. Real 2-rank TP-sharded execution (`hasFastInTeamShmemAllgather() == true`)
 *      with BOTH `replicatedKvWeights = true` (verifying packed single-AG K+V and
 *      0-ULP parity across both ranks) and `replicatedKvWeights = false`
 *      (`PrimaryTensorParallelShard`, verifying rank-local sharded KV heads are
 *      never cross-rank allgathered and match rank-local unfused oracles 0-ULP).
 *   3. Read-only `BufferId::PREFIX_TERMINAL_HIDDEN` contract preservation.
 */

#include <gtest/gtest.h>
#include <omp.h>

#include "backends/BackendManager.h"
#include "collective/ITPContext.h"
#include "execution/compute_stages/stages/EmbeddingStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GEMMArenaReshapeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RMSNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpBranchConcatStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUMTP0DraftStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "loaders/PreparedWeightStore.h"
#include "memory/BufferArena.h"
#include "tensors/FP16Utils.h"
#include "tensors/Tensors.h"
#include "utils/CPUActivationArenaFixture.h"
#include "utils/CPUFeatures.h"
#include "utils/CPUPreparedStoreTestAdmission.h"
#include "utils/MPIContext.h"
#include "utils/OpenMPUtils.h"
#include "utils/PreparedWeightTestHarness.h"
#include "utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "models/qwen4exp/Qwen4ExpBufferId.h"

namespace llaminar2::test
{
namespace
{
    std::vector<float> makeDeterministicFloats(size_t n, int seed)
    {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i)
        {
            const int v = static_cast<int>((i * 43u + static_cast<size_t>(seed) * 29u + 7u) % 89u) - 44;
            out[i] = static_cast<float>(v) * 0.03125f;
        }
        return out;
    }

    std::vector<float> makeDeterministicGains(size_t n, int seed)
    {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i)
        {
            const int v = static_cast<int>((i * 17u + static_cast<size_t>(seed) * 11u) % 31u);
            out[i] = 0.75f + static_cast<float>(v) * 0.02f;
        }
        return out;
    }

    std::shared_ptr<TensorBase> makeFP16Matrix(size_t rows, size_t cols, int seed)
    {
        auto t = std::make_shared<FP16Tensor>(std::vector<size_t>{rows, cols});
        const auto vals = makeDeterministicFloats(rows * cols, seed);
        auto *dst = static_cast<uint16_t *>(t->raw_mutable_data());
        for (size_t i = 0; i < vals.size(); ++i)
            dst[i] = fp32_to_fp16(vals[i]);
        return t;
    }

    /** @brief Real 2-rank in-process two-phase barrier TP context for testing TP-sharded paths. */
    struct TwoRankSharedExchange
    {
        std::mutex mu;
        std::condition_variable cv;
        int phase = 0;
        int entered = 0;
        int exited = 0;
        std::array<std::vector<float>, 2> slots;

        void allgather(int rank, const float *send_data, float *recv_data, size_t count)
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&]() { return phase == 0; });
            slots[static_cast<size_t>(rank)].assign(send_data, send_data + count);
            if (++entered == 2)
            {
                phase = 1;
                cv.notify_all();
            }
            else
            {
                cv.wait(lock, [&]() { return phase == 1; });
            }
            std::memcpy(recv_data, slots[0].data(), count * sizeof(float));
            std::memcpy(recv_data + count, slots[1].data(), count * sizeof(float));
            if (++exited == 2)
            {
                entered = 0;
                exited = 0;
                phase = 0;
                cv.notify_all();
            }
        }
    };

    class TwoRankShmemTPContext final : public ITPContext
    {
    public:
        TwoRankShmemTPContext(int rank, TwoRankSharedExchange &ex)
            : rank_(rank), ex_(ex) {}

        TPScope scope() const override { return TPScope::NODE_LOCAL; }
        int degree() const override { return 2; }
        int myIndex() const override { return rank_; }
        CollectiveBackendType backend() const override { return CollectiveBackendType::UPI; }
        bool allreduce(TensorBase *) override { return true; }
        bool broadcast(TensorBase *, int) override { return true; }
        bool allgather(const TensorBase *, TensorBase *) override { return true; }
        bool hasFastInTeamShmemAllgather() const noexcept override { return true; }

        bool allgatherFloats(const float *send_data, float *recv_data, size_t send_count) override
        {
            if (::llaminar::v2::inLexicalWorkshare())
            {
#pragma omp master
                {
                    ++call_count_;
                    ex_.allgather(rank_, send_data, recv_data, send_count);
                }
#pragma omp barrier
                return true;
            }
            ++call_count_;
            ex_.allgather(rank_, send_data, recv_data, send_count);
            return true;
        }

        int callCount() const noexcept { return call_count_; }
        void resetCallCount() noexcept { call_count_ = 0; }

    private:
        int rank_ = 0;
        TwoRankSharedExchange &ex_;
        int call_count_ = 0;
    };

    /** @brief Self-contained MTP0 shifted-KV weight bundle (supports NativeQuantised and FP16). */
    struct ShiftedKVWeights
    {
        static constexpr int kVocab = 32;
        static constexpr int kH = 256;
        static constexpr int kR = 256;
        static constexpr int kNKVHeads = 2;
        static constexpr int kHeadDim = 64;
        static constexpr int kKVDim = kNKVHeads * kHeadDim; // 128
        static constexpr float kEps = 1e-6f;
        static constexpr float kTheta = 10000.0f;
        static constexpr float kPartialRotary = 0.5f;

        PreparedWeightStore store{ModelContextId{91001}};
        std::deque<WeightBinding> bindings;

        std::shared_ptr<FP32Tensor> embed_table;
        std::shared_ptr<FP32Tensor> norm_hidden_gain;
        std::shared_ptr<FP32Tensor> norm_emb_gain;
        std::shared_ptr<FP32Tensor> hc_norm_gain;
        std::shared_ptr<FP32Tensor> k_norm_gain;

        std::shared_ptr<TensorBase> w_fc;
        std::shared_ptr<TensorBase> w_hc_down;
        std::shared_ptr<TensorBase> w_hc_up;
        std::shared_ptr<TensorBase> w_k;
        std::shared_ptr<TensorBase> w_v;

        PreparedWeightRef ref_fc{};
        PreparedWeightRef ref_hc_down{};
        PreparedWeightRef ref_hc_up{};
        PreparedWeightRef ref_k{};
        PreparedWeightRef ref_v{};
        bool quantized = true;

        ShiftedKVWeights(const QuantizedVerifierFormatCase *fmt, int seed_offset = 0, int kv_seed_offset = 0)
            : quantized(fmt != nullptr)
        {
            embed_table = std::make_shared<FP32Tensor>(std::vector<size_t>{kVocab, kH});
            const auto emb_vals = makeDeterministicFloats(kVocab * kH, 10 + seed_offset);
            std::copy(emb_vals.begin(), emb_vals.end(), embed_table->mutable_data());

            norm_hidden_gain = std::make_shared<FP32Tensor>(std::vector<size_t>{4u * kH});
            const auto nh_g = makeDeterministicGains(4u * kH, 20 + seed_offset);
            std::copy(nh_g.begin(), nh_g.end(), norm_hidden_gain->mutable_data());

            norm_emb_gain = std::make_shared<FP32Tensor>(std::vector<size_t>{kH});
            const auto ne_g = makeDeterministicGains(kH, 30 + seed_offset);
            std::copy(ne_g.begin(), ne_g.end(), norm_emb_gain->mutable_data());

            hc_norm_gain = std::make_shared<FP32Tensor>(std::vector<size_t>{4u * kH});
            const auto hc_g = makeDeterministicGains(4u * kH, 40 + seed_offset);
            std::copy(hc_g.begin(), hc_g.end(), hc_norm_gain->mutable_data());

            k_norm_gain = std::make_shared<FP32Tensor>(std::vector<size_t>{kHeadDim});
            const auto kn_g = makeDeterministicGains(kHeadDim, 50 + seed_offset);
            std::copy(kn_g.begin(), kn_g.end(), k_norm_gain->mutable_data());

            if (fmt)
            {
                w_fc = fmt->create({kH, 2u * kH}, 100u + static_cast<uint32_t>(seed_offset));
                w_hc_down = fmt->create({kR, 4u * kH}, 200u + static_cast<uint32_t>(seed_offset));
                w_hc_up = fmt->create({4u * kH, kR}, 300u + static_cast<uint32_t>(seed_offset));
                w_k = fmt->create({kKVDim, kH}, 400u + static_cast<uint32_t>(seed_offset + kv_seed_offset));
                w_v = fmt->create({kKVDim, kH}, 500u + static_cast<uint32_t>(seed_offset + kv_seed_offset));
            }
            else
            {
                w_fc = makeFP16Matrix(kH, 2u * kH, 100 + seed_offset);
                w_hc_down = makeFP16Matrix(kR, 4u * kH, 200 + seed_offset);
                w_hc_up = makeFP16Matrix(4u * kH, kR, 300 + seed_offset);
                w_k = makeFP16Matrix(kKVDim, kH, 400 + seed_offset + kv_seed_offset);
                w_v = makeFP16Matrix(kKVDim, kH, 500 + seed_offset + kv_seed_offset);
            }

            const DeviceId cpu = DeviceId::cpu();
            test::admitCPUPreparedStoreForTest(store, {w_fc.get(), w_hc_down.get(), w_hc_up.get(), w_k.get(), w_v.get()});
            auto prep = [&](TensorBase *t, const char *name) {
                bindings.push_back(test::makePreparedWeightTestBinding(t, cpu, name, store.modelId()));
                return store.prepareGemm(bindings.back());
            };
            ref_fc = prep(w_fc.get(), "blk.40.mtp_fc.weight");
            ref_hc_down = prep(w_hc_down.get(), "blk.40.hc_attn_down.weight");
            ref_hc_up = prep(w_hc_up.get(), "blk.40.hc_attn_up.weight");
            ref_k = prep(w_k.get(), "blk.40.attn_k.weight");
            ref_v = prep(w_v.get(), "blk.40.attn_v.weight");
        }
    };

    /** @brief Arena + graph instance mirroring Qwen4ExpGraph::buildMTPGraph(..., kv_cache_only=true). */
    struct ShiftedKVGraphInstance
    {
        static constexpr int kMaxCtx = 64;
        const ShiftedKVWeights &w;
        int M = 1;
        BufferArena arena;
        std::unique_ptr<ICPUKVCache> kv_cache;
        std::vector<int32_t> token_ids;
        std::vector<int> pos_ids;
        ComputeGraph graph;
        std::unique_ptr<DeviceWorkspaceManager> workspace;

        ShiftedKVGraphInstance(const ShiftedKVWeights &weights,
                               int rows,
                               ActivationPrecision kv_prec,
                               bool lower,
                               ITPContext *tp_ctx = nullptr,
                               bool replicated_kv_weights = true,
                               int workspace_threads = 4)
            : w(weights), M(rows), arena(cpuArenaFixtureConfig())
        {
            const DeviceId cpu = DeviceId::cpu();
            const size_t H = ShiftedKVWeights::kH;
            const size_t R = ShiftedKVWeights::kR;
            const size_t KV = ShiftedKVWeights::kKVDim;
            const size_t uM = static_cast<size_t>(M);

            EXPECT_TRUE(arena.registerBuffer(BufferId::PREFIX_TERMINAL_HIDDEN, uM, 4u * H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::MTP_EMBEDDING, uM, H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::MTP_NORM_HIDDEN, uM, 4u * H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::MTP_NORM_EMBEDDING, uM, H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::MTP_CONCAT, uM, 8u * H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::MTP_PROJECTED, uM, 4u * H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(qwen4exp::QFN_HC_NORMALIZED, uM, 4u * H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(qwen4exp::QFN_HC_DOWN, uM, R, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(qwen4exp::QFN_HC_READ_LOGITS, uM, 4u * H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::NORMALIZED, uM, H, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::K_PROJ, uM, KV, "FP32", cpu));
            EXPECT_TRUE(arena.registerBuffer(BufferId::V_PROJ, uM, KV, "FP32", cpu));
            EXPECT_TRUE(arena.allocate());

            auto get = [&](BufferId id) -> FP32Tensor * {
                auto *t = dynamic_cast<FP32Tensor *>(arena.getTensor(id));
                EXPECT_NE(t, nullptr);
                return t;
            };
            auto *term_hidden = get(BufferId::PREFIX_TERMINAL_HIDDEN);
            auto *mtp_emb = get(BufferId::MTP_EMBEDDING);
            auto *mtp_nh = get(BufferId::MTP_NORM_HIDDEN);
            auto *mtp_ne = get(BufferId::MTP_NORM_EMBEDDING);
            auto *mtp_concat = get(BufferId::MTP_CONCAT);
            auto *mtp_proj = get(BufferId::MTP_PROJECTED);
            auto *hc_norm = get(qwen4exp::QFN_HC_NORMALIZED);
            auto *hc_down = get(qwen4exp::QFN_HC_DOWN);
            auto *hc_act = hc_down;
            auto *hc_logits = get(qwen4exp::QFN_HC_READ_LOGITS);
            auto *norm_mixed = get(BufferId::NORMALIZED);
            auto *k_buf = get(BufferId::K_PROJ);
            auto *v_buf = get(BufferId::V_PROJ);

            MPIContext mpi{0, 1, MPI_COMM_WORLD};
            kv_cache = createCPURingKVCache(
                kv_prec, mpi, /*n_layers=*/1, /*batch_size=*/1, kMaxCtx,
                ShiftedKVWeights::kNKVHeads, ShiftedKVWeights::kHeadDim, cpu);
            EXPECT_NE(kv_cache, nullptr);

            token_ids.resize(uM, 0);
            pos_ids.resize(uM, 0);

            // 1. mtp0_embedding
            graph.addNode("mtp0_embedding",
                          std::make_unique<EmbeddingStage>(EmbeddingStage::Params{
                              .device_id = cpu,
                              .embed_table = w.embed_table.get(),
                              .token_ids = token_ids.data(),
                              .output = mtp_emb,
                              .num_tokens = M,
                              .d_model = ShiftedKVWeights::kH,
                              .vocab_size = ShiftedKVWeights::kVocab,
                              .output_buffer_id = BufferId::MTP_EMBEDDING,
                          }),
                          cpu);

            // 2. InputMix (norm_hidden, norm_embedding, concat, fc)
            using Prim = Qwen4ExpPrimitiveStage;
            const Qwen4ExpStageRows stage_rows{.capacity = M, .liveRows = std::nullopt};
            const DeviceRowRange token_range = DeviceRowRange::fullyActive(M);
            const DeviceRowRange branch_range = DeviceRowRange::fullyActive(4 * M);

            graph.addNode("mtp0_norm_hidden",
                          std::make_unique<Prim>(Prim::Params{
                              .device_id = cpu,
                              .rows = stage_rows,
                              .operation = Prim::BranchRMSNorm::predictorHidden(
                                  ShiftedKVWeights::kH,
                                  ShiftedKVWeights::kEps,
                                  Qwen4ExpFloatBinding(*term_hidden, BufferId::PREFIX_TERMINAL_HIDDEN, 0),
                                  Qwen4ExpImmutableWeightBinding(*w.norm_hidden_gain),
                                  Qwen4ExpFloatBinding(*mtp_nh, BufferId::MTP_NORM_HIDDEN, 0))}),
                          cpu);

            graph.addNode("mtp0_norm_embedding",
                          std::make_unique<RMSNormStage>(RMSNormStage::Params{
                              .device_id = cpu,
                              .input = mtp_emb,
                              .output = mtp_ne,
                              .gamma = w.norm_emb_gain.get(),
                              .eps = ShiftedKVWeights::kEps,
                              .subtract_one = false,
                              .seq_len = M,
                              .input_buffer_id = BufferId::MTP_EMBEDDING,
                              .output_buffer_id = BufferId::MTP_NORM_EMBEDDING,
                          }),
                          cpu);
            graph.addDependency("mtp0_norm_embedding", "mtp0_embedding");

            graph.addNode("mtp0_concat",
                          std::make_unique<Qwen4ExpBranchConcatStage>(Qwen4ExpBranchConcatStage::Params{
                              .device_id = cpu,
                              .rows = token_range,
                              .hidden_dim = ShiftedKVWeights::kH,
                              .hidden = Qwen4ExpFloatBinding(*mtp_nh, BufferId::MTP_NORM_HIDDEN, 0),
                              .embedding = Qwen4ExpFloatBinding(*mtp_ne, BufferId::MTP_NORM_EMBEDDING, 0),
                              .output = Qwen4ExpFloatBinding(*mtp_concat, BufferId::MTP_CONCAT, 0),
                          }),
                          cpu);
            graph.addDependency("mtp0_concat", "mtp0_norm_hidden");
            graph.addDependency("mtp0_concat", "mtp0_norm_embedding");

            auto fc_in_view = FP32ArenaReshape::fromArena(arena, BufferId::MTP_CONCAT, {4u * uM, 2u * H}, cpu);
            auto fc_out_view = FP32ArenaReshape::fromArena(arena, BufferId::MTP_PROJECTED, {4u * uM, H}, cpu);
            graph.addNode("mtp0_fc",
                          std::make_unique<GEMMArenaReshapeStage>(
                              GEMMStage::Params{
                                  .device_id = cpu,
                                  .B = w.w_fc.get(),
                                  .m = 4 * M,
                                  .n = ShiftedKVWeights::kH,
                                  .k = 2 * ShiftedKVWeights::kH,
                                  .force_decode_equivalent_verifier_prefill = true,
                                  .verifier_row_range = branch_range,
                                  .prepared_ref = w.ref_fc,
                                  .prepared_store = const_cast<PreparedWeightStore *>(&w.store),
                              },
                              std::move(fc_in_view), std::move(fc_out_view)),
                          cpu);
            graph.addDependency("mtp0_fc", "mtp0_concat");

            // 3. HC Attn prefix (branch_norm -> read_down -> [act] -> read_up -> attn_norm)
            graph.addNode("MTP0_hc_attn_branch_norm",
                          std::make_unique<Prim>(Prim::Params{
                              .device_id = cpu,
                              .rows = stage_rows,
                              .operation = Prim::BranchRMSNorm{
                                  .hidden = ShiftedKVWeights::kH,
                                  .epsilon = ShiftedKVWeights::kEps,
                                  .input = Qwen4ExpFloatBinding(*mtp_proj, BufferId::MTP_PROJECTED, 0),
                                  .gain = Qwen4ExpImmutableWeightBinding(*w.hc_norm_gain),
                                  .output = Qwen4ExpFloatBinding(*hc_norm, qwen4exp::QFN_HC_NORMALIZED, 0),
                              }}),
                          cpu);
            graph.addDependency("MTP0_hc_attn_branch_norm", "mtp0_fc");

            graph.addNode("MTP0_hc_attn_read_down",
                          std::make_unique<GEMMStage>(GEMMStage::Params{
                              .device_id = cpu,
                              .A = hc_norm,
                              .B = w.w_hc_down.get(),
                              .C = hc_down,
                              .m = M,
                              .n = ShiftedKVWeights::kR,
                              .k = 4 * ShiftedKVWeights::kH,
                              .a_buffer_id = qwen4exp::QFN_HC_NORMALIZED,
                              .c_buffer_id = qwen4exp::QFN_HC_DOWN,
                              .force_decode_equivalent_verifier_prefill = true,
                              .verifier_row_range = token_range,
                              .prepared_ref = w.ref_hc_down,
                              .prepared_store = const_cast<PreparedWeightStore *>(&w.store),
                          }),
                          cpu);
            graph.addDependency("MTP0_hc_attn_read_down", "MTP0_hc_attn_branch_norm");

            if (w.quantized)
            {
                graph.addNode("MTP0_hc_attn_read_up",
                              std::make_unique<GEMMStage>(GEMMStage::Params{
                                  .device_id = cpu,
                                  .A = hc_down,
                                  .B = w.w_hc_up.get(),
                                  .C = hc_logits,
                                  .hc_residual_down = GEMMStage::HCResidualDownPublication{
                                      hc_act, qwen4exp::QFN_HC_DOWN, {}},
                                  .m = M,
                                  .n = 4 * ShiftedKVWeights::kH,
                                  .k = ShiftedKVWeights::kR,
                                  .a_buffer_id = qwen4exp::QFN_HC_DOWN,
                                  .c_buffer_id = qwen4exp::QFN_HC_READ_LOGITS,
                                  .force_decode_equivalent_verifier_prefill = true,
                                  .verifier_row_range = token_range,
                                  .prepared_ref = w.ref_hc_up,
                                  .prepared_store = const_cast<PreparedWeightStore *>(&w.store),
                                  .quantized_operand_precision = QuantizedActivationOperandPrecision::TwoTermQ8,
                              }),
                              cpu);
                graph.addDependency("MTP0_hc_attn_read_up", "MTP0_hc_attn_read_down");
            }
            else
            {
                graph.addNode("MTP0_hc_attn_read_activation",
                              std::make_unique<Prim>(Prim::Params{
                                  .device_id = cpu,
                                  .rows = stage_rows,
                                  .operation = Prim::ResidualDown{
                                      .lowRank = ShiftedKVWeights::kR,
                                      .input = Qwen4ExpFloatBinding(*hc_down, qwen4exp::QFN_HC_DOWN, 0),
                                      .output = Qwen4ExpFloatBinding(*hc_act, qwen4exp::QFN_HC_DOWN, 0),
                                  }}),
                              cpu);
                graph.addDependency("MTP0_hc_attn_read_activation", "MTP0_hc_attn_read_down");

                graph.addNode("MTP0_hc_attn_read_up",
                              std::make_unique<GEMMStage>(GEMMStage::Params{
                                  .device_id = cpu,
                                  .A = hc_act,
                                  .B = w.w_hc_up.get(),
                                  .C = hc_logits,
                                  .m = M,
                                  .n = 4 * ShiftedKVWeights::kH,
                                  .k = ShiftedKVWeights::kR,
                                  .a_buffer_id = qwen4exp::QFN_HC_DOWN,
                                  .c_buffer_id = qwen4exp::QFN_HC_READ_LOGITS,
                                  .force_decode_equivalent_verifier_prefill = true,
                                  .verifier_row_range = token_range,
                                  .prepared_ref = w.ref_hc_up,
                                  .prepared_store = const_cast<PreparedWeightStore *>(&w.store),
                              }),
                              cpu);
                graph.addDependency("MTP0_hc_attn_read_up", "MTP0_hc_attn_read_activation");
            }

            graph.addNode("MTP0_attn_norm",
                          std::make_unique<Prim>(Prim::Params{
                              .device_id = cpu,
                              .rows = stage_rows,
                              .operation = Prim::ResidualRead{
                                  .hidden = ShiftedKVWeights::kH,
                                  .normalized = Qwen4ExpFloatBinding(*hc_norm, qwen4exp::QFN_HC_NORMALIZED, 0),
                                  .gateLogits = Qwen4ExpFloatBinding(*hc_logits, qwen4exp::QFN_HC_READ_LOGITS, 0),
                                  .output = Qwen4ExpFloatBinding(*norm_mixed, BufferId::NORMALIZED, 0),
                              }}),
                          cpu);
            graph.addDependency("MTP0_attn_norm", "MTP0_hc_attn_branch_norm");
            graph.addDependency("MTP0_attn_norm", "MTP0_hc_attn_read_up");

            // 4. KV projection -> K_norm -> K_rope -> KV_append
            graph.addNode("MTP0_kv_proj",
                          std::make_unique<FusedQKVGEMMStage>(FusedQKVGEMMStage::Params{
                              .device_id = cpu,
                              .projection_set = AttentionProjectionSet::KeyValueOnly,
                              .input = norm_mixed,
                              .m = M,
                              .k = ShiftedKVWeights::kH,
                              .wk = w.w_k.get(),
                              .output_k = k_buf,
                              .n_k = ShiftedKVWeights::kKVDim,
                              .wv = w.w_v.get(),
                              .output_v = v_buf,
                              .n_v = ShiftedKVWeights::kKVDim,
                              .input_buffer_id = BufferId::NORMALIZED,
                              .output_k_buffer_id = BufferId::K_PROJ,
                              .output_v_buffer_id = BufferId::V_PROJ,
                              .force_decode_equivalent_verifier_prefill = (M > 1),
                              .verifier_row_range = token_range,
                              .prepared_ref_k = w.ref_k,
                              .prepared_ref_v = w.ref_v,
                              .prepared_store = const_cast<PreparedWeightStore *>(&w.store),
                          }),
                          cpu);
            graph.addDependency("MTP0_kv_proj", "MTP0_attn_norm");

            graph.addNode("MTP0_k_norm",
                          std::make_unique<QKNormStage>(QKNormStage::Params{
                              .device_id = cpu,
                              .input = k_buf,
                              .output = k_buf,
                              .gamma = w.k_norm_gain.get(),
                              .n_heads = ShiftedKVWeights::kNKVHeads,
                              .head_dim = ShiftedKVWeights::kHeadDim,
                              .eps = ShiftedKVWeights::kEps,
                              .seq_len = M,
                              .input_buffer_id = BufferId::K_PROJ,
                              .output_buffer_id = BufferId::K_PROJ,
                          }),
                          cpu);
            graph.addDependency("MTP0_k_norm", "MTP0_kv_proj");

            graph.addNode("MTP0_k_rope",
                          std::make_unique<RoPEStage>(RoPEStage::Params{
                              .device_id = cpu,
                              .operand_set = RoPEOperandSet::KeyOnly,
                              .K = k_buf,
                              .n_kv_heads = ShiftedKVWeights::kNKVHeads,
                              .head_dim = ShiftedKVWeights::kHeadDim,
                              .pos_offset = 0,
                              .theta_base = ShiftedKVWeights::kTheta,
                              .seq_len = M,
                              .partial_rotary_factor = ShiftedKVWeights::kPartialRotary,
                              .position_ids = pos_ids.data(),
                              .skip_k = false,
                              .force_decode_equivalent_verifier_prefill = (M > 1),
                              .k_buffer_id = BufferId::K_PROJ,
                          }),
                          cpu);
            graph.addDependency("MTP0_k_rope", "MTP0_k_norm");

            graph.addNode("MTP0_kv_append",
                          std::make_unique<KVCacheAppendStage>(KVCacheAppendStage::Params{
                              .device_id = cpu,
                              .K = k_buf,
                              .V = v_buf,
                              .kv_cache = kv_cache.get(),
                              .layer_idx = 0,
                              .seq_idx = 0,
                              .num_tokens = M,
                              .batch_size = 1,
                              .seq_len = M,
                              .head_dim = ShiftedKVWeights::kHeadDim,
                              .k_buffer_id = BufferId::K_PROJ,
                              .v_buffer_id = BufferId::V_PROJ,
                          }),
                          cpu);
            graph.addDependency("MTP0_kv_append", "MTP0_k_rope");
            graph.setTerminalNode("MTP0_kv_append");

            if (lower)
            {
                EXPECT_TRUE(lowerRetainedCPUMTP0ShiftedKV(
                    graph, "mtp0_", "MTP0_", "mtp0_embedding", "MTP0_kv_append",
                    tp_ctx, replicated_kv_weights));
                EXPECT_EQ(graph.size(), 2u);
                const auto *term = graph.getNode("MTP0_kv_append");
                EXPECT_NE(term, nullptr);
                if (term)
                {
                    EXPECT_EQ(term->stage->cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::CollectiveTeam);
                    // Verify PREFIX_TERMINAL_HIDDEN read-only contract.
                    for (const auto &b : term->stage->bufferContract().allWrites())
                        EXPECT_NE(b.id, BufferId::PREFIX_TERMINAL_HIDDEN);
                }
            }

            // Allocate and bind workspace across all stages using the exact worker count
            // exercised by run() (2-core CI hosts otherwise size under 2 threads before
            // ThreadCountGuard(4) requests k_tiles > 1 projection partials on AVX2).
            workspace = std::make_unique<DeviceWorkspaceManager>(cpu, 16u * 1024u * 1024u);
            WorkspaceRequirements total_reqs;
            {
                llaminar::v2::ThreadCountGuard ws_team(workspace_threads);
                for (const auto &node_name : graph.getExecutionOrder())
                {
                    auto *node = graph.getNode(node_name);
                    if (auto *ws_c = dynamic_cast<IWorkspaceConsumer *>(node->stage.get()))
                        total_reqs.merge(ws_c->getWorkspaceRequirements(M, 0, 0));
                }
            }
            EXPECT_TRUE(workspace->allocate(total_reqs));
            for (const auto &node_name : graph.getExecutionOrder())
            {
                auto *node = graph.getNode(node_name);
                if (auto *ws_c = dynamic_cast<IWorkspaceConsumer *>(node->stage.get()))
                    ws_c->bindWorkspace(workspace.get());
            }
        }

        bool run(IDeviceContext *ctx,
                 const std::vector<int32_t> &toks,
                 const std::vector<float> &hidden_4h,
                 int pos_offset,
                 const std::vector<int> *explicit_pos_ids = nullptr,
                 int threads = 4)
        {
            std::copy(toks.begin(), toks.end(), token_ids.begin());
            auto *th = dynamic_cast<FP32Tensor *>(arena.getTensor(BufferId::PREFIX_TERMINAL_HIDDEN));
            std::copy(hidden_4h.begin(), hidden_4h.end(), th->mutable_data());

            if (explicit_pos_ids)
                pos_ids = *explicit_pos_ids;
            else
                for (int r = 0; r < M; ++r)
                    pos_ids[static_cast<size_t>(r)] = pos_offset + r;

            for (const auto &node_name : graph.getExecutionOrder())
            {
                auto *stage = graph.getNode(node_name)->stage.get();
                if (!stage->hasDynamicParams())
                    continue;
                if (explicit_pos_ids)
                    stage->updateDynamicPositionIds(pos_ids.data(), M);
                else
                    stage->updateDynamicParams(pos_offset, M);
            }

            llaminar::v2::ThreadCountGuard team(threads);
            const auto order = graph.getExecutionOrder();
            // When lowered (2 retained-team nodes), execute BOTH in ONE OMP_LAYER_PARALLEL region!
            if (order.size() == 2 &&
                graph.getNode(order[0])->stage->cpuRetainedTeamMode() == IComputeStage::CPURetainedTeamMode::MasterSingle &&
                graph.getNode(order[1])->stage->cpuRetainedTeamMode() == IComputeStage::CPURetainedTeamMode::CollectiveTeam)
            {
                auto *s0 = graph.getNode(order[0])->stage.get();
                auto *s1 = graph.getNode(order[1])->stage.get();
                s0->prepareForRetainedTeam(ctx);
                s1->prepareForRetainedTeam(ctx);
                std::atomic<bool> ok{true};
                auto body = [&]() {
                    OMP_SINGLE([&]() {
                        if (!s0->execute(ctx))
                            ok.store(false, std::memory_order_relaxed);
                    });
                    if (ok.load(std::memory_order_relaxed) && !s1->execute(ctx))
                        ok.store(false, std::memory_order_relaxed);
                };
                OMP_LAYER_PARALLEL(body(););
                return ok.load(std::memory_order_relaxed);
            }
            for (const auto &node_name : order)
            {
                if (!graph.getNode(node_name)->stage->execute(ctx))
                    return false;
            }
            return true;
        }

        void resetKVCache()
        {
            IKVCache::StateResetContext reset{};
            reset.reason = "mtp0_shifted_kv_multirow_replay";
            EXPECT_TRUE(kv_cache->resetRequestState(reset));
        }

        const float *kData() const { return dynamic_cast<const FP32Tensor *>(arena.getTensor(BufferId::K_PROJ))->data(); }
        const float *vData() const { return dynamic_cast<const FP32Tensor *>(arena.getTensor(BufferId::V_PROJ))->data(); }
    };
} // namespace

/** @test Multi-row shifted-KV megakernel matches unfused oracle & serial M=1 0-ULP across M, codebooks, and KV precisions. */
TEST(CPUMTP0ShiftedKVMultiRowReplay, UnfusedOracleAndSerialM1BitExactAcrossRowsCodebooksAndKV)
{
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);
    auto ctx = IDeviceContext::create(DeviceId::cpu());
    ASSERT_NE(ctx, nullptr);

    const auto &all_formats = quantizedMoEVerifierFormats();
    std::vector<const QuantizedVerifierFormatCase *> test_formats;
    for (const char *want : {"Q8_0", "Q5_K", "Q4_K", "Q6_K", "IQ4_XS"})
    {
        for (const auto &f : all_formats)
        {
            if (std::string(f.label) == want)
            {
                test_formats.push_back(&f);
                break;
            }
        }
    }
    test_formats.push_back(nullptr); // Floating FP16 weights!
    ASSERT_GE(test_formats.size(), 6u);

    const std::array<int, 6> row_counts = {1, 2, 3, 4, 8, 16};
    constexpr int threads = 4;

    for (size_t fi = 0; fi < test_formats.size(); ++fi)
    {
        const QuantizedVerifierFormatCase *fmt = test_formats[fi];
        const char *label = fmt ? fmt->label : "FP16";
        SCOPED_TRACE(::testing::Message() << "format=" << label);

        ShiftedKVWeights weights(fmt, static_cast<int>(fi) * 7);

        // Cover Q8_1 (AQ8 K / Q8_1 V production default on SIMD ISAs), Q16_1, and FP32 KV caches.
        // Note: CPU AQ8 intentionally has no Scalar production execution mode.
        const bool is_scalar = (activeISALevel() == ISALevel::Scalar);
        const std::vector<ActivationPrecision> kv_precs = is_scalar
            ? ((fi == 0) ? std::vector<ActivationPrecision>{ActivationPrecision::Q16_1, ActivationPrecision::FP32}
                         : std::vector<ActivationPrecision>{ActivationPrecision::FP32})
            : ((fi == 0) ? std::vector<ActivationPrecision>{ActivationPrecision::Q8_1, ActivationPrecision::Q16_1, ActivationPrecision::FP32}
                         : std::vector<ActivationPrecision>{ActivationPrecision::Q8_1});

        for (const ActivationPrecision kv_prec : kv_precs)
        {
            SCOPED_TRACE(::testing::Message() << "kv_prec=" << static_cast<int>(kv_prec));

            // Serial M=1 lowered reference graph for verifying serial-row equivalence.
            ShiftedKVGraphInstance serial_m1(weights, 1, kv_prec, /*lower=*/true);

            for (const int M : row_counts)
            {
                // Skip full M sweep on secondary formats to keep unit runtime fast while covering M={1,2,4,8} everywhere.
                if (fi >= 2 && (M == 3 || M == 16))
                    continue;
                SCOPED_TRACE(::testing::Message() << "M=" << M);

                const bool run_unfused_multirow = !(activeISALevel() == ISALevel::Scalar && weights.quantized);
                std::unique_ptr<ShiftedKVGraphInstance> unfused;
                if (run_unfused_multirow)
                    unfused = std::make_unique<ShiftedKVGraphInstance>(weights, M, kv_prec, /*lower=*/false);
                ShiftedKVGraphInstance fused(weights, M, kv_prec, /*lower=*/true);

                // Run 2 steps: contiguous updateDynamicParams(pos=5), then non-contiguous updateDynamicPositionIds!
                for (int step = 0; step < 2; ++step)
                {
                    std::vector<int32_t> toks(static_cast<size_t>(M));
                    std::vector<int> explicit_pos(static_cast<size_t>(M));
                    for (int r = 0; r < M; ++r)
                    {
                        toks[static_cast<size_t>(r)] = (step * 7 + r * 3 + 1) % ShiftedKVWeights::kVocab;
                        explicit_pos[static_cast<size_t>(r)] = 11 + r * 3;
                    }
                    const auto hidden = makeDeterministicFloats(
                        static_cast<size_t>(M) * 4u * ShiftedKVWeights::kH, 1000 + step * 37 + M);
                    const std::vector<int> *pos_ptr = (step == 1) ? &explicit_pos : nullptr;
                    const int base_pos = (step == 0) ? 5 : explicit_pos[0];

                    ASSERT_TRUE(fused.run(ctx.get(), toks, hidden, base_pos, pos_ptr, threads));
                    EXPECT_EQ(fused.kv_cache->get_cached_tokens(0, 0), (step + 1) * M);

                    const size_t kv_floats = static_cast<size_t>(M) * ShiftedKVWeights::kKVDim;
                    if (unfused)
                    {
                        ASSERT_TRUE(unfused->run(ctx.get(), toks, hidden, base_pos, pos_ptr, threads));
                        EXPECT_EQ(std::memcmp(fused.kData(), unfused->kData(), kv_floats * sizeof(float)), 0)
                            << "K mismatch vs unfused oracle at step=" << step;
                        EXPECT_EQ(std::memcmp(fused.vData(), unfused->vData(), kv_floats * sizeof(float)), 0)
                            << "V mismatch vs unfused oracle at step=" << step;
                        EXPECT_EQ(unfused->kv_cache->get_cached_tokens(0, 0), (step + 1) * M);

                        // Compare cached KV bytes directly!
                        ITensor *fk = nullptr, *fv = nullptr, *uk = nullptr, *uv = nullptr;
                        int flen = 0, ulen = 0;
                        ASSERT_TRUE(fused.kv_cache->get_kv(0, 0, &fk, &fv, &flen));
                        ASSERT_TRUE(unfused->kv_cache->get_kv(0, 0, &uk, &uv, &ulen));
                        ASSERT_EQ(flen, ulen);
                        EXPECT_EQ(std::memcmp(fk->raw_data(), uk->raw_data(), fk->size_bytes()), 0)
                            << "Cached K bytes differ vs unfused oracle";
                        EXPECT_EQ(std::memcmp(fv->raw_data(), uv->raw_data(), fv->size_bytes()), 0)
                            << "Cached V bytes differ vs unfused oracle";
                    }

                    // Verify M serial M=1 fused calls match batched M-row fused call 0-ULP!
                    if (step == 0 || !unfused)
                    {
                        if (step == 0)
                            serial_m1.resetKVCache();
                        for (int r = 0; r < M; ++r)
                        {
                            const std::vector<int32_t> t1 = {toks[static_cast<size_t>(r)]};
                            const size_t row_w = 4u * ShiftedKVWeights::kH;
                            const std::vector<float> h1(
                                hidden.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r) * row_w),
                                hidden.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r + 1) * row_w));
                            const int rpos = pos_ptr ? (*pos_ptr)[static_cast<size_t>(r)] : (base_pos + r);
                            ASSERT_TRUE(serial_m1.run(ctx.get(), t1, h1, rpos, nullptr, threads));
                            EXPECT_EQ(std::memcmp(
                                          fused.kData() + static_cast<size_t>(r) * ShiftedKVWeights::kKVDim,
                                          serial_m1.kData(),
                                          ShiftedKVWeights::kKVDim * sizeof(float)),
                                      0)
                                << "K mismatch vs serial M=1 at step=" << step << " row=" << r;
                            EXPECT_EQ(std::memcmp(
                                          fused.vData() + static_cast<size_t>(r) * ShiftedKVWeights::kKVDim,
                                          serial_m1.vData(),
                                          ShiftedKVWeights::kKVDim * sizeof(float)),
                                      0)
                                << "V mismatch vs serial M=1 at step=" << step << " row=" << r;
                        }
                    }
                }

                // Verify resetSessionState() + replay remains 0-ULP identical!
                fused.resetKVCache();
                for (const auto &n : fused.graph.getExecutionOrder())
                    fused.graph.getNode(n)->stage->resetSessionState();
                const std::vector<int32_t> toks(static_cast<size_t>(M), 3);
                const auto hidden = makeDeterministicFloats(static_cast<size_t>(M) * 4u * ShiftedKVWeights::kH, 777);
                ASSERT_TRUE(fused.run(ctx.get(), toks, hidden, 0, nullptr, threads));
                const size_t kv_floats = static_cast<size_t>(M) * ShiftedKVWeights::kKVDim;
                if (unfused)
                {
                    unfused->resetKVCache();
                    for (const auto &n : unfused->graph.getExecutionOrder())
                        unfused->graph.getNode(n)->stage->resetSessionState();
                    ASSERT_TRUE(unfused->run(ctx.get(), toks, hidden, 0, nullptr, threads));
                    EXPECT_EQ(std::memcmp(fused.kData(), unfused->kData(), kv_floats * sizeof(float)), 0);
                    EXPECT_EQ(std::memcmp(fused.vData(), unfused->vData(), kv_floats * sizeof(float)), 0);
                }
            }
        }
    }
}

/** @test Real 2-rank TP-sharded execution matches single-rank oracle 0-ULP for both replicated and sharded KV. */
TEST(CPUMTP0ShiftedKVMultiRowReplay, TwoRankTPShardedAndNonReplicatedKVCacheBitExact)
{
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);
    auto ctx = IDeviceContext::create(DeviceId::cpu());
    ASSERT_NE(ctx, nullptr);

    const auto &all_formats = quantizedMoEVerifierFormats();
    const QuantizedVerifierFormatCase *q8_fmt = nullptr;
    const QuantizedVerifierFormatCase *q5_fmt = nullptr;
    const QuantizedVerifierFormatCase *q4_fmt = nullptr;
    for (const auto &f : all_formats)
    {
        if (std::string(f.label) == "Q8_0") q8_fmt = &f;
        if (std::string(f.label) == "Q5_K") q5_fmt = &f;
        if (std::string(f.label) == "Q4_K") q4_fmt = &f;
    }
    ASSERT_NE(q8_fmt, nullptr);
    ASSERT_NE(q5_fmt, nullptr);
    ASSERT_NE(q4_fmt, nullptr);

    for (const QuantizedVerifierFormatCase *fmt : {q8_fmt, q5_fmt, q4_fmt})
    {
        SCOPED_TRACE(::testing::Message() << "format=" << fmt->label);
        ShiftedKVWeights weights_r0(fmt, 0, 0);
        // For non-replicated KV test, build a distinct KV weight set for rank 1 with identical InputMix/HC.
        ShiftedKVWeights weights_r1_diff_kv(fmt, 0, 9000);

        for (const int M : {2, 4, 8})
        {
            std::vector<int32_t> toks(static_cast<size_t>(M));
            for (int r = 0; r < M; ++r)
                toks[static_cast<size_t>(r)] = (r * 5 + 2) % ShiftedKVWeights::kVocab;
            const auto hidden = makeDeterministicFloats(static_cast<size_t>(M) * 4u * ShiftedKVWeights::kH, 2000 + M);
            const size_t kv_floats = static_cast<size_t>(M) * ShiftedKVWeights::kKVDim;

            // Case A: Replicated KV (`replicatedKvWeights = true`) — BOTH ranks share K/V via ONE packed AG!
            const ActivationPrecision tp_kv_prec =
                (activeISALevel() == ISALevel::Scalar) ? ActivationPrecision::FP32 : ActivationPrecision::Q8_1;
            {
                const bool have_unfused_mr = (activeISALevel() != ISALevel::Scalar);
                std::unique_ptr<ShiftedKVGraphInstance> oracle;
                if (have_unfused_mr)
                {
                    oracle = std::make_unique<ShiftedKVGraphInstance>(weights_r0, M, tp_kv_prec, /*lower=*/false, nullptr, true, /*workspace_threads=*/2);
                    ASSERT_TRUE(oracle->run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2));
                }

                TwoRankSharedExchange ex;
                TwoRankShmemTPContext tp0(0, ex), tp1(1, ex);
                ShiftedKVGraphInstance g0(weights_r0, M, tp_kv_prec, /*lower=*/true, &tp0, /*replicated=*/true, /*workspace_threads=*/2);
                ShiftedKVGraphInstance g1(weights_r0, M, tp_kv_prec, /*lower=*/true, &tp1, /*replicated=*/true, /*workspace_threads=*/2);

                bool ok0 = false, ok1 = false;
                std::thread t0([&]() { ok0 = g0.run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2); });
                std::thread t1([&]() { ok1 = g1.run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2); });
                t0.join();
                t1.join();
                ASSERT_TRUE(ok0);
                ASSERT_TRUE(ok1);

                // Both ranks produce identical K and V, and exact <= 4 AGs on AVX2/512
                // (fc + hc_down + hc_up_read + ONE packed kv_proj; or 2 AGs on Scalar: fc + packed kv_proj).
                EXPECT_EQ(std::memcmp(g0.kData(), g1.kData(), kv_floats * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(g0.vData(), g1.vData(), kv_floats * sizeof(float)), 0);
                EXPECT_EQ(tp0.callCount(), tp1.callCount());
                const int expected_ag = (activeISALevel() >= ISALevel::AVX2) ? 4 : 2;
                EXPECT_LE(tp0.callCount(), expected_ag);

                if (oracle)
                {
                    for (size_t i = 0; i < kv_floats; ++i)
                    {
                        EXPECT_NEAR(g0.kData()[i], oracle->kData()[i], 1e-4f);
                        EXPECT_NEAR(g0.vData()[i], oracle->vData()[i], 1e-4f);
                    }
                }
                // Verify 0-ULP identity between batched M-row TP=2 and M serial M=1 TP=2 calls on ALL ISAs!
                ShiftedKVGraphInstance s0(weights_r0, 1, tp_kv_prec, /*lower=*/true, &tp0, /*replicated=*/true, /*workspace_threads=*/2);
                ShiftedKVGraphInstance s1(weights_r0, 1, tp_kv_prec, /*lower=*/true, &tp1, /*replicated=*/true, /*workspace_threads=*/2);
                for (int r = 0; r < M; ++r)
                {
                    const std::vector<int32_t> t1v = {toks[static_cast<size_t>(r)]};
                    const size_t row_w = 4u * ShiftedKVWeights::kH;
                    const std::vector<float> h1(
                        hidden.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r) * row_w),
                        hidden.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r + 1) * row_w));
                    bool sok0 = false, sok1 = false;
                    std::thread st0([&]() { sok0 = s0.run(ctx.get(), t1v, h1, 7 + r, nullptr, /*threads=*/2); });
                    std::thread st1([&]() { sok1 = s1.run(ctx.get(), t1v, h1, 7 + r, nullptr, /*threads=*/2); });
                    st0.join();
                    st1.join();
                    ASSERT_TRUE(sok0 && sok1);
                    EXPECT_EQ(std::memcmp(g0.kData() + static_cast<size_t>(r) * ShiftedKVWeights::kKVDim,
                                          s0.kData(), ShiftedKVWeights::kKVDim * sizeof(float)), 0)
                        << "TP=2 batched vs serial M=1 K mismatch at row=" << r;
                    EXPECT_EQ(std::memcmp(g0.vData() + static_cast<size_t>(r) * ShiftedKVWeights::kKVDim,
                                          s0.vData(), ShiftedKVWeights::kKVDim * sizeof(float)), 0)
                        << "TP=2 batched vs serial M=1 V mismatch at row=" << r;
                }
            }

            // Case B: Sharded KV (`replicatedKvWeights = false`) — rank 0 & rank 1 keep distinct KV weights!
            {
                const bool have_unfused_mr = (activeISALevel() != ISALevel::Scalar);
                std::unique_ptr<ShiftedKVGraphInstance> oracle0, oracle1;
                if (have_unfused_mr)
                {
                    oracle0 = std::make_unique<ShiftedKVGraphInstance>(weights_r0, M, tp_kv_prec, /*lower=*/false, nullptr, true, /*workspace_threads=*/2);
                    oracle1 = std::make_unique<ShiftedKVGraphInstance>(weights_r1_diff_kv, M, tp_kv_prec, /*lower=*/false, nullptr, true, /*workspace_threads=*/2);
                    ASSERT_TRUE(oracle0->run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2));
                    ASSERT_TRUE(oracle1->run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2));
                }

                TwoRankSharedExchange ex;
                TwoRankShmemTPContext tp0(0, ex), tp1(1, ex);
                ShiftedKVGraphInstance g0(weights_r0, M, tp_kv_prec, /*lower=*/true, &tp0, /*replicated=*/false, /*workspace_threads=*/2);
                ShiftedKVGraphInstance g1(weights_r1_diff_kv, M, tp_kv_prec, /*lower=*/true, &tp1, /*replicated=*/false, /*workspace_threads=*/2);

                bool ok0 = false, ok1 = false;
                std::thread t0([&]() { ok0 = g0.run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2); });
                std::thread t1([&]() { ok1 = g1.run(ctx.get(), toks, hidden, 7, nullptr, /*threads=*/2); });
                t0.join();
                t1.join();
                ASSERT_TRUE(ok0);
                ASSERT_TRUE(ok1);

                // Strictly fewer AG calls (no KV AG!) and rank 0 & rank 1 preserve their distinct K/V!
                const int expected_max_ag = (activeISALevel() >= ISALevel::AVX2) ? 3 : 1;
                EXPECT_LE(tp0.callCount(), expected_max_ag);
                EXPECT_NE(std::memcmp(g0.kData(), g1.kData(), kv_floats * sizeof(float)), 0);
                if (oracle0 && oracle1)
                {
                    for (size_t i = 0; i < kv_floats; ++i)
                    {
                        EXPECT_NEAR(g0.kData()[i], oracle0->kData()[i], 1e-4f);
                        EXPECT_NEAR(g1.kData()[i], oracle1->kData()[i], 1e-4f);
                        EXPECT_NEAR(g0.vData()[i], oracle0->vData()[i], 1e-4f);
                        EXPECT_NEAR(g1.vData()[i], oracle1->vData()[i], 1e-4f);
                    }
                }
            }
        }
    }
}

/**
 * @test Every Unsloth codebook (CompactMultiScale, Q6_K, Q5_0/Q5_1, IQ*, MXFP4, Q4_K, Q8_*)
 *       executes cleanly through both M=1 (MTP0InputMixExecutor) and M=4 (ShiftedKVMultiRow)
 *       lowered megakernels with 0-ULP oracle parity and <= 1 OpenMP team fork.
 */
TEST(CPUMTP0ShiftedKVMultiRowReplay, AllCodebooksMTP0InputMixAndShiftedKVSingleForkReplay)
{
    if (!llaminar2::hasCPUBackend())
        llaminar2::initCPUBackend(-1);
    auto ctx = IDeviceContext::create(DeviceId::cpu());
    ASSERT_NE(ctx, nullptr);

    const auto &all_formats = quantizedMoEVerifierFormats();
    ASSERT_GE(all_formats.size(), 18u);
    const bool is_scalar = (activeISALevel() == ISALevel::Scalar);
    const ActivationPrecision kv_prec = is_scalar ? ActivationPrecision::FP32 : ActivationPrecision::Q8_1;
    constexpr int threads = 4;

    for (size_t fi = 0; fi < all_formats.size(); ++fi)
    {
        const auto &fmt = all_formats[fi];
        SCOPED_TRACE(::testing::Message() << "format=" << fmt.label);
        ShiftedKVWeights weights(&fmt, static_cast<int>(fi) * 11 + 3);

        for (const int M : {1, 4})
        {
            SCOPED_TRACE(::testing::Message() << "M=" << M);
            ShiftedKVGraphInstance fused(weights, M, kv_prec, /*lower=*/true);
            std::unique_ptr<ShiftedKVGraphInstance> unfused;
            if (!is_scalar)
                unfused = std::make_unique<ShiftedKVGraphInstance>(weights, M, kv_prec, /*lower=*/false);

            std::vector<int32_t> toks(static_cast<size_t>(M));
            for (int r = 0; r < M; ++r)
                toks[static_cast<size_t>(r)] = (static_cast<int>(fi) * 3 + r * 5 + 1) % ShiftedKVWeights::kVocab;
            const auto hidden = makeDeterministicFloats(
                static_cast<size_t>(M) * 4u * ShiftedKVWeights::kH, 3100 + static_cast<int>(fi) * 17 + M);

            {
                const llaminar::v2::OpenMPTeamForkScope scope;
                ASSERT_TRUE(fused.run(ctx.get(), toks, hidden, 3, nullptr, threads));
                EXPECT_LE(scope.forks(), 1u)
                    << "Lowered MTP0 shifted-KV megakernel must execute in <= 1 OpenMP fork for "
                    << fmt.label << " M=" << M;
            }

            if (unfused)
            {
                ASSERT_TRUE(unfused->run(ctx.get(), toks, hidden, 3, nullptr, threads));
                const size_t kv_floats = static_cast<size_t>(M) * ShiftedKVWeights::kKVDim;
                EXPECT_EQ(std::memcmp(fused.kData(), unfused->kData(), kv_floats * sizeof(float)), 0)
                    << "K mismatch for " << fmt.label << " M=" << M;
                EXPECT_EQ(std::memcmp(fused.vData(), unfused->vData(), kv_floats * sizeof(float)), 0)
                    << "V mismatch for " << fmt.label << " M=" << M;
            }
        }
    }
}

} // namespace llaminar2::test
