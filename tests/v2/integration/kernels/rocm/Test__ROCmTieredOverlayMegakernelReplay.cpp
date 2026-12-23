/**
 * @file Test__ROCmTieredOverlayMegakernelReplay.cpp
 * @brief ProductionTestPreflight ROCm captured-graph 0-ULP replay verification for
 *        all three TieredOverlay megakernels:
 *          1. `ROCmMappedFollowerMoEGrouped` (M=1,2,8,16 vs M=1 `ROCmMappedFollowerMoE`,
 *             0-ULP `memcmp == 0`, empty batch, partial prefix, prefill wire mode, compat,
 *             reset replay, and 1-node HIP graph capture).
 *          2. `ROCmMappedGroupedVerifierHCFFN` (M=1,4,8,16 vs M=1 serial per-row oracle,
 *             0-ULP `memcmp == 0`, IntermediateShard unweighted & CompleteExpert pre-weighted,
 *             FP16/FP32/BF16 routers, inline zero-node early CPU ticket publish, empty/partial
 *             tail sentinels, compat, reset replay, and 1-node HIP graph capture).
 *          3. `ROCmRetainedPrefillHCFFN` mapped continuation mode (`M=8, 64`, inline CPU ticket)
 *             + `ROCmMappedOverlayReturnFoldGate` (`M=1, 8, 64`, 0-ULP FP32, ContinuationCohort,
 *             FixedPoint32Adaptive16, 0..4 colocated CPU canonical tickets, fused SharedExpertGate,
 *             and 1-kernel `ROCmMappedOverlayPeerPublish` round-trip, all 1-node HIP graphs).
 */

#include <gtest/gtest.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "backends/GPUDeviceContextPool.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoE.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoEGrouped.h"
#include "kernels/rocm/moe/ROCmMappedOverlayReturnFoldGate.h"
#include "kernels/rocm/moe/ROCmMoEKernelInternal.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace rfg = llaminar2::rocm::mapped_overlay_return_fold_gate;
    namespace pf = llaminar2::rocm::retained_prefill_hc_ffn;

    constexpr int kDev = 0;

    struct ScopedHipStream
    {
        hipStream_t stream = nullptr;
        ScopedHipStream()
        {
            if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess || !stream)
                throw std::runtime_error("hipStreamCreateWithFlags failed");
        }
        ~ScopedHipStream()
        {
            if (stream)
            {
                (void)hipStreamSynchronize(stream);
                (void)hipStreamDestroy(stream);
            }
        }
        ScopedHipStream(const ScopedHipStream &) = delete;
        ScopedHipStream &operator=(const ScopedHipStream &) = delete;
    };

    template <typename T>
    struct DeviceBuf
    {
        T *ptr = nullptr;
        std::size_t count = 0u;

        DeviceBuf() = default;
        explicit DeviceBuf(std::size_t n) : count(n)
        {
            if (n > 0u)
            {
                if (hipMalloc(&ptr, n * sizeof(T)) != hipSuccess || !ptr)
                    throw std::runtime_error("hipMalloc failed");
            }
        }
        ~DeviceBuf()
        {
            if (ptr) (void)hipFree(ptr);
        }
        DeviceBuf(DeviceBuf &&o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0u; }
        DeviceBuf &operator=(DeviceBuf &&o) noexcept
        {
            if (this != &o)
            {
                if (ptr) (void)hipFree(ptr);
                ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0u;
            }
            return *this;
        }
        DeviceBuf(const DeviceBuf &) = delete;
        DeviceBuf &operator=(const DeviceBuf &) = delete;

        void zero(hipStream_t s) const
        {
            if (ptr && count > 0u)
                ASSERT_EQ(hipMemsetAsync(ptr, 0, count * sizeof(T), s), hipSuccess);
        }
        void upload(const std::vector<T> &h, hipStream_t s) const
        {
            ASSERT_EQ(h.size(), count);
            if (count > 0u)
                ASSERT_EQ(hipMemcpyAsync(ptr, h.data(), count * sizeof(T), hipMemcpyHostToDevice, s), hipSuccess);
        }
        void uploadScalar(const T &val, hipStream_t s) const
        {
            ASSERT_EQ(count, 1u);
            ASSERT_EQ(hipMemcpyAsync(ptr, &val, sizeof(T), hipMemcpyHostToDevice, s), hipSuccess);
        }
        std::vector<T> download(hipStream_t s) const
        {
            std::vector<T> out(count);
            if (count > 0u)
            {
                EXPECT_EQ(hipMemcpyAsync(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost, s), hipSuccess);
                EXPECT_EQ(hipStreamSynchronize(s), hipSuccess);
            }
            return out;
        }
        T downloadScalar(hipStream_t s) const
        {
            T out{};
            EXPECT_EQ(hipMemcpyAsync(&out, ptr, sizeof(T), hipMemcpyDeviceToHost, s), hipSuccess);
            EXPECT_EQ(hipStreamSynchronize(s), hipSuccess);
            return out;
        }
    };

    /** @brief Capture a callable on @p stream, assert exact HIP kernel node count, instantiate & launch twice or once. */
    template <typename Fn>
    void captureVerifyAndLaunch(hipStream_t stream, std::size_t expected_nodes, Fn &&fn, int replays = 1)
    {
        ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        fn();
        hipGraph_t graph = nullptr;
        ASSERT_EQ(hipStreamEndCapture(stream, &graph), hipSuccess);
        ASSERT_NE(graph, nullptr);

        std::size_t num_nodes = 0u;
        ASSERT_EQ(hipGraphGetNodes(graph, nullptr, &num_nodes), hipSuccess);
        EXPECT_EQ(num_nodes, expected_nodes);

        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);
        ASSERT_NE(exec, nullptr);
        for (int i = 0; i < replays; ++i)
        {
            ASSERT_EQ(hipGraphLaunch(exec, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        }
        EXPECT_EQ(hipGraphExecDestroy(exec), hipSuccess);
        EXPECT_EQ(hipGraphDestroy(graph), hipSuccess);
    }

    struct PreparedMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    PreparedMatrix prepareMatrix(
        std::string_view format_label,
        int n,
        int k,
        std::uint32_t seed,
        DeviceId device,
        const std::string &name)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedMatrix out;
        out.host_tensor = fmt.create({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed},
            GPUPreparedWeightPoolLayout::SourceNative);
        auto *rocm_kernel = dynamic_cast<llaminar2::rocm::ROCmQuantisedGemmKernel *>(out.prepared.kernel);
        if (!rocm_kernel || !rocm_kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    std::vector<float> makeDeterministicFloats(std::size_t n, std::uint32_t seed, float scale)
    {
        std::vector<float> out(n);
        std::uint32_t s = seed ^ 0x9E3779B9u;
        for (std::size_t i = 0u; i < n; ++i)
        {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            const float u = static_cast<float>(static_cast<std::int32_t>(s & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            out[i] = u * scale;
        }
        return out;
    }

    std::vector<std::uint16_t> floatToFp16Bits(const std::vector<float> &src)
    {
        std::vector<std::uint16_t> out(src.size());
        for (std::size_t i = 0u; i < src.size(); ++i)
        {
            const __half h = __float2half_rn(src[i]);
            std::uint16_t bits = 0u;
            std::memcpy(&bits, &h, sizeof(bits));
            out[i] = bits;
        }
        return out;
    }

    std::vector<std::uint16_t> floatToBf16Bits(const std::vector<float> &src)
    {
        std::vector<std::uint16_t> out(src.size());
        for (std::size_t i = 0u; i < src.size(); ++i)
        {
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &src[i], sizeof(bits));
            out[i] = static_cast<std::uint16_t>(bits >> 16u);
        }
        return out;
    }

    double cosineSim(const std::vector<float> &a, const std::vector<float> &b)
    {
        if (a.size() != b.size() || a.empty()) return 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0u; i < a.size(); ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : (na == 0.0 && nb == 0.0 ? 1.0 : 0.0);
    }

    std::size_t countBitDiffs(const std::vector<float> &a, const std::vector<float> &b)
    {
        if (a.size() != b.size()) return std::max(a.size(), b.size());
        std::size_t diffs = 0u;
        for (std::size_t i = 0u; i < a.size(); ++i)
        {
            std::uint32_t ba = 0u, bb = 0u;
            std::memcpy(&ba, &a[i], sizeof(ba));
            std::memcpy(&bb, &b[i], sizeof(bb));
            if (ba != bb) ++diffs;
        }
        return diffs;
    }

    struct RuntimeExpertFixture
    {
        int E = 0;
        int K = 0;
        int H = 0;
        int F = 0;
        std::vector<PreparedMatrix> gate_mats;
        std::vector<PreparedMatrix> up_mats;
        std::vector<PreparedMatrix> down_mats;
        DeviceBuf<DeviceMoELayerRuntime> runtime_dev;
        DeviceBuf<std::int32_t> route_ids_dev;
        DeviceBuf<float> route_weights_dev;
        DeviceBuf<std::int32_t> route_part_dev;
        std::uint32_t gate_mask = 0u;
        std::uint32_t down_mask = 0u;
        DeviceMoEIntermediateShardBinding original_shard{};
    };

    DeviceMoEIntermediateShardBinding makeTestIntermediateShardBinding(int E, int H, int F)
    {
        struct BindingRecord
        {
            MoEOverlayJointRouteTarget target;
            std::uint32_t hidden_columns;
            std::uint32_t source_columns;
            std::uint32_t first_column;
            std::uint32_t local_columns;
        };
        static_assert(sizeof(BindingRecord) == sizeof(DeviceMoEIntermediateShardBinding));
        const BindingRecord rec{
            MoEOverlayJointRouteTarget::fromOriginalCohort(E, 0, 0, 0),
            static_cast<std::uint32_t>(H),
            static_cast<std::uint32_t>(F),
            0u,
            static_cast<std::uint32_t>(F),
        };
        return std::bit_cast<DeviceMoEIntermediateShardBinding>(rec);
    }

    RuntimeExpertFixture buildRuntimeExpertFixture(
        DeviceId device,
        hipStream_t stream,
        int E,
        int K,
        int H,
        int F,
        int max_rows,
        const std::vector<std::string_view> &gate_formats,
        const std::vector<std::string_view> &down_formats,
        const std::vector<std::uint8_t> &local_mask,
        bool intermediate_shard,
        std::uint32_t seed_base)
    {
        RuntimeExpertFixture fx{};
        fx.E = E; fx.K = K; fx.H = H; fx.F = F;
        fx.gate_mats.reserve(E);
        fx.up_mats.reserve(E);
        fx.down_mats.reserve(E);
        fx.runtime_dev = DeviceBuf<DeviceMoELayerRuntime>(1u);
        fx.route_ids_dev = DeviceBuf<std::int32_t>(static_cast<std::size_t>(max_rows * K));
        fx.route_weights_dev = DeviceBuf<float>(static_cast<std::size_t>(max_rows * K));
        fx.route_part_dev = DeviceBuf<std::int32_t>(static_cast<std::size_t>(max_rows * K));

        DeviceMoELayerRuntime host_rt{};
        std::memset(&host_rt, 0, sizeof(host_rt));
        host_rt.active_bank = 0u;
        host_rt.active_epoch = 1u;
        host_rt.expert_count = static_cast<std::uint32_t>(E);
        host_rt.top_k = static_cast<std::uint32_t>(K);
        host_rt.participant_id = 0u;
        host_rt.route_expert_ids = fx.route_ids_dev.ptr;
        host_rt.route_weights = fx.route_weights_dev.ptr;
        host_rt.route_participant_ids = fx.route_part_dev.ptr;

        if (intermediate_shard)
        {
            fx.original_shard = makeTestIntermediateShardBinding(E, H, F);
            host_rt.intermediate_shard = fx.original_shard;
        }

        host_rt.banks[0].epoch = 1u;
        host_rt.banks[0].expert_count = static_cast<std::uint32_t>(E);
        const std::uint32_t local_flags = toMoEExpertFlags(
            DeviceMoEExpertFlags::Valid | DeviceMoEExpertFlags::Resident | DeviceMoEExpertFlags::LocalCompute);
        for (int e = 0; e < E; ++e)
        {
            const std::string_view gf = gate_formats[static_cast<std::size_t>(e) % gate_formats.size()];
            const std::string_view df = down_formats[static_cast<std::size_t>(e) % down_formats.size()];
            fx.gate_mats.push_back(prepareMatrix(gf, F, H, seed_base + e * 3 + 0, device, "g_" + std::to_string(e)));
            fx.up_mats.push_back(prepareMatrix(gf, F, H, seed_base + e * 3 + 1, device, "u_" + std::to_string(e)));
            fx.down_mats.push_back(prepareMatrix(df, H, F, seed_base + e * 3 + 2, device, "d_" + std::to_string(e)));

            const bool is_local = local_mask[static_cast<std::size_t>(e)] != 0u;
            host_rt.banks[0].local_compute_mask[e] = is_local ? 1u : 0u;
            host_rt.banks[0].overlay_route_participant[e] = intermediate_shard
                ? (is_local ? fx.original_shard.target().cohortTarget() : MoEOverlayRouteTarget::whole(1).word())
                : MoEOverlayRouteTarget::whole(is_local ? 0 : 1).word();
            auto &exp_view = host_rt.banks[0].experts[e];
            exp_view.logical_expert_id = e;
            exp_view.local_slot = is_local ? e : -1;
            exp_view.owner_participant = intermediate_shard ? -1 : (is_local ? 0 : 1);
            exp_view.weight_format = DeviceMoEWeightFormat::NativeQuantised;
            exp_view.projection_set = intermediate_shard
                ? DeviceMoEProjectionSet::IntermediateShard
                : DeviceMoEProjectionSet::CompleteExpert;
            exp_view.flags = is_local ? local_flags : 0u;
            exp_view.gate = fx.gate_mats.back().desc;
            exp_view.up = fx.up_mats.back().desc;
            exp_view.down = fx.down_mats.back().desc;
            fx.gate_mask |= nativeQuantisedCodebookMaskBit(exp_view.gate.codebook_id);
            fx.down_mask |= nativeQuantisedCodebookMaskBit(exp_view.down.codebook_id);
        }
        fx.runtime_dev.uploadScalar(host_rt, stream);
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
        return fx;
    }

    class ROCmTieredOverlayMegakernelReplayTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if (hipGetDeviceCount(&count) != hipSuccess || count <= kDev)
                GTEST_SKIP() << "ROCm device 0 unavailable";
            ASSERT_EQ(hipSetDevice(kDev), hipSuccess);
            llaminar2::initializeROCmHardwareMetadata();
        }
    };

    // =========================================================================
    // 1. Deliverable 1: ROCmMappedFollowerMoEGrouped (M=1..16 vs M=1 0-ULP)
    // =========================================================================
    TEST_F(ROCmTieredOverlayMegakernelReplayTest, MappedFollowerMoEGrouped_BitExactVsM1_AllRepresentativeCodebooks)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int E = 12;
        constexpr int K = 4;
        constexpr int H = 256;
        constexpr int F = 64;

        struct CodebookPair { const char *name; std::vector<std::string_view> g; std::vector<std::string_view> d; bool expect_compat; };
        const std::vector<CodebookPair> cases = {
            {"Q8_0xQ8_0",        {"Q8_0"},                 {"Q8_0"},   false},
            {"Q4KxQ5K",          {"Q4_K"},                 {"Q5_K"},   false},
            {"Q6KxQ8_0",         {"Q6_K"},                 {"Q8_0"},   false},
            {"IQ4NLxIQ4NL",      {"IQ4_NL"},               {"IQ4_NL"}, false},
            {"IQ3XXSxIQ4NL",     {"IQ3_XXS"},              {"IQ4_NL"}, false},
            {"IQ2SxQ2_0",        {"IQ2_S"},                {"Q2_0"},   false},
            {"IQ1SxIQ1_S",       {"IQ1_S"},                {"IQ1_S"},  false},
            {"CompatMixed3x4",   {"Q4_K", "Q5_0", "Q6_K"}, {"IQ4_NL"}, true},
        };

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[1] = 0u;
        local_mask[7] = 0u;

        std::uint64_t gen = 100u;
        for (const auto &tc : cases)
        {
            SCOPED_TRACE(tc.name);
            auto fx = buildRuntimeExpertFixture(
                dev, st.stream, E, K, H, F, /*max_rows=*/16, tc.g, tc.d, local_mask, false,
                static_cast<std::uint32_t>(gen * 31u));

            const void *gf_fn = rocm::fastMappedFollowerMoEGroupedKernelFunction(fx.gate_mask, fx.down_mask);
            ASSERT_NE(gf_fn, nullptr);
            EXPECT_EQ(rocm::isFastMappedFollowerMoEGroupedCompatFunction(gf_fn), tc.expect_compat);

            for (int M : std::array<int, 3>{2, 8, 16})
            {
                const int live_rows = (M == 8) ? 5 : M; // Exercise partial prefix on M=8!
                const int cap_entries = M * K;

                // Build deterministic CSR dispatch payload for rows 0..live_rows-1
                std::vector<float> host_hidden = makeDeterministicFloats(static_cast<std::size_t>(M) * H, 1000u + M, 0.7f);
                std::vector<std::int32_t> h_row_ids(M, 0);
                std::vector<std::int32_t> h_offsets(M + 1, 0);
                std::vector<std::int32_t> h_eids(cap_entries, -1);
                std::vector<float> h_wts(cap_entries, 0.0f);
                std::vector<std::int32_t> h_orig_slots(cap_entries, -1);
                std::vector<std::int32_t> h_comp_slots(cap_entries, -1);

                int cursor = 0;
                for (int r = 0; r < live_rows; ++r)
                {
                    h_row_ids[r] = r;
                    h_offsets[r] = cursor;
                    int local_idx = 0;
                    for (int s = 0; s < K; ++s)
                    {
                        const int eid = (r * 3 + s * 5) % E;
                        if (local_mask[eid] == 0u) continue;
                        h_eids[cursor] = eid;
                        h_wts[cursor] = 0.15f + 0.1f * static_cast<float>(s);
                        h_orig_slots[cursor] = r * K + s;
                        h_comp_slots[cursor] = r * K + local_idx;
                        ++local_idx;
                        ++cursor;
                    }
                }
                const int live_entries = cursor;
                for (int r = live_rows; r <= M; ++r) h_offsets[r] = live_entries;

                constexpr MoEOverlayActivationDigest kTestDigest{0x1122334455667788ull, 0x99aabbccddeeff01ull};
                DeviceBuf<DeviceMoEOverlayEpochTicket> d_pl_ticket(1u);
                DeviceBuf<DeviceMoEOverlayEpochStatus> d_pl_status(1u);
                d_pl_ticket.zero(st.stream);
                d_pl_status.zero(st.stream);
                MoEOverlayRoutePlacementDeviceBinding pl_binding{};
                pl_binding.banks[0] = {
                    .route_participants = fx.runtime_dev.ptr->banks[0].overlay_route_participant,
                    .epoch = &fx.runtime_dev.ptr->banks[0].epoch,
                };
                pl_binding.banks[1] = {
                    .route_participants = fx.runtime_dev.ptr->banks[1].overlay_route_participant,
                    .epoch = &fx.runtime_dev.ptr->banks[1].epoch,
                };
                pl_binding.ticket = d_pl_ticket.ptr;
                pl_binding.status = d_pl_status.ptr;
                pl_binding.expert_count = static_cast<std::uint32_t>(E);

                // --- Reference: run M=1 ROCmMappedFollowerMoE serially per row ---
                std::vector<float> ref_return(static_cast<std::size_t>(cap_entries) * H, 0.0f);
                {
                    DeviceBuf<std::uint32_t> bar1(16u);
                    DeviceBuf<rocm::MappedFollowerScratchHeader> hdr1(1u);
                    DeviceBuf<std::uint8_t> hq8_1(rocm::MappedFollowerScratchLayout::hiddenQ8Bytes(H));
                    DeviceBuf<float> gp1(static_cast<std::size_t>(K) * F);
                    DeviceBuf<std::int32_t> d_rid1(1u), d_off1(2u), d_eid1(K), d_os1(K), d_cs1(K), d_act1(1u);
                    DeviceBuf<float> d_wt1(K), d_hid1(H), d_ret1(static_cast<std::size_t>(K) * H);
                    DeviceBuf<float> d_dummy_local(static_cast<std::size_t>(K) * H);
                    DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl1(1u);
                    DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant1(1u);

                    rocm::MappedFollowerMoEArgs a1{};
                    a1.barrier_state = bar1.ptr;
                    a1.scratch_header = hdr1.ptr;
                    a1.scratch_hidden_q8 = hq8_1.ptr;
                    a1.scratch_gate_partials = gp1.ptr;
                    a1.dispatch_launch.packet.packet = {
                        .row_ids = d_rid1.ptr, .entry_offsets = d_off1.ptr, .expert_ids = d_eid1.ptr,
                        .route_weights = d_wt1.ptr, .original_route_slots = d_os1.ptr,
                        .compact_route_slots = d_cs1.ptr, .hidden_rows_fp32 = d_hid1.ptr,
                        .row_capacity = 1u, .entry_capacity = static_cast<std::size_t>(K),
                        .d_model = H, .top_k = K,
                    };
                    a1.dispatch_launch.packet.placement = pl_binding;
                    a1.dispatch_launch.packet.control = d_ctrl1.ptr;
                    a1.dispatch_launch.packet.grant = d_grant1.ptr;
                    a1.dispatch_launch.packet.hidden_rows_fp32 = d_hid1.ptr;
                    a1.dispatch_launch.packet.routing_indices_fp32 = d_wt1.ptr;
                    a1.dispatch_launch.packet.routing_weights_fp32 = d_wt1.ptr;
                    a1.dispatch_launch.packet.active_row_count_device = d_act1.ptr;
                    a1.dispatch_launch.packet.physical_rows = 1;
                    a1.dispatch_launch.packet.stage_ordinal = 0u;
                    a1.dispatch_launch.packet.model_layer_index = 0;
                    a1.dispatch_launch.acquire = {.signal = &d_ctrl1.ptr->buffers[0].dispatch_signal.value, .value = 1u};
                    a1.return_launch.packet.local_canonical_route_contributions_fp32 = d_dummy_local.ptr;
                    a1.return_launch.packet.dispatch = a1.dispatch_launch.packet.packet;
                    a1.return_launch.packet.returned = {
                        .canonical_route_contributions_fp32 = d_ret1.ptr,
                        .route_slot_capacity = static_cast<std::size_t>(K),
                        .d_model = H,
                    };
                    a1.return_launch.packet.control = d_ctrl1.ptr;
                    a1.return_launch.packet.grant = d_grant1.ptr;
                    a1.return_launch.packet.physical_rows = 1;
                    a1.return_launch.packet.stage_ordinal = 0u;
                    a1.return_launch.packet.model_layer_index = 0;
                    a1.return_launch.publication = {.signal = &d_ctrl1.ptr->buffers[0].return_signal.value, .value = 1u};
                    a1.runtime = fx.runtime_dev.ptr;
                    a1.hidden_columns = H;
                    a1.routed_columns = F;
                    a1.experts = E;
                    a1.top_k = K;
                    a1.gate_execution_mask = fx.gate_mask;
                    a1.down_execution_mask = fx.down_mask;
                    a1.observe_histogram = 0u;

                    const std::uint64_t g1 = ++gen;
                    const auto prog1 = rocm::prepareMappedFollowerMoE(dev, a1, g1);

                    for (int r = 0; r < live_rows; ++r)
                    {
                        const int beg = h_offsets[r], end = h_offsets[r + 1];
                        const int cnt = end - beg;
                        if (cnt == 0) continue;

                        bar1.zero(st.stream);
                        d_ret1.zero(st.stream);
                        d_rid1.uploadScalar(0, st.stream);
                        d_off1.upload({0, cnt}, st.stream);
                        std::vector<std::int32_t> e1(K, -1), os1(K, -1), cs1(K, -1);
                        std::vector<float> w1(K, 0.0f);
                        for (int i = 0; i < cnt; ++i)
                        {
                            e1[i] = h_eids[beg + i];
                            w1[i] = h_wts[beg + i];
                            os1[i] = i;
                            cs1[i] = i;
                        }
                        d_eid1.upload(e1, st.stream);
                        d_wt1.upload(w1, st.stream);
                        d_os1.upload(os1, st.stream);
                        d_cs1.upload(cs1, st.stream);
                        d_hid1.upload(
                            std::vector<float>(host_hidden.begin() + std::size_t(r) * H,
                                               host_hidden.begin() + std::size_t(r + 1) * H),
                            st.stream);

                        MoEOverlayActivationEpochControl ctrl{};
                        ctrl.channel.magic = kMoEOverlayActivationMagic;
                        ctrl.channel.abi_version = kMoEOverlayActivationABIVersion;
                        ctrl.channel.stage_count = 1u;
                        ctrl.channel.prefill_wire_policy =
                            static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
                        ctrl.admission.last_generation = 1u;
                        ctrl.admission.digest = kTestDigest;
                        ctrl.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
                        ctrl.admission.ready_signal = 1u;
                        ctrl.identity.digest = kTestDigest;
                        ctrl.identity.epoch_generation = 1u;
                        ctrl.identity.placement_epoch_floor = 1u;
                        ctrl.identity.physical_rows_per_request = 1u;
                        ctrl.identity.stage_count = 1u;
                        ctrl.buffers[0].dispatch_descriptor.digest = kTestDigest;
                        ctrl.buffers[0].dispatch_descriptor.timeline = 1u;
                        ctrl.buffers[0].dispatch_descriptor.placement_epoch = 1u;
                        ctrl.buffers[0].dispatch_descriptor.live_rows = 1u;
                        ctrl.buffers[0].dispatch_descriptor.live_entries = static_cast<std::uint64_t>(cnt);
                        ctrl.buffers[0].dispatch_descriptor.payload_bytes =
                            moeOverlayDispatchPayloadBytes(1u, static_cast<std::uint64_t>(cnt), static_cast<std::uint32_t>(H));
                        ctrl.buffers[0].dispatch_descriptor.stage_ordinal = 0u;
                        ctrl.buffers[0].dispatch_descriptor.model_layer_index = 0;
                        ctrl.buffers[0].dispatch_signal.value = 1u;
                        d_ctrl1.uploadScalar(ctrl, st.stream);

                        MoEOverlayActivationDeviceEpochGrant gr{};
                        gr.digest = kTestDigest;
                        gr.generation = 1u;
                        gr.placement_epoch = 1u;
                        gr.stage_count = 1u;
                        gr.physical_rows = 1;
                        gr.last_consumed_stage = -1;
                        gr.last_published_stage = -1;
                        gr.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
                        gr.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                        gr.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                        gr.graph_role = MoEOverlayInferenceGraphRole::MainDecode;
                        d_grant1.uploadScalar(gr, st.stream);

                        rocm::launchMappedFollowerMoE(prog1, a1, st.stream, g1);
                        ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

                        const auto row_ret = d_ret1.download(st.stream);
                        for (int i = 0; i < cnt; ++i)
                        {
                            const int orig_slot = h_orig_slots[beg + i];
                            std::memcpy(
                                ref_return.data() + std::size_t(orig_slot) * H,
                                row_ret.data() + std::size_t(i) * H,
                                std::size_t(H) * sizeof(float));
                        }
                    }
                }

                // --- Test Subject: 1-kernel captured ROCmMappedFollowerMoEGrouped ---
                const std::size_t sc_bytes = rocm::MappedFollowerGroupedScratchLayout::totalBytes(M, H, K, F);
                DeviceBuf<std::uint8_t> d_scratch(sc_bytes);
                DeviceBuf<std::int32_t> d_rid(M), d_off(M + 1), d_eid(cap_entries), d_os(cap_entries), d_cs(cap_entries), d_act(1u);
                DeviceBuf<float> d_wt(cap_entries), d_hid(static_cast<std::size_t>(M) * H);
                DeviceBuf<float> d_ret(static_cast<std::size_t>(cap_entries) * H);
                DeviceBuf<float> d_dummy_local(static_cast<std::size_t>(cap_entries) * H);
                DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl(1u);
                DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant(1u);

                d_scratch.zero(st.stream);
                d_rid.upload(h_row_ids, st.stream);
                d_off.upload(h_offsets, st.stream);
                d_eid.upload(h_eids, st.stream);
                d_wt.upload(h_wts, st.stream);
                d_os.upload(h_orig_slots, st.stream);
                d_cs.upload(h_comp_slots, st.stream);
                d_hid.upload(host_hidden, st.stream);
                d_ret.zero(st.stream);

                auto resetCtrlGrant = [&](int lr, int le) {
                    MoEOverlayActivationEpochControl ctrl{};
                    ctrl.channel.magic = kMoEOverlayActivationMagic;
                    ctrl.channel.abi_version = kMoEOverlayActivationABIVersion;
                    ctrl.channel.stage_count = 1u;
                    ctrl.channel.prefill_wire_policy =
                        static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
                    ctrl.admission.last_generation = 1u;
                    ctrl.admission.digest = kTestDigest;
                    ctrl.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
                    ctrl.admission.ready_signal = 1u;
                    ctrl.identity.digest = kTestDigest;
                    ctrl.identity.epoch_generation = 1u;
                    ctrl.identity.placement_epoch_floor = 1u;
                    ctrl.identity.physical_rows_per_request = static_cast<std::uint32_t>(M);
                    ctrl.identity.stage_count = 1u;
                    ctrl.buffers[0].dispatch_descriptor.digest = kTestDigest;
                    ctrl.buffers[0].dispatch_descriptor.timeline = 1u;
                    ctrl.buffers[0].dispatch_descriptor.placement_epoch = 1u;
                    ctrl.buffers[0].dispatch_descriptor.live_rows = static_cast<std::uint64_t>(lr);
                    ctrl.buffers[0].dispatch_descriptor.live_entries = static_cast<std::uint64_t>(le);
                    ctrl.buffers[0].dispatch_descriptor.payload_bytes =
                        moeOverlayDispatchPayloadBytes(
                            static_cast<std::uint64_t>(lr), static_cast<std::uint64_t>(le),
                            static_cast<std::uint32_t>(H));
                    ctrl.buffers[0].dispatch_descriptor.stage_ordinal = 0u;
                    ctrl.buffers[0].dispatch_descriptor.model_layer_index = 0;
                    ctrl.buffers[0].dispatch_signal.value = 1u;
                    d_ctrl.uploadScalar(ctrl, st.stream);

                    MoEOverlayActivationDeviceEpochGrant gr{};
                    gr.digest = kTestDigest;
                    gr.generation = 1u;
                    gr.placement_epoch = 1u;
                    gr.stage_count = 1u;
                    gr.physical_rows = M;
                    gr.last_consumed_stage = -1;
                    gr.last_published_stage = -1;
                    gr.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
                    gr.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                    gr.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                    gr.graph_role = MoEOverlayInferenceGraphRole::MTPGroupedVerifier;
                    d_grant.uploadScalar(gr, st.stream);
                    d_ret.zero(st.stream);
                    ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                };

                rocm::MappedFollowerMoEGroupedArgs ag{};
                ag.barrier_state = reinterpret_cast<std::uint32_t *>(d_scratch.ptr + rocm::MappedFollowerGroupedScratchLayout::kBarrierOffset);
                ag.scratch_header = reinterpret_cast<rocm::MappedFollowerGroupedHeader *>(d_scratch.ptr + rocm::MappedFollowerGroupedScratchLayout::kHeaderOffset);
                ag.scratch_hidden_q8 = d_scratch.ptr + rocm::MappedFollowerGroupedScratchLayout::kHiddenQ8Offset;
                ag.scratch_gate_partials = reinterpret_cast<float *>(d_scratch.ptr + rocm::MappedFollowerGroupedScratchLayout::gatePartialsOffset(M, H));
                ag.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(d_scratch.ptr + rocm::MappedFollowerGroupedScratchLayout::rowFixed32Offset(M, H, K, F));
                ag.dispatch_packet.packet = {
                    .row_ids = d_rid.ptr, .entry_offsets = d_off.ptr, .expert_ids = d_eid.ptr,
                    .route_weights = d_wt.ptr, .original_route_slots = d_os.ptr,
                    .compact_route_slots = d_cs.ptr, .hidden_rows_fp32 = d_hid.ptr,
                    .row_capacity = static_cast<std::size_t>(M),
                    .entry_capacity = static_cast<std::size_t>(cap_entries),
                    .d_model = H, .top_k = K,
                };
                ag.dispatch_packet.placement = pl_binding;
                ag.dispatch_packet.control = d_ctrl.ptr;
                ag.dispatch_packet.grant = d_grant.ptr;
                ag.dispatch_packet.hidden_rows_fp32 = d_hid.ptr;
                ag.dispatch_packet.routing_indices_fp32 = d_wt.ptr;
                ag.dispatch_packet.routing_weights_fp32 = d_wt.ptr;
                ag.dispatch_packet.active_row_count_device = d_act.ptr;
                ag.dispatch_packet.physical_rows = M;
                ag.dispatch_packet.stage_ordinal = 0u;
                ag.dispatch_packet.model_layer_index = 0;
                ag.dispatch_acquire = {.signal = &d_ctrl.ptr->buffers[0].dispatch_signal.value, .value = 1u};
                ag.return_packet.local_canonical_route_contributions_fp32 = d_dummy_local.ptr;
                ag.return_packet.dispatch = ag.dispatch_packet.packet;
                ag.return_packet.returned = {
                    .canonical_route_contributions_fp32 = d_ret.ptr,
                    .route_slot_capacity = static_cast<std::size_t>(cap_entries),
                    .d_model = H,
                };
                ag.return_packet.control = d_ctrl.ptr;
                ag.return_packet.grant = d_grant.ptr;
                ag.return_packet.physical_rows = M;
                ag.return_packet.stage_ordinal = 0u;
                ag.return_packet.model_layer_index = 0;
                ag.return_publication = {.signal = &d_ctrl.ptr->buffers[0].return_signal.value, .value = 1u};
                ag.runtime = fx.runtime_dev.ptr;
                ag.physical_rows = M;
                ag.hidden_columns = H;
                ag.routed_columns = F;
                ag.experts = E;
                ag.top_k = K;
                ag.gate_execution_mask = fx.gate_mask;
                ag.down_execution_mask = fx.down_mask;
                ag.observe_histogram = 0u;

                const std::uint64_t g_grp = ++gen;
                const auto prog = rocm::prepareMappedFollowerMoEGrouped(dev, ag, g_grp);

                // Capture 1-node HIP graph & run replay #1
                resetCtrlGrant(live_rows, live_entries);
                captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
                    rocm::launchMappedFollowerMoEGrouped(prog, ag, st.stream, g_grp);
                });
                const auto run1 = d_ret.download(st.stream);
                EXPECT_EQ(d_ctrl.downloadScalar(st.stream).buffers[0].return_signal.value, 1u);
                EXPECT_EQ(countBitDiffs(run1, ref_return), 0u) << tc.name << " M=" << M;

                // Replay #2: strict byte-identical reset replay equivalence
                resetCtrlGrant(live_rows, live_entries);
                rocm::launchMappedFollowerMoEGrouped(prog, ag, st.stream, g_grp);
                ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                const auto run2 = d_ret.download(st.stream);
                EXPECT_EQ(countBitDiffs(run1, run2), 0u) << "reset replay " << tc.name << " M=" << M;

                // Empty-layer fast path (`live_rows = 0, live_entries = 0`)
                if (M == 8)
                {
                    resetCtrlGrant(0, 0);
                    rocm::launchMappedFollowerMoEGrouped(prog, ag, st.stream, g_grp);
                    ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                    const auto ctrl_after = d_ctrl.downloadScalar(st.stream);
                    EXPECT_EQ(ctrl_after.buffers[0].return_signal.value, 1u);
                    EXPECT_EQ(ctrl_after.buffers[0].return_descriptor.live_entries, 0u);
                    EXPECT_EQ(ctrl_after.buffers[0].return_descriptor.timeline, 1u);
                }
            }
        }
    }

    TEST_F(ROCmTieredOverlayMegakernelReplayTest, MappedFollowerMoE_M1_ExactQ8FixedPoint1RTT_AndSpeculativeLe1Overflow_0ULP)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int E = 12;
        constexpr int K = 4;
        constexpr int H = 256;
        constexpr int F = 64;
        constexpr MoEOverlayActivationDigest kTestDigest{0x2233445566778899ull, 0xaabbccddeeff0011ull};

        struct CodebookPair { const char *name; std::vector<std::string_view> g; std::vector<std::string_view> d; };
        const std::vector<CodebookPair> cases = {
            {"Q4KxQ5K",        {"Q4_K"},                 {"Q5_K"}},
            {"IQ2SxQ2_0",      {"IQ2_S"},                {"Q2_0"}},
            {"Q8_0xQ8_0",      {"Q8_0"},                 {"Q8_0"}},
            {"CompatMixed3x4", {"Q4_K", "Q5_0", "Q6_K"}, {"IQ4_NL"}},
        };

        auto packExactQ8Row = [](const std::vector<float> &fp32) -> std::vector<float> {
            std::vector<float> wire(fp32.size(), 0.0f);
            const int blocks = static_cast<int>(fp32.size()) / 32;
            auto *dst = reinterpret_cast<std::uint8_t *>(wire.data());
            auto *qs = reinterpret_cast<std::int8_t *>(dst);
            auto *sc = reinterpret_cast<float *>(dst + fp32.size());
            for (int b = 0; b < blocks; ++b)
            {
                float am = 0.0f;
                for (int j = 0; j < 32; ++j)
                    am = device_q8_activation_contract::maximumAbsoluteValue(am, fp32[b * 32 + j]);
                const float s = device_q8_activation_contract::scale(am);
                const float inv = device_fp32_contract::reciprocalPositive(s);
                sc[b] = s;
                for (int j = 0; j < 32; ++j)
                    qs[b * 32 + j] = static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(fp32[b * 32 + j], inv));
            }
            return wire;
        };

        auto quantizeFixed32Host = [](float v) -> std::int32_t {
            const float c = std::fmax(-16000.0f, std::fmin(16000.0f, v));
            return static_cast<std::int32_t>(std::nearbyintf(c * 4096.0f));
        };

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[1] = 0u;
        const std::vector<float> host_hidden = makeDeterministicFloats(H, 4242u, 0.5f);
        const std::vector<float> host_hidden_q8 = packExactQ8Row(host_hidden);

        std::uint64_t gen = 30000u;
        for (const auto &tc : cases)
        {
            SCOPED_TRACE(tc.name);
            auto fx = buildRuntimeExpertFixture(
                dev, st.stream, E, K, H, F, /*max_rows=*/1, tc.g, tc.d, local_mask, false,
                static_cast<std::uint32_t>(gen * 17u));

            DeviceBuf<DeviceMoEOverlayEpochTicket> d_pl_ticket(1u);
            DeviceBuf<DeviceMoEOverlayEpochStatus> d_pl_status(1u);
            d_pl_ticket.zero(st.stream);
            d_pl_status.zero(st.stream);
            MoEOverlayRoutePlacementDeviceBinding pl_binding{};
            pl_binding.banks[0] = {
                .route_participants = fx.runtime_dev.ptr->banks[0].overlay_route_participant,
                .epoch = &fx.runtime_dev.ptr->banks[0].epoch,
            };
            pl_binding.banks[1] = {
                .route_participants = fx.runtime_dev.ptr->banks[1].overlay_route_participant,
                .epoch = &fx.runtime_dev.ptr->banks[1].epoch,
            };
            pl_binding.ticket = d_pl_ticket.ptr;
            pl_binding.status = d_pl_status.ptr;
            pl_binding.expert_count = static_cast<std::uint32_t>(E);

            DeviceBuf<std::uint8_t> d_scratch(rocm::MappedFollowerScratchLayout::totalBytes(H, K, F));
            DeviceBuf<std::int32_t> d_rid(1u), d_off(2u), d_eid(K), d_os(K), d_cs(K), d_act(1u), d_wide(1u);
            DeviceBuf<float> d_wt(K), d_hid(H), d_ret(static_cast<std::size_t>(K) * H);
            DeviceBuf<float> d_dummy_local(static_cast<std::size_t>(K) * H);
            DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl(1u);
            DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant(1u);

            constexpr std::uint32_t kStageOrd = 1u;
            const std::uint32_t bank = moeOverlayActivationBufferIndex(kStageOrd);
            const std::uint64_t tl = moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(kStageOrd));

            auto makeArgs = [&](MoEOverlayActivationPrefillWirePolicy wire_pol) {
                rocm::MappedFollowerMoEArgs a{};
                a.barrier_state = reinterpret_cast<std::uint32_t *>(
                    d_scratch.ptr + rocm::MappedFollowerScratchLayout::kBarrierOffset);
                a.scratch_header = reinterpret_cast<rocm::MappedFollowerScratchHeader *>(
                    d_scratch.ptr + rocm::MappedFollowerScratchLayout::kHeaderOffset);
                a.scratch_hidden_q8 = d_scratch.ptr + rocm::MappedFollowerScratchLayout::kHiddenQ8Offset;
                a.scratch_gate_partials = reinterpret_cast<float *>(
                    d_scratch.ptr + rocm::MappedFollowerScratchLayout::gatePartialsOffset(H));
                a.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(
                    d_scratch.ptr + rocm::MappedFollowerScratchLayout::rowFixed32Offset(H, K, F));
                a.dispatch_launch.packet.packet = {
                    .row_ids = d_rid.ptr, .entry_offsets = d_off.ptr, .expert_ids = d_eid.ptr,
                    .route_weights = d_wt.ptr, .original_route_slots = d_os.ptr,
                    .compact_route_slots = d_cs.ptr, .hidden_rows_fp32 = d_hid.ptr,
                    .row_capacity = 1u, .entry_capacity = static_cast<std::size_t>(K),
                    .d_model = H, .top_k = K,
                };
                a.dispatch_launch.packet.placement = pl_binding;
                a.dispatch_launch.packet.control = d_ctrl.ptr;
                a.dispatch_launch.packet.grant = d_grant.ptr;
                a.dispatch_launch.packet.hidden_rows_fp32 = d_hid.ptr;
                a.dispatch_launch.packet.routing_indices_fp32 = d_wt.ptr;
                a.dispatch_launch.packet.routing_weights_fp32 = d_wt.ptr;
                a.dispatch_launch.packet.active_row_count_device = d_act.ptr;
                a.dispatch_launch.packet.physical_rows = 1;
                a.dispatch_launch.packet.stage_ordinal = kStageOrd;
                a.dispatch_launch.packet.model_layer_index = 1;
                a.dispatch_launch.packet.prefill_wire_policy = wire_pol;
                a.dispatch_launch.acquire = {.signal = &d_ctrl.ptr->buffers[bank].dispatch_signal.value, .value = tl};
                a.return_launch.packet.local_canonical_route_contributions_fp32 = d_dummy_local.ptr;
                a.return_launch.packet.dispatch = a.dispatch_launch.packet.packet;
                a.return_launch.packet.returned = {
                    .canonical_route_contributions_fp32 = d_ret.ptr,
                    .route_slot_capacity = static_cast<std::size_t>(K),
                    .d_model = H,
                    .row_wide_flags = d_wide.ptr,
                };
                a.return_launch.packet.control = d_ctrl.ptr;
                a.return_launch.packet.grant = d_grant.ptr;
                a.return_launch.packet.physical_rows = 1;
                a.return_launch.packet.stage_ordinal = kStageOrd;
                a.return_launch.packet.model_layer_index = 1;
                a.return_launch.packet.prefill_wire_policy = wire_pol;
                a.return_launch.publication = {.signal = &d_ctrl.ptr->buffers[bank].return_signal.value, .value = tl};
                a.runtime = fx.runtime_dev.ptr;
                a.hidden_columns = H;
                a.routed_columns = F;
                a.experts = E;
                a.top_k = K;
                a.gate_execution_mask = fx.gate_mask;
                a.down_execution_mask = fx.down_mask;
                a.observe_histogram = 0u;
                return a;
            };

            auto a_fp32 = makeArgs(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
            const std::uint64_t g_fp32 = ++gen;
            const auto prog_fp32 = rocm::prepareMappedFollowerMoE(dev, a_fp32, g_fp32);

            auto a_q8 = makeArgs(MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles);
            const std::uint64_t g_q8 = ++gen;
            const auto prog_q8 = rocm::prepareMappedFollowerMoE(dev, a_q8, g_q8);

            auto stageInputs = [&](int le, const std::vector<int> &eids, const std::vector<float> &wts,
                                   const std::vector<int> &oslots, MoEOverlayActivationPrefillWirePolicy wire_pol,
                                   const std::vector<float> &hid_vec) {
                d_scratch.zero(st.stream);
                d_ret.zero(st.stream);
                d_wide.uploadScalar(-1, st.stream);
                d_rid.uploadScalar(0, st.stream);
                d_off.upload({0, le}, st.stream);
                std::vector<std::int32_t> ev(K, -1), ov(K, -1), cv(K, -1);
                std::vector<float> wv(K, 0.0f);
                for (int i = 0; i < le; ++i)
                {
                    ev[i] = eids[i];
                    wv[i] = wts[i];
                    ov[i] = oslots[i];
                    cv[i] = i;
                }
                d_eid.upload(ev, st.stream);
                d_wt.upload(wv, st.stream);
                d_os.upload(ov, st.stream);
                d_cs.upload(cv, st.stream);
                d_hid.upload(hid_vec, st.stream);

                const std::uint64_t lr = (le > 0) ? 1u : 0u;
                MoEOverlayActivationEpochControl ctrl{};
                ctrl.channel.magic = kMoEOverlayActivationMagic;
                ctrl.channel.abi_version = kMoEOverlayActivationABIVersion;
                ctrl.channel.stage_count = 4u;
                ctrl.channel.prefill_wire_policy = static_cast<std::uint32_t>(wire_pol);
                ctrl.admission.last_generation = 1u;
                ctrl.admission.digest = kTestDigest;
                ctrl.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
                ctrl.admission.ready_signal = 1u;
                ctrl.identity.digest = kTestDigest;
                ctrl.identity.epoch_generation = 1u;
                ctrl.identity.placement_epoch_floor = 1u;
                ctrl.identity.physical_rows_per_request = 1u;
                ctrl.identity.stage_count = 4u;
                ctrl.buffers[bank].dispatch_descriptor.digest = kTestDigest;
                ctrl.buffers[bank].dispatch_descriptor.timeline = tl;
                ctrl.buffers[bank].dispatch_descriptor.placement_epoch = 1u;
                ctrl.buffers[bank].dispatch_descriptor.live_rows = lr;
                ctrl.buffers[bank].dispatch_descriptor.live_entries = static_cast<std::uint64_t>(le);
                ctrl.buffers[bank].dispatch_descriptor.payload_bytes =
                    moeOverlayDispatchPayloadBytes(lr, static_cast<std::uint64_t>(le), static_cast<std::uint32_t>(H));
                ctrl.buffers[bank].dispatch_descriptor.stage_ordinal = kStageOrd;
                ctrl.buffers[bank].dispatch_descriptor.model_layer_index = 1;
                ctrl.buffers[bank].dispatch_signal.value = tl;
                d_ctrl.uploadScalar(ctrl, st.stream);

                MoEOverlayActivationDeviceEpochGrant gr{};
                gr.digest = kTestDigest;
                gr.generation = 1u;
                gr.placement_epoch = 1u;
                gr.stage_count = 4u;
                gr.physical_rows = 1;
                gr.last_consumed_stage = 0;
                gr.last_published_stage = 0;
                gr.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
                gr.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                gr.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                gr.graph_role = MoEOverlayInferenceGraphRole::MainDecode;
                d_grant.uploadScalar(gr, st.stream);
                ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            };

            struct M1Case { const char *tag; int le; std::vector<int> eids; std::vector<float> wts; std::vector<int> oslots; int expect_wide; };
            const std::vector<M1Case> subcases = {
                {"le1_narrow_spec_int16", 1, {2},    {1.0e-4f},          {0},    0},
                {"le1_overflow_wide32",   1, {2},    {2000.0f},          {0},    1},
                {"le2_multi_narrow_i16",  2, {2, 4}, {1.0e-4f, 1.5e-4f}, {0, 2}, 0},
            };

            for (const auto &sc : subcases)
            {
                SCOPED_TRACE(sc.tag);
                // 1. Reference on FP32Canonical wire
                stageInputs(sc.le, sc.eids, sc.wts, sc.oslots,
                            MoEOverlayActivationPrefillWirePolicy::FP32Canonical, host_hidden);
                rocm::launchMappedFollowerMoE(prog_fp32, a_fp32, st.stream, g_fp32);
                ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                const auto ref_fp32 = d_ret.download(st.stream);

                std::vector<std::int32_t> expected_sum(H, 0);
                for (int i = 0; i < sc.le; ++i)
                {
                    const int slot = sc.oslots[i];
                    for (int c = 0; c < H; ++c)
                        expected_sum[c] += quantizeFixed32Host(ref_fp32[std::size_t(slot) * H + c]);
                }
                int expected_wide = 0;
                for (int c = 0; c < H; ++c)
                {
                    if (expected_sum[c] < -32768 || expected_sum[c] > 32767)
                        expected_wide = 1;
                }
                EXPECT_EQ(expected_wide, sc.expect_wide);

                // 2. Candidate on ExactQ8AndFixedPointAllRoles wire inside 1-node captured HIP graph
                stageInputs(sc.le, sc.eids, sc.wts, sc.oslots,
                            MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles, host_hidden_q8);
                captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
                    rocm::launchMappedFollowerMoE(prog_q8, a_q8, st.stream, g_q8);
                });
                const auto ctrl_after = d_ctrl.downloadScalar(st.stream);
                EXPECT_EQ(ctrl_after.buffers[bank].return_signal.value, tl);
                EXPECT_EQ(d_wide.downloadScalar(st.stream), expected_wide);
                const auto cand_raw = d_ret.download(st.stream);
                const int out_slot = sc.oslots[0];
                const auto *slot_bytes = reinterpret_cast<const std::uint8_t *>(cand_raw.data() + std::size_t(out_slot) * H);
                if (expected_wide == 0)
                {
                    const auto *got16 = reinterpret_cast<const std::int16_t *>(slot_bytes);
                    for (int c = 0; c < H; ++c)
                        ASSERT_EQ(static_cast<std::int32_t>(got16[c]), expected_sum[c]) << "col=" << c;
                }
                else
                {
                    const auto *got32 = reinterpret_cast<const std::int32_t *>(slot_bytes);
                    for (int c = 0; c < H; ++c)
                        ASSERT_EQ(got32[c], expected_sum[c]) << "col=" << c;
                }

                // 3. Reset replay byte-identical equivalence
                stageInputs(sc.le, sc.eids, sc.wts, sc.oslots,
                            MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles, host_hidden_q8);
                rocm::launchMappedFollowerMoE(prog_q8, a_q8, st.stream, g_q8);
                ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                EXPECT_EQ(d_wide.downloadScalar(st.stream), expected_wide);
                const auto cand_raw2 = d_ret.download(st.stream);
                EXPECT_EQ(std::memcmp(cand_raw.data(), cand_raw2.data(), cand_raw.size() * sizeof(float)), 0);
            }

            // 4. Empty-layer fast path (`le = 0`) on ExactQ8AndFixedPointAllRoles
            stageInputs(0, {}, {}, {},
                        MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles, host_hidden_q8);
            rocm::launchMappedFollowerMoE(prog_q8, a_q8, st.stream, g_q8);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            const auto ctrl_empty = d_ctrl.downloadScalar(st.stream);
            EXPECT_EQ(ctrl_empty.buffers[bank].return_signal.value, tl);
            EXPECT_EQ(ctrl_empty.buffers[bank].return_descriptor.live_entries, 0u);
            EXPECT_EQ(ctrl_empty.buffers[bank].return_descriptor.payload_bytes, 0u);
        }
    }

    // =========================================================================
    // 2. Deliverable 2C: ROCmMappedGroupedVerifierHCFFN (M=1..16 vs M=1 0-ULP)
    // =========================================================================
    TEST_F(ROCmTieredOverlayMegakernelReplayTest, MappedGroupedVerifierHCFFN_BitExactVsM1_AndInlineCPUTicket)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int H = 256;
        constexpr int R = 64;
        constexpr int E = 16;
        constexpr int K = 4;
        constexpr int Fr = 64;
        constexpr int Fs = 64;

        struct GVCase
        {
            const char *name;
            std::vector<std::string_view> g;
            std::vector<std::string_view> d;
            std::string_view sh;
            bool intermediate_shard;
            rocm::MappedGroupedRouterWeightType rwt;
            bool expect_compat;
        };
        const std::vector<GVCase> cases = {
            {"Q8_0_InterShard_FP16",     {"Q8_0"},                 {"Q8_0"},   "Q8_0", true,  rocm::MappedGroupedRouterWeightType::FP16, false},
            {"Q4KxQ5K_InterShard_FP16",  {"Q4_K"},                 {"Q5_K"},   "Q8_0", true,  rocm::MappedGroupedRouterWeightType::FP16, false},
            {"Q6KxQ8_Complete_FP32",     {"Q6_K"},                 {"Q8_0"},   "Q8_0", false, rocm::MappedGroupedRouterWeightType::FP32, false},
            {"IQ4NL_InterShard_BF16",    {"IQ4_NL"},               {"IQ4_NL"}, "Q8_0", true,  rocm::MappedGroupedRouterWeightType::BF16, false},
            {"IQ3XXSxIQ4NL_InterShard",  {"IQ3_XXS"},              {"IQ4_NL"}, "Q8_0", true,  rocm::MappedGroupedRouterWeightType::FP16, false},
            {"IQ2SxQ2_0_InterShard",     {"IQ2_S"},                {"Q2_0"},   "Q8_0", true,  rocm::MappedGroupedRouterWeightType::FP16, false},
            {"IQ1S_Complete",            {"IQ1_S"},                {"IQ1_S"},  "Q8_0", false, rocm::MappedGroupedRouterWeightType::FP16, false},
            {"Compat3x4_InterShard",     {"Q4_K", "Q5_0", "Q6_K"}, {"IQ4_NL"}, "Q8_0", true,  rocm::MappedGroupedRouterWeightType::FP16, true},
        };

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[2] = 0u;
        local_mask[9] = 0u;

        std::uint64_t gen = 500u;
        for (const auto &tc : cases)
        {
            SCOPED_TRACE(tc.name);
            constexpr int M_cap = 8;
            constexpr int M_live = 5;

            auto fx = buildRuntimeExpertFixture(
                dev, st.stream, E, K, H, Fr, M_cap, tc.g, tc.d, local_mask, tc.intermediate_shard,
                static_cast<std::uint32_t>(gen * 17u));
            auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, static_cast<std::uint32_t>(gen * 19u + 1u), dev, "hcdn");
            auto hc_up = prepareMatrix("Q8_0", 4 * H, R, static_cast<std::uint32_t>(gen * 19u + 2u), dev, "hcup");
            auto sh_g = prepareMatrix(tc.sh, Fs, H, static_cast<std::uint32_t>(gen * 19u + 3u), dev, "shg");
            auto sh_u = prepareMatrix(tc.sh, Fs, H, static_cast<std::uint32_t>(gen * 19u + 4u), dev, "shu");
            auto sh_d = prepareMatrix(tc.sh, H, Fs, static_cast<std::uint32_t>(gen * 19u + 5u), dev, "shd");

            const auto h_res = makeDeterministicFloats(std::size_t(M_cap) * 4u * H, 2001u, 0.5f);
            const auto h_blk = makeDeterministicFloats(std::size_t(M_cap) * H, 2002u, 0.4f);
            const auto h_gates = makeDeterministicFloats(std::size_t(M_cap) * 4u, 2003u, 0.3f);
            const auto h_gain = makeDeterministicFloats(4u * H, 2004u, 1.0f);
            const auto h_inj_w = makeDeterministicFloats(4u * 4u * H, 2005u, 0.1f);
            const auto h_rw_f32 = makeDeterministicFloats(std::size_t(E) * H, 2006u, 0.25f);
            const auto h_rw_f16 = floatToFp16Bits(h_rw_f32);
            const auto h_rw_bf16 = floatToBf16Bits(h_rw_f32);

            DeviceBuf<float> d_gain(4u * H), d_inj_w(4u * 4u * H), d_rw_f32(std::size_t(E) * H);
            DeviceBuf<std::uint16_t> d_rw_f16(std::size_t(E) * H), d_rw_bf16(std::size_t(E) * H);
            d_gain.upload(h_gain, st.stream);
            d_inj_w.upload(h_inj_w, st.stream);
            d_rw_f32.upload(h_rw_f32, st.stream);
            d_rw_f16.upload(h_rw_f16, st.stream);
            d_rw_bf16.upload(h_rw_bf16, st.stream);

            const void *rw_ptr = (tc.rwt == rocm::MappedGroupedRouterWeightType::FP16)
                ? static_cast<const void *>(d_rw_f16.ptr)
                : ((tc.rwt == rocm::MappedGroupedRouterWeightType::FP32)
                       ? static_cast<const void *>(d_rw_f32.ptr)
                       : static_cast<const void *>(d_rw_bf16.ptr));

            rocm::ResidentMoEFFNExecutionMasks exec{};
            exec.routed_gate = fx.gate_mask;
            exec.routed_down = fx.down_mask;
            exec.shared_gate = nativeQuantisedCodebookMaskBit(sh_g.desc.codebook_id);
            exec.shared_down = nativeQuantisedCodebookMaskBit(sh_d.desc.codebook_id);

            auto fillCommonArgs = [&](rocm::MappedGroupedVerifierHCFFNArgs &a, int cap) {
                a.row_capacity = cap;
                a.hc.hidden = H;
                a.hc.low_rank = R;
                a.hc.hc_eps = 1e-6f;
                a.hc.has_previous_write = true;
                a.hc.norm_gain = d_gain.ptr;
                a.hc.injection.encoding = rocm::grouped_verifier::WeightEncoding::FP32;
                a.hc.injection.floating_weights = d_inj_w.ptr;
                a.hc.injection.n = 4;
                a.hc.injection.k = 4 * H;
                a.hc.injection.k_partitions = 1;
                a.hc.hc_down.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
                a.hc.hc_down.quantised = hc_dn.desc;
                a.hc.hc_down.n = R;
                a.hc.hc_down.k = 4 * H;
                a.hc.hc_down.k_partitions = MoEProjectionNumericalContract::orderedKPartitionsForWidth(4 * H);
                a.hc.hc_up.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
                a.hc.hc_up.quantised = hc_up.desc;
                a.hc.hc_up.n = 4 * H;
                a.hc.hc_up.k = R;
                a.hc.hc_up.k_partitions = 1;
                a.runtime = reinterpret_cast<DeviceMoELayerRuntime *>(fx.runtime_dev.ptr);
                a.original = fx.original_shard;
                a.intermediate_shard_runtime = tc.intermediate_shard;
                a.route_partials_unweighted = tc.intermediate_shard;
                a.router_weights = rw_ptr;
                a.router_weight_type = tc.rwt;
                a.experts = E;
                a.top_k = K;
                a.normalize_router_weights = true;
                a.observe_histogram = false;
                a.routed_columns = Fr;
                a.shared_columns = Fs;
                a.shared_gate = sh_g.desc;
                a.shared_up = sh_u.desc;
                a.shared_down = sh_d.desc;
                a.execution = exec;
            };

            // --- Serial M=1 Oracle for rows 0..M_live-1 ---
            std::vector<float> ref_mixed(std::size_t(M_cap) * H, 0.0f);
            std::vector<float> ref_inj(std::size_t(M_cap) * 4u, 0.0f);
            std::vector<float> ref_ri(std::size_t(M_cap) * K, -1.0f);
            std::vector<float> ref_rw(std::size_t(M_cap) * K, 0.0f);
            std::vector<float> ref_rc(std::size_t(M_cap) * K * H, 0.0f);
            std::vector<float> ref_sh(std::size_t(M_cap) * H, 0.0f);
            {
                const std::size_t sb1 = rocm::mappedGroupedVerifierHCFFNScratchBytes(1, H, R, E, K, Fr, Fs);
                DeviceBuf<std::uint8_t> d_sc1(sb1);
                DeviceBuf<float> d_res1(4u * H), d_blk1(H), d_gt1(4u), d_tr1(4u * H), d_nm1(4u * H);
                DeviceBuf<float> d_ij1(4u), d_rd1(R), d_ac1(R), d_rl1(4u * H), d_mx1(H);
                DeviceBuf<float> d_ri1(K), d_rw1(K), d_rc1(std::size_t(K) * H), d_sh1(H);

                rocm::MappedGroupedVerifierHCFFNArgs a1{};
                fillCommonArgs(a1, 1);
                a1.scratch = d_sc1.ptr; a1.scratch_bytes = sb1;
                a1.hc.prev_write_residual = d_res1.ptr; a1.hc.prev_write_block = d_blk1.ptr;
                a1.hc.prev_write_gates = d_gt1.ptr; a1.hc.trunk_out = d_tr1.ptr;
                a1.hc.normalized_out = d_nm1.ptr; a1.hc.injection_out = d_ij1.ptr;
                a1.hc.raw_down_out = d_rd1.ptr; a1.hc.activated_down_out = d_ac1.ptr;
                a1.hc.read_logits_out = d_rl1.ptr; a1.hc.mixed_out = d_mx1.ptr;
                a1.router_indices = d_ri1.ptr; a1.router_weights_output = d_rw1.ptr;
                a1.route_contributions = d_rc1.ptr; a1.shared_output = d_sh1.ptr;

                const std::uint64_t g1 = ++gen;
                const auto prog1 = rocm::prepareMappedGroupedVerifierHCFFN(dev, a1, g1);
                EXPECT_EQ(prog1.is_compat, tc.expect_compat);

                for (int r = 0; r < M_live; ++r)
                {
                    d_sc1.zero(st.stream);
                    d_res1.upload(std::vector<float>(h_res.begin() + std::size_t(r) * 4u * H,
                                                     h_res.begin() + std::size_t(r + 1) * 4u * H), st.stream);
                    d_blk1.upload(std::vector<float>(h_blk.begin() + std::size_t(r) * H,
                                                     h_blk.begin() + std::size_t(r + 1) * H), st.stream);
                    d_gt1.upload(std::vector<float>(h_gates.begin() + std::size_t(r) * 4u,
                                                    h_gates.begin() + std::size_t(r + 1) * 4u), st.stream);
                    rocm::launchMappedGroupedVerifierHCFFN(prog1, a1, st.stream, g1);
                    ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

                    const auto mx = d_mx1.download(st.stream);
                    const auto ij = d_ij1.download(st.stream);
                    const auto ri = d_ri1.download(st.stream);
                    const auto rw = d_rw1.download(st.stream);
                    const auto rc = d_rc1.download(st.stream);
                    const auto sh = d_sh1.download(st.stream);
                    std::copy(mx.begin(), mx.end(), ref_mixed.begin() + std::size_t(r) * H);
                    std::copy(ij.begin(), ij.end(), ref_inj.begin() + std::size_t(r) * 4u);
                    std::copy(ri.begin(), ri.end(), ref_ri.begin() + std::size_t(r) * K);
                    std::copy(rw.begin(), rw.end(), ref_rw.begin() + std::size_t(r) * K);
                    std::copy(rc.begin(), rc.end(), ref_rc.begin() + std::size_t(r) * K * H);
                    std::copy(sh.begin(), sh.end(), ref_sh.begin() + std::size_t(r) * H);
                }
            }

            // --- Test Subject: 1-kernel captured M=8 (live=5) + inline zero-node CPU ticket ---
            const std::size_t sb = rocm::mappedGroupedVerifierHCFFNScratchBytes(M_cap, H, R, E, K, Fr, Fs);
            DeviceBuf<std::uint8_t> d_sc(sb);
            DeviceBuf<std::int32_t> d_live(1u);
            DeviceBuf<float> d_res(std::size_t(M_cap) * 4u * H), d_blk(std::size_t(M_cap) * H), d_gt(std::size_t(M_cap) * 4u);
            DeviceBuf<float> d_tr(std::size_t(M_cap) * 4u * H), d_nm(std::size_t(M_cap) * 4u * H);
            DeviceBuf<float> d_ij(std::size_t(M_cap) * 4u), d_rd(std::size_t(M_cap) * R), d_ac(std::size_t(M_cap) * R);
            DeviceBuf<float> d_rl(std::size_t(M_cap) * 4u * H), d_mx(std::size_t(M_cap) * H);
            DeviceBuf<float> d_ri(std::size_t(M_cap) * K), d_rw(std::size_t(M_cap) * K);
            DeviceBuf<float> d_rc(std::size_t(M_cap) * K * H), d_sh(std::size_t(M_cap) * H);

            // Inline CPU dispatch ticket device buffers
            DeviceBuf<std::int32_t> d_tk_rows(1u);
            DeviceBuf<std::uint64_t> d_tk_ep_src(1u), d_tk_ep_dst(1u), d_tk_sig(1u);
            DeviceBuf<float> d_tk_ri(std::size_t(M_cap) * K), d_tk_rw(std::size_t(M_cap) * K), d_tk_hid(std::size_t(M_cap) * H);
            d_tk_ep_src.uploadScalar(42u, st.stream);

            d_res.upload(h_res, st.stream);
            d_blk.upload(h_blk, st.stream);
            d_gt.upload(h_gates, st.stream);
            d_live.uploadScalar(M_live, st.stream);

            rocm::MappedGroupedVerifierHCFFNArgs ag{};
            fillCommonArgs(ag, M_cap);
            ag.scratch = d_sc.ptr; ag.scratch_bytes = sb;
            ag.live_rows = d_live.ptr;
            ag.hc.prev_write_residual = d_res.ptr; ag.hc.prev_write_block = d_blk.ptr;
            ag.hc.prev_write_gates = d_gt.ptr; ag.hc.trunk_out = d_tr.ptr;
            ag.hc.normalized_out = d_nm.ptr; ag.hc.injection_out = d_ij.ptr;
            ag.hc.raw_down_out = d_rd.ptr; ag.hc.activated_down_out = d_ac.ptr;
            ag.hc.read_logits_out = d_rl.ptr; ag.hc.mixed_out = d_mx.ptr;
            ag.router_indices = d_ri.ptr; ag.router_weights_output = d_rw.ptr;
            ag.route_contributions = d_rc.ptr; ag.shared_output = d_sh.ptr;
            ag.ticket_publish = rocm::mapped_overlay_device::MappedTicketPublishDeviceArgs{
                .logical_row_count_dst = d_tk_rows.ptr,
                .logical_row_count_src = d_live.ptr,
                .residency_epoch_dst = d_tk_ep_dst.ptr,
                .residency_epoch_src = d_tk_ep_src.ptr,
                .routing_indices_dst = d_tk_ri.ptr,
                .routing_indices_src = d_ri.ptr,
                .routing_weights_dst = d_tk_rw.ptr,
                .routing_weights_src = d_rw.ptr,
                .hidden_rows_dst = d_tk_hid.ptr,
                .hidden_rows_src = d_mx.ptr,
                .publication_signal_dst = d_tk_sig.ptr,
                .bucket_rows = M_cap,
                .top_k = K,
                .d_model = H,
            };

            const std::uint64_t gg = ++gen;
            const auto prog = rocm::prepareMappedGroupedVerifierHCFFN(dev, ag, gg);
            EXPECT_EQ(prog.is_compat, tc.expect_compat);

            d_sc.zero(st.stream);
            d_tk_sig.zero(st.stream);
            d_rc.zero(st.stream);
            d_sh.zero(st.stream);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

            captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
                rocm::launchMappedGroupedVerifierHCFFN(prog, ag, st.stream, gg);
            });

            const auto got_mx = d_mx.download(st.stream);
            const auto got_ij = d_ij.download(st.stream);
            const auto got_ri = d_ri.download(st.stream);
            const auto got_rw = d_rw.download(st.stream);
            const auto got_rc = d_rc.download(st.stream);
            const auto got_sh = d_sh.download(st.stream);

            // Strict 0-ULP on active rows 0..M_live-1 AND exact tail sentinels on M_live..M_cap-1
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(got_mx.begin(), got_mx.begin() + std::size_t(M_live) * H),
                std::vector<float>(ref_mixed.begin(), ref_mixed.begin() + std::size_t(M_live) * H)), 0u);
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(got_ij.begin(), got_ij.begin() + std::size_t(M_live) * 4u),
                std::vector<float>(ref_inj.begin(), ref_inj.begin() + std::size_t(M_live) * 4u)), 0u);
            EXPECT_EQ(countBitDiffs(got_ri, ref_ri), 0u);
            EXPECT_EQ(countBitDiffs(got_rw, ref_rw), 0u);
            EXPECT_EQ(countBitDiffs(got_rc, ref_rc), 0u);
            EXPECT_EQ(countBitDiffs(got_sh, ref_sh), 0u);

            // Inline zero-node CPU ticket verification
            EXPECT_EQ(d_tk_rows.downloadScalar(st.stream), M_live);
            EXPECT_EQ(d_tk_ep_dst.downloadScalar(st.stream), 42u);
            EXPECT_EQ(d_tk_sig.downloadScalar(st.stream), 1u);
            const auto tk_ri = d_tk_ri.download(st.stream);
            const auto tk_rw = d_tk_rw.download(st.stream);
            const auto tk_hid = d_tk_hid.download(st.stream);
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(tk_ri.begin(), tk_ri.begin() + std::size_t(M_live) * K),
                std::vector<float>(ref_ri.begin(), ref_ri.begin() + std::size_t(M_live) * K)), 0u);
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(tk_rw.begin(), tk_rw.begin() + std::size_t(M_live) * K),
                std::vector<float>(ref_rw.begin(), ref_rw.begin() + std::size_t(M_live) * K)), 0u);
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(tk_hid.begin(), tk_hid.begin() + std::size_t(M_live) * H),
                std::vector<float>(ref_mixed.begin(), ref_mixed.begin() + std::size_t(M_live) * H)), 0u);

            // Empty live batch (`live_rows = 0`): zero outputs + CPU ticket still wakes with 0 rows!
            d_live.uploadScalar(0, st.stream);
            d_tk_sig.zero(st.stream);
            rocm::launchMappedGroupedVerifierHCFFN(prog, ag, st.stream, gg);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            EXPECT_EQ(d_tk_rows.downloadScalar(st.stream), 0);
            EXPECT_EQ(d_tk_sig.downloadScalar(st.stream), 1u);
            const auto empty_rc = d_rc.download(st.stream);
            const auto empty_sh = d_sh.download(st.stream);
            EXPECT_EQ(countBitDiffs(empty_rc, std::vector<float>(empty_rc.size(), 0.0f)), 0u);
            EXPECT_EQ(countBitDiffs(empty_sh, std::vector<float>(empty_sh.size(), 0.0f)), 0u);
        }
    }

    // =========================================================================
    // 3. Deliverable 2A+2B: ROCmMappedPrefillHCFFN + ReturnFoldGate + PeerPublish
    // =========================================================================
    TEST_F(ROCmTieredOverlayMegakernelReplayTest, MappedOverlayReturnFoldGate_And_PeerPublish_1NodeCaptured_0ULP)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr std::uint32_t M = 16u;
        constexpr std::uint32_t K = 10u;
        constexpr std::uint32_t H = 256u;
        constexpr std::uint32_t total_slots = M * K;

        // Synthesize canonical route contributions split across:
        //   - Root (participant 0): slots where slot % 3 == 0
        //   - Peer (participant 1): slots where slot % 3 == 1 (published via 1-kernel PeerPublish!)
        //   - CPU ticket (external participant -1): slots where slot % 3 == 2 (consumed inline!)
        const auto h_root_raw = makeDeterministicFloats(std::size_t(total_slots) * H, 4001u, 0.6f);
        const auto h_peer_raw = makeDeterministicFloats(std::size_t(total_slots) * H, 4002u, 0.6f);
        const auto h_cpu_raw = makeDeterministicFloats(std::size_t(total_slots) * H, 4003u, 0.6f);
        const auto h_gate_in = makeDeterministicFloats(std::size_t(M) * H, 4004u, 0.4f);
        const auto h_gate_w = makeDeterministicFloats(H, 4005u, 0.2f);
        const auto h_sh_in = makeDeterministicFloats(std::size_t(M) * H, 4006u, 0.5f);

        std::vector<std::int32_t> h_part_ids(total_slots, 0);
        std::vector<float> h_root_bank(std::size_t(total_slots) * H, 0.0f);
        std::vector<float> h_peer_bank(std::size_t(total_slots) * H, 0.0f);
        std::vector<std::int32_t> h_tk_orig_slots;
        std::vector<std::int32_t> h_tk_comp_slots;
        std::vector<float> h_tk_rows;
        for (std::uint32_t s = 0u; s < total_slots; ++s)
        {
            const std::uint32_t mod = s % 3u;
            if (mod == 0u)
            {
                h_part_ids[s] = 0;
                std::copy_n(h_root_raw.begin() + std::size_t(s) * H, H, h_root_bank.begin() + std::size_t(s) * H);
            }
            else if (mod == 1u)
            {
                h_part_ids[s] = 1;
                std::copy_n(h_peer_raw.begin() + std::size_t(s) * H, H, h_peer_bank.begin() + std::size_t(s) * H);
            }
            else
            {
                h_part_ids[s] = -1;
                const std::int32_t c_idx = static_cast<std::int32_t>(h_tk_orig_slots.size());
                h_tk_orig_slots.push_back(static_cast<std::int32_t>(s));
                h_tk_comp_slots.push_back(c_idx);
                h_tk_rows.insert(h_tk_rows.end(),
                                 h_cpu_raw.begin() + std::size_t(s) * H,
                                 h_cpu_raw.begin() + std::size_t(s + 1u) * H);
            }
        }

        // Golden CPU FP32 reference matching exact ascending 0..K-1 device_fp32_contract::add + SharedExpertGate
        std::vector<float> ref_routed(std::size_t(M) * H, 0.0f);
        std::vector<float> ref_shared(std::size_t(M) * H, 0.0f);
        std::vector<float> ref_combined(std::size_t(M) * H, 0.0f);
        for (std::uint32_t r = 0u; r < M; ++r)
        {
            for (std::uint32_t c = 0u; c < H; ++c)
            {
                float acc = 0.0f;
                for (std::uint32_t k = 0u; k < K; ++k)
                {
                    const std::uint32_t s = r * K + k;
                    const float contrib = (s % 3u == 0u) ? h_root_raw[std::size_t(s) * H + c]
                                        : ((s % 3u == 1u) ? h_peer_raw[std::size_t(s) * H + c]
                                                          : h_cpu_raw[std::size_t(s) * H + c]);
                    acc = device_fp32_contract::add(acc, contrib);
                }
                ref_routed[std::size_t(r) * H + c] = acc;
            }
            // Exact 256-lane SharedExpertGate dot (since H == 256, 1 element per lane, tree reduce)
            std::vector<float> tree(256u, 0.0f);
            for (std::uint32_t c = 0u; c < H; ++c)
                tree[c] = h_gate_in[std::size_t(r) * H + c] * h_gate_w[c];
            for (std::uint32_t stride = 128u; stride > 0u; stride >>= 1u)
                for (std::uint32_t i = 0u; i < stride; ++i)
                    tree[i] += tree[i + stride];
            const float gate = 1.0f / (1.0f + std::exp(-tree[0]));
            for (std::uint32_t c = 0u; c < H; ++c)
            {
                const float gsh = device_fp32_contract::multiply(h_sh_in[std::size_t(r) * H + c], gate);
                ref_shared[std::size_t(r) * H + c] = gsh;
                ref_combined[std::size_t(r) * H + c] = device_fp32_contract::add(ref_routed[std::size_t(r) * H + c], gsh);
            }
        }

        // Device allocations for PeerPublish + ReturnFoldGate
        DeviceBuf<std::int32_t> d_part_ids(total_slots);
        DeviceBuf<float> d_root_bank(std::size_t(total_slots) * H), d_peer_bank(std::size_t(total_slots) * H);
        DeviceBuf<float> d_peer_wire(std::size_t(total_slots) * H), d_peer_staged(std::size_t(total_slots) * H);
        DeviceBuf<std::uint64_t> d_peer_epochs(total_slots);
        DeviceBuf<MoENodeLocalRouteLaneControl> d_peer_ctrl(1u);
        DeviceBuf<MoENodeLocalRoutePeerDeviceBinding> d_peers_arr(1u);
        DeviceBuf<std::int32_t> d_val_status(1u);
        DeviceBuf<std::uint32_t> d_peer_bar(rfg::kBarrierStateBytes / sizeof(std::uint32_t));
        DeviceBuf<std::uint32_t> d_root_bar(rfg::kBarrierStateBytes / sizeof(std::uint32_t));
        DeviceBuf<MoEOverlayCanonicalRouteTicketControl> d_tk_ctrl(1u);
        DeviceBuf<std::int32_t> d_tk_orig(total_slots), d_tk_comp(total_slots);
        DeviceBuf<float> d_tk_rows(std::size_t(total_slots) * H);
        DeviceBuf<float> d_routed_out(std::size_t(M) * H), d_gate_in(std::size_t(M) * H), d_gate_w(H);
        DeviceBuf<float> d_sh_out(std::size_t(M) * H), d_comb_out(std::size_t(M) * H);

        d_part_ids.upload(h_part_ids, st.stream);
        d_root_bank.upload(h_root_bank, st.stream);
        d_peer_bank.upload(h_peer_bank, st.stream);
        d_peer_wire.zero(st.stream);
        d_peer_staged.zero(st.stream);
        d_peer_epochs.zero(st.stream);
        d_peer_bar.zero(st.stream);
        d_root_bar.zero(st.stream);
        d_val_status.zero(st.stream);
        d_gate_in.upload(h_gate_in, st.stream);
        d_gate_w.upload(h_gate_w, st.stream);
        d_sh_out.upload(h_sh_in, st.stream);

        MoENodeLocalRouteLaneControl pctrl{};
        pctrl.producer_participant = 1;
        pctrl.root_participant = 0;
        pctrl.route_capacity = total_slots;
        pctrl.d_model = H;
        d_peer_ctrl.uploadScalar(pctrl, st.stream);

        MoENodeLocalRoutePeerDeviceBinding pbind{
            .control = d_peer_ctrl.ptr,
            .slot_epochs = d_peer_epochs.ptr,
            .route_payload = d_peer_staged.ptr,
            .mapped_route_payload = d_peer_wire.ptr,
            .producer_participant = 1,
            .route_capacity = total_slots,
            .d_model = H,
        };
        d_peers_arr.uploadScalar(pbind, st.stream);

        // Publish CPU ticket control (sequence 1 pending)
        std::vector<std::int32_t> pad_orig(total_slots, 0), pad_comp(total_slots, 0);
        std::copy(h_tk_orig_slots.begin(), h_tk_orig_slots.end(), pad_orig.begin());
        std::copy(h_tk_comp_slots.begin(), h_tk_comp_slots.end(), pad_comp.begin());
        std::vector<float> pad_rows(std::size_t(total_slots) * H, 0.0f);
        std::copy(h_tk_rows.begin(), h_tk_rows.end(), pad_rows.begin());
        d_tk_orig.upload(pad_orig, st.stream);
        d_tk_comp.upload(pad_comp, st.stream);
        d_tk_rows.upload(pad_rows, st.stream);

        MoEOverlayCanonicalRouteTicketControl tctrl{};
        tctrl.workspace_generation = 777u;
        tctrl.published_sequence = 1u;
        tctrl.consumed_sequence = 0u;
        tctrl.live_entry_count = h_tk_orig_slots.size();
        tctrl.residency_epoch = 1u;
        tctrl.layer_idx = 0;
        tctrl.route_capacity = static_cast<std::int32_t>(total_slots);
        tctrl.d_model = static_cast<std::int32_t>(H);
        tctrl.publication_status = static_cast<std::int32_t>(MoEOverlayCanonicalRouteTicketStatus::Success);
        d_tk_ctrl.uploadScalar(tctrl, st.stream);
        ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

        // 1. Capture & launch 1-kernel NonRootParticipant PeerPublish
        MoENodeLocalRoutePeerDeviceBinding pub_lane = pbind;
        pub_lane.route_payload = d_peer_wire.ptr;
        MoENodeLocalRoutePublishLaunch pub_launch{
            .lane = pub_lane,
            .canonical_route_contributions = d_peer_bank.ptr,
            .domain_assignment = {.participant_ids = d_part_ids.ptr, .capacity = total_slots},
            .live_route_slots = total_slots,
            .ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        const auto pub_adm = rfg::prepareROCmMappedOverlayPeerPublish(dev, pub_launch, d_peer_bar.ptr, 9001u);
        captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
            rfg::launchROCmMappedOverlayPeerPublish(pub_adm, st.stream, 9001u);
        });
        EXPECT_EQ(d_peer_ctrl.downloadScalar(st.stream).produced_epoch, 1u);

        // 2. Capture & launch 1-kernel RootOwner ReturnFoldGate (CPU ticket + Peer + Fold + SharedGate!)
        rfg::MappedOverlayReturnFoldGateInvocation rfg_inv{};
        rfg_inv.physical_rows = M;
        rfg_inv.top_k = K;
        rfg_inv.d_model = H;
        rfg_inv.canonical_ticket_count = 1u;
        rfg_inv.canonical_tickets[0] = MoEOverlayCanonicalRouteTicketConsumeLaunch{
            .control = d_tk_ctrl.ptr,
            .original_route_slots = d_tk_orig.ptr,
            .compact_route_slots = d_tk_comp.ptr,
            .compact_preweighted_contributions_fp32 = d_tk_rows.ptr,
            .canonical_route_contributions_fp32 = d_root_bank.ptr,
            .route_capacity = total_slots,
            .d_model = static_cast<std::int32_t>(H),
            .payload = MoEOverlayCanonicalRouteTicketPayload::CanonicalRows,
            .output_fixed_point_int32_bits = 0u,
        };
        rfg_inv.peers = d_peers_arr.ptr;
        rfg_inv.peer_count = 1u;
        rfg_inv.domain_assignment = {.participant_ids = d_part_ids.ptr, .capacity = total_slots};
        rfg_inv.external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank;
        rfg_inv.root_participant = 0;
        rfg_inv.ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        rfg_inv.payload_precision = MoENodeLocalRoutePayloadPrecision::FP32;
        rfg_inv.validation_status = d_val_status.ptr;
        rfg_inv.canonical_route_contributions = d_root_bank.ptr;
        rfg_inv.routed_output = d_routed_out.ptr;
        rfg_inv.fuse_shared_expert_gate = true;
        rfg_inv.shared_gate_input = d_gate_in.ptr;
        rfg_inv.shared_gate_weights = d_gate_w.ptr;
        rfg_inv.shared_output = d_sh_out.ptr;
        rfg_inv.combined_output = d_comb_out.ptr;
        rfg_inv.barrier_state = d_root_bar.ptr;

        const auto rfg_adm = rfg::prepareROCmMappedOverlayReturnFoldGate(dev, rfg_inv, 9002u);
        captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
            rfg::launchROCmMappedOverlayReturnFoldGate(rfg_adm, st.stream, 9002u);
        });

        EXPECT_EQ(d_tk_ctrl.downloadScalar(st.stream).consumed_sequence, 1u);
        EXPECT_EQ(d_peer_ctrl.downloadScalar(st.stream).consumed_epoch, 1u);
        const auto got_routed = d_routed_out.download(st.stream);
        const auto got_sh = d_sh_out.download(st.stream);
        const auto got_comb = d_comb_out.download(st.stream);
        EXPECT_EQ(countBitDiffs(got_routed, ref_routed), 0u);

        // Compare fused SharedExpertGate outputs at strict 0-ULP against the standalone
        // production GPU hipMoE_shared_expert_gate_add kernel + verify CPU FP32 agreement.
        DeviceBuf<float> d_ref_routed(std::size_t(M) * H);
        DeviceBuf<float> d_ref_sh(std::size_t(M) * H);
        DeviceBuf<float> d_ref_comb(std::size_t(M) * H);
        d_ref_routed.upload(ref_routed, st.stream);
        d_ref_sh.upload(h_sh_in, st.stream);
        d_ref_comb.zero(st.stream);
        ASSERT_TRUE(hipMoE_shared_expert_gate_add(
            d_gate_in.ptr, d_gate_w.ptr, d_ref_sh.ptr, d_ref_routed.ptr, d_ref_comb.ptr,
            static_cast<int>(M), static_cast<int>(H), kDev, st.stream));
        ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
        EXPECT_EQ(countBitDiffs(got_sh, d_ref_sh.download(st.stream)), 0u);
        EXPECT_EQ(countBitDiffs(got_comb, d_ref_comb.download(st.stream)), 0u);
        EXPECT_GT(cosineSim(got_sh, ref_shared), 0.999999);
        EXPECT_GT(cosineSim(got_comb, ref_combined), 0.999999);
    }

    TEST_F(ROCmTieredOverlayMegakernelReplayTest, MappedRetainedPrefillHCFFN_1NodeCaptured_WithInlineCPUTicket)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int M = 8;
        constexpr int H = 256;
        constexpr int R = 64;
        constexpr int E = 16;
        constexpr int K = 4;
        constexpr int Fr = 64;
        constexpr int Fs = 64;

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[3] = 0u;
        local_mask[11] = 0u;
        auto fx = buildRuntimeExpertFixture(dev, st.stream, E, K, H, Fr, M, {"Q4_K"}, {"Q5_K"}, local_mask, true, 7001u);
        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 7101u, dev, "pf_hcdn");
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 7102u, dev, "pf_hcup");
        auto sh_g = prepareMatrix("Q8_0", Fs, H, 7103u, dev, "pf_shg");
        auto sh_u = prepareMatrix("Q8_0", Fs, H, 7104u, dev, "pf_shu");
        auto sh_d = prepareMatrix("Q8_0", H, Fs, 7105u, dev, "pf_shd");

        const auto h_res = makeDeterministicFloats(std::size_t(M) * 4u * H, 7201u, 0.5f);
        const auto h_blk = makeDeterministicFloats(std::size_t(M) * H, 7202u, 0.4f);
        const auto h_gates = makeDeterministicFloats(std::size_t(M) * 4u, 7203u, 0.3f);
        const auto h_gain = makeDeterministicFloats(4u * H, 7204u, 1.0f);
        const auto h_rw_f32 = makeDeterministicFloats(std::size_t(E) * H, 7205u, 0.25f);

        const std::size_t sb = pf::retainedROCmPrefillHCFFNScratchBytes(M, H, R, E, K, Fr, Fs);
        DeviceBuf<std::uint8_t> d_sc(sb);
        DeviceBuf<float> d_res(std::size_t(M) * 4u * H), d_blk(std::size_t(M) * H), d_gt(std::size_t(M) * 4u);
        DeviceBuf<float> d_tr(std::size_t(M) * 4u * H), d_gain(4u * H), d_nm(std::size_t(M) * 4u * H);
        DeviceBuf<float> d_rd(std::size_t(M) * R), d_ac(std::size_t(M) * R), d_rl(std::size_t(M) * 4u * H), d_mx(std::size_t(M) * H);
        DeviceBuf<float> d_rw_w(std::size_t(E) * H), d_ri(std::size_t(M) * K), d_rw(std::size_t(M) * K);
        DeviceBuf<float> d_rc(std::size_t(M) * K * H), d_sh(std::size_t(M) * H);
        DeviceBuf<std::int32_t> d_live(1u), d_tk_rows(1u);
        DeviceBuf<std::uint64_t> d_tk_ep_src(1u), d_tk_ep_dst(1u), d_tk_sig(1u);
        DeviceBuf<float> d_tk_ri(std::size_t(M) * K), d_tk_rw(std::size_t(M) * K), d_tk_hid(std::size_t(M) * H);

        d_sc.zero(st.stream);
        d_res.upload(h_res, st.stream);
        d_blk.upload(h_blk, st.stream);
        d_gt.upload(h_gates, st.stream);
        d_gain.upload(h_gain, st.stream);
        d_rw_w.upload(h_rw_f32, st.stream);
        d_live.uploadScalar(M, st.stream);
        d_tk_ep_src.uploadScalar(99u, st.stream);
        d_tk_sig.zero(st.stream);
        d_rc.zero(st.stream);
        d_sh.zero(st.stream);

        auto toPfOp = [](const DeviceNativeQuantisedMatrixDesc &d, int n, int k) {
            pf::MatrixOperand op{};
            op.encoding = pf::WeightEncoding::NativeQuantised;
            op.quantised = d; op.n = n; op.k = k;
            return op;
        };

        pf::PrefillHCFFNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live.ptr;
        inv.hidden = H;
        inv.low_rank = R;
        inv.num_experts = E;
        inv.top_k = K;
        inv.routed_intermediate = Fr;
        inv.shared_intermediate = Fs;
        inv.hc_eps = 1e-6f;
        inv.norm_topk_prob = true;
        inv.has_previous_write = true;
        inv.prev_write_residual = d_res.ptr;
        inv.prev_write_block = d_blk.ptr;
        inv.prev_write_gates = d_gt.ptr;
        inv.trunk_out = d_tr.ptr;
        inv.hc_norm_gain = d_gain.ptr;
        inv.hc_normalized_out = d_nm.ptr;
        inv.hc_down = toPfOp(hc_dn.desc, R, 4 * H);
        inv.hc_raw_down_out = d_rd.ptr;
        inv.hc_activated_down_out = d_ac.ptr;
        inv.hc_up = toPfOp(hc_up.desc, 4 * H, R);
        inv.hc_read_logits_out = d_rl.ptr;
        inv.hc_mixed_out = d_mx.ptr;
        inv.router_weights.encoding = pf::WeightEncoding::FP32;
        inv.router_weights.floating_weights = d_rw_w.ptr;
        inv.router_weights.n = E; inv.router_weights.k = H;
        inv.routing_indices_out = d_ri.ptr;
        inv.routing_weights_out = d_rw.ptr;
        inv.shared_gate = toPfOp(sh_g.desc, Fs, H);
        inv.shared_up = toPfOp(sh_u.desc, Fs, H);
        inv.shared_down = toPfOp(sh_d.desc, H, Fs);
        inv.shared_output = d_sh.ptr;
        inv.runtime_layer = fx.runtime_dev.ptr;
        inv.routed_gate_up_codebook_mask = fx.gate_mask;
        inv.routed_down_codebook_mask = fx.down_mask;
        inv.route_partials = d_rc.ptr;
        inv.mapped_route_slots_mode = true;
        inv.route_partials_unweighted = true;
        inv.mapped_intermediate_shard_runtime = true;
        inv.mapped_ticket_publish = rocm::mapped_overlay_device::MappedTicketPublishDeviceArgs{
            .logical_row_count_dst = d_tk_rows.ptr,
            .logical_row_count_src = d_live.ptr,
            .residency_epoch_dst = d_tk_ep_dst.ptr,
            .residency_epoch_src = d_tk_ep_src.ptr,
            .routing_indices_dst = d_tk_ri.ptr,
            .routing_indices_src = d_ri.ptr,
            .routing_weights_dst = d_tk_rw.ptr,
            .routing_weights_src = d_rw.ptr,
            .hidden_rows_dst = d_tk_hid.ptr,
            .hidden_rows_src = d_mx.ptr,
            .publication_signal_dst = d_tk_sig.ptr,
            .bucket_rows = M, .top_k = K, .d_model = H,
        };
        inv.scratch = d_sc.ptr;
        inv.scratch_bytes = sb;

        pf::PrefillHCFFNAdmission adm{};
        ASSERT_EQ(pf::prepareROCmRetainedPrefillHCFFN(inv, kDev, adm), hipSuccess);
        EXPECT_FALSE(adm.general_codebooks);
        ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

        captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
            ASSERT_EQ(pf::launchROCmRetainedPrefillHCFFN(adm, st.stream), hipSuccess);
        });

        EXPECT_EQ(d_tk_rows.downloadScalar(st.stream), M);
        EXPECT_EQ(d_tk_ep_dst.downloadScalar(st.stream), 99u);
        EXPECT_EQ(d_tk_sig.downloadScalar(st.stream), 1u);

        const auto got_rc = d_rc.download(st.stream);
        const auto got_sh = d_sh.download(st.stream);
        const auto got_ri = d_ri.download(st.stream);
        const auto got_rw = d_rw.download(st.stream);

        // Verify non-zero finite local contributions and exact 0.0f on remote slots (experts 3 & 11)
        bool saw_nonzero_local = false, saw_nonzero_shared = false;
        for (float v : got_sh) { ASSERT_TRUE(std::isfinite(v)); if (v != 0.0f) saw_nonzero_shared = true; }
        for (int r = 0; r < M; ++r)
        {
            for (int k = 0; k < K; ++k)
            {
                const int eid = static_cast<int>(got_ri[std::size_t(r) * K + k]);
                ASSERT_GE(eid, 0);
                ASSERT_LT(eid, E);
                for (int c = 0; c < H; ++c)
                {
                    const float v = got_rc[(std::size_t(r) * K + k) * H + c];
                    ASSERT_TRUE(std::isfinite(v));
                    if (local_mask[eid] == 0u) EXPECT_EQ(v, 0.0f);
                    else if (v != 0.0f) saw_nonzero_local = true;
                }
            }
        }
        EXPECT_TRUE(saw_nonzero_local);
        EXPECT_TRUE(saw_nonzero_shared);

        // Verify parity against exact ROCmMappedGroupedVerifierHCFFN on the same inputs!
        const std::size_t gvb = rocm::mappedGroupedVerifierHCFFNScratchBytes(M, H, R, E, K, Fr, Fs);
        DeviceBuf<std::uint8_t> d_gv_sc(gvb);
        DeviceBuf<float> d_gv_rc(std::size_t(M) * K * H), d_gv_sh(std::size_t(M) * H);
        DeviceBuf<float> d_gv_ri(std::size_t(M) * K), d_gv_rw(std::size_t(M) * K);
        d_gv_sc.zero(st.stream); d_gv_rc.zero(st.stream); d_gv_sh.zero(st.stream);

        rocm::MappedGroupedVerifierHCFFNArgs gva{};
        gva.scratch = d_gv_sc.ptr; gva.scratch_bytes = gvb;
        gva.live_rows = d_live.ptr; gva.row_capacity = M;
        gva.hc.hidden = H; gva.hc.low_rank = R; gva.hc.hc_eps = 1e-6f;
        gva.hc.has_previous_write = true;
        gva.hc.prev_write_residual = d_res.ptr; gva.hc.prev_write_block = d_blk.ptr;
        gva.hc.prev_write_gates = d_gt.ptr; gva.hc.trunk_out = d_tr.ptr;
        gva.hc.norm_gain = d_gain.ptr; gva.hc.normalized_out = d_nm.ptr;
        gva.hc.hc_down.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
        gva.hc.hc_down.quantised = hc_dn.desc; gva.hc.hc_down.n = R; gva.hc.hc_down.k = 4 * H;
        gva.hc.hc_down.k_partitions = MoEProjectionNumericalContract::orderedKPartitionsForWidth(4 * H);
        gva.hc.raw_down_out = d_rd.ptr; gva.hc.activated_down_out = d_ac.ptr;
        gva.hc.hc_up.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
        gva.hc.hc_up.quantised = hc_up.desc; gva.hc.hc_up.n = 4 * H; gva.hc.hc_up.k = R;
        gva.hc.hc_up.k_partitions = 1;
        gva.hc.read_logits_out = d_rl.ptr; gva.hc.mixed_out = d_mx.ptr;
        gva.runtime = reinterpret_cast<DeviceMoELayerRuntime *>(fx.runtime_dev.ptr);
        gva.original = fx.original_shard;
        gva.intermediate_shard_runtime = true; gva.route_partials_unweighted = true;
        gva.router_weights = d_rw_w.ptr; gva.router_weight_type = rocm::MappedGroupedRouterWeightType::FP32;
        gva.router_indices = d_gv_ri.ptr; gva.router_weights_output = d_gv_rw.ptr;
        gva.experts = E; gva.top_k = K; gva.normalize_router_weights = true;
        gva.routed_columns = Fr; gva.shared_columns = Fs;
        gva.shared_gate = sh_g.desc; gva.shared_up = sh_u.desc; gva.shared_down = sh_d.desc;
        gva.execution = {fx.gate_mask, fx.down_mask,
                         nativeQuantisedCodebookMaskBit(sh_g.desc.codebook_id),
                         nativeQuantisedCodebookMaskBit(sh_d.desc.codebook_id)};
        gva.route_contributions = d_gv_rc.ptr; gva.shared_output = d_gv_sh.ptr;

        const auto gv_prog = rocm::prepareMappedGroupedVerifierHCFFN(dev, gva, 9999u);
        rocm::launchMappedGroupedVerifierHCFFN(gv_prog, gva, st.stream, 9999u);
        ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

        EXPECT_GT(cosineSim(got_rc, d_gv_rc.download(st.stream)), 0.9999);
        EXPECT_GT(cosineSim(got_sh, d_gv_sh.download(st.stream)), 0.9999);
        EXPECT_EQ(countBitDiffs(got_ri, d_gv_ri.download(st.stream)), 0u);
        (void)got_rw;
    }

    TEST_F(ROCmTieredOverlayMegakernelReplayTest, MappedFollowerMoEPrefill_CapturedParityWireAndEmpty_AllRepresentativeCodebooks)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int E = 8;
        constexpr int K = 4;
        constexpr int H = 256;
        constexpr int F = 128;
        constexpr int M = 48; // Exercises both <=16 single-tile and >16 multi-tile TM=16 experts!
        constexpr int cap_entries = M * K;

        struct CodebookPair { const char *name; std::vector<std::string_view> g; std::vector<std::string_view> d; bool expect_compat; };
        const std::vector<CodebookPair> cases = {
            {"Q8_0xQ8_0",      {"Q8_0"},                 {"Q8_0"},   false},
            {"Q4KxQ5_1",       {"Q4_K"},                 {"Q5_1"},   false},
            {"Q5KxQ5K",        {"Q5_K"},                 {"Q5_K"},   false},
            {"Q6KxQ8_0",       {"Q6_K"},                 {"Q8_0"},   false},
            {"IQ4NLxIQ4NL",    {"IQ4_NL"},               {"IQ4_NL"}, false},
            {"IQ3XXSxIQ4NL",   {"IQ3_XXS"},              {"IQ4_NL"}, false},
            {"IQ2SxQ2_0",      {"IQ2_S"},                {"Q2_0"},   false},
            {"IQ1SxIQ1_S",     {"IQ1_S"},                {"IQ1_S"},  false},
            {"CompatMixed3x4", {"Q4_K", "Q5_0", "Q6_K"}, {"IQ4_NL"}, true},
        };

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[1] = 0u;
        local_mask[6] = 0u;

        auto packExactQ8Host = [](const std::vector<float> &fp32, int rows, int width) {
            std::vector<float> wire(static_cast<std::size_t>(rows) * width, 0.0f);
            const int blocks = width / 32;
            for (int r = 0; r < rows; ++r)
            {
                const float *src = fp32.data() + static_cast<std::size_t>(r) * width;
                auto *dst = reinterpret_cast<std::uint8_t *>(wire.data() + static_cast<std::size_t>(r) * width);
                auto *qs = reinterpret_cast<std::int8_t *>(dst);
                auto *sc = reinterpret_cast<float *>(dst + width);
                for (int b = 0; b < blocks; ++b)
                {
                    float am = 0.0f;
                    for (int j = 0; j < 32; ++j)
                        am = device_q8_activation_contract::maximumAbsoluteValue(am, src[b * 32 + j]);
                    const float s = device_q8_activation_contract::scale(am);
                    const float inv = device_fp32_contract::reciprocalPositive(s);
                    sc[b] = s;
                    for (int j = 0; j < 32; ++j)
                        qs[b * 32 + j] = static_cast<std::int8_t>(
                            device_q8_activation_contract::quantizePreparedInverse(src[b * 32 + j], inv));
                }
            }
            return wire;
        };

        auto quantizeFixed32Host = [](float v) -> std::int32_t {
            const float c = std::fmax(-16000.0f, std::fmin(16000.0f, v));
            return static_cast<std::int32_t>(std::nearbyintf(c * 4096.0f));
        };

        std::uint64_t gen = 20000u;
        for (const auto &tc : cases)
        {
            SCOPED_TRACE(tc.name);
            auto fx = buildRuntimeExpertFixture(
                dev, st.stream, E, K, H, F, /*max_rows=*/M, tc.g, tc.d, local_mask, false,
                static_cast<std::uint32_t>(gen * 29u));

            const void *pf_fn = rocm::fastMappedFollowerMoEPrefillKernelFunction(fx.gate_mask, fx.down_mask);
            ASSERT_NE(pf_fn, nullptr);
            EXPECT_EQ(rocm::isFastMappedFollowerMoEPrefillCompatFunction(pf_fn), tc.expect_compat);

            const int live_rows = 42; // Partial prefix (< M=48), hot expert 0 gets >32 rows!
            std::vector<float> host_hidden = makeDeterministicFloats(static_cast<std::size_t>(M) * H, 7700u + static_cast<std::uint32_t>(gen), 0.5f);
            std::vector<std::int32_t> h_row_ids(M, 0), h_offsets(M + 1, 0), h_eids(cap_entries, -1);
            std::vector<std::int32_t> h_orig_slots(cap_entries, -1), h_comp_slots(cap_entries, -1);
            std::vector<float> h_wts(cap_entries, 0.0f);

            int cursor = 0;
            for (int r = 0; r < live_rows; ++r)
            {
                // Reverse physical row mapping exercises SharedPhysicalRows (row_ids[r] != r).
                h_row_ids[r] = (M - 1) - r;
                h_offsets[r] = cursor;
                // Leave rows 5 and 17 empty (0 local routes) to exercise active_to_row compaction and wide_flags zeroing.
                if (r == 5 || r == 17)
                    continue;
                int local_idx = 0;
                for (int s = 0; s < K; ++s)
                {
                    // Route s==0 to hot expert 0 on every active row (>16 rows -> multi-tile TM=16!)
                    const int eid = (s == 0) ? 0 : ((r + s * 3) % E);
                    if (local_mask[eid] == 0u) continue;
                    h_eids[cursor] = eid;
                    h_wts[cursor] = 0.15f + 0.08f * static_cast<float>(s);
                    h_orig_slots[cursor] = r * K + s;
                    h_comp_slots[cursor] = r * K + local_idx;
                    ++local_idx;
                    ++cursor;
                }
            }
            const int live_entries = cursor;
            for (int r = live_rows; r <= M; ++r) h_offsets[r] = live_entries;

            constexpr MoEOverlayActivationDigest kTestDigest{0x1122334455667788ull, 0x99aabbccddeeff01ull};
            DeviceBuf<DeviceMoEOverlayEpochTicket> d_pl_ticket(1u);
            DeviceBuf<DeviceMoEOverlayEpochStatus> d_pl_status(1u);
            d_pl_ticket.zero(st.stream); d_pl_status.zero(st.stream);
            MoEOverlayRoutePlacementDeviceBinding pl_binding{};
            pl_binding.banks[0] = {fx.runtime_dev.ptr->banks[0].overlay_route_participant, &fx.runtime_dev.ptr->banks[0].epoch};
            pl_binding.banks[1] = {fx.runtime_dev.ptr->banks[1].overlay_route_participant, &fx.runtime_dev.ptr->banks[1].epoch};
            pl_binding.ticket = d_pl_ticket.ptr; pl_binding.status = d_pl_status.ptr; pl_binding.expert_count = E;

            // --- Reference: serial M=1 ROCmMappedFollowerMoE ---
            std::vector<float> ref_return(static_cast<std::size_t>(cap_entries) * H, 0.0f);
            {
                DeviceBuf<std::uint32_t> bar1(16u);
                DeviceBuf<rocm::MappedFollowerScratchHeader> hdr1(1u);
                DeviceBuf<std::uint8_t> hq8_1(rocm::MappedFollowerScratchLayout::hiddenQ8Bytes(H));
                DeviceBuf<float> gp1(static_cast<std::size_t>(K) * F);
                DeviceBuf<std::int32_t> d_rid1(1u), d_off1(2u), d_eid1(K), d_os1(K), d_cs1(K), d_act1(1u);
                DeviceBuf<float> d_wt1(K), d_hid1(H), d_ret1(static_cast<std::size_t>(K) * H), d_loc1(static_cast<std::size_t>(K) * H);
                DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl1(1u);
                DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant1(1u);

                rocm::MappedFollowerMoEArgs a1{};
                a1.barrier_state = bar1.ptr; a1.scratch_header = hdr1.ptr;
                a1.scratch_hidden_q8 = hq8_1.ptr; a1.scratch_gate_partials = gp1.ptr;
                a1.dispatch_launch.packet.packet = {d_rid1.ptr, d_off1.ptr, d_eid1.ptr, d_wt1.ptr, d_os1.ptr, d_cs1.ptr, d_hid1.ptr, 1u, static_cast<std::size_t>(K), H, K};
                a1.dispatch_launch.packet.placement = pl_binding; a1.dispatch_launch.packet.control = d_ctrl1.ptr; a1.dispatch_launch.packet.grant = d_grant1.ptr;
                a1.dispatch_launch.packet.hidden_rows_fp32 = d_hid1.ptr; a1.dispatch_launch.packet.routing_indices_fp32 = d_wt1.ptr;
                a1.dispatch_launch.packet.routing_weights_fp32 = d_wt1.ptr; a1.dispatch_launch.packet.active_row_count_device = d_act1.ptr;
                a1.dispatch_launch.packet.physical_rows = 1; a1.dispatch_launch.packet.stage_ordinal = 0u; a1.dispatch_launch.packet.model_layer_index = 0;
                a1.dispatch_launch.acquire = {&d_ctrl1.ptr->buffers[0].dispatch_signal.value, 1u};
                a1.return_launch.packet.local_canonical_route_contributions_fp32 = d_loc1.ptr;
                a1.return_launch.packet.dispatch = a1.dispatch_launch.packet.packet;
                a1.return_launch.packet.returned = {d_ret1.ptr, static_cast<std::size_t>(K), H};
                a1.return_launch.packet.control = d_ctrl1.ptr; a1.return_launch.packet.grant = d_grant1.ptr;
                a1.return_launch.packet.physical_rows = 1; a1.return_launch.packet.stage_ordinal = 0u; a1.return_launch.packet.model_layer_index = 0;
                a1.return_launch.publication = {&d_ctrl1.ptr->buffers[0].return_signal.value, 1u};
                a1.runtime = fx.runtime_dev.ptr; a1.hidden_columns = H; a1.routed_columns = F; a1.experts = E; a1.top_k = K;
                a1.gate_execution_mask = fx.gate_mask; a1.down_execution_mask = fx.down_mask; a1.observe_histogram = 0u;

                const std::uint64_t g1 = ++gen;
                const auto prog1 = rocm::prepareMappedFollowerMoE(dev, a1, g1);
                for (int r = 0; r < live_rows; ++r)
                {
                    const int beg = h_offsets[r], end = h_offsets[r + 1], cnt = end - beg;
                    if (cnt == 0) continue;
                    bar1.zero(st.stream); d_ret1.zero(st.stream);
                    d_rid1.uploadScalar(0, st.stream); d_off1.upload({0, cnt}, st.stream);
                    std::vector<std::int32_t> e1(K, -1), os1(K, -1), cs1(K, -1); std::vector<float> w1(K, 0.0f);
                    for (int i = 0; i < cnt; ++i) { e1[i] = h_eids[beg + i]; w1[i] = h_wts[beg + i]; os1[i] = i; cs1[i] = i; }
                    d_eid1.upload(e1, st.stream); d_wt1.upload(w1, st.stream); d_os1.upload(os1, st.stream); d_cs1.upload(cs1, st.stream);
                    const int phys_r = h_row_ids[r];
                    d_hid1.upload(std::vector<float>(host_hidden.begin() + std::size_t(phys_r) * H, host_hidden.begin() + std::size_t(phys_r + 1) * H), st.stream);

                    MoEOverlayActivationEpochControl ctrl{};
                    ctrl.channel.magic = kMoEOverlayActivationMagic; ctrl.channel.abi_version = kMoEOverlayActivationABIVersion; ctrl.channel.stage_count = 1u;
                    ctrl.channel.prefill_wire_policy = static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
                    ctrl.admission.last_generation = 1u; ctrl.admission.digest = kTestDigest;
                    ctrl.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed); ctrl.admission.ready_signal = 1u;
                    ctrl.identity.digest = kTestDigest; ctrl.identity.epoch_generation = 1u; ctrl.identity.placement_epoch_floor = 1u;
                    ctrl.identity.physical_rows_per_request = 1u; ctrl.identity.stage_count = 1u;
                    ctrl.buffers[0].dispatch_descriptor = {kTestDigest, 1u, 1u, 1u, static_cast<std::uint64_t>(cnt), moeOverlayDispatchPayloadBytes(1u, cnt, H), 0u, 0};
                    ctrl.buffers[0].dispatch_signal.value = 1u;
                    MoEOverlayActivationDeviceEpochGrant gr{};
                    gr.digest = kTestDigest; gr.generation = 1u; gr.placement_epoch = 1u; gr.stage_count = 1u; gr.physical_rows = 1;
                    gr.last_consumed_stage = -1; gr.last_published_stage = -1;
                    gr.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
                    gr.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                    gr.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                    gr.graph_role = MoEOverlayInferenceGraphRole::MainDecode;
                    d_ctrl1.uploadScalar(ctrl, st.stream); d_grant1.uploadScalar(gr, st.stream);
                    rocm::launchMappedFollowerMoE(prog1, a1, st.stream, g1);
                    const auto row_ret = d_ret1.download(st.stream);
                    for (int i = 0; i < cnt; ++i)
                        std::memcpy(ref_return.data() + std::size_t(h_orig_slots[beg + i]) * H,
                                    row_ret.data() + std::size_t(i) * H, std::size_t(H) * sizeof(float));
                }
            }

            // --- Test Subject: 1-kernel captured ROCmMappedFollowerMoEPrefill ---
            using PL = rocm::MappedFollowerPrefillScratchLayout;
            const std::size_t sc_bytes = rocm::MappedFollowerGroupedScratchLayout::totalBytes(M, H, K, F);
            DeviceBuf<std::uint8_t> d_sc(sc_bytes); d_sc.zero(st.stream);
            DeviceBuf<std::int32_t> d_rid(M), d_off(M + 1), d_eid(cap_entries), d_os(cap_entries), d_cs(cap_entries), d_act(1u), d_wide(M);
            DeviceBuf<float> d_wt(cap_entries), d_hid(static_cast<std::size_t>(M) * H);
            DeviceBuf<float> d_ret(static_cast<std::size_t>(cap_entries) * H), d_loc(static_cast<std::size_t>(cap_entries) * H);
            DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl(1u);
            DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant(1u);
            d_rid.upload(h_row_ids, st.stream); d_off.upload(h_offsets, st.stream);
            d_eid.upload(h_eids, st.stream); d_wt.upload(h_wts, st.stream);
            d_os.upload(h_orig_slots, st.stream); d_cs.upload(h_comp_slots, st.stream);
            d_hid.upload(host_hidden, st.stream);

            rocm::MappedFollowerMoEPrefillArgs ap{};
            ap.barrier_state = reinterpret_cast<std::uint32_t *>(d_sc.ptr + PL::kBarrierOffset);
            ap.scratch_header = reinterpret_cast<rocm::MappedFollowerPrefillHeader *>(d_sc.ptr + PL::kHeaderOffset);
            ap.scratch_hidden_q8 = reinterpret_cast<std::int8_t *>(d_sc.ptr + PL::hiddenQ8Offset());
            ap.scratch_hidden_sc = reinterpret_cast<float *>(d_sc.ptr + PL::hiddenScOffset(M, H));
            ap.scratch_hidden_sm = reinterpret_cast<std::int32_t *>(d_sc.ptr + PL::hiddenSmOffset(M, H));
            ap.scratch_act_q8 = reinterpret_cast<std::int8_t *>(d_sc.ptr + PL::actQ8Offset(M, H));
            ap.scratch_act_sc = reinterpret_cast<float *>(d_sc.ptr + PL::actScOffset(M, H, K, F));
            ap.scratch_act_sm = reinterpret_cast<std::int32_t *>(d_sc.ptr + PL::actSmOffset(M, H, K, F));
            ap.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(d_sc.ptr + PL::rowFixed32Offset(M, H, K, F));
            ap.dispatch_packet.packet = {d_rid.ptr, d_off.ptr, d_eid.ptr, d_wt.ptr, d_os.ptr, d_cs.ptr, d_hid.ptr, static_cast<std::size_t>(M), static_cast<std::size_t>(cap_entries), H, K};
            ap.dispatch_packet.placement = pl_binding; ap.dispatch_packet.control = d_ctrl.ptr; ap.dispatch_packet.grant = d_grant.ptr;
            ap.dispatch_packet.hidden_rows_fp32 = d_hid.ptr; ap.dispatch_packet.routing_indices_fp32 = d_wt.ptr;
            ap.dispatch_packet.routing_weights_fp32 = d_wt.ptr; ap.dispatch_packet.active_row_count_device = d_act.ptr;
            ap.dispatch_packet.physical_rows = M; ap.dispatch_packet.stage_ordinal = 0u; ap.dispatch_packet.model_layer_index = 0;
            ap.dispatch_packet.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
            ap.dispatch_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
            ap.dispatch_acquire = {&d_ctrl.ptr->buffers[0].dispatch_signal.value, 1u};
            ap.return_packet.local_canonical_route_contributions_fp32 = d_loc.ptr;
            ap.return_packet.dispatch = ap.dispatch_packet.packet;
            ap.return_packet.returned = {d_ret.ptr, static_cast<std::size_t>(cap_entries), H, d_wide.ptr};
            ap.return_packet.control = d_ctrl.ptr; ap.return_packet.grant = d_grant.ptr;
            ap.return_packet.physical_rows = M; ap.return_packet.stage_ordinal = 0u; ap.return_packet.model_layer_index = 0;
            ap.return_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
            ap.return_publication = {&d_ctrl.ptr->buffers[0].return_signal.value, 1u};
            ap.runtime = fx.runtime_dev.ptr; ap.physical_rows = M; ap.hidden_columns = H; ap.routed_columns = F; ap.experts = E; ap.top_k = K;
            ap.gate_execution_mask = fx.gate_mask; ap.down_execution_mask = fx.down_mask; ap.observe_histogram = 0u;

            const std::uint64_t gp = ++gen;
            const auto prog_p = rocm::prepareMappedFollowerMoEPrefill(dev, ap, gp);
            EXPECT_EQ(prog_p.resources.private_bytes, 0u);

            MoEOverlayActivationEpochControl hc{};
            hc.channel.magic = kMoEOverlayActivationMagic; hc.channel.abi_version = kMoEOverlayActivationABIVersion; hc.channel.stage_count = 1u;
            hc.channel.prefill_wire_policy = static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
            hc.admission.last_generation = 1u; hc.admission.digest = kTestDigest;
            hc.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed); hc.admission.ready_signal = 1u;
            hc.identity.digest = kTestDigest; hc.identity.epoch_generation = 1u; hc.identity.placement_epoch_floor = 1u;
            hc.identity.physical_rows_per_request = M; hc.identity.stage_count = 1u;
            hc.buffers[0].dispatch_descriptor = {kTestDigest, 1u, 1u, static_cast<std::uint64_t>(live_rows), static_cast<std::uint64_t>(live_entries), moeOverlayDispatchPayloadBytes(live_rows, live_entries, H), 0u, 0};
            hc.buffers[0].dispatch_signal.value = 1u;
            MoEOverlayActivationDeviceEpochGrant hg{};
            hg.digest = kTestDigest; hg.generation = 1u; hg.placement_epoch = 1u; hg.stage_count = 1u; hg.physical_rows = M;
            hg.last_consumed_stage = -1; hg.last_published_stage = -1;
            hg.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
            hg.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
            hg.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
            hg.graph_role = MoEOverlayInferenceGraphRole::MainPrefill;

            // 1) 1-node HIP graph capture + FP32Canonical parity vs M=1 oracle + empty-layer replay + repeated replay!
            d_ctrl.uploadScalar(hc, st.stream); d_grant.uploadScalar(hg, st.stream); d_ret.zero(st.stream);
            ASSERT_EQ(hipStreamBeginCapture(st.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            rocm::launchMappedFollowerMoEPrefill(prog_p, ap, st.stream, gp);
            hipGraph_t gr = nullptr; hipGraphExec_t gx = nullptr;
            ASSERT_EQ(hipStreamEndCapture(st.stream, &gr), hipSuccess);
            std::size_t nnodes = 0u;
            ASSERT_EQ(hipGraphGetNodes(gr, nullptr, &nnodes), hipSuccess);
            EXPECT_EQ(nnodes, 1u);
            ASSERT_EQ(hipGraphInstantiate(&gx, gr, nullptr, nullptr, 0), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(gx, st.stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            const auto fp_out_1 = d_ret.download(st.stream);
            EXPECT_EQ(countBitDiffs(fp_out_1, ref_return), 0u) << tc.name;

            // Repeated replay equivalence (bit-exact!)
            d_ctrl.uploadScalar(hc, st.stream); d_grant.uploadScalar(hg, st.stream); d_ret.zero(st.stream);
            ASSERT_EQ(hipGraphLaunch(gx, st.stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            const auto fp_out_2 = d_ret.download(st.stream);
            EXPECT_EQ(countBitDiffs(fp_out_1, fp_out_2), 0u);

            // Empty layer replay on same captured graph!
            MoEOverlayActivationEpochControl hc_empty = hc;
            hc_empty.buffers[0].dispatch_descriptor = {kTestDigest, 1u, 1u, 0u, 0u, moeOverlayDispatchPayloadBytes(0, 0, H), 0u, 0};
            d_ctrl.uploadScalar(hc_empty, st.stream); d_grant.uploadScalar(hg, st.stream);
            ASSERT_EQ(hipGraphLaunch(gx, st.stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            EXPECT_EQ(d_ctrl.downloadScalar(st.stream).buffers[0].return_signal.value, 1u);
            EXPECT_EQ(hipGraphExecDestroy(gx), hipSuccess);
            EXPECT_EQ(hipGraphDestroy(gr), hipSuccess);

            // 2) ExactQ8 + FixedPoint32Adaptive16 wire path: bit-exact 0 LSB vs FP32Canonical!
            d_hid.upload(packExactQ8Host(host_hidden, M, H), st.stream);
            ap.dispatch_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16;
            ap.return_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16;
            MoEOverlayActivationEpochControl hc_wire = hc;
            hc_wire.channel.prefill_wire_policy = static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16);
            d_ctrl.uploadScalar(hc_wire, st.stream); d_grant.uploadScalar(hg, st.stream); d_ret.zero(st.stream);
            d_wide.upload(std::vector<std::int32_t>(M, -1), st.stream);
            const std::uint64_t gpw = ++gen;
            const auto prog_pw = rocm::prepareMappedFollowerMoEPrefill(dev, ap, gpw);
            captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
                rocm::launchMappedFollowerMoEPrefill(prog_pw, ap, st.stream, gpw);
            });
            const auto wire_ret = d_ret.download(st.stream);
            const auto wire_wide = d_wide.download(st.stream);

            int max_lsb = 0;
            for (int r = 0; r < live_rows; ++r)
            {
                const int beg = h_offsets[r], end = h_offsets[r + 1];
                if (end <= beg)
                {
                    EXPECT_EQ(wire_wide[r], 0);
                    continue;
                }
                const float *w_slot = wire_ret.data() + static_cast<std::size_t>(h_orig_slots[beg]) * H;
                const int is_wide = wire_wide[r];
                for (int c = 0; c < H; ++c)
                {
                    std::int32_t ref_f = 0;
                    for (int i = beg; i < end; ++i)
                        ref_f += quantizeFixed32Host(fp_out_1[static_cast<std::size_t>(h_orig_slots[i]) * H + c]);
                    const std::int32_t got = is_wide
                        ? reinterpret_cast<const std::int32_t *>(w_slot)[c]
                        : static_cast<std::int32_t>(reinterpret_cast<const std::int16_t *>(w_slot)[c]);
                    max_lsb = std::max(max_lsb, std::abs(got - ref_f));
                }
            }
            EXPECT_EQ(max_lsb, 0) << "ExactQ8+FixedPoint32Adaptive16 must match FP32Canonical to 0 LSB";
        }
    }

    // =========================================================================
    // 5. Multi-GPU In-Switch P2P Broadcast (P0b) + Associative int32 Return
    //    Pre-Fold (P2b, rw == 2) + Direct Grouped row_fixed32 (P2) Replay Test
    // =========================================================================
    TEST_F(ROCmTieredOverlayMegakernelReplayTest, InSwitchP2PBroadcastAndReturnFoldAreBitExact)
    {
        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0)
            GTEST_SKIP() << "No ROCm devices available";

        // Discover maximal mutual-P2P clique of visible ROCm GPUs (capped at 4 for fast replay).
        std::vector<int> clique;
        for (int i = 0; i < dev_count && clique.size() < 4u; ++i)
        {
            bool fits = true;
            for (const int m : clique)
            {
                int can_im = 0, can_mi = 0;
                if (hipDeviceCanAccessPeer(&can_im, i, m) != hipSuccess || !can_im ||
                    hipDeviceCanAccessPeer(&can_mi, m, i) != hipSuccess || !can_mi)
                {
                    fits = false;
                    break;
                }
            }
            if (fits)
                clique.push_back(i);
        }

        auto enablePairP2P = [](int a, int b) -> bool {
            if (hipSetDevice(a) != hipSuccess) return false;
            hipError_t e = hipDeviceEnablePeerAccess(b, 0);
            if (e == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else if (e != hipSuccess) return false;
            return true;
        };
        if (clique.size() >= 2u)
        {
            for (std::size_t i = 0u; i < clique.size(); ++i)
                for (std::size_t j = 0u; j < clique.size(); ++j)
                    if (i != j)
                        ASSERT_TRUE(enablePairP2P(clique[i], clique[j]));
        }

        constexpr MoEOverlayActivationDigest kTestDigest{0x1122334455667788ull, 0x99aabbccddeeff01ull};
        auto packExactQ8Host = [](const std::vector<float> &fp32, int rows, int width) {
            std::vector<float> wire(static_cast<std::size_t>(rows) * width, 0.0f);
            const int blocks = width / 32;
            for (int r = 0; r < rows; ++r)
            {
                const float *src = fp32.data() + static_cast<std::size_t>(r) * width;
                auto *dst = reinterpret_cast<std::uint8_t *>(wire.data() + static_cast<std::size_t>(r) * width);
                auto *qs = reinterpret_cast<std::int8_t *>(dst);
                auto *sc = reinterpret_cast<float *>(dst + width);
                for (int b = 0; b < blocks; ++b)
                {
                    float am = 0.0f;
                    for (int j = 0; j < 32; ++j)
                        am = device_q8_activation_contract::maximumAbsoluteValue(am, src[b * 32 + j]);
                    const float s = device_q8_activation_contract::scale(am);
                    const float inv = device_fp32_contract::reciprocalPositive(s);
                    sc[b] = s;
                    for (int j = 0; j < 32; ++j)
                        qs[b * 32 + j] = static_cast<std::int8_t>(
                            device_q8_activation_contract::quantizePreparedInverse(src[b * 32 + j], inv));
                }
            }
            return wire;
        };
        auto quantizeFixed32Host = [](float v) -> std::int32_t {
            const float c = std::fmax(-16000.0f, std::fmin(16000.0f, v));
            return static_cast<std::int32_t>(std::nearbyintf(c * 4096.0f));
        };

        // First prove single-GPU Grouped M=8,16 ExactQ8 + direct row_fixed32 (0 LSB vs FP32Canonical)!
        {
            ASSERT_EQ(hipSetDevice(kDev), hipSuccess);
            ScopedHipStream st;
            const DeviceId dev = DeviceId::rocm(kDev);
            constexpr int H = 256, F = 128, E = 8, K = 4, M = 16;
            auto fx = buildRuntimeExpertFixture(
                dev, st.stream, E, K, H, F, M,
                {"Q4_K", "Q5_K"}, {"Q5_K"},
                std::vector<std::uint8_t>(static_cast<std::size_t>(E), 1u),
                /*intermediate_shard=*/false, 401u);
            std::vector<float> host_hidden(static_cast<std::size_t>(M) * H);
            for (std::size_t i = 0u; i < host_hidden.size(); ++i)
                host_hidden[i] = 0.08f * std::sin(0.031f * float(i + 3u));

            std::vector<std::int32_t> h_rid(M), h_off(M + 1, 0), h_eid, h_os, h_cs;
            std::vector<float> h_wt;
            for (int r = 0; r < M; ++r)
            {
                h_rid[r] = r;
                h_off[r] = static_cast<std::int32_t>(h_eid.size());
                for (int s = 0; s < K; ++s)
                {
                    h_eid.push_back((r * 3 + s) % E);
                    // Force row 5 wide (>32767 in fixed32) to verify adaptive wide promotion too!
                    h_wt.push_back(r == 5 ? 35.0f : (0.15f + 0.07f * float(s)));
                    h_os.push_back(r * K + s);
                    h_cs.push_back(r * K + s);
                }
            }
            h_off[M] = static_cast<std::int32_t>(h_eid.size());
            const int cap_entries = M * K;

            const std::size_t sc_bytes = rocm::MappedFollowerGroupedScratchLayout::totalBytes(M, H, K, F);
            DeviceBuf<std::uint8_t> d_sc(sc_bytes);
            DeviceBuf<std::int32_t> d_rid(M), d_off(M + 1), d_eid(cap_entries), d_os(cap_entries), d_cs(cap_entries), d_act(1u), d_wide(M);
            DeviceBuf<float> d_wt(cap_entries), d_hid(static_cast<std::size_t>(M) * H);
            DeviceBuf<float> d_ret(static_cast<std::size_t>(cap_entries) * H), d_loc(static_cast<std::size_t>(cap_entries) * H);
            DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl(1u);
            DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant(1u);
            d_sc.zero(st.stream);
            d_rid.upload(h_rid, st.stream); d_off.upload(h_off, st.stream);
            d_eid.upload(h_eid, st.stream); d_wt.upload(h_wt, st.stream);
            d_os.upload(h_os, st.stream); d_cs.upload(h_cs, st.stream);

            DeviceBuf<DeviceMoEOverlayEpochTicket> d_pl_ticket(1u);
            DeviceBuf<DeviceMoEOverlayEpochStatus> d_pl_status(1u);
            d_pl_ticket.zero(st.stream); d_pl_status.zero(st.stream);
            MoEOverlayRoutePlacementDeviceBinding pl{};
            pl.banks[0] = {fx.runtime_dev.ptr->banks[0].overlay_route_participant, &fx.runtime_dev.ptr->banks[0].epoch};
            pl.banks[1] = {fx.runtime_dev.ptr->banks[1].overlay_route_participant, &fx.runtime_dev.ptr->banks[1].epoch};
            pl.ticket = d_pl_ticket.ptr;
            pl.status = d_pl_status.ptr;
            pl.expert_count = static_cast<std::uint32_t>(E);

            rocm::MappedFollowerMoEGroupedArgs ag{};
            ag.barrier_state = reinterpret_cast<std::uint32_t *>(d_sc.ptr + rocm::MappedFollowerGroupedScratchLayout::kBarrierOffset);
            ag.scratch_header = reinterpret_cast<rocm::MappedFollowerGroupedHeader *>(d_sc.ptr + rocm::MappedFollowerGroupedScratchLayout::kHeaderOffset);
            ag.scratch_hidden_q8 = d_sc.ptr + rocm::MappedFollowerGroupedScratchLayout::kHiddenQ8Offset;
            ag.scratch_gate_partials = reinterpret_cast<float *>(d_sc.ptr + rocm::MappedFollowerGroupedScratchLayout::gatePartialsOffset(M, H));
            ag.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(d_sc.ptr + rocm::MappedFollowerGroupedScratchLayout::rowFixed32Offset(M, H, K, F));
            ag.dispatch_packet.packet = {d_rid.ptr, d_off.ptr, d_eid.ptr, d_wt.ptr, d_os.ptr, d_cs.ptr, d_hid.ptr, static_cast<std::size_t>(M), static_cast<std::size_t>(cap_entries), H, K};
            ag.dispatch_packet.placement = pl;
            ag.dispatch_packet.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
            ag.dispatch_packet.control = d_ctrl.ptr; ag.dispatch_packet.grant = d_grant.ptr;
            ag.dispatch_packet.hidden_rows_fp32 = d_hid.ptr; ag.dispatch_packet.routing_indices_fp32 = d_wt.ptr;
            ag.dispatch_packet.routing_weights_fp32 = d_wt.ptr; ag.dispatch_packet.active_row_count_device = d_act.ptr;
            ag.dispatch_packet.physical_rows = M; ag.dispatch_packet.stage_ordinal = 0u; ag.dispatch_packet.model_layer_index = 0;
            ag.dispatch_acquire = {&d_ctrl.ptr->buffers[0].dispatch_signal.value, 1u};
            ag.return_packet.local_canonical_route_contributions_fp32 = d_loc.ptr;
            ag.return_packet.dispatch = ag.dispatch_packet.packet;
            ag.return_packet.returned = {d_ret.ptr, static_cast<std::size_t>(cap_entries), H, d_wide.ptr};
            ag.return_packet.control = d_ctrl.ptr; ag.return_packet.grant = d_grant.ptr;
            ag.return_packet.physical_rows = M; ag.return_packet.stage_ordinal = 0u; ag.return_packet.model_layer_index = 0;
            ag.return_publication = {&d_ctrl.ptr->buffers[0].return_signal.value, 1u};
            ag.runtime = fx.runtime_dev.ptr; ag.physical_rows = M; ag.hidden_columns = H; ag.routed_columns = F; ag.experts = E; ag.top_k = K;
            ag.gate_execution_mask = fx.gate_mask; ag.down_execution_mask = fx.down_mask; ag.observe_histogram = 0u;

            auto makeCtrlGrant = [&](MoEOverlayActivationPrefillWirePolicy pol) {
                MoEOverlayActivationEpochControl hc{};
                hc.channel.magic = kMoEOverlayActivationMagic; hc.channel.abi_version = kMoEOverlayActivationABIVersion; hc.channel.stage_count = 1u;
                hc.channel.prefill_wire_policy = static_cast<std::uint32_t>(pol);
                hc.admission.last_generation = 1u; hc.admission.digest = kTestDigest;
                hc.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed); hc.admission.ready_signal = 1u;
                hc.identity.digest = kTestDigest; hc.identity.epoch_generation = 1u; hc.identity.placement_epoch_floor = 1u;
                hc.identity.physical_rows_per_request = M; hc.identity.stage_count = 1u;
                hc.buffers[0].dispatch_descriptor = {kTestDigest, 1u, 1u, static_cast<std::uint64_t>(M), static_cast<std::uint64_t>(cap_entries),
                    moeOverlayDispatchPayloadBytes(M, cap_entries, H), 0u, 0};
                hc.buffers[0].dispatch_signal.value = 1u;
                MoEOverlayActivationDeviceEpochGrant hg{};
                hg.digest = kTestDigest; hg.generation = 1u; hg.placement_epoch = 1u; hg.stage_count = 1u; hg.physical_rows = M;
                hg.last_consumed_stage = -1; hg.last_published_stage = -1;
                hg.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
                hg.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                hg.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                hg.graph_role = MoEOverlayInferenceGraphRole::MTPGroupedVerifier;
                d_ctrl.uploadScalar(hc, st.stream); d_grant.uploadScalar(hg, st.stream);
            };

            // Reference: FP32Canonical
            d_hid.upload(host_hidden, st.stream); d_ret.zero(st.stream);
            ag.dispatch_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
            ag.return_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
            makeCtrlGrant(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
            const auto prog_fp = rocm::prepareMappedFollowerMoEGrouped(dev, ag, 9001u);
            EXPECT_EQ(prog_fp.resources.private_bytes, 0u);
            captureVerifyAndLaunch(st.stream, 1u, [&] { rocm::launchMappedFollowerMoEGrouped(prog_fp, ag, st.stream, 9001u); });
            const auto fp_ret = d_ret.download(st.stream);

            // Candidate: ExactQ8 + Direct row_fixed32 (ExactQ8AndFixedPointAllRoles)
            d_hid.upload(packExactQ8Host(host_hidden, M, H), st.stream); d_ret.zero(st.stream);
            d_wide.upload(std::vector<std::int32_t>(M, -1), st.stream);
            ag.dispatch_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles;
            ag.return_packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles;
            makeCtrlGrant(MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles);
            const auto prog_fx = rocm::prepareMappedFollowerMoEGrouped(dev, ag, 9002u);
            EXPECT_EQ(prog_fx.resources.private_bytes, 0u);
            captureVerifyAndLaunch(st.stream, 1u, [&] { rocm::launchMappedFollowerMoEGrouped(prog_fx, ag, st.stream, 9002u); });
            const auto wire_ret = d_ret.download(st.stream);
            const auto wire_wide = d_wide.download(st.stream);
            int max_lsb = 0;
            for (int r = 0; r < M; ++r)
            {
                const float *w_slot = wire_ret.data() + static_cast<std::size_t>(h_os[h_off[r]]) * H;
                for (int c = 0; c < H; ++c)
                {
                    std::int32_t ref_f = 0;
                    for (int i = h_off[r]; i < h_off[r + 1]; ++i)
                        ref_f += quantizeFixed32Host(fp_ret[static_cast<std::size_t>(h_os[i]) * H + c]);
                    const std::int32_t got = wire_wide[r]
                        ? reinterpret_cast<const std::int32_t *>(w_slot)[c]
                        : static_cast<std::int32_t>(reinterpret_cast<const std::int16_t *>(w_slot)[c]);
                    max_lsb = std::max(max_lsb, std::abs(got - ref_f));
                }
            }
            EXPECT_EQ(max_lsb, 0) << "Grouped direct row_fixed32 must match FP32Canonical to 0 LSB";
        }

        if (clique.size() < 2u)
        {
            GTEST_SKIP() << "Need >= 2 mutual-P2P ROCm GPUs for multi-GPU in-switch P2P replay";
        }

        // Multi-GPU topology sweep: test P = 2 AND P = clique.size() (e.g. P = 4 on Switch #1)!
        std::vector<std::size_t> peer_counts{2u};
        if (clique.size() > 2u)
            peer_counts.push_back(clique.size());

        struct CaseSpec
        {
            const char *name;
            int M;
            int H;
            int F;
            int E;
            int K;
            const char *g_fmt;
            const char *d_fmt;
            MoEOverlayInferenceGraphRole role;
        };
        const std::vector<CaseSpec> cases = {
            {"Grouped_M16_H2560_Q4K_Q5K", 16, 2560, 640, 16, 8, "Q4_K", "Q5_K", MoEOverlayInferenceGraphRole::MTPGroupedVerifier},
            {"Grouped_M8_H256_IQ1S_Q5K", 8, 256, 128, 16, 8, "IQ1_S", "Q5_K", MoEOverlayInferenceGraphRole::MTPGroupedVerifier},
            {"Prefill_M64_H256_Q4K_Q5K", 64, 256, 128, 16, 8, "Q4_K", "Q5_K", MoEOverlayInferenceGraphRole::MainPrefill},
            {"Prefill_M512_H2560_Q4K_Q5K", 512, 2560, 640, 16, 8, "Q4_K", "Q5_K", MoEOverlayInferenceGraphRole::MainPrefill},
            {"Prefill_M512_H256_Q8_0", 512, 256, 128, 16, 8, "Q8_0", "Q8_0", MoEOverlayInferenceGraphRole::MainPrefill},
        };

        std::uint64_t gen = 50000u;
        for (const std::size_t P : peer_counts)
        {
            for (const auto &tc : cases)
            {
                const int M = tc.M, H = tc.H, F = tc.F, E = tc.E, K = tc.K;
                const int cap_entries = M * K;
                const bool is_grouped = (M <= rocm::kMaxMappedFollowerSmallGroupedRows);

                // Shared mapped host memory visible from all P GPUs (matches production SharedPhysicalRows!).
                float *h_shared_hid = nullptr;
                ASSERT_EQ(hipHostMalloc(&h_shared_hid, static_cast<std::size_t>(M) * H * sizeof(float), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                std::vector<float> host_fp32(static_cast<std::size_t>(M) * H);
                for (std::size_t i = 0u; i < host_fp32.size(); ++i)
                    host_fp32[i] = 0.06f * std::cos(0.019f * float(i + 11u));
                const auto exact_q8 = packExactQ8Host(host_fp32, M, H);
                std::memcpy(h_shared_hid, exact_q8.data(), exact_q8.size() * sizeof(float));

                struct PeerEnv
                {
                    int ord = 0;
                    hipStream_t stream = nullptr;
                    RuntimeExpertFixture fx{};
                    std::uint8_t *d_scratch = nullptr;
                    std::uint8_t *d_p2p_slab = nullptr;
                    float *d_local_dummy = nullptr;
                    std::int32_t *d_act = nullptr;
                    // Host-mapped lane buffers
                    std::int32_t *m_rid = nullptr;
                    std::int32_t *m_off = nullptr;
                    std::int32_t *m_eid = nullptr;
                    float *m_wt = nullptr;
                    std::int32_t *m_os = nullptr;
                    std::int32_t *m_cs = nullptr;
                    float *m_ret = nullptr;
                    std::int32_t *m_wide = nullptr;
                    MoEOverlayActivationEpochControl *m_ctrl = nullptr;
                    MoEOverlayActivationDeviceEpochGrant *d_grant = nullptr;
                    DeviceMoEOverlayEpochTicket *d_pl_ticket = nullptr;
                    DeviceMoEOverlayEpochStatus *d_pl_status = nullptr;
                };

                std::vector<PeerEnv> peers(P);
                const std::size_t sc_bytes = is_grouped
                    ? rocm::MappedFollowerGroupedScratchLayout::totalBytes(M, H, K, F)
                    : rocm::MappedFollowerPrefillScratchLayout::totalBytes(M, H, K, F);
                const std::size_t slab_bytes = rocm::MappedFollowerP2PSlabLayout::totalBytes(M, H, static_cast<unsigned>(P));

                for (std::size_t p = 0u; p < P; ++p)
                {
                    auto &pe = peers[p];
                    pe.ord = clique[p];
                    ASSERT_EQ(hipSetDevice(pe.ord), hipSuccess);
                    ASSERT_EQ(hipStreamCreateWithFlags(&pe.stream, hipStreamNonBlocking), hipSuccess);
                    pe.fx = buildRuntimeExpertFixture(
                        DeviceId::rocm(pe.ord), pe.stream, E, K, H, F, M,
                        {tc.g_fmt}, {tc.d_fmt},
                        std::vector<std::uint8_t>(static_cast<std::size_t>(E), 1u),
                        /*intermediate_shard=*/false, 700u + static_cast<unsigned>(p * 37u + M));
                    ASSERT_EQ(hipMalloc(&pe.d_scratch, sc_bytes), hipSuccess);
                    ASSERT_EQ(hipMemsetAsync(pe.d_scratch, 0, sc_bytes, pe.stream), hipSuccess);
                    ASSERT_EQ(hipExtMallocWithFlags(reinterpret_cast<void **>(&pe.d_p2p_slab), slab_bytes, hipDeviceMallocUncached), hipSuccess);
                    ASSERT_EQ(hipMemsetAsync(pe.d_p2p_slab, 0, rocm::MappedFollowerP2PSlabLayout::kControlBytes, pe.stream), hipSuccess);
                    ASSERT_EQ(hipMalloc(&pe.d_local_dummy, static_cast<std::size_t>(cap_entries) * H * sizeof(float)), hipSuccess);
                    ASSERT_EQ(hipMalloc(&pe.d_act, sizeof(std::int32_t)), hipSuccess);
                    ASSERT_EQ(hipMalloc(&pe.d_grant, sizeof(MoEOverlayActivationDeviceEpochGrant)), hipSuccess);
                    ASSERT_EQ(hipMalloc(&pe.d_pl_ticket, sizeof(DeviceMoEOverlayEpochTicket)), hipSuccess);
                    ASSERT_EQ(hipMalloc(&pe.d_pl_status, sizeof(DeviceMoEOverlayEpochStatus)), hipSuccess);
                    ASSERT_EQ(hipMemsetAsync(pe.d_pl_ticket, 0, sizeof(DeviceMoEOverlayEpochTicket), pe.stream), hipSuccess);
                    ASSERT_EQ(hipMemsetAsync(pe.d_pl_status, 0, sizeof(DeviceMoEOverlayEpochStatus), pe.stream), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_rid, static_cast<std::size_t>(M) * sizeof(std::int32_t), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_off, static_cast<std::size_t>(M + 1) * sizeof(std::int32_t), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_eid, static_cast<std::size_t>(cap_entries) * sizeof(std::int32_t), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_wt, static_cast<std::size_t>(cap_entries) * sizeof(float), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_os, static_cast<std::size_t>(cap_entries) * sizeof(std::int32_t), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_cs, static_cast<std::size_t>(cap_entries) * sizeof(std::int32_t), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_ret, static_cast<std::size_t>(cap_entries) * H * sizeof(float), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_wide, static_cast<std::size_t>(M) * sizeof(std::int32_t), hipHostMallocPortable | hipHostMallocMapped), hipSuccess);
                    ASSERT_EQ(hipHostMalloc(&pe.m_ctrl, sizeof(MoEOverlayActivationEpochControl), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent), hipSuccess);
                    ASSERT_EQ(hipStreamSynchronize(pe.stream), hipSuccess);
                }

                // Run 3 scenarios: (0) dense + wide overflow + narrow->wide promotion, (1) skewed valid_empty on last peer, (2) all-empty!
                struct ScenarioData
                {
                    std::vector<std::vector<std::int32_t>> rid, off, eid, os, cs;
                    std::vector<std::vector<float>> wt;
                };
                auto buildScenario = [&](int scen) -> ScenarioData {
                    ScenarioData sd;
                    sd.rid.resize(P); sd.off.resize(P); sd.eid.resize(P); sd.os.resize(P); sd.cs.resize(P); sd.wt.resize(P);
                    const int active_phys = (scen == 2) ? 0 : (scen == 1 ? std::max(2, M - 3) : M);
                    for (std::size_t p = 0u; p < P; ++p)
                    {
                        if (scen == 2 || (scen == 1 && p + 1u == P))
                        {
                            sd.off[p].push_back(0);
                            continue;
                        }
                        for (int r = 0; r < active_phys; ++r)
                        {
                            // Make some rows sparse (only subset of peers active!) and most rows dense!
                            if (r % 5 == 4 && (static_cast<std::size_t>(r) + p) % 2u == 1u)
                                continue;
                            const int lr_idx = static_cast<int>(sd.rid[p].size());
                            sd.rid[p].push_back(r);
                            sd.off[p].push_back(static_cast<std::int32_t>(sd.eid[p].size()));
                            const int slots_here = (r == 2) ? 2 : (1 + ((r + static_cast<int>(p)) % 2));
                            for (int s = 0; s < slots_here; ++s)
                            {
                                const int e = static_cast<int>((p + static_cast<std::size_t>((r + s) * P)) % static_cast<std::size_t>(E));
                                sd.eid[p].push_back(e);
                                // Row 1: wide overflow on peer 0; Row 3: moderately large per-peer so sum crosses int16!
                                float w = 0.14f + 0.05f * float(s + static_cast<int>(p));
                                if (r == 1 && p == 0u && s == 0) w = 42.0f;
                                if (r == 3 && s == 0) w = 16.0f;
                                sd.wt[p].push_back(w);
                                // Disjoint orig0 slots across peers on same row r!
                                const int orig_slot = r * K + static_cast<int>(p) * 2 + s;
                                sd.os[p].push_back(orig_slot);
                                sd.cs[p].push_back(lr_idx * K + s);
                            }
                        }
                        sd.off[p].push_back(static_cast<std::int32_t>(sd.eid[p].size()));
                    }
                    return sd;
                };

                // Helper to run all P GPUs concurrently with a chosen enable_flags (0=direct, 1=P0b, 2=P2b, 3=P0b+P2b)
                auto runAllPeers = [&](const ScenarioData &sd, std::uint32_t enable_flags, int replays,
                                       std::vector<std::int32_t> &out_reconstructed,
                                       bool verify_folded_zero) {
                    const std::uint64_t g = ++gen;
                    std::vector<hipGraph_t> graphs(P, nullptr);
                    std::vector<hipGraphExec_t> execs(P, nullptr);

                    for (std::size_t p = 0u; p < P; ++p)
                    {
                        auto &pe = peers[p];
                        ASSERT_EQ(hipSetDevice(pe.ord), hipSuccess);
                        const std::size_t lr = sd.rid[p].size();
                        const std::size_t le = sd.eid[p].size();
                        if (lr > 0u) std::memcpy(pe.m_rid, sd.rid[p].data(), lr * sizeof(std::int32_t));
                        std::memcpy(pe.m_off, sd.off[p].data(), (lr + 1u) * sizeof(std::int32_t));
                        if (le > 0u)
                        {
                            std::memcpy(pe.m_eid, sd.eid[p].data(), le * sizeof(std::int32_t));
                            std::memcpy(pe.m_wt, sd.wt[p].data(), le * sizeof(float));
                            std::memcpy(pe.m_os, sd.os[p].data(), le * sizeof(std::int32_t));
                            std::memcpy(pe.m_cs, sd.cs[p].data(), le * sizeof(std::int32_t));
                        }

                        rocm::MappedFollowerInSwitchP2PBinding p2p{};
                        if (enable_flags != 0u)
                        {
                            p2p.peer_count = static_cast<std::uint32_t>(P);
                            p2p.my_peer_id = static_cast<std::uint32_t>(p);
                            p2p.my_clique_id = static_cast<std::uint32_t>(p);
                            p2p.max_rows = static_cast<std::uint32_t>(M);
                            p2p.enable_flags = enable_flags;
                            p2p.clique_size = static_cast<std::uint32_t>(P);
                            for (std::size_t q = 0u; q < P; ++q)
                            {
                                p2p.peer_clique_ids[q] = static_cast<std::uint8_t>(q);
                                p2p.peer_slabs[q] = peers[q].d_p2p_slab;
                            }
                        }

                        MoEOverlayRoutePlacementDeviceBinding pl{};
                        pl.banks[0] = {pe.fx.runtime_dev.ptr->banks[0].overlay_route_participant, &pe.fx.runtime_dev.ptr->banks[0].epoch};
                        pl.banks[1] = {pe.fx.runtime_dev.ptr->banks[1].overlay_route_participant, &pe.fx.runtime_dev.ptr->banks[1].epoch};
                        pl.ticket = pe.d_pl_ticket;
                        pl.status = pe.d_pl_status;
                        pl.expert_count = static_cast<std::uint32_t>(E);

                        const auto wire_pol = MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles;
                        const DeviceId dev = DeviceId::rocm(pe.ord);

                        if (is_grouped)
                        {
                            rocm::MappedFollowerMoEGroupedArgs ag{};
                            ag.barrier_state = reinterpret_cast<std::uint32_t *>(pe.d_scratch + rocm::MappedFollowerGroupedScratchLayout::kBarrierOffset);
                            ag.scratch_header = reinterpret_cast<rocm::MappedFollowerGroupedHeader *>(pe.d_scratch + rocm::MappedFollowerGroupedScratchLayout::kHeaderOffset);
                            ag.scratch_hidden_q8 = pe.d_scratch + rocm::MappedFollowerGroupedScratchLayout::kHiddenQ8Offset;
                            ag.scratch_gate_partials = reinterpret_cast<float *>(pe.d_scratch + rocm::MappedFollowerGroupedScratchLayout::gatePartialsOffset(M, H));
                            ag.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(pe.d_scratch + rocm::MappedFollowerGroupedScratchLayout::rowFixed32Offset(M, H, K, F));
                            ag.dispatch_packet.packet = {pe.m_rid, pe.m_off, pe.m_eid, pe.m_wt, pe.m_os, pe.m_cs, h_shared_hid, static_cast<std::size_t>(M), static_cast<std::size_t>(cap_entries), H, K};
                            ag.dispatch_packet.placement = pl;
                            ag.dispatch_packet.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
                            ag.dispatch_packet.control = pe.m_ctrl; ag.dispatch_packet.grant = pe.d_grant;
                            ag.dispatch_packet.hidden_rows_fp32 = h_shared_hid;
                            ag.dispatch_packet.routing_indices_fp32 = pe.m_wt; ag.dispatch_packet.routing_weights_fp32 = pe.m_wt;
                            ag.dispatch_packet.active_row_count_device = pe.d_act;
                            ag.dispatch_packet.physical_rows = M; ag.dispatch_packet.stage_ordinal = 0u; ag.dispatch_packet.model_layer_index = 0;
                            ag.dispatch_packet.prefill_wire_policy = wire_pol;
                            ag.dispatch_acquire = {&pe.m_ctrl->buffers[0].dispatch_signal.value, 1u};
                            ag.return_packet.local_canonical_route_contributions_fp32 = pe.d_local_dummy;
                            ag.return_packet.dispatch = ag.dispatch_packet.packet;
                            ag.return_packet.returned = {pe.m_ret, static_cast<std::size_t>(cap_entries), H, pe.m_wide};
                            ag.return_packet.control = pe.m_ctrl; ag.return_packet.grant = pe.d_grant;
                            ag.return_packet.physical_rows = M; ag.return_packet.stage_ordinal = 0u; ag.return_packet.model_layer_index = 0;
                            ag.return_packet.prefill_wire_policy = wire_pol;
                            ag.return_publication = {&pe.m_ctrl->buffers[0].return_signal.value, 1u};
                            ag.runtime = pe.fx.runtime_dev.ptr; ag.physical_rows = M; ag.hidden_columns = H; ag.routed_columns = F; ag.experts = E; ag.top_k = K;
                            ag.gate_execution_mask = pe.fx.gate_mask; ag.down_execution_mask = pe.fx.down_mask; ag.observe_histogram = 0u;
                            ag.p2p = p2p;

                            const auto prog = rocm::prepareMappedFollowerMoEGrouped(dev, ag, g);
                            EXPECT_EQ(prog.resources.private_bytes, 0u);
                            ASSERT_EQ(hipStreamBeginCapture(pe.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
                            rocm::launchMappedFollowerMoEGrouped(prog, ag, pe.stream, g);
                            ASSERT_EQ(hipStreamEndCapture(pe.stream, &graphs[p]), hipSuccess);
                        }
                        else
                        {
                            using PL = rocm::MappedFollowerPrefillScratchLayout;
                            rocm::MappedFollowerMoEPrefillArgs ap{};
                            ap.barrier_state = reinterpret_cast<std::uint32_t *>(pe.d_scratch + PL::kBarrierOffset);
                            ap.scratch_header = reinterpret_cast<rocm::MappedFollowerPrefillHeader *>(pe.d_scratch + PL::kHeaderOffset);
                            ap.scratch_hidden_q8 = reinterpret_cast<std::int8_t *>(pe.d_scratch + PL::hiddenQ8Offset());
                            ap.scratch_hidden_sc = reinterpret_cast<float *>(pe.d_scratch + PL::hiddenScOffset(M, H));
                            ap.scratch_hidden_sm = reinterpret_cast<std::int32_t *>(pe.d_scratch + PL::hiddenSmOffset(M, H));
                            ap.scratch_act_q8 = reinterpret_cast<std::int8_t *>(pe.d_scratch + PL::actQ8Offset(M, H));
                            ap.scratch_act_sc = reinterpret_cast<float *>(pe.d_scratch + PL::actScOffset(M, H, K, F));
                            ap.scratch_act_sm = reinterpret_cast<std::int32_t *>(pe.d_scratch + PL::actSmOffset(M, H, K, F));
                            ap.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(pe.d_scratch + PL::rowFixed32Offset(M, H, K, F));
                            ap.dispatch_packet.packet = {pe.m_rid, pe.m_off, pe.m_eid, pe.m_wt, pe.m_os, pe.m_cs, h_shared_hid, static_cast<std::size_t>(M), static_cast<std::size_t>(cap_entries), H, K};
                            ap.dispatch_packet.placement = pl;
                            ap.dispatch_packet.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
                            ap.dispatch_packet.control = pe.m_ctrl; ap.dispatch_packet.grant = pe.d_grant;
                            ap.dispatch_packet.hidden_rows_fp32 = h_shared_hid;
                            ap.dispatch_packet.routing_indices_fp32 = pe.m_wt; ap.dispatch_packet.routing_weights_fp32 = pe.m_wt;
                            ap.dispatch_packet.active_row_count_device = pe.d_act;
                            ap.dispatch_packet.physical_rows = M; ap.dispatch_packet.stage_ordinal = 0u; ap.dispatch_packet.model_layer_index = 0;
                            ap.dispatch_packet.prefill_wire_policy = wire_pol;
                            ap.dispatch_acquire = {&pe.m_ctrl->buffers[0].dispatch_signal.value, 1u};
                            ap.return_packet.local_canonical_route_contributions_fp32 = pe.d_local_dummy;
                            ap.return_packet.dispatch = ap.dispatch_packet.packet;
                            ap.return_packet.returned = {pe.m_ret, static_cast<std::size_t>(cap_entries), H, pe.m_wide};
                            ap.return_packet.control = pe.m_ctrl; ap.return_packet.grant = pe.d_grant;
                            ap.return_packet.physical_rows = M; ap.return_packet.stage_ordinal = 0u; ap.return_packet.model_layer_index = 0;
                            ap.return_packet.prefill_wire_policy = wire_pol;
                            ap.return_publication = {&pe.m_ctrl->buffers[0].return_signal.value, 1u};
                            ap.runtime = pe.fx.runtime_dev.ptr; ap.physical_rows = M; ap.hidden_columns = H; ap.routed_columns = F; ap.experts = E; ap.top_k = K;
                            ap.gate_execution_mask = pe.fx.gate_mask; ap.down_execution_mask = pe.fx.down_mask; ap.observe_histogram = 0u;
                            ap.p2p = p2p;

                            const auto prog = rocm::prepareMappedFollowerMoEPrefill(dev, ap, g);
                            EXPECT_EQ(prog.resources.private_bytes, 0u);
                            ASSERT_EQ(hipStreamBeginCapture(pe.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
                            rocm::launchMappedFollowerMoEPrefill(prog, ap, pe.stream, g);
                            ASSERT_EQ(hipStreamEndCapture(pe.stream, &graphs[p]), hipSuccess);
                        }
                        std::size_t nnodes = 0u;
                        ASSERT_EQ(hipGraphGetNodes(graphs[p], nullptr, &nnodes), hipSuccess);
                        EXPECT_EQ(nnodes, 1u);
                        ASSERT_EQ(hipGraphInstantiate(&execs[p], graphs[p], nullptr, nullptr, 0), hipSuccess);
                    }

                    for (int rep = 0; rep < replays; ++rep)
                    {
                        // Reset control/grant + sentinel-fill mapped_out (0xCD) so we PROVE non-owner writes 0 bytes!
                        for (std::size_t p = 0u; p < P; ++p)
                        {
                            auto &pe = peers[p];
                            ASSERT_EQ(hipSetDevice(pe.ord), hipSuccess);
                            const std::size_t lr = sd.rid[p].size();
                            const std::size_t le = sd.eid[p].size();
                            std::memset(pe.m_ret, 0xCD, static_cast<std::size_t>(cap_entries) * H * sizeof(float));
                            for (int r = 0; r < M; ++r) pe.m_wide[r] = -1;

                            MoEOverlayActivationEpochControl hc{};
                            hc.channel.magic = kMoEOverlayActivationMagic; hc.channel.abi_version = kMoEOverlayActivationABIVersion; hc.channel.stage_count = 1u;
                            hc.channel.prefill_wire_policy = static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles);
                            hc.admission.last_generation = 1u; hc.admission.digest = kTestDigest;
                            hc.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed); hc.admission.ready_signal = 1u;
                            hc.identity.digest = kTestDigest; hc.identity.epoch_generation = 1u; hc.identity.placement_epoch_floor = 1u;
                            hc.identity.physical_rows_per_request = M; hc.identity.stage_count = 1u;
                            hc.buffers[0].dispatch_descriptor = {kTestDigest, 1u, 1u, lr, le, moeOverlayDispatchPayloadBytes(lr, le, H), 0u, 0};
                            hc.buffers[0].dispatch_signal.value = 1u;
                            *pe.m_ctrl = hc;

                            MoEOverlayActivationDeviceEpochGrant hg{};
                            hg.digest = kTestDigest; hg.generation = 1u; hg.placement_epoch = 1u; hg.stage_count = 1u; hg.physical_rows = M;
                            hg.last_consumed_stage = -1; hg.last_published_stage = -1;
                            hg.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Follower);
                            hg.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                            hg.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                            hg.graph_role = tc.role;
                            ASSERT_EQ(hipMemcpyAsync(pe.d_grant, &hg, sizeof(hg), hipMemcpyHostToDevice, pe.stream), hipSuccess);
                            ASSERT_EQ(hipStreamSynchronize(pe.stream), hipSuccess);
                        }

                        // Launch ALL P GPUs concurrently so P2P barriers proceed in lockstep!
                        const auto t0 = std::chrono::steady_clock::now();
                        for (std::size_t p = 0u; p < P; ++p)
                        {
                            ASSERT_EQ(hipSetDevice(peers[p].ord), hipSuccess);
                            ASSERT_EQ(hipGraphLaunch(execs[p], peers[p].stream), hipSuccess);
                        }
                        for (std::size_t p = 0u; p < P; ++p)
                        {
                            ASSERT_EQ(hipSetDevice(peers[p].ord), hipSuccess);
                            ASSERT_EQ(hipStreamSynchronize(peers[p].stream), hipSuccess);
                            EXPECT_EQ(peers[p].m_ctrl->buffers[0].return_signal.value, 1u)
                                << tc.name << " P=" << P << " peer=" << p << " rep=" << rep;
                        }
                        const double elapsed_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0).count();
                        if (H >= 2560 && rep + 1 == replays)
                        {
                            std::cout << "[P1-TIMING] " << tc.name << " P=" << P
                                      << " flags=" << enable_flags
                                      << " last_replay_us=" << elapsed_us << std::endl;
                        }
                    }

                    // Reconstruct exact ReturnFoldGate int32 sum per (rid, col), skipping rw == 2!
                    out_reconstructed.assign(static_cast<std::size_t>(M) * H, 0);
                    std::size_t folded_zero_rows = 0u;
                    for (std::size_t p = 0u; p < P; ++p)
                    {
                        const auto &pe = peers[p];
                        const std::size_t lr = sd.rid[p].size();
                        for (std::size_t r = 0u; r < lr; ++r)
                        {
                            const int rid = sd.rid[p][r];
                            const int beg = sd.off[p][r];
                            const int end = sd.off[p][r + 1u];
                            if (end <= beg) continue;
                            const int orig0 = sd.os[p][beg];
                            const std::int32_t rw = pe.m_wide[r];
                            if (rw == rocm::kMoEOverlayRowWideFlagFoldedIntoPeer)
                            {
                                ++folded_zero_rows;
                                // Prove non-owner wrote ZERO payload bytes (0xCD sentinel untouched)!
                                const auto *raw = reinterpret_cast<const std::uint8_t *>(pe.m_ret + std::size_t(orig0) * H);
                                EXPECT_EQ(raw[0], 0xCDu);
                                EXPECT_EQ(raw[std::size_t(H) * 2u - 1u], 0xCDu);
                                continue;
                            }
                            ASSERT_TRUE(rw == 0 || rw == 1) << "Unexpected wide_flag=" << rw;
                            const float *slot = pe.m_ret + static_cast<std::size_t>(orig0) * H;
                            for (int c = 0; c < H; ++c)
                            {
                                const std::int32_t val = (rw == 1)
                                    ? reinterpret_cast<const std::int32_t *>(slot)[c]
                                    : static_cast<std::int32_t>(reinterpret_cast<const std::int16_t *>(slot)[c]);
                                out_reconstructed[static_cast<std::size_t>(rid) * H + c] += val;
                            }
                        }
                    }
                    if (verify_folded_zero)
                        EXPECT_GT(folded_zero_rows, 0u) << tc.name << " P=" << P << " expected in-switch folded rows!";

                    for (std::size_t p = 0u; p < P; ++p)
                    {
                        ASSERT_EQ(hipSetDevice(peers[p].ord), hipSuccess);
                        EXPECT_EQ(hipGraphExecDestroy(execs[p]), hipSuccess);
                        EXPECT_EQ(hipGraphDestroy(graphs[p]), hipSuccess);
                    }
                };

                for (int scen = 0; scen < 3; ++scen)
                {
                    const auto sd = buildScenario(scen);
                    const int warm_reps = (scen == 0 && H >= 2560) ? 3 : 1;
                    std::vector<std::int32_t> ref_sum, p0b_sum, p2b_sum, full_sum;
                    runAllPeers(sd, /*enable_flags=*/0u, warm_reps, ref_sum, false);
                    runAllPeers(sd, rocm::kMappedFollowerP2PEnableBroadcast, warm_reps, p0b_sum, false);
                    EXPECT_EQ(std::memcmp(ref_sum.data(), p0b_sum.data(), ref_sum.size() * sizeof(std::int32_t)), 0)
                        << tc.name << " P=" << P << " scen=" << scen << " P0b mismatch";
                    runAllPeers(sd, rocm::kMappedFollowerP2PEnableReturnFold, warm_reps, p2b_sum, scen == 0);
                    EXPECT_EQ(std::memcmp(ref_sum.data(), p2b_sum.data(), ref_sum.size() * sizeof(std::int32_t)), 0)
                        << tc.name << " P=" << P << " scen=" << scen << " P2b mismatch";
                    runAllPeers(sd, rocm::kMappedFollowerP2PEnableBroadcast | rocm::kMappedFollowerP2PEnableReturnFold,
                                /*replays=*/5, full_sum, scen == 0);
                    EXPECT_EQ(std::memcmp(ref_sum.data(), full_sum.data(), ref_sum.size() * sizeof(std::int32_t)), 0)
                        << tc.name << " P=" << P << " scen=" << scen << " Full Pillar-1 P0b+P2b mismatch";
                }

                for (std::size_t p = 0u; p < P; ++p)
                {
                    auto &pe = peers[p];
                    ASSERT_EQ(hipSetDevice(pe.ord), hipSuccess);
                    (void)hipFree(pe.d_scratch);
                    (void)hipFree(pe.d_p2p_slab);
                    (void)hipFree(pe.d_local_dummy);
                    (void)hipFree(pe.d_act);
                    (void)hipFree(pe.d_pl_ticket);
                    (void)hipFree(pe.d_pl_status);
                    (void)hipFree(pe.d_grant);
                    (void)hipHostFree(pe.m_rid);
                    (void)hipHostFree(pe.m_off);
                    (void)hipHostFree(pe.m_eid);
                    (void)hipHostFree(pe.m_wt);
                    (void)hipHostFree(pe.m_os);
                    (void)hipHostFree(pe.m_cs);
                    (void)hipHostFree(pe.m_ret);
                    (void)hipHostFree(pe.m_wide);
                    (void)hipHostFree(pe.m_ctrl);
                    (void)hipStreamDestroy(pe.stream);
                }
                (void)hipHostFree(h_shared_hid);
            }
        }
        ASSERT_EQ(hipSetDevice(kDev), hipSuccess);
    }

    /**
     * @brief ProductionTestPreflight regression for 1024-thread Compact8 (`M=2..8`,
     *        `H=2560, R=320, E=512, top_k=10, Fr=Fs=160, Q8_0`, 440 local / 72 remote):
     *        verifies 0-ULP equivalence vs M=1 serial `M1-1024`, `compact_route_slots`
     *        exactness in `packDispatchMetadataCompact8StageNInline`, dynamic Phase-6
     *        claiming (`n_active > 43`), `live=0,2,5,8`, and follower (`no-dispatch`) mode.
     */
    TEST_F(ROCmTieredOverlayMegakernelReplayTest,
           MappedGroupedVerifierHCFFN_Compact8TP4Q8_0ULPVsM1_AndInlineDispatchPack)
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(kDev);
        if (llaminar2::rocmHardwareArchMajor(hw) != 9 || hw.native_wave_width != 64 || hw.compute_units != 60)
            GTEST_SKIP() << "Compact8 TP=4 Q8_0 56-CU kernel targets 60-CU GFX9 (MI50)";

        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int K = 10;
        constexpr int Fr = 160;
        constexpr int Fs = 160;
        constexpr int M_cap = 8;
        constexpr int kRemotePart = 5;

        // Share 4 distinct prepared Q8_0 expert triples across 512 logical experts (fast setup, full 512-expert routing).
        std::vector<PreparedMatrix> g_pool, u_pool, d_pool;
        for (int p = 0; p < 4; ++p)
        {
            g_pool.push_back(prepareMatrix("Q8_0", Fr, H, 9100u + p * 3u + 0u, dev, "c8_g" + std::to_string(p)));
            u_pool.push_back(prepareMatrix("Q8_0", Fr, H, 9100u + p * 3u + 1u, dev, "c8_u" + std::to_string(p)));
            d_pool.push_back(prepareMatrix("Q8_0", H, Fr, 9100u + p * 3u + 2u, dev, "c8_d" + std::to_string(p)));
        }
        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 9201u, dev, "c8_hcdn");
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 9202u, dev, "c8_hcup");
        auto hc_inj_q8 = prepareMatrix("Q8_0", 4, 4 * H, 9206u, dev, "c8_hcinj");
        auto sh_g = prepareMatrix("Q8_0", Fs, H, 9203u, dev, "c8_shg");
        auto sh_u = prepareMatrix("Q8_0", Fs, H, 9204u, dev, "c8_shu");
        auto sh_d = prepareMatrix("Q8_0", H, Fs, 9205u, dev, "c8_shd");

        DeviceBuf<std::int32_t> rt_ids(M_cap * K), rt_part(M_cap * K);
        DeviceBuf<float> rt_wts(M_cap * K);
        DeviceBuf<DeviceMoELayerRuntime> rt_dev(1u);
        const auto orig_shard = makeTestIntermediateShardBinding(E, H, Fr);

        std::vector<std::uint8_t> local_mask(E, 0u);
        std::vector<std::int32_t> route_parts(E, 0);
        DeviceMoELayerRuntime host_rt{};
        std::memset(&host_rt, 0, sizeof(host_rt));
        host_rt.active_bank = 0u;
        host_rt.active_epoch = 7u;
        host_rt.expert_count = E;
        host_rt.top_k = K;
        host_rt.participant_id = 0u;
        host_rt.route_expert_ids = rt_ids.ptr;
        host_rt.route_weights = rt_wts.ptr;
        host_rt.route_participant_ids = rt_part.ptr;
        host_rt.intermediate_shard = orig_shard;
        host_rt.banks[0].epoch = 7u;
        host_rt.banks[0].expert_count = E;
        constexpr std::uint64_t kHistCanary = 0xDEADBEEF12345678ULL;
        for (int i = 0; i < 64; ++i)
            host_rt.decode_histogram[i] = kHistCanary;
        const std::uint32_t local_flags = toMoEExpertFlags(
            DeviceMoEExpertFlags::Valid | DeviceMoEExpertFlags::Resident | DeviceMoEExpertFlags::LocalCompute);
        for (int e = 0; e < E; ++e)
        {
            const bool is_local = (e < 440);
            local_mask[e] = is_local ? 1u : 0u;
            host_rt.banks[0].local_compute_mask[e] = is_local ? 1u : 0u;
            const std::int32_t word = is_local
                ? orig_shard.target().cohortTarget()
                : MoEOverlayRouteTarget::whole(kRemotePart).word();
            host_rt.banks[0].overlay_route_participant[e] = word;
            route_parts[e] = word;
            auto &ev = host_rt.banks[0].experts[e];
            ev.logical_expert_id = e;
            ev.local_slot = is_local ? e : -1;
            ev.owner_participant = -1;
            ev.weight_format = DeviceMoEWeightFormat::NativeQuantised;
            ev.projection_set = DeviceMoEProjectionSet::IntermediateShard;
            ev.flags = is_local ? local_flags : 0u;
            ev.gate = g_pool[e & 3].desc;
            ev.up = u_pool[e & 3].desc;
            ev.down = d_pool[e & 3].desc;
        }
        rt_dev.uploadScalar(host_rt, st.stream);

        const auto h_res = makeDeterministicFloats(std::size_t(M_cap) * 4u * H, 9301u, 0.4f);
        const auto h_blk = makeDeterministicFloats(std::size_t(M_cap) * H, 9302u, 0.3f);
        const auto h_gates = makeDeterministicFloats(std::size_t(M_cap) * 4u, 9303u, 0.25f);
        const auto h_gain = makeDeterministicFloats(4u * H, 9304u, 1.0f);
        const auto h_inj_w = makeDeterministicFloats(4u * 4u * H, 9305u, 0.05f);
        const auto h_rw_f32 = makeDeterministicFloats(std::size_t(E) * H, 9306u, 0.2f);
        const auto h_rw_f16 = floatToFp16Bits(h_rw_f32);

        DeviceBuf<float> d_gain(4u * H), d_inj_w(4u * 4u * H), d_rw_f32(std::size_t(E) * H);
        DeviceBuf<std::uint16_t> d_rw_f16(std::size_t(E) * H);
        d_gain.upload(h_gain, st.stream);
        d_inj_w.upload(h_inj_w, st.stream);
        d_rw_f32.upload(h_rw_f32, st.stream);
        d_rw_f16.upload(h_rw_f16, st.stream);

        const std::uint32_t q8_mask = nativeQuantisedCodebookMaskBit(g_pool[0].desc.codebook_id);
        rocm::ResidentMoEFFNExecutionMasks exec{q8_mask, q8_mask, q8_mask, q8_mask};

        auto fillArgs = [&](rocm::MappedGroupedVerifierHCFFNArgs &a, int cap, bool router_fp16, bool inj_q8) {
            a.row_capacity = cap;
            a.hc.hidden = H;
            a.hc.low_rank = R;
            a.hc.hc_eps = 1e-6f;
            a.hc.has_previous_write = true;
            a.hc.norm_gain = d_gain.ptr;
            if (inj_q8)
            {
                a.hc.injection.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
                a.hc.injection.quantised = hc_inj_q8.desc;
                a.hc.injection.n = 4;
                a.hc.injection.k = 4 * H;
                a.hc.injection.k_partitions = 16;
            }
            else
            {
                a.hc.injection.encoding = rocm::grouped_verifier::WeightEncoding::FP32;
                a.hc.injection.floating_weights = d_inj_w.ptr;
                a.hc.injection.n = 4;
                a.hc.injection.k = 4 * H;
                a.hc.injection.k_partitions = 1;
            }
            a.hc.hc_down.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
            a.hc.hc_down.quantised = hc_dn.desc;
            a.hc.hc_down.n = R;
            a.hc.hc_down.k = 4 * H;
            a.hc.hc_down.k_partitions = 16;
            a.hc.hc_up.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
            a.hc.hc_up.quantised = hc_up.desc;
            a.hc.hc_up.n = 4 * H;
            a.hc.hc_up.k = R;
            a.hc.hc_up.k_partitions = 1;
            a.runtime = rt_dev.ptr;
            a.original = orig_shard;
            a.intermediate_shard_runtime = true;
            a.route_partials_unweighted = true;
            a.router_weights = router_fp16 ? static_cast<const void *>(d_rw_f16.ptr)
                                           : static_cast<const void *>(d_rw_f32.ptr);
            a.router_weight_type = router_fp16 ? rocm::MappedGroupedRouterWeightType::FP16
                                               : rocm::MappedGroupedRouterWeightType::FP32;
            a.experts = E;
            a.top_k = K;
            a.normalize_router_weights = true;
            a.observe_histogram = false;
            a.routed_columns = Fr;
            a.shared_columns = Fs;
            a.shared_gate = sh_g.desc;
            a.shared_up = sh_u.desc;
            a.shared_down = sh_d.desc;
            a.execution = exec;
            a.routed_gate_policy = rocm::ResidentMoEPartitionPolicy{16u};
            a.shared_gate_policy = rocm::ResidentMoEPartitionPolicy{16u};
            a.routed_down_policy = rocm::ResidentMoEPartitionPolicy{5u};
            a.shared_down_policy = rocm::ResidentMoEPartitionPolicy{5u};
        };

        std::uint64_t gen = 9400u;
        struct Variant { bool router_fp16; bool inj_q8; const char *label; };
        for (const Variant v : {
                 Variant{true, true, "RouterFP16_InjQ8"},
                 Variant{true, false, "RouterFP16_InjFP32"},
                 Variant{false, true, "RouterFP32_InjQ8"}})
        {
            const bool router_fp16 = v.router_fp16;
            const bool inj_q8 = v.inj_q8;
            SCOPED_TRACE(v.label);

            // M=1 serial reference (M1-1024)
            std::vector<float> ref_ij(std::size_t(M_cap) * 4u);
            std::vector<float> ref_mx(std::size_t(M_cap) * H), ref_ri(std::size_t(M_cap) * K);
            std::vector<float> ref_rw(std::size_t(M_cap) * K), ref_rc(std::size_t(M_cap) * K * H), ref_sh(std::size_t(M_cap) * H);
            {
                const std::size_t sb1 = rocm::mappedGroupedVerifierHCFFNScratchBytes(1, H, R, E, K, Fr, Fs);
                DeviceBuf<std::uint8_t> d_sc1(sb1);
                DeviceBuf<float> d_res1(4u * H), d_blk1(H), d_gt1(4u), d_tr1(4u * H), d_nm1(4u * H);
                DeviceBuf<float> d_ij1(4u), d_rd1(R), d_ac1(R), d_rl1(4u * H), d_mx1(H);
                DeviceBuf<float> d_ri1(K), d_rw1(K), d_rc1(std::size_t(K) * H), d_sh1(H);
                rocm::MappedGroupedVerifierHCFFNArgs a1{};
                fillArgs(a1, 1, router_fp16, inj_q8);
                a1.scratch = d_sc1.ptr; a1.scratch_bytes = sb1;
                a1.hc.prev_write_residual = d_res1.ptr; a1.hc.prev_write_block = d_blk1.ptr;
                a1.hc.prev_write_gates = d_gt1.ptr; a1.hc.trunk_out = d_tr1.ptr;
                a1.hc.normalized_out = d_nm1.ptr; a1.hc.injection_out = d_ij1.ptr;
                a1.hc.raw_down_out = d_rd1.ptr; a1.hc.activated_down_out = d_ac1.ptr;
                a1.hc.read_logits_out = d_rl1.ptr; a1.hc.mixed_out = d_mx1.ptr;
                a1.router_indices = d_ri1.ptr; a1.router_weights_output = d_rw1.ptr;
                a1.route_contributions = d_rc1.ptr; a1.shared_output = d_sh1.ptr;
                const std::uint64_t g1 = ++gen;
                const auto p1 = rocm::prepareMappedGroupedVerifierHCFFN(dev, a1, g1);
                ASSERT_EQ(p1.block_threads, 1024u);
                ASSERT_EQ(p1.grid, 56u);
                for (int r = 0; r < M_cap; ++r)
                {
                    d_sc1.zero(st.stream);
                    d_res1.upload(std::vector<float>(h_res.begin() + std::size_t(r) * 4u * H,
                                                     h_res.begin() + std::size_t(r + 1) * 4u * H), st.stream);
                    d_blk1.upload(std::vector<float>(h_blk.begin() + std::size_t(r) * H,
                                                     h_blk.begin() + std::size_t(r + 1) * H), st.stream);
                    d_gt1.upload(std::vector<float>(h_gates.begin() + std::size_t(r) * 4u,
                                                    h_gates.begin() + std::size_t(r + 1) * 4u), st.stream);
                    d_ij1.upload(std::vector<float>(4u, std::numeric_limits<float>::quiet_NaN()), st.stream);
                    rocm::launchMappedGroupedVerifierHCFFN(p1, a1, st.stream, g1);
                    ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                    const auto ij = d_ij1.download(st.stream);
                    const auto mx = d_mx1.download(st.stream);
                    const auto ri = d_ri1.download(st.stream);
                    const auto rw = d_rw1.download(st.stream);
                    const auto rc = d_rc1.download(st.stream);
                    const auto sh = d_sh1.download(st.stream);
                    std::copy(ij.begin(), ij.end(), ref_ij.begin() + std::size_t(r) * 4u);
                    std::copy(mx.begin(), mx.end(), ref_mx.begin() + std::size_t(r) * H);
                    std::copy(ri.begin(), ri.end(), ref_ri.begin() + std::size_t(r) * K);
                    std::copy(rw.begin(), rw.end(), ref_rw.begin() + std::size_t(r) * K);
                    std::copy(rc.begin(), rc.end(), ref_rc.begin() + std::size_t(r) * K * H);
                    std::copy(sh.begin(), sh.end(), ref_sh.begin() + std::size_t(r) * H);
                }
            }

            // Compact8 M_cap=8 + inline Stage-1 dispatch pack (`compact_route_slots` verification!)
            const std::size_t sb = rocm::mappedGroupedVerifierHCFFNScratchBytes(M_cap, H, R, E, K, Fr, Fs);
            DeviceBuf<std::uint8_t> d_sc(sb);
            DeviceBuf<std::int32_t> d_live(1u);
            DeviceBuf<float> d_res(std::size_t(M_cap) * 4u * H), d_blk(std::size_t(M_cap) * H), d_gt(std::size_t(M_cap) * 4u);
            DeviceBuf<float> d_tr(std::size_t(M_cap) * 4u * H), d_nm(std::size_t(M_cap) * 4u * H);
            DeviceBuf<float> d_ij(std::size_t(M_cap) * 4u), d_rd(std::size_t(M_cap) * R), d_ac(std::size_t(M_cap) * R);
            DeviceBuf<float> d_rl(std::size_t(M_cap) * 4u * H), d_mx(std::size_t(M_cap) * H);
            DeviceBuf<float> d_ri(std::size_t(M_cap) * K), d_rw(std::size_t(M_cap) * K);
            DeviceBuf<float> d_rc(std::size_t(M_cap) * K * H), d_sh(std::size_t(M_cap) * H);
            d_res.upload(h_res, st.stream);
            d_blk.upload(h_blk, st.stream);
            d_gt.upload(h_gates, st.stream);

            // Stage-1 inline dispatch pack buffers targeting kRemotePart (experts 440..511)
            DeviceBuf<DeviceMoEOverlayEpochTicket> d_pticket(1u);
            DeviceBuf<std::uint32_t> d_pepoch(1u);
            DeviceBuf<std::int32_t> d_pparts(E);
            DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl(1u);
            DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant(1u);
            DeviceBuf<std::int32_t> d_pkt_rids(M_cap), d_pkt_off(M_cap + 1), d_pkt_eids(M_cap * K);
            DeviceBuf<std::int32_t> d_pkt_oslot(M_cap * K), d_pkt_cslot(M_cap * K);
            DeviceBuf<float> d_pkt_wts(M_cap * K), d_pkt_hid(std::size_t(M_cap) * H);
            DeviceBuf<std::uint64_t> d_sig(1u);
            DeviceBuf<rfg::MappedOverlayDispatchBatchLane> d_lane(1u);

            d_pticket.uploadScalar(DeviceMoEOverlayEpochTicket{.epoch = 7u, .selector = (1u << 1u) | 0u}, st.stream);
            d_pepoch.uploadScalar(7, st.stream);
            d_pparts.upload(route_parts, st.stream);

            auto resetStage1Grant = [&]() {
                MoEOverlayActivationEpochControl hc_ctrl{};
                std::memset(&hc_ctrl, 0, sizeof(hc_ctrl));
                d_ctrl.uploadScalar(hc_ctrl, st.stream);
                MoEOverlayActivationDeviceEpochGrant g{};
                std::memset(&g, 0, sizeof(g));
                g.digest = MoEOverlayActivationDigest{11u, 22u};
                g.generation = 1u;
                g.placement_epoch = 7u;
                g.stage_count = 4u;
                g.physical_rows = M_cap;
                g.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Continuation);
                g.graph_role = MoEOverlayInferenceGraphRole::MTPGroupedVerifier;
                g.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                g.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                g.last_published_stage = 0;
                g.last_consumed_stage = 0;
                d_grant.uploadScalar(g, st.stream);
                d_sig.zero(st.stream);
                d_pkt_cslot.upload(std::vector<std::int32_t>(M_cap * K, -99), st.stream);
            };

            rfg::MappedOverlayDispatchBatchLane lane{};
            std::memset(&lane, 0, sizeof(lane));
            lane.pack.control = d_ctrl.ptr;
            lane.pack.grant = d_grant.ptr;
            lane.pack.placement.ticket = d_pticket.ptr;
            lane.pack.placement.expert_count = E;
            lane.pack.placement.banks[0].epoch = d_pepoch.ptr;
            lane.pack.placement.banks[0].route_participants = d_pparts.ptr;
            lane.pack.route_expert_ids_fp32 = d_ri.ptr;
            lane.pack.route_weights = d_rw.ptr;
            lane.pack.hidden_rows_fp32 = d_mx.ptr;
            lane.pack.active_row_count_device = d_live.ptr;
            lane.pack.physical_rows = M_cap;
            lane.pack.stage_ordinal = 1u;
            lane.pack.model_layer_index = 1u;
            lane.pack.target_participant_id = kRemotePart;
            lane.pack.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::CompactRows;
            lane.pack.packet.row_ids = d_pkt_rids.ptr;
            lane.pack.packet.entry_offsets = d_pkt_off.ptr;
            lane.pack.packet.expert_ids = d_pkt_eids.ptr;
            lane.pack.packet.route_weights = d_pkt_wts.ptr;
            lane.pack.packet.original_route_slots = d_pkt_oslot.ptr;
            lane.pack.packet.compact_route_slots = d_pkt_cslot.ptr;
            lane.pack.packet.hidden_rows_fp32 = d_pkt_hid.ptr;
            lane.pack.packet.row_capacity = M_cap;
            lane.pack.packet.entry_capacity = M_cap * K;
            lane.pack.packet.top_k = K;
            lane.pack.packet.d_model = H;
            lane.publish.signal = d_sig.ptr;
            lane.publish.value = 1u;
            d_lane.uploadScalar(lane, st.stream);

            rocm::MappedGroupedVerifierHCFFNArgs ag{};
            fillArgs(ag, M_cap, router_fp16, inj_q8);
            ag.scratch = d_sc.ptr; ag.scratch_bytes = sb;
            ag.live_rows = d_live.ptr;
            ag.hc.prev_write_residual = d_res.ptr; ag.hc.prev_write_block = d_blk.ptr;
            ag.hc.prev_write_gates = d_gt.ptr; ag.hc.trunk_out = d_tr.ptr;
            ag.hc.normalized_out = d_nm.ptr; ag.hc.injection_out = d_ij.ptr;
            ag.hc.raw_down_out = d_rd.ptr; ag.hc.activated_down_out = d_ac.ptr;
            ag.hc.read_logits_out = d_rl.ptr; ag.hc.mixed_out = d_mx.ptr;
            ag.router_indices = d_ri.ptr; ag.router_weights_output = d_rw.ptr;
            ag.route_contributions = d_rc.ptr; ag.shared_output = d_sh.ptr;
            ag.dispatch_batch_lanes = d_lane.ptr;
            ag.dispatch_batch_lane_count = 1u;

            const std::uint64_t gg = ++gen;
            const auto prog = rocm::prepareMappedGroupedVerifierHCFFN(dev, ag, gg, /*dispatch_batch_is_stage0=*/false);
            ASSERT_EQ(prog.block_threads, 1024u);
            ASSERT_EQ(prog.grid, 56u);
            ASSERT_TRUE(prog.handles_inline_dispatch_batch);

            for (const int live_rows : {8, 5, 2, 0})
            {
                SCOPED_TRACE("live=" + std::to_string(live_rows));
                resetStage1Grant();
                d_sc.zero(st.stream);
                d_ij.upload(std::vector<float>(std::size_t(M_cap) * 4u, std::numeric_limits<float>::quiet_NaN()), st.stream);
                d_rc.zero(st.stream);
                d_sh.zero(st.stream);
                d_live.uploadScalar(live_rows, st.stream);
                ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

                captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
                    rocm::launchMappedGroupedVerifierHCFFN(prog, ag, st.stream, gg);
                });

                const auto got_ij = d_ij.download(st.stream);
                const auto got_rc = d_rc.download(st.stream);
                const auto got_sh = d_sh.download(st.stream);
                if (live_rows > 0)
                {
                    EXPECT_EQ(countBitDiffs(
                        std::vector<float>(got_ij.begin(), got_ij.begin() + std::size_t(live_rows) * 4u),
                        std::vector<float>(ref_ij.begin(), ref_ij.begin() + std::size_t(live_rows) * 4u)), 0u)
                        << "Compact8 hc.injection_out mismatch vs M1-1024 (NaN poison caught missing Q8/FP32 injection!)";
                    EXPECT_EQ(countBitDiffs(
                        std::vector<float>(got_rc.begin(), got_rc.begin() + std::size_t(live_rows) * K * H),
                        std::vector<float>(ref_rc.begin(), ref_rc.begin() + std::size_t(live_rows) * K * H)), 0u);
                    EXPECT_EQ(countBitDiffs(
                        std::vector<float>(got_sh.begin(), got_sh.begin() + std::size_t(live_rows) * H),
                        std::vector<float>(ref_sh.begin(), ref_sh.begin() + std::size_t(live_rows) * H)), 0u);
                }
                // Verify tail rows are exact 0.0f
                for (std::size_t i = std::size_t(live_rows) * K * H; i < got_rc.size(); ++i)
                    ASSERT_EQ(got_rc[i], 0.0f);

                // Verify Compact8 never overflows topk_expert_ids[16]/topk_weights[16] into decode_histogram
                const auto after_rt = rt_dev.downloadScalar(st.stream);
                for (int i = 0; i < 64; ++i)
                    ASSERT_EQ(after_rt.decode_histogram[i], kHistCanary)
                        << "Compact8 overflowed DeviceMoELayerRuntime::topk_* into decode_histogram[" << i << "]";

                // Verify inline Stage-1 dispatch pack (`compact_route_slots` exactness!)
                EXPECT_EQ(d_sig.downloadScalar(st.stream), 1u);
                const auto got_grant = d_grant.downloadScalar(st.stream);
                EXPECT_EQ(got_grant.state, static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active));
                EXPECT_EQ(got_grant.last_published_stage, 1);

                std::vector<std::int32_t> exp_rids, exp_off{0}, exp_eids, exp_oslot, exp_cslot;
                for (int r = 0; r < live_rows; ++r)
                {
                    int local_r_idx = 0;
                    for (int k = 0; k < K; ++k)
                    {
                        const int slot = r * K + k;
                        const int eid = static_cast<int>(ref_ri[slot]);
                        if (eid >= 440)
                        {
                            exp_eids.push_back(eid);
                            exp_oslot.push_back(slot);
                            exp_cslot.push_back(static_cast<int>(exp_rids.size()) * K + local_r_idx);
                            ++local_r_idx;
                        }
                    }
                    if (local_r_idx > 0)
                    {
                        exp_rids.push_back(r);
                        exp_off.push_back(static_cast<int>(exp_eids.size()));
                    }
                }
                EXPECT_EQ(got_grant.live_rows, exp_rids.size());
                EXPECT_EQ(got_grant.live_entries, exp_eids.size());
                const auto got_rids = d_pkt_rids.download(st.stream);
                const auto got_off = d_pkt_off.download(st.stream);
                const auto got_eids = d_pkt_eids.download(st.stream);
                const auto got_oslot = d_pkt_oslot.download(st.stream);
                const auto got_cslot = d_pkt_cslot.download(st.stream);
                const auto got_hid = d_pkt_hid.download(st.stream);
                for (std::size_t i = 0; i < exp_rids.size(); ++i)
                {
                    EXPECT_EQ(got_rids[i], exp_rids[i]);
                    EXPECT_EQ(got_off[i + 1], exp_off[i + 1]);
                    EXPECT_EQ(countBitDiffs(
                        std::vector<float>(got_hid.begin() + i * H, got_hid.begin() + (i + 1) * H),
                        std::vector<float>(ref_mx.begin() + std::size_t(exp_rids[i]) * H,
                                           ref_mx.begin() + std::size_t(exp_rids[i] + 1) * H)), 0u);
                }
                for (std::size_t i = 0; i < exp_eids.size(); ++i)
                {
                    EXPECT_EQ(got_eids[i], exp_eids[i]);
                    EXPECT_EQ(got_oslot[i], exp_oslot[i]);
                    EXPECT_EQ(got_cslot[i], exp_cslot[i]);
                }
            }
        }
    }

    /**
     * @brief ProductionTestPreflight regression for Wave 5g-1b 256-thread block-parallel +
     *        LDS-coalesced inline Stage-N prefill dispatch pack inside `ROCmRetainedPrefillHCFFN`
     *        across multi-chunk (>64 rows) boundaries, partial live rows, zero live rows, and replay.
     */
    TEST_F(ROCmTieredOverlayMegakernelReplayTest,
           MappedRetainedPrefillHCFFN_StageNInlineDispatchPack_MultiChunk_BitExact)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int M_cap = 130; // Spans 3 x 64-row inline dispatch chunks (64 + 64 + 2)
        constexpr int H = 256;
        constexpr int R = 64;
        constexpr int E = 16;
        constexpr int K = 4;
        constexpr int Fr = 64;
        constexpr int Fs = 64;
        constexpr int kRemotePart = 1;

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[3] = 0u;
        local_mask[11] = 0u;
        auto fx = buildRuntimeExpertFixture(dev, st.stream, E, K, H, Fr, M_cap, {"Q8_0"}, {"Q8_0"}, local_mask, true, 9601u);
        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 9701u, dev, "pfd_hcdn");
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 9702u, dev, "pfd_hcup");
        auto sh_g = prepareMatrix("Q8_0", Fs, H, 9703u, dev, "pfd_shg");
        auto sh_u = prepareMatrix("Q8_0", Fs, H, 9704u, dev, "pfd_shu");
        auto sh_d = prepareMatrix("Q8_0", H, Fs, 9705u, dev, "pfd_shd");

        const auto h_res = makeDeterministicFloats(std::size_t(M_cap) * 4u * H, 9801u, 0.5f);
        const auto h_blk = makeDeterministicFloats(std::size_t(M_cap) * H, 9802u, 0.4f);
        const auto h_gates = makeDeterministicFloats(std::size_t(M_cap) * 4u, 9803u, 0.3f);
        const auto h_gain = makeDeterministicFloats(4u * H, 9804u, 1.0f);
        const auto h_rw_f32 = makeDeterministicFloats(std::size_t(E) * H, 9805u, 0.25f);

        const std::size_t sb = pf::retainedROCmPrefillHCFFNScratchBytes(M_cap, H, R, E, K, Fr, Fs);
        DeviceBuf<std::uint8_t> d_sc(sb);
        DeviceBuf<float> d_res(std::size_t(M_cap) * 4u * H), d_blk(std::size_t(M_cap) * H), d_gt(std::size_t(M_cap) * 4u);
        DeviceBuf<float> d_tr(std::size_t(M_cap) * 4u * H), d_gain(4u * H), d_nm(std::size_t(M_cap) * 4u * H);
        DeviceBuf<float> d_rd(std::size_t(M_cap) * R), d_ac(std::size_t(M_cap) * R), d_rl(std::size_t(M_cap) * 4u * H), d_mx(std::size_t(M_cap) * H);
        DeviceBuf<float> d_rw_w(std::size_t(E) * H), d_ri(std::size_t(M_cap) * K), d_rw(std::size_t(M_cap) * K);
        DeviceBuf<float> d_rc(std::size_t(M_cap) * K * H), d_sh(std::size_t(M_cap) * H);
        DeviceBuf<std::int32_t> d_live(1u);

        DeviceBuf<DeviceMoEOverlayEpochTicket> d_pticket(1u);
        DeviceBuf<std::uint32_t> d_pepoch(1u);
        DeviceBuf<std::int32_t> d_pparts(E);
        DeviceBuf<MoEOverlayActivationEpochControl> d_ctrl(1u);
        DeviceBuf<MoEOverlayActivationDeviceEpochGrant> d_grant(1u);
        DeviceBuf<std::int32_t> d_pkt_rids(M_cap), d_pkt_off(M_cap + 1), d_pkt_eids(M_cap * K);
        DeviceBuf<std::int32_t> d_pkt_oslot(M_cap * K), d_pkt_cslot(M_cap * K);
        DeviceBuf<float> d_pkt_wts(M_cap * K), d_pkt_hid(std::size_t(M_cap) * H);
        DeviceBuf<std::uint64_t> d_sig(1u);
        DeviceBuf<rfg::MappedOverlayDispatchBatchLane> d_lane(1u);

        std::vector<std::int32_t> route_parts(E);
        for (int e = 0; e < E; ++e)
            route_parts[e] = local_mask[e] ? fx.original_shard.target().cohortTarget()
                                           : MoEOverlayRouteTarget::whole(kRemotePart).word();
        d_pticket.uploadScalar(DeviceMoEOverlayEpochTicket{.epoch = 1u, .selector = (1u << 1u) | 0u}, st.stream);
        d_pepoch.uploadScalar(1, st.stream);
        d_pparts.upload(route_parts, st.stream);
        d_res.upload(h_res, st.stream);
        d_blk.upload(h_blk, st.stream);
        d_gt.upload(h_gates, st.stream);
        d_gain.upload(h_gain, st.stream);
        d_rw_w.upload(h_rw_f32, st.stream);

        rfg::MappedOverlayDispatchBatchLane lane{};
        std::memset(&lane, 0, sizeof(lane));
        lane.pack.control = d_ctrl.ptr;
        lane.pack.grant = d_grant.ptr;
        lane.pack.placement.ticket = d_pticket.ptr;
        lane.pack.placement.expert_count = E;
        lane.pack.placement.banks[0].epoch = d_pepoch.ptr;
        lane.pack.placement.banks[0].route_participants = d_pparts.ptr;
        lane.pack.route_expert_ids_fp32 = d_ri.ptr;
        lane.pack.route_weights = d_rw.ptr;
        lane.pack.hidden_rows_fp32 = d_mx.ptr;
        lane.pack.active_row_count_device = d_live.ptr;
        lane.pack.physical_rows = M_cap;
        lane.pack.stage_ordinal = 1u;
        lane.pack.model_layer_index = 1u;
        lane.pack.target_participant_id = kRemotePart;
        lane.pack.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::CompactRows;
        lane.pack.packet.row_ids = d_pkt_rids.ptr;
        lane.pack.packet.entry_offsets = d_pkt_off.ptr;
        lane.pack.packet.expert_ids = d_pkt_eids.ptr;
        lane.pack.packet.route_weights = d_pkt_wts.ptr;
        lane.pack.packet.original_route_slots = d_pkt_oslot.ptr;
        lane.pack.packet.compact_route_slots = d_pkt_cslot.ptr;
        lane.pack.packet.hidden_rows_fp32 = d_pkt_hid.ptr;
        lane.pack.packet.row_capacity = M_cap;
        lane.pack.packet.entry_capacity = M_cap * K;
        lane.pack.packet.top_k = K;
        lane.pack.packet.d_model = H;
        lane.publish.signal = d_sig.ptr;
        lane.publish.value = 1u;
        d_lane.uploadScalar(lane, st.stream);

        auto toPfOp = [](const DeviceNativeQuantisedMatrixDesc &d, int n, int k) {
            pf::MatrixOperand op{};
            op.encoding = pf::WeightEncoding::NativeQuantised;
            op.quantised = d; op.n = n; op.k = k;
            return op;
        };
        pf::PrefillHCFFNInvocation inv{};
        inv.row_capacity = M_cap;
        inv.live_rows = d_live.ptr;
        inv.hidden = H;
        inv.low_rank = R;
        inv.num_experts = E;
        inv.top_k = K;
        inv.routed_intermediate = Fr;
        inv.shared_intermediate = Fs;
        inv.hc_eps = 1e-6f;
        inv.norm_topk_prob = true;
        inv.has_previous_write = true;
        inv.prev_write_residual = d_res.ptr;
        inv.prev_write_block = d_blk.ptr;
        inv.prev_write_gates = d_gt.ptr;
        inv.trunk_out = d_tr.ptr;
        inv.hc_norm_gain = d_gain.ptr;
        inv.hc_normalized_out = d_nm.ptr;
        inv.hc_down = toPfOp(hc_dn.desc, R, 4 * H);
        inv.hc_raw_down_out = d_rd.ptr;
        inv.hc_activated_down_out = d_ac.ptr;
        inv.hc_up = toPfOp(hc_up.desc, 4 * H, R);
        inv.hc_read_logits_out = d_rl.ptr;
        inv.hc_mixed_out = d_mx.ptr;
        inv.router_weights.encoding = pf::WeightEncoding::FP32;
        inv.router_weights.floating_weights = d_rw_w.ptr;
        inv.router_weights.n = E; inv.router_weights.k = H;
        inv.routing_indices_out = d_ri.ptr;
        inv.routing_weights_out = d_rw.ptr;
        inv.shared_gate = toPfOp(sh_g.desc, Fs, H);
        inv.shared_up = toPfOp(sh_u.desc, Fs, H);
        inv.shared_down = toPfOp(sh_d.desc, H, Fs);
        inv.shared_output = d_sh.ptr;
        inv.runtime_layer = fx.runtime_dev.ptr;
        inv.routed_gate_up_codebook_mask = fx.gate_mask;
        inv.routed_down_codebook_mask = fx.down_mask;
        inv.route_partials = d_rc.ptr;
        inv.mapped_route_slots_mode = true;
        inv.route_partials_unweighted = true;
        inv.mapped_intermediate_shard_runtime = true;
        inv.dispatch_batch_lanes = d_lane.ptr;
        inv.dispatch_batch_lane_count = 1u;
        inv.scratch = d_sc.ptr;
        inv.scratch_bytes = sb;

        pf::PrefillHCFFNAdmission adm{};
        ASSERT_EQ(pf::prepareROCmRetainedPrefillHCFFN(inv, kDev, adm), hipSuccess);

        for (const int live_rows : {130, 65, 64, 1, 0})
        {
            SCOPED_TRACE("prefill_live=" + std::to_string(live_rows));
            MoEOverlayActivationEpochControl hc_ctrl{};
            std::memset(&hc_ctrl, 0, sizeof(hc_ctrl));
            d_ctrl.uploadScalar(hc_ctrl, st.stream);
            MoEOverlayActivationDeviceEpochGrant g{};
            std::memset(&g, 0, sizeof(g));
            g.digest = MoEOverlayActivationDigest{33u, 44u};
            g.generation = 1u;
            g.placement_epoch = 1u;
            g.stage_count = 4u;
            g.physical_rows = M_cap;
            g.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Continuation);
            g.graph_role = MoEOverlayInferenceGraphRole::MainPrefill;
            g.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
            g.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
            g.last_published_stage = 0;
            g.last_consumed_stage = 0;
            d_grant.uploadScalar(g, st.stream);
            d_sig.zero(st.stream);
            d_sc.zero(st.stream);
            d_rc.zero(st.stream);
            d_sh.zero(st.stream);
            d_live.uploadScalar(live_rows, st.stream);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

            captureVerifyAndLaunch(st.stream, /*expected_nodes=*/1u, [&] {
                ASSERT_EQ(pf::launchROCmRetainedPrefillHCFFN(adm, st.stream), hipSuccess);
            });

            EXPECT_EQ(d_sig.downloadScalar(st.stream), 1u);
            const auto got_grant = d_grant.downloadScalar(st.stream);
            EXPECT_EQ(got_grant.state, static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active));
            EXPECT_EQ(got_grant.last_published_stage, 1);

            const auto got_ri = d_ri.download(st.stream);
            const auto got_rw = d_rw.download(st.stream);
            const auto got_mx = d_mx.download(st.stream);
            std::vector<std::int32_t> exp_rids, exp_off{0}, exp_eids, exp_oslot, exp_cslot;
            std::vector<float> exp_wts;
            for (int r = 0; r < live_rows; ++r)
            {
                int local_r_idx = 0;
                for (int k = 0; k < K; ++k)
                {
                    const int slot = r * K + k;
                    const int eid = static_cast<int>(got_ri[slot]);
                    if (local_mask[eid] == 0u)
                    {
                        exp_eids.push_back(eid);
                        exp_wts.push_back(got_rw[slot]);
                        exp_oslot.push_back(slot);
                        exp_cslot.push_back(static_cast<int>(exp_rids.size()) * K + local_r_idx);
                        ++local_r_idx;
                    }
                }
                if (local_r_idx > 0)
                {
                    exp_rids.push_back(r);
                    exp_off.push_back(static_cast<int>(exp_eids.size()));
                }
            }
            EXPECT_EQ(got_grant.live_rows, exp_rids.size());
            EXPECT_EQ(got_grant.live_entries, exp_eids.size());
            const auto got_rids = d_pkt_rids.download(st.stream);
            const auto got_off = d_pkt_off.download(st.stream);
            const auto got_eids = d_pkt_eids.download(st.stream);
            const auto got_wts = d_pkt_wts.download(st.stream);
            const auto got_oslot = d_pkt_oslot.download(st.stream);
            const auto got_cslot = d_pkt_cslot.download(st.stream);
            const auto got_hid = d_pkt_hid.download(st.stream);
            EXPECT_EQ(got_off[0], 0);
            for (std::size_t i = 0; i < exp_rids.size(); ++i)
            {
                EXPECT_EQ(got_rids[i], exp_rids[i]);
                EXPECT_EQ(got_off[i + 1], exp_off[i + 1]);
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_hid.begin() + i * H, got_hid.begin() + (i + 1) * H),
                    std::vector<float>(got_mx.begin() + std::size_t(exp_rids[i]) * H,
                                       got_mx.begin() + std::size_t(exp_rids[i] + 1) * H)), 0u);
            }
            for (std::size_t i = 0; i < exp_eids.size(); ++i)
            {
                EXPECT_EQ(got_eids[i], exp_eids[i]);
                EXPECT_EQ(got_wts[i], exp_wts[i]);
                EXPECT_EQ(got_oslot[i], exp_oslot[i]);
                EXPECT_EQ(got_cslot[i], exp_cslot[i]);
            }
        }
    }

    /**
     * @brief ProductionTestPreflight regression for Qwen4-35B-A3B `Compact8Qwen4` `cap=16`
     *        two-chunk (rows 0..7 + rows 8..15) grouped verifier megakernel against serial `M=1`.
     */
    TEST_F(ROCmTieredOverlayMegakernelReplayTest, Qwen4Compact8Chunk2_Cap16_BitExactVsM1_AndInlineCPUTicket)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr int H = 2048;
        constexpr int R = 256;
        constexpr int E = 256;
        constexpr int K = 8;
        constexpr int Fr = 128;
        constexpr int Fs = 128;
        constexpr int M_cap = 16;

        std::vector<std::uint8_t> local_mask(E, 1u);
        local_mask[7] = 0u;
        local_mask[193] = 0u;

        std::uint64_t gen = 9900u;
        auto fx = buildRuntimeExpertFixture(dev, st.stream, E, K, H, Fr, M_cap, {"Q8_0"}, {"Q8_0"}, local_mask, true, 12345u);
        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 12346u, dev, "q4c8_hcdn");
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 12347u, dev, "q4c8_hcup");
        auto sh_g = prepareMatrix("Q8_0", Fs, H, 12348u, dev, "q4c8_shg");
        auto sh_u = prepareMatrix("Q8_0", Fs, H, 12349u, dev, "q4c8_shu");
        auto sh_d = prepareMatrix("Q8_0", H, Fs, 12350u, dev, "q4c8_shd");

        const auto h_res = makeDeterministicFloats(std::size_t(M_cap) * 4u * H, 12401u, 0.5f);
        const auto h_blk = makeDeterministicFloats(std::size_t(M_cap) * H, 12402u, 0.4f);
        const auto h_gates = makeDeterministicFloats(std::size_t(M_cap) * 4u, 12403u, 0.3f);
        const auto h_gain = makeDeterministicFloats(4u * H, 12404u, 1.0f);
        const auto h_inj_w = makeDeterministicFloats(4u * 4u * H, 12405u, 0.1f);
        const auto h_rw_f32 = makeDeterministicFloats(std::size_t(E) * H, 12406u, 0.25f);

        DeviceBuf<float> d_gain(4u * H), d_inj_w(4u * 4u * H), d_rw_f32(std::size_t(E) * H);
        d_gain.upload(h_gain, st.stream);
        d_inj_w.upload(h_inj_w, st.stream);
        d_rw_f32.upload(h_rw_f32, st.stream);

        rocm::ResidentMoEFFNExecutionMasks exec{};
        exec.routed_gate = fx.gate_mask;
        exec.routed_down = fx.down_mask;
        exec.shared_gate = nativeQuantisedCodebookMaskBit(sh_g.desc.codebook_id);
        exec.shared_down = nativeQuantisedCodebookMaskBit(sh_d.desc.codebook_id);

        auto fillCommon = [&](rocm::MappedGroupedVerifierHCFFNArgs &a, int cap) {
            a.row_capacity = cap;
            a.hc.hidden = H;
            a.hc.low_rank = R;
            a.hc.hc_eps = 1e-6f;
            a.hc.has_previous_write = true;
            a.hc.norm_gain = d_gain.ptr;
            a.hc.injection.encoding = rocm::grouped_verifier::WeightEncoding::FP32;
            a.hc.injection.floating_weights = d_inj_w.ptr;
            a.hc.injection.n = 4;
            a.hc.injection.k = 4 * H;
            a.hc.injection.k_partitions = 1;
            a.hc.hc_down.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
            a.hc.hc_down.quantised = hc_dn.desc;
            a.hc.hc_down.n = R;
            a.hc.hc_down.k = 4 * H;
            a.hc.hc_down.k_partitions = 16;
            a.hc.hc_up.encoding = rocm::grouped_verifier::WeightEncoding::NativeQuantised;
            a.hc.hc_up.quantised = hc_up.desc;
            a.hc.hc_up.n = 4 * H;
            a.hc.hc_up.k = R;
            a.hc.hc_up.k_partitions = 1;
            a.runtime = reinterpret_cast<DeviceMoELayerRuntime *>(fx.runtime_dev.ptr);
            a.original = fx.original_shard;
            a.intermediate_shard_runtime = true;
            a.route_partials_unweighted = true;
            a.router_weights = d_rw_f32.ptr;
            a.router_weight_type = rocm::MappedGroupedRouterWeightType::FP32;
            a.experts = E;
            a.top_k = K;
            a.normalize_router_weights = true;
            a.observe_histogram = false;
            a.routed_columns = Fr;
            a.shared_columns = Fs;
            a.shared_gate = sh_g.desc;
            a.shared_up = sh_u.desc;
            a.shared_down = sh_d.desc;
            a.execution = exec;
            a.routed_gate_policy = rocm::ResidentMoEPartitionPolicy{16u};
            a.shared_gate_policy = rocm::ResidentMoEPartitionPolicy{16u};
            a.routed_down_policy = rocm::ResidentMoEPartitionPolicy{4u};
            a.shared_down_policy = rocm::ResidentMoEPartitionPolicy{4u};
        };

        // Serial M=1 Oracle for all 16 rows
        std::vector<float> ref_mx(std::size_t(M_cap) * H, 0.0f);
        std::vector<float> ref_ij(std::size_t(M_cap) * 4u, 0.0f);
        std::vector<float> ref_ri(std::size_t(M_cap) * K, 0.0f);
        std::vector<float> ref_rw(std::size_t(M_cap) * K, 0.0f);
        std::vector<float> ref_rc(std::size_t(M_cap) * K * H, 0.0f);
        std::vector<float> ref_sh(std::size_t(M_cap) * H, 0.0f);
        {
            const std::size_t sb1 = rocm::mappedGroupedVerifierHCFFNScratchBytes(1, H, R, E, K, Fr, Fs);
            DeviceBuf<std::uint8_t> d_sc1(sb1);
            DeviceBuf<float> d_res1(4u * H), d_blk1(H), d_gt1(4u), d_tr1(4u * H), d_nm1(4u * H);
            DeviceBuf<float> d_ij1(4u), d_rd1(R), d_ac1(R), d_rl1(4u * H), d_mx1(H);
            DeviceBuf<float> d_ri1(K), d_rw1(K), d_rc1(std::size_t(K) * H), d_sh1(H);
            rocm::MappedGroupedVerifierHCFFNArgs a1{};
            fillCommon(a1, 1);
            a1.scratch = d_sc1.ptr; a1.scratch_bytes = sb1;
            a1.hc.prev_write_residual = d_res1.ptr; a1.hc.prev_write_block = d_blk1.ptr;
            a1.hc.prev_write_gates = d_gt1.ptr; a1.hc.trunk_out = d_tr1.ptr;
            a1.hc.normalized_out = d_nm1.ptr; a1.hc.injection_out = d_ij1.ptr;
            a1.hc.raw_down_out = d_rd1.ptr; a1.hc.activated_down_out = d_ac1.ptr;
            a1.hc.read_logits_out = d_rl1.ptr; a1.hc.mixed_out = d_mx1.ptr;
            a1.router_indices = d_ri1.ptr; a1.router_weights_output = d_rw1.ptr;
            a1.route_contributions = d_rc1.ptr; a1.shared_output = d_sh1.ptr;
            const std::uint64_t g1 = ++gen;
            const auto prog1 = rocm::prepareMappedGroupedVerifierHCFFN(dev, a1, g1);
            ASSERT_FALSE(prog1.is_compat);
            for (int r = 0; r < M_cap; ++r)
            {
                d_sc1.zero(st.stream);
                d_res1.upload(std::vector<float>(h_res.begin() + std::size_t(r) * 4u * H,
                                                 h_res.begin() + std::size_t(r + 1) * 4u * H), st.stream);
                d_blk1.upload(std::vector<float>(h_blk.begin() + std::size_t(r) * H,
                                                 h_blk.begin() + std::size_t(r + 1) * H), st.stream);
                d_gt1.upload(std::vector<float>(h_gates.begin() + std::size_t(r) * 4u,
                                                h_gates.begin() + std::size_t(r + 1) * 4u), st.stream);
                rocm::launchMappedGroupedVerifierHCFFN(prog1, a1, st.stream, g1);
                ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
                const auto mx = d_mx1.download(st.stream);
                const auto ij = d_ij1.download(st.stream);
                const auto ri = d_ri1.download(st.stream);
                const auto rw = d_rw1.download(st.stream);
                const auto rc = d_rc1.download(st.stream);
                const auto sh = d_sh1.download(st.stream);
                std::copy(mx.begin(), mx.end(), ref_mx.begin() + std::size_t(r) * H);
                std::copy(ij.begin(), ij.end(), ref_ij.begin() + std::size_t(r) * 4u);
                std::copy(ri.begin(), ri.end(), ref_ri.begin() + std::size_t(r) * K);
                std::copy(rw.begin(), rw.end(), ref_rw.begin() + std::size_t(r) * K);
                std::copy(rc.begin(), rc.end(), ref_rc.begin() + std::size_t(r) * K * H);
                std::copy(sh.begin(), sh.end(), ref_sh.begin() + std::size_t(r) * H);
            }
        }

        // Subject: Compact8Qwen4 cap=16 (chunk1 + chunk2)
        const std::size_t sb = rocm::mappedGroupedVerifierHCFFNScratchBytes(M_cap, H, R, E, K, Fr, Fs);
        DeviceBuf<std::uint8_t> d_sc(sb);
        DeviceBuf<std::int32_t> d_live(1u);
        DeviceBuf<float> d_res(std::size_t(M_cap) * 4u * H), d_blk(std::size_t(M_cap) * H), d_gt(std::size_t(M_cap) * 4u);
        DeviceBuf<float> d_tr(std::size_t(M_cap) * 4u * H), d_nm(std::size_t(M_cap) * 4u * H);
        DeviceBuf<float> d_ij(std::size_t(M_cap) * 4u), d_rd(std::size_t(M_cap) * R), d_ac(std::size_t(M_cap) * R);
        DeviceBuf<float> d_rl(std::size_t(M_cap) * 4u * H), d_mx(std::size_t(M_cap) * H);
        DeviceBuf<float> d_ri(std::size_t(M_cap) * K), d_rw(std::size_t(M_cap) * K);
        DeviceBuf<float> d_rc(std::size_t(M_cap) * K * H), d_sh(std::size_t(M_cap) * H);
        d_res.upload(h_res, st.stream);
        d_blk.upload(h_blk, st.stream);
        d_gt.upload(h_gates, st.stream);

        rocm::MappedGroupedVerifierHCFFNArgs ag{};
        fillCommon(ag, M_cap);
        ag.scratch = d_sc.ptr; ag.scratch_bytes = sb;
        ag.live_rows = d_live.ptr;
        ag.hc.prev_write_residual = d_res.ptr; ag.hc.prev_write_block = d_blk.ptr;
        ag.hc.prev_write_gates = d_gt.ptr; ag.hc.trunk_out = d_tr.ptr;
        ag.hc.normalized_out = d_nm.ptr; ag.hc.injection_out = d_ij.ptr;
        ag.hc.raw_down_out = d_rd.ptr; ag.hc.activated_down_out = d_ac.ptr;
        ag.hc.read_logits_out = d_rl.ptr; ag.hc.mixed_out = d_mx.ptr;
        ag.router_indices = d_ri.ptr; ag.router_weights_output = d_rw.ptr;
        ag.route_contributions = d_rc.ptr; ag.shared_output = d_sh.ptr;

        const std::uint64_t gg = ++gen;
        const auto prog = rocm::prepareMappedGroupedVerifierHCFFN(dev, ag, gg);
        ASSERT_FALSE(prog.is_compat);
        ASSERT_NE(prog.chunk2_kernel_fn, nullptr);

        for (int M_live : {12, 16, 5, 0})
        {
            SCOPED_TRACE("M_live=" + std::to_string(M_live));
            d_live.uploadScalar(M_live, st.stream);
            d_sc.zero(st.stream);
            d_rc.zero(st.stream);
            d_sh.zero(st.stream);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);
            rocm::launchMappedGroupedVerifierHCFFN(prog, ag, st.stream, gg);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

            const auto got_mx = d_mx.download(st.stream);
            const auto got_ij = d_ij.download(st.stream);
            const auto got_ri = d_ri.download(st.stream);
            const auto got_rw = d_rw.download(st.stream);
            const auto got_rc = d_rc.download(st.stream);
            const auto got_sh = d_sh.download(st.stream);
            if (M_live > 0)
            {
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_mx.begin(), got_mx.begin() + std::size_t(M_live) * H),
                    std::vector<float>(ref_mx.begin(), ref_mx.begin() + std::size_t(M_live) * H)), 0u);
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_ij.begin(), got_ij.begin() + std::size_t(M_live) * 4u),
                    std::vector<float>(ref_ij.begin(), ref_ij.begin() + std::size_t(M_live) * 4u)), 0u);
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_ri.begin(), got_ri.begin() + std::size_t(M_live) * K),
                    std::vector<float>(ref_ri.begin(), ref_ri.begin() + std::size_t(M_live) * K)), 0u);
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_rw.begin(), got_rw.begin() + std::size_t(M_live) * K),
                    std::vector<float>(ref_rw.begin(), ref_rw.begin() + std::size_t(M_live) * K)), 0u);
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_rc.begin(), got_rc.begin() + std::size_t(M_live) * K * H),
                    std::vector<float>(ref_rc.begin(), ref_rc.begin() + std::size_t(M_live) * K * H)), 0u);
                EXPECT_EQ(countBitDiffs(
                    std::vector<float>(got_sh.begin(), got_sh.begin() + std::size_t(M_live) * H),
                    std::vector<float>(ref_sh.begin(), ref_sh.begin() + std::size_t(M_live) * H)), 0u);
            }
            // Tail rows M_live..M_cap-1 must be exact zeros
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(got_rc.begin() + std::size_t(M_live) * K * H, got_rc.end()),
                std::vector<float>(std::size_t(M_cap - M_live) * K * H, 0.0f)), 0u);
            EXPECT_EQ(countBitDiffs(
                std::vector<float>(got_sh.begin() + std::size_t(M_live) * H, got_sh.end()),
                std::vector<float>(std::size_t(M_cap - M_live) * H, 0.0f)), 0u);
        }
    }

    /**
     * @brief ProductionTestPreflight multi-replay reset regression for Prefill bucket (M_cap=64)
     *        CombinedFP16 PeerPublish + ReturnFoldGate across large-to-small live-row transitions
     *        (`48 -> 9 -> 9 -> 32 -> 9 -> 0`) on Qwen4-35B geometry (`H=2048, K=8, 3 peers`).
     *
     * Guards against `peer_sent_combined_fp16` gating on `physical_rows > 16` instead of
     * `eff_rows > 16` (which previously skipped `shared_payload` publish on short prompts `<= 16`
     * inside a `64`-row bucket) and proves exact byte-identical reset replay across mixed
     * CombinedFP16 (`eff_rows > 16`) and FP32 (`eff_rows <= 16`) transitions.
     */
    TEST_F(ROCmTieredOverlayMegakernelReplayTest,
           PrefillBucket64_CombinedFP16_LargeToSmallResetReplay_BitExact)
    {
        const DeviceId dev = DeviceId::rocm(kDev);
        ScopedHipStream st;
        constexpr std::uint32_t M_cap = 64u;
        constexpr std::uint32_t K = 8u;
        constexpr std::uint32_t H = 2048u;
        constexpr std::uint32_t P = 3u;
        constexpr std::uint32_t total_slots = M_cap * K;

        const auto h_root_bank = makeDeterministicFloats(std::size_t(total_slots) * H, 51001u, 0.25f);
        const auto h_root_sh = makeDeterministicFloats(std::size_t(M_cap) * H, 51002u, 0.30f);
        const auto h_gate_in = makeDeterministicFloats(std::size_t(M_cap) * H, 51003u, 0.20f);
        const auto h_gate_w = makeDeterministicFloats(H, 51004u, 0.15f);
        const auto h_weights = makeDeterministicFloats(total_slots, 51005u, 0.20f);
        std::vector<std::int32_t> h_part_ids(total_slots, 0);
        for (std::uint32_t s = 0u; s < total_slots; ++s)
            h_part_ids[s] = static_cast<std::int32_t>(s % (P + 1u));

        std::array<std::vector<float>, P> h_peer_banks;
        std::array<std::vector<float>, P> h_peer_sh;
        for (std::uint32_t p = 0u; p < P; ++p)
        {
            h_peer_banks[p] = makeDeterministicFloats(std::size_t(total_slots) * H, 51100u + p * 17u, 0.25f);
            h_peer_sh[p] = makeDeterministicFloats(std::size_t(M_cap) * H, 51200u + p * 19u, 0.30f);
        }

        // Device buffers
        DeviceBuf<std::int32_t> d_live(1u);
        DeviceBuf<std::int32_t> d_part_ids(total_slots);
        DeviceBuf<float> d_weights(total_slots);
        DeviceBuf<float> d_root_bank(std::size_t(total_slots) * H);
        DeviceBuf<float> d_root_sh(std::size_t(M_cap) * H);
        DeviceBuf<float> d_gate_in(std::size_t(M_cap) * H);
        DeviceBuf<float> d_gate_w(H);
        DeviceBuf<float> d_routed_out(std::size_t(M_cap) * H);
        DeviceBuf<float> d_comb_out(std::size_t(M_cap) * H);
        DeviceBuf<std::int32_t> d_val_status(1u);
        DeviceBuf<std::uint32_t> d_root_bar(rfg::kBarrierStateBytes / sizeof(std::uint32_t));
        DeviceBuf<MoENodeLocalDensePublicationControl> d_dense_ctrl(1u);
        DeviceBuf<MoENodeLocalDensePublicationPeer> d_dense_peers(P);
        DeviceBuf<float> d_dense_payload(std::size_t(M_cap) * H);

        d_part_ids.upload(h_part_ids, st.stream);
        d_weights.upload(h_weights, st.stream);
        d_root_bank.upload(h_root_bank, st.stream);
        d_gate_in.upload(h_gate_in, st.stream);
        d_gate_w.upload(h_gate_w, st.stream);
        d_val_status.zero(st.stream);
        d_root_bar.zero(st.stream);

        MoENodeLocalDensePublicationControl dctrl{};
        dctrl.peer_count = P;
        dctrl.d_model = H;
        dctrl.element_capacity = std::size_t(M_cap) * H;
        d_dense_ctrl.uploadScalar(dctrl, st.stream);
        std::vector<MoENodeLocalDensePublicationPeer> dpeers(P);
        for (std::uint32_t p = 0u; p < P; ++p)
            dpeers[p].participant_id = static_cast<std::int32_t>(p + 1u);
        d_dense_peers.upload(dpeers, st.stream);

        std::vector<DeviceBuf<float>> d_peer_banks, d_peer_sh, d_peer_route_wire, d_peer_sh_wire;
        std::vector<DeviceBuf<std::uint64_t>> d_peer_epochs;
        std::vector<DeviceBuf<MoENodeLocalRouteLaneControl>> d_peer_ctrls;
        std::vector<DeviceBuf<std::uint32_t>> d_peer_bars;
        d_peer_banks.reserve(P);
        d_peer_sh.reserve(P);
        d_peer_route_wire.reserve(P);
        d_peer_sh_wire.reserve(P);
        d_peer_epochs.reserve(P);
        d_peer_ctrls.reserve(P);
        d_peer_bars.reserve(P);

        std::vector<MoENodeLocalRoutePeerDeviceBinding> h_peer_bindings(P);
        for (std::uint32_t p = 0u; p < P; ++p)
        {
            d_peer_banks.emplace_back(std::size_t(total_slots) * H);
            d_peer_sh.emplace_back(std::size_t(M_cap) * H);
            d_peer_route_wire.emplace_back(std::size_t(M_cap) * H);
            d_peer_sh_wire.emplace_back(std::size_t(M_cap) * H);
            d_peer_epochs.emplace_back(M_cap);
            d_peer_ctrls.emplace_back(1u);
            d_peer_bars.emplace_back(rfg::kBarrierStateBytes / sizeof(std::uint32_t));

            d_peer_banks[p].upload(h_peer_banks[p], st.stream);
            d_peer_sh[p].upload(h_peer_sh[p], st.stream);
            d_peer_route_wire[p].zero(st.stream);
            d_peer_sh_wire[p].zero(st.stream);
            d_peer_epochs[p].zero(st.stream);
            d_peer_bars[p].zero(st.stream);

            MoENodeLocalRouteLaneControl pc{};
            pc.producer_participant = static_cast<std::int32_t>(p + 1u);
            pc.root_participant = 0;
            pc.route_capacity = total_slots;
            pc.d_model = H;
            d_peer_ctrls[p].uploadScalar(pc, st.stream);

            h_peer_bindings[p] = MoENodeLocalRoutePeerDeviceBinding{
                .control = d_peer_ctrls[p].ptr,
                .slot_epochs = d_peer_epochs[p].ptr,
                .route_payload = d_peer_route_wire[p].ptr,
                .mapped_route_payload = d_peer_route_wire[p].ptr,
                .producer_participant = static_cast<std::int32_t>(p + 1u),
                .route_capacity = total_slots,
                .d_model = H,
                .shared_payload = d_peer_sh_wire[p].ptr,
                .mapped_shared_payload = d_peer_sh_wire[p].ptr,
            };
        }
        DeviceBuf<MoENodeLocalRoutePeerDeviceBinding> d_peers_arr(P);
        d_peers_arr.upload(h_peer_bindings, st.stream);
        ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

        std::vector<rfg::MappedOverlayPeerPublishAdmission> pub_adms;
        pub_adms.reserve(P);
        for (std::uint32_t p = 0u; p < P; ++p)
        {
            MoENodeLocalRoutePublishLaunch pub_launch{
                .lane = h_peer_bindings[p],
                .canonical_route_contributions = d_peer_banks[p].ptr,
                .domain_assignment = {.participant_ids = d_part_ids.ptr, .capacity = total_slots},
                .live_route_slots = total_slots,
                .ownership = MoENodeLocalRouteOwnership::ContinuationCohort,
                .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
            };
            pub_adms.push_back(rfg::prepareROCmMappedOverlayPeerPublish(
                dev, pub_launch, d_peer_bars[p].ptr, 9200u + p,
                d_peer_sh[p].ptr, d_live.ptr, M_cap, d_weights.ptr, K,
                /*prefolded_cohort_rows=*/true,
                /*prefill_peer_fp16=*/true,
                d_gate_in.ptr, d_gate_w.ptr));
        }

        rfg::MappedOverlayReturnFoldGateInvocation rfg_inv{};
        rfg_inv.physical_rows = M_cap;
        rfg_inv.live_rows = d_live.ptr;
        rfg_inv.top_k = K;
        rfg_inv.d_model = H;
        rfg_inv.peers = d_peers_arr.ptr;
        rfg_inv.peer_count = P;
        rfg_inv.domain_assignment = {.participant_ids = d_part_ids.ptr, .capacity = total_slots};
        rfg_inv.external_route_source = MoEExternalCanonicalRouteSource::Unspecified;
        rfg_inv.root_participant = 0;
        rfg_inv.ownership = MoENodeLocalRouteOwnership::ContinuationCohort;
        rfg_inv.cohort_route_weights = d_weights.ptr;
        rfg_inv.cohort_route_capacity = total_slots;
        rfg_inv.prefolded_cohort_rows = true;
        rfg_inv.payload_precision = MoENodeLocalRoutePayloadPrecision::FP32;
        rfg_inv.validation_status = d_val_status.ptr;
        rfg_inv.canonical_route_contributions = d_root_bank.ptr;
        rfg_inv.routed_output = d_routed_out.ptr;
        rfg_inv.fuse_shared_expert_gate = true;
        rfg_inv.fuse_peer_shared_reduce = true;
        rfg_inv.shared_gate_input = d_gate_in.ptr;
        rfg_inv.shared_gate_weights = d_gate_w.ptr;
        rfg_inv.shared_output = d_root_sh.ptr;
        rfg_inv.combined_output = d_comb_out.ptr;
        rfg_inv.fuse_mapped_dense_broadcast = true;
        rfg_inv.dense_pub_fp16 = true;
        rfg_inv.dense_pub = MoENodeLocalDensePublicationDeviceBinding{
            .control = d_dense_ctrl.ptr,
            .peers = d_dense_peers.ptr,
            .local_peer = nullptr,
            .payload = d_dense_payload.ptr,
            .participant_id = 0,
            .root_participant = 0,
            .peer_count = P,
            .element_capacity = std::size_t(M_cap) * H,
            .role = MoENodeLocalDensePublicationRole::RootProducer,
        };
        rfg_inv.barrier_state = d_root_bar.ptr;
        const auto rfg_adm = rfg::prepareROCmMappedOverlayReturnFoldGate(dev, rfg_inv, 9210u);

        // Capture ALL 4 cooperative kernels ONCE into ONE reusable HIP graph!
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal), hipSuccess);
        for (std::uint32_t p = 0u; p < P; ++p)
            rfg::launchROCmMappedOverlayPeerPublish(pub_adms[p], st.stream, 9200u + p);
        rfg::launchROCmMappedOverlayReturnFoldGate(rfg_adm, st.stream, 9210u);
        ASSERT_EQ(hipStreamEndCapture(st.stream, &graph), hipSuccess);
        std::size_t node_count = 0u;
        ASSERT_EQ(hipGraphGetNodes(graph, nullptr, &node_count), hipSuccess);
        EXPECT_EQ(node_count, P + 1u);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0u), hipSuccess);

        // Golden CPU FP32 reference for rows 0..M_cap-1
        std::vector<float> ref_comb(std::size_t(M_cap) * H, 0.0f);
        for (std::uint32_t r = 0u; r < M_cap; ++r)
        {
            float dot = 0.0f;
            for (std::uint32_t c = 0u; c < H; ++c)
                dot += h_gate_in[std::size_t(r) * H + c] * h_gate_w[c];
            const float gate = 1.0f / (1.0f + std::exp(-dot));
            for (std::uint32_t c = 0u; c < H; ++c)
            {
                float routed = 0.0f;
                for (std::uint32_t k = 0u; k < K; ++k)
                {
                    const std::uint32_t s = r * K + k;
                    const float w = h_weights[s];
                    routed += h_root_bank[std::size_t(s) * H + c] * w;
                    for (std::uint32_t p = 0u; p < P; ++p)
                        routed += h_peer_banks[p][std::size_t(s) * H + c] * w;
                }
                float sh_sum = h_root_sh[std::size_t(r) * H + c];
                for (std::uint32_t p = 0u; p < P; ++p)
                    sh_sum += h_peer_sh[p][std::size_t(r) * H + c];
                ref_comb[std::size_t(r) * H + c] = routed + gate * sh_sum;
            }
        }

        const std::vector<float> nan_poison(std::size_t(M_cap) * H, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> first_live9_comb;
        std::uint64_t expected_epoch = 0u;

        // Replay the EXACT same captured graph across CombinedFP16 (>16), small-M FP32 (9),
        // repeated reset replays, and empty batch (0)!
        for (const int live : {48, 9, 9, 32, 9, 0})
        {
            SCOPED_TRACE("live_rows=" + std::to_string(live) + " epoch=" + std::to_string(expected_epoch + 1u));
            ++expected_epoch;
            // Re-seed Root shared_output (in-place gated) and poison peer shared_payload with NaNs
            // so any skipped shared_payload publish (Bug #1!) fails immediately!
            d_root_sh.upload(h_root_sh, st.stream);
            for (std::uint32_t p = 0u; p < P; ++p)
                d_peer_sh_wire[p].upload(nan_poison, st.stream);
            d_live.uploadScalar(live, st.stream);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

            ASSERT_EQ(hipGraphLaunch(exec, st.stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

            // Acknowledge dense broadcast on behalf of peers before next epoch
            EXPECT_EQ(d_dense_ctrl.downloadScalar(st.stream).produced_epoch, expected_epoch);
            for (std::uint32_t p = 0u; p < P; ++p)
            {
                EXPECT_EQ(d_peer_ctrls[p].downloadScalar(st.stream).consumed_epoch, expected_epoch);
                dpeers[p].consumed_epoch = expected_epoch;
            }
            d_dense_peers.upload(dpeers, st.stream);
            ASSERT_EQ(hipStreamSynchronize(st.stream), hipSuccess);

            const auto got_comb = d_comb_out.download(st.stream);
            for (float v : got_comb)
                ASSERT_TRUE(std::isfinite(v)) << "Non-finite combined output (poisoned shared_payload read!)";

            if (live > 0)
            {
                const std::vector<float> got_active(got_comb.begin(), got_comb.begin() + std::size_t(live) * H);
                const std::vector<float> ref_active(ref_comb.begin(), ref_comb.begin() + std::size_t(live) * H);
                EXPECT_GT(cosineSim(got_active, ref_active), 0.99999);
            }
            // Inactive tail rows [live..M_cap-1] must be exact 0.0f
            for (std::size_t i = std::size_t(live) * H; i < got_comb.size(); ++i)
                ASSERT_EQ(got_comb[i], 0.0f);

            if (live == 9)
            {
                if (first_live9_comb.empty())
                    first_live9_comb = got_comb;
                else
                    EXPECT_EQ(countBitDiffs(got_comb, first_live9_comb), 0u)
                        << "Reset replay diverged for live_rows=9 inside 64-row bucket!";
            }
        }

        ASSERT_EQ(hipGraphExecDestroy(exec), hipSuccess);
        ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
    }

} // namespace
