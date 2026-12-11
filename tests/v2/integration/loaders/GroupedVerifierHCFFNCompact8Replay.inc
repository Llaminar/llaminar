/**
 * @file GroupedVerifierHCFFNCompact8Replay.inc
 * @brief Captured-graph byte-exact replay regression for ROCm Grouped Verifier HCFFN Compact8
 *        (`row_capacity <= 8`), specifically guarding `RoutedGuCB == 12` (`IQ3_XXS`,
 *        `kFoldOff + 32768 == 59392 == kActDirOff`) against LDS-ActiveDir overlap GPU page faults
 *        as well as `IQ2_S` (`CB=13`, single-buffered `kCanDoubleBufP5 == false`), `IQ4_XS`
 *        (`CB=24`), and `Q4_K`/`Q8_0` (`CB=5/19`).
 *
 * Uses the genuine authenticated `MoEOverlayFragmentFamily`, `WeightManager`,
 * `PreparedWeightStore`, and `DeviceMoERuntimeTable` from `proveOriginalFinalization` and
 * captures `prepareROCmGroupedVerifierHCFFN` / `launchROCmGroupedVerifierHCFFN` inside HIP
 * graphs on a non-null stream, proving:
 *   1. Specialized non-compat Compact8 admission (`uses_general_compat_shard == false`,
 *      `block_threads == 1024`) with zero GPU page faults on `live = 8`.
 *   2. 0-ULP strict bit-identity (`memcmp == 0`) between `Compact8` (`row_capacity = 8`) and
 *      the independent non-Compact8 `row_capacity = 16` kernel AND serial `live = 1` per-row
 *      replay across `routing_indices_out`, `routing_weights_out`, `routed_out`,
 *      `shared_output`, and `combined_out`.
 *   3. Large-to-small + empty + reset replay (`live = 8 -> 5 -> 0 -> 8`) inside the same
 *      captured graph preserves byte-identical outputs.
 */
namespace llaminar2::test
{
namespace
{
    struct Compact8DeviceAllocGuard
    {
        hipStream_t stream = nullptr;
        std::vector<void *> ptrs;
        std::vector<hipGraphExec_t> execs;
        std::vector<hipGraph_t> graphs;
        ~Compact8DeviceAllocGuard()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            for (auto e : execs) if (e) (void)hipGraphExecDestroy(e);
            for (auto g : graphs) if (g) (void)hipGraphDestroy(g);
            for (auto *p : ptrs) if (p) (void)hipFree(p);
            if (stream) (void)hipStreamDestroy(stream);
        }
        template <typename T>
        T *alloc(std::size_t n)
        {
            T *p = nullptr;
            require(hipMalloc(&p, std::max<std::size_t>(1u, n) * sizeof(T)) == hipSuccess && p != nullptr,
                    "hipMalloc");
            ptrs.push_back(p);
            return p;
        }
    };

    void replayGroupedVerifierHCFFNCompact8(
        DeviceId device,
        MoEOverlayParticipantResidencyRegistry &banks,
        int original_member,
        const FrozenModelWeightSet &shared_weights,
        PreparedWeightStore &store,
        OriginalFFNFixtureGeometry shape)
    {
        namespace vhc = llaminar2::rocm::grouped_verifier_hc_ffn;
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        const int Fr = shape.routed;
        const int Fs = shape.shared;
        require(shape.hidden == H && shape.experts == E && shape.top_k == kTopK,
                "Compact8 grouped-verifier replay requires canonical H=2560, E=512, topK=10 geometry");

        const int dev = device.ordinal;
        require(hipSetDevice(dev) == hipSuccess, "hipSetDevice");
        hipStream_t stream = nullptr;
        require(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess && stream != nullptr,
                "hipStreamCreateWithFlags");

        Compact8DeviceAllocGuard guard{stream};

        auto frame = banks.initialJointLayer(original_member, 0);
        require(bool(frame), "Compact8 replay initial joint layer");
        auto setup = frame->acquireInitialConstruction();
        require(bool(setup), "Compact8 replay initial construction lease");
        const auto &source = setup->layerForModelLayer(0);

        auto runtime = std::make_shared<DeviceMoERuntimeTable>(DeviceMoERuntimeTable::Config{
            .device_id = device,
            .num_layers = 1,
            .num_experts = E,
            .top_k = kTopK,
            .mirror_to_device = true,
            .grouped_verifier_histogram_publication = GroupedVerifierHistogramPublicationMode::Disabled,
            .prefill_token_capacity = 16,
            .deferred_verifier_token_capacity = 0,
            .fragment_families = {source.fragment_family},
        });
        const auto &original_owners = *source.fragment_family->preparation()->jointOwnerMap();
        publishInitialMoEIntermediateShardRuntimeLayer(*runtime, original_owners, source, 0, stream);
        runtime->sealAndPublishCompleteInitialRuntimeState(stream);
        require(hipStreamSynchronize(stream) == hipSuccess, "runtime publish sync");

        auto exportPreparedOp = [&](ITensorGemm *eng, int n, int k, int kp,
                                    vhc::VerifierMatrixOperand &op) {
            require(eng != nullptr, "non-null prepared GEMM engine");
            op = {};
            op.encoding = vhc::WeightEncoding::NativeQuantised;
            op.n = n;
            op.k = k;
            op.k_partitions = kp;
            require(eng->exportNativeQuantisedMatrixDesc(op.quantised),
                    "exportNativeQuantisedMatrixDesc");
        };

        auto hc_down_src = TestTensorFactory::createQ8_0Random({static_cast<std::size_t>(R), static_cast<std::size_t>(4 * H)}, 914411u);
        auto hc_up_src = TestTensorFactory::createQ8_0Random({static_cast<std::size_t>(4 * H), static_cast<std::size_t>(R)}, 914412u);
        auto hc_down_prep = makeGpuPreparedGemm(hc_down_src.get(), device, "compact8.hc.down");
        auto hc_up_prep = makeGpuPreparedGemm(hc_up_src.get(), device, "compact8.hc.up");

        const auto sharedBinding = [&](const char *name) -> const WeightBinding & {
            const auto *b = shared_weights.optionalLayerForDevice(0, name, device);
            require(b != nullptr, std::string("missing shared binding: ") + name);
            return *b;
        };
        const auto &sh_g = sharedBinding("ffn_gate_shexp.weight");
        const auto &sh_u = sharedBinding("ffn_up_shexp.weight");
        const auto &sh_d = sharedBinding("ffn_down_shexp.weight");
        const auto ref_sh_g = store.preparedRefForBinding(sh_g.binding_id, device);
        const auto ref_sh_u = store.preparedRefForBinding(sh_u.binding_id, device);
        const auto ref_sh_d = store.preparedRefForBinding(sh_d.binding_id, device);
        require(ref_sh_g && ref_sh_u && ref_sh_d, "shared prepared refs");

        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        const auto &host_state = runtime->hostLayerState(0);
        const auto &host_bank = host_state.banks[host_state.active_bank];
        for (int e = 0; e < E; ++e)
        {
            if (host_bank.local_compute_mask[e])
            {
                const auto &ed = host_bank.experts[e];
                if (ed.gate.valid()) gu_mask |= (1ull << ed.gate.codebook_id);
                if (ed.up.valid())   gu_mask |= (1ull << ed.up.codebook_id);
                if (ed.down.valid()) dn_mask |= (1ull << ed.down.codebook_id);
            }
        }
        require(gu_mask != 0u && dn_mask != 0u, "non-empty local routed codebook masks");

        auto makeDetFloats = [](std::size_t n, std::uint32_t seed, float scale) {
            std::vector<float> out(n);
            std::uint32_t s = seed ^ 0x9E3779B9u;
            for (std::size_t i = 0; i < n; ++i)
            {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                out[i] = static_cast<float>(static_cast<std::int32_t>(s & 0xFFFFu) - 32768) * (scale / 32768.0f);
            }
            return out;
        };

        // Construct deterministic FP16 router weights so multiple rows share heavy experts
        // while also selecting distinct single-row experts (stressing ActDir heavy + single compaction).
        auto router_fp16_tensor = TestTensorFactory::createFP16Random(
            {static_cast<std::size_t>(E), static_cast<std::size_t>(H)}, -0.25f, 0.25f, 1337u);
        const std::size_t router_elems = static_cast<std::size_t>(E) * static_cast<std::size_t>(H);
        const auto h_trunk_all = makeDetFloats(static_cast<std::size_t>(16) * 4u * H, 4242u, 0.08f);
        const auto h_norm_gain = makeDetFloats(4u * H, 5151u, 0.5f);
        const auto h_sh_gate_inp = makeDetFloats(H, 6262u, 0.1f);

        auto *d_router_fp16 = guard.alloc<std::uint16_t>(router_elems);
        auto *d_norm_gain = guard.alloc<float>(h_norm_gain.size());
        auto *d_sh_gate_inp = guard.alloc<float>(h_sh_gate_inp.size());
        auto *d_live_rows = guard.alloc<std::int32_t>(1);
        require(hipMemcpyAsync(d_router_fp16, router_fp16_tensor->raw_data(),
                               router_elems * sizeof(std::uint16_t),
                               hipMemcpyHostToDevice, stream) == hipSuccess, "upload router");
        require(hipMemcpyAsync(d_norm_gain, h_norm_gain.data(), h_norm_gain.size() * sizeof(float),
                               hipMemcpyHostToDevice, stream) == hipSuccess, "upload norm_gain");
        require(hipMemcpyAsync(d_sh_gate_inp, h_sh_gate_inp.data(), h_sh_gate_inp.size() * sizeof(float),
                               hipMemcpyHostToDevice, stream) == hipSuccess, "upload shared_gate_inp");

        struct ReplayCapture
        {
            int cap = 0;
            float *d_trunk = nullptr;
            float *d_norm_out = nullptr;
            float *d_mixed = nullptr;
            float *d_r_idx = nullptr;
            float *d_r_wt = nullptr;
            float *d_sh_out = nullptr;
            float *d_partials = nullptr;
            float *d_routed = nullptr;
            float *d_combined = nullptr;
            std::uint8_t *d_scratch = nullptr;
            std::size_t scratch_bytes = 0;
            vhc::GroupedVerifierHCFFNAdmission adm{};
            hipGraphExec_t exec = nullptr;
        };

        auto buildCapture = [&](int cap) -> ReplayCapture {
            ReplayCapture rc{};
            rc.cap = cap;
            rc.d_trunk = guard.alloc<float>(static_cast<std::size_t>(cap) * 4u * H);
            rc.d_norm_out = guard.alloc<float>(static_cast<std::size_t>(cap) * 4u * H);
            rc.d_mixed = guard.alloc<float>(static_cast<std::size_t>(cap) * H);
            rc.d_r_idx = guard.alloc<float>(static_cast<std::size_t>(cap) * kTopK);
            rc.d_r_wt = guard.alloc<float>(static_cast<std::size_t>(cap) * kTopK);
            rc.d_sh_out = guard.alloc<float>(static_cast<std::size_t>(cap) * H);
            rc.d_partials = guard.alloc<float>(static_cast<std::size_t>(cap) * kTopK * H);
            rc.d_routed = guard.alloc<float>(static_cast<std::size_t>(cap) * H);
            rc.d_combined = guard.alloc<float>(static_cast<std::size_t>(cap) * H);
            rc.scratch_bytes = vhc::groupedVerifierHCFFNScratchBytes(cap, H, R, E, kTopK, Fr, Fs);
            rc.d_scratch = guard.alloc<std::uint8_t>(rc.scratch_bytes);
            require(hipMemsetAsync(rc.d_scratch, 0, rc.scratch_bytes, stream) == hipSuccess, "zero scratch");

            vhc::GroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live_rows;
            inv.num_experts = E;
            inv.top_k = kTopK;
            inv.routed_intermediate = Fr;
            inv.shared_intermediate = Fs;
            inv.norm_topk_prob = true;
            inv.hc.hidden = H;
            inv.hc.low_rank = R;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.has_previous_write = false;
            inv.hc.trunk_out = rc.d_trunk;
            inv.hc.norm_gain = d_norm_gain;
            inv.hc.normalized_out = rc.d_norm_out;
            exportPreparedOp(hc_down_prep.kernel, R, 4 * H, 16, inv.hc.hc_down);
            exportPreparedOp(hc_up_prep.kernel, 4 * H, R, 1, inv.hc.hc_up);
            inv.hc.read_logits_out = nullptr;
            inv.hc.optional_read_logits_omittable = true;
            inv.hc.mixed_out = rc.d_mixed;
            inv.router_weights.encoding = vhc::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router_fp16;
            inv.router_weights.n = E;
            inv.router_weights.k = H;
            inv.routing_indices_out = rc.d_r_idx;
            inv.routing_weights_out = rc.d_r_wt;
            exportPreparedOp(store.gemmKernel(*ref_sh_g), Fs, H, 16, inv.shared_gate);
            exportPreparedOp(store.gemmKernel(*ref_sh_u), Fs, H, 16, inv.shared_up);
            exportPreparedOp(store.gemmKernel(*ref_sh_d), H, Fs, Fs / 32, inv.shared_down);
            inv.shared_gate_inp = d_sh_gate_inp;
            inv.shared_output = rc.d_sh_out;
            inv.runtime_layer = runtime->deviceLayerState(0);
            inv.routed_gate_k_partitions = 16;
            inv.routed_up_k_partitions = 16;
            inv.routed_down_k_partitions = Fr / 32;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.route_partials = rc.d_partials;
            inv.routed_out = rc.d_routed;
            inv.combined_out = rc.d_combined;
            inv.scratch = rc.d_scratch;
            inv.scratch_bytes = rc.scratch_bytes;

            require(vhc::prepareROCmGroupedVerifierHCFFN(inv, dev, rc.adm) == hipSuccess,
                    "prepareROCmGroupedVerifierHCFFN cap=" + std::to_string(cap));
            require(!rc.adm.uses_general_compat_shard,
                    "Compact8/HCFFN16 replay must admit specialized non-compat shard");
            require(rc.adm.block_threads == 1024u,
                    "Compact8/HCFFN16 replay must admit 1024-thread persistent kernel");

            hipGraph_t graph = nullptr;
            require(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess, "begin capture");
            require(vhc::launchROCmGroupedVerifierHCFFN(rc.adm, stream) == hipSuccess, "record launch");
            require(hipStreamEndCapture(stream, &graph) == hipSuccess && graph != nullptr, "end capture");
            guard.graphs.push_back(graph);
            require(hipGraphInstantiate(&rc.exec, graph, nullptr, nullptr, 0) == hipSuccess && rc.exec != nullptr,
                    "instantiate graph");
            guard.execs.push_back(rc.exec);
            return rc;
        };

        struct OutputSnapshot
        {
            std::vector<float> r_idx, r_wt, routed, shared, combined;
        };

        auto runAndDownload = [&](const ReplayCapture &rc, int live, const float *trunk_src, int trunk_rows) -> OutputSnapshot {
            require(hipMemcpyAsync(rc.d_trunk, trunk_src,
                                   static_cast<std::size_t>(trunk_rows) * 4u * H * sizeof(float),
                                   hipMemcpyHostToDevice, stream) == hipSuccess, "upload trunk");
            require(hipMemcpyAsync(d_live_rows, &live, sizeof(std::int32_t),
                                   hipMemcpyHostToDevice, stream) == hipSuccess, "upload live_rows");
            require(hipGraphLaunch(rc.exec, stream) == hipSuccess, "hipGraphLaunch");
            require(hipStreamSynchronize(stream) == hipSuccess, "replay sync (zero GPU page fault)");

            OutputSnapshot out{};
            out.r_idx.resize(static_cast<std::size_t>(rc.cap) * kTopK);
            out.r_wt.resize(static_cast<std::size_t>(rc.cap) * kTopK);
            out.routed.resize(static_cast<std::size_t>(rc.cap) * H);
            out.shared.resize(static_cast<std::size_t>(rc.cap) * H);
            out.combined.resize(static_cast<std::size_t>(rc.cap) * H);
            require(hipMemcpyAsync(out.r_idx.data(), rc.d_r_idx, out.r_idx.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "dl idx");
            require(hipMemcpyAsync(out.r_wt.data(), rc.d_r_wt, out.r_wt.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "dl wt");
            require(hipMemcpyAsync(out.routed.data(), rc.d_routed, out.routed.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "dl routed");
            require(hipMemcpyAsync(out.shared.data(), rc.d_sh_out, out.shared.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "dl shared");
            require(hipMemcpyAsync(out.combined.data(), rc.d_combined, out.combined.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "dl combined");
            require(hipStreamSynchronize(stream) == hipSuccess, "download sync");
            return out;
        };

        auto requireBitEqual = [](const std::vector<float> &a, const std::vector<float> &b,
                                  std::size_t count, const char *what) {
            for (std::size_t i = 0; i < count; ++i)
            {
                require(std::isfinite(a[i]) && std::isfinite(b[i]), std::string(what) + " non-finite");
                std::uint32_t ba = 0, bb = 0;
                std::memcpy(&ba, &a[i], sizeof(ba));
                std::memcpy(&bb, &b[i], sizeof(bb));
                require(ba == bb, std::string(what) + " bit mismatch at idx=" + std::to_string(i));
            }
        };

        const auto cap1 = buildCapture(1);
        const auto cap8 = buildCapture(8);
        const auto cap16 = buildCapture(16);

        // 1. Primary Compact8 live=8 vs independent HCFFN16 live=8 (0-ULP strict bit-identity).
        const auto out8_first = runAndDownload(cap8, 8, h_trunk_all.data(), 8);
        const auto out16 = runAndDownload(cap16, 8, h_trunk_all.data(), 8);
        requireBitEqual(out8_first.r_idx, out16.r_idx, 8u * kTopK, "Compact8 vs HCFFN16 routing_indices");
        requireBitEqual(out8_first.r_wt, out16.r_wt, 8u * kTopK, "Compact8 vs HCFFN16 routing_weights");
        requireBitEqual(out8_first.routed, out16.routed, 8u * H, "Compact8 vs HCFFN16 routed_out");
        requireBitEqual(out8_first.shared, out16.shared, 8u * H, "Compact8 vs HCFFN16 shared_output");
        requireBitEqual(out8_first.combined, out16.combined, 8u * H, "Compact8 vs HCFFN16 combined_out");

        // 1b. Dedicated M=1 (cap=1, exercising M1Q4 / M1Q8 fast path when eligible) vs Compact8 row 0 (0-ULP!),
        //     plus live=0 zeroing and live=1 reset replay inside the SAME captured graph.
        const auto out1_first = runAndDownload(cap1, 1, h_trunk_all.data(), 1);
        requireBitEqual(out1_first.r_idx, out8_first.r_idx, 1u * kTopK, "cap=1 vs Compact8 routing_indices");
        requireBitEqual(out1_first.r_wt, out8_first.r_wt, 1u * kTopK, "cap=1 vs Compact8 routing_weights");
        requireBitEqual(out1_first.routed, out8_first.routed, 1u * H, "cap=1 vs Compact8 routed_out");
        requireBitEqual(out1_first.shared, out8_first.shared, 1u * H, "cap=1 vs Compact8 shared_output");
        requireBitEqual(out1_first.combined, out8_first.combined, 1u * H, "cap=1 vs Compact8 combined_out");
        const auto out1_zero = runAndDownload(cap1, 0, h_trunk_all.data(), 1);
        for (std::size_t i = 0; i < 1u * H; ++i)
            require(out1_zero.combined[i] == 0.0f && out1_zero.routed[i] == 0.0f && out1_zero.shared[i] == 0.0f,
                    "cap=1 live=0 must zero all output rows");
        const auto out1_reset = runAndDownload(cap1, 1, h_trunk_all.data(), 1);
        requireBitEqual(out1_reset.combined, out1_first.combined, 1u * H, "cap=1 reset combined_out");

        // 2. Serial live=1 per-row oracle (r=0..7) vs Compact8 live=8 (0-ULP serial-M1 equivalence).
        for (int r = 0; r < 8; ++r)
        {
            const auto serial = runAndDownload(cap8, 1, h_trunk_all.data() + static_cast<std::size_t>(r) * 4u * H, 1);
            auto checkRow = [&](const std::vector<float> &grouped, const std::vector<float> &one,
                                std::size_t width, const char *what) {
                for (std::size_t i = 0; i < width; ++i)
                {
                    std::uint32_t bg = 0, bs = 0;
                    std::memcpy(&bg, &grouped[static_cast<std::size_t>(r) * width + i], sizeof(bg));
                    std::memcpy(&bs, &one[i], sizeof(bs));
                    require(bg == bs, std::string(what) + " serial-M1 bit mismatch row=" + std::to_string(r) +
                                          " idx=" + std::to_string(i));
                }
            };
            checkRow(out8_first.r_idx, serial.r_idx, kTopK, "routing_indices");
            checkRow(out8_first.r_wt, serial.r_wt, kTopK, "routing_weights");
            checkRow(out8_first.routed, serial.routed, H, "routed_out");
            checkRow(out8_first.shared, serial.shared, H, "shared_output");
            checkRow(out8_first.combined, serial.combined, H, "combined_out");
        }

        // 3. Large-to-small + empty + reset replay inside the SAME captured graph (8 -> 5 -> 0 -> 8).
        const auto out5 = runAndDownload(cap8, 5, h_trunk_all.data(), 8);
        requireBitEqual(out5.r_idx, out8_first.r_idx, 5u * kTopK, "live=5 routing_indices");
        requireBitEqual(out5.r_wt, out8_first.r_wt, 5u * kTopK, "live=5 routing_weights");
        requireBitEqual(out5.combined, out8_first.combined, 5u * H, "live=5 combined_out");

        const auto out0 = runAndDownload(cap8, 0, h_trunk_all.data(), 8);
        for (std::size_t i = 0; i < 8u * H; ++i)
            require(out0.combined[i] == 0.0f && out0.routed[i] == 0.0f && out0.shared[i] == 0.0f,
                    "live=0 must zero all output rows");

        const auto out8_reset = runAndDownload(cap8, 8, h_trunk_all.data(), 8);
        requireBitEqual(out8_reset.r_idx, out8_first.r_idx, 8u * kTopK, "reset live=8 routing_indices");
        requireBitEqual(out8_reset.r_wt, out8_first.r_wt, 8u * kTopK, "reset live=8 routing_weights");
        requireBitEqual(out8_reset.routed, out8_first.routed, 8u * H, "reset live=8 routed_out");
        requireBitEqual(out8_reset.shared, out8_first.shared, 8u * H, "reset live=8 shared_output");
        requireBitEqual(out8_reset.combined, out8_first.combined, 8u * H, "reset live=8 combined_out");
    }

    /**
     * @test Focused Compact8 (`row_capacity <= 8`) captured-graph replay covering `RoutedGuCB == 12`
     *       (`IQ3_XXS`, `kFoldOff + 32768 == 59392 == kActDirOff`), `IQ2_S` (`CB=13`,
     *       `kCanDoubleBufP5 == false`), `IQ4_XS` (`CB=24`), and `Q4_K`/`Q8_0` (`CB=5/19`)
     *       against `HCFFN16`, serial `live = 1`, and reset replays.
     */
    TEST(FullNativeHCFFN, ROCmGroupedVerifierCompact8IQ3XXSReplay)
    {
        struct Compact8Case
        {
            FullNativeHCFFNFamilyCase recipe;
            int routed_width;
        };
        const std::array<Compact8Case, 4> cases{{
            {{0, "Compact8_IQ3_XXS_DownQ5_0_SharedQ6_K_DownQ8_0", "IQ3_XXS", "Q5_0", "Q6_K", "Q8_0"}, 160},
            {{0, "Compact8_IQ2_S_DownQ2_0_SharedQ6_K_DownQ8_0", "IQ2_S", "Q2_0", "Q6_K", "Q8_0"}, 128},
            {{0, "Compact8_IQ4_XS_DownQ5_0_SharedQ6_K_DownQ8_0", "IQ4_XS", "Q5_0", "Q6_K", "Q8_0"}, 160},
            {{0, "Compact8_Q4_K_DownQ8_0_SharedQ8_0", "Q4_K", "Q8_0", "Q8_0", nullptr}, 160},
        }};
        for (const auto &entry : cases)
        {
            const auto &recipe = entry.recipe;
            SCOPED_TRACE(recipe.name);
            const OriginalFFNFixtureGeometry shape{
                .hidden = 2560,
                .routed = entry.routed_width,
                .shared = 160,
                .experts = 512,
                .top_k = 10,
                .router_source = OriginalFFNRouterSource::Dense,
            };
            const auto &gate = quantizedVerifierFormat(recipe.gate);
            const auto &down = quantizedVerifierFormat(recipe.down);
            const auto &shared = quantizedVerifierFormat(recipe.shared);
            const auto &shared_down = recipe.shared_down ? quantizedVerifierFormat(recipe.shared_down) : shared;
            requireQuantizedVerifierSourceShape(shared_down, shape.hidden, shape.shared);
            requireQuantizedVerifierSourceShape(gate, shape.routed, shape.hidden);
            requireQuantizedVerifierSourceShape(down, shape.hidden, shape.routed);
            requireQuantizedVerifierSourceShape(shared, shape.shared, shape.hidden);
            const auto sources = sourceFormats(OriginalSourceQualification::ResidentFFN);
            const auto original = std::find_if(sources.begin(), sources.end(),
                                               [&](const auto &s) { return s.type == gate.tensor_type; });
            require(original != sources.end(), "Compact8 replay source factory");
            auto source = *original;
            source.name = recipe.name;
            source.down_quantized = &down;
            source.shared_quantized = &shared;
            if (recipe.shared_down) source.shared_down_quantized = &shared_down;
            source.expected_native_layout_groups = 0;

            const char *requested = std::getenv("LLAMINAR_TEST_RETAINED_HC_FFN_PCI");
            const std::array<std::string_view, 1> addresses{requested ? requested : ""};
            originalRankLocalReplay(DeviceType::ROCm, 1, [&](const auto &devices) {
                proveOriginalFinalization(
                    devices, false, OriginalSourceQualification::GroupedVerifierCompact8Replay, &source,
                    LocalFFNProgram::Original, shape);
            }, "gfx906", addresses.front().empty() ? std::span<const std::string_view>{} : std::span<const std::string_view>{addresses});
        }
    }

    /**
     * @test Focused Compact8 (`row_capacity <= 8`) captured-graph replay covering the HF UD-*
     *       codebook closure tuples: UD-Q3_K_XL (`IQ2_S/Q5_0 + Sh Q6_K/Q8_0`), defensive
     *       `Sh Q6_K/Q8_0` symmetry (`IQ3_XXS/Q2_0`, `IQ2_XXS/Q2_0`, `IQ2_XXS/IQ4_NL`),
     *       UD-Q5_K_XL (`Q5_K/Q8_0`), and UD-Q6_K_XL (`Q6_K/Q8_0`), proving `!uses_general_compat_shard`
     *       and 0-ULP strict bit-identity vs `HCFFN16`, serial `live = 1`, and reset replays.
     */
    TEST(FullNativeHCFFN, ROCmGroupedVerifierCompact8UDQuantSweepReplay)
    {
        struct Compact8Case
        {
            FullNativeHCFFNFamilyCase recipe;
            int routed_width;
        };
        const std::array<Compact8Case, 7> cases{{
            {{0, "Compact8_PredictorQ40_ShQ80", "Q4_0", "Q4_0", "Q8_0", nullptr}, 160},
            {{0, "Compact8_UDQ3KXL_IQ2S_DownQ5_0_ShQ6K_Q80", "IQ2_S", "Q5_0", "Q6_K", "Q8_0"}, 160},
            {{0, "Compact8_Sym_IQ3XXS_DownQ2_0_ShQ6K_Q80", "IQ3_XXS", "Q2_0", "Q6_K", "Q8_0"}, 128},
            {{0, "Compact8_Sym_IQ2XXS_DownQ2_0_ShQ6K_Q80", "IQ2_XXS", "Q2_0", "Q6_K", "Q8_0"}, 128},
            {{0, "Compact8_Sym_IQ2XXS_DownIQ4NL_ShQ6K_Q80", "IQ2_XXS", "IQ4_NL", "Q6_K", "Q8_0"}, 160},
            {{0, "Compact8_UDQ5KXL_Q5K_DownQ8_0_ShQ80", "Q5_K", "Q8_0", "Q8_0", nullptr}, 160},
            {{0, "Compact8_UDQ6KXL_Q6K_DownQ8_0_ShQ80", "Q6_K", "Q8_0", "Q8_0", nullptr}, 160},
        }};
        for (const auto &entry : cases)
        {
            const auto &recipe = entry.recipe;
            SCOPED_TRACE(recipe.name);
            const OriginalFFNFixtureGeometry shape{
                .hidden = 2560,
                .routed = entry.routed_width,
                .shared = 160,
                .experts = 512,
                .top_k = 10,
                .router_source = OriginalFFNRouterSource::Dense,
            };
            const auto &gate = quantizedVerifierFormat(recipe.gate);
            const auto &down = quantizedVerifierFormat(recipe.down);
            const auto &shared = quantizedVerifierFormat(recipe.shared);
            const auto &shared_down = recipe.shared_down ? quantizedVerifierFormat(recipe.shared_down) : shared;
            requireQuantizedVerifierSourceShape(shared_down, shape.hidden, shape.shared);
            requireQuantizedVerifierSourceShape(gate, shape.routed, shape.hidden);
            requireQuantizedVerifierSourceShape(down, shape.hidden, shape.routed);
            requireQuantizedVerifierSourceShape(shared, shape.shared, shape.hidden);
            const auto sources = sourceFormats(OriginalSourceQualification::ResidentFFN);
            const auto original = std::find_if(sources.begin(), sources.end(),
                                               [&](const auto &s) { return s.type == gate.tensor_type; });
            require(original != sources.end(), "Compact8 UD sweep replay source factory");
            auto source = *original;
            source.name = recipe.name;
            source.down_quantized = &down;
            source.shared_quantized = &shared;
            if (recipe.shared_down) source.shared_down_quantized = &shared_down;
            source.expected_native_layout_groups = 0;

            const char *requested = std::getenv("LLAMINAR_TEST_RETAINED_HC_FFN_PCI");
            const std::array<std::string_view, 1> addresses{requested ? requested : ""};
            originalRankLocalReplay(DeviceType::ROCm, 1, [&](const auto &devices) {
                proveOriginalFinalization(
                    devices, false, OriginalSourceQualification::GroupedVerifierCompact8Replay, &source,
                    LocalFFNProgram::Original, shape);
            }, "gfx906", addresses.front().empty() ? std::span<const std::string_view>{} : std::span<const std::string_view>{addresses});
        }
    }
} // namespace
} // namespace llaminar2::test
