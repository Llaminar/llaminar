/**
 * @file Test__CUDAMappedOverlayPrefillHCFFNReplay.cpp
 * @brief Captured CUDA replay proof for TieredOverlay O(1)-in-Lanes Region-1 & Region-2 megakernels.
 *
 * Exercises the real production CUDA TieredOverlay megakernels inside real captured CUDA graphs
 * on explicit `cudaStreamNonBlocking` streams (`cudaGraphGetNodes` node-count proofs + reset replay):
 *  1. `Region1RouteSlotPublicationAndRuntimeLedgerReplay`:
 *     - Drives real `makeGpuPreparedGemm` + `exportNativeQuantisedMatrixDesc` +
 *       `prepareCUDARetainedPrefillHCFFN` + `launchCUDARetainedPrefillHCFFN` with
 *       `mapped_overlay::Region1OverlayBinding` (`publish_runtime_route_ledger = 1`, both
 *       `preweight_route_slots = 1` and `preweight_route_slots = 0`), partial `local_compute_mask`,
 *       and padded `live_rows < row_capacity` (`64 -> 19`) plus `trimmed_terminal_m1` (`1 -> 1`)
 *       across specialized (`ShardIQ2`: `IQ2_XXS + Q2_0 + Q8_0`) and `GeneralCompat` (`Q4_K + Q6_K + Q8_0`).
 *     - Proves: exactly 1 kernel node in the captured `cudaGraph_t`, `0-ULP` bit-exact local
 *       canonical route slots vs unmasked `GeneralCompat` oracle, exact `0.0f` non-local slots,
 *       exact runtime route ledger + `-1 / 0.0f / -1` padded sentinels, and byte-identical reset replay.
 *  2. `Region2ReturnFoldGateZeroUlpAndFixedPointReplay`:
 *     - Drives real `prepareCUDAMappedOverlayReturnFoldGate` + `launchCUDAMappedOverlayReturnFoldGate`
 *       inside captured CUDA graphs across `M = 1, 8, 16, 64` (including padded `live_rows = 13 < 64`),
 *       exercising BOTH `peer_count = 1` (node-local sparse peer acquire/stage/validate/fold +
 *       `consumed_epoch` acknowledgment) AND `peer_count = 0` (single-root contract), BOTH
 *       `FP32` strict ascending-slot `0-ULP` fold AND `FixedPoint32Adaptive16` adaptive-16/32b wire fold,
 *       and fused `SharedExpertGate + ResidualAdd` + padded suffix zeroing.
 *     - Proves: exactly 1 kernel node in the captured `cudaGraph_t` (`0` MEM_OP wait nodes, `0` extra
 *       kernels), `0-ULP` bitwise parity (`memcmp == 0`) against independent host FP32 reference,
 *       exact `consumed_epoch` progression (`0 -> 1 -> 2`), and byte-identical captured replay.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cuda/moe/CUDAMoEOverlayActivationPacketKernels.h"
#include "kernels/cuda/moe/CUDAPrefillCpuHandover.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayDeviceHelpers.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "tensors/TensorClasses.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4::cuda::test_detail
{
    void *submittedGridProbeEntry() noexcept;
}

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace pf = llaminar2::cuda::retained_prefill_hc_ffn;
    namespace ovl = llaminar2::cuda::mapped_overlay;
    namespace r2 = llaminar2::cuda::mapped_overlay_return_fold_gate;

    void requireCUDA(cudaError_t err, const char *ctx)
    {
        if (err != cudaSuccess)
            throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
    }

    int selectVisibleCUDA0()
    {
        int count = 0;
        requireCUDA(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0)
            throw std::runtime_error("No visible CUDA device available for replay preflight");
        initializeCUDAHardwareMetadata();
        requireCUDA(cudaSetDevice(0), "cudaSetDevice(0)");
        return 0;
    }

    struct ScopedCUDAStream
    {
        cudaStream_t stream = nullptr;
        ScopedCUDAStream()
        {
            requireCUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        }
        ~ScopedCUDAStream()
        {
            if (stream)
            {
                (void)cudaStreamSynchronize(stream);
                (void)cudaStreamDestroy(stream);
            }
        }
        ScopedCUDAStream(const ScopedCUDAStream &) = delete;
        ScopedCUDAStream &operator=(const ScopedCUDAStream &) = delete;
    };

    struct ScopedCUDAGraphExec
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~ScopedCUDAGraphExec()
        {
            if (exec) (void)cudaGraphExecDestroy(exec);
            if (graph) (void)cudaGraphDestroy(graph);
        }
        ScopedCUDAGraphExec() = default;
        ScopedCUDAGraphExec(const ScopedCUDAGraphExec &) = delete;
        ScopedCUDAGraphExec &operator=(const ScopedCUDAGraphExec &) = delete;
    };

    template <typename T>
    struct DeviceArray
    {
        T *ptr = nullptr;
        std::size_t count = 0;

        DeviceArray() = default;
        explicit DeviceArray(std::size_t n) : count(n)
        {
            if (n > 0)
                requireCUDA(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
        }
        ~DeviceArray()
        {
            if (ptr) (void)cudaFree(ptr);
        }
        DeviceArray(DeviceArray &&o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }
        DeviceArray &operator=(DeviceArray &&o) noexcept
        {
            if (this != &o)
            {
                if (ptr) (void)cudaFree(ptr);
                ptr = o.ptr;
                count = o.count;
                o.ptr = nullptr;
                o.count = 0;
            }
            return *this;
        }
        DeviceArray(const DeviceArray &) = delete;
        DeviceArray &operator=(const DeviceArray &) = delete;

        void zero(cudaStream_t stream) const
        {
            if (ptr && count > 0)
                requireCUDA(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream), "cudaMemsetAsync");
        }
        void upload(const std::vector<T> &host, cudaStream_t stream) const
        {
            if (host.size() != count)
                throw std::runtime_error("DeviceArray::upload size mismatch");
            if (count > 0)
                requireCUDA(cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
                            "cudaMemcpyAsync H2D");
        }
        void uploadOne(const T &val, cudaStream_t stream) const
        {
            if (count != 1)
                throw std::runtime_error("DeviceArray::uploadOne count != 1");
            requireCUDA(cudaMemcpyAsync(ptr, &val, sizeof(T), cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync H2D one");
        }
        std::vector<T> download(cudaStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                            "cudaMemcpyAsync D2H");
                requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H");
            }
            return out;
        }
        T downloadOne(cudaStream_t stream) const
        {
            if (count != 1)
                throw std::runtime_error("DeviceArray::downloadOne count != 1");
            T out{};
            requireCUDA(cudaMemcpyAsync(&out, ptr, sizeof(T), cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync D2H one");
            requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H one");
            return out;
        }
    };

    struct PreparedCUDAQuantMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    std::uint16_t floatToHalfBits(float v)
    {
        const __half h = __float2half_rn(v);
        std::uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        return bits;
    }

    PreparedCUDAQuantMatrix prepareQuantMatrix(
        const char *fmt_label, int N, int K, std::uint32_t seed, DeviceId device,
        const std::string &name, bool force_pow2_iq2_d = false)
    {
        const auto &fmt = quantizedMoEVerifierFormat(fmt_label);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = fmt.create({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, seed);
        if (force_pow2_iq2_d)
        {
            const bool is_xxs = (std::string(fmt_label) == "IQ2_XXS");
            const std::size_t blk_bytes = is_xxs ? 66u : 82u;
            const std::size_t num_sb = (static_cast<std::size_t>(N) * static_cast<std::size_t>(K)) / 256u;
            std::vector<std::uint8_t> raw(num_sb * blk_bytes);
            std::memcpy(raw.data(), out.host_tensor->raw_data(), raw.size());
            const std::uint16_t d_pow2 = 0x3000u; // exact 0.125f
            for (std::size_t sb = 0; sb < num_sb; ++sb)
                std::memcpy(raw.data() + sb * blk_bytes, &d_pow2, sizeof(d_pow2));
            const std::vector<std::size_t> shape{static_cast<std::size_t>(N), static_cast<std::size_t>(K)};
            out.host_tensor = is_xxs
                ? std::unique_ptr<TensorBase>(std::make_unique<IQ2_XXSTensor>(shape, raw))
                : std::unique_ptr<TensorBase>(std::make_unique<IQ2_STensor>(shape, raw));
        }
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc) || !out.desc.valid())
            throw std::runtime_error("Failed to prepare CUDA NativeQuantised matrix for " + std::string(fmt_label));
        return out;
    }

    PreparedCUDAQuantMatrix prepareZeroQ8Matrix(int N, int K, DeviceId device, const std::string &name, std::uint32_t id)
    {
        const std::size_t bpr = static_cast<std::size_t>(K) / Q8_0Block::BLOCK_SIZE;
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * bpr * sizeof(Q8_0Block), 0u);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = std::make_unique<Q8_0Tensor>(
            std::vector<std::size_t>{static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{id}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc) || !out.desc.valid())
            throw std::runtime_error("Failed to prepare zero Q8_0 matrix " + name);
        return out;
    }

    pf::PrefillMatrixOperand makePrefillQuantOp(const DeviceNativeQuantisedMatrixDesc &desc)
    {
        pf::PrefillMatrixOperand op{};
        op.encoding = pf::WeightEncoding::NativeQuantised;
        op.quantised = desc;
        op.n = desc.n;
        op.k = desc.k;
        return op;
    }

    std::size_t countCapturedKernelNodes(cudaGraph_t graph)
    {
        std::size_t num_nodes = 0;
        requireCUDA(cudaGraphGetNodes(graph, nullptr, &num_nodes), "cudaGraphGetNodes count");
        std::vector<cudaGraphNode_t> nodes(num_nodes);
        if (num_nodes > 0)
            requireCUDA(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), "cudaGraphGetNodes list");
        std::size_t kernel_nodes = 0;
        for (cudaGraphNode_t node : nodes)
        {
            cudaGraphNodeType type{};
            requireCUDA(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
            if (type == cudaGraphNodeTypeKernel)
                ++kernel_nodes;
        }
        return kernel_nodes;
    }

#if CUDART_VERSION >= 13000
    /** @brief Count production kernel nodes including the child graphs that hold a control and its work.
     * The engine's per-layer budget counts the same nodes, so a separate protocol kernel cannot hide here. */
    std::size_t countHandoverKernels(cudaGraph_t graph)
    {
        std::size_t count = 0, kernels = 0;
        requireCUDA(cudaGraphGetNodes(graph, nullptr, &count), "hand-over node count");
        std::vector<cudaGraphNode_t> nodes(count);
        if (count) requireCUDA(cudaGraphGetNodes(graph, nodes.data(), &count), "hand-over nodes");
        for (const auto node : nodes)
        {
            cudaGraphNodeType type{};
            requireCUDA(cudaGraphNodeGetType(node, &type), "hand-over node type");
            kernels += type == cudaGraphNodeTypeKernel;
            if (type != cudaGraphNodeTypeGraph) continue;
            cudaGraph_t child{};
            requireCUDA(cudaGraphChildGraphNodeGetGraph(node, &child), "hand-over child");
            kernels += countHandoverKernels(child);
        }
        return kernels;
    }

    /**
     * @brief Replace the work leaf of one recorded control/work pair by a launch-shape probe.
     * @param graph Capture holding exactly this pair; the production selector and its handle stay intact.
     * @param shape Six device words receiving the submitted grid and block dimensions.
     * @return Cooperative residency of the production kernel, two processors being reserved as in production.
     */
    unsigned installHandoverGridProbe(cudaGraph_t graph, int ordinal, unsigned *shape)
    {
        std::size_t count = 1;
        cudaGraphNode_t site{}, selector{}, leaf{};
        requireCUDA(cudaGraphGetNodes(graph, &site, &count), "grid probe site");
        cudaGraph_t chain{};
        requireCUDA(cudaGraphChildGraphNodeGetGraph(site, &chain), "grid probe chain");
        requireCUDA(cudaGraphGetRootNodes(chain, &selector, &count), "grid probe selector");
        requireCUDA(cudaGraphNodeGetDependentNodes(selector, &leaf, nullptr, &count), "grid probe leaf");
        cudaKernelNodeParams work{};
        cudaKernelNodeAttrValue cooperative{};
        requireCUDA(cudaGraphKernelNodeGetParams(leaf, &work), "grid probe work");
        requireCUDA(cudaGraphKernelNodeGetAttribute(leaf, cudaKernelNodeAttributeCooperative, &cooperative), "grid probe role");
        if (count != 1 || !cooperative.cooperative || work.blockDim.x != 256u)
            throw std::runtime_error("The hand-over work node is not the expected cooperative leaf");
        int occupancy = 0;
        requireCUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, work.func, 256, work.sharedMemBytes), "grid probe residency");
        void *args[]{&shape};
        work.func = llaminar2::deepseek4::cuda::test_detail::submittedGridProbeEntry();
        work.kernelParams = args;
        work.sharedMemBytes = 0;
        requireCUDA(cudaGraphKernelNodeSetParams(leaf, &work), "install grid probe");
        const int sms = cudaHardwareMetadata().at(ordinal).sm_count;
        return static_cast<unsigned>(occupancy * (sms > 4 ? sms - 2 : sms));
    }

    /** @brief One protocol record that host and GPU share, as the colocated CPU service does in production. */
    template<class T>
    struct MappedRecord
    {
        T *host = nullptr, *device = nullptr;
        MappedRecord()
        {
            void *memory = nullptr;
            requireCUDA(cudaHostAlloc(&memory, sizeof(T), cudaHostAllocMapped), "mapped record");
            host = new (memory) T{};
            void *alias = nullptr;
            requireCUDA(cudaHostGetDevicePointer(&alias, memory, 0), "mapped record alias");
            device = static_cast<T *>(alias);
        }
        ~MappedRecord() { (void)cudaFreeHost(host); }
        MappedRecord(const MappedRecord &) = delete;
        MappedRecord &operator=(const MappedRecord &) = delete;
    };

    std::uint64_t loadProtocolWord(std::uint64_t &word) { return std::atomic_ref(word).load(std::memory_order_acquire); }
    void storeProtocolWord(std::uint64_t &word, std::uint64_t value) { std::atomic_ref(word).store(value, std::memory_order_release); }
#endif

    constexpr float kPrefillFixedScale = 4096.0f;
    constexpr float kPrefillFixedInvScale = 1.0f / 4096.0f;
    constexpr float kPrefillFixedClamp = 16000.0f;

    std::int32_t hostQuantizePrefillFixed32(float v) noexcept
    {
        const float clamped = std::clamp(v, -kPrefillFixedClamp, kPrefillFixedClamp);
        return static_cast<std::int32_t>(std::nearbyintf(clamped * kPrefillFixedScale));
    }
} // namespace

TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region1RouteSlotPublicationAndRuntimeLedgerReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 32;
    constexpr int kTopK = 2;
    constexpr int kFr = 160;
    constexpr int kFs = 256;

    auto hc_down = prepareZeroQ8Matrix(kR, 4 * kH, device, "ovl_r1.hc_down", 71010u);
    auto hc_up   = prepareZeroQ8Matrix(4 * kH, kR, device, "ovl_r1.hc_up", 71011u);
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 71001, device, "ovl_r1.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 71002, device, "ovl_r1.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 71003, device, "ovl_r1.sh_d");

    // Deterministic router weights:
    //  - Even rows -> top-2 experts {0 (local on CUDA:0), 2 (non-local -> participant 1)}
    //  - Odd  rows -> top-2 experts {1 (non-local -> participant 2), 3 (local on CUDA:0)}
    std::vector<std::uint16_t> h_router(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    h_router[static_cast<std::size_t>(0) * kH + 0] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(2) * kH + 0] = floatToHalfBits(2.0f);
    h_router[static_cast<std::size_t>(1) * kH + 1] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(3) * kH + 1] = floatToHalfBits(2.0f);

    std::vector<std::uint8_t> h_local_mask(kE, 0u);
    h_local_mask[0] = 1u;
    h_local_mask[3] = 1u;
    std::vector<std::int32_t> h_owner_part(kE, 2);
    h_owner_part[0] = 0;
    h_owner_part[2] = 1;
    h_owner_part[1] = 2;
    h_owner_part[3] = 0;

    struct CaseSpec
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        int row_cap;
        int live_rows;
        bool preweight_slots;
        bool force_compat;
    };
    const std::array<CaseSpec, 3> specs = {{
        {"ShardIQ2_M64_Live19_Preweighted", "IQ2_XXS", "Q2_0", 15, 26, 64, 19, true,  false},
        {"CompatQ45_M64_Live19_RawSlots",   "Q4_K",    "Q6_K", 4,  6,  64, 19, false, true},
        {"ShardIQ2_M1_TrimmedTerminal",     "IQ2_XXS", "Q2_0", 15, 26, 1,  1,  true,  false},
    }};

    std::uint64_t next_gen = 9101u;
    for (std::size_t ci = 0; ci < specs.size(); ++ci)
    {
        const auto &tc = specs[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;

        std::vector<float> h_trunk(static_cast<std::size_t>(M) * 4 * kH);
        for (int r = 0; r < M; ++r)
        {
            for (int b = 0; b < 4; ++b)
            {
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((r * 97 + b * 19 + c * 13 + ci * 7) * 2654435761u);
                    float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                    if (c == 0) v = ((r & 1) == 0) ? 2.0f : -2.0f;
                    if (c == 1) v = ((r & 1) == 0) ? -2.0f : 2.0f;
                    h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
                }
            }
        }
        std::vector<float> h_gain(4 * kH, 1.0f);
        std::vector<float> h_sh_gate(kH, 0.0f);

        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        const bool pow2_iq2 = (std::string(tc.gu_fmt) == "IQ2_XXS" || std::string(tc.gu_fmt) == "IQ2_S");
        for (int e = 0; e < 4; ++e)
        {
            const std::uint32_t sd = 72000u + static_cast<std::uint32_t>(ci) * 100u + static_cast<std::uint32_t>(e) * 3u;
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, sd + 0u, device, std::string("ovl_r1.g.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, sd + 1u, device, std::string("ovl_r1.u.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, sd + 2u, device, std::string("ovl_r1.d.") + std::to_string(ci) + "." + std::to_string(e), false);
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }

        DeviceArray<float> d_trunk(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_gain(4 * kH);
        DeviceArray<float> d_norm(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_raw_down(static_cast<std::size_t>(M) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(M) * kR);
        DeviceArray<float> d_read_logits(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::uint16_t> d_router(static_cast<std::size_t>(kE) * kH);
        DeviceArray<float> d_r_idx(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<float> d_r_wts(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(M) * kTopK * kH);
        DeviceArray<float> d_routed(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::int32_t> d_live_rows(1);
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        DeviceArray<std::uint8_t> d_local_mask(kE);
        DeviceArray<std::int32_t> d_rt_eids(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<float> d_rt_wts(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<std::int32_t> d_rt_parts(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<DeviceMoELayerRuntime> d_rt_layer(1);
        DeviceArray<ovl::Region1OverlayBinding> d_ovl(1);

        const std::size_t base_scratch = pf::retainedCUDAPrefillHCFFNScratchBytes(M, kH, kR, kE, kTopK, kFr, kFs);
        const std::size_t cta_scratch_bytes = 256u * ovl::kRegion1OverlayCtaScratchStrideBytes + 64u;
        DeviceArray<std::uint8_t> d_scratch(base_scratch + cta_scratch_bytes);

        d_trunk.upload(h_trunk, s.stream);
        d_gain.upload(h_gain, s.stream);
        d_router.upload(h_router, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);
        d_local_mask.upload(h_local_mask, s.stream);

        DeviceMoELayerRuntime h_rt{};
        h_rt.active_bank = 0u;
        h_rt.route_expert_ids = d_rt_eids.ptr;
        h_rt.route_weights = d_rt_wts.ptr;
        h_rt.route_participant_ids = d_rt_parts.ptr;
        for (int e = 0; e < kE; ++e)
        {
            h_rt.banks[0].experts[e].owner_participant = h_owner_part[e];
            h_rt.banks[0].experts[e].gate = h_gd[e];
            h_rt.banks[0].experts[e].up   = h_ud[e];
            h_rt.banks[0].experts[e].down = h_dd[e];
            h_rt.banks[0].local_compute_mask[e] = h_local_mask[e];
        }
        d_rt_layer.uploadOne(h_rt, s.stream);

        ovl::Region1OverlayBinding h_ovl{};
        h_ovl.runtime_layer = d_rt_layer.ptr;
        h_ovl.direct_local_mask = d_local_mask.ptr;
        h_ovl.routing_indices = d_r_idx.ptr;
        h_ovl.routing_weights = d_r_wts.ptr;
        h_ovl.route_partials = d_partials.ptr;
        h_ovl.cta_scratch = d_scratch.ptr + base_scratch;
        h_ovl.row_capacity = M;
        h_ovl.top_k = kTopK;
        h_ovl.hidden = kH;
        h_ovl.publish_runtime_route_ledger = 1u;
        h_ovl.preweight_route_slots = tc.preweight_slots ? 1u : 0u;
        d_ovl.uploadOne(h_ovl, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makeInv = [&](bool with_overlay, bool force_compat) {
            pf::PrefillHCFFNInvocation inv{};
            inv.row_capacity = M;
            inv.live_rows = d_live_rows.ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            inv.hc_down = makePrefillQuantOp(hc_down.desc);
            inv.hc_raw_down_out = d_raw_down.ptr;
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up = makePrefillQuantOp(hc_up.desc);
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = pf::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router.ptr;
            inv.router_weights.n = kE;
            inv.router_weights.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makePrefillQuantOp(sh_g.desc);
            inv.shared_up   = makePrefillQuantOp(sh_u.desc);
            inv.shared_down = makePrefillQuantOp(sh_d.desc);
            inv.shared_gate_inp = with_overlay ? nullptr : d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs   = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            inv.direct_local_mask = with_overlay ? d_local_mask.ptr : nullptr;
            inv.runtime_layer = with_overlay ? d_rt_layer.ptr : nullptr;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = with_overlay ? nullptr : d_routed.ptr;
            inv.combined_out = with_overlay ? nullptr : d_combined.ptr;
            inv.overlay = with_overlay ? d_ovl.ptr : nullptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = base_scratch;
            inv.routed_gate_up_codebook_mask = (1ull << tc.gu_cb) | (force_compat ? (1ull << 19) : 0ull);
            inv.routed_down_codebook_mask    = (1ull << tc.dn_cb) | (force_compat ? (1ull << 19) : 0ull);
            inv.routed_gate_up_all_coded     = all_coded && !force_compat;
            return inv;
        };

        // 1) Oracle pass: unmasked GeneralCompat (for M == 1, run unmasked overlay-mode GeneralCompat
        //    since stationary fold_and_combine enforces row_capacity >= 2).
        const std::uint64_t oracle_gen = next_gen++;
        pf::PrefillHCFFNInvocation oracle_inv = makeInv(/*with_overlay=*/false, /*force_compat=*/true);
        ovl::Region1OverlayBinding h_oracle_ovl = h_ovl;
        h_oracle_ovl.direct_local_mask = nullptr;
        h_oracle_ovl.runtime_layer = nullptr;
        h_oracle_ovl.publish_runtime_route_ledger = 0u;
        h_oracle_ovl.preweight_route_slots = 0u;
        DeviceArray<ovl::Region1OverlayBinding> d_oracle_ovl(1);
        d_oracle_ovl.uploadOne(h_oracle_ovl, s.stream);
        if (M == 1)
        {
            oracle_inv.overlay = d_oracle_ovl.ptr;
            oracle_inv.shared_gate_inp = nullptr;
            oracle_inv.routed_out = nullptr;
            oracle_inv.combined_out = nullptr;
        }
        const auto oracle_adm = pf::prepareCUDARetainedPrefillHCFFN(device, oracle_inv, oracle_gen);
        ASSERT_EQ(oracle_adm.shard, pf::PrefillHCFFNCodebookShard::GeneralCompat);

        d_partials.zero(s.stream);
        d_combined.zero(s.stream);
        pf::launchCUDARetainedPrefillHCFFN(oracle_adm, s.stream, oracle_gen);
        requireCUDA(cudaStreamSynchronize(s.stream), "sync oracle");
        const auto oracle_r_idx = d_r_idx.download(s.stream);
        const auto oracle_partials = d_partials.download(s.stream);

        // 2) Production Region-1 TieredOverlay pass inside a real captured CUDA graph!
        const std::uint64_t ovl_gen = next_gen++;
        pf::PrefillHCFFNInvocation ovl_inv = makeInv(/*with_overlay=*/true, /*force_compat=*/tc.force_compat);
        const auto ovl_adm = pf::prepareCUDARetainedPrefillHCFFN(device, ovl_inv, ovl_gen);
        if (!tc.force_compat)
            ASSERT_EQ(ovl_adm.shard, pf::PrefillHCFFNCodebookShard::ShardIQ2);

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "BeginCapture R1");
        pf::launchCUDARetainedPrefillHCFFN(ovl_adm, s.stream, ovl_gen);
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture R1");
        EXPECT_EQ(countCapturedKernelNodes(cap.graph), 1u)
            << "Region-1 TieredOverlay megakernel must record exactly 1 CUDA kernel node";
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate R1");

        auto runCaptured = [&]() {
            // Poison route_partials & ledger before launch to prove zero stale reads.
            std::vector<float> poison_partials(static_cast<std::size_t>(M) * kTopK * kH, 7.5f);
            std::vector<std::int32_t> poison_i32(static_cast<std::size_t>(M) * kTopK, 999);
            std::vector<float> poison_f32(static_cast<std::size_t>(M) * kTopK, -3.25f);
            d_partials.upload(poison_partials, s.stream);
            d_rt_eids.upload(poison_i32, s.stream);
            d_rt_parts.upload(poison_i32, s.stream);
            d_rt_wts.upload(poison_f32, s.stream);
            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch R1");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync R1");
        };

        runCaptured();
        const auto run1_r_wts    = d_r_wts.download(s.stream);
        const auto run1_partials = d_partials.download(s.stream);
        const auto run1_eids     = d_rt_eids.download(s.stream);
        const auto run1_wts      = d_rt_wts.download(s.stream);
        const auto run1_parts    = d_rt_parts.download(s.stream);

        // Verify runtime route ledger on live rows AND exact sentinels on padded rows.
        for (int r = 0; r < M; ++r)
        {
            for (int k = 0; k < kTopK; ++k)
            {
                const int flat = r * kTopK + k;
                if (r < live_M)
                {
                    const std::int32_t exp_eid = static_cast<std::int32_t>(oracle_r_idx[flat]);
                    EXPECT_EQ(run1_eids[flat], exp_eid) << "row=" << r << " slot=" << k;
                    EXPECT_EQ(std::memcmp(&run1_wts[flat], &run1_r_wts[flat], sizeof(float)), 0)
                        << "row=" << r << " slot=" << k;
                    EXPECT_EQ(run1_parts[flat], h_owner_part[exp_eid]) << "row=" << r << " slot=" << k;

                    const bool is_local = (h_local_mask[exp_eid] != 0u);
                    const float w = run1_r_wts[flat];
                    for (int c = 0; c < kH; ++c)
                    {
                        const std::size_t idx = static_cast<std::size_t>(flat) * kH + c;
                        const float got = run1_partials[idx];
                        const float expected = is_local
                            ? (tc.preweight_slots ? (w * oracle_partials[idx]) : oracle_partials[idx])
                            : 0.0f;
                        ASSERT_EQ(std::memcmp(&got, &expected, sizeof(float)), 0)
                            << "0-ULP mismatch row=" << r << " slot=" << k << " col=" << c
                            << " local=" << is_local << " got=" << got << " exp=" << expected;
                    }
                }
                else
                {
                    EXPECT_EQ(run1_eids[flat], -1) << "padded sentinel row=" << r << " slot=" << k;
                    EXPECT_EQ(run1_wts[flat], 0.0f) << "padded sentinel row=" << r << " slot=" << k;
                    EXPECT_EQ(run1_parts[flat], -1) << "padded sentinel row=" << r << " slot=" << k;
                }
            }
        }

        // Byte-identical captured reset replay on all live slots and full runtime route ledger!
        runCaptured();
        const auto run2_partials = d_partials.download(s.stream);
        const auto run2_eids     = d_rt_eids.download(s.stream);
        const auto run2_wts      = d_rt_wts.download(s.stream);
        const auto run2_parts    = d_rt_parts.download(s.stream);
        const std::size_t live_partial_bytes = static_cast<std::size_t>(live_M) * kTopK * kH * sizeof(float);
        EXPECT_EQ(std::memcmp(run1_partials.data(), run2_partials.data(), live_partial_bytes), 0);
        EXPECT_EQ(run1_eids, run2_eids);
        EXPECT_EQ(std::memcmp(run1_wts.data(), run2_wts.data(), run1_wts.size() * sizeof(float)), 0);
        EXPECT_EQ(run1_parts, run2_parts);
    }
}

TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region2ReturnFoldGateZeroUlpAndFixedPointReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kH = 2560;
    constexpr int kTopK = 6;

    struct R2Case
    {
        const char *label;
        int row_cap;
        int live_rows;
        std::uint32_t peer_count;
        MoENodeLocalRoutePayloadPrecision precision;
        bool has_shared_gate;
        bool fuse_peer_shared_reduce;
        bool cohort = false;
    };
    const std::array<R2Case, 14> cases = {{
        {"M1_Peer1_FP32_SharedGate",                 1,  1,  1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M1_Peer1_FP32_FusedPeerSharedGate",        1,  1,  1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  true},
        {"M8_Peer1_FP32_SharedGate",                 8,  8,  1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M16_Peer0_FP32_NoGate",                    16, 16, 0u, MoENodeLocalRoutePayloadPrecision::FP32,                   false, false},
        {"M16_Peer1_FP32_SharedGate",                16, 16, 1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M64_Live13_Peer1_FP32_SharedGate",         64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M64_Live13_Peer1_FP32_FusedPeerShared",    64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  true},
        {"M64_Live13_Peer1_Fixed16_Gate",            64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  false},
        {"M64_Live13_Peer1_Fixed16_FusedPeerShared", 64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  true},
        {"M1_RawCohort", 1, 1, 1u, MoENodeLocalRoutePayloadPrecision::FP32, false, false, true},
        {"M2_RawCohort", 2, 2, 1u, MoENodeLocalRoutePayloadPrecision::FP32, false, false, true},
        {"M6_RawCohort", 6, 6, 1u, MoENodeLocalRoutePayloadPrecision::FP32, false, false, true}, // More than 32 slots.
        {"M8_RawCohort", 8, 8, 1u, MoENodeLocalRoutePayloadPrecision::FP32, false, false, true},
        {"M257_RawCohort", 257, 257, 1u, MoENodeLocalRoutePayloadPrecision::FP32, false, false, true},
    }};

    std::uint64_t next_gen = 9501u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;
        const std::uint32_t total_slots = static_cast<std::uint32_t>(M * kTopK);
        const bool fixed_pt =
            (M > 1 && tc.precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16);

        // Route assignments across slots:
        //  - slot % 3 == 0: root (participant 0)
        //  - slot % 3 == 1: peer (participant 1) when peer_count == 1, else root (0)
        //  - slot % 3 == 2: remote materialized in root canonical bank (participant -1)
        //  - padded rows (row >= live_M): participant -1
        std::vector<std::int32_t> h_parts(total_slots, -1);
        for (int r = 0; r < live_M; ++r)
        {
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                if (k % 3 == 0)
                    h_parts[sl] = 0;
                else if (k % 3 == 1)
                    h_parts[sl] = (tc.peer_count > 0u) ? 1 : 0;
                else
                    h_parts[sl] = -1;
            }
        }

        // Raw GPU fragments share each local slot. External slots already
        // contain a weighted CPU return: a second multiply must be visible.
        std::vector<float> h_weights(total_slots);
        for (std::uint32_t slot = 0; slot < total_slots; ++slot)
            h_weights[slot] = 0.125f * static_cast<float>(1u + slot % 5u);

        // Exact dyadic FP32 values for local/remote/peer slots + shared_output.
        constexpr float kRootCpuSlotPoison = -999.25f;
        std::vector<float> h_root_slots(static_cast<std::size_t>(total_slots) * kH, kRootCpuSlotPoison);
        std::vector<float> h_peer_fp32(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<float> h_peer_wire(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<std::uint64_t> h_slot_epochs(total_slots, 0u);
        std::vector<float> h_norm_in(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_sh_gate(kH, 0.0f); // dot == 0 -> exact sigmoid(0) == 0.5f (0-ULP!)
        std::vector<float> h_sh_out(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_peer_sh_out(static_cast<std::size_t>(M) * kH, 0.0f);

        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                const std::uint32_t h = static_cast<std::uint32_t>((r * 53 + c * 11 + ci * 29) * 2654435761u);
                h_norm_in[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>(h & 0x3Fu) - 32) * 0.015625f;
                h_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 6) & 0x3Fu) - 32) * 0.03125f;
                h_peer_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 12) & 0x3Fu) - 32) * 0.03125f;
            }
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                const std::size_t base = static_cast<std::size_t>(sl) * kH;
                const std::int32_t part = h_parts[sl];
                // Make every other peer slot wide (> 32767 in Q14) to exercise BOTH 16-bit and 32-bit adaptive wire!
                const bool make_wide = fixed_pt && (part == 1) && ((r & 1) == 1);
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((sl * 131 + c * 17 + ci * 7) * 2654435761u);
                    float v = (static_cast<int>(h & 0x7Fu) - 64) * 0.015625f;
                    if (make_wide && c == 0)
                        v = 10.5f; // 10.5 * 4096 = 43008 > 32767 -> forces 32-bit wide lane!
                    if (tc.cohort && part >= 0)
                    {
                        h_root_slots[base + c] = v;
                        h_peer_fp32[base + c] = 0.25f - 0.5f * v;
                    }
                    else if (part == 0)
                    {
                        h_root_slots[base + c] = v;
                    }
                    else if (part == -1)
                    {
                        if (fixed_pt)
                        {
                            const std::int32_t q = hostQuantizePrefillFixed32(v);
                            std::memcpy(&h_root_slots[base + c], &q, sizeof(q));
                        }
                        else
                        {
                            h_root_slots[base + c] = v;
                        }
                    }
                    else if (part == 1)
                    {
                        h_peer_fp32[base + c] = v;
                    }
                }
                if (part == 1 || (tc.cohort && part == 0))
                {
                    if (fixed_pt)
                    {
                        if (make_wide)
                        {
                            auto *dst_i32 = reinterpret_cast<std::int32_t *>(h_peer_wire.data() + base);
                            for (int c = 0; c < kH; ++c)
                                dst_i32[c] = hostQuantizePrefillFixed32(h_peer_fp32[base + c]);
                            h_slot_epochs[sl] = (std::uint64_t{1} << 63u) | 1u;
                        }
                        else
                        {
                            auto *dst_i16 = reinterpret_cast<std::int16_t *>(h_peer_wire.data() + base);
                            for (int c = 0; c < kH; ++c)
                                dst_i16[c] = static_cast<std::int16_t>(hostQuantizePrefillFixed32(h_peer_fp32[base + c]));
                            h_slot_epochs[sl] = 1u;
                        }
                    }
                    else
                    {
                        std::memcpy(h_peer_wire.data() + base, h_peer_fp32.data() + base, kH * sizeof(float));
                        h_slot_epochs[sl] = 1u;
                    }
                }
            }
        }

        // Independent host reference computing exact ascending-slot FP32 or FixedPoint32Adaptive16 fold + SharedGate.
        std::vector<float> ref_routed(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> ref_combined(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> ref_shared_gated(static_cast<std::size_t>(M) * kH, 0.0f);
        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                float routed_val = 0.0f;
                if (fixed_pt)
                {
                    std::int32_t acc = 0;
                    for (int k = 0; k < kTopK; ++k)
                    {
                        const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        const std::int32_t part = h_parts[sl];
                        if (part == 0)
                            acc += hostQuantizePrefillFixed32(h_root_slots[base + c]);
                        else if (part == -1)
                        {
                            std::int32_t q = 0;
                            std::memcpy(&q, &h_root_slots[base + c], sizeof(q));
                            acc += q;
                        }
                        else if (part == 1)
                            acc += hostQuantizePrefillFixed32(h_peer_fp32[base + c]);
                    }
                    routed_val = static_cast<float>(acc) * kPrefillFixedInvScale;
                }
                else
                {
                    float acc = 0.0f;
                    for (int k = 0; k < kTopK; ++k)
                    {
                        const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        const std::int32_t part = h_parts[sl];
                        const float contrib = tc.cohort && part >= 0
                            ? (h_root_slots[base + c] + h_peer_fp32[base + c]) * h_weights[sl]
                            : (part == 1) ? h_peer_fp32[base + c] : h_root_slots[base + c];
                        acc = acc + contrib;
                    }
                    routed_val = acc;
                }
                const std::size_t idx = static_cast<std::size_t>(r) * kH + c;
                ref_routed[idx] = routed_val;
                if (tc.has_shared_gate)
                {
                    const float sh_sum = (tc.fuse_peer_shared_reduce && tc.peer_count > 0u)
                        ? (h_sh_out[idx] + h_peer_sh_out[idx])
                        : h_sh_out[idx];
                    const float sg = 0.5f * sh_sum;
                    ref_shared_gated[idx] = sg;
                    ref_combined[idx] = routed_val + sg;
                }
            }
        }

        DeviceArray<std::int32_t> d_parts(total_slots);
        DeviceArray<float> d_root_slots(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_mapped(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_staged(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<std::uint64_t> d_slot_epochs(total_slots);
        DeviceArray<MoENodeLocalRouteLaneControl> d_peer_ctrl(1);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> d_peers(1);
        DeviceArray<std::int32_t> d_val_status(1);
        DeviceArray<std::int32_t> d_live_rows(1);
        DeviceArray<float> d_dense_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_norm_in(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_peer_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_gate_scratch(M);

        d_parts.upload(h_parts, s.stream);
        d_root_slots.upload(h_root_slots, s.stream);
        d_peer_mapped.upload(h_peer_wire, s.stream);
        d_peer_staged.zero(s.stream);
        d_slot_epochs.upload(h_slot_epochs, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_norm_in.upload(h_norm_in, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_peer_sh_out.upload(h_peer_sh_out, s.stream);

        MoENodeLocalRouteLaneControl h_ctrl{};
        h_ctrl.producer_participant = 1;
        h_ctrl.root_participant = 0;
        h_ctrl.route_capacity = total_slots;
        h_ctrl.d_model = kH;
        h_ctrl.produced_epoch = 1u;
        h_ctrl.consumed_epoch = 0u;
        d_peer_ctrl.uploadOne(h_ctrl, s.stream);

        MoENodeLocalRoutePeerDeviceBinding h_peer{};
        h_peer.control = d_peer_ctrl.ptr;
        h_peer.slot_epochs = d_slot_epochs.ptr;
        // Match direct peer reads on the mapped cohort and retain staged coverage otherwise.
        h_peer.route_payload = tc.cohort ? d_peer_mapped.ptr : d_peer_staged.ptr;
        h_peer.mapped_route_payload = d_peer_mapped.ptr;
        h_peer.producer_participant = 1;
        h_peer.route_capacity = total_slots;
        h_peer.d_model = kH;
        h_peer.shared_payload = d_peer_sh_out.ptr;
        h_peer.mapped_shared_payload = d_peer_sh_out.ptr;
        d_peers.uploadOne(h_peer, s.stream);

        r2::MappedOverlayReturnFoldGateInvocation inv{};
        inv.row_capacity = M;
        inv.top_k = kTopK;
        inv.d_model = kH;
        inv.live_rows = d_live_rows.ptr;
        inv.has_route_fold = true;
        inv.route_consume.peers = (tc.peer_count > 0u) ? d_peers.ptr : nullptr;
        inv.route_consume.peer_count = tc.peer_count;
        inv.route_consume.root_canonical_route_contributions = d_root_slots.ptr;
        inv.route_consume.domain_assignment.participant_ids = d_parts.ptr;
        inv.route_consume.domain_assignment.capacity = total_slots;
        inv.route_consume.external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank;
        inv.route_consume.dense_output = d_dense_out.ptr;
        inv.route_consume.validation_status = d_val_status.ptr;
        inv.route_consume.root_participant = 0;
        inv.route_consume.physical_rows = static_cast<std::uint32_t>(M);
        inv.route_consume.top_k = static_cast<std::uint32_t>(kTopK);
        inv.route_consume.d_model = static_cast<std::uint32_t>(kH);
        inv.route_consume.ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        inv.route_consume.payload_precision = tc.precision;
        DeviceArray<float> d_weights(total_slots);
        if (tc.cohort)
        {
            d_weights.upload(h_weights, s.stream);
            inv.route_consume.ownership = MoENodeLocalRouteOwnership::ContinuationCohort;
            inv.route_consume.cohort_route_weights = d_weights.ptr;
            inv.route_consume.cohort_route_capacity = total_slots;
        }
        inv.has_shared_gate = tc.has_shared_gate;
        inv.fuse_peer_shared_reduce = tc.fuse_peer_shared_reduce;
        if (tc.has_shared_gate)
        {
            inv.normalized_input = d_norm_in.ptr;
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.combined_output = d_combined_out.ptr;
            inv.gate_factors_scratch = d_gate_scratch.ptr;
        }

        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture R2");
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture R2");
        EXPECT_EQ(countCapturedKernelNodes(cap.graph), 1u)
            << "Region-2 ReturnFoldGate megakernel must record exactly 1 CUDA kernel node";
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate R2");

        // Execute 2 consecutive epochs through the exact same captured graph (no recapture!).
        std::vector<float> epoch1_routed, epoch1_combined, epoch1_shared;
        for (std::uint64_t epoch = 1u; epoch <= 2u; ++epoch)
        {
            if (tc.peer_count > 0u)
            {
                h_ctrl.produced_epoch = epoch;
                h_ctrl.consumed_epoch = epoch - 1u;
                d_peer_ctrl.uploadOne(h_ctrl, s.stream);
                for (std::uint32_t sl = 0u; sl < total_slots; ++sl)
                {
                    if (h_parts[sl] == 1 || (tc.cohort && h_parts[sl] == 0))
                    {
                        const std::uint64_t wide_bit = h_slot_epochs[sl] & (std::uint64_t{1} << 63u);
                        h_slot_epochs[sl] = wide_bit | epoch;
                    }
                }
                d_slot_epochs.upload(h_slot_epochs, s.stream);
            }
            // Poison outputs + upload fresh shared_output (in-place gated) before replay.
            std::vector<float> poison_out(static_cast<std::size_t>(M) * kH, -123.5f);
            d_dense_out.upload(poison_out, s.stream);
            if (tc.has_shared_gate)
            {
                d_sh_out.upload(h_sh_out, s.stream);
                d_combined_out.upload(poison_out, s.stream);
            }

            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch R2");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync R2");

            EXPECT_EQ(d_val_status.downloadOne(s.stream),
                      static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success));
            if (tc.peer_count > 0u)
                EXPECT_EQ(d_peer_ctrl.downloadOne(s.stream).consumed_epoch, epoch);

            const auto got_routed = d_dense_out.download(s.stream);
            ASSERT_EQ(std::memcmp(got_routed.data(), ref_routed.data(), got_routed.size() * sizeof(float)), 0)
                << "0-ULP routed mismatch on epoch=" << epoch;

            if (tc.has_shared_gate)
            {
                const auto got_shared = d_sh_out.download(s.stream);
                const auto got_combined = d_combined_out.download(s.stream);
                ASSERT_EQ(std::memcmp(got_shared.data(), ref_shared_gated.data(), got_shared.size() * sizeof(float)), 0)
                    << "0-ULP shared_output mismatch on epoch=" << epoch;
                ASSERT_EQ(std::memcmp(got_combined.data(), ref_combined.data(), got_combined.size() * sizeof(float)), 0)
                    << "0-ULP combined_output mismatch on epoch=" << epoch;
                if (epoch == 1u)
                {
                    epoch1_shared = got_shared;
                    epoch1_combined = got_combined;
                }
                else
                {
                    EXPECT_EQ(std::memcmp(epoch1_shared.data(), got_shared.data(), got_shared.size() * sizeof(float)), 0);
                    EXPECT_EQ(std::memcmp(epoch1_combined.data(), got_combined.data(), got_combined.size() * sizeof(float)), 0);
                }
            }
            if (epoch == 1u)
                epoch1_routed = got_routed;
            else
                EXPECT_EQ(std::memcmp(epoch1_routed.data(), got_routed.data(), got_routed.size() * sizeof(float)), 0);
        }
#if CUDART_VERSION >= 13000
        if (!tc.cohort) continue;
        // Split the exact same fixture at the communication boundary. No
        // dense output or weight lease may reach this collective. The next
        // ingress owns multiplication, including when a peer changes tiers.
        inv.cohort_slot_sums = d_root_slots.ptr;
        EXPECT_FALSE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));
        inv.route_consume.dense_output = nullptr;
        EXPECT_FALSE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));
        inv.route_consume.cohort_route_weights = nullptr;
        inv.route_consume.cohort_route_capacity = 0;
        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));
        // Drive the producer too: a stale positive assignment beyond the live
        // prefix must never put even one extra slot or epoch on the wire.
        const MoENodeLocalRoutePublishLaunch publish{.lane = h_peer,
            .canonical_route_contributions = d_peer_staged.ptr,
            .domain_assignment = inv.route_consume.domain_assignment, .live_route_slots = total_slots,
            .ownership = MoENodeLocalRouteOwnership::ContinuationCohort,
            .counted_rows = d_live_rows.ptr, .counted_top_k = kTopK};
        // Former CPU slots must also have nonzero GPU fragments when reassigned.
        // Otherwise dropping the only winner of the final ballot would add zero.
        for (std::size_t i = 0; i < h_peer_fp32.size(); ++i)
            if (h_parts[i / kH] < 0) h_peer_fp32[i] = 0.125f * (1u + i % 7u);
        d_peer_staged.upload(h_peer_fp32, s.stream);
        CUDAGraphCapture transfer(s.stream, ordinal);
        ASSERT_TRUE(transfer.beginCapture());
        ASSERT_TRUE(cudaMoEOverlayPublishNodeLocalCanonicalRoutes(&publish, ordinal, s.stream));
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
        ASSERT_TRUE(transfer.endCapture());
        ASSERT_TRUE(transfer.instantiate());
        ASSERT_EQ(transfer.loweredLiveLaunchSiteCount(), 2u);
        EXPECT_EQ(countHandoverKernels(transfer.graph()), 4u) << "one control and one work node on each side";
        // Separate captures witness both actual submissions. Keep the production
        // selectors and argument handles; never include these probes in the
        // byte-equivalence graph above.
        CUDAGraphCapture sparseWitness(s.stream, ordinal), rootWitness(s.stream, ordinal);
        ASSERT_TRUE(sparseWitness.beginCapture());
        ASSERT_TRUE(cudaMoEOverlayPublishNodeLocalCanonicalRoutes(&publish, ordinal, s.stream));
        ASSERT_TRUE(sparseWitness.endCapture());
        ASSERT_TRUE(rootWitness.beginCapture());
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
        ASSERT_TRUE(rootWitness.endCapture());
        DeviceArray<unsigned> sparseShape(6), rootShape(6);
        const unsigned sparseResident = std::min(256u, installHandoverGridProbe(sparseWitness.graph(), ordinal, sparseShape.ptr));
        const unsigned resident = installHandoverGridProbe(rootWitness.graph(), ordinal, rootShape.ptr);
        ASSERT_TRUE(sparseWitness.instantiate());
        ASSERT_TRUE(rootWitness.instantiate());
        const auto placement = h_parts;
        const std::vector<float> dirty(h_peer_fp32.size(), -142.f);
        std::uint64_t epoch = 2;
        for (const int active : {M, 1, 0, std::min(M, 7), M, M, M, M})
        {
            ++epoch;
            const unsigned active_slots = static_cast<unsigned>(active * kTopK);
            h_parts = placement;
            if (epoch == 4 || epoch == 9) std::fill_n(h_parts.begin(), active_slots, -1); // CPU only.
            if (epoch == 10)
            {
                // The only GPU payload is in the last ballot of the full bucket.
                std::fill_n(h_parts.begin(), active_slots, -1);
                h_parts[active_slots - 1] = 0;
            }
            if (epoch == 6) std::fill_n(h_parts.begin(), active_slots, 0);  // Reassign in place.
            if (epoch == 7)
            {
                // Every owned slot maps to CTA zero with original-slot strides.
                std::fill_n(h_parts.begin(), active_slots, -1);
                const unsigned stride = active_slots >= 1024u ? 32u : 2u;
                for (unsigned i = 0; i < stride; ++i) h_parts[i * stride] = 0;
            }
            d_parts.upload(h_parts, s.stream);
            d_peer_mapped.upload(dirty, s.stream);
            auto wire = dirty;
            auto expected = h_root_slots;
            for (unsigned sl = 0; sl < active_slots; ++sl)
            {
                if (h_parts[sl] < 0) continue; // Already-weighted CPU row.
                h_slot_epochs[sl] = epoch;
                for (int c = 0; c < kH; ++c)
                {
                    const auto i = std::size_t(sl) * kH + c;
                    wire[i] = h_peer_fp32[i];
                    expected[i] += wire[i];
                }
            }
            // Start with the prior epoch's exact control, tags and dirty payload.
            d_root_slots.upload(h_root_slots, s.stream);
            d_live_rows.uploadOne(active, s.stream);
            ASSERT_TRUE(transfer.launch());
            requireCUDA(cudaStreamSynchronize(s.stream), "cohort slot transfer");
            EXPECT_EQ(d_peer_ctrl.downloadOne(s.stream).consumed_epoch, epoch);
            EXPECT_EQ(d_slot_epochs.download(s.stream), h_slot_epochs);
            const auto sent = d_peer_mapped.download(s.stream);
            ASSERT_EQ(std::memcmp(wire.data(), sent.data(), wire.size() * sizeof(float)), 0);
            EXPECT_EQ(d_val_status.downloadOne(s.stream), static_cast<int>(MoENodeLocalRouteExchangeCode::Success));
            const auto actual = d_root_slots.download(s.stream);
            ASSERT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0)
                << "raw slot, external slot or inactive tail changed at active=" << active;

            // Without GPU-owned slots the sending control releases an epoch that no
            // probe acknowledges. Restore the lane before the next production replay.
            const auto prior = d_peer_ctrl.downloadOne(s.stream);
            sparseShape.zero(s.stream);
            rootShape.zero(s.stream);
            ASSERT_TRUE(sparseWitness.launch());
            ASSERT_TRUE(rootWitness.launch());
            requireCUDA(cudaStreamSynchronize(s.stream), "cohort grid witness");
            const unsigned owned = std::count_if(h_parts.begin(), h_parts.begin() + active_slots, [](int id) { return id >= 0; });
            const auto shape = [](unsigned blocks) {
                return blocks ? std::vector<unsigned>{blocks, 1, 1, 256, 1, 1} : std::vector<unsigned>(6);
            };
            EXPECT_EQ(sparseShape.download(s.stream), shape(std::min(owned, sparseResident)));
            const unsigned payloadTiles = owned * ((kH + 255u) / 256u);
            EXPECT_EQ(rootShape.download(s.stream), shape(std::min(resident, std::max(1u, payloadTiles))));
            d_peer_ctrl.uploadOne(prior, s.stream);
        }

        // The rows of a serving session have one launch on the sending side, also beyond 32 slots.
        for (const bool session : {false, true})
        {
            if (M > 8) break;
            SCOPED_TRACE(session ? "session" : "fixed rows");
            // Fixed decode and a fixed verifier width have no live-row selector. The sole peer
            // progress block must cover every tile of every owned slot, or just the epoch.
            auto fixed = publish;
            fixed.counted_rows = nullptr;
            fixed.counted_top_k = 0;
            fixed.session_decode = session;
            ASSERT_TRUE(fixed.valid());
            inv.live_rows = nullptr;
            ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));
            ScopedCUDAGraphExec decode;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "begin fixed cohort");
            ASSERT_TRUE(cudaMoEOverlayPublishNodeLocalCanonicalRoutes(&fixed, ordinal, s.stream));
            ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
            requireCUDA(cudaStreamEndCapture(s.stream, &decode.graph), "end fixed cohort");
            // Otherwise the sender opens and closes its epoch in kernels of their own beyond 32 slots.
            ASSERT_EQ(countCapturedKernelNodes(decode.graph), session || total_slots <= 32u ? 2u : 4u);
            std::size_t count = 0;
            requireCUDA(cudaGraphGetNodes(decode.graph, nullptr, &count), "count fixed nodes");
            std::vector<cudaGraphNode_t> nodes(count);
            requireCUDA(cudaGraphGetNodes(decode.graph, nodes.data(), &count), "list fixed nodes");
            unsigned cooperatives = 0;
            for (auto node : nodes)
            {
                cudaGraphNodeType type{};
                requireCUDA(cudaGraphNodeGetType(node, &type), "fixed node type");
                if (type != cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams work{};
                cudaKernelNodeAttrValue cooperative{};
                requireCUDA(cudaGraphKernelNodeGetParams(node, &work), "fixed work");
                requireCUDA(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeCooperative, &cooperative), "fixed role");
                if (cooperative.cooperative || session || total_slots <= 32u) EXPECT_EQ(work.gridDim.x, 1u);
                else EXPECT_LE(work.gridDim.x, total_slots);
                cooperatives += cooperative.cooperative != 0;
            }
            EXPECT_EQ(cooperatives, 1u);
            requireCUDA(cudaGraphInstantiate(&decode.exec, decode.graph, nullptr, nullptr, 0), "instantiate fixed cohort");
            constexpr int kMixed = 2; // As placed at the start: some slots belong to CPUs.
            for (int owner : {0, -1, 1, kMixed})
            {
                if (owner == kMixed) h_parts = placement; else std::fill(h_parts.begin(), h_parts.end(), owner);
                d_parts.upload(h_parts, s.stream);
                d_peer_mapped.upload(dirty, s.stream);
                d_root_slots.upload(h_root_slots, s.stream);
                requireCUDA(cudaGraphLaunch(decode.exec, s.stream), "launch fixed cohort");
                requireCUDA(cudaStreamSynchronize(s.stream), "finish fixed cohort");
                ++epoch;
                auto expected = h_root_slots, wire = dirty;
                for (std::size_t slot = 0; slot < h_parts.size(); ++slot)
                {
                    if (h_parts[slot] < 0) continue;
                    h_slot_epochs[slot] = epoch;
                    std::copy_n(h_peer_fp32.begin() + slot * kH, kH, wire.begin() + slot * kH);
                    for (std::size_t i = slot * kH; i < (slot + 1) * kH; ++i) expected[i] += h_peer_fp32[i];
                }
                EXPECT_EQ(d_peer_ctrl.downloadOne(s.stream).consumed_epoch, epoch);
                EXPECT_EQ(d_slot_epochs.download(s.stream), h_slot_epochs);
                EXPECT_EQ(d_val_status.downloadOne(s.stream), static_cast<int>(MoENodeLocalRouteExchangeCode::Success));
                const auto sent = d_peer_mapped.download(s.stream);
                EXPECT_EQ(std::memcmp(wire.data(), sent.data(), wire.size() * sizeof(float)), 0);
                const auto actual = d_root_slots.download(s.stream);
                EXPECT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);
            }
        }
#endif
    }
}

/**
 * @test Zero-copy direct-from-mapped remote return fold (`slot_remote_tag != nullptr`) and
 *       vectorized 128-bit FP32 0-ULP fold (including `-0.0f` sign-bit preservation, `M=1`
 *       Phase-1 gate overlap, partial live rows, multi-route Fixed16 rows with wide 32-bit
 *       fallback, and proof that remote slots in root VRAM are NEVER written/materialized).
 */
TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region2DirectRemoteFoldAndVec4FP32ZeroULP)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;
    constexpr int kH = 256;
    constexpr int kTopK = 10;
    constexpr std::uint32_t kReturnLanes = 2u;
    constexpr float kRootRemotePoison = 777.25f;

    struct DirectCase
    {
        const char *label;
        int row_cap;
        int live_rows;
        MoENodeLocalRoutePayloadPrecision precision;
        bool fuse_peer_shared_reduce;
        bool fold_lane1_into_lane0;
        bool use_direct_remote_fold;
    };
    const std::array<DirectCase, 7> cases = {{
        {"M1_DirectRemote_FP32_NegZero_GateOverlap",          1,  1, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false, true},
        {"M1_DirectRemote_Fixed16_RowWideFlag2_SingleCta",    1,  1, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  true,  true},
        {"M8_DirectRemote_FP32_Vec4",                         8,  8, MoENodeLocalRoutePayloadPrecision::FP32,                   false, false, true},
        {"M16_Live11_DirectRemote_FP32_Vec4",                16, 11, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false, true},
        {"M16_Live11_DirectRemote_Fixed16_RowWideFlag2",     16, 11, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  true,  true},
        {"M16_Live11_NonDirect_Fixed16_RowWideFlag2",        16, 11, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  true,  false},
        {"M64_Live13_DirectRemote_Fixed16_WideMix",          64, 13, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  false, true},
    }};

    std::uint64_t next_gen = 19501u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;
        const std::uint32_t total_slots = static_cast<std::uint32_t>(M * kTopK);
        const bool fixed_pt =
            (tc.precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16);
        const MoEOverlayInferenceGraphRole graph_role =
            fixed_pt
                ? ((M == 1) ? MoEOverlayInferenceGraphRole::MainDecode
                            : MoEOverlayInferenceGraphRole::MainPrefill)
                : MoEOverlayInferenceGraphRole::MTPGroupedVerifier;
        const MoEOverlayActivationPrefillWirePolicy wire_policy =
            fixed_pt ? MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles
                     : MoEOverlayActivationPrefillWirePolicy::FP32Canonical;

        // Assign slots across root (0), peer (1), remote lane 0 (-1, even remote), remote lane 1 (-1, odd remote).
        // Each row has multiple slots owned by remote lane 0 (k=2,5,8) and lane 1 (k=4,7) to test
        // multi-route-per-row Fixed16 folding (orig0 carries row sum, orig1..k-1 stay untagged!).
        std::vector<std::int32_t> h_parts(total_slots, -1);
        std::vector<int> h_remote_lane(total_slots, -1);
        for (int r = 0; r < live_M; ++r)
        {
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                if (k == 0 || k == 3 || k == 6 || k == 9)
                {
                    h_parts[sl] = 0;
                }
                else if (k == 1)
                {
                    h_parts[sl] = 1;
                }
                else if (k == 2 || k == 5 || k == 8)
                {
                    h_parts[sl] = -1;
                    h_remote_lane[sl] = 0;
                }
                else
                {
                    h_parts[sl] = -1;
                    h_remote_lane[sl] = 1;
                }
            }
        }

        // Pre-poison root_slots for remote slots with kRootRemotePoison to prove zero-copy!
        std::vector<float> h_root_slots(static_cast<std::size_t>(total_slots) * kH, kRootRemotePoison);
        std::vector<float> h_peer_fp32(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<float> h_peer_wire(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<std::uint64_t> h_slot_epochs(total_slots, 0u);
        std::vector<float> h_norm_in(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_sh_gate(kH, 0.0f); // dot == 0 -> exact sigmoid(0) == 0.5f
        std::vector<float> h_sh_out(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_peer_sh_out(static_cast<std::size_t>(M) * kH, 0.0f);

        std::array<std::vector<float>, kReturnLanes> h_ret_fp32;
        std::array<std::vector<float>, kReturnLanes> h_ret_wire;
        std::array<std::vector<std::int32_t>, kReturnLanes> h_ret_row_ids;
        std::array<std::vector<std::int32_t>, kReturnLanes> h_ret_entry_offsets;
        std::array<std::vector<std::int32_t>, kReturnLanes> h_ret_orig_slots;
        std::array<std::vector<std::int32_t>, kReturnLanes> h_ret_compact_slots;
        std::array<std::vector<std::int32_t>, kReturnLanes> h_ret_row_wide;
        for (std::uint32_t li = 0u; li < kReturnLanes; ++li)
        {
            h_ret_fp32[li].assign(static_cast<std::size_t>(total_slots) * kH, 0.0f);
            h_ret_wire[li].assign(static_cast<std::size_t>(total_slots) * kH, 0.0f);
            h_ret_entry_offsets[li].push_back(0);
        }

        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                const std::uint32_t h = static_cast<std::uint32_t>((r * 67 + c * 19 + ci * 31) * 2654435761u);
                h_norm_in[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>(h & 0x3Fu) - 32) * 0.015625f;
                h_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 6) & 0x3Fu) - 32) * 0.03125f;
                h_peer_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 12) & 0x3Fu) - 32) * 0.03125f;
            }
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                const std::size_t base = static_cast<std::size_t>(sl) * kH;
                const std::int32_t part = h_parts[sl];
                const bool make_peer_wide = fixed_pt && (part == 1) && ((r & 1) == 1);
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((sl * 131 + c * 17 + ci * 13) * 2654435761u);
                    float v = (static_cast<int>(h & 0x7Fu) - 64) * 0.015625f;
                    // On M=1 col 0, make every route -0.0f to verify exact IEEE -0.0f + 0.0f = +0.0f!
                    if (M == 1 && c == 0)
                        v = -0.0f;
                    if (make_peer_wide && c == 0)
                        v = 10.5f;
                    if (part == 0)
                        h_root_slots[base + c] = v;
                    else if (part == 1)
                        h_peer_fp32[base + c] = v;
                    else
                        h_ret_fp32[static_cast<std::size_t>(h_remote_lane[sl])][base + c] = v;
                }
                if (part == 1)
                {
                    if (fixed_pt)
                    {
                        if (make_peer_wide)
                        {
                            auto *dst_i32 = reinterpret_cast<std::int32_t *>(h_peer_wire.data() + base);
                            for (int c = 0; c < kH; ++c)
                                dst_i32[c] = hostQuantizePrefillFixed32(h_peer_fp32[base + c]);
                            h_slot_epochs[sl] = (std::uint64_t{1} << 63u) | 1u;
                        }
                        else
                        {
                            auto *dst_i16 = reinterpret_cast<std::int16_t *>(h_peer_wire.data() + base);
                            for (int c = 0; c < kH; ++c)
                                dst_i16[c] = static_cast<std::int16_t>(hostQuantizePrefillFixed32(h_peer_fp32[base + c]));
                            h_slot_epochs[sl] = 1u;
                        }
                    }
                    else
                    {
                        std::memcpy(h_peer_wire.data() + base, h_peer_fp32.data() + base, kH * sizeof(float));
                        h_slot_epochs[sl] = 1u;
                    }
                }
            }

            // Build compact dispatch metadata + return wire payload for each remote lane on this row.
            std::vector<std::int32_t> lane1_slots_for_fold;
            if (fixed_pt && tc.fold_lane1_into_lane0)
            {
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    if (h_remote_lane[sl] == 1)
                        lane1_slots_for_fold.push_back(static_cast<std::int32_t>(sl));
                }
            }
            for (std::uint32_t li = 0u; li < kReturnLanes; ++li)
            {
                std::vector<std::int32_t> lane_slots;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    if (h_remote_lane[sl] == static_cast<int>(li))
                        lane_slots.push_back(static_cast<std::int32_t>(sl));
                }
                if (lane_slots.empty())
                    continue;
                const int cr = static_cast<int>(h_ret_row_ids[li].size());
                h_ret_row_ids[li].push_back(r);
                for (std::size_t idx = 0u; idx < lane_slots.size(); ++idx)
                {
                    h_ret_orig_slots[li].push_back(lane_slots[idx]);
                    h_ret_compact_slots[li].push_back(cr * kTopK + static_cast<int>(idx));
                }
                h_ret_entry_offsets[li].push_back(static_cast<std::int32_t>(h_ret_orig_slots[li].size()));

                if (fixed_pt)
                {
                    const std::size_t orig0_base = static_cast<std::size_t>(lane_slots[0]) * kH;
                    if (tc.fold_lane1_into_lane0 && li == 1u)
                    {
                        // Pillar-1 P2P in-switch follower reduction contract: lane 1 folded its
                        // contribution into lane 0 and stamped kMoEOverlayRowWideFlagFoldedIntoPeer (2).
                        // Poison lane 1's return payload with qNaN to prove ReturnFoldGate reads 0 bytes!
                        h_ret_row_wide[li].push_back(kMoEOverlayRowWideFlagFoldedIntoPeer);
                        const float qnan = std::numeric_limits<float>::quiet_NaN();
                        for (int c = 0; c < kH; ++c)
                            h_ret_wire[li][orig0_base + c] = qnan;
                        continue;
                    }
                    // Sum all routes for this lane/row into orig0 in Q14 (plus lane 1 when peer-folded!).
                    const bool row_wide = ((r + static_cast<int>(li)) & 1) != 0;
                    h_ret_row_wide[li].push_back(row_wide ? 1 : 0);
                    if (row_wide)
                    {
                        auto *dst32 = reinterpret_cast<std::int32_t *>(h_ret_wire[li].data() + orig0_base);
                        for (int c = 0; c < kH; ++c)
                        {
                            std::int32_t acc = 0;
                            for (std::int32_t sl : lane_slots)
                            {
                                float v = h_ret_fp32[li][static_cast<std::size_t>(sl) * kH + c];
                                if (c == 0 && sl == lane_slots[0])
                                {
                                    v = 11.25f; // force wide 32-bit value
                                    h_ret_fp32[li][static_cast<std::size_t>(sl) * kH + c] = v;
                                }
                                acc += hostQuantizePrefillFixed32(v);
                            }
                            if (tc.fold_lane1_into_lane0 && li == 0u)
                            {
                                for (std::int32_t sl : lane1_slots_for_fold)
                                    acc += hostQuantizePrefillFixed32(
                                        h_ret_fp32[1u][static_cast<std::size_t>(sl) * kH + c]);
                            }
                            dst32[c] = acc;
                        }
                    }
                    else
                    {
                        auto *dst16 = reinterpret_cast<std::int16_t *>(h_ret_wire[li].data() + orig0_base);
                        for (int c = 0; c < kH; ++c)
                        {
                            std::int32_t acc = 0;
                            for (std::int32_t sl : lane_slots)
                                acc += hostQuantizePrefillFixed32(h_ret_fp32[li][static_cast<std::size_t>(sl) * kH + c]);
                            if (tc.fold_lane1_into_lane0 && li == 0u)
                            {
                                for (std::int32_t sl : lane1_slots_for_fold)
                                    acc += hostQuantizePrefillFixed32(
                                        h_ret_fp32[1u][static_cast<std::size_t>(sl) * kH + c]);
                            }
                            dst16[c] = static_cast<std::int16_t>(acc);
                        }
                    }
                }
                else
                {
                    h_ret_row_wide[li].push_back(0);
                    for (std::int32_t sl : lane_slots)
                    {
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        std::memcpy(h_ret_wire[li].data() + base, h_ret_fp32[li].data() + base, kH * sizeof(float));
                    }
                }
            }
        }

        // Compute independent host reference.
        std::vector<float> ref_routed(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> ref_combined(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> ref_shared_gated(static_cast<std::size_t>(M) * kH, 0.0f);
        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                float routed_val = 0.0f;
                if (fixed_pt)
                {
                    std::int32_t acc = 0;
                    for (int k = 0; k < kTopK; ++k)
                    {
                        const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        const std::int32_t part = h_parts[sl];
                        if (part == 0)
                            acc += hostQuantizePrefillFixed32(h_root_slots[base + c]);
                        else if (part == 1)
                            acc += hostQuantizePrefillFixed32(h_peer_fp32[base + c]);
                        else
                            acc += hostQuantizePrefillFixed32(
                                h_ret_fp32[static_cast<std::size_t>(h_remote_lane[sl])][base + c]);
                    }
                    routed_val = static_cast<float>(acc) * kPrefillFixedInvScale;
                }
                else
                {
                    float acc = 0.0f;
                    for (int k = 0; k < kTopK; ++k)
                    {
                        const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        const std::int32_t part = h_parts[sl];
                        float contrib = 0.0f;
                        if (part == 0)
                            contrib = h_root_slots[base + c];
                        else if (part == 1)
                            contrib = h_peer_fp32[base + c];
                        else
                            contrib = h_ret_fp32[static_cast<std::size_t>(h_remote_lane[sl])][base + c];
                        acc = acc + contrib;
                    }
                    routed_val = acc;
                }
                const std::size_t idx = static_cast<std::size_t>(r) * kH + c;
                ref_routed[idx] = routed_val;
                const float sh_sum = tc.fuse_peer_shared_reduce
                    ? (h_sh_out[idx] + h_peer_sh_out[idx])
                    : h_sh_out[idx];
                const float sg = 0.5f * sh_sum;
                ref_shared_gated[idx] = sg;
                ref_combined[idx] = routed_val + sg;
            }
        }

        // Allocate device arrays.
        DeviceArray<std::int32_t> d_parts(total_slots);
        DeviceArray<float> d_root_slots(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_wire(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<std::uint64_t> d_slot_epochs(total_slots);
        DeviceArray<MoENodeLocalRouteLaneControl> d_peer_ctrl(1);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> d_peers(1);
        DeviceArray<std::int32_t> d_val_status(1);
        DeviceArray<std::int32_t> d_live_rows(1);
        DeviceArray<float> d_dense_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_norm_in(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_peer_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_gate_scratch(M);
        DeviceArray<std::int32_t> d_lane_valid(kReturnLanes);
        DeviceArray<std::uint8_t> d_slot_remote_tag(total_slots);

        d_parts.upload(h_parts, s.stream);
        d_root_slots.upload(h_root_slots, s.stream);
        d_peer_wire.upload(h_peer_wire, s.stream);
        d_slot_epochs.upload(h_slot_epochs, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_norm_in.upload(h_norm_in, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_peer_sh_out.upload(h_peer_sh_out, s.stream);

        struct RetLaneDev
        {
            DeviceArray<MoEOverlayActivationEpochControl> ctrl;
            DeviceArray<MoEOverlayActivationDeviceEpochGrant> grant;
            DeviceArray<float> dummy_hidden;
            DeviceArray<float> ret_buf;
            DeviceArray<std::int32_t> row_ids, entry_offsets, expert_ids, orig_slots, compact_slots, row_wide;
            DeviceArray<float> dummy_weights;
            MoEOverlayActivationEpochControl h_ctrl{};
            MoEOverlayActivationDeviceEpochGrant h_grant{};
        };
        std::vector<RetLaneDev> ret_devs;
        ret_devs.reserve(kReturnLanes);
        std::vector<r2::MappedOverlayReturnLane> h_return_lanes(kReturnLanes);

        const std::uint32_t stage_ord = 0u;
        const std::uint32_t buf_idx = moeOverlayActivationBufferIndex(stage_ord);
        const std::uint64_t expected_tl = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(stage_ord));

        for (std::uint32_t li = 0u; li < kReturnLanes; ++li)
        {
            const std::uint64_t l_rows = h_ret_row_ids[li].size();
            const std::uint64_t l_entries = h_ret_orig_slots[li].size();
            RetLaneDev rd{
                DeviceArray<MoEOverlayActivationEpochControl>(1),
                DeviceArray<MoEOverlayActivationDeviceEpochGrant>(1),
                DeviceArray<float>(static_cast<std::size_t>(M) * kH),
                DeviceArray<float>(static_cast<std::size_t>(total_slots) * kH),
                DeviceArray<std::int32_t>(M),
                DeviceArray<std::int32_t>(M + 1),
                DeviceArray<std::int32_t>(total_slots),
                DeviceArray<std::int32_t>(total_slots),
                DeviceArray<std::int32_t>(total_slots),
                DeviceArray<std::int32_t>(M),
                DeviceArray<float>(total_slots),
            };
            rd.dummy_hidden.zero(s.stream);
            rd.expert_ids.zero(s.stream);
            rd.dummy_weights.zero(s.stream);
            rd.ret_buf.upload(h_ret_wire[li], s.stream);
            h_ret_row_ids[li].resize(static_cast<std::size_t>(M), 0);
            rd.row_ids.upload(h_ret_row_ids[li], s.stream);
            h_ret_entry_offsets[li].resize(static_cast<std::size_t>(M) + 1u, static_cast<std::int32_t>(l_entries));
            rd.entry_offsets.upload(h_ret_entry_offsets[li], s.stream);
            h_ret_orig_slots[li].resize(total_slots, 0);
            h_ret_compact_slots[li].resize(total_slots, 0);
            rd.orig_slots.upload(h_ret_orig_slots[li], s.stream);
            rd.compact_slots.upload(h_ret_compact_slots[li], s.stream);
            h_ret_row_wide[li].resize(static_cast<std::size_t>(M), 0);
            rd.row_wide.upload(h_ret_row_wide[li], s.stream);

            auto &c = rd.h_ctrl;
            c.channel.magic = kMoEOverlayActivationMagic;
            c.channel.abi_version = kMoEOverlayActivationABIVersion;
            c.channel.buffer_count = kMoEOverlayActivationBufferCount;
            c.channel.stage_count = 1u;
            c.channel.lane_ordinal = li;
            c.channel.return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
            c.channel.cohort_target = -1;
            c.channel.channel_nonce = 0x55AA1100ULL + li;
            c.channel.workspace_generation = next_gen;
            c.channel.stage_manifest_digest = 0xDEADBEEF12340001ULL;
            c.channel.source_world_rank = 0;
            c.channel.target_world_rank = 1;
            c.channel.source_participant_id = 0;
            c.channel.target_participant_id = static_cast<std::int32_t>(2 + li);
            c.channel.source_tier_priority = 0u;
            c.channel.target_tier_priority = 1u;
            c.channel.source_domain_ordinal = 0u;
            c.channel.target_domain_ordinal = 1u;
            c.channel.graph_role_mask = (1u << static_cast<std::uint32_t>(graph_role));

            c.identity.epoch_generation = 1u;
            c.identity.placement_epoch_floor = 7u;
            c.identity.stage_count = c.channel.stage_count;
            c.identity.lane_ordinal = c.channel.lane_ordinal;
            c.identity.return_role = c.channel.return_role;
            c.identity.cohort_target = c.channel.cohort_target;
            c.identity.channel_nonce = c.channel.channel_nonce;
            c.identity.workspace_generation = c.channel.workspace_generation;
            c.identity.stage_manifest_digest = c.channel.stage_manifest_digest;
            c.identity.source_world_rank = c.channel.source_world_rank;
            c.identity.target_world_rank = c.channel.target_world_rank;
            c.identity.source_participant_id = c.channel.source_participant_id;
            c.identity.target_participant_id = c.channel.target_participant_id;
            c.identity.source_tier_priority = c.channel.source_tier_priority;
            c.identity.target_tier_priority = c.channel.target_tier_priority;
            c.identity.source_domain_ordinal = c.channel.source_domain_ordinal;
            c.identity.target_domain_ordinal = c.channel.target_domain_ordinal;
            c.identity.graph_role = static_cast<std::uint32_t>(graph_role);
            c.identity.request_count = 1u;
            c.identity.physical_rows_per_request = static_cast<std::uint32_t>(M);
            c.identity.digest = moeOverlayActivationIdentityDigest(c.identity);

            c.admission.ready_signal = kMoEOverlayActivationAdmissionTimeline;
            c.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
            c.admission.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
            c.admission.digest = c.identity.digest;
            c.admission.last_generation = 1u;

            c.continuation_status.digest = c.identity.digest;
            c.continuation_status.generation = 1u;
            c.continuation_status.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Armed);
            c.continuation_status.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
            c.continuation_status.last_published_stage = 0;
            c.continuation_status.last_consumed_stage = -1;

            auto &buf = c.buffers[buf_idx];
            buf.return_signal.value = expected_tl;
            buf.return_descriptor.digest = c.identity.digest;
            buf.return_descriptor.timeline = expected_tl;
            buf.return_descriptor.placement_epoch = 7u;
            buf.return_descriptor.stage_ordinal = stage_ord;
            buf.return_descriptor.model_layer_index = 0;
            buf.return_descriptor.live_rows = l_rows;
            buf.return_descriptor.live_entries = l_entries;
            buf.return_descriptor.payload_bytes = moeOverlayReturnPayloadBytesWithPolicy(
                l_rows, l_entries, static_cast<std::uint32_t>(kH), fixed_pt);

            auto &g = rd.h_grant;
            g.digest = c.identity.digest;
            g.generation = 1u;
            g.placement_epoch = 7u;
            g.live_rows = static_cast<std::uint32_t>(l_rows);
            g.live_entries = static_cast<std::uint32_t>(l_entries);
            g.stage_count = 1u;
            g.physical_rows = M;
            g.last_published_stage = 0;
            g.last_consumed_stage = -1;
            g.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Continuation);
            g.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
            g.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
            g.graph_role = graph_role;
            g.channel_cohort_target = -1;
            g.channel_return_role = c.channel.return_role;

            rd.ctrl.uploadOne(c, s.stream);
            rd.grant.uploadOne(g, s.stream);

            auto &rl = h_return_lanes[li];
            rl.packet.dispatch.row_ids = rd.row_ids.ptr;
            rl.packet.dispatch.entry_offsets = rd.entry_offsets.ptr;
            rl.packet.dispatch.expert_ids = rd.expert_ids.ptr;
            rl.packet.dispatch.route_weights = rd.dummy_weights.ptr;
            rl.packet.dispatch.original_route_slots = rd.orig_slots.ptr;
            rl.packet.dispatch.compact_route_slots = rd.compact_slots.ptr;
            rl.packet.dispatch.hidden_rows_fp32 = rd.dummy_hidden.ptr;
            rl.packet.dispatch.row_capacity = static_cast<std::size_t>(M);
            rl.packet.dispatch.entry_capacity = total_slots;
            rl.packet.dispatch.d_model = kH;
            rl.packet.dispatch.top_k = kTopK;
            rl.packet.returned.canonical_route_contributions_fp32 = rd.ret_buf.ptr;
            rl.packet.returned.route_slot_capacity = total_slots;
            rl.packet.returned.d_model = kH;
            rl.packet.returned.row_wide_flags = rd.row_wide.ptr;
            rl.packet.control = rd.ctrl.ptr;
            rl.packet.grant = rd.grant.ptr;
            rl.packet.canonical_route_contributions_fp32 = d_root_slots.ptr;
            rl.packet.retained_stage_count = 1u;
            rl.packet.physical_rows = M;
            rl.packet.stage_ordinal = stage_ord;
            rl.packet.model_layer_index = 0;
            rl.packet.prefill_wire_policy = wire_policy;
            rl.wait.signal = &rd.ctrl.ptr->buffers[buf_idx].return_signal.value;
            rl.wait.value = expected_tl;

            ret_devs.push_back(std::move(rd));
        }

        DeviceArray<r2::MappedOverlayReturnLane> d_return_lanes(kReturnLanes);
        d_return_lanes.upload(h_return_lanes, s.stream);

        MoENodeLocalRouteLaneControl h_ctrl{};
        h_ctrl.producer_participant = 1;
        h_ctrl.root_participant = 0;
        h_ctrl.route_capacity = total_slots;
        h_ctrl.d_model = kH;
        h_ctrl.produced_epoch = 1u;
        h_ctrl.consumed_epoch = 0u;
        d_peer_ctrl.uploadOne(h_ctrl, s.stream);

        MoENodeLocalRoutePeerDeviceBinding h_peer{};
        h_peer.control = d_peer_ctrl.ptr;
        h_peer.slot_epochs = d_slot_epochs.ptr;
        h_peer.route_payload = d_peer_wire.ptr;
        h_peer.mapped_route_payload = d_peer_wire.ptr; // direct P2P peer
        h_peer.producer_participant = 1;
        h_peer.route_capacity = total_slots;
        h_peer.d_model = kH;
        h_peer.shared_payload = d_peer_sh_out.ptr;
        h_peer.mapped_shared_payload = d_peer_sh_out.ptr;
        d_peers.uploadOne(h_peer, s.stream);

        r2::MappedOverlayReturnFoldGateInvocation inv{};
        inv.row_capacity = M;
        inv.top_k = kTopK;
        inv.d_model = kH;
        inv.live_rows = d_live_rows.ptr;
        inv.return_lanes = d_return_lanes.ptr;
        inv.lane_valid = d_lane_valid.ptr;
        inv.slot_remote_tag = tc.use_direct_remote_fold ? d_slot_remote_tag.ptr : nullptr;
        inv.return_lane_count = kReturnLanes;
        inv.retire_final_stage = false;
        inv.has_route_fold = true;
        inv.route_consume.peers = d_peers.ptr;
        inv.route_consume.peer_count = 1u;
        inv.route_consume.root_canonical_route_contributions = d_root_slots.ptr;
        inv.route_consume.domain_assignment.participant_ids = d_parts.ptr;
        inv.route_consume.domain_assignment.capacity = total_slots;
        inv.route_consume.external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank;
        inv.route_consume.dense_output = d_dense_out.ptr;
        inv.route_consume.validation_status = d_val_status.ptr;
        inv.route_consume.root_participant = 0;
        inv.route_consume.physical_rows = static_cast<std::uint32_t>(M);
        inv.route_consume.top_k = static_cast<std::uint32_t>(kTopK);
        inv.route_consume.d_model = static_cast<std::uint32_t>(kH);
        inv.route_consume.ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        inv.route_consume.payload_precision = tc.precision;
        inv.has_shared_gate = true;
        inv.fuse_peer_shared_reduce = tc.fuse_peer_shared_reduce;
        inv.normalized_input = d_norm_in.ptr;
        inv.shared_gate_inp = d_sh_gate.ptr;
        inv.shared_output = d_sh_out.ptr;
        inv.combined_output = d_combined_out.ptr;
        inv.gate_factors_scratch = d_gate_scratch.ptr;

        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture DirectR2");
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture DirectR2");
        EXPECT_EQ(countCapturedKernelNodes(cap.graph), 1u);
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate DirectR2");

        for (std::uint64_t epoch = 1u; epoch <= 2u; ++epoch)
        {
            h_ctrl.produced_epoch = epoch;
            h_ctrl.consumed_epoch = epoch - 1u;
            d_peer_ctrl.uploadOne(h_ctrl, s.stream);
            for (std::uint32_t sl = 0u; sl < total_slots; ++sl)
            {
                if (h_parts[sl] == 1)
                    h_slot_epochs[sl] = (h_slot_epochs[sl] & (std::uint64_t{1} << 63u)) | epoch;
            }
            d_slot_epochs.upload(h_slot_epochs, s.stream);
            for (std::uint32_t li = 0u; li < kReturnLanes; ++li)
            {
                ret_devs[li].h_grant.last_consumed_stage = -1;
                ret_devs[li].grant.uploadOne(ret_devs[li].h_grant, s.stream);
            }
            // Re-poison root_slots & outputs before each replay!
            d_root_slots.upload(h_root_slots, s.stream);
            std::vector<float> poison_out(static_cast<std::size_t>(M) * kH, -123.5f);
            d_dense_out.upload(poison_out, s.stream);
            d_sh_out.upload(h_sh_out, s.stream);
            d_combined_out.upload(poison_out, s.stream);

            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch DirectR2");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync DirectR2");

            EXPECT_EQ(d_val_status.downloadOne(s.stream),
                      static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success));
            EXPECT_EQ(d_peer_ctrl.downloadOne(s.stream).consumed_epoch, epoch);
            const auto got_lv = d_lane_valid.download(s.stream);
            for (std::uint32_t li = 0u; li < kReturnLanes; ++li)
                EXPECT_EQ(got_lv[li], 1) << "lane " << li << " failed return validation";

            const auto got_routed = d_dense_out.download(s.stream);
            const auto got_shared = d_sh_out.download(s.stream);
            const auto got_combined = d_combined_out.download(s.stream);
            ASSERT_EQ(std::memcmp(got_routed.data(), ref_routed.data(), got_routed.size() * sizeof(float)), 0)
                << "DirectRemoteFold 0-ULP routed mismatch on epoch=" << epoch;
            ASSERT_EQ(std::memcmp(got_shared.data(), ref_shared_gated.data(), got_shared.size() * sizeof(float)), 0)
                << "DirectRemoteFold 0-ULP shared mismatch on epoch=" << epoch;
            ASSERT_EQ(std::memcmp(got_combined.data(), ref_combined.data(), got_combined.size() * sizeof(float)), 0)
                << "DirectRemoteFold 0-ULP combined mismatch on epoch=" << epoch;

            // Prove zero-copy on direct_remote_fold: remote slots in root VRAM were NEVER written!
            if (tc.use_direct_remote_fold)
            {
                const auto got_root = d_root_slots.download(s.stream);
                for (std::uint32_t sl = 0u; sl < total_slots; ++sl)
                {
                    if (h_parts[sl] == -1)
                    {
                        EXPECT_EQ(got_root[static_cast<std::size_t>(sl) * kH], kRootRemotePoison)
                            << "Zero-copy violated: remote slot " << sl << " was copied into root VRAM!";
                    }
                }
            }
        }
    }
}

TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region2DirectP2PBroadcastOverlapReplay)
{
    int device_count = 0;
    requireCUDA(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count < 2)
        GTEST_SKIP() << "Requires >= 2 visible CUDA GPUs for direct-P2P broadcast overlap replay";

    int can_0_to_1 = 0, can_1_to_0 = 0;
    requireCUDA(cudaDeviceCanAccessPeer(&can_0_to_1, 0, 1), "cudaDeviceCanAccessPeer(0,1)");
    requireCUDA(cudaDeviceCanAccessPeer(&can_1_to_0, 1, 0), "cudaDeviceCanAccessPeer(1,0)");
    if (!can_0_to_1 || !can_1_to_0)
        GTEST_SKIP() << "Requires bidirectional direct P2P between CUDA:0 and CUDA:1";

    initializeCUDAHardwareMetadata();
    auto enablePeer = [](int dev, int peer) {
        requireCUDA(cudaSetDevice(dev), "cudaSetDevice enablePeer");
        const cudaError_t err = cudaDeviceEnablePeerAccess(peer, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled)
            (void)cudaGetLastError();
        else
            requireCUDA(err, "cudaDeviceEnablePeerAccess");
    };
    enablePeer(0, 1);
    enablePeer(1, 0);

    const DeviceId dev0 = DeviceId::cuda(0);
    const DeviceId dev1 = DeviceId::cuda(1);
    requireCUDA(cudaSetDevice(0), "set dev0");
    ScopedCUDAStream s0;
    requireCUDA(cudaSetDevice(1), "set dev1");
    ScopedCUDAStream s1;

    constexpr int kH = 2560;
    constexpr int kTopK = 4;
    constexpr std::size_t kGuardFloats = 1024u;
    constexpr float kGuardValue = 31337.5f;

    struct P2PCase
    {
        const char *label;
        int row_cap;
        int live_rows;
        bool use_fp16;
        bool use_fixed_fold;
    };
    const std::array<P2PCase, 9> cases = {{
        {"M1_Live1_FP16",        1,   1,   true,  false},
        {"M1_Live1_FP32",        1,   1,   false, false},
        {"M8_Live8_FP16",        8,   8,   true,  false},
        {"M16_Live16_FP32",      16,  16,  false, false},
        {"M64_Live19_FP16",      64,  19,  true,  true},
        {"M64_Live45_FP16",      64,  45,  true,  true},
        {"M64_Live19_FP32",      64,  19,  false, true},
        {"M512_Live512_FP16",    512, 512, true,  true},
        {"M512_Live512_FP32",    512, 512, false, true},
    }};

    struct MappedDenseBlock
    {
        alignas(64) MoENodeLocalDensePublicationControl ctrl;
        alignas(64) MoENodeLocalDensePublicationPeer peer;
        alignas(64) float dummy_payload[16];
    };
    MappedDenseBlock *h_mapped = nullptr;
    requireCUDA(cudaSetDevice(0), "set dev0 alloc mapped");
    requireCUDA(
        cudaHostAlloc(reinterpret_cast<void **>(&h_mapped), sizeof(MappedDenseBlock),
                      cudaHostAllocPortable | cudaHostAllocMapped),
        "cudaHostAlloc MappedDenseBlock");
    struct MappedGuard
    {
        MappedDenseBlock *p;
        ~MappedGuard() { if (p) (void)cudaFreeHost(p); }
    } mapped_guard{h_mapped};

    // Allocate local-VRAM direct-P2P mailboxes matching MoEOverlayNodeLocalRouteExchange::materialize().
    requireCUDA(cudaSetDevice(0), "set dev0 mailbox alloc");
    DeviceArray<MoENodeLocalDirectP2PRootMailboxSlot> d0_root_mb(1u);
    DeviceArray<MoENodeLocalDirectP2PPeerMailbox *> d0_peer_mb_ptrs(1u);
    DeviceArray<std::uint64_t> d0_p2p_scratch(3u);
    requireCUDA(cudaSetDevice(1), "set dev1 mailbox alloc");
    DeviceArray<MoENodeLocalDirectP2PPeerMailbox> d1_peer_mb(1u);
    requireCUDA(cudaSetDevice(0), "set dev0 mailbox ptr upload");
    d0_peer_mb_ptrs.uploadOne(d1_peer_mb.ptr, s0.stream);
    requireCUDA(cudaStreamSynchronize(s0.stream), "sync dev0 mailbox ptr upload");

    auto resolveBinding = [&](int dev_ord, bool is_root, std::uint64_t cap_elems) {
        requireCUDA(cudaSetDevice(dev_ord), "set dev resolveBinding");
        void *dev_base = nullptr;
        requireCUDA(cudaHostGetDevicePointer(&dev_base, h_mapped, 0u), "cudaHostGetDevicePointer");
        auto *const blk = static_cast<MappedDenseBlock *>(dev_base);
        MoENodeLocalDensePublicationDeviceBinding b{};
        b.control = &blk->ctrl;
        b.peers = &blk->peer;
        b.local_peer = is_root ? nullptr : &blk->peer;
        b.payload = blk->dummy_payload;
        b.participant_id = is_root ? 0 : 1;
        b.root_participant = 0;
        b.peer_count = 1u;
        b.element_capacity = cap_elems;
        b.role = is_root ? MoENodeLocalDensePublicationRole::RootProducer
                         : MoENodeLocalDensePublicationRole::PeerConsumer;
        b.direct_p2p_root_mailbox = d0_root_mb.ptr;
        b.direct_p2p_peer_mailbox = is_root ? nullptr : d1_peer_mb.ptr;
        b.direct_p2p_peer_mailboxes = is_root ? d0_peer_mb_ptrs.ptr : nullptr;
        b.direct_p2p_root_scratch = is_root ? d0_p2p_scratch.ptr : nullptr;
        return b;
    };

    std::uint64_t next_gen = 9801u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;
        const std::size_t cap_elems = static_cast<std::size_t>(M) * kH;
        const std::uint32_t total_slots = static_cast<std::uint32_t>(M * kTopK);

        *h_mapped = MappedDenseBlock{};
        h_mapped->ctrl.peer_count = 1u;
        h_mapped->ctrl.d_model = kH;
        h_mapped->ctrl.element_capacity = cap_elems;
        h_mapped->peer.participant_id = 1;

        // Build deterministic host inputs on CUDA:0 (peer_count == 0 on route fold so this
        // test isolates the direct-P2P combined_output broadcast overlap & peer unpack path).
        constexpr float kRootCpuSlotPoison = -999.25f;
        std::vector<float> h_root_slots(static_cast<std::size_t>(total_slots) * kH, kRootCpuSlotPoison);
        std::vector<float> h_norm_in(cap_elems, 0.0f);
        std::vector<float> h_sh_gate(kH, 0.0f); // exact sigmoid(0) == 0.5f
        std::vector<float> h_sh_out(cap_elems, 0.0f);

        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                const std::uint32_t h = static_cast<std::uint32_t>((r * 73 + c * 19 + ci * 31) * 2654435761u);
                h_norm_in[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>(h & 0x3Fu) - 32) * 0.015625f;
                // Deliberately include non-FP16-exact values (e.g., 1/3, 1/7) to prove RN FP16 rounding match!
                h_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 6) & 0x7Fu) - 64) * 0.0137f + 0.00017f;
            }
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                const std::size_t base = static_cast<std::size_t>(sl) * kH;
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((sl * 107 + c * 23 + ci * 11) * 2654435761u);
                    h_root_slots[base + c] = (static_cast<int>(h & 0x7Fu) - 64) * 0.0193f;
                }
            }
        }

        // Exact host oracle for combined_output (matching RN FP16 when use_fp16, else exact FP32).
        std::vector<float> ref_combined(cap_elems, 0.0f);
        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                float acc = 0.0f;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    acc += h_root_slots[static_cast<std::size_t>(sl) * kH + c];
                }
                const float g = 0.5f * h_sh_out[static_cast<std::size_t>(r) * kH + c];
                float comb = acc + g;
                if (tc.use_fp16)
                    comb = __half2float(__float2half_rn(comb));
                ref_combined[static_cast<std::size_t>(r) * kH + c] = comb;
            }
        }

        // Allocate CUDA:0 buffers.
        requireCUDA(cudaSetDevice(0), "set dev0 alloc");
        DeviceArray<float> d0_root_slots(h_root_slots.size());
        DeviceArray<float> d0_dense_out(cap_elems);
        DeviceArray<std::int32_t> d0_val_status(1);
        DeviceArray<float> d0_norm_in(cap_elems);
        DeviceArray<float> d0_sh_gate(kH);
        DeviceArray<float> d0_sh_out(cap_elems);
        DeviceArray<float> d0_combined_out(cap_elems);
        DeviceArray<float> d0_gate_scratch(M);
        DeviceArray<std::int32_t> d0_live_rows(1);

        d0_root_slots.upload(h_root_slots, s0.stream);
        d0_norm_in.upload(h_norm_in, s0.stream);
        d0_sh_gate.upload(h_sh_gate, s0.stream);
        d0_live_rows.uploadOne(live_M, s0.stream);
        d0_root_mb.zero(s0.stream);
        d0_p2p_scratch.zero(s0.stream);
        requireCUDA(cudaStreamSynchronize(s0.stream), "sync dev0 init");

        // Allocate CUDA:1 buffers (including trailing guard floats to prove zero OOB P2P writes).
        requireCUDA(cudaSetDevice(1), "set dev1 alloc");
        DeviceArray<float> d1_combined_with_guard(cap_elems + kGuardFloats);
        DeviceArray<std::int32_t> d1_live_rows(1);
        d1_live_rows.uploadOne(live_M, s1.stream);
        d1_peer_mb.zero(s1.stream);
        requireCUDA(cudaStreamSynchronize(s1.stream), "sync dev1 init");

        // Prepare & capture CUDA:0 ReturnFoldGate with fuse_direct_p2p_broadcast = true.
        requireCUDA(cudaSetDevice(0), "set dev0 prep");
        r2::MappedOverlayReturnFoldGateInvocation inv0{};
        inv0.row_capacity = M;
        inv0.top_k = kTopK;
        inv0.d_model = kH;
        inv0.live_rows = (live_M < M) ? d0_live_rows.ptr : nullptr;
        inv0.has_route_fold = true;
        inv0.route_consume.peers = nullptr;
        inv0.route_consume.peer_count = 0u;
        inv0.route_consume.root_canonical_route_contributions = d0_root_slots.ptr;
        inv0.route_consume.external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank;
        inv0.route_consume.dense_output = d0_dense_out.ptr;
        inv0.route_consume.validation_status = d0_val_status.ptr;
        inv0.route_consume.root_participant = 0;
        inv0.route_consume.physical_rows = static_cast<std::uint32_t>(M);
        inv0.route_consume.top_k = static_cast<std::uint32_t>(kTopK);
        inv0.route_consume.d_model = static_cast<std::uint32_t>(kH);
        inv0.route_consume.ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        inv0.route_consume.payload_precision = tc.use_fixed_fold
            ? MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16
            : MoENodeLocalRoutePayloadPrecision::FP32;
        inv0.has_shared_gate = true;
        inv0.normalized_input = d0_norm_in.ptr;
        inv0.shared_gate_inp = d0_sh_gate.ptr;
        inv0.shared_output = d0_sh_out.ptr;
        inv0.combined_output = d0_combined_out.ptr;
        inv0.gate_factors_scratch = d0_gate_scratch.ptr;
        inv0.fuse_direct_p2p_broadcast = true;
        inv0.direct_p2p_broadcast_fp16 = tc.use_fp16;
        inv0.dense_pub = resolveBinding(0, /*is_root=*/true, cap_elems);

        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(dev0, inv0, next_gen++));
        ScopedCUDAGraphExec cap0;
        requireCUDA(cudaStreamBeginCapture(s0.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture dev0");
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(dev0, inv0, s0.stream));
        requireCUDA(cudaStreamEndCapture(s0.stream, &cap0.graph), "EndCapture dev0");
        EXPECT_EQ(countCapturedKernelNodes(cap0.graph), 1u)
            << "Root ReturnFoldGate with fused direct-P2P broadcast must capture as 1 kernel node";
        requireCUDA(cudaGraphInstantiate(&cap0.exec, cap0.graph, nullptr, nullptr, 0), "Instantiate dev0");

        // Prepare & capture CUDA:1 PeerReceiveCombined.
        requireCUDA(cudaSetDevice(1), "set dev1 prep");
        r2::MappedOverlayPeerReceiveCombinedInvocation inv1{};
        inv1.row_capacity = M;
        inv1.d_model = kH;
        inv1.live_rows = (live_M < M) ? d1_live_rows.ptr : nullptr;
        inv1.combined_output = d1_combined_with_guard.ptr;
        inv1.dense_pub = resolveBinding(1, /*is_root=*/false, cap_elems);
        inv1.use_fp16 = tc.use_fp16;

        ASSERT_TRUE(r2::prepareCUDAMappedOverlayPeerReceiveCombined(dev1, inv1, next_gen++));
        ScopedCUDAGraphExec cap1;
        requireCUDA(cudaStreamBeginCapture(s1.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture dev1");
        ASSERT_TRUE(r2::launchCUDAMappedOverlayPeerReceiveCombined(dev1, inv1, s1.stream));
        requireCUDA(cudaStreamEndCapture(s1.stream, &cap1.graph), "EndCapture dev1");
        EXPECT_EQ(countCapturedKernelNodes(cap1.graph), 1u)
            << "PeerReceiveCombined must capture as 1 kernel node";
        requireCUDA(cudaGraphInstantiate(&cap1.exec, cap1.graph, nullptr, nullptr, 0), "Instantiate dev1");

        // Replay 4 times concurrently, alternating arrival order (even: peer first, odd: root first).
        std::vector<float> poison_root(cap_elems, -91.25f);
        std::vector<float> poison_peer(cap_elems + kGuardFloats, -77.25f);
        std::fill(poison_peer.begin() + static_cast<std::ptrdiff_t>(cap_elems), poison_peer.end(), kGuardValue);

        for (std::uint64_t epoch = 1u; epoch <= 4u; ++epoch)
        {
            requireCUDA(cudaSetDevice(0), "set dev0 reset");
            d0_sh_out.upload(h_sh_out, s0.stream);
            d0_dense_out.upload(poison_root, s0.stream);
            d0_combined_out.upload(poison_root, s0.stream);
            requireCUDA(cudaStreamSynchronize(s0.stream), "sync dev0 reset");

            requireCUDA(cudaSetDevice(1), "set dev1 reset");
            d1_combined_with_guard.upload(poison_peer, s1.stream);
            requireCUDA(cudaStreamSynchronize(s1.stream), "sync dev1 reset");

            if ((epoch & 1u) == 0u)
            {
                requireCUDA(cudaSetDevice(1), "launch dev1 first");
                requireCUDA(cudaGraphLaunch(cap1.exec, s1.stream), "GraphLaunch dev1");
                requireCUDA(cudaSetDevice(0), "launch dev0 second");
                requireCUDA(cudaGraphLaunch(cap0.exec, s0.stream), "GraphLaunch dev0");
            }
            else
            {
                requireCUDA(cudaSetDevice(0), "launch dev0 first");
                requireCUDA(cudaGraphLaunch(cap0.exec, s0.stream), "GraphLaunch dev0");
                requireCUDA(cudaSetDevice(1), "launch dev1 second");
                requireCUDA(cudaGraphLaunch(cap1.exec, s1.stream), "GraphLaunch dev1");
            }

            requireCUDA(cudaSetDevice(0), "sync dev0");
            requireCUDA(cudaStreamSynchronize(s0.stream), "cudaStreamSynchronize dev0");
            requireCUDA(cudaSetDevice(1), "sync dev1");
            requireCUDA(cudaStreamSynchronize(s1.stream), "cudaStreamSynchronize dev1");

            requireCUDA(cudaSetDevice(0), "dl dev0 mailbox");
            const auto got_root_mb = d0_root_mb.download(s0.stream);
            requireCUDA(cudaSetDevice(1), "dl dev1 mailbox");
            const auto got_peer_mb = d1_peer_mb.download(s1.stream);
            EXPECT_EQ(got_root_mb[0].ready_epoch, epoch);
            EXPECT_EQ(got_root_mb[0].done_shadow, epoch);
            EXPECT_EQ(got_peer_mb[0].done_epoch, epoch);
            EXPECT_EQ(got_peer_mb[0].local_ready_epoch, epoch);
            EXPECT_EQ(h_mapped->ctrl.state, static_cast<std::uint32_t>(MoENodeLocalDensePublicationState::Ready));
            EXPECT_EQ(h_mapped->peer.state, static_cast<std::uint32_t>(MoENodeLocalDensePublicationState::Ready));

            requireCUDA(cudaSetDevice(0), "dl dev0");
            const auto got0 = d0_combined_out.download(s0.stream);
            requireCUDA(cudaSetDevice(1), "dl dev1");
            const auto got1_full = d1_combined_with_guard.download(s1.stream);

            ASSERT_EQ(std::memcmp(got0.data(), ref_combined.data(), cap_elems * sizeof(float)), 0)
                << "Root combined_output mismatch on epoch=" << epoch;
            ASSERT_EQ(std::memcmp(got1_full.data(), got0.data(), cap_elems * sizeof(float)), 0)
                << "Peer combined_output != Root combined_output on epoch=" << epoch;
            for (std::size_t g = 0u; g < kGuardFloats; ++g)
            {
                ASSERT_EQ(got1_full[cap_elems + g], kGuardValue)
                    << "Peer guard suffix corrupted at offset " << g << " on epoch=" << epoch;
            }
        }
    }
    requireCUDA(cudaSetDevice(0), "restore dev0");
}

/**
 * @test Wave-3 Phase-2 CUDA Region-1 direct P2P `SharedDown` (`direct_peer_shared_down = 1u`),
 *       early `phasePeerRouteBeginEarly`, `skip_nonlocal_zero = 1u`, and fused Phase-8
 *       `RoutedDownScatter` preweighting across specialized LargeQuant (`Q4_K`/`Q6_K`),
 *       `Q2_0` (`IQ2_XXS`/`Q2_0`), and `GeneralCompat` shards inside a 1-node captured graph.
 */
TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region1DirectPeerSharedDownAndFusedPreweightReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 32;
    constexpr int kTopK = 2;
    constexpr int kFr = 160;
    constexpr int kFs = 256;
    constexpr float kSharedPoison = -913.25f;

    auto hc_down = prepareZeroQ8Matrix(kR, 4 * kH, device, "ovl_p2_r1.hc_down", 75010u);
    auto hc_up   = prepareZeroQ8Matrix(4 * kH, kR, device, "ovl_p2_r1.hc_up", 75011u);
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 75001, device, "ovl_p2_r1.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 75002, device, "ovl_p2_r1.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 75003, device, "ovl_p2_r1.sh_d");

    std::vector<std::uint16_t> h_router(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    h_router[static_cast<std::size_t>(0) * kH + 0] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(2) * kH + 0] = floatToHalfBits(2.0f);
    h_router[static_cast<std::size_t>(1) * kH + 1] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(3) * kH + 1] = floatToHalfBits(2.0f);

    // Participant 1 owns experts {0, 3}; participant 0 owns expert 2; remote (-1) owns expert 1.
    std::vector<std::uint8_t> h_local_mask(kE, 0u);
    h_local_mask[0] = 1u;
    h_local_mask[3] = 1u;
    std::vector<std::int32_t> h_owner_part(kE, -1);
    h_owner_part[0] = 1;
    h_owner_part[2] = 0;
    h_owner_part[1] = -1;
    h_owner_part[3] = 1;

    struct MixSpec
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        bool force_compat;
        int row_cap;
        int live_rows;
    };
    const std::array<MixSpec, 4> specs = {{
        {"LargeQuant_Q4K_Q6K", "Q4_K",    "Q6_K", 5,  8,  false,  64,  41},
        {"Q20_IQ2XXS_Q20",     "IQ2_XXS", "Q2_0", 15, 26, false,  64,  41},
        {"Q20_M512_BM64",      "IQ2_XXS", "Q2_0", 15, 26, false, 512, 333},
        {"Compat_Q4K_Q6K",     "Q4_K",    "Q6_K", 5,  8,  true,   64,  41},
    }};

    std::uint64_t next_gen = 29101u;
    for (std::size_t ci = 0; ci < specs.size(); ++ci)
    {
        const auto &tc = specs[ci];
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;
        SCOPED_TRACE(tc.label);

        std::vector<float> h_trunk(static_cast<std::size_t>(M) * 4 * kH);
        for (int r = 0; r < M; ++r)
        {
            for (int b = 0; b < 4; ++b)
            {
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((r * 83 + b * 29 + c * 17 + ci * 11) * 2654435761u);
                    float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                    if (c == 0) v = ((r & 1) == 0) ? 2.0f : -2.0f;
                    if (c == 1) v = ((r & 1) == 0) ? -2.0f : 2.0f;
                    h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
                }
            }
        }
        std::vector<float> h_gain(4 * kH, 1.0f);
        std::vector<float> h_sh_gate(kH, 0.0f);

        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        const bool pow2_iq2 = (std::string(tc.gu_fmt) == "IQ2_XXS");
        for (int e = 0; e < 4; ++e)
        {
            const std::uint32_t sd = 76000u + static_cast<std::uint32_t>(ci) * 100u + static_cast<std::uint32_t>(e) * 3u;
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, sd + 0u, device, std::string("ovl_p2.g.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, sd + 1u, device, std::string("ovl_p2.u.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, sd + 2u, device, std::string("ovl_p2.d.") + std::to_string(ci) + "." + std::to_string(e), false);
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }

        const std::size_t total_slots = static_cast<std::size_t>(M) * kTopK;
        DeviceArray<float> d_trunk(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_gain(4 * kH);
        DeviceArray<float> d_norm(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_raw_down(static_cast<std::size_t>(M) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(M) * kR);
        DeviceArray<float> d_read_logits(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::uint16_t> d_router(static_cast<std::size_t>(kE) * kH);
        DeviceArray<float> d_r_idx(total_slots);
        DeviceArray<float> d_r_wts(total_slots);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_partials(total_slots * kH);
        DeviceArray<float> d_routed(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::int32_t> d_live_rows(1);
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        DeviceArray<std::uint8_t> d_local_mask(kE);
        DeviceArray<std::int32_t> d_rt_eids(total_slots);
        DeviceArray<float> d_rt_wts(total_slots);
        DeviceArray<std::int32_t> d_rt_parts(total_slots);
        DeviceArray<DeviceMoELayerRuntime> d_rt_layer(1);
        DeviceArray<ovl::Region1OverlayBinding> d_ovl(1);

        // Peer publish lane destination buffers (same GPU loopback proving direct SharedDown + peer route publish).
        DeviceArray<MoENodeLocalRouteLaneControl> d_peer_ctrl(1);
        DeviceArray<std::uint64_t> d_peer_slot_epochs(total_slots);
        DeviceArray<float> d_peer_route_payload(total_slots * kH);
        DeviceArray<float> d_peer_shared_payload(static_cast<std::size_t>(M) * kH);
        DeviceArray<MoENodeLocalRoutePublishLaunch> d_peer_pub(1);

        const std::size_t base_scratch = pf::retainedCUDAPrefillHCFFNScratchBytes(M, kH, kR, kE, kTopK, kFr, kFs);
        const std::size_t cta_scratch_bytes = 256u * ovl::kRegion1OverlayCtaScratchStrideBytes + 64u;
        DeviceArray<std::uint8_t> d_scratch(base_scratch + cta_scratch_bytes);
        auto *const d_epoch_slot = reinterpret_cast<std::uint64_t *>(
            d_scratch.ptr + base_scratch + 256u * ovl::kRegion1OverlayCtaScratchStrideBytes);

        d_trunk.upload(h_trunk, s.stream);
        d_gain.upload(h_gain, s.stream);
        d_router.upload(h_router, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);
        d_local_mask.upload(h_local_mask, s.stream);

        DeviceMoELayerRuntime h_rt{};
        h_rt.active_bank = 0u;
        h_rt.route_expert_ids = d_rt_eids.ptr;
        h_rt.route_weights = d_rt_wts.ptr;
        h_rt.route_participant_ids = d_rt_parts.ptr;
        for (int e = 0; e < kE; ++e)
        {
            h_rt.banks[0].experts[e].owner_participant = h_owner_part[e];
            h_rt.banks[0].experts[e].gate = h_gd[e];
            h_rt.banks[0].experts[e].up   = h_ud[e];
            h_rt.banks[0].experts[e].down = h_dd[e];
            h_rt.banks[0].local_compute_mask[e] = h_local_mask[e];
        }
        d_rt_layer.uploadOne(h_rt, s.stream);

        MoENodeLocalRoutePublishLaunch h_pub{};
        h_pub.lane.control = d_peer_ctrl.ptr;
        h_pub.lane.slot_epochs = d_peer_slot_epochs.ptr;
        h_pub.lane.route_payload = d_peer_route_payload.ptr;
        h_pub.lane.mapped_route_payload = d_peer_route_payload.ptr;
        h_pub.lane.shared_payload = d_peer_shared_payload.ptr;
        h_pub.lane.mapped_shared_payload = d_peer_shared_payload.ptr;
        h_pub.lane.producer_participant = 1;
        h_pub.lane.route_capacity = total_slots;
        h_pub.lane.d_model = kH;
        h_pub.canonical_route_contributions = d_partials.ptr;
        h_pub.domain_assignment.participant_ids = d_rt_parts.ptr;
        h_pub.domain_assignment.capacity = total_slots;
        h_pub.live_route_slots = static_cast<std::uint32_t>(total_slots);
        h_pub.ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        h_pub.payload_precision = MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16;
        ASSERT_TRUE(h_pub.valid());
        d_peer_pub.uploadOne(h_pub, s.stream);

        ovl::Region1OverlayBinding h_ovl{};
        h_ovl.runtime_layer = d_rt_layer.ptr;
        h_ovl.direct_local_mask = d_local_mask.ptr;
        h_ovl.routing_indices = d_r_idx.ptr;
        h_ovl.routing_weights = d_r_wts.ptr;
        h_ovl.route_partials = d_partials.ptr;
        h_ovl.peer_route_publish = d_peer_pub.ptr;
        h_ovl.peer_shared_output = d_sh_out.ptr;
        h_ovl.live_rows_device = d_live_rows.ptr;
        h_ovl.cta_scratch = d_scratch.ptr + base_scratch;
        h_ovl.epoch_slot = d_epoch_slot;
        h_ovl.row_capacity = M;
        h_ovl.top_k = kTopK;
        h_ovl.hidden = kH;
        h_ovl.publish_runtime_route_ledger = 1u;
        h_ovl.preweight_route_slots = 1u;
        h_ovl.skip_nonlocal_zero = 1u;
        h_ovl.direct_peer_shared_down = 1u;
        d_ovl.uploadOne(h_ovl, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makeInv = [&](bool with_overlay, bool force_compat) {
            pf::PrefillHCFFNInvocation inv{};
            inv.row_capacity = M;
            inv.live_rows = d_live_rows.ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            inv.hc_down = makePrefillQuantOp(hc_down.desc);
            inv.hc_raw_down_out = d_raw_down.ptr;
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up = makePrefillQuantOp(hc_up.desc);
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = pf::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router.ptr;
            inv.router_weights.n = kE;
            inv.router_weights.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makePrefillQuantOp(sh_g.desc);
            inv.shared_up   = makePrefillQuantOp(sh_u.desc);
            inv.shared_down = makePrefillQuantOp(sh_d.desc);
            inv.shared_gate_inp = nullptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs   = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            inv.direct_local_mask = with_overlay ? d_local_mask.ptr : nullptr;
            inv.runtime_layer = with_overlay ? d_rt_layer.ptr : nullptr;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = nullptr;
            inv.combined_out = nullptr;
            inv.overlay = with_overlay ? d_ovl.ptr : nullptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = base_scratch;
            inv.routed_gate_up_codebook_mask = (1ull << tc.gu_cb) | (force_compat ? (1ull << 19) : 0ull);
            inv.routed_down_codebook_mask    = (1ull << tc.dn_cb) | (force_compat ? (1ull << 19) : 0ull);
            inv.routed_gate_up_all_coded     = all_coded && !force_compat;
            return inv;
        };

        // 1) Oracle pass (same shard, unmasked raw route_partials, standard local shared_output).
        ovl::Region1OverlayBinding h_oracle_ovl{};
        h_oracle_ovl.routing_indices = d_r_idx.ptr;
        h_oracle_ovl.routing_weights = d_r_wts.ptr;
        h_oracle_ovl.route_partials = d_partials.ptr;
        h_oracle_ovl.cta_scratch = d_scratch.ptr + base_scratch;
        h_oracle_ovl.row_capacity = M;
        h_oracle_ovl.top_k = kTopK;
        h_oracle_ovl.hidden = kH;
        h_oracle_ovl.publish_runtime_route_ledger = 0u;
        h_oracle_ovl.preweight_route_slots = 0u;
        h_oracle_ovl.skip_nonlocal_zero = 1u;
        h_oracle_ovl.direct_peer_shared_down = 0u;
        DeviceArray<ovl::Region1OverlayBinding> d_oracle_ovl(1);
        d_oracle_ovl.uploadOne(h_oracle_ovl, s.stream);

        pf::PrefillHCFFNInvocation oracle_inv = makeInv(/*with_overlay=*/false, /*force_compat=*/tc.force_compat);
        oracle_inv.overlay = d_oracle_ovl.ptr;
        const std::uint64_t oracle_gen = next_gen++;
        const auto oracle_adm = pf::prepareCUDARetainedPrefillHCFFN(device, oracle_inv, oracle_gen);
        d_sh_out.zero(s.stream);
        d_partials.zero(s.stream);
        pf::launchCUDARetainedPrefillHCFFN(oracle_adm, s.stream, oracle_gen);
        requireCUDA(cudaStreamSynchronize(s.stream), "sync oracle p2");
        const auto oracle_sh_out = d_sh_out.download(s.stream);
        const auto oracle_partials = d_partials.download(s.stream);
        const auto oracle_r_idx = d_r_idx.download(s.stream);
        const auto oracle_r_wts = d_r_wts.download(s.stream);

        // 2) Production captured Region-1 graph with direct_peer_shared_down=1 + fused preweight + skip_nonlocal_zero=1.
        const std::uint64_t cand_gen = next_gen++;
        pf::PrefillHCFFNInvocation cand_inv = makeInv(/*with_overlay=*/true, /*force_compat=*/tc.force_compat);
        const auto cand_adm = pf::prepareCUDARetainedPrefillHCFFN(device, cand_inv, cand_gen);

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "BeginCapture P2R1");
        pf::launchCUDARetainedPrefillHCFFN(cand_adm, s.stream, cand_gen);
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture P2R1");
        EXPECT_EQ(countCapturedKernelNodes(cap.graph), 1u);
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate P2R1");

        std::vector<float> poison_sh(static_cast<std::size_t>(M) * kH, kSharedPoison);
        std::vector<float> poison_partials(total_slots * kH, 7.25f);
        for (std::uint64_t epoch = 1u; epoch <= 2u; ++epoch)
        {
            MoENodeLocalRouteLaneControl h_ctrl{};
            h_ctrl.producer_participant = 1;
            h_ctrl.root_participant = 0;
            h_ctrl.route_capacity = total_slots;
            h_ctrl.d_model = kH;
            h_ctrl.produced_epoch = epoch - 1u;
            h_ctrl.consumed_epoch = epoch - 1u;
            d_peer_ctrl.uploadOne(h_ctrl, s.stream);
            d_sh_out.upload(poison_sh, s.stream);
            d_peer_shared_payload.zero(s.stream);
            d_partials.upload(poison_partials, s.stream);
            d_peer_route_payload.zero(s.stream);
            d_peer_slot_epochs.zero(s.stream);

            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch P2R1");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync P2R1");

            EXPECT_EQ(d_peer_ctrl.downloadOne(s.stream).produced_epoch, epoch);

            // Proof 1: local inv.shared_output was NEVER written (direct P2P SharedDown bypassed it!).
            const auto got_local_sh = d_sh_out.download(s.stream);
            for (std::size_t i = 0u; i < static_cast<std::size_t>(live_M) * kH; ++i)
            {
                ASSERT_EQ(got_local_sh[i], kSharedPoison)
                    << "direct_peer_shared_down violated: local shared_output modified at " << i;
            }

            // Proof 2: lane.shared_payload is strict 0-ULP bit-identical to oracle shared_output!
            const auto got_peer_sh = d_peer_shared_payload.download(s.stream);
            ASSERT_EQ(std::memcmp(got_peer_sh.data(), oracle_sh_out.data(),
                                  static_cast<std::size_t>(live_M) * kH * sizeof(float)), 0)
                << "Direct P2P SharedDown 0-ULP mismatch on epoch=" << epoch;

            // Proof 3: local route_partials carry exact fused Phase-8 preweighted values, non-local
            // slots are NOT zeroed by Phase 9a (retaining non-zero poison or overlaid scratch), and
            // peer route_payload + slot_epochs carry exact FixedPoint32Adaptive16 encodings!
            const auto got_partials = d_partials.download(s.stream);
            const auto got_peer_epochs = d_peer_slot_epochs.download(s.stream);
            const auto got_peer_wire = d_peer_route_payload.download(s.stream);
            std::size_t nonlocal_nonzero_count = 0u;
            for (int r = 0; r < live_M; ++r)
            {
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::size_t flat = static_cast<std::size_t>(r) * kTopK + k;
                    const std::int32_t eid = static_cast<std::int32_t>(oracle_r_idx[flat]);
                    if (h_local_mask[eid] == 0u)
                    {
                        if (got_partials[flat * kH] != 0.0f)
                            ++nonlocal_nonzero_count;
                        continue;
                    }
                    const float w = oracle_r_wts[flat];
                    for (int c = 0; c < kH; ++c)
                    {
                        const std::size_t idx = flat * kH + c;
                        const float expected = w * oracle_partials[idx];
                        ASSERT_EQ(std::memcmp(&got_partials[idx], &expected, sizeof(float)), 0)
                            << "Fused Phase-8 preweight 0-ULP mismatch flat=" << flat << " col=" << c;
                    }
                    const std::uint64_t tag = got_peer_epochs[flat];
                    EXPECT_EQ(tag & ~kMoENodeLocalSlotEpochFlagsMask, epoch);
                    const bool is_wide = (tag & kMoENodeLocalSlotEpochWideBit) != 0u;
                    for (int c = 0; c < kH; ++c)
                    {
                        const std::int32_t exp_q = hostQuantizePrefillFixed32(got_partials[flat * kH + c]);
                        const std::int32_t got_q = is_wide
                            ? reinterpret_cast<const std::int32_t *>(got_peer_wire.data() + flat * kH)[c]
                            : static_cast<std::int32_t>(
                                  reinterpret_cast<const std::int16_t *>(got_peer_wire.data() + flat * kH)[c]);
                        ASSERT_EQ(got_q, exp_q)
                            << "Peer published fixed-point mismatch flat=" << flat << " col=" << c;
                    }
                }
            }
            EXPECT_GT(nonlocal_nonzero_count, 0u)
                << "skip_nonlocal_zero=1 should leave non-local route_partials un-zeroed";
        }
    }
}

/**
 * @test Proves Wave 3A `ContinuationCohort` `prefolded_cohort_rows` + `fast_direct_tk0_fold`
 *       end-to-end inside captured CUDA graphs across M=1 (decode), M=8 (grouped verifier),
 *       and M=32/live=13 (prefill FP32 and SuccessFixedPoint32Adaptive16 canonical tickets):
 *       - Peer `launchCUDAMappedOverlayPeerPublish` pre-weights & folds GPU-cohort slots into `[M, H]`.
 *       - Root `launchCUDAMappedOverlayReturnFoldGate` skips Phase-2 GDDR6X materialization,
 *         folds local + direct `canonical_tickets[0]` + prefolded peer + fused peer shared gate,
 *         and advances `consumed_sequence` + `consumed_epoch` cleanly across repeated replays.
 *       - Proves strict `0-ULP` (`memcmp == 0`) parity against CPU reference AND exact M=1 vs M=8
 *         serial-row byte equivalence.
 */
TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, ContinuationCohortPrefoldedAndDirectTk0FoldZeroUlpReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kH = 2560;
    constexpr int kTopK = 10;

    struct CohortCase
    {
        const char *label;
        int row_cap;
        int live_rows;
        bool fixed_point_tk0;
        bool with_contributor_ticket;
    };
    const std::array<CohortCase, 5> cases = {{
        {"M1_FP32_DirectTk0",                        1,  1, false, false},
        {"M8_FP32_DirectTk0",                        8,  8, false, false},
        {"M32_Live13_FP32_DirectTk0",               32, 13, false, false},
        {"M32_Live13_Fixed16_DirectTk0",            32, 13, true,  false},
        {"M32_Live13_Fixed16_MultiSocket_DirectTk1", 32, 13, true, true},
    }};

    std::vector<float> m1_row0_combined;
    std::vector<float> m8_row0_combined;

    for (std::size_t ci = 0u; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;
        const std::uint32_t total_slots = static_cast<std::uint32_t>(M * kTopK);

        // Deterministic slot ownership: k % 3 == 2 -> external CPU (-1), else GPU cohort (>= 0).
        std::vector<std::int32_t> h_parts(total_slots, -1);
        std::vector<float> h_weights(total_slots, 0.0f);
        constexpr float kRootCpuSlotPoison = -999.25f;
        std::vector<float> h_root_slots(static_cast<std::size_t>(total_slots) * kH, kRootCpuSlotPoison);
        std::vector<float> h_peer_slots(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<float> h_norm_in(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_sh_gate(kH, 0.0f); // dot == 0 -> exact sigmoid(0) == 0.5f (0-ULP)
        std::vector<float> h_root_sh(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_peer_sh(static_cast<std::size_t>(M) * kH, 0.0f);

        // Canonical ticket compact payload (CPU external slots).
        std::vector<std::int32_t> h_tk_orig;
        std::vector<std::int32_t> h_tk_comp;
        std::vector<float> h_tk_rows(static_cast<std::size_t>(total_slots) * kH, 0.0f);

        std::vector<float> expected_routed(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> expected_combined(static_cast<std::size_t>(M) * kH, 0.0f);

        std::size_t next_dest_row = 0u;
        for (int r = 0; r < live_M; ++r)
        {
            // Keep row-0 inputs identical between M=1 and M=8 to prove serial-vs-grouped byte equality!
            const std::uint32_t salt = (ci <= 1u) ? 777u : static_cast<std::uint32_t>(ci * 97u + 13u);
            for (int c = 0; c < kH; ++c)
            {
                const std::uint32_t h = static_cast<std::uint32_t>((r * 53 + c * 11 + salt) * 2654435761u);
                h_norm_in[static_cast<std::size_t>(r) * kH + c] = (static_cast<int>(h & 0x3Fu) - 32) * 0.015625f;
                h_root_sh[static_cast<std::size_t>(r) * kH + c] = (static_cast<int>((h >> 6) & 0x3Fu) - 32) * 0.03125f;
                h_peer_sh[static_cast<std::size_t>(r) * kH + c] = (static_cast<int>((h >> 12) & 0x3Fu) - 32) * 0.03125f;
            }

            std::vector<int> cpu_ks;
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                const bool is_cpu = (k % 3 == 2);
                h_parts[sl] = is_cpu ? -1 : ((k & 1) ? 1 : 0);
                h_weights[sl] = 0.0625f * static_cast<float>((k % 4) + 1);
                if (is_cpu)
                {
                    cpu_ks.push_back(k);
                }
                else
                {
                    for (int c = 0; c < kH; ++c)
                    {
                        const std::uint32_t h = static_cast<std::uint32_t>((sl * 131 + c * 17 + salt) * 2654435761u);
                        h_root_slots[static_cast<std::size_t>(sl) * kH + c] = (static_cast<int>(h & 0x7Fu) - 64) * 0.015625f;
                        h_peer_slots[static_cast<std::size_t>(sl) * kH + c] = (static_cast<int>((h >> 7) & 0x7Fu) - 64) * 0.015625f;
                    }
                }
            }

            // Build CPU canonical ticket rows & exact expected routed/combined output.
            std::vector<float> cpu_row_contrib(static_cast<std::size_t>(kTopK) * kH, 0.0f);
            if (!tc.fixed_point_tk0)
            {
                for (int k : cpu_ks)
                {
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    const std::size_t comp_idx = next_dest_row++;
                    h_tk_orig.push_back(static_cast<std::int32_t>(sl));
                    h_tk_comp.push_back(static_cast<std::int32_t>(comp_idx));
                    for (int c = 0; c < kH; ++c)
                    {
                        const std::uint32_t h = static_cast<std::uint32_t>((sl * 193 + c * 23 + salt) * 2654435761u);
                        const float v = (static_cast<int>(h & 0x7Fu) - 64) * 0.015625f;
                        h_tk_rows[comp_idx * kH + c] = v;
                        cpu_row_contrib[static_cast<std::size_t>(k) * kH + c] = v;
                    }
                }
            }
            else if (!cpu_ks.empty())
            {
                const std::size_t dest_row = next_dest_row++;
                const bool make_wide = ((r & 1) == 1);
                std::vector<std::int32_t> q_acc(kH, 0);
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((r * 211 + c * 29 + salt) * 2654435761u);
                    float v = (static_cast<int>(h & 0x7Fu) - 64) * 0.015625f;
                    if (make_wide && c == 7)
                        v = 12.25f; // > 32767 / 4096 -> triggers adaptive wide int32 row!
                    q_acc[c] = hostQuantizePrefillFixed32(v);
                }
                if (!make_wide)
                {
                    auto *dst16 = reinterpret_cast<std::int16_t *>(h_tk_rows.data() + dest_row * kH);
                    for (int c = 0; c < kH; ++c)
                        dst16[c] = static_cast<std::int16_t>(q_acc[c]);
                }
                else
                {
                    auto *dst32 = reinterpret_cast<std::int32_t *>(h_tk_rows.data() + dest_row * kH);
                    for (int c = 0; c < kH; ++c)
                        dst32[c] = q_acc[c];
                }
                for (std::size_t idx = 0u; idx < cpu_ks.size(); ++idx)
                {
                    const int k = cpu_ks[idx];
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    h_tk_orig.push_back(static_cast<std::int32_t>(sl));
                    if (idx == 0u)
                    {
                        h_tk_comp.push_back(
                            static_cast<std::int32_t>(dest_row) |
                            (make_wide ? kMoEOverlayCanonicalTicketCompactWideFlag : 0));
                        for (int c = 0; c < kH; ++c)
                            cpu_row_contrib[static_cast<std::size_t>(k) * kH + c] =
                                static_cast<float>(q_acc[c]) * (1.0f / 4096.0f);
                    }
                    else
                    {
                        h_tk_comp.push_back(kMoEOverlayCanonicalTicketZeroSlot);
                    }
                }
            }

            // Compute exact host reference matching strict ascending route order + peer prefold!
            for (int c = 0; c < kH; ++c)
            {
                float peer_sum = 0.0f;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    if (h_parts[sl] >= 0)
                        peer_sum = peer_sum + (h_peer_slots[static_cast<std::size_t>(sl) * kH + c] * h_weights[sl]);
                }
                float root_sum = 0.0f;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                    if (h_parts[sl] >= 0)
                        root_sum = root_sum + (h_root_slots[static_cast<std::size_t>(sl) * kH + c] * h_weights[sl]);
                    else
                        root_sum = root_sum + cpu_row_contrib[static_cast<std::size_t>(k) * kH + c];
                }
                const float routed = root_sum + peer_sum;
                expected_routed[static_cast<std::size_t>(r) * kH + c] = routed;
                const float sh_reduced = h_root_sh[static_cast<std::size_t>(r) * kH + c] +
                                         h_peer_sh[static_cast<std::size_t>(r) * kH + c];
                expected_combined[static_cast<std::size_t>(r) * kH + c] = routed + (0.5f * sh_reduced);
            }
        }

        // Allocate device buffers for peer publish + root Region 2 + inline canonical_tickets[0].
        DeviceArray<std::int32_t> d_parts(total_slots);
        DeviceArray<float> d_weights(total_slots);
        DeviceArray<float> d_root_slots(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_slots(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_route_payload(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_shared_payload(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::uint64_t> d_peer_slot_epochs(total_slots);
        DeviceArray<MoENodeLocalRouteLaneControl> d_peer_ctrl(1);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> d_peer_binding(1);
        DeviceArray<std::uint64_t> d_epoch_slot(2);
        DeviceArray<std::int32_t> d_val_status(1);
        DeviceArray<int> d_live_rows(1);

        DeviceArray<MoEOverlayCanonicalRouteTicketControl> d_tk_ctrl(1);
        DeviceArray<std::int32_t> d_tk_orig(std::max<std::size_t>(1u, total_slots));
        DeviceArray<std::int32_t> d_tk_comp(std::max<std::size_t>(1u, total_slots));
        DeviceArray<float> d_tk_rows(static_cast<std::size_t>(total_slots) * kH);

        DeviceArray<float> d_norm_in(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_root_sh(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_peer_sh(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_routed_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_gate_scratch(M);

        d_parts.upload(h_parts, s.stream);
        d_weights.upload(h_weights, s.stream);
        d_root_slots.upload(h_root_slots, s.stream);
        d_peer_slots.upload(h_peer_slots, s.stream);
        d_norm_in.upload(h_norm_in, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_peer_sh.upload(h_peer_sh, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_tk_orig.zero(s.stream);
        d_tk_comp.zero(s.stream);
        if (!h_tk_orig.empty())
        {
            requireCUDA(cudaMemcpyAsync(d_tk_orig.ptr, h_tk_orig.data(),
                                        h_tk_orig.size() * sizeof(std::int32_t),
                                        cudaMemcpyHostToDevice, s.stream), "upload tk_orig");
            requireCUDA(cudaMemcpyAsync(d_tk_comp.ptr, h_tk_comp.data(),
                                        h_tk_comp.size() * sizeof(std::int32_t),
                                        cudaMemcpyHostToDevice, s.stream), "upload tk_comp");
        }
        d_tk_rows.upload(h_tk_rows, s.stream);

        MoENodeLocalRoutePeerDeviceBinding peer_bind{};
        peer_bind.control = d_peer_ctrl.ptr;
        peer_bind.slot_epochs = d_peer_slot_epochs.ptr;
        peer_bind.route_payload = d_peer_route_payload.ptr;
        peer_bind.mapped_route_payload = d_peer_route_payload.ptr;
        peer_bind.shared_payload = d_peer_shared_payload.ptr;
        peer_bind.mapped_shared_payload = d_peer_shared_payload.ptr;
        peer_bind.producer_participant = 1;
        peer_bind.route_capacity = total_slots;
        peer_bind.d_model = kH;
        d_peer_binding.uploadOne(peer_bind, s.stream);

        MoEDomainRouteAssignmentLedger assign{};
        assign.participant_ids = d_parts.ptr;
        assign.capacity = total_slots;

        r2::MappedOverlayPeerPublishInvocation pub_inv{};
        pub_inv.publish = MoENodeLocalRoutePublishLaunch{
            .lane = peer_bind,
            .canonical_route_contributions = d_peer_slots.ptr,
            .domain_assignment = assign,
            .live_route_slots = total_slots,
            .ownership = MoENodeLocalRouteOwnership::ContinuationCohort,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        pub_inv.peer_shared_output = d_peer_sh.ptr;
        pub_inv.cohort_route_weights = d_weights.ptr;
        pub_inv.live_rows = d_live_rows.ptr;
        pub_inv.epoch_slot = d_epoch_slot.ptr;
        pub_inv.row_capacity = M;
        pub_inv.top_k = kTopK;
        pub_inv.d_model = kH;
        pub_inv.prefolded_cohort_rows = true;

        DeviceArray<MoEOverlayCanonicalRouteTicketControl> d_contrib_ctrl(1u);
        r2::MappedOverlayReturnFoldGateInvocation rfg_inv{};
        rfg_inv.row_capacity = M;
        rfg_inv.top_k = kTopK;
        rfg_inv.d_model = kH;
        rfg_inv.live_rows = d_live_rows.ptr;
        const auto payload_tk = MoEOverlayCanonicalRouteTicketConsumeLaunch{
            .control = d_tk_ctrl.ptr,
            .original_route_slots = d_tk_orig.ptr,
            .compact_route_slots = d_tk_comp.ptr,
            .compact_preweighted_contributions_fp32 = d_tk_rows.ptr,
            .canonical_route_contributions_fp32 = d_root_slots.ptr,
            .route_capacity = total_slots,
            .d_model = kH,
            .payload = MoEOverlayCanonicalRouteTicketPayload::CanonicalRows,
            .output_fixed_point_int32_bits = 0u,
            .work = MoEOverlayCanonicalRouteTicketWork::OriginalProtocol,
        };
        if (tc.with_contributor_ticket)
        {
            // Place metadataOnly ContributorCompletion at index 0 and payload CanonicalRows at index 1
            // to prove multi-socket CPU topologies activate fast_direct_tk0_fold regardless of ticket order.
            rfg_inv.canonical_ticket_count = 2u;
            rfg_inv.canonical_tickets[0] = MoEOverlayCanonicalRouteTicketConsumeLaunch{
                .control = d_contrib_ctrl.ptr,
                .original_route_slots = nullptr,
                .compact_route_slots = nullptr,
                .compact_preweighted_contributions_fp32 = nullptr,
                .canonical_route_contributions_fp32 = nullptr,
                .route_capacity = total_slots,
                .d_model = kH,
                .payload = MoEOverlayCanonicalRouteTicketPayload::ContributorCompletion,
                .output_fixed_point_int32_bits = 0u,
                .work = MoEOverlayCanonicalRouteTicketWork::OriginalProtocol,
            };
            rfg_inv.canonical_tickets[1] = payload_tk;
        }
        else
        {
            rfg_inv.canonical_ticket_count = 1u;
            rfg_inv.canonical_tickets[0] = payload_tk;
        }
        rfg_inv.has_route_fold = true;
        rfg_inv.prefolded_cohort_rows = true;
        rfg_inv.route_consume = MoENodeLocalRouteConsumeLaunch{
            .peers = d_peer_binding.ptr,
            .peer_count = 1u,
            .root_canonical_route_contributions = d_root_slots.ptr,
            .domain_assignment = assign,
            .external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank,
            .dense_output = d_routed_out.ptr,
            .validation_status = d_val_status.ptr,
            .root_participant = 0,
            .physical_rows = static_cast<std::uint32_t>(M),
            .top_k = static_cast<std::uint32_t>(kTopK),
            .d_model = static_cast<std::uint32_t>(kH),
            .ownership = MoENodeLocalRouteOwnership::ContinuationCohort,
            .cohort_route_weights = d_weights.ptr,
            .cohort_route_capacity = total_slots,
            .gated_shared_residual = nullptr,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        rfg_inv.has_shared_gate = true;
        rfg_inv.fuse_peer_shared_reduce = true;
        rfg_inv.normalized_input = d_norm_in.ptr;
        rfg_inv.shared_gate_inp = d_sh_gate.ptr;
        rfg_inv.shared_output = d_root_sh.ptr;
        rfg_inv.combined_output = d_combined_out.ptr;
        rfg_inv.gate_factors_scratch = d_gate_scratch.ptr;

        ASSERT_TRUE(r2::prepareCUDAMappedOverlayPeerPublish(device, pub_inv, 1u));
        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, rfg_inv, 1u));

        // Capture PeerPublish + ReturnFoldGate in ONE CUDA graph and replay twice!
        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "BeginCapture Cohort");
        ASSERT_TRUE(r2::launchCUDAMappedOverlayPeerPublish(device, pub_inv, s.stream));
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, rfg_inv, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture Cohort");
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate Cohort");

        MoENodeLocalRouteLaneControl h_peer_ctrl{};
        h_peer_ctrl.producer_participant = 1;
        h_peer_ctrl.root_participant = 0;
        h_peer_ctrl.route_capacity = total_slots;
        h_peer_ctrl.d_model = kH;
        h_peer_ctrl.produced_epoch = 0u;
        h_peer_ctrl.consumed_epoch = 0u;
        d_peer_ctrl.uploadOne(h_peer_ctrl, s.stream);
        d_peer_slot_epochs.zero(s.stream);

        for (std::uint64_t replay = 1u; replay <= 2u; ++replay)
        {
            // Restore shared_output (in-place gated) and publish next canonical ticket sequence!
            d_root_sh.upload(h_root_sh, s.stream);
            d_routed_out.zero(s.stream);
            d_combined_out.zero(s.stream);
            MoEOverlayCanonicalRouteTicketControl h_tk_ctrl{};
            h_tk_ctrl.workspace_generation = 1u;
            h_tk_ctrl.published_sequence = replay;
            h_tk_ctrl.consumed_sequence = replay - 1u;
            h_tk_ctrl.live_entry_count = h_tk_orig.size();
            h_tk_ctrl.residency_epoch = replay;
            h_tk_ctrl.layer_idx = 0;
            h_tk_ctrl.route_capacity = static_cast<std::int32_t>(total_slots);
            h_tk_ctrl.d_model = kH;
            h_tk_ctrl.publication_status = static_cast<std::int32_t>(
                tc.fixed_point_tk0
                    ? MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16
                    : MoEOverlayCanonicalRouteTicketStatus::Success);
            d_tk_ctrl.uploadOne(h_tk_ctrl, s.stream);
            if (tc.with_contributor_ticket)
            {
                MoEOverlayCanonicalRouteTicketControl h_contrib_ctrl = h_tk_ctrl;
                h_contrib_ctrl.live_entry_count = 0u;
                h_contrib_ctrl.publication_status =
                    static_cast<std::int32_t>(MoEOverlayCanonicalRouteTicketStatus::Success);
                d_contrib_ctrl.uploadOne(h_contrib_ctrl, s.stream);
            }

            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch Cohort");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync Cohort");

            // Verify ticket & peer protocol acknowledgement advanced cleanly!
            const auto got_tk_ctrl = d_tk_ctrl.downloadOne(s.stream);
            EXPECT_EQ(got_tk_ctrl.consumed_sequence, replay) << "tk payload not acknowledged on replay=" << replay;
            if (tc.with_contributor_ticket)
            {
                const auto got_contrib_ctrl = d_contrib_ctrl.downloadOne(s.stream);
                EXPECT_EQ(got_contrib_ctrl.consumed_sequence, replay)
                    << "contributor completion ticket not acknowledged on replay=" << replay;
            }
            // Prove zero-copy fast_direct_tk0_fold bypassed Phase-2 materialization into d_root_slots!
            const auto got_root_slots = d_root_slots.download(s.stream);
            for (std::uint32_t sl = 0u; sl < static_cast<std::uint32_t>(live_M * kTopK); ++sl)
            {
                if (h_parts[sl] == -1)
                {
                    EXPECT_EQ(got_root_slots[static_cast<std::size_t>(sl) * kH], kRootCpuSlotPoison)
                        << "fast_direct_tk0_fold should not materialize CPU slot " << sl << " into root VRAM!";
                }
            }
            const auto got_peer_ctrl = d_peer_ctrl.downloadOne(s.stream);
            EXPECT_EQ(got_peer_ctrl.produced_epoch, replay);
            EXPECT_EQ(got_peer_ctrl.consumed_epoch, replay);
            EXPECT_EQ(d_val_status.downloadOne(s.stream),
                      static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success));

            // Verify 0-ULP bit-exact routed & combined outputs (including zeroed padded tail rows)!
            const auto got_routed = d_routed_out.download(s.stream);
            const auto got_combined = d_combined_out.download(s.stream);
            ASSERT_EQ(std::memcmp(got_routed.data(), expected_routed.data(),
                                  expected_routed.size() * sizeof(float)), 0)
                << "Routed 0-ULP mismatch on " << tc.label << " replay=" << replay;
            ASSERT_EQ(std::memcmp(got_combined.data(), expected_combined.data(),
                                  expected_combined.size() * sizeof(float)), 0)
                << "Combined 0-ULP mismatch on " << tc.label << " replay=" << replay;

            if (ci == 0u && replay == 1u)
                m1_row0_combined.assign(got_combined.begin(), got_combined.begin() + kH);
            if (ci == 1u && replay == 1u)
                m8_row0_combined.assign(got_combined.begin(), got_combined.begin() + kH);
        }
    }

    ASSERT_EQ(m1_row0_combined.size(), static_cast<std::size_t>(kH));
    ASSERT_EQ(m8_row0_combined.size(), static_cast<std::size_t>(kH));
    ASSERT_EQ(std::memcmp(m1_row0_combined.data(), m8_row0_combined.data(),
                          static_cast<std::size_t>(kH) * sizeof(float)), 0)
        << "Serial M=1 vs Grouped M=8 row-0 byte equivalence violated!";
}

#if CUDART_VERSION >= 13000
/**
 * @test The raw cohort return of DeepSeek-V4 prefill takes the local CPU tickets inline.
 *
 * One capture replays full, one-row, empty, partial, skewed, CPU-only, GPU-only and aborted batches in
 * large-to-small order. Every launch is submitted before the CPU publishes, as in a retained parent, so a
 * control that does not wait would sum stale CPU slots. A private capture replaces only the work leaf and
 * proves the submitted grid. The control and the work node are the only kernels of the inbound hand-over.
 */
TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, CountedCohortInlineTicketReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;
    constexpr int kTopK = 6;
    enum class Cpu { Publish, Abort };
    struct Step { const char *label; int live; int (*owner)(int slot, int slots); Cpu cpu; };

    // The second shape has one narrow tile per slot, so the CPU rows, not the GPU tiles, set some grids.
    for (const auto [M, kH] : {std::pair{1, 2560}, std::pair{65, 67}, std::pair{257, 2560}})
    {
        SCOPED_TRACE("rows=" + std::to_string(M) + " width=" + std::to_string(kH));
        const std::size_t slots = std::size_t(M) * kTopK, width = kH;
        const auto mixed = [](int slot, int) { return slot % 3 == 2 ? -1 : slot & 1; };
        const auto cpuOnly = [](int, int) { return -1; };
        const auto gpuOnly = [](int slot, int) { return slot & 1; };
        const auto lastGpu = [](int slot, int count) { return slot + 1 == count ? 1 : -1; };
        const Step steps[]{
            {"full", M, mixed, Cpu::Publish}, {"one row", 1, mixed, Cpu::Publish}, {"empty", 0, mixed, Cpu::Publish},
            {"partial", std::min(M, 7), mixed, Cpu::Publish}, {"skewed", M, lastGpu, Cpu::Publish},
            {"CPU only", M, cpuOnly, Cpu::Publish}, {"GPU only", M, gpuOnly, Cpu::Publish},
            {"aborted", M, mixed, Cpu::Abort}, {"after abort", M, mixed, Cpu::Publish}};

        std::vector<float> root(slots * width), peer(slots * width);
        for (std::size_t i = 0; i < root.size(); ++i)
        {
            root[i] = 0.015625f * static_cast<float>(static_cast<int>(((i * 2654435761u) >> 9) & 127u) - 64);
            peer[i] = 0.125f * static_cast<float>(1u + i % 7u);
        }
        DeviceArray<float> dRoot(root.size()), dPeer(peer.size()), dRows(root.size());
        DeviceArray<std::int32_t> dOwners(slots), dLive(1), dStatus(1), dOriginal(slots), dCompact(slots);
        DeviceArray<std::uint64_t> dTags(slots);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> dPeers(1);
        MappedRecord<MoENodeLocalRouteLaneControl> lane;
        MappedRecord<MoEOverlayCanonicalRouteTicketControl> payload, completion;
        dPeer.upload(peer, s.stream);
        lane.host->producer_participant = 1;
        lane.host->root_participant = 0;
        lane.host->route_capacity = static_cast<std::uint32_t>(slots);
        lane.host->d_model = static_cast<std::uint32_t>(kH);
        for (auto *ticket : {payload.host, completion.host})
        {
            ticket->workspace_generation = 1;
            ticket->layer_idx = 0;
            ticket->route_capacity = static_cast<std::int32_t>(slots);
            ticket->d_model = kH;
        }
        dPeers.uploadOne({.control = lane.device, .slot_epochs = dTags.ptr, .route_payload = dPeer.ptr,
            .mapped_route_payload = dPeer.ptr, .producer_participant = 1,
            .route_capacity = static_cast<std::uint32_t>(slots), .d_model = static_cast<std::uint32_t>(kH)}, s.stream);

        r2::MappedOverlayReturnFoldGateInvocation inv{};
        inv.row_capacity = M;
        inv.top_k = kTopK;
        inv.d_model = kH;
        inv.live_rows = dLive.ptr;
        inv.has_route_fold = true;
        inv.cohort_slot_sums = dRoot.ptr;
        inv.route_consume = {.peers = dPeers.ptr, .peer_count = 1, .root_canonical_route_contributions = dRoot.ptr,
            .domain_assignment = {.participant_ids = dOwners.ptr, .capacity = static_cast<std::uint32_t>(slots)},
            .external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank,
            .validation_status = dStatus.ptr, .root_participant = 0, .physical_rows = static_cast<std::uint32_t>(M),
            .top_k = kTopK, .d_model = static_cast<std::uint32_t>(kH),
            .ownership = MoENodeLocalRouteOwnership::ContinuationCohort};
        inv.canonical_ticket_count = 2;
        inv.canonical_tickets[0] = {.control = completion.device, .route_capacity = slots, .d_model = kH,
            .payload = MoEOverlayCanonicalRouteTicketPayload::ContributorCompletion};
        inv.canonical_tickets[1] = {.control = payload.device, .original_route_slots = dOriginal.ptr,
            .compact_route_slots = dCompact.ptr, .compact_preweighted_contributions_fp32 = dRows.ptr,
            .canonical_route_contributions_fp32 = dRoot.ptr, .route_capacity = slots, .d_model = kH};
        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, 1));
        // A fixed width has no control to await the CPU, and a ticket may only fill this cohort's own bank.
        auto refused = inv;
        refused.live_rows = nullptr;
        EXPECT_FALSE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, refused, 1));
        refused = inv;
        refused.canonical_tickets[1].canonical_route_contributions_fp32 = dPeer.ptr;
        EXPECT_FALSE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, refused, 1));
        refused = inv;
        refused.canonical_tickets[0].route_capacity = slots + 1;
        EXPECT_FALSE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, refused, 1));

        CUDAGraphCapture transfer(s.stream, ordinal), witness(s.stream, ordinal);
        for (auto *capture : {&transfer, &witness})
        {
            ASSERT_TRUE(capture->beginCapture());
            ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
            ASSERT_TRUE(capture->endCapture());
        }
        EXPECT_EQ(countHandoverKernels(transfer.graph()), 2u) << "inbound hand-over of one prefill layer";
        DeviceArray<unsigned> shape(6);
        const unsigned resident = installHandoverGridProbe(witness.graph(), ordinal, shape.ptr);
        ASSERT_TRUE(transfer.instantiate());
        ASSERT_TRUE(witness.instantiate());

        std::uint64_t epoch = 0;
        for (const auto &step : steps)
        {
            SCOPED_TRACE(step.label);
            ++epoch;
            const int active = step.live * kTopK;
            // Stale positive owners beyond the live prefix must stay untouched.
            std::vector<std::int32_t> owners(slots, 1), original(slots, -1), compact(slots, -1);
            std::vector<std::uint64_t> tags(slots, 0);
            std::vector<float> rows(root.size(), 321.5f);
            auto expected = root;
            unsigned owned = 0, routes = 0;
            for (int slot = 0; slot < active; ++slot)
                routes += (owners[slot] = step.owner(slot, active)) < 0;
            const unsigned published = step.cpu == Cpu::Publish ? routes : 0u;
            for (int slot = 0, entry = 0; slot < active; ++slot)
            {
                const auto base = std::size_t(slot) * width;
                if (owners[slot] >= 0)
                {
                    ++owned;
                    tags[slot] = epoch;
                    for (std::size_t c = 0; c < width; ++c) expected[base + c] = root[base + c] + peer[base + c];
                    continue;
                }
                if (!published) continue; // An aborted ticket leaves the bank as it was.
                // Reverse the compact order: the ticket names a slot, it does not imply one.
                const auto source = published - 1u - static_cast<unsigned>(entry);
                original[entry] = slot;
                compact[entry++] = static_cast<std::int32_t>(source);
                for (std::size_t c = 0; c < width; ++c)
                    expected[base + c] = rows[source * width + c] = -0.25f * static_cast<float>(1u + (slot + c + epoch) % 11u);
            }
            dOwners.upload(owners, s.stream);
            dOriginal.upload(original, s.stream);
            dCompact.upload(compact, s.stream);
            dTags.upload(tags, s.stream);
            dRows.upload(rows, s.stream);
            dRoot.upload(root, s.stream);
            dLive.uploadOne(step.live, s.stream);
            requireCUDA(cudaStreamSynchronize(s.stream), "inputs of one cohort batch");
            storeProtocolWord(lane.host->produced_epoch, epoch);

            ASSERT_TRUE(transfer.launch());
            EXPECT_EQ(cudaStreamQuery(s.stream), cudaErrorNotReady) << "the control must wait for the CPU";
            for (auto *ticket : {completion.host, payload.host})
            {
                const bool aborted = step.cpu == Cpu::Abort;
                ticket->live_entry_count = ticket == payload.host ? published : 0u;
                ticket->residency_epoch = aborted ? 0u : epoch;
                ticket->publication_status = static_cast<std::int32_t>(aborted
                    ? MoEOverlayCanonicalRouteTicketStatus::Aborted : MoEOverlayCanonicalRouteTicketStatus::Success);
                storeProtocolWord(ticket->published_sequence, epoch);
            }
            requireCUDA(cudaStreamSynchronize(s.stream), "cohort return");
            EXPECT_EQ(loadProtocolWord(payload.host->consumed_sequence), epoch);
            EXPECT_EQ(loadProtocolWord(completion.host->consumed_sequence), epoch);
            EXPECT_EQ(loadProtocolWord(lane.host->consumed_epoch), epoch);
            EXPECT_EQ(dStatus.downloadOne(s.stream), static_cast<int>(MoENodeLocalRouteExchangeCode::Success));
            const auto actual = dRoot.download(s.stream);
            ASSERT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);

            // Offer the same publication to the private capture, whose work leaf acknowledges nothing.
            for (auto *ticket : {completion.host, payload.host}) storeProtocolWord(ticket->consumed_sequence, epoch - 1);
            shape.zero(s.stream);
            ASSERT_TRUE(witness.launch());
            requireCUDA(cudaStreamSynchronize(s.stream), "cohort return grid");
            const unsigned tiles = owned * ((static_cast<unsigned>(kH) + 255u) / 256u);
            EXPECT_EQ(shape.download(s.stream), (std::vector<unsigned>{
                std::min(resident, std::max({1u, tiles, published})), 1, 1, 256, 1, 1}));
            for (auto *ticket : {completion.host, payload.host}) storeProtocolWord(ticket->consumed_sequence, epoch);
        }
    }
}

/**
 * @brief Replay the second GPU's hand-over of one prefill layer.
 * @param M Row capacity of the bucket.
 *
 * The control must wait until the root has consumed the prior epoch. Batches without GPU-owned slots submit
 * no payload, yet still release, or the root would wait forever. An aborted lane publishes nothing, carries
 * the abort epoch on both ends, and the same capture works again after the lane was reset.
 */
static void replayCountedCohortPeerEpoch(int M)
{
    SCOPED_TRACE("capacity=" + std::to_string(M));
    const int ordinal = selectVisibleCUDA0();
    ScopedCUDAStream s;
    constexpr int kTopK = 6;
    constexpr std::size_t width = 67;
    const auto slots = static_cast<std::uint32_t>(M * kTopK);
    DeviceArray<float> dSource(slots * width), dMapped(slots * width);
    DeviceArray<std::int32_t> dOwners(slots), dLive(1);
    DeviceArray<std::uint64_t> dTags(slots);
    MappedRecord<MoENodeLocalRouteLaneControl> lane;
    lane.host->producer_participant = 1;
    lane.host->root_participant = 0;
    lane.host->route_capacity = slots;
    lane.host->d_model = width;
    std::vector<float> source(slots * width);
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = 0.125f * static_cast<float>(1u + i % 13u);
    dSource.upload(source, s.stream);
    const MoENodeLocalRoutePublishLaunch publish{
        .lane = {.control = lane.device, .slot_epochs = dTags.ptr, .route_payload = dMapped.ptr,
            .mapped_route_payload = dMapped.ptr, .producer_participant = 1, .route_capacity = slots, .d_model = width},
        .canonical_route_contributions = dSource.ptr,
        .domain_assignment = {.participant_ids = dOwners.ptr, .capacity = slots}, .live_route_slots = slots,
        .ownership = MoENodeLocalRouteOwnership::ContinuationCohort, .counted_rows = dLive.ptr, .counted_top_k = kTopK};
    CUDAGraphCapture capture(s.stream, ordinal);
    ASSERT_TRUE(capture.beginCapture());
    ASSERT_TRUE(cudaMoEOverlayPublishNodeLocalCanonicalRoutes(&publish, ordinal, s.stream));
    ASSERT_TRUE(capture.endCapture());
    EXPECT_EQ(countHandoverKernels(capture.graph()), 2u) << "second GPU's hand-over of one prefill layer";
    ASSERT_TRUE(capture.instantiate());

    enum class Owner { Gpu, Mixed, Last, Cpu };
    struct Step { const char *label; int live; Owner owner; bool aborted; };
    std::uint64_t released = 0;
    for (const auto &step : {Step{"full", M, Owner::Gpu, false}, Step{"one row", 1, Owner::Mixed, false},
            Step{"empty", 0, Owner::Gpu, false}, Step{"CPU only", M, Owner::Cpu, false}, Step{"skewed", M, Owner::Last, false},
            Step{"partial", std::min(M, 7), Owner::Mixed, false}, Step{"aborted", M, Owner::Gpu, true}, Step{"after reset", M, Owner::Mixed, false}})
    {
        SCOPED_TRACE(step.label);
        const int active = step.live * kTopK;
        const std::vector<float> dirty(slots * width, -142.f);
        const std::vector<std::uint64_t> staleTags(slots, 0);
        std::vector<std::int32_t> owners(slots, 1); // Stale owners beyond the live prefix must send nothing.
        auto wire = dirty;
        auto tags = staleTags;
        for (int slot = 0; slot < active; ++slot)
        {
            const bool gpu = step.owner == Owner::Gpu || (step.owner == Owner::Mixed && slot % 3 != 2) ||
                (step.owner == Owner::Last && slot + 1 == active);
            owners[slot] = gpu ? slot & 1 : -1;
            if (!gpu || step.aborted) continue;
            tags[slot] = released + 1;
            std::copy_n(source.begin() + slot * width, width, wire.begin() + slot * width);
        }
        dOwners.upload(owners, s.stream);
        dMapped.upload(dirty, s.stream);
        dTags.upload(staleTags, s.stream);
        dLive.uploadOne(step.live, s.stream);
        requireCUDA(cudaStreamSynchronize(s.stream), "inputs of one peer publication");
        lane.host->state = static_cast<std::uint32_t>(
            step.aborted ? MoENodeLocalRouteExchangeState::Aborted : MoENodeLocalRouteExchangeState::Ready);
        lane.host->code = static_cast<std::uint32_t>(
            step.aborted ? MoENodeLocalRouteExchangeCode::PeerAborted : MoENodeLocalRouteExchangeCode::Success);
        storeProtocolWord(lane.host->produced_epoch, released);
        // The root still reads the prior epoch: nothing may be overwritten before it lets go.
        const bool waits = released && !step.aborted;
        storeProtocolWord(lane.host->consumed_epoch, waits ? released - 1 : released);

        ASSERT_TRUE(capture.launch());
        if (waits)
        {
            EXPECT_EQ(cudaStreamQuery(s.stream), cudaErrorNotReady) << "the prior epoch is still in use";
            EXPECT_EQ(loadProtocolWord(lane.host->produced_epoch), released);
            storeProtocolWord(lane.host->consumed_epoch, released);
        }
        requireCUDA(cudaStreamSynchronize(s.stream), "peer publication");
        if (step.aborted)
        {
            EXPECT_EQ(loadProtocolWord(lane.host->produced_epoch), kMoENodeLocalRouteExchangeAbortEpoch);
            EXPECT_EQ(loadProtocolWord(lane.host->consumed_epoch), kMoENodeLocalRouteExchangeAbortEpoch);
        }
        else
            EXPECT_EQ(loadProtocolWord(lane.host->produced_epoch), ++released);
        EXPECT_EQ(dTags.download(s.stream), tags);
        const auto actual = dMapped.download(s.stream);
        ASSERT_EQ(std::memcmp(wire.data(), actual.data(), wire.size() * sizeof(float)), 0);
    }
}

/** @test The second GPU's hand-over is one control and one work node, and owes one epoch in every layer. */
TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, CountedCohortPeerEpochReplay)
{
    for (const int capacity : {1, 65}) ASSERT_NO_FATAL_FAILURE(replayCountedCohortPeerEpoch(capacity));
}

/**
 * @test One outbound launch hands the CPUs exactly the bytes of the separate publishers.
 *
 * Two remote lanes share one activation matrix; a third CPU participant is colocated. The reference is the
 * production metadata and union kernel pair, run on a second set of packets, grants and controls. In a one-row
 * bucket each lane has its own compact row, and the reference is the fused one-row publisher. The ticket
 * is checked against the router tables: routes of all live rows, hidden rows only where a route leaves the
 * GPUs. Bytes outside that set keep a poison value, so neither capacity nor unneeded rows cross the bus.
 * A malformed route aborts the lanes but still releases every consumer.
 */
TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, PrefillCpuHandoverMatchesSeparatePublishers)
{
    namespace handover = llaminar2::cuda_moe_packet;
    const int ordinal = selectVisibleCUDA0();
    ScopedCUDAStream s;
    constexpr int kTopK = 6, kExperts = 16, kLanes = 2, kLocalCpu = 1;
    constexpr std::uint32_t kStage = 1; // Behind admission: the grant below is already active.
    constexpr float kPoison = -142.f;
    enum class Routes { Mixed, GpuOnly, LocalOnly, RemoteOnly, LastRemote, Malformed };
    struct Step { const char *label; int live; Routes routes; bool fixed = false; }; // Fixed: decode rows without a count, launched at their exact size.

    for (const auto [M, kH] : {std::pair{1, 4096}, std::pair{1, 67}, std::pair{2, 4096}, std::pair{65, 67}, std::pair{513, 512}})
    {
        SCOPED_TRACE("rows=" + std::to_string(M) + " width=" + std::to_string(kH));
        const std::size_t slots = std::size_t(M) * kTopK, width = kH, cells = std::size_t(M) * width;
        const bool oneRow = M == 1;
        std::vector<float> hidden(cells);
        for (std::size_t i = 0; i < cells; ++i) hidden[i] = 0.03125f * static_cast<float>(1u + i % 251u);
        DeviceArray<float> dHidden(cells), dExperts(slots), dWeights(slots);
        DeviceArray<std::int32_t> dLive(1), dOwners(slots), dPlacement(kExperts);
        DeviceArray<std::uint32_t> dBankEpoch(1);
        DeviceArray<DeviceMoEOverlayEpochTicket> dTicket(1);
        DeviceArray<DeviceMoEOverlayEpochStatus> dStatus(1);
        // Experts 0..3 live on the GPUs, 4..7 on the colocated CPU, the rest on the two remote participants.
        std::vector<std::int32_t> placement(kExperts, 0);
        for (int e = 4; e < kExperts; ++e) placement[e] = e < 8 ? kLocalCpu : 2 + (e & 1);
        dHidden.upload(hidden, s.stream);
        dPlacement.upload(placement, s.stream);
        dBankEpoch.uploadOne(41u, s.stream);
        const DeviceMoEOverlayEpochTicket ticket{.epoch = 41u, .selector = deviceMoEOverlayEpochSelector(3u, 1u)};
        dTicket.uploadOne(ticket, s.stream);
        dStatus.zero(s.stream);
        const MoEOverlayRoutePlacementDeviceBinding binding{.banks = {{dPlacement.ptr, dBankEpoch.ptr}, {dPlacement.ptr, dBankEpoch.ptr}},
            .ticket = dTicket.ptr, .status = dStatus.ptr, .expert_count = kExperts};

        struct Packets
        {
            DeviceArray<MoEOverlayActivationEpochControl> controls{kLanes};
            DeviceArray<MoEOverlayActivationDeviceEpochGrant> grants{kLanes};
            DeviceArray<std::int32_t> rowIds, offsets, experts, original, compact;
            DeviceArray<float> weights, hidden;
            DeviceArray<std::uint64_t> signals{kLanes};
            Packets(std::size_t rows, std::size_t slots, std::size_t cells)
                : rowIds(kLanes * rows), offsets(kLanes * (rows + 1)), experts(kLanes * slots), original(kLanes * slots),
                  compact(kLanes * slots), weights(kLanes * slots), hidden(cells) {}
        };
        const std::size_t packetCells = oneRow ? kLanes * cells : cells;
        Packets reference(M, slots, packetCells), fused(M, slots, packetCells);
        const auto lanesOf = [&](Packets &p) {
            std::vector<handover::PrefillCpuHandoverLane> lanes(kLanes);
            for (int lane = 0; lane < kLanes; ++lane)
            {
                lanes[lane].pack = {.hidden_rows_fp32 = dHidden.ptr, .route_expert_ids_fp32 = dExperts.ptr,
                    .route_weights = dWeights.ptr, .placement = binding, .active_row_count_device = dLive.ptr,
                    .packet = {.row_ids = p.rowIds.ptr + lane * M, .entry_offsets = p.offsets.ptr + lane * (M + 1),
                        .expert_ids = p.experts.ptr + lane * slots, .route_weights = p.weights.ptr + lane * slots,
                        .original_route_slots = p.original.ptr + lane * slots, .compact_route_slots = p.compact.ptr + lane * slots,
                        .hidden_rows_fp32 = p.hidden.ptr + (oneRow ? lane * cells : 0u), .row_capacity = std::size_t(M), .entry_capacity = slots,
                        .d_model = kH, .top_k = kTopK},
                    .hidden_payload_layout = oneRow ? MoEOverlayActivationHiddenPayloadLayout::CompactRows
                                                    : MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
                    .control = p.controls.ptr + lane, .grant = p.grants.ptr + lane, .target_participant_id = 2 + lane,
                    .physical_rows = M, .stage_ordinal = kStage, .model_layer_index = 7};
                if (!lane && !oneRow)
                {
                    lanes[lane].pack.shared_row_controls = p.controls.ptr;
                    lanes[lane].pack.shared_row_target_count = kLanes;
                    lanes[lane].pack.shared_row_writer = true;
                }
                lanes[lane].publication = {.signal = p.signals.ptr + lane, .value = 9u + lane};
            }
            return lanes;
        };
        const auto referenceLanes = lanesOf(reference), fusedLanes = lanesOf(fused);
        DeviceArray<handover::PrefillCpuHandoverLane> dLanes(kLanes);
        dLanes.upload(fusedLanes, s.stream);
        DeviceArray<std::int32_t> ticketRows(1);
        DeviceArray<std::uint64_t> ticketEpoch(1), ticketSignal(1);
        DeviceArray<float> ticketExperts(slots), ticketWeights(slots), ticketHidden(cells);
        const handover::PrefillCpuHandoverArguments arguments{.lanes = dLanes.ptr, .laneCount = kLanes,
            .ticket = {.liveRows = ticketRows.ptr, .placementEpoch = ticketEpoch.ptr, .requestEpoch = &dTicket.ptr->epoch,
                .experts = ticketExperts.ptr, .weights = ticketWeights.ptr, .hidden = ticketHidden.ptr,
                .publication = {.signal = ticketSignal.ptr, .value = 1u}},
            .hidden = dHidden.ptr, .experts = dExperts.ptr, .weights = dWeights.ptr, .participants = dOwners.ptr,
            .liveRows = dLive.ptr, .capacity = M, .topK = kTopK, .width = kH};
        auto refused = fusedLanes;
        refused[1].pack.active_row_count_device = nullptr;
        EXPECT_THROW((void)handover::preparePrefillCpuHandover(ordinal, arguments, refused), std::invalid_argument);
        if (oneRow)
        {
            refused = fusedLanes;
            refused[1].pack.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::ExactQ8DecodeDispatch;
            EXPECT_THROW((void)handover::preparePrefillCpuHandover(ordinal, arguments, refused), std::invalid_argument)
                << "these lanes read one shared row that a compact lane does not write";
        }
        const auto program = handover::preparePrefillCpuHandover(ordinal, arguments, fusedLanes);
        ASSERT_GT(program.arguments.resident, 0u);
        // The same operands without a count. Every row is live then, and such a program must not run in place of a counted one.
        auto fixedLanes = fusedLanes;
        for (auto &lane : fixedLanes) lane.pack.active_row_count_device = nullptr;
        DeviceArray<handover::PrefillCpuHandoverLane> dFixedLanes(kLanes);
        dFixedLanes.upload(fixedLanes, s.stream);
        auto fixedArguments = arguments;
        fixedArguments.lanes = dFixedLanes.ptr;
        fixedArguments.liveRows = nullptr;
        const auto fixedProgram = handover::preparePrefillCpuHandover(ordinal, fixedArguments, fixedLanes);
        EXPECT_THROW((void)handover::preparePrefillCpuHandover(ordinal, fixedArguments, fusedLanes), std::invalid_argument);
        EXPECT_THROW(handover::recordPrefillCpuHandover(program, s.stream), std::invalid_argument);

        for (const auto &step : {Step{"full", M, Routes::Mixed}, Step{"one row", 1, Routes::Mixed}, Step{"empty", 0, Routes::Mixed},
                Step{"partial", std::min(M, 17), Routes::Mixed}, Step{"no CPU route", M, Routes::GpuOnly},
                Step{"local only", M, Routes::LocalOnly}, Step{"remote only", M, Routes::RemoteOnly}, Step{"skewed", M, Routes::LastRemote},
                Step{"malformed", M, Routes::Malformed}, Step{"after abort", M, Routes::Mixed},
                Step{"fixed", M, Routes::Mixed, true}, Step{"fixed without a CPU route", M, Routes::GpuOnly, true},
                Step{"fixed skewed", M, Routes::LastRemote, true}, Step{"fixed malformed", M, Routes::Malformed, true}})
        {
            SCOPED_TRACE(step.label);
            const int active = step.live * kTopK;
            std::vector<float> experts(slots, 9.f), weights(slots, 0.5f); // Stale routes behind the live prefix.
            std::vector<std::int32_t> owners(slots, -1);
            for (int slot = 0; slot < active; ++slot)
            {
                const int row = slot / kTopK;
                int expert = 0;
                switch (step.routes)
                {
                case Routes::Malformed:
                case Routes::Mixed: expert = row % 4 == 3 ? slot % 4 : (slot * 7 + row) % kExperts; break; // Every fourth row stays on the GPUs.
                case Routes::GpuOnly: expert = slot % 4; break;
                case Routes::LocalOnly: expert = 4 + slot % 4; break;
                case Routes::RemoteOnly: expert = 8 + slot % 8; break;
                case Routes::LastRemote: expert = slot + 1 == active ? 8 : slot % 4; break;
                }
                experts[slot] = static_cast<float>(expert);
                weights[slot] = 0.0625f * static_cast<float>(1 + slot % 9);
                owners[slot] = expert < 4 ? slot & 1 : -1;
            }
            if (step.routes == Routes::Malformed) experts[active - 1] = static_cast<float>(kExperts); // No such expert.
            dExperts.upload(experts, s.stream);
            dWeights.upload(weights, s.stream);
            dOwners.upload(owners, s.stream);
            dLive.uploadOne(step.live, s.stream);

            std::vector<MoEOverlayActivationEpochControl> controls(kLanes);
            std::vector<MoEOverlayActivationDeviceEpochGrant> grants(kLanes);
            for (int lane = 0; lane < kLanes; ++lane)
            {
                controls[lane].channel.return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
                controls[lane].channel.cohort_target = -1;
                controls[lane].channel.target_participant_id = 2 + lane;
                auto &g = grants[lane];
                g.digest = {11u + lane, 13u + lane};
                g.generation = 1u;
                g.placement_epoch = 41u;
                g.stage_count = 3u;
                g.physical_rows = M;
                g.last_published_stage = static_cast<std::int32_t>(kStage) - 1;
                g.last_consumed_stage = -1;
                g.endpoint = static_cast<std::uint32_t>(MoEOverlayActivationEndpoint::Continuation);
                g.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active);
                g.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                g.graph_role = MoEOverlayInferenceGraphRole::MainPrefill;
                g.channel_cohort_target = -1;
                g.channel_return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
            }
            for (auto *p : {&reference, &fused})
            {
                p->controls.upload(controls, s.stream);
                p->grants.upload(grants, s.stream);
                for (auto *ids : {&p->rowIds, &p->offsets, &p->experts, &p->original, &p->compact})
                    ids->upload(std::vector<std::int32_t>(ids->count, -7), s.stream);
                p->weights.upload(std::vector<float>(p->weights.count, kPoison), s.stream);
                p->hidden.upload(std::vector<float>(packetCells, kPoison), s.stream);
                p->signals.zero(s.stream);
            }
            for (auto *values : {&ticketExperts, &ticketWeights, &ticketHidden})
                values->upload(std::vector<float>(values->count, kPoison), s.stream);
            ticketRows.uploadOne(-7, s.stream);
            ticketEpoch.zero(s.stream);
            ticketSignal.zero(s.stream);

            for (const auto &lane : referenceLanes)
            {
                const MoEOverlayActivationSingleRowDispatchPackLaunch single{.packet = lane.pack, .publication = lane.publication};
                ASSERT_TRUE(oneRow ? cudaMoEOverlayActivationPackSingleRowDispatch(&single, ordinal, s.stream)
                                   : cudaMoEOverlayActivationPackDispatch(&lane.pack, ordinal, s.stream));
            }
            auto sealed = program.arguments;
            void *kernelArguments[]{&sealed};
            if (step.fixed) handover::recordPrefillCpuHandover(fixedProgram, s.stream);
            else requireCUDA(cudaLaunchCooperativeKernel(program.function,
                dim3(handover::prefillCpuHandoverBlocks(static_cast<unsigned>(step.live), sealed.resident)), dim3(program.threads),
                kernelArguments, 0, s.stream), "prefill CPU hand-over");
            requireCUDA(cudaStreamSynchronize(s.stream), "prefill CPU hand-over completion");

            EXPECT_EQ(fused.rowIds.download(s.stream), reference.rowIds.download(s.stream));
            auto wantOffsets = reference.offsets.download(s.stream);
            // The metadata scan clears the first offset before it finds the bad route. Nobody reads an aborted packet.
            if (oneRow && step.routes == Routes::Malformed)
                for (int lane = 0; lane < kLanes; ++lane) wantOffsets[lane * (M + 1)] = 0;
            EXPECT_EQ(fused.offsets.download(s.stream), wantOffsets);
            EXPECT_EQ(fused.experts.download(s.stream), reference.experts.download(s.stream));
            EXPECT_EQ(fused.original.download(s.stream), reference.original.download(s.stream));
            EXPECT_EQ(fused.compact.download(s.stream), reference.compact.download(s.stream));
            EXPECT_EQ(fused.weights.download(s.stream), reference.weights.download(s.stream));
            EXPECT_EQ(fused.hidden.download(s.stream), reference.hidden.download(s.stream));
            const auto sameBytes = [](const auto &x, const auto &y) { return std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0; };
            const auto state = fused.grants.download(s.stream);
            EXPECT_TRUE(sameBytes(state, reference.grants.download(s.stream))) << "grant";
            EXPECT_TRUE(sameBytes(fused.controls.download(s.stream), reference.controls.download(s.stream))) << "descriptor or status";
            EXPECT_EQ(state[0].state, static_cast<std::uint32_t>(step.routes == Routes::Malformed
                ? MoEOverlayActivationEndpointState::Aborted : MoEOverlayActivationEndpointState::Active));
            EXPECT_EQ(fused.signals.download(s.stream), (std::vector<std::uint64_t>{9u, 10u})) << "every lane must be released";

            auto wantExperts = std::vector<float>(slots, kPoison), wantWeights = wantExperts;
            std::vector<float> wantHidden(cells, kPoison);
            std::copy_n(experts.begin(), active, wantExperts.begin());
            std::copy_n(weights.begin(), active, wantWeights.begin());
            for (int row = 0; row < step.live; ++row)
                if (std::any_of(owners.begin() + row * kTopK, owners.begin() + (row + 1) * kTopK, [](int owner) { return owner < 0; }))
                    std::copy_n(hidden.begin() + row * width, width, wantHidden.begin() + row * width);
            EXPECT_EQ(ticketRows.downloadOne(s.stream), step.live);
            EXPECT_EQ(ticketEpoch.downloadOne(s.stream), 41u);
            EXPECT_EQ(ticketSignal.downloadOne(s.stream), 1u);
            EXPECT_EQ(ticketExperts.download(s.stream), wantExperts);
            EXPECT_EQ(ticketWeights.download(s.stream), wantWeights);
            EXPECT_EQ(ticketHidden.download(s.stream), wantHidden);
        }
    }
}
#endif
