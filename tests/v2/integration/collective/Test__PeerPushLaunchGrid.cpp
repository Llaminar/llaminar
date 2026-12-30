/**
 * @file Test__PeerPushLaunchGrid.cpp
 * @brief Captured launch size and values of the FP32 sum that travels as FP16 between two CUDA cards.
 *
 * The bulk path packs 2,048 values into a block, the packet path 1,024 and does not loop. With a live count the kernel
 * chooses its path on the device, so the captured grid must cover both: five rows of 4,096 values need 10 bulk blocks,
 * but three live rows of them need 12 packet blocks. A grid of 10 would lose the end of the third row without an error.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "backends/BackendManager.h"
#include "collective/LocalTPContext.h"
#include "collective/PeerPushReduction.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "utils/MPIContext.h"

using namespace llaminar2;

namespace
{
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
constexpr int kCards = 2;
constexpr float kUntouched = -5.0f;

/** @brief One captured sum on both cards. */
class CapturedSum
{
public:
    CapturedSum(ILocalTPContext &tp, std::size_t rows, std::size_t columns, bool counted) : rows_(rows), columns_(columns), counted_(counted)
    {
        for (int rank = 0; rank < kCards; ++rank)
        {
            auto &c = cards_[rank];
            check(cudaSetDevice(rank));
            PeerPushBinding binding;
            if (!tp.exportPeerPushBinding(rank, binding)) throw std::runtime_error("no direct access between the cards");
            check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
            check(cudaMalloc(&c.input, values() * sizeof(float)));
            check(cudaMalloc(&c.output, values() * sizeof(float)));
            check(cudaMalloc(&c.live, sizeof(std::int32_t)));
            check(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal));
            bool launched;
            {
                GraphCaptureGuard scope;
                launched = launchCUDAPeerPushFP32ViaFP16(binding, c.input, c.output, counted ? c.live : nullptr, rows, columns, nullptr, nullptr, c.stream);
            }
            check(cudaStreamEndCapture(c.stream, &c.graph));
            if (!launched) throw std::runtime_error("the sum was refused");
            check(cudaGraphInstantiate(&c.executable, c.graph, 0));
        }
    }
    ~CapturedSum()
    {
        for (int rank = 0; rank < kCards; ++rank)
        {
            auto &c = cards_[rank];
            cudaSetDevice(rank);
            if (c.executable) cudaGraphExecDestroy(c.executable);
            if (c.graph) cudaGraphDestroy(c.graph);
            cudaFree(c.input); cudaFree(c.output); cudaFree(c.live);
            if (c.stream) cudaStreamDestroy(c.stream);
        }
    }
    CapturedSum(const CapturedSum &) = delete;
    CapturedSum &operator=(const CapturedSum &) = delete;

    /** @return Blocks of the only kernel in the captured graph. */
    std::size_t blocks(int rank) const
    {
        std::size_t count = 0;
        check(cudaGraphGetNodes(cards_[rank].graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        check(cudaGraphGetNodes(cards_[rank].graph, nodes.data(), &count));
        std::optional<std::size_t> found;
        for (const auto node : nodes)
        {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeKernel) continue;
            if (found) throw std::runtime_error("the sum has more than one kernel");
            cudaKernelNodeParams params{};
            check(cudaGraphKernelNodeGetParams(node, &params));
            found = std::size_t(params.gridDim.x) * params.gridDim.y * params.gridDim.z;
        }
        return found.value();
    }
    /** @brief Replay with @p live rows. @return Values that differ from the exact result, over the whole capacity of both cards. */
    std::size_t wrong(int live, int replay)
    {
        for (int rank = 0; rank < kCards; ++rank)
        {
            auto &c = cards_[rank];
            check(cudaSetDevice(rank));
            std::vector<float> input(values()), output(values(), kUntouched);
            for (std::size_t i = 0; i < input.size(); ++i) input[i] = value(i, replay, rank);
            check(cudaMemcpy(c.input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(c.output, output.data(), output.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(c.live, &live, sizeof(live), cudaMemcpyHostToDevice));
        }
        for (int rank = 0; rank < kCards; ++rank)
        {
            check(cudaSetDevice(rank));
            check(cudaGraphLaunch(cards_[rank].executable, cards_[rank].stream));
        }
        std::size_t differ = 0;
        const std::size_t summed = (counted_ ? static_cast<std::size_t>(live) : rows_) * columns_;
        for (int rank = 0; rank < kCards; ++rank)
        {
            check(cudaSetDevice(rank));
            check(cudaStreamSynchronize(cards_[rank].stream));
            std::vector<float> output(values());
            check(cudaMemcpy(output.data(), cards_[rank].output, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < output.size(); ++i)
                differ += output[i] != (i < summed ? value(i, replay, 0) + value(i, replay, 1) : kUntouched);
        }
        return differ;
    }

private:
    /** Integers that FP16 holds exactly, their sum too. */
    static float value(std::size_t i, int replay, int rank) { return static_cast<float>((rank + 1) * static_cast<int>((i * 31u + static_cast<unsigned>(replay) * 7u) % 199u + 1u)); }
    std::size_t values() const { return rows_ * columns_; }
    struct Card
    {
        cudaStream_t stream = nullptr;
        float *input = nullptr, *output = nullptr;
        std::int32_t *live = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
    };
    std::array<Card, kCards> cards_{};
    std::size_t rows_, columns_;
    bool counted_;
};
} // namespace

TEST(Test__PeerPushLaunchGrid, CUDA2)
{
    auto *backend = getBackendFor(DeviceId::cuda(0));
    ASSERT_NE(backend, nullptr);
    if (backend->deviceCount() < kCards) GTEST_SKIP() << "Requires two native GPUs";
    if (const auto mpi = MPIContextFactory::global()) (void)mpi->clusterInventory();
    auto tp = createLocalTPContext({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)}, {}, CollectiveBackendType::NCCL, RankOrderedQuotePolicy::MeasuredDomain);
    ASSERT_NE(tp, nullptr);
    const auto bom = CollectiveMemoryEstimator::localTP(1, 262144, CollectiveBackendType::NCCL);
    PhysicalMemoryPlanBuilder plan;
    std::size_t host = 0;
    for (int rank = 0; rank < kCards; ++rank)
    {
        std::size_t bytes = bom.perDeviceBytes() + CollectiveMemoryEstimator::nativePipelineBoundaryBytes(CollectiveBackendType::NCCL);
        for (const auto &item : tp->rankOrderedResources())
            if (item.device == DeviceId::cuda(rank)) { bytes += item.device_bytes; host += item.hostBytes(); }
        plan.add({0, DeviceId::cuda(rank), bytes, bytes}, PhysicalMemoryOwner::LocalCollective, bytes);
    }
    if (host) plan.add({0, DeviceId::cpu(), host, host}, PhysicalMemoryOwner::LocalCollective, host);
    const auto authority = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    ASSERT_TRUE(tp->reserveCollectiveResources(bom.backend_payload_capacity_bytes, bom.fp16_scratch_elements, authority));
    PeerPushBinding probe;
    if (!tp->exportPeerPushBinding(0, probe)) GTEST_SKIP() << "Direct P2P PeerPush not ready on this topology";
    ASSERT_GE(probe.layout.blocks, 256u) << "the expected grids below are not capped";

    struct Case { std::size_t rows, columns, exact, counted; }; // Blocks without and with a live count.
    for (const auto &c : {Case{1, 4096, 4, 4}, {8, 512, 4, 4}, {5, 700, 4, 4}, {5, 4096, 10, 16}, {8, 4096, 16, 16}, {32, 4096, 64, 64}, {16383, 1, 16, 16}, {16400, 1, 9, 16}})
        for (const bool counted : {false, true})
        {
            SCOPED_TRACE(std::to_string(c.rows) + " x " + std::to_string(c.columns) + (counted ? " with a live count" : ""));
            CapturedSum sum(*tp, c.rows, c.columns, counted);
            for (int rank = 0; rank < kCards; ++rank) EXPECT_EQ(sum.blocks(rank), counted ? c.counted : c.exact);
            const int all = static_cast<int>(c.rows);
            std::vector<int> live{all};
            if (counted)
                for (const int rows : {1, 0, all / 2, 3, 2, all - 1, 16383, 16384, 16385, all})
                    if (rows >= 0 && rows <= all) live.push_back(rows);
            int replay = 0;
            for (const int rows : live) EXPECT_EQ(sum.wrong(rows, ++replay), 0u) << rows << " live rows";
            EXPECT_EQ(sum.wrong(all, ++replay), 0u) << "replayed with all rows";
        }
}
