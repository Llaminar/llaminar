/**
 * @file DeepSeekV41GridStage.h
 * @brief One DeepSeek-V4.1 GPU grid as one graph stage: the attention half, the FFN half, or the head read.
 *
 * The stage declares the arena regions and weights of its grid once. Device addresses are read when the executor prepares the
 * launch, outside graph capture; execute() then submits exactly one cooperative grid. A pre grid writes the streams of the previous
 * layer's FFN first, so no other launch lies between two grids of a card. The grids of a prompt chunk get their sizes from one control
 * launch in front of the first of them.
 */
#pragma once

#include "DeepSeekV41StageOperands.h"
#include "../../../moe/ICUDANativeArrivalCaptureStage.h"
#include "../MoEOverlayActivationPacketStages.h"
#include "../MoEOverlayTicketConsumeStage.h"
#include "../MoEOverlayTicketPublishStage.h"
#include "../../../../kernels/deepseek41/DeepSeekV41Grids.h"
#include "../../../../models/deepseek41/DeepSeekV41BufferLayout.h"
#include "../../../../models/deepseek41/DeepSeekV41Config.h"
#include "../../../../models/deepseek41/DeepSeekV41Weights.h"

#include <deque>
#include <functional>
#include <variant>

namespace llaminar2
{
class CapturedDeviceStorageLease;
class ILocalTPContext;
class IMoERuntimeTable;

/** @brief What the stages of one prompt chunk graph share: the device words that describe the chunk, and the sizes of their launches. */
class DeepSeekV41ChunkGraph
{
public:
    /** @brief Device addresses that are stable for the life of the graph. */
    struct Binding
    {
        int capacity = 0;                              ///< Rows of the graph.
        const std::int32_t *tokens = nullptr, *positions = nullptr; ///< Of the chunk.
        const std::int32_t *rows = nullptr;            ///< Its live rows; null when always @c capacity.
        const std::int32_t *requestTokens = nullptr, *requestPosition = nullptr, *requestRows = nullptr; ///< Submitted prompt; null when the chunk is the whole of it.
        int nextCapacity = 0;                          ///< Most rows of the chunk behind this one.
        bool everyRow = false;                         ///< Every layer computes every row, for the logits of every position.
    };
    explicit DeepSeekV41ChunkGraph(const Binding &binding) : binding_(binding) {}
    const Binding &binding() const noexcept { return binding_; }
    /** @brief Take the next place among the sized launches; stages are made in the order in which they run. */
    int reserve() noexcept { return launches_++; }
    /** @brief The sizes of the launches, made at the first use outside capture. @param words Device address of BufferId::DSV41_CHUNK_WORDS. */
    deepseek41::IChunkSizing &sizing(DeviceId device, std::int32_t *words);

private:
    Binding binding_;
    int launches_ = 0;
    std::shared_ptr<deepseek41::IChunkSizing> sizing_;
};

/** @brief Common sealing of the GPU stages: regions and weights become device addresses once, outside capture. */
class DeepSeekV41DeviceStage : public DeepSeekV41Stage, public ICUDANativeArrivalCaptureStage
{
public:
    bool supportsBackend(ComputeBackendType backend) const override;
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return {}; }
    bool isGraphCapturable() const override { return sealed_; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    bool prepareGraphLaunch(IDeviceContext *context, void *stream) override;
    bool execute(IDeviceContext *context) override;
    void invalidateKernelDynamicState() override;
    /** @return One launch whose size the card sets, in a chunk graph; none in decode. */
    std::size_t cudaLiveArrivalSites() const noexcept override { return sized_ && device().is_cuda() ? 1u : 0u; }
    void resetSessionStatePreservingCapturedReplay() override {}
    void resetSessionStatePreservingLazyInitialization() override {}
    /** @brief State banks may stay zero before their first completed group. */
    bool allowsZeroOutput() const override { return true; }

protected:
    DeepSeekV41DeviceStage(DeviceId device, BufferArena &arena, PreparedWeightStore *store) : DeepSeekV41Stage(device, arena, store, Participant::GPU) {}

    /** @brief Fill @p slot with the address of a region of an FP32 or INT32 root when the launch is prepared. */
    template <class T>
    void bind(T *&slot, BufferId root, TensorType type, std::size_t rows, std::size_t columns, Access access, const char *name, std::size_t offset = 0)
    {
        auto &tensor = declare(root, type, rows, columns, access, name, offset);
        seal_.push_back([&slot, &tensor, offset] { slot = reinterpret_cast<T *>(static_cast<std::byte *>(deviceAddress(tensor)) + offset * 4); });
    }
    /** @brief Bind an FP32 weight of exactly @p elements values. */
    void bindGain(const float *&slot, const TensorBase *weight, std::size_t elements, const std::string &name);
    /** @brief Where a matrix lies: in its prepared engine, or as the published tensor (output_a and the router have no engine on a card). */
    enum class MatrixSource : std::uint8_t { Engine, Tensor };
    void bindMatrix(deepseek41::GridMatrix &slot, const DeepSeekV41PreparedMatrix &matrix, int outputs, int inputs, const std::string &name,
                    MatrixSource source = MatrixSource::Engine);
    /** @brief Bind the prepared FP32 rows of a mixer. */
    void bindMixerMatrix(const float *&slot, const DeepSeekV41PreparedMatrix &matrix, int inputs, const std::string &name);
    /** @brief Join @p chunk: its words enter the capture identity and the card sizes this launch. @return the launch's role. */
    int join(DeepSeekV41ChunkGraph &chunk);
    /** @brief Address of a value that another owner keeps for the life of the graph. */
    void borrow(const void *address, const char *name);
    /** @brief Build the launch from the sealed addresses. */
    virtual void prepareLaunch() = 0;
    virtual void record(void *stream) = 0;
    virtual void dropLaunch() = 0;

private:
    static void *deviceAddress(const TensorBase &tensor);
    const char *keep(const std::string &name) { return names_.emplace_back(name).c_str(); }

    std::vector<std::function<void()>> seal_;
    std::vector<std::pair<const TensorBase *, std::shared_ptr<const CapturedDeviceStorageLease>>> leases_;
    std::deque<std::string> names_;
    bool sealed_ = false, sized_ = false;
};

/** @brief One cooperative grid for a decode step, or for a chunk of prompt rows. */
class DeepSeekV41GridStage final : public DeepSeekV41DeviceStage
{
public:
    /** @brief The attention half of a layer; its kind follows from DeepSeekV41LayerPolicy. */
    struct PreAttention
    {
        int layer = 0;
        const TensorBase *norm = nullptr;
        DeepSeekV41LayerWeights<DeepSeekV41PreparedMatrix> weights;
    };
    /** @brief Declarations of the ExpertOverlay tickets between this card and the CPU of its rank; the grid carries both ends. */
    struct HostedTickets
    {
        MoEOverlayTicketPublishStage::Params dispatch;
        MoEOverlayTicketConsumeStage::Params returned;
    };
    /** @brief One stage of the activation lane to the CPU of another rank; the grid carries both ends. */
    struct ExpertLane
    {
        MoEOverlayMappedActivationDeviceLane lane;
        MoEOverlayRoutePlacementDeviceBinding placement;
        std::uint32_t stage = 0;
    };
    /** @brief The FFN half of a layer. */
    struct PostAttention
    {
        int layer = 0;
        const TensorBase *norm = nullptr;
        DeepSeekV41MixerWeights<DeepSeekV41PreparedMatrix> mixer;
        DeepSeekV41PreparedMatrix router, sharedGate, sharedUp, sharedDown;
        const TensorBase *routerBias = nullptr;
        DeviceMoELayerRuntime *runtime = nullptr; ///< Placement table of the layer; it names the matrices on this card.
        IMoERuntimeTable *countedRoutes = nullptr; ///< Owner of this table when the grid counts its routes there, else null.
        std::optional<HostedTickets> hosted;      ///< Set when a CPU of this rank holds experts of the layer.
        std::vector<ExpertLane> lanes;            ///< One for every other rank whose CPU holds experts.
    };
    /** @brief Write the last FFN and read the vocabulary head's input into NORMALIZED. */
    struct ReadHead
    {
        const TensorBase *norm = nullptr;
    };
    using Operation = std::variant<PreAttention, PostAttention, ReadHead>;
    struct Params
    {
        DeviceId device;
        BufferArena *arena = nullptr;
        PreparedWeightStore *store = nullptr;
        std::shared_ptr<const DeepSeekV41Config> model;
        int contextTokens = 0;
        std::optional<DeepSeekV41DenseShare> share; ///< Dense layers that this card computes; empty for all of them.
        ILocalTPContext *cards = nullptr;        ///< Communicator of the cards that share the dense layers; null for one card.
        int card = 0;                            ///< Place of this card in it.
        const std::int32_t *positions = nullptr; ///< Device address of the first live position, stable for the life of the graph.
        std::shared_ptr<DeepSeekV41ChunkGraph> chunk; ///< The chunk graph of this stage; null in decode.
        Operation operation;
    };
    /** @throws std::invalid_argument for a geometry, a format, a role or an extent that no grid has. */
    explicit DeepSeekV41GridStage(Params params);
    ~DeepSeekV41GridStage() override;

    ComputeStageType type() const override;
    std::string name() const override;
    std::size_t estimatedFlops() const override;
    /** @return Compiled resources of the prepared grid. */
    deepseek41::GridResources resources() const;
    /** @brief Arm the outgoing ticket before every replay. */
    bool prepareGraphLaunch(IDeviceContext *context, void *stream) override;
    /** @return Whether the grid itself exchanges rows with other participants. */
    bool isCollectiveStage() const override { return post_.laneCount > 0 || params_.cards; }
    /** @return Transfers inside the grid need no communicator at capture. */
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return isCollectiveStage() ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer : DeepSeekV41DeviceStage::collectiveGraphCaptureAuthority();
    }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return outbound_ ? GraphLaunchPreparationPolicy::CaptureAndReplay : GraphLaunchPreparationPolicy::CaptureOnly;
    }

protected:
    void prepareLaunch() override;
    void record(void *stream) override;
    void dropLaunch() override { program_.reset(); }

private:
    void bindPreAttention(const PreAttention &operation);
    void bindCompressedKV(const PreAttention &operation);
    void bindPrologue(int previousLayer);
    void bindPostAttention(const PostAttention &operation);
    /** @brief Bind the bank through which the two cards add their parts. @param receives Whether the grid adds a part of the other card. */
    void bindPeer(deepseek41::PeerSum &sum, bool receives);
    void bindHostedExperts(const HostedTickets &tickets);
    /** @brief Give a decode grid its record when LLAMINAR_DEEPSEEK41_GRID_RECORDS is set. @param ordinal Place of the grid in a forward. */
    void bindTimes(deepseek41::GridTimes &times, int ordinal);
    /** @brief Rows of the grid. @param inputs @param queries Trailing positions that the last logits need, 0 for all. */
    void bindExtents(deepseek41::LiveExtents &extents, int inputs, int queries);
    void bindMixer(deepseek41::GridMixer &slot, const DeepSeekV41MixerWeights<DeepSeekV41PreparedMatrix> &weights, const std::string &name, Access carried);
    std::string tensorName(int layer, const char *role) const { return "blk." + std::to_string(layer) + "." + role; }

    Params params_;
    DeepSeekV41StateLayout layout_;
    DeepSeekV41DenseShare share_;
    DeepSeekV41GridScratch scratch_;
    DeepSeekV41FFNOutput ffn_;
    std::size_t rows_ = 1; ///< Capacity of the chunk.
    int role_ = 0;         ///< Place among the sized launches of the chunk.
    std::int32_t *chunk_words_ = nullptr;
    deepseek41::GridGeometry geometry_;
    deepseek41::PreGridArguments pre_;
    deepseek41::PostGridArguments post_;
    std::unique_ptr<MoEOverlayTicketPublishStage> outbound_; ///< Endpoints of the tickets; neither is launched.
    std::unique_ptr<MoEOverlayTicketConsumeStage> inbound_;
    std::unique_ptr<const deepseek41::IGridProgram> program_;
};
} // namespace llaminar2
