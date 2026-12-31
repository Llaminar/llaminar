/**
 * @file DeepSeekV41GridStage.h
 * @brief One DeepSeek-V4.1 GPU grid as one graph stage: the attention half, the FFN half, or the head read.
 *
 * The stage declares the arena regions and weights of its grid once. Device addresses are read when the executor prepares the
 * launch, outside graph capture; execute() then submits exactly one cooperative grid. A pre grid writes the streams of the previous
 * layer's FFN first, so no other launch lies between two grids of a card.
 */
#pragma once

#include "DeepSeekV41StageOperands.h"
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

/** @brief Common sealing of the GPU stages: regions and weights become device addresses once, outside capture. */
class DeepSeekV41DeviceStage : public DeepSeekV41Stage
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
    bool sealed_ = false;
};

/** @brief One cooperative grid. */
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
    /** @brief The FFN half of a layer. */
    struct PostAttention
    {
        int layer = 0;
        const TensorBase *norm = nullptr;
        DeepSeekV41MixerWeights<DeepSeekV41PreparedMatrix> mixer;
        DeepSeekV41PreparedMatrix router, sharedGate, sharedUp, sharedDown;
        const TensorBase *routerBias = nullptr;
        DeviceMoELayerRuntime *runtime = nullptr; ///< Placement table of the layer; it names the matrices on this card.
        bool publishHistogram = false;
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
        const std::int32_t *positions = nullptr; ///< Device address of the first live position, stable for the life of the graph.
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

protected:
    void prepareLaunch() override;
    void record(void *stream) override;
    void dropLaunch() override { program_.reset(); }

private:
    void bindPreAttention(const PreAttention &operation);
    void bindCompressedKV(const PreAttention &operation);
    void bindPrologue(int previousLayer);
    void bindPostAttention(const PostAttention &operation);
    void bindMixer(deepseek41::GridMixer &slot, const DeepSeekV41MixerWeights<DeepSeekV41PreparedMatrix> &weights, const std::string &name, Access carried);
    std::string tensorName(int layer, const char *role) const { return "blk." + std::to_string(layer) + "." + role; }

    Params params_;
    DeepSeekV41StateLayout layout_;
    DeepSeekV41GridScratch scratch_;
    DeepSeekV41FFNOutput ffn_;
    deepseek41::GridGeometry geometry_;
    deepseek41::PreGridArguments pre_;
    deepseek41::PostGridArguments post_;
    std::unique_ptr<const deepseek41::IGridProgram> program_;
};
} // namespace llaminar2
