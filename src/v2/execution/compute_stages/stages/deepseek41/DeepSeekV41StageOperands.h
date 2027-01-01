/**
 * @file DeepSeekV41StageOperands.h
 * @brief Checked operand inventory shared by the DeepSeek-V4.1 stages.
 *
 * Every arena view, native input, weight and projection of a stage is declared here once. The buffer contract, the
 * capture identity, the dump description and the executed pointers all come from this one list.
 */
#pragma once

#include "../../IComputeStage.h"
#include "../../../../interfaces/IWorkspaceConsumer.h"
#include "../../../../kernels/deepseek41/DeepSeekV41PreAttention.h"
#include "../../../../loaders/WeightPlan.h"
#include "../../../../memory/BufferId.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
class BufferArena;
class PreparedWeightStore;
struct WeightBinding;

/** @brief One frozen projection weight and the engine prepared for it on the stage's participant. */
struct DeepSeekV41PreparedMatrix
{
    const TensorBase *weight = nullptr;
    PreparedWeightRef ref{};
};

namespace test { class DeepSeekV41LaunchTrace; }

/**
 * @brief What a test sees of a stage right after it was executed or, on a GPU, recorded.
 * @details The address is valid until the next launch overwrites the region. Copies that a test enqueues on @c stream become part of the
 * recorded graph. No option installs an observer; production stages find none.
 */
struct DeepSeekV41LaunchObservation
{
    std::string stage;
    const char *operand;
    const void *address;
    std::size_t rows, columns;
    bool written, valid; ///< Not valid: private scratch without a defined end state.
    void *stream;
    DeviceId device;
    enum class Kind : std::uint8_t { Operand, Gain, Borrowed } kind = Kind::Operand; ///< Gain: an immutable FP32 weight. Borrowed: another owner's value of unnamed extent.
};
class DeepSeekV41LaunchObserver
{
    friend class DeepSeekV41Stage;
    friend class test::DeepSeekV41LaunchTrace;
    static inline std::function<void(const DeepSeekV41LaunchObservation &)> observer_;
};

/** @brief Base of the stages; an operand can only be declared during construction. */
class DeepSeekV41Stage : public IComputeStage, public IWorkspaceConsumer
{
public:
    /** @brief Private is scratch without valid FP32 rows at the end of the launch, so no dump shows it. */
    enum class Access : std::uint8_t { Read, Write, ReadWrite, Private };

    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
    StageBufferContract bufferContract() const override;
    std::uint64_t graphCaptureVariantSignature() const override;
    bool validatePreparedWeights(std::string *error) const override;
    std::size_t estimatedMemoryBytes() const override;
    StageDumpInfo buildDumpInfoImpl() const override;

    /** @name Workspace of the prepared engines
     * CPU engines are immutable and shared, so the stage passes its workspace to every call.
     * @{ */
    WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override;
    void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
    void unbindWorkspace() override { workspace_ = nullptr; }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    /** @} */

protected:
    /** @brief The participant that a stage type computes on. */
    enum class Participant : std::uint8_t { CPU, GPU };
    /** @throws std::invalid_argument for a device of the other participant type. */
    DeepSeekV41Stage(DeviceId device, BufferArena &arena, PreparedWeightStore *store, Participant participant = Participant::CPU);

    /** @brief Declare @p rows x @p columns elements of an arena root from element @p offset. @return Its address. */
    float *f32(BufferId root, std::size_t rows, std::size_t columns, Access access, const char *name, std::size_t offset = 0);
    std::int32_t *i32(BufferId root, std::size_t rows, std::size_t columns, Access access, const char *name, std::size_t offset = 0);
    /** @brief Declare packed records that travel in INT32 words. */
    std::uint8_t *records(BufferId root, std::size_t words, Access access, const char *name, std::size_t offset = 0);
    /** @brief Declare borrowed host input whose address is stable for the life of the graph. */
    const std::int32_t *hostInput(const std::int32_t *data, std::size_t count, const char *name);
    /** @brief Declare an immutable FP32 weight. */
    const float *gain(const TensorBase *weight, std::size_t elements, const char *name);
    /** @brief Declare a weight that a kernel reads in its native encoding. */
    const void *native(const TensorBase *weight, const char *name);
    /**
     * @brief Bind one prepared projection between two arena regions.
     * @param rows Largest number of rows of a launch; it sizes the views and the engine's workspace.
     */
    deepseek41::Projection project(const DeepSeekV41PreparedMatrix &matrix, int rows, BufferId input, std::size_t inputOffset, int inputs,
                                   BufferId output, std::size_t outputOffset, int outputs, const char *name);
    /** @brief Declare a region of an arena root without reading its address. @return The root. */
    TensorBase &declare(BufferId root, TensorType type, std::size_t rows, std::size_t columns, Access access, const char *name, std::size_t offset);
    /** @brief Declare a weight without reading its address. */
    void declareWeight(const TensorBase &weight);
    /** @brief Declare the engine of a matrix. @return The engine that was prepared for it. */
    ITensorGemm &declareMatrix(const DeepSeekV41PreparedMatrix &matrix, int rows, int outputs, int inputs, const char *name);
    /** @brief Show every operand to a test's observer, if there is one. */
    void observe(void *stream) const;
    /** @brief Add a policy scalar to the capture identity. */
    void identify(std::uint64_t value) noexcept { identity_ = (identity_ ^ value) * 1099511628211ull; }
    void identify(float value) noexcept;
    /** @throws std::invalid_argument for an execution context of another participant. */
    void requireContext(const IDeviceContext *context) const;

private:
protected:
    struct Operand
    {
        TensorBase *tensor;
        BufferId root;
        std::size_t offset, rows, columns;
        Access access;
        const char *name;
    };
    const std::vector<Operand> &operands() const noexcept { return operands_; }

private:
    struct Matrix
    {
        DeepSeekV41PreparedMatrix source;
        int rows, outputs, inputs;
        const char *name;
    };
    std::shared_ptr<TensorBase> view(BufferId root, std::size_t rows, std::size_t columns, std::size_t offset, const char *name) const;

    BufferArena &arena_;
    PreparedWeightStore *store_ = nullptr;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::vector<Operand> operands_;
    std::vector<const TensorBase *> weights_;
protected:
    std::vector<std::pair<const char *, const void *>> borrowed_; ///< Addresses that other owners keep for the life of the graph.
private:
    std::vector<Matrix> matrices_;
    std::vector<std::shared_ptr<TensorBase>> views_;
    std::uint64_t identity_ = 14695981039346656037ull;
};
} // namespace llaminar2
