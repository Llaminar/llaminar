/**
 * @file DeepSeekV41StageOperands.cpp
 * @brief Operand checks, contract and identity of the DeepSeek-V4.1 stages.
 */
#include "DeepSeekV41StageOperands.h"

#include "../../../../loaders/PreparedWeightStore.h"
#include "../../../../memory/BufferArena.h"
#include "../../../../tensors/TensorKernels.h"
#include "../../../../tensors/Tensors.h"
#include "../../../local_execution/device/WorkspaceDescriptor.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace llaminar2
{
namespace
{
void require(bool condition, const char *name, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4.1 stage operand ") + name + ": " + message);
}
std::uint64_t address(const void *pointer) { return reinterpret_cast<std::uintptr_t>(pointer); }
} // namespace

DeepSeekV41Stage::DeepSeekV41Stage(DeviceId device, BufferArena &arena, PreparedWeightStore *store, Participant participant)
    : IComputeStage(device), arena_(arena), store_(store)
{
    if (!device.is_valid() || (participant == Participant::CPU ? !device.is_cpu() : !device.is_gpu()))
        throw std::invalid_argument(participant == Participant::CPU ? "This DeepSeek-V4.1 stage exists for the CPU only" : "A DeepSeek-V4.1 grid needs a GPU");
}

TensorBase &DeepSeekV41Stage::declare(BufferId root, TensorType type, std::size_t rows, std::size_t columns, Access access,
                                      const char *name, std::size_t offset)
{
    auto *tensor = dynamic_cast<TensorBase *>(arena_.getTensor(root));
    require(tensor != nullptr, name, "the arena root was not admitted");
    require(tensor->native_type() == type, name, "the arena root has another scalar type");
    require(rows > 0 && columns > 0 && offset <= tensor->numel() && rows <= (tensor->numel() - offset) / columns, name, "exceeds its arena root");
    // Nothing in the scratch root outlives a launch, so none of it is an input of the stage.
    if (root == BufferId::DSV41_SCRATCH && access != Access::Private) access = Access::Write;
    operands_.push_back({tensor, root, offset, rows, columns, access, name});
    identify(address(tensor));
    identify(static_cast<std::uint64_t>(root));
    for (const auto value : {offset, rows, columns}) identify(static_cast<std::uint64_t>(value));
    identify(static_cast<std::uint64_t>(access));
    return *tensor;
}

float *DeepSeekV41Stage::f32(BufferId root, std::size_t rows, std::size_t columns, Access access, const char *name, std::size_t offset)
{
    auto *data = static_cast<float *>(declare(root, TensorType::FP32, rows, columns, access, name, offset).raw_mutable_data());
    require(data != nullptr, name, "the arena root has no storage");
    return data + offset;
}

std::int32_t *DeepSeekV41Stage::i32(BufferId root, std::size_t rows, std::size_t columns, Access access, const char *name, std::size_t offset)
{
    auto *data = static_cast<std::int32_t *>(declare(root, TensorType::INT32, rows, columns, access, name, offset).raw_mutable_data());
    require(data != nullptr, name, "the arena root has no storage");
    return data + offset;
}

std::uint8_t *DeepSeekV41Stage::records(BufferId root, std::size_t words, Access access, const char *name, std::size_t offset)
{
    return reinterpret_cast<std::uint8_t *>(i32(root, 1, words, access, name, offset));
}

const std::int32_t *DeepSeekV41Stage::hostInput(const std::int32_t *data, std::size_t count, const char *name)
{
    require(data != nullptr && count > 0, name, "the forward has no host rows");
    identify(address(data));
    identify(static_cast<std::uint64_t>(count));
    return data;
}

const float *DeepSeekV41Stage::gain(const TensorBase *weight, std::size_t elements, const char *name)
{
    require(weight && weight->native_type() == TensorType::FP32 && weight->numel() == elements, name, "needs an FP32 weight of its exact extent");
    return static_cast<const float *>(native(weight, name));
}

const void *DeepSeekV41Stage::native(const TensorBase *weight, const char *name)
{
    require(weight && weight->raw_data(), name, "the weight has no native payload");
    declareWeight(*weight);
    return weight->raw_data();
}

void DeepSeekV41Stage::declareWeight(const TensorBase &weight)
{
    weights_.push_back(&weight);
    identify(address(&weight));
}

ITensorGemm &DeepSeekV41Stage::declareMatrix(const DeepSeekV41PreparedMatrix &matrix, int rows, int outputs, int inputs, const char *name)
{
    require(rows > 0 && inputs > 0 && outputs > 0, name, "geometry must be positive");
    require(matrix.weight && matrix.weight->rows() == static_cast<std::size_t>(outputs) && matrix.weight->cols() == static_cast<std::size_t>(inputs),
            name, "the weight has another shape");
    require(store_ != nullptr, name, "the prepared weight store is missing");
    auto *engine = store_->gemmKernel(matrix.ref);
    require(engine != nullptr, name, "no engine was prepared for the weight");
    matrices_.push_back({matrix, rows, outputs, inputs, name});
    identify(address(engine));
    return *engine;
}

std::shared_ptr<TensorBase> DeepSeekV41Stage::view(BufferId root, std::size_t rows, std::size_t columns, std::size_t offset, const char *name) const
{
    const auto shared = arena_.getSharedTensor(root);
    require(shared != nullptr, name, "the arena root is not shared");
    auto result = shared->create_view({rows, columns}, offset);
    require(result != nullptr, name, "the arena root has no such region");
    return result;
}

deepseek41::Projection DeepSeekV41Stage::project(const DeepSeekV41PreparedMatrix &matrix, int rows, BufferId input, std::size_t inputOffset,
                                                 int inputs, BufferId output, std::size_t outputOffset, int outputs, const char *name)
{
    auto *const engine = &declareMatrix(matrix, rows, outputs, inputs, name);
    const auto r = static_cast<std::size_t>(rows);
    // Regions of the scratch root are declared by the kernel that reads them, which also knows how long they stay valid.
    const auto access = [](BufferId root, Access use) { return root == BufferId::DSV41_SCRATCH ? Access::Private : use; };
    (void)declare(input, TensorType::FP32, r, static_cast<std::size_t>(inputs), access(input, Access::Read), name, inputOffset);
    (void)declare(output, TensorType::FP32, r, static_cast<std::size_t>(outputs), access(output, Access::Write), name, outputOffset);
    const auto from = view(input, r, static_cast<std::size_t>(inputs), inputOffset, name), to = view(output, r, static_cast<std::size_t>(outputs), outputOffset, name);
    views_.insert(views_.end(), {from, to});
    return {.engine = engine, .input = from.get(), .output = to.get(), .inputs = inputs, .outputs = outputs};
}

void DeepSeekV41Stage::identify(float value) noexcept { identify(static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(value))); }

void DeepSeekV41Stage::observe(void *stream) const
{
    if (!DeepSeekV41LaunchObserver::observer_) return;
    for (const auto &o : operands_)
    {
        const auto *base = static_cast<const std::byte *>(device().is_cpu() ? o.tensor->raw_data() : o.tensor->gpu_data_ptr());
        DeepSeekV41LaunchObserver::observer_({name(), o.name, base + o.offset * 4, o.rows, o.columns, o.access != Access::Read, o.access != Access::Private, stream, device()});
    }
    for (const auto *weight : weights_)
        if (weight->native_type() == TensorType::FP32)
            DeepSeekV41LaunchObserver::observer_({name(), "gain", device().is_cpu() ? weight->raw_data() : const_cast<TensorBase *>(weight)->gpu_data_ptr(), 1, weight->numel(), false, true, stream, device(), DeepSeekV41LaunchObservation::Kind::Gain});
    for (const auto &[operand, address] : borrowed_)
        DeepSeekV41LaunchObserver::observer_({name(), operand, address, 0, 0, false, true, stream, device(), DeepSeekV41LaunchObservation::Kind::Borrowed});
}

void DeepSeekV41Stage::requireContext(const IDeviceContext *context) const
{
    if (!context || context->deviceId() != device()) throw std::invalid_argument("DeepSeek-V4.1 stage requires the context of its own participant");
}

StageBufferContract DeepSeekV41Stage::bufferContract() const
{
    auto contract = StageBufferContract::build();
    std::vector<BufferId> done;
    for (const auto &operand : operands_)
    {
        if (std::ranges::find(done, operand.root) != done.end()) continue;
        done.push_back(operand.root);
        const auto uses = [&](Access access) {
            return std::ranges::any_of(operands_, [&](const auto &o) { return o.root == operand.root && (o.access == access || o.access == Access::ReadWrite); });
        };
        const char *dtype = tensorTypeName(operand.tensor->native_type());
        const bool reads = uses(Access::Read), writes = uses(Access::Write) || uses(Access::Private);
        if (reads && writes) contract.addPreallocatedInOut(operand.root, dtype);
        else if (reads) contract.addInput(operand.root, dtype);
        else contract.addOutput(operand.root, dtype);
    }
    for (const auto *weight : weights_) contract.addWeight(const_cast<TensorBase *>(weight));
    for (const auto &matrix : matrices_) contract.addPreparedWeight(const_cast<TensorBase *>(matrix.source.weight), store_, matrix.source.ref);
    return contract;
}

std::uint64_t DeepSeekV41Stage::graphCaptureVariantSignature() const { return identity_ ? identity_ : 1; }

bool DeepSeekV41Stage::validatePreparedWeights(std::string *error) const
{
    if (error) error->clear();
    for (const auto &matrix : matrices_)
        if (!store_ || !store_->contains(matrix.source.ref))
        {
            if (error) *error = std::string("DeepSeek-V4.1 lost the prepared weight of ") + matrix.name;
            return false;
        }
    return true;
}

std::size_t DeepSeekV41Stage::estimatedMemoryBytes() const
{
    std::size_t bytes = 0;
    for (const auto &operand : operands_) bytes += operand.rows * operand.columns * 4;
    for (const auto *weight : weights_) bytes += weight->size_bytes();
    for (const auto &matrix : matrices_) bytes += matrix.source.weight->size_bytes();
    return bytes;
}

StageDumpInfo DeepSeekV41Stage::buildDumpInfoImpl() const
{
    StageDumpInfo dump;
    for (const auto &operand : operands_)
    {
        if (operand.access == Access::Private) continue;
        const auto offset = operand.offset * 4, bytes = operand.rows * operand.columns * 4;
        // A device root has no host image; the dump reads it through the tensor.
        const auto *data = device().is_cpu() ? static_cast<const std::byte *>(operand.tensor->raw_data()) + offset : nullptr;
        const char *dtype = tensorTypeName(operand.tensor->native_type());
        if (operand.access != Access::Write) dump.inputs.push_back({operand.name, data, operand.rows, operand.columns, dtype, 4, bytes, operand.tensor, offset});
        if (operand.access != Access::Read) dump.outputs.push_back({operand.name, data, operand.rows, operand.columns, dtype, 4, bytes, operand.tensor, {}, offset});
    }
    return dump;
}

WorkspaceRequirements DeepSeekV41Stage::getWorkspaceRequirements(int, int, int) const
{
    // Projections run one after the other, so equally named regions are shared.
    WorkspaceRequirements combined;
    for (const auto &matrix : matrices_)
        if (const auto *consumer = dynamic_cast<const IWorkspaceConsumer *>(store_->gemmKernel(matrix.source.ref)))
            combined.merge(consumer->getWorkspaceRequirements(matrix.rows, matrix.outputs, matrix.inputs));
    return combined;
}
} // namespace llaminar2
