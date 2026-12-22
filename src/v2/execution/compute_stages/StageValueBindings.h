/**
 * @file StageValueBindings.h
 * @brief Model-neutral typed arena views, native INT32 inputs, immutable weights, and row extents.
 *
 * Shared value contracts for declarative compute stages across all model families.
 * Views are non-owning and validated at stage construction; byte offsets, device
 * owners, and admitted capacities form part of capture identity without introducing
 * any model-specific arithmetic or runtime state.
 */
#pragma once

#include "../../backends/DeviceId.h"
#include "../../memory/BufferId.h"
#include "../../tensors/TensorType.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

namespace llaminar2
{
class TensorBase;
/**
 * @brief Required typed arena tensor view, including an explicit byte offset.
 * @tparam Type Native scalar type; no execution-time conversions are permitted.
 */
template <TensorType Type>
struct ArenaBinding
{
    TensorBase *tensor;     ///< Borrowed arena tensor, retained by the graph.
    BufferId buffer;        ///< Mandatory coherence/ownership identity.
    std::size_t byteOffset; ///< Admitted subview offset; part of capture identity.

    /**
     * @brief Bind an existing arena tensor without taking ownership.
     * @param value Arena tensor whose native type is checked by the stage.
     * @param id Canonical graph buffer identity.
     * @param offset Explicit aligned byte offset into the admitted allocation.
     */
    ArenaBinding(TensorBase &value, BufferId id, std::size_t offset = 0)
        : tensor(&value), buffer(id), byteOffset(offset)
    {
    }
};

/** @brief FP32 arithmetic arena binding. */
using FloatBinding = ArenaBinding<TensorType::FP32>;
/** @brief INT32 tokens, control words, and packed INT64/record backing. */
using IntBinding = ArenaBinding<TensorType::INT32>;

/**
 * @brief Borrow immutable INT32 input coordinates from the execution authority.
 *
 * Tokens and controller counts may live in the generation session rather than
 * the activation arena. The producer remains their sole owner. The enclosing
 * graph supplies its producer edge and retains this exact address/capacity in
 * capture identity; this view never uploads, mirrors, or owns the values.
 */
struct NativeIntInput
{
    DeviceId owner;           ///< Explicit CPU/CUDA/ROCm storage authority.
    const std::int32_t *data; ///< Native address on that authority, including CPU spans.
    std::size_t capacity;     ///< Admitted scalar extent, independent of live contents.
};

/** @brief An arena input or an explicitly borrowed execution-authority input. */
struct IntInput
{
    std::variant<IntBinding, NativeIntInput> value;

    /** @brief Retain an already checked arena subview. */
    IntInput(IntBinding binding) : value(binding) {}
    /** @brief Retain one exact native execution-owner input. */
    IntInput(NativeIntInput binding) : value(binding) {}
    /** @brief Bind an arena tensor directly with its canonical identity and offset. */
    IntInput(TensorBase &tensor, BufferId id, std::size_t offset = 0)
        : value(IntBinding(tensor, id, offset))
    {
    }
};

/**
 * @brief Immutable native FP32 model weight, owned by the frozen model weight set.
 * @details Matches the raw-weight lifetime contract used by RMSNormStage: the
 * executor prepares its exact source tensor once and the stage consumes
 * already-resident FP32 bytes. It has no activation-arena BufferId and performs
 * no packing, arena copy, or gain conversion during execution.
 */
struct ImmutableWeightBinding
{
    const TensorBase *tensor; ///< Frozen model-owned norm gain or operator coefficients.

    /**
     * @brief Bind the exact native model-weight tensor without taking ownership.
     * @param source Immutable FP32 source retained by the model weight authority.
     */
    explicit ImmutableWeightBinding(const TensorBase &source) : tensor(&source) {}
};

/** @brief Sealed row capacity with an optional authoritative execution-owner count. */
struct StageRows
{
    int capacity;                     ///< Positive admitted maximum row count.
    std::optional<IntInput> liveRows; ///< One INT32 count on the execution device.
};

/** @brief Explicit candidate-prefix acceptance; never inferred from host mutable state. */
struct StageAcceptance
{
    std::optional<IntInput> acceptedRows; ///< One device-/CPU-owned INT32 control word.
    int fixedAcceptedRows = 0;            ///< Fixed setup policy when acceptedRows is absent.
};

} // namespace llaminar2
