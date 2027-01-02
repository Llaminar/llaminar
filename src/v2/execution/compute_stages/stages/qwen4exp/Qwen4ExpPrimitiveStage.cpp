/**
 * @file Qwen4ExpPrimitiveStage.cpp
 * @brief Bind declarative GR/PLE variants to prepared participant-local storage.
 *
 * Constructor-created operand descriptors are the single extent authority for
 * type/capacity checks, buffer contracts, estimates and dumps. GPU execution
 * never touches a host count or repairs coherence. Candidate evaluation and
 * accepted-prefix publication remain distinct semantic stages and storage banks.
 */
#include "Qwen4ExpPrimitiveStage.h"
#include "kernels/common/HCBranchNormSingleQ8Publication.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "backends/BackendManager.h"
#include "execution/local_execution/graph/RequestInputPositionAdmission.h"
#include <string_view>
#include "../../../../kernels/KernelFactory.h"
#include "../../../../kernels/qwen4exp/Qwen4ExpValidation.h"
#include "../../../../tensors/Tensors.h"
#include "../../../../utils/OpenMPUtils.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace llaminar2
{
namespace
{
/** @brief Visit a closed operation set with distinct compile-time handlers. */
template <class... Functions> struct Overload : Functions... { using Functions::operator()...; };
template <class... Functions> Overload(Functions...) -> Overload<Functions...>;
/** @brief Reject malformed stage setup before any execution can begin. */
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(message);
}
} // namespace

qwen4exp::Qwen4ExpPrefillNextWindowBinding qwen4exp::Qwen4ExpPrefillNextWindowBinding::fromOriginalChunk(
    const DevicePrefillChunkGraphBinding& original,DeviceId consumer,int nextBucket,
    RequestInputPositionLayoutRequirement layout)
{
    if(layout!=RequestInputPositionLayoutRequirement::ContiguousSingleRequestPrefill)
        throw std::invalid_argument("QFN next-window family requires contiguous positions at every original ingress");
    if(!original.valid() || !consumer.is_valid() || original.backend!=getBackendFor(consumer) ||
        nextBucket<=0 || nextBucket>original.request_row_capacity || nextBucket>INT32_MAX/16)
        throw std::invalid_argument("QFN next-window binding requires its original participant/request and retained shape");
    Qwen4ExpPrefillNextTokenWindow window{original.request_token_ids_device,original.request_position_ids_device,
        original.request_total_rows_device,original.chunk_position_ids_device,original.chunk_real_rows_device,
        original.request_row_capacity,original.bucket_seq_len,nextBucket,1};
    if(!window.declared())throw std::invalid_argument("QFN next-window original addresses are incomplete or misaligned");
    std::uint64_t identity=1469598103934665603ULL;
    const auto mix=[&](std::uint64_t value){identity=(identity^value)*1099511628211ULL;};
    mix(static_cast<std::uint64_t>(layout));
    mix(original.capture_identity);mix(static_cast<std::uint64_t>(consumer.type));mix(consumer.ordinal);
    for(const auto* p:{window.request_tokens,window.request_positions,window.request_total,window.current_positions,window.current_rows})
        mix(reinterpret_cast<std::uintptr_t>(p));
    mix(window.request_capacity);mix(window.current_bucket);mix(window.next_bucket);mix(window.version);
    return {window,consumer,identity?identity:1};
}

template <TensorType Type>
void Qwen4ExpPrimitiveStage::add(Qwen4ExpArenaBinding<Type> binding,
    std::size_t rows, std::size_t columns, Access access, const char *name, AliasPolicy alias)
{
    static_assert(Type == TensorType::FP32 || Type == TensorType::INT32);
    require(binding.tensor && binding.tensor->native_type() == Type,
            "Qwen4Exp stage arena operand has the wrong native scalar type");
    require(binding.buffer < BufferId::_COUNT, "Qwen4Exp stage requires a canonical arena BufferId");
    require(rows > 0 && columns > 0 && rows <= std::numeric_limits<std::size_t>::max() / columns / 4,
            "Qwen4Exp stage operand geometry is empty or overflows bytes");
    const auto bytes = rows * columns * 4;
    require(binding.byteOffset % 4 == 0 && binding.byteOffset <= binding.tensor->size_bytes() &&
                bytes <= binding.tensor->size_bytes() - binding.byteOffset,
            "Qwen4Exp stage arena view is misaligned or exceeds admitted tensor capacity");
    operands_.push_back({binding.tensor, binding.buffer, Type, binding.byteOffset, rows, columns, access, name, alias});
}

void Qwen4ExpPrimitiveStage::addIntInput(const Qwen4ExpIntInput &binding,
    std::size_t count, const char *name)
{
    std::visit(Overload{
        [&](Qwen4ExpIntBinding value) { add(value, count, 1, Access::Input, name); },
        [&](Qwen4ExpNativeIntInput value)
        {
            require(value.owner == device() && value.data && count > 0 && count <= value.capacity &&
                        reinterpret_cast<std::uintptr_t>(value.data) % alignof(std::int32_t) == 0 &&
                        value.capacity <= (std::numeric_limits<std::uintptr_t>::max() -
                            reinterpret_cast<std::uintptr_t>(value.data)) / sizeof(std::int32_t),
                    "Qwen4Exp native input requires an exact matching owner, aligned address and admitted extent");
            // Only the consumed extent belongs to this stage's read contract.
            value.capacity = count;
            native_inputs_.push_back(value);
        }
    }, binding.value);
}

const std::int32_t *Qwen4ExpPrimitiveStage::intInput(const Qwen4ExpIntInput &binding) const
{
    return std::visit(Overload{
        [&](Qwen4ExpIntBinding value) { return pointer<const std::int32_t>(value, Access::Input); },
        [](Qwen4ExpNativeIntInput value) { return value.data; }
    }, binding.value);
}

void Qwen4ExpPrimitiveStage::addWeight(Qwen4ExpImmutableWeightBinding binding,
    std::size_t rows, std::size_t columns, const char *name)
{
    require(binding.tensor && binding.tensor->native_type() == TensorType::FP32,
            "Qwen4Exp stage immutable model weight must use native FP32 storage");
    require(rows > 0 && columns > 0 && rows <= std::numeric_limits<std::size_t>::max() / columns / 4 &&
                rows * columns * 4 <= binding.tensor->size_bytes(),
            "Qwen4Exp stage immutable model-weight geometry exceeds its source tensor");
    weights_.push_back({binding.tensor,rows,columns,name});
}

const float *Qwen4ExpPrimitiveStage::weightPointer(Qwen4ExpImmutableWeightBinding binding) const
{
    const void *base = device().is_gpu() ? binding.tensor->gpu_data_ptr() : binding.tensor->raw_data();
    if (!base || reinterpret_cast<std::uintptr_t>(base) % alignof(float) != 0)
        throw std::logic_error("Qwen4Exp stage immutable model weight is not already bound and aligned");
    return static_cast<const float *>(base);
}

void Qwen4ExpPrimitiveStage::addAcceptance(const Qwen4ExpStageAcceptance &acceptance)
{
    if (acceptance.acceptedRows)
        addIntInput(*acceptance.acceptedRows, 1, "accepted_rows");
    else
        require(acceptance.fixedAcceptedRows >= 0 && acceptance.fixedAcceptedRows <= params_.rows.capacity,
                "Qwen4Exp stage fixed accepted prefix exceeds admitted candidate rows");
}

Qwen4ExpPrimitiveStage::Qwen4ExpPrimitiveStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
    require(params_.device_id.is_valid(), "Qwen4Exp stage requires an explicit valid participant device");
    qwen4exp::detail::validateExtent({params_.rows.capacity}, 1);
    const auto rows = static_cast<std::size_t>(params_.rows.capacity);
    if (params_.rows.liveRows) addIntInput(*params_.rows.liveRows, 1, "live_rows");
    const auto width = [&](int value) {
        qwen4exp::detail::validateExtent({params_.rows.capacity}, value);
        return static_cast<std::size_t>(value);
    };
    const auto channels = [&](int value) {
        require(value % 4 == 0, "Qwen4Exp stage trunk width must contain exactly four equal branches");
        return width(value);
    };
    std::visit(Overload{
        [&](const BranchRMSNorm &a) {
            const auto h = width(a.hidden);
            require(std::isfinite(a.epsilon) && a.epsilon > 0, "Qwen4Exp branch RMS epsilon must be finite and positive");
            require(a.diagnostic_input_publication == DiagnosticInputPublication::None ||
                    a.diagnostic_input_publication == DiagnosticInputPublication::MTPTerminalHidden,
                    "QFN branch norm has an unknown diagnostic publication policy");
            require(a.input_role == BranchNormInputRole::Ordinary ||
                    a.input_role == BranchNormInputRole::PredictorHidden,
                    "QFN branch norm has an unknown mathematical input role");
            if(a.single_q8)require(device().is_gpu()&&params_.rows.capacity>=1&&
                (params_.rows.capacity==1?!params_.rows.liveRows:device().is_rocm())&&
                a.hidden%32==0&&a.single_q8->device()==device()&&a.single_q8->width()==4*a.hidden&&
                a.single_q8->rows()==params_.rows.capacity&&
                a.diagnostic_input_publication==DiagnosticInputPublication::None&&a.input_role==BranchNormInputRole::Ordinary&&
                a.input.byteOffset==0&&a.output.byteOffset==0,
                "HC norm SingleQ8 requires its exact original ordinary GPU producer");
            const bool predictor = a.input_role == BranchNormInputRole::PredictorHidden;
            if (predictor)
            {
                const bool hidden_role = a.input.buffer == BufferId::HIDDEN_STATE ||
                    a.input.buffer == BufferId::PREFIX_TERMINAL_HIDDEN || a.input.buffer == BufferId::MTP_HIDDEN ||
                    a.input.buffer == BufferId::MTP_NORM_HIDDEN;
                require(hidden_role && a.input.tensor && a.output.tensor &&
                        a.output.buffer == BufferId::MTP_NORM_HIDDEN &&
                        a.input.byteOffset == 0 && a.output.byteOffset == 0 &&
                        a.input.tensor->shape().size() == 2 && a.output.tensor->shape().size() == 2 &&
                        a.input.tensor->cols() == 4*h && a.output.tensor->cols() == 4*h,
                        "QFN predictor norm requires exact original4H hidden and canonical normalized-hidden roots");
            }
            const bool publish = a.diagnostic_input_publication == DiagnosticInputPublication::MTPTerminalHidden;
            if (publish)
                require(a.output.buffer == BufferId::MTP_NORM_HIDDEN,
                        "QFN MTP input publication requires its canonical normalized-hidden output role");
            // A diagnostic is recorded after normalization. In-place storage
            // would already contain normalized bytes, not the consumed input.
            add(a.input, rows, 4*h, Access::Input, "input",
                publish ? AliasPolicy::Disjoint : AliasPolicy::ExactOutputAliasAllowed);
            addWeight(a.gain,4,h,"gain");
            add(a.output, rows, 4*h, Access::Output, "output");
        },
        [&](const ResidualExpand &a) {
            const auto h = width(a.hidden);
            add(a.input, rows, h, Access::Input, "input");
            add(a.output, rows, 4*h, Access::Output, "output");
        },
        [&](const ResidualDown &a) {
            const auto h = width(a.lowRank);
            add(a.input, rows, h, Access::Input, "input", AliasPolicy::ExactOutputAliasAllowed);
            add(a.output, rows, h, Access::Output, "output");
        },
        [&](const ResidualRead &a) {
            const auto h = width(a.hidden);
            add(a.normalized, rows, 4*h, Access::Input, "normalized");
            add(a.gateLogits, rows, 4*h, Access::Input, "gate_logits");
            add(a.output, rows, h, Access::Output, "branch_read");
        },
        [&](const ResidualWrite &a) {
            const auto h = width(a.hidden);
            add(a.residual, rows, 4*h, Access::Input, "residual", AliasPolicy::ExactOutputAliasAllowed);
            add(a.block, rows, h, Access::Input, "block");
            add(a.gateLogits, rows, 4, Access::Input, "gate_logits");
            add(a.output, rows, 4*h, Access::Output, "output");
        },
        [&](const ResidualWriteBranchRMSNorm &a) {
            const auto h = width(a.hidden);
            require(std::isfinite(a.epsilon) && a.epsilon > 0,
                    "Qwen4Exp fused next-branch RMS epsilon must be finite and positive");
            add(a.residual,rows,4*h,Access::Input,"residual",AliasPolicy::ExactOutputAliasAllowed);
            add(a.block,rows,h,Access::Input,"block");
            add(a.gateLogits,rows,4,Access::Input,"gate_logits",
                a.write_projection ? AliasPolicy::ExactOutputAliasAllowed : AliasPolicy::Disjoint);
            add(a.output,rows,4*h,Access::Output,"output");
            addWeight(a.gain,4,h,"gain");
            add(a.normalized,rows,4*h,Access::Output,"normalized");
            // Residual alias permission belongs only to the original write.
            // The normalized result must retain independent physical bytes.
            require(a.normalized.tensor != a.residual.tensor ||
                    a.normalized.byteOffset + rows*4*h*sizeof(float) <= a.residual.byteOffset ||
                    a.residual.byteOffset + rows*4*h*sizeof(float) <= a.normalized.byteOffset,
                    "Qwen4Exp fused normalized output must not overwrite original residual bytes");
            if (a.single_q8)
                require(device().is_gpu() && params_.rows.capacity >= 1 &&
                        a.hidden % 32 == 0 && a.single_q8->device() == device() &&
                        a.single_q8->width() == 4 * a.hidden &&
                        a.single_q8->rows() == params_.rows.capacity &&
                        a.output.byteOffset == 0 && a.normalized.byteOffset == 0,
                        "HC write+branch norm SingleQ8 requires its exact original GPU producer");
            if (a.write_projection)
            {
                require(device().is_rocm() && a.single_q8 && params_.rows.capacity > 1 &&
                        a.hidden <= 2560 && (a.hidden % 256) == 0 &&
                        a.write_projection->weight_lifetime &&
                        a.write_projection->device_weight != nullptr &&
                        reinterpret_cast<std::uintptr_t>(a.write_projection->device_weight) % alignof(float) == 0 &&
                        a.write_projection->output.byteOffset == 0,
                        "HC fused write+branch norm+inject requires ROCm prefill SingleQ8 with prepared FP32 weight and 256-aligned hidden <= 2560");
                add(a.write_projection->output, rows, 4, Access::Output, "inject_logits");
            }
        },
        [&](const NgramHash &a) {
            a.policy.validate();
            require(a.outputWords.byteOffset % 8 == 0, "Qwen4Exp packed INT64 row IDs require eight-byte alignment");
            if(a.nextWindow){
                const auto& window=a.nextWindow->native();
                const auto* tokens=std::get_if<Qwen4ExpNativeIntInput>(&a.tokens.value);
                require(a.nextWindow->device()==device() && !params_.rows.liveRows && window.next_bucket==params_.rows.capacity &&
                    tokens && tokens->data==window.request_tokens,"QFN next-window Hash must borrow the original complete request input");
                addIntInput(a.tokens,window.request_capacity,"request_tokens");
                for(const auto* p:{window.request_positions,window.request_total,window.current_positions,window.current_rows})
                    addIntInput(Qwen4ExpNativeIntInput{device(),p,1},1,"next_window_input");
            }else addIntInput(a.tokens, rows, "tokens");
            add(a.priorTokens, 1, 2, Access::Input, "prior_tokens");
            add(a.outputWords, rows, 32, Access::Output, "row_id_words");
        },
        [&](const PLEGate &a) {
            const auto h = width(a.hidden);
            add(a.normalizedKey, rows, 4*h, Access::Input, "normalized_key");
            add(a.normalizedQuery, rows, 4*h, Access::Input, "normalized_query");
            add(a.value, rows, h, Access::Input, "value");
            add(a.gated, rows, 4*h, Access::Output, "gated");
        },
        [&](const PLEConv &a) {
            const auto c = channels(a.channels);
            add(a.normalized, rows, c, Access::Input, "normalized");
            add(a.priorHistory, 9, c, Access::Input, "prior_history");
            addWeight(a.weights,c,4,"weights");
            add(a.gated, rows, c, Access::Input, "gated", AliasPolicy::ExactOutputAliasAllowed);
            add(a.residual, rows, c, Access::Input, "residual", AliasPolicy::ExactOutputAliasAllowed);
            add(a.output, rows, c, Access::Output, "output");
        },
        [&](const CommitConvHistory &a) {
            const auto c = channels(a.channels);
            addAcceptance(a.acceptance);
            add(a.priorHistory, 9, c, Access::Input, "prior_history");
            add(a.candidates, rows, c, Access::Input, "candidates");
            add(a.outputHistory, 9, c, Access::Output, "output_history");
        },
        [&](const CommitTokenHistory &a) {
            addAcceptance(a.acceptance);
            add(a.priorTokens, 1, 2, Access::Input, "prior_tokens");
            addIntInput(a.candidates, rows, "candidates");
            add(a.outputTokens, 1, 2, Access::Output, "output_tokens");
        }
    }, params_.operation);
    validateAliases();
    if(std::holds_alternative<NgramHash>(params_.operation)){
        std::vector<TensorBase*> roots;
        for(const auto& operand:operands_)roots.push_back(operand.tensor);
        hash_prepared_.emplace(device(),roots);
    }
    kernels_ = llaminar::v2::kernels::KernelFactory::createQwen4Exp(params_.device_id);
}

void Qwen4ExpPrimitiveStage::validateAliases() const
{
    for (const auto &output : operands_)
        if (output.access == Access::Output)
            for (const auto &input : operands_)
                if (input.access == Access::Input &&
                    (input.tensor == output.tensor || input.buffer == output.buffer))
                {
                    const bool overlaps = output.byteOffset < input.byteOffset + input.bytes() &&
                                          input.byteOffset < output.byteOffset + output.bytes();
                    if (!overlaps) continue;
                    const bool exact = input.tensor == output.tensor && input.byteOffset == output.byteOffset &&
                                       input.bytes() == output.bytes();
                    const bool permitted = input.alias == AliasPolicy::ExactOutputAliasAllowed;
                    require(exact && permitted, "Qwen4Exp stage forbids overlapping output and immutable input views");
                }
    for (std::size_t index = 0; index < operands_.size(); ++index)
        if (operands_[index].access == Access::Output)
            for (std::size_t other = index + 1; other < operands_.size(); ++other)
                if (operands_[other].access == Access::Output &&
                    (operands_[index].tensor == operands_[other].tensor || operands_[index].buffer == operands_[other].buffer))
                    require(operands_[index].byteOffset + operands_[index].bytes() <= operands_[other].byteOffset ||
                            operands_[other].byteOffset + operands_[other].bytes() <= operands_[index].byteOffset,
                            "Qwen4Exp stage requires disjoint output publication views");
    for (const auto &output : operands_)
        if (output.access == Access::Output)
            for (const auto &weight : weights_)
                require(output.tensor != weight.tensor,
                        "Qwen4Exp stage output must never overwrite an immutable model weight");
}

bool Qwen4ExpPrimitiveStage::prepareGraphLaunch(IDeviceContext* context,void* stream)
{
    if(!context || context->deviceId()!=device() || (device().is_gpu() && !stream))
        throw std::invalid_argument("QFN primitive preparation requires its exact participant and explicit GPU stream");
    if(stream)setGPUStream(stream);
    if(const auto* norm=std::get_if<BranchRMSNorm>(&params_.operation);norm&&norm->single_q8) {
        if(isGraphCaptureActive())throw std::logic_error("HC norm SingleQ8 preparation belongs outside capture");
        const int* livePtr = params_.rows.liveRows ? intInput(*params_.rows.liveRows) : nullptr;
        norm->single_q8->prepare(stream);
        norm->single_q8->requireProducer(*norm->input.tensor,*norm->gain.tensor,*norm->output.tensor,
            norm->hidden,norm->epsilon,stream,params_.rows.capacity,livePtr);
    }
    if(const auto* writeNorm=std::get_if<ResidualWriteBranchRMSNorm>(&params_.operation);writeNorm&&writeNorm->single_q8) {
        if(isGraphCaptureActive())throw std::logic_error("HC write+norm SingleQ8 preparation belongs outside capture");
        const int* livePtr = params_.rows.liveRows ? intInput(*params_.rows.liveRows) : nullptr;
        writeNorm->single_q8->prepare(stream);
        writeNorm->single_q8->requireProducer(*writeNorm->output.tensor,*writeNorm->gain.tensor,*writeNorm->normalized.tensor,
            writeNorm->hidden,writeNorm->epsilon,stream,params_.rows.capacity,livePtr);
        if (writeNorm->write_projection)
        {
            const auto needed = static_cast<std::size_t>(params_.rows.capacity) * 16u * sizeof(float);
            require(writeNorm->single_q8->scatterScratchBytes() >= needed,
                    "HC fused write+norm+inject requires sufficient leased ROCM_SCATTER_PARTIAL capacity");
        }
    }
    if(hash_prepared_)hash_prepared_->seal();
    return true;
}

template <typename T, TensorType Type>
T *Qwen4ExpPrimitiveStage::pointer(Qwen4ExpArenaBinding<Type> binding, Access access) const
{
    void *base = nullptr;
    if (device().is_gpu()) base = binding.tensor->gpu_data_ptr();
    else if (access == Access::Input) base = const_cast<void *>(binding.tensor->raw_data());
    else base = binding.tensor->raw_mutable_data();
    if (!base) throw std::logic_error("Qwen4Exp stage requires already-bound authoritative operand storage");
    auto *result = static_cast<std::byte *>(base) + binding.byteOffset;
    if (reinterpret_cast<std::uintptr_t>(result) % alignof(T) != 0)
        throw std::logic_error("Qwen4Exp stage prepared operand address violates native scalar alignment");
    return reinterpret_cast<T *>(result);
}

qwen4exp::RowExtent Qwen4ExpPrimitiveStage::rowExtent() const
{
    return {params_.rows.capacity, params_.rows.liveRows ? intInput(*params_.rows.liveRows) : nullptr};
}

qwen4exp::AcceptedPrefix Qwen4ExpPrimitiveStage::acceptedPrefix(const Qwen4ExpStageAcceptance &acceptance) const
{
    return {rowExtent(), acceptance.acceptedRows ? intInput(*acceptance.acceptedRows) : nullptr,
            acceptance.fixedAcceptedRows};
}

IComputeStage::CPURetainedTeamMode Qwen4ExpPrimitiveStage::cpuRetainedTeamMode() const noexcept
{
    if (!device().is_cpu() || params_.rows.capacity < 1 || params_.rows.liveRows.has_value())
        return CPURetainedTeamMode::None;
    if (const auto *norm = std::get_if<BranchRMSNorm>(&params_.operation))
    {
        if (norm->single_q8)
            return CPURetainedTeamMode::None;
    }
    if (const auto *wn = std::get_if<ResidualWriteBranchRMSNorm>(&params_.operation))
    {
        if (wn->single_q8 || wn->write_projection)
            return CPURetainedTeamMode::None;
    }
    return CPURetainedTeamMode::CollectiveTeam;
}

void Qwen4ExpPrimitiveStage::prepareForRetainedTeam(IDeviceContext *context)
{
    (void)context;
    if (device().is_cpu() && hash_prepared_)
    {
        hash_prepared_->seal();
        hash_prepared_->validate();
    }
}

bool Qwen4ExpPrimitiveStage::execute(IDeviceContext *context)
{
    if (!context || context->deviceId() != device())
        throw std::invalid_argument("Qwen4Exp stage requires the matching participant execution context");
    if(hash_prepared_){if(device().is_cpu() && !::llaminar::v2::inLexicalWorkshare())hash_prepared_->seal();hash_prepared_->validate();}
    void *stream = nullptr;
    if (device().is_gpu())
    {
        const auto execution = gpuExecution();
        stream = gpuStream();
        for (const auto &operand : operands_)
            if (operand.access == Access::Input) execution.requirePreparedInput(operand.tensor);
            else execution.requirePreparedOutput(operand.tensor);
        for (const auto &weight : weights_)
            execution.requirePreparedInput(const_cast<TensorBase *>(weight.tensor));
    }
    // Native generation inputs remain owned by their producer. Validate their
    // final bound addresses without reading device values or manufacturing an
    // activation tensor/coherence authority for session memory.
    for (const auto &input : native_inputs_)
        for (const auto &output : operands_)
            if (output.access == Access::Output)
            {
                const auto begin = reinterpret_cast<std::uintptr_t>(input.data);
                const auto out = reinterpret_cast<std::uintptr_t>(device().is_gpu()
                    ? output.tensor->gpu_data_ptr() : output.tensor->raw_data()) + output.byteOffset;
                require(begin + input.capacity * sizeof(std::int32_t) <= out ||
                        out + output.bytes() <= begin,
                        "Qwen4Exp native controller/token inputs must not alias stage outputs");
            }
    const auto f = [&](Qwen4ExpFloatBinding binding) { return pointer<const float>(binding, Access::Input); };
    const auto out = [&](Qwen4ExpFloatBinding binding) { return pointer<float>(binding, Access::Output); };
    const auto i = [&](Qwen4ExpIntBinding binding) { return pointer<const std::int32_t>(binding, Access::Input); };
    const auto rows = rowExtent();
    std::visit(Overload{
        [&](const BranchRMSNorm &a) {
            const auto *input = f(a.input);
            if (a.diagnostic_input_publication == DiagnosticInputPublication::MTPTerminalHidden)
            {
                const auto begin = reinterpret_cast<std::uintptr_t>(input);
                const auto end = reinterpret_cast<std::uintptr_t>(pointer<const float>(a.output, Access::Input));
                const auto bytes = static_cast<std::size_t>(params_.rows.capacity) * 4 * a.hidden * sizeof(float);
                require(begin <= std::numeric_limits<std::uintptr_t>::max() - bytes &&
                        end <= std::numeric_limits<std::uintptr_t>::max() - bytes &&
                        (begin + bytes <= end || end + bytes <= begin),
                        "QFN MTP diagnostic input must retain disjoint original physical bytes");
            }
            if(a.single_q8) {
                a.single_q8->requireProducer(*a.input.tensor,*a.gain.tensor,*a.output.tensor,
                    a.hidden,a.epsilon,stream,params_.rows.capacity,rows.liveRows);
                kernels_->branchRMSNormSingleQ8({{rows,a.hidden,a.epsilon,input,weightPointer(a.gain),out(a.output)},
                    a.single_q8->codes(),a.single_q8->scales()},stream);
                a.single_q8->recordProducer();
            } else kernels_->branchRMSNorm({rows,a.hidden,a.epsilon,input,weightPointer(a.gain),out(a.output)},stream);
        },
        [&](const ResidualExpand &a) { kernels_->residualExpand({rows,a.hidden,f(a.input),out(a.output)},stream); },
        [&](const ResidualDown &a) { kernels_->residualDown({rows,a.lowRank,f(a.input),out(a.output)},stream); },
        [&](const ResidualRead &a) { kernels_->residualRead({rows,a.hidden,f(a.normalized),f(a.gateLogits),out(a.output)},stream); },
        [&](const ResidualWrite &a) { kernels_->residualWrite({rows,a.hidden,f(a.residual),f(a.block),f(a.gateLogits),out(a.output)},stream); },
        [&](const ResidualWriteBranchRMSNorm &a) {
            if (a.single_q8) {
                a.single_q8->requireProducer(*a.output.tensor, *a.gain.tensor, *a.normalized.tensor,
                    a.hidden, a.epsilon, stream, params_.rows.capacity, rows.liveRows);
                const float *injectW = a.write_projection ? a.write_projection->device_weight : nullptr;
                float *injectOut = a.write_projection ? out(a.write_projection->output) : nullptr;
                float *injectPart = a.write_projection ? a.single_q8->scatterScratch() : nullptr;
                kernels_->residualWriteBranchRMSNormSingleQ8({
                    {rows, a.hidden, a.epsilon, f(a.residual), f(a.block), f(a.gateLogits),
                     out(a.output), weightPointer(a.gain), out(a.normalized)},
                    a.single_q8->codes(), a.single_q8->scales(), injectW, injectOut, injectPart}, stream);
                a.single_q8->recordProducer();
            } else {
                kernels_->residualWriteBranchRMSNorm({rows,a.hidden,a.epsilon,f(a.residual),f(a.block),
                    f(a.gateLogits),out(a.output),weightPointer(a.gain),out(a.normalized)},stream);
            }
        },
        [&](const NgramHash &a) {
            auto* output=pointer<std::int64_t>(a.outputWords,Access::Output);
            if(a.nextWindow)kernels_->ngramHashNextWindow({rows,intInput(a.tokens),i(a.priorTokens),output,a.policy,a.nextWindow->native()},stream);
            else kernels_->ngramHash({rows,intInput(a.tokens),i(a.priorTokens),output,a.policy},stream);
        },
        [&](const PLEGate &a) { kernels_->pleGate({rows,a.hidden,f(a.normalizedKey),f(a.normalizedQuery),f(a.value),out(a.gated)},stream); },
        [&](const PLEConv &a) { kernels_->pleConv({rows,a.channels,f(a.normalized),f(a.priorHistory),weightPointer(a.weights),f(a.gated),f(a.residual),out(a.output)},stream); },
        [&](const CommitConvHistory &a) { kernels_->commitConvHistory({acceptedPrefix(a.acceptance),a.channels,f(a.priorHistory),f(a.candidates),out(a.outputHistory)},stream); },
        [&](const CommitTokenHistory &a) { kernels_->commitTokenHistory({acceptedPrefix(a.acceptance),i(a.priorTokens),intInput(a.candidates),pointer<std::int32_t>(a.outputTokens,Access::Output)},stream); }
    }, params_.operation);
    // The executor publishes every declared output using bufferContract and
    // the exact stage stream; the arithmetic stage does not duplicate events.
    return true;
}

uint64_t Qwen4ExpPrimitiveStage::graphCaptureVariantSignature() const
{
    if(const auto* hash=std::get_if<NgramHash>(&params_.operation)){
        hash_prepared_->validateIfSealed();
        // Early publication borrows accepted history and current tokens before
        // trunk work; every immutable native binding and hash scalar is identity.
        std::uint64_t value=1469598103934665603ULL;
        const auto mix=[&](std::uint64_t word){value^=word;value*=1099511628211ULL;};
        const auto binding=[&](const auto& b){mix(reinterpret_cast<std::uintptr_t>(b.tensor));
            mix(static_cast<std::uint64_t>(b.buffer));mix(b.byteOffset);mix(b.tensor->size_bytes());};
        const auto input=[&](const Qwen4ExpIntInput& i){mix(i.value.index());
            if(const auto* b=std::get_if<Qwen4ExpIntBinding>(&i.value))binding(*b);
            else{const auto& native=std::get<Qwen4ExpNativeIntInput>(i.value);
                mix(static_cast<std::uint64_t>(native.owner.type));mix(native.owner.ordinal);
                mix(reinterpret_cast<std::uintptr_t>(native.data));mix(native.capacity);}};
        mix(1);mix(static_cast<std::uint64_t>(device().type));mix(device().ordinal);
        mix(params_.rows.capacity);mix(params_.rows.liveRows.has_value());
        if(params_.rows.liveRows)input(*params_.rows.liveRows);
        input(hash->tokens);binding(hash->priorTokens);binding(hash->outputWords);
        if(hash->nextWindow){mix(0x4e45585457494e01ULL);mix(hash->nextWindow->captureIdentity());}
        for(auto word:hash->policy.multipliers)mix(word);
        for(auto word:hash->policy.moduli)mix(word);
        for(auto word:hash->policy.offsets)mix(word);
        mix(hash->policy.eosToken);return value?value:1;
    }
    if(const auto* fused=std::get_if<ResidualWriteBranchRMSNorm>(&params_.operation))
    {
        std::uint64_t value=1469598103934665603ULL;
        const auto mix=[&](std::uint64_t word){value=(value^word)*1099511628211ULL;};
        const auto tensor=[&](const TensorBase* root){
            mix(reinterpret_cast<std::uintptr_t>(root));mix(root->size_bytes());
            mix(reinterpret_cast<std::uintptr_t>(device().is_gpu()?root->gpu_data_ptr():root->raw_data()));};
        const auto binding=[&](const auto& b){tensor(b.tensor);mix(static_cast<std::uint64_t>(b.buffer));mix(b.byteOffset);};
        mix(0x574e4f524d000001ULL);mix(static_cast<std::uint64_t>(device().type));mix(device().ordinal);
        mix(params_.rows.capacity);mix(fused->hidden);mix(std::bit_cast<std::uint32_t>(fused->epsilon));
        mix(params_.rows.liveRows.has_value());
        if(params_.rows.liveRows)
            std::visit(Overload{
                [&](Qwen4ExpIntBinding b){mix(0);binding(b);},
                [&](Qwen4ExpNativeIntInput b){mix(1);mix(static_cast<std::uint64_t>(b.owner.type));
                    mix(b.owner.ordinal);mix(reinterpret_cast<std::uintptr_t>(b.data));mix(b.capacity);}
            },params_.rows.liveRows->value);
        binding(fused->residual);binding(fused->block);binding(fused->gateLogits);binding(fused->output);
        tensor(fused->gain.tensor);binding(fused->normalized);
        if (fused->single_q8) {
            fused->single_q8->validateIfPrepared(hasGPUStream() ? requireGPUStream() : nullptr);
            mix(0x574e4f524d513801ULL);
            mix(reinterpret_cast<std::uintptr_t>(fused->single_q8.get()));
        }
        if (fused->write_projection) {
            mix(0x574e4f524d494e4aULL);
            mix(reinterpret_cast<std::uintptr_t>(fused->write_projection->device_weight));
            binding(fused->write_projection->output);
        }
        return value?value:1;
    }
    const auto *norm = std::get_if<BranchRMSNorm>(&params_.operation);
    if (!norm) return 0;
    if(norm->single_q8) {
        norm->single_q8->validateIfPrepared(hasGPUStream()?requireGPUStream():nullptr);
        std::uint64_t h=0x48434e4f524d5138ULL;
        const auto mix=[&](std::uint64_t v){h^=v+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);};
        mix(reinterpret_cast<std::uintptr_t>(norm->single_q8.get()));mix(params_.rows.capacity);
        mix(norm->hidden);mix(std::bit_cast<std::uint32_t>(norm->epsilon));
        for(const auto* tensor:std::array<const TensorBase*,3>{norm->input.tensor,norm->gain.tensor,norm->output.tensor})mix(reinterpret_cast<std::uintptr_t>(tensor));
        mix(static_cast<std::uint64_t>(norm->input.buffer));mix(static_cast<std::uint64_t>(norm->output.buffer));
        return h?h:1;
    }
    return (norm->diagnostic_input_publication == DiagnosticInputPublication::MTPTerminalHidden ? uint64_t{1} : 0) |
        (norm->input_role == BranchNormInputRole::PredictorHidden ? uint64_t{2} : 0);
}

bool Qwen4ExpPrimitiveStage::allowsZeroOutput() const
{
    const auto *norm = std::get_if<BranchRMSNorm>(&params_.operation);
    return norm && norm->input_role == BranchNormInputRole::PredictorHidden;
}

bool Qwen4ExpPrimitiveStage::matchesNgramHashOutput(const TensorBase* root,BufferId buffer,
    std::size_t offset,std::size_t bytes,std::uint64_t nextWindowIdentity)const noexcept{
    const auto* hash=std::get_if<NgramHash>(&params_.operation);
    return hash && (hash->nextWindow?hash->nextWindow->captureIdentity():0)==nextWindowIdentity && hash->outputWords.tensor==root && hash->outputWords.buffer==buffer &&
        hash->outputWords.byteOffset==offset && bytes==std::size_t(params_.rows.capacity)*16*sizeof(std::uint64_t);
}
ComputeStageType Qwen4ExpPrimitiveStage::type() const
{
    return std::visit(Overload{
        [](const BranchRMSNorm &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const ResidualExpand &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const ResidualDown &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const ResidualRead &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const ResidualWrite &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const ResidualWriteBranchRMSNorm &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const NgramHash &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const PLEGate &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const PLEConv &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const CommitConvHistory &) { return ComputeStageType::MODEL_STATE_UPDATE; },
        [](const CommitTokenHistory &) { return ComputeStageType::MODEL_STATE_UPDATE; }
    }, params_.operation);
}

const char *Qwen4ExpPrimitiveStage::stageTypeName() const
{
    return std::visit(Overload{
        [](const BranchRMSNorm &) { return "QWEN4EXP_BRANCH_RMS_NORM"; },
        [](const ResidualExpand &) { return "QWEN4EXP_RESIDUAL_EXPAND"; },
        [](const ResidualDown &) { return "QWEN4EXP_RESIDUAL_DOWN"; },
        [](const ResidualRead &) { return "QWEN4EXP_RESIDUAL_READ"; },
        [](const ResidualWrite &) { return "QWEN4EXP_RESIDUAL_WRITE"; },
        [](const ResidualWriteBranchRMSNorm &) { return "QWEN4EXP_RESIDUAL_WRITE"; },
        [](const NgramHash &) { return "QWEN4EXP_NGRAM_HASH"; },
        [](const PLEGate &) { return "QWEN4EXP_PLE_GATE"; },
        [](const PLEConv &) { return "QWEN4EXP_PLE_CONV"; },
        [](const CommitConvHistory &) { return "QWEN4EXP_COMMIT_CONV_HISTORY"; },
        [](const CommitTokenHistory &) { return "QWEN4EXP_COMMIT_TOKEN_HISTORY"; }
    }, params_.operation);
}

std::size_t Qwen4ExpPrimitiveStage::estimatedFlops() const
{
    const auto rows = static_cast<std::size_t>(params_.rows.capacity);
    return std::visit(Overload{
        [=](const BranchRMSNorm &a) { return rows*4*a.hidden*5; },
        [=](const ResidualExpand &) { return std::size_t{0}; },
        [=](const ResidualDown &a) { return rows*a.lowRank*6; },
        [=](const ResidualRead &a) { return rows*a.hidden*4*7; },
        [=](const ResidualWrite &a) { return rows*4*(a.hidden*2+6); },
        [=](const ResidualWriteBranchRMSNorm &a) { return rows*4*(a.hidden*(a.write_projection?15:7)+6); },
        [=](const NgramHash &) { return std::size_t{0}; },
        [=](const PLEGate &a) { return rows*4*(a.hidden*3+8); },
        [=](const PLEConv &a) { return rows*a.channels*15; },
        [=](const CommitConvHistory &) { return std::size_t{0}; },
        [=](const CommitTokenHistory &) { return std::size_t{0}; }
    }, params_.operation);
}

std::size_t Qwen4ExpPrimitiveStage::estimatedMemoryBytes() const
{
    std::size_t bytes = 0;
    for (const auto &operand : operands_) bytes += operand.bytes();
    for (const auto &weight : weights_) bytes += weight.bytes();
    for (const auto &input : native_inputs_) bytes += input.capacity * sizeof(std::int32_t);
    return bytes;
}

bool Qwen4ExpPrimitiveStage::supportsBackend(ComputeBackendType backend) const
{
    return (device().is_cpu() && backend == ComputeBackendType::CPU) ||
           (device().is_cuda() && backend == ComputeBackendType::GPU_CUDA) ||
           (device().is_rocm() && backend == ComputeBackendType::GPU_ROCM);
}

StageBufferContract Qwen4ExpPrimitiveStage::bufferContract() const
{
    StageBufferContract contract;
    for (const auto &operand : operands_)
    {
        const bool read = std::any_of(operands_.begin(), operands_.end(), [&](const auto &other) {
            return other.buffer == operand.buffer && other.access == Access::Input;
        });
        const bool write = std::any_of(operands_.begin(), operands_.end(), [&](const auto &other) {
            return other.buffer == operand.buffer && other.access == Access::Output;
        });
        const auto bound = [&](const auto &bindings) {
            return std::any_of(bindings.begin(), bindings.end(), [&](const auto &binding) { return binding.id == operand.buffer; });
        };
        const char *dtype = tensorTypeName(operand.dtype);
        if (read && write) { if (!bound(contract.inouts)) contract.addPreallocatedInOut(operand.buffer,dtype); }
        else if (read) { if (!bound(contract.inputs)) contract.addInput(operand.buffer,dtype); }
        // A borrowed arena declaration reserves bytes, but does not promise an
        // existing native address. Cold preparation owns write-only results.
        else { if (!bound(contract.outputs)) contract.addOutput(operand.buffer,dtype); }
    }
    for (const auto &weight : weights_) contract.addWeight(const_cast<TensorBase *>(weight.tensor));
    return contract;
}

StageDumpInfo Qwen4ExpPrimitiveStage::buildDumpInfoImpl() const
{
    StageDumpInfo dump;
    const auto *norm = std::get_if<BranchRMSNorm>(&params_.operation);
    for (const auto &operand : operands_)
    {
        // Diagnostic publication retains the exact tensor and byte subview;
        // building descriptors never materializes host copies of GPU state.
        const auto *base = static_cast<const std::byte *>(operand.tensor->raw_data());
        const void *data = base ? base+operand.byteOffset : nullptr;
        if (operand.access == Access::Input)
        {
            dump.inputs.push_back({operand.name,data,operand.rows,operand.columns,tensorTypeName(operand.dtype),4,
                                   operand.bytes(),operand.tensor,operand.byteOffset});
            if (norm && norm->diagnostic_input_publication == DiagnosticInputPublication::MTPTerminalHidden &&
                std::string_view(operand.name) == "input")
            {
                // Tensor-backed readonly view, on the same snapshot event as
                // the norm output. It creates no graph write/coherence owner.
                dump.outputs.push_back({"mtp_terminal_hidden_input", data, operand.rows, operand.columns,
                    "FP32", sizeof(float), operand.bytes(), operand.tensor, {}, operand.byteOffset});
            }
        }
        else
        {
            const bool hash_ids = std::holds_alternative<NgramHash>(params_.operation);
            // Hash backing is INT32 [M,32], but its mathematical publication is
            // INT64 [M,16]. Keep the exact arena byte subview and total extent.
            dump.outputs.push_back({operand.name, data, operand.rows,
                hash_ids ? operand.columns / 2 : operand.columns,
                hash_ids ? "INT64" : tensorTypeName(operand.dtype), hash_ids ? 8u : 4u,
                operand.bytes(), operand.tensor, {}, operand.byteOffset});
        }
    }
    for (const auto &weight : weights_)
        dump.addWeight(weight.name,weight.tensor,weight.rows,weight.columns,"FP32");
    dump.addScalarInt("admitted_rows",params_.rows.capacity);
    dump.addScalarBool("device_counted_rows",params_.rows.liveRows.has_value());
    return dump;
}
} // namespace llaminar2
