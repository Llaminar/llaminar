/**
 * @file DeepSeekV4PrimitiveStage.cpp
 * @brief Bind declarative DeepSeek-V4 variants to prepared participant-local storage.
 *
 * Constructor-created operand descriptors are the single extent authority for
 * type/capacity checks, buffer contracts, estimates and dumps. GPU execution
 * never reads a host count or repairs coherence; persistent state banks are
 * ordinary admitted arena views.
 */
#include "DeepSeekV4PrimitiveStage.h"
#include "models/deepseek4/DeepSeekV4BufferId.h"
#include "../PooledKVBlockForward.h"
#include "../../../../kernels/KernelFactory.h"
#include "../../../../tensors/Tensors.h"
#include "../../../../utils/OpenMPUtils.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedHC.h"
#endif

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
namespace
{
template <class... Functions> struct Overload : Functions... { using Functions::operator()...; };
template <class... Functions> Overload(Functions...) -> Overload<Functions...>;

void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeekV4 stage: ") + message);
}

deepseek4::WeightFormat formatOf(const TensorBase &tensor)
{
    switch (tensor.native_type())
    {
    case TensorType::FP32: return deepseek4::WeightFormat::FP32;
    case TensorType::BF16: return deepseek4::WeightFormat::BF16;
    case TensorType::Q8_0: return deepseek4::WeightFormat::Q8_0;
    default: throw std::invalid_argument("DeepSeekV4 grouped projection supports FP32, BF16 and Q8_0 weights");
    }
}
} // namespace

template <TensorType Type>
void DeepSeekV4PrimitiveStage::add(ArenaBinding<Type> binding, std::size_t rows, std::size_t columns,
                                   Access access, const char *name, AliasPolicy alias)
{
    static_assert(Type == TensorType::FP32 || Type == TensorType::INT32);
    require(binding.tensor && binding.tensor->native_type() == Type, "arena operand has the wrong native scalar type");
    require(isValidBufferId(binding.buffer), "arena operand requires a canonical BufferId");
    require(rows > 0 && columns > 0 && rows <= std::numeric_limits<std::size_t>::max() / columns / 4,
            "operand geometry is empty or overflows bytes");
    const auto bytes = rows * columns * 4;
    require(binding.byteOffset % 4 == 0 && binding.byteOffset <= binding.tensor->size_bytes() &&
                bytes <= binding.tensor->size_bytes() - binding.byteOffset,
            "arena view is misaligned or exceeds admitted tensor capacity");
    operands_.push_back({binding.tensor, binding.buffer, Type, binding.byteOffset, rows, columns, access, name, alias});
}

void DeepSeekV4PrimitiveStage::addIntInput(const IntInput &binding, std::size_t count, const char *name)
{
    std::visit(Overload{
        [&](IntBinding value) { add(value, count, 1, Access::Input, name); },
        [&](NativeIntInput value) {
            require(value.owner == device() && value.data && count > 0 && count <= value.capacity,
                    "native INT32 input requires the matching owner and admitted extent");
            value.capacity = count;
            native_inputs_.push_back(value);
        }}, binding.value);
}

const std::int32_t *DeepSeekV4PrimitiveStage::intInput(const IntInput &binding) const
{
    return std::visit(Overload{
        [&](IntBinding value) { return pointer<const std::int32_t>(value, Access::Input); },
        [](NativeIntInput value) { return value.data; }}, binding.value);
}

void DeepSeekV4PrimitiveStage::addFP32Weight(ImmutableWeightBinding binding, std::size_t elements,
                                             const char *name)
{
    require(binding.tensor && binding.tensor->native_type() == TensorType::FP32,
            "immutable operator weight must use native FP32 storage");
    require(elements > 0 && elements * 4 <= binding.tensor->size_bytes(), "immutable weight is smaller than its geometry");
    weights_.push_back({binding.tensor, name});
}

void DeepSeekV4PrimitiveStage::addNativeWeight(DeepSeekV4NativeWeightBinding binding, const char *name)
{
    require(binding.tensor != nullptr, "native weight binding is null");
    weights_.push_back({binding.tensor, name});
}

const void *DeepSeekV4PrimitiveStage::weightPointer(const TensorBase *tensor) const
{
    const void *base = device().is_gpu() ? tensor->gpu_data_ptr() : tensor->raw_data();
    if (!base) throw std::logic_error("DeepSeekV4 stage immutable weight is not bound on its participant");
    return base;
}

DeepSeekV4PrimitiveStage::DeepSeekV4PrimitiveStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
    require(params_.device_id.is_valid(), "requires an explicit valid participant device");
    require(params_.rows.capacity > 0, "requires a positive admitted row capacity");
    if (params_.hcWork == Params::HCWork::NativeCounted)
    {
        require(device().is_cuda() && params_.rows.liveRows &&
            (std::holds_alternative<HCRead>(params_.operation) || std::holds_alternative<HCWrite>(params_.operation) ||
                std::holds_alternative<HCExpand>(params_.operation)), "native counted work needs a CUDA HC operation and its live row owner");
#ifndef HAVE_CUDA
        throw std::invalid_argument("DeepSeek-V4 native counted HC is not compiled");
#endif
    }
    const auto rows = static_cast<std::size_t>(params_.rows.capacity);
    if (params_.rows.liveRows) addIntInput(*params_.rows.liveRows, 1, "live_rows");
    const auto sz = [](int v) {
        require(v > 0, "geometry must be positive");
        return static_cast<std::size_t>(v);
    };
    std::visit(Overload{
        [&](const HCRead &a) {
            const std::size_t mix = a.head ? sz(a.hc) : sz((2 + a.hc) * a.hc);
            require(a.hc <= 16 && a.sinkhornIters > 0, "hyper-connection count must be in [1,16]");
            add(a.trunk, rows, sz(a.hc) * sz(a.hidden), Access::Input, "trunk");
            add(a.mixes, rows, mix, Access::Input, "mixes");
            addFP32Weight(a.scale, a.head ? 1 : 3, "scale");
            addFP32Weight(a.base, mix, "base");
            if (a.gain) addFP32Weight(*a.gain, sz(a.hidden), "gain");
            if (a.mixed) add(*a.mixed, rows, sz(a.hidden), Access::Output, "mixed");
            add(a.output, rows, sz(a.hidden), Access::Output, "output");
            require(a.head || (a.post && a.comb), "block hyper-connection read requires post and comb outputs");
            if (!a.head)
            {
                add(*a.post, rows, sz(a.hc), Access::Output, "post");
                add(*a.comb, rows, sz(a.hc * a.hc), Access::Output, "comb");
            }
        },
        [&](const HCWrite &a) {
            const auto w = sz(a.hc) * sz(a.hidden);
            add(a.block, rows, sz(a.hidden), Access::Input, "block");
            add(a.post, rows, sz(a.hc), Access::Input, "post");
            add(a.comb, rows, sz(a.hc * a.hc), Access::Input, "comb");
            add(a.trunk, rows, w, Access::Input, "trunk", AliasPolicy::ExactOutputAliasAllowed);
            add(a.output, rows, w, Access::Output, "output");
        },
        [&](const HCExpand &a) {
            add(a.input, rows, sz(a.hidden), Access::Input, "input");
            if (const auto &image = a.image)
            {
                require(image->ids.count > 0, "image expansion requires the sentinel ids");
                addIntInput(image->tokens, rows, "tokens");
                addIntInput(image->positions, rows, "positions");
                add(image->bank, sz(image->bankRows), sz(a.hidden), Access::Input, "image_bank");
                add(image->map, sz(image->mapRows), 1, Access::Input, "image_row_map");
            }
            add(a.output, rows, sz(a.hc) * sz(a.hidden), Access::Output, "output");
        },
        [&](const HeadNormRope &a) {
            require(a.rope.ropeDim <= a.headDim && a.rope.ropeDim % 2 == 0, "rope width must fit the head");
            require(a.quant == deepseek4::ActivationQuant::None ||
                        (a.headDim <= deepseek4::kMaxHeadDim &&
                         (a.quant == deepseek4::ActivationQuant::FP8NopeBF16Rope
                              ? deepseek4::PackedKVEntryFormat{a.headDim, a.rope.ropeDim}.valid()
                              : deepseek4::PackedIndexerKeyFormat{a.headDim}.valid())),
                    "QAT post-operation geometry is not representable");
            if (a.rope.ropeDim > 0)
            {
                require(a.positions.has_value(), "rotation requires row positions");
                addIntInput(*a.positions, rows, "positions");
            }
            if (a.gain) addFP32Weight(*a.gain, sz(a.headDim), "gain");
            add(a.data, rows, sz(a.heads) * sz(a.headDim), Access::Input, "input", AliasPolicy::ExactOutputAliasAllowed);
            add(a.data, rows, sz(a.heads) * sz(a.headDim), Access::Output, "output");
        },
        [&](const CompressorStore &a) {
            const auto w = sz(a.geometry.projectionWidth());
            addIntInput(a.positions, rows, "positions");
            add(a.kv, rows, w, Access::Input, "kv");
            add(a.score, rows, w, Access::Input, "score");
            addFP32Weight(a.ape, sz(a.geometry.ratio) * w, "ape");
            add(a.stateKV, sz(a.geometry.stateRows()), w, Access::Output, "state_kv");
            add(a.stateScore, sz(a.geometry.stateRows()), w, Access::Output, "state_score");
        },
        [&](const CompressorPool &a) {
            const auto &g = a.geometry;
            const auto w = sz(g.projectionWidth());
            require(g.headDim <= deepseek4::kMaxHeadDim && g.entryBytes() % 4 == 0 &&
                        (g.stream == deepseek4::CompressedStream::Indexer
                             ? deepseek4::PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid()
                             : deepseek4::PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() &&
                                   g.ropeDim == a.rope.ropeDim),
                    "compressor record geometry is not representable");
            addIntInput(a.positions, rows, "positions");
            add(a.kv, rows, w, Access::Input, "kv");
            add(a.score, rows, w, Access::Input, "score");
            addFP32Weight(a.ape, sz(g.ratio) * w, "ape");
            const bool commit = a.carry == CompressorCarry::CommitOriginalDecodeRow;
            const auto carry_alias = commit ? AliasPolicy::ExactOutputAliasAllowed : AliasPolicy::Disjoint;
            if (commit)
                require((device().is_cuda() || device().is_rocm()) && rows == 1u && !params_.rows.liveRows,
                        "fused carry replacement requires the original fixed GPU decode row");
            add(a.stateKV, sz(g.stateRows()), w, Access::Input, "state_kv", carry_alias);
            add(a.stateScore, sz(g.stateRows()), w, Access::Input, "state_score", carry_alias);
            if (commit)
            {
                // The exact same carry roots are read before any slot is overwritten.
                add(a.stateKV, sz(g.stateRows()), w, Access::Output, "committed_state_kv");
                add(a.stateScore, sz(g.stateRows()), w, Access::Output, "committed_state_score");
            }
            addFP32Weight(a.gain, sz(g.headDim), "gain");
            add(a.pool, a.poolInPages ? 1u : sz(g.poolRows), sz(g.entryBytes() / 4), Access::Output, "pool");
        },
        [&](const RawStore &a) {
            require(a.format.valid() && a.format.headDim <= deepseek4::kMaxHeadDim, "raw record geometry is invalid");
            addIntInput(a.positions, rows, "positions");
            add(a.kv, rows, sz(a.format.headDim), Access::Input, "kv");
            add(a.ring, sz(a.window), sz(a.format.entryWords()), Access::Output, "ring");
        },
        [&](const IndexerTopK &a) {
            require(a.format.valid(), "indexer key geometry is invalid");
            addIntInput(a.positions, rows, "positions");
            add(a.query, rows, sz(a.heads) * sz(a.format.headDim), Access::Input, "query");
            add(a.weights, rows, sz(a.heads), Access::Input, "weights");
            add(a.pool, a.poolInPages ? 1u : sz(a.poolRows), sz(a.format.entryWords()), Access::Input, "pool");
            add(a.scores, sz(a.scoreRows), sz(a.poolRows), Access::Output, "scores");
            add(a.selected, rows, sz(a.topK), Access::Output, "selected");
        },
        [&](const SparseAttention &a) {
            require(a.format.valid() && a.format.headDim <= deepseek4::kMaxHeadDim &&
                        a.format.ropeDim == a.rope.ropeDim, "attention record geometry is invalid");
            const auto w = sz(a.heads) * sz(a.format.headDim);
            addIntInput(a.positions, rows, "positions");
            add(a.query, rows, w, Access::Input, "query");
            add(a.chunkKV, rows, sz(a.format.headDim), Access::Input, "chunk_kv");
            add(a.rawRing, sz(a.window), sz(a.format.entryWords()), Access::Input, "raw_ring");
            if (a.access != deepseek4::CompressedAccess::None)
            {
                require(a.pool.has_value() && a.ratio > 0, "compressed access requires its pool");
                add(*a.pool, a.poolInPages ? 1u : sz(a.poolRows), sz(a.format.entryWords()), Access::Input, "pool");
            }
            if (a.access == deepseek4::CompressedAccess::Selected)
            {
                require(a.selected.has_value(), "selected access requires the indexer output");
                add(*a.selected, rows, sz(a.topK), Access::Input, "selected");
            }
            addFP32Weight(a.sinks, sz(a.heads), "sinks");
            add(a.output, rows, w, Access::Output, "output");
            if (a.splitDecodePartial)
            {
                const auto scratch = *a.splitDecodePartial;
                require(device().is_cuda() && rows == 1 && !params_.rows.liveRows,
                        "split sparse attention requires a fixed single CUDA decode row");
                require(scratch.buffer == deepseek4::DSV4_ATTN_PARTIAL && scratch.tensor != a.output.tensor,
                        "split sparse attention requires its own admitted scratch root");
                add(scratch, 1, deepseek4::deepSeekV4SparseAttentionPartialElements(sz(a.heads), sz(a.format.headDim)),
                    Access::Output, "split_decode_partial");
            }
            require(a.tokens.has_value() == (a.imageIds.count > 0), "image-span attention requires tokens and sentinel ids");
            if (a.tokens) addIntInput(*a.tokens, rows, "tokens");
        },
        [&](const AdvanceSequenceFrontier &a) {
            require(device().is_gpu(), "sequence frontier publication is a GPU cache operation");
            require(a.cache != nullptr, "sequence frontier requires its cache");
            addIntInput(a.positions, rows, "positions");
        },
        [&](const GroupedProjection &a) {
            (void)formatOf(*a.weight.tensor);
            addNativeWeight(a.weight, "weight");
            add(a.input, rows, sz(a.groups) * sz(a.groupWidth), Access::Input, "input");
            add(a.output, rows, sz(a.groups) * sz(a.rank), Access::Output, "output");
        },
        [&](const Route &a) {
            add(a.logits, rows, sz(a.experts), Access::Input, "logits");
            require(a.hashTable.has_value() == a.tokens.has_value(), "hash routing requires both table and tokens");
            require(a.hashTable.has_value() != a.bias.has_value(), "exactly one of bias (score) or hash table");
            if (a.bias) addFP32Weight(*a.bias, sz(a.experts), "bias");
            if (a.hashTable)
            {
                require(a.hashTable->tensor->native_type() == TensorType::INT32, "hash table must be INT32");
                addNativeWeight(*a.hashTable, "hash_table");
                addIntInput(*a.tokens, rows, "tokens");
            }
            add(a.ids, rows, sz(a.topK), Access::Output, "ids");
            add(a.weights, rows, sz(a.topK), Access::Output, "weights");
        }}, params_.operation);
    validateAliases();
    kernels_ = llaminar::v2::kernels::KernelFactory::createDeepSeekV4(params_.device_id);
    if (device().is_cpu())
    {
        if (const auto *gp = std::get_if<GroupedProjection>(&params_.operation))
        {
            grouped_scratch_ = std::make_unique<deepseek4::cpu_grouped_fast::Scratch>();
            deepseek4::cpu_grouped_fast::prepareScratch(
                *grouped_scratch_, params_.rows.capacity, gp->groups, gp->groupWidth, formatOf(*gp->weight.tensor), gp->rank);
        }
    }
}

void DeepSeekV4PrimitiveStage::validateAliases() const
{
    for (const auto &output : operands_)
        if (output.access == Access::Output)
            for (const auto &input : operands_)
                if (input.access == Access::Input && input.tensor == output.tensor)
                {
                    const bool overlaps = output.byteOffset < input.byteOffset + input.bytes() &&
                                          input.byteOffset < output.byteOffset + output.bytes();
                    if (!overlaps) continue;
                    const bool exact = input.byteOffset == output.byteOffset && input.bytes() == output.bytes();
                    require(exact && input.alias == AliasPolicy::ExactOutputAliasAllowed,
                            "forbids overlapping output and immutable input views");
                }
}

template <typename T, TensorType Type>
T *DeepSeekV4PrimitiveStage::pointer(ArenaBinding<Type> binding, Access access) const
{
    void *base = nullptr;
    if (device().is_gpu()) base = binding.tensor->gpu_data_ptr();
    else if (access == Access::Input) base = const_cast<void *>(binding.tensor->raw_data());
    else base = binding.tensor->raw_mutable_data();
    if (!base) throw std::logic_error("DeepSeekV4 stage requires already-bound authoritative operand storage");
    return reinterpret_cast<T *>(static_cast<std::byte *>(base) + binding.byteOffset);
}

deepseek4::RowExtent DeepSeekV4PrimitiveStage::rowExtent() const
{
    return {params_.rows.capacity, params_.rows.liveRows ? intInput(*params_.rows.liveRows) : nullptr};
}

void DeepSeekV4PrimitiveStage::bindServing(std::vector<ServingState> requests)
{
    const auto complete = [](const ServingCompressor &c) { return (c.section >= 0) == (c.kv && c.score); };
    if (!params_.device_id.is_cpu() || params_.rows.liveRows || requests.empty() ||
        static_cast<std::size_t>(params_.rows.capacity) % requests.size() != 0 ||
        !std::ranges::all_of(requests, [&](const auto &r) { return r.seat && r.ring && complete(r.main) && complete(r.indexer); }))
        throw std::invalid_argument("DeepSeek-V4 serving needs the complete state of every request and equal rows for each");
    serving_ = std::move(requests);
}

bool DeepSeekV4PrimitiveStage::execute(IDeviceContext *context)
{
    if (!context || context->deviceId() != device())
        throw std::invalid_argument("DeepSeekV4 stage requires the matching participant execution context");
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
    const auto f = [&](FloatBinding b) { return pointer<const float>(b, Access::Input); };
    const auto out = [&](FloatBinding b) { return pointer<float>(b, Access::Output); };
    const auto w32 = [&](ImmutableWeightBinding b) { return static_cast<const float *>(weightPointer(b.tensor)); };
    // Packed records travel in INT32 arena words; kernels address their bytes.
    const auto bytesIn = [&](IntBinding b) {
        return reinterpret_cast<const std::uint8_t *>(pointer<const std::int32_t>(b, Access::Input));
    };
    const auto bytesOut = [&](IntBinding b) {
        return reinterpret_cast<std::uint8_t *>(pointer<std::int32_t>(b, Access::Output));
    };
    const auto rows = rowExtent();
    // The rows of a serving step's requests follow each other, and every request has its own state.
    const auto eachRequest = [&](const auto &run) {
        if (serving_.empty()) return run(rows, std::size_t{0}, static_cast<const ServingState *>(nullptr));
        const auto count = static_cast<std::size_t>(rows.rows) / serving_.size();
        for (std::size_t i = 0; i < serving_.size(); ++i)
            run(deepseek4::RowExtent{static_cast<int>(count)}, i * count, &serving_[i]);
    };
    const auto compressorOf = [](const ServingState &request, const deepseek4::CompressorGeometry &geometry) -> const ServingCompressor & {
        return geometry.stream == deepseek4::CompressedStream::Indexer ? request.indexer : request.main;
    };
    const auto sectionOf = [](const ServingCompressor &compressor) {
        return PhysicalPagePool::FrameSection{static_cast<std::size_t>(compressor.section)};
    };
    std::visit(Overload{
        [&](const HCRead &a) {
            const deepseek4::HCReadArgs args{rows, a.hc, a.hidden, a.head, a.normEps, a.hcEps, a.sinkhornIters,
                f(a.trunk), f(a.mixes), w32(a.scale), w32(a.base), a.gain ? w32(*a.gain) : nullptr, a.outputEps,
                a.mixed ? out(*a.mixed) : nullptr, out(a.output), a.post ? out(*a.post) : nullptr,
                a.comb ? out(*a.comb) : nullptr};
#ifdef HAVE_CUDA
            if (params_.hcWork == Params::HCWork::NativeCounted)
                return deepseek4::cuda::recordCountedHCRead(args, stream);
#endif
            kernels_->hcRead(args, stream);
        },
        [&](const HCWrite &a) {
            const deepseek4::HCWriteArgs args{rows, a.hc, a.hidden, f(a.block), f(a.post), f(a.comb), f(a.trunk), out(a.output)};
#ifdef HAVE_CUDA
            if (params_.hcWork == Params::HCWork::NativeCounted)
                return deepseek4::cuda::recordCountedHCWrite(args, stream);
#endif
            kernels_->hcWrite(args, stream);
        },
        [&](const HCExpand &a) {
            deepseek4::PromptImageEmbedding operands;
            if (const auto &image = a.image)
                operands = {image->bankRows, image->mapRows, image->ids, intInput(image->tokens),
                            intInput(image->positions), f(image->bank), pointer<const std::int32_t>(image->map, Access::Input)};
            const deepseek4::HCExpandArgs args{rows, a.hc, a.hidden, f(a.input), out(a.output), operands};
#ifdef HAVE_CUDA
            if (params_.hcWork == Params::HCWork::NativeCounted)
                return deepseek4::cuda::recordCountedHCExpand(args, stream);
#endif
            kernels_->hcExpand(args, stream);
        },
        [&](const HeadNormRope &a) {
            kernels_->headNormRope({rows, a.heads, a.headDim, a.normalize, a.eps, a.gain ? w32(*a.gain) : nullptr,
                                    a.rope, a.inverse, a.quant, a.positions ? intInput(*a.positions) : nullptr,
                                    out(a.data)}, stream);
        },
        [&](const CompressorStore &a) {
            eachRequest([&](deepseek4::RowExtent extent, std::size_t first, const ServingState *request) {
                const auto *own = request ? &compressorOf(*request, a.geometry) : nullptr;
                const auto at = first * static_cast<std::size_t>(a.geometry.projectionWidth());
                kernels_->compressorStore({extent, a.geometry, intInput(a.positions) + first, f(a.kv) + at, f(a.score) + at,
                                           w32(a.ape), own ? own->kv : out(a.stateKV),
                                           own ? own->score : out(a.stateScore)}, stream);
            });
        },
        [&](const CompressorPool &a) {
            eachRequest([&](deepseek4::RowExtent extent, std::size_t first, const ServingState *request) {
                const auto *own = request ? &compressorOf(*request, a.geometry) : nullptr;
                const auto at = first * static_cast<std::size_t>(a.geometry.projectionWidth());
                CPUPagedRows pages{};
                if (own)
                {
                    if (::llaminar::v2::inLexicalWorkshare())
                    {
#pragma omp single copyprivate(pages)
                        {
                            pages = request->seat->openRows(sectionOf(*own));
                        }
                    }
                    else
                    {
                        pages = request->seat->openRows(sectionOf(*own));
                    }
                }
                const deepseek4::CompressorPoolArgs pool{extent, a.geometry, intInput(a.positions) + first, f(a.kv) + at,
                    f(a.score) + at, w32(a.ape), own ? own->kv : f(a.stateKV), own ? own->score : f(a.stateScore),
                    w32(a.gain), a.eps, a.rope, own ? nullptr : bytesOut(a.pool), own ? &pages : nullptr};
                if (a.carry == CompressorCarry::CommitOriginalDecodeRow)
                    kernels_->compressorCommitSingleRow(pool, out(a.stateKV), out(a.stateScore), stream);
                else
                    kernels_->compressorPool(pool, stream);
                if (own)
                {
                    OMP_SINGLE([&]() { request->seat->completeRows(sectionOf(*own)); });
                }
            });
        },
        [&](const RawStore &a) {
            eachRequest([&](deepseek4::RowExtent extent, std::size_t first, const ServingState *request) {
                kernels_->rawStore({extent, a.format, a.window, intInput(a.positions) + first,
                                    f(a.kv) + first * static_cast<std::size_t>(a.format.headDim),
                                    request ? reinterpret_cast<std::uint8_t *>(request->ring) : bytesOut(a.ring)}, stream);
            });
        },
        [&](const IndexerTopK &a) {
            eachRequest([&](deepseek4::RowExtent extent, std::size_t first, const ServingState *request) {
                const auto heads = static_cast<std::size_t>(a.heads);
                const auto pages = request ? request->seat->readRows(sectionOf(request->indexer)) : CPUPagedRows{};
                kernels_->indexerTopK({extent, a.heads, a.format, a.ratio, a.topK, a.poolRows, a.scoreRows,
                                       intInput(a.positions) + first,
                                       f(a.query) + first * heads * static_cast<std::size_t>(a.format.headDim),
                                       f(a.weights) + first * heads, a.weightScale, request ? nullptr : bytesIn(a.pool),
                                       out(a.scores),
                                       pointer<std::int32_t>(a.selected, Access::Output) + first * static_cast<std::size_t>(a.topK),
                                       0, 0, request ? &pages : nullptr}, stream);
            });
        },
        [&](const SparseAttention &a) {
            eachRequest([&](deepseek4::RowExtent extent, std::size_t first, const ServingState *request) {
                const auto dim = static_cast<std::size_t>(a.format.headDim);
                const auto at = first * static_cast<std::size_t>(a.heads) * dim;
                const bool paged = request && a.pool;
                const auto pages = paged ? request->seat->readRows(sectionOf(request->main)) : CPUPagedRows{};
                kernels_->sparseAttention({extent, a.heads, a.format, a.window, a.ratio, a.topK, a.access, a.scale, a.rope,
                    intInput(a.positions) + first, f(a.query) + at, f(a.chunkKV) + first * dim,
                    request ? reinterpret_cast<const std::uint8_t *>(request->ring) : bytesIn(a.rawRing),
                    a.pool && !paged ? bytesIn(*a.pool) : nullptr,
                    a.selected ? pointer<const std::int32_t>(*a.selected, Access::Input) + first * static_cast<std::size_t>(a.topK) : nullptr,
                    w32(a.sinks), out(a.output) + at, a.splitDecodePartial ? out(*a.splitDecodePartial) : nullptr,
                    a.splitDecodePartial ? deepseek4::kDeepSeekV4SparseAttentionChunks : 1,
                    a.tokens ? intInput(*a.tokens) + first : nullptr,
                    a.imageIds, 0, nullptr, paged ? &pages : nullptr, 0, {}, a.arithmetic}, stream);
            });
        },
        [&](const AdvanceSequenceFrontier &a) {
            // Exactly one device-resident frontier advance per forward, ordered
            // after the terminal layer on this stage's stream; no host count.
            if (!a.cache->advanceRecurrentSequenceState(a.layer, 1, rows.liveRows, rows.rows, stream))
                throw std::runtime_error("DeepSeekV4 stage: cache rejected the sequence frontier publication");
        },
        [&](const GroupedProjection &a) {
            const deepseek4::GroupedProjectionArgs args{rows, a.groups, a.rank, a.groupWidth, formatOf(*a.weight.tensor),
                                                        weightPointer(a.weight.tensor), f(a.input), out(a.output)};
            if (device().is_cpu() && grouped_scratch_ &&
                deepseek4::cpu_grouped_fast::execute(args, *grouped_scratch_))
                return;
            kernels_->groupedProjection(args, stream);
        },
        [&](const Route &a) {
            const int vocab = a.hashTable ? static_cast<int>(a.hashTable->tensor->rows()) : 0;
            kernels_->route({rows, a.experts, a.topK, a.routeScale, f(a.logits), a.bias ? w32(*a.bias) : nullptr,
                             a.hashTable ? static_cast<const std::int32_t *>(weightPointer(a.hashTable->tensor)) : nullptr,
                             vocab, a.tokens ? intInput(*a.tokens) : nullptr,
                             pointer<std::int32_t>(a.ids, Access::Output), out(a.weights)}, stream);
        }}, params_.operation);
    return true;
}

IComputeStage::CPURetainedTeamMode DeepSeekV4PrimitiveStage::cpuRetainedTeamMode() const noexcept
{
    if (!device().is_cpu())
        return CPURetainedTeamMode::None;
    if (std::holds_alternative<AdvanceSequenceFrontier>(params_.operation))
        return CPURetainedTeamMode::MasterSingle;
    return CPURetainedTeamMode::CollectiveTeam;
}

void DeepSeekV4PrimitiveStage::prepareForRetainedTeam(IDeviceContext *)
{
    if (!device().is_cpu())
        return;
    if (const auto *gp = std::get_if<GroupedProjection>(&params_.operation))
    {
        if (!grouped_scratch_)
            grouped_scratch_ = std::make_unique<deepseek4::cpu_grouped_fast::Scratch>();
        deepseek4::cpu_grouped_fast::prepareScratch(
            *grouped_scratch_, params_.rows.capacity, gp->groups, gp->groupWidth, formatOf(*gp->weight.tensor), gp->rank);
    }
}

bool DeepSeekV4PrimitiveStage::allowsZeroOutput() const
{
    return std::holds_alternative<CompressorStore>(params_.operation) ||
           std::holds_alternative<CompressorPool>(params_.operation) ||
           std::holds_alternative<RawStore>(params_.operation) ||
           std::holds_alternative<IndexerTopK>(params_.operation) ||
           std::holds_alternative<Route>(params_.operation) ||
           std::holds_alternative<AdvanceSequenceFrontier>(params_.operation);
}

ComputeStageType DeepSeekV4PrimitiveStage::type() const
{
    return std::visit(Overload{
        [](const HCRead &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const HCWrite &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const HCExpand &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const HeadNormRope &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const CompressorStore &) { return ComputeStageType::MODEL_STATE_UPDATE; },
        [](const CompressorPool &) { return ComputeStageType::MODEL_STATE_UPDATE; },
        [](const RawStore &) { return ComputeStageType::MODEL_STATE_UPDATE; },
        [](const IndexerTopK &) { return ComputeStageType::MODEL_ATTENTION; },
        [](const SparseAttention &) { return ComputeStageType::MODEL_ATTENTION; },
        [](const GroupedProjection &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const Route &) { return ComputeStageType::MODEL_COMPUTE; },
        [](const AdvanceSequenceFrontier &) { return ComputeStageType::MODEL_STATE_UPDATE; }}, params_.operation);
}

const char *DeepSeekV4PrimitiveStage::stageTypeName() const
{
    return std::visit(Overload{
        [](const HCRead &) { return "DEEPSEEK_V4_HC_READ"; },
        [](const HCWrite &) { return "DEEPSEEK_V4_HC_WRITE"; },
        [](const HCExpand &) { return "DEEPSEEK_V4_HC_EXPAND"; },
        [](const HeadNormRope &) { return "DEEPSEEK_V4_HEAD_NORM_ROPE"; },
        [](const CompressorStore &) { return "DEEPSEEK_V4_COMPRESSOR_STORE"; },
        [](const CompressorPool &) { return "DEEPSEEK_V4_COMPRESSOR_POOL"; },
        [](const RawStore &) { return "DEEPSEEK_V4_RAW_STORE"; },
        [](const IndexerTopK &) { return "DEEPSEEK_V4_INDEXER_TOPK"; },
        [](const SparseAttention &) { return "DEEPSEEK_V4_SPARSE_ATTENTION"; },
        [](const GroupedProjection &) { return "DEEPSEEK_V4_GROUPED_PROJECTION"; },
        [](const Route &) { return "DEEPSEEK_V4_ROUTE"; },
        [](const AdvanceSequenceFrontier &) { return "DEEPSEEK_V4_SEQUENCE_FRONTIER"; }}, params_.operation);
}

std::size_t DeepSeekV4PrimitiveStage::estimatedFlops() const
{
    const auto rows = static_cast<std::size_t>(params_.rows.capacity);
    return std::visit(Overload{
        [=](const HCRead &a) { return rows * a.hc * a.hidden * 4; },
        [=](const HCWrite &a) { return rows * a.hc * a.hidden * (2 * a.hc + 2); },
        [=](const HCExpand &) { return std::size_t{0}; },
        [=](const HeadNormRope &a) { return rows * a.heads * a.headDim * 4; },
        [=](const CompressorStore &a) { return rows * a.geometry.projectionWidth(); },
        [=](const CompressorPool &a) { return rows * a.geometry.headDim * 8; },
        [=](const RawStore &) { return std::size_t{0}; },
        [=](const IndexerTopK &a) { return rows * a.poolRows * a.heads * a.format.headDim * 2; },
        [=](const SparseAttention &a) { return rows * a.heads * (a.window + a.topK) * a.format.headDim * 4; },
        [=](const GroupedProjection &a) { return rows * a.groups * a.rank * a.groupWidth * 2; },
        [=](const Route &a) { return rows * a.experts * 8; },
        [=](const AdvanceSequenceFrontier &) { return std::size_t{0}; }}, params_.operation);
}

std::size_t DeepSeekV4PrimitiveStage::estimatedMemoryBytes() const
{
    std::size_t bytes = 0;
    for (const auto &operand : operands_) bytes += operand.bytes();
    for (const auto &weight : weights_) bytes += weight.tensor->size_bytes();
    for (const auto &input : native_inputs_) bytes += input.capacity * sizeof(std::int32_t);
    return bytes;
}

bool DeepSeekV4PrimitiveStage::supportsBackend(ComputeBackendType backend) const
{
    return (device().is_cpu() && backend == ComputeBackendType::CPU) ||
           (device().is_cuda() && backend == ComputeBackendType::GPU_CUDA) ||
           (device().is_rocm() && backend == ComputeBackendType::GPU_ROCM);
}

StageBufferContract DeepSeekV4PrimitiveStage::bufferContract() const
{
    StageBufferContract contract;
    for (const auto &operand : operands_)
    {
        const bool read = std::any_of(operands_.begin(), operands_.end(), [&](const auto &o) {
            return o.buffer == operand.buffer && o.access == Access::Input;
        });
        const bool write = std::any_of(operands_.begin(), operands_.end(), [&](const auto &o) {
            return o.buffer == operand.buffer && o.access == Access::Output;
        });
        const auto bound = [&](const auto &bindings) {
            return std::any_of(bindings.begin(), bindings.end(), [&](const auto &b) { return b.id == operand.buffer; });
        };
        const char *dtype = tensorTypeName(operand.dtype);
        if (read && write) { if (!bound(contract.inouts)) contract.addPreallocatedInOut(operand.buffer, dtype); }
        else if (read) { if (!bound(contract.inputs)) contract.addInput(operand.buffer, dtype); }
        else { if (!bound(contract.outputs)) contract.addOutput(operand.buffer, dtype); }
    }
    for (const auto &weight : weights_) contract.addWeight(const_cast<TensorBase *>(weight.tensor));
    return contract;
}

std::uint64_t DeepSeekV4PrimitiveStage::graphCaptureVariantSignature() const
{
    std::uint64_t h = 14695981039346656037ull;
    const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    const auto mixPtr = [&](const void *p) { mix(reinterpret_cast<std::uintptr_t>(p)); };
    const auto mixFloat = [&](float v) { mix(std::bit_cast<std::uint32_t>(v)); };
    const auto mixRope = [&](const deepseek4::RopePolicy &r) {
        mix(static_cast<std::uint64_t>(r.ropeDim));
        mix(r.yarn ? 1u : 0u);
        mixFloat(r.base);
        mixFloat(r.factor);
        mixFloat(r.rampLow);
        mixFloat(r.rampHigh);
    };
    const auto mixCompGeom = [&](const deepseek4::CompressorGeometry &g) {
        mix(static_cast<std::uint64_t>(g.ratio));
        mix(static_cast<std::uint64_t>(g.headDim));
        mix(static_cast<std::uint64_t>(g.poolRows));
        mix(static_cast<std::uint64_t>(g.stream));
        mix(static_cast<std::uint64_t>(g.ropeDim));
        mix(static_cast<std::uint64_t>(g.indexerStorage));
    };

    mix(0x445356345052494Dull);
    mix(static_cast<std::uint64_t>(device().type));
    mix(static_cast<std::uint64_t>(device().ordinal));
    mix(static_cast<std::uint64_t>(params_.rows.capacity));
    mix(params_.rows.liveRows.has_value() ? 1u : 0u);
    mix(static_cast<std::uint64_t>(params_.hcWork));
    mix(static_cast<std::uint64_t>(params_.operation.index()));

    for (const auto &operand : operands_)
    {
        mixPtr(operand.tensor);
        mix(static_cast<std::uint64_t>(operand.buffer));
        mix(static_cast<std::uint64_t>(operand.dtype));
        mix(operand.byteOffset);
        mix(operand.rows);
        mix(operand.columns);
        mix(static_cast<std::uint64_t>(operand.access));
        mix(static_cast<std::uint64_t>(operand.alias));
    }
    for (const auto &weight : weights_)
    {
        mixPtr(weight.tensor);
        mix(static_cast<std::uint64_t>(weight.tensor->native_type()));
        mix(weight.tensor->size_bytes());
    }
    for (const auto &input : native_inputs_)
    {
        mix(static_cast<std::uint64_t>(input.owner.type));
        mix(static_cast<std::uint64_t>(input.owner.ordinal));
        mixPtr(input.data);
        mix(input.capacity);
    }

    std::visit(Overload{
        [&](const HCRead &a) {
            mix(static_cast<std::uint64_t>(a.hc));
            mix(static_cast<std::uint64_t>(a.hidden));
            mix(a.head ? 1u : 0u);
            mix(static_cast<std::uint64_t>(a.sinkhornIters));
            mixFloat(a.normEps);
            mixFloat(a.hcEps);
            mixFloat(a.outputEps);
            mix(a.gain.has_value() ? 1u : 0u);
            mix(a.mixed.has_value() ? 1u : 0u);
            mix(a.post.has_value() ? 1u : 0u);
            mix(a.comb.has_value() ? 1u : 0u);
        },
        [&](const HCWrite &a) {
            mix(static_cast<std::uint64_t>(a.hc));
            mix(static_cast<std::uint64_t>(a.hidden));
        },
        [&](const HCExpand &a) {
            mix(static_cast<std::uint64_t>(a.hc));
            mix(static_cast<std::uint64_t>(a.hidden));
            mix(a.image.has_value() ? 1u : 0u);
            if (const auto &image = a.image)
            {
                mix(static_cast<std::uint64_t>(image->bankRows));
                mix(static_cast<std::uint64_t>(image->mapRows));
                mix(static_cast<std::uint64_t>(image->ids.base));
                mix(static_cast<std::uint64_t>(image->ids.count));
            }
        },
        [&](const HeadNormRope &a) {
            mix(static_cast<std::uint64_t>(a.heads));
            mix(static_cast<std::uint64_t>(a.headDim));
            mix(a.normalize ? 1u : 0u);
            mixFloat(a.eps);
            mix(a.gain.has_value() ? 1u : 0u);
            mixRope(a.rope);
            mix(a.inverse ? 1u : 0u);
            mix(static_cast<std::uint64_t>(a.quant));
            mix(a.positions.has_value() ? 1u : 0u);
        },
        [&](const CompressorStore &a) {
            mixCompGeom(a.geometry);
        },
        [&](const CompressorPool &a) {
            mixCompGeom(a.geometry);
            mixFloat(a.eps);
            mixRope(a.rope);
            mix(static_cast<std::uint64_t>(a.carry));
        },
        [&](const RawStore &a) {
            mix(static_cast<std::uint64_t>(a.format.headDim));
            mix(static_cast<std::uint64_t>(a.format.ropeDim));
            mix(static_cast<std::uint64_t>(a.window));
        },
        [&](const IndexerTopK &a) {
            mix(static_cast<std::uint64_t>(a.heads));
            mix(static_cast<std::uint64_t>(a.format.headDim));
            mix(static_cast<std::uint64_t>(a.format.storage));
            mix(static_cast<std::uint64_t>(a.ratio));
            mix(static_cast<std::uint64_t>(a.topK));
            mix(static_cast<std::uint64_t>(a.poolRows));
            mix(static_cast<std::uint64_t>(a.scoreRows));
            mixFloat(a.weightScale);
            mix(static_cast<std::uint64_t>(a.admittedContext));
        },
        [&](const SparseAttention &a) {
            mix(static_cast<std::uint64_t>(a.heads));
            mix(static_cast<std::uint64_t>(a.format.headDim));
            mix(static_cast<std::uint64_t>(a.format.ropeDim));
            mix(static_cast<std::uint64_t>(a.window));
            mix(static_cast<std::uint64_t>(a.ratio));
            mix(static_cast<std::uint64_t>(a.topK));
            mix(static_cast<std::uint64_t>(a.poolRows));
            mix(static_cast<std::uint64_t>(a.access));
            mixFloat(a.scale);
            mixRope(a.rope);
            mix(a.pool.has_value() ? 1u : 0u);
            mix(a.selected.has_value() ? 1u : 0u);
            mix(a.splitDecodePartial.has_value() ? 1u : 0u);
            mix(a.tokens.has_value() ? 1u : 0u);
            mix(static_cast<std::uint64_t>(a.imageIds.base));
            mix(static_cast<std::uint64_t>(a.imageIds.count));
            if (a.arithmetic != deepseek4::DeepSeekV4AttentionArithmetic::FixedFP32)
                mix(static_cast<std::uint64_t>(a.arithmetic));
        },
        [&](const AdvanceSequenceFrontier &a) {
            mixPtr(a.cache);
            mix(static_cast<std::uint64_t>(a.layer));
        },
        [&](const GroupedProjection &a) {
            mix(static_cast<std::uint64_t>(a.groups));
            mix(static_cast<std::uint64_t>(a.rank));
            mix(static_cast<std::uint64_t>(a.groupWidth));
        },
        [&](const Route &a) {
            mix(static_cast<std::uint64_t>(a.experts));
            mix(static_cast<std::uint64_t>(a.topK));
            mixFloat(a.routeScale);
            mix(a.bias.has_value() ? 1u : 0u);
            mix(a.hashTable.has_value() ? 1u : 0u);
            mix(a.tokens.has_value() ? 1u : 0u);
        }}, params_.operation);

    return h ? h : 1ull;
}

StageDumpInfo DeepSeekV4PrimitiveStage::buildDumpInfoImpl() const
{
    StageDumpInfo dump;
    for (const auto &operand : operands_)
    {
        const auto *base = static_cast<const std::byte *>(operand.tensor->raw_data());
        const void *data = base ? base + operand.byteOffset : nullptr;
        if (operand.access == Access::Input)
            dump.inputs.push_back({operand.name, data, operand.rows, operand.columns, tensorTypeName(operand.dtype), 4,
                                   operand.bytes(), operand.tensor, operand.byteOffset});
        else
            dump.outputs.push_back({operand.name, data, operand.rows, operand.columns, tensorTypeName(operand.dtype), 4,
                                    operand.bytes(), operand.tensor, {}, operand.byteOffset});
    }
    dump.addScalarInt("admitted_rows", params_.rows.capacity);
    dump.addScalarBool("device_counted_rows", params_.rows.liveRows.has_value());
    return dump;
}
} // namespace llaminar2
