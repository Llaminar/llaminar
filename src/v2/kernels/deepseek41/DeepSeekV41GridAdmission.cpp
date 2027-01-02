/**
 * @file DeepSeekV41GridAdmission.cpp
 * @brief Device-free admission of the DeepSeek-V4.1 GPU grids and their backend selection.
 */
#include "DeepSeekV41Grids.h"

#include "collective/PeerPushBank.h"
#include "tensors/TensorKernels.h"
#include "tensors/Tensors.h"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2::deepseek41
{
namespace
{
[[noreturn]] void refuse(const std::string &message) { throw std::invalid_argument("DeepSeek-V4.1 GPU grid: " + message); }

using Operand = std::pair<const char *, const void *>;
using Matrix = std::pair<const char *, const GridMatrix *>;

/** @brief Vector loads read sixteen bytes; a GPU traps on any other address. */
void require(std::initializer_list<Operand> operands, std::size_t alignment)
{
    for (const auto &[name, address] : operands)
    {
        if (!address) refuse(std::string(name) + " is not bound");
        if (reinterpret_cast<std::uintptr_t>(address) % alignment) refuse(std::string(name) + " is not aligned to " + std::to_string(alignment) + " bytes");
    }
}
void requireMatrices(std::initializer_list<Matrix> matrices)
{
    for (const auto &[name, matrix] : matrices)
    {
        if (!*matrix) refuse(std::string(name) + " is not bound");
        if (matrix->format == MatrixFormat::Q8Blocks) refuse(std::string(name) + " needs prepared Q8_0 planes");
        require({{name, matrix->values}}, 16);
        if (matrix->format == MatrixFormat::Q8Planes) require({{name, matrix->scales}}, 2);
    }
}
void requireNone(bool condition, const char *role, const char *kind)
{
    if (!condition) refuse(std::string(role) + " has no use in a " + kind + " layer");
}
void requireExtents(const LiveExtents &extents)
{
    require({{"positions", extents.position}}, 4);
    if (extents.capacity <= 0) refuse("a grid needs a capacity of at least one row");
    if (!extents.chunk && (extents.capacity != 1 || extents.rows || extents.rowsAfter)) refuse("a decode step has exactly one row");
    for (const auto *words : {extents.rows, extents.rowsAfter})
        if (reinterpret_cast<std::uintptr_t>(words) % 4) refuse("a row count is not aligned to 4 bytes");
    if (extents.inputLimit < 0 || extents.queryLimit < 0 || (extents.inputLimit > 0 && (extents.queryLimit == 0 || extents.queryLimit > extents.inputLimit)))
        refuse("the queries of a layer must be among its inputs");
}
void requirePeer(const PeerSum &sum)
{
    const auto &b = sum.peer;
    if (!sum)
    {
        if (sum.partial || b.endpoints) refuse("the other card has no bank");
        return;
    }
    if (!b.endpoints || !b.abort || b.layout.participants != PeerPushBank::participants || b.rank < 0 || b.rank >= b.layout.participants)
        refuse("the sums of two cards need a prepared peer push between exactly these two");
    require({{"bank of the other card's results", sum.bank}, {"part of the other card", sum.partial}}, 16);
}
void requireMixer(const GridMixer &m, float normEps, float hcEps, int iterations)
{
    require({{"mixer matrix", m.weight}, {"mixer products", m.products}}, 16);
    require({{"mixer scale", m.scale}, {"mixer base", m.base}, {"read weights", m.pre}, {"write weights", m.post}, {"stream mixing", m.comb}}, 4);
    if (!(normEps >= 0) || !(hcEps >= 0) || iterations <= 0) refuse("mixer policy is invalid");
}
} // namespace

GridGeometry admitGridGeometry(const GridShape &shape)
{
    if (shape == GridShape::of<ReleaseGeometry>()) return GridGeometry::Release;
    if (shape == GridShape::of<TinyGeometry>()) return GridGeometry::Tiny;
    constexpr auto release = GridShape::of<ReleaseGeometry>();
    constexpr std::pair<const char *, int GridShape::*> dimensions[]{
        {"hidden", &GridShape::hidden}, {"heads", &GridShape::heads}, {"head width", &GridShape::headDim}, {"rotary width", &GridShape::ropeDim},
        {"query rank", &GridShape::queryRank}, {"output groups", &GridShape::outputGroups}, {"output rank", &GridShape::outputRank}, {"window", &GridShape::window},
        {"index heads", &GridShape::indexHeads}, {"index width", &GridShape::indexDim}, {"shortlist", &GridShape::topK},
        {"candidate blocks", &GridShape::candidateBlocks}, {"candidate block size", &GridShape::candidateBlockSize}, {"experts", &GridShape::experts},
        {"routes", &GridShape::routes}, {"expert width", &GridShape::expertWidth}, {"n-gram row width", &GridShape::engramInputs}};
    for (const auto &[name, member] : dimensions)
        if (shape.*member != release.*member)
            refuse(std::string("no grid is compiled for ") + name + " " + std::to_string(shape.*member) + "; the released model has " + std::to_string(release.*member));
    refuse("no grid is compiled for this geometry");
}

MatrixFormat admitDenseFormat(std::string_view tensor, TensorType type, bool grouped)
{
    switch (type)
    {
    case TensorType::FP32: return MatrixFormat::FP32;
    case TensorType::BF16: return MatrixFormat::BF16;
    case TensorType::Q8_0: return grouped ? MatrixFormat::Q8Blocks : MatrixFormat::Q8Planes;
    default: refuse(std::string(tensor) + " is " + tensorTypeName(type) + "; dense matrices need FP32, BF16 or Q8_0");
    }
}

MatrixFormat admitTableFormat(std::string_view tensor, TensorType type)
{
    if (type != TensorType::FP32 && type != TensorType::BF16 && type != TensorType::Q8_0)
        refuse(std::string(tensor) + " is " + tensorTypeName(type) + "; the n-gram table needs FP32, BF16 or Q8_0");
    return admitDenseFormat(tensor, type, true);
}

void admitExpertFormat(std::string_view tensor, TensorType type)
{
    if (type != TensorType::MXFP4) refuse(std::string(tensor) + " is " + tensorTypeName(type) + "; routed experts need MXFP4");
}

void admitPreGrid(const PreGridArguments &a)
{
    requireExtents(a.extents);
    require({{"streams", a.trunk}, {"stream read", a.normalized}}, 16);
    require({{"read gain", a.normGain}, {"read weights", a.mixer.pre}}, 4);
    const auto &p = a.prologue;
    if (p.embedding)
    {
        require({{"embedding", p.embedding}}, 4);
        if (p.slots || p.shared) refuse("the first layer has no previous FFN");
    }
    else
        require({{"route outputs", p.slots}, {"shared expert output", p.shared}, {"FFN write weights", p.post},
                 {"FFN stream mixing", p.comb}}, 4);
    requirePeer(a.peer);
    if (a.kind == PreGridKind::Head) return;

    requireMixer(a.mixer, a.normEps, a.hcEps, a.sinkhornIters);
    if (a.engram)
    {
        requireMatrices({{"engram_kv", &a.engram}});
        require({{"n-gram rows", a.engramRows}, {"n-gram projection", a.engramProjected}}, 16);
        require({{"n-gram table rows", a.engramNative}}, 4);
        if (a.engramNativeStride == 0 || a.engramNativeStride % 4) refuse("the n-gram table rows of one token need whole aligned words");
        if (a.engramTable != MatrixFormat::FP32 && a.engramTable != MatrixFormat::BF16 && a.engramTable != MatrixFormat::Q8Blocks)
            refuse("n-gram table rows need FP32, BF16 or Q8_0");
        require({{"engram_gate", a.engramWeight}}, 4);
        if (a.extents.inputLimit) refuse("n-gram layers behind the last KV source are not supported");
    }
    requireMatrices({{"attn_kv", &a.windowKV}, {"attn_q_a", &a.queryDown}, {"attn_q_b", &a.queryUp}, {"attn_output_b", &a.outputUp}});
    if (!a.outputDown || a.outputDown.format == MatrixFormat::Q8Planes) refuse("attn_output_a needs FP32, BF16 or the published Q8_0 blocks");
    require({{"attn_output_a", a.outputDown.values}}, a.outputDown.format == MatrixFormat::Q8Blocks ? 2 : 16);
    require({{"window KV", a.kv}, {"window ring", a.ring}, {"query rank row", a.queryLow}, {"query", a.query}, {"attention output", a.attended},
             {"output rank row", a.outputLow}, {"attention partial", a.output}, {"attention weights", a.attentionWeights}}, 16);
    require({{"attn_kv_a_norm", a.kvGain}, {"attn_q_a_norm", a.queryGain}, {"attn_sinks", a.sinks}}, 4);
    if (a.attentionRows <= 0) refuse("attention needs scratch for at least one row");

    const bool owns = a.kind == PreGridKind::Source, selects = owns || a.kind == PreGridKind::Select;
    if (a.kind == PreGridKind::Window)
    {
        requireNone(a.ratio == 0 && !a.kvPool && !a.shortlist, "compressed KV", "window");
        return;
    }
    if ((a.ratio != 1 && a.ratio != 2) || a.poolRows <= 0) refuse("compressed KV needs ratio 1 or 2 and a pool");
    require({{"compressed KV", a.kvPool}}, 16);
    require({{"shortlist", a.shortlist}}, 4);
    if (owns)
    {
        requireMatrices({{"attn_compressor_kv", &a.compressorKV}, {"indexer.attn_k", &a.indexKey}});
        require({{"compressor KV", a.compressorKVRow}, {"latent", a.latent}, {"index key", a.indexKeyRow}}, 16);
        require({{"attn_compressor_norm", a.latentGain}, {"indexer.k_norm", a.indexKeyGain}}, 4);
        if (a.ratio > 1)
        {
            requireMatrices({{"attn_compressor_gate", &a.compressorScore}});
            require({{"compressor score", a.compressorScoreRow}, {"KV carry", a.carryKV}, {"score carry", a.carryScore}}, 4);
        }
        else requireNone(!a.compressorScore, "attn_compressor_gate", "ratio 1");
    }
    else requireNone(!a.compressorKV && !a.compressorScore && !a.indexKey, "a compressor", selects ? "selecting" : "reusing");
    if (selects)
    {
        requireMatrices({{"indexer.attn_q_b", &a.indexQuery}, {"indexer.proj", &a.indexWeights}});
        require({{"index query", a.indexQueryRow}}, 16);
        require({{"index keys", a.indexPool}, {"index weights", a.indexWeightRow}, {"scores", a.scores}}, 4);
        if (!a.extents.chunk) require({{"selection counts", a.selection}}, 4);
        else if (a.scoreRows <= 0 || a.scoreStride < a.poolRows) refuse("a chunk needs score scratch for whole rows");
        if (a.candidateUse != CandidateUse::None) require({{"candidates", a.candidates}}, 4);
        if (a.candidateUse == CandidateUse::Publish)
        {
            if (!owns) refuse("only a KV source publishes candidate blocks");
            require({{"block scores", a.blockScores}}, 4);
            if (a.extents.chunk && a.blockStride <= 0) refuse("a chunk needs block score scratch for whole rows");
        }
    }
    else requireNone(!a.indexQuery && !a.indexWeights && a.candidateUse == CandidateUse::None, "an index query", "reusing");
}

namespace
{
void admitHostedExperts(const PostGridArguments &a)
{
    const auto &d = a.hosted.dispatch;
    const auto &r = a.hosted.returned;
    if (!d.valid() || !r.valid() || r.metadataOnly()) refuse("the tickets of the experts on the CPU are incomplete");
    if (d.hidden.capacity != a.extents.capacity || r.d_model != d.hidden.width || r.route_capacity != static_cast<std::size_t>(d.hidden.capacity) * static_cast<std::size_t>(d.routes.top_k))
        refuse("the tickets of the experts on the CPU have another shape than the grid");
    require({{"rows for the CPU", d.hidden.destination}, {"outputs of the CPU", r.compact_preweighted_contributions_fp32}, {"route outputs", a.slots}}, 16);
    require({{"returned outputs", a.hostedEntries}}, 4);
}
void admitExpertLanes(const PostGridArguments &a)
{
    if (a.laneCount < 0 || a.laneCount > kMaxExpertLanes) refuse("experts lie on the CPUs of " + std::to_string(a.laneCount) + " other ranks; the grid has room for " + std::to_string(kMaxExpertLanes));
    if (a.laneCount) require({{"row places of the lanes", a.laneOffsets}}, 4);
    for (int l = 0; l < a.laneCount; ++l)
    {
        const auto &d = a.lanes[l].dispatch;
        const auto &r = a.lanes[l].returned;
        if (!d.placement.valid() || !d.packet.valid() || !d.control || !d.grant || d.target_participant_id < 0 || d.joint_route_target.enabled() || !r.returned.valid() || !r.grant ||
            !a.lanes[l].release.valid() || !a.lanes[l].arrival.valid())
            refuse("a lane to the CPU of another rank is incomplete");
        if (d.physical_rows != a.extents.capacity || d.packet.d_model != r.returned.d_model || (d.prefill_wire_policy != MoEOverlayActivationPrefillWirePolicy::FP32Canonical && d.prefill_wire_policy != MoEOverlayActivationPrefillWirePolicy::ExactQ8DispatchAllRoles))
            refuse("a lane to the CPU of another rank has another shape or encoding than the grid");
        require({{"rows of a lane", d.packet.hidden_rows_fp32}, {"outputs of a lane", r.returned.canonical_route_contributions_fp32}, {"route outputs", a.slots}}, 16);
    }
}
} // namespace

void admitPostGrid(const PostGridArguments &a)
{
    requireExtents(a.extents);
    requirePeer(a.peer);
    requireMixer(a.mixer, a.normEps, a.hcEps, a.sinkhornIters);
    require({{"streams", a.trunk}, {"stream read", a.normalized}, {"expert input codes", a.inputCodes}, {"expert activation codes", a.activationCodes},
             {"shared Gate row", a.sharedGateRow}, {"shared Up row", a.sharedUpRow}}, 16);
    require({{"attention output", a.attention}, {"attention write weights", a.attentionPost}, {"attention stream mixing", a.attentionComb},
             {"ffn_norm", a.normGain}, {"exp_probs_b", a.routerBias}, {"router logits", a.routerLogits}, {"route ids", a.routeIds},
             {"route weights", a.routeWeights}, {"expert input scales", a.inputScales}, {"expert activation scales", a.activationScales},
             {"route outputs", a.slots}, {"shared expert output", a.shared}}, 4);
    require({{"expert placement", a.runtime}}, 8);
    if (!a.extents.chunk)
    {
        require({{"selected experts", a.experts}}, 8);
        require({{"routes of this card", a.localRoutes}}, 4);
    }
    else require({{"expert row sets", a.expertRows}, {"expert offsets", a.expertFirst}, {"route order", a.routeOrder}}, 4);
    if (a.hosted) admitHostedExperts(a);
    admitExpertLanes(a);
    requireMatrices({{"ffn_gate_inp", &a.router}, {"ffn_gate_shexp", &a.sharedGate}, {"ffn_up_shexp", &a.sharedUp}, {"ffn_down_shexp", &a.sharedDown}});
    if (!(a.routeScale > 0) || !(a.routedLimit >= 0) || !(a.sharedLimit >= 0)) refuse("route scale and operand limits are invalid");
    if (a.extents.inputLimit != a.extents.queryLimit) refuse("a post grid reads and writes the same rows");
}

#if defined(HAVE_CUDA)
std::shared_ptr<IChunkSizing> prepareCUDAChunkSizing(DeviceId device, const ChunkExtentWords &words);
std::unique_ptr<const IGridProgram> prepareCUDAPreGrid(DeviceId device, GridGeometry geometry, const PreGridArguments &arguments);
std::unique_ptr<const IGridProgram> prepareCUDAPostGrid(DeviceId device, GridGeometry geometry, const PostGridArguments &arguments);
#endif

std::unique_ptr<const IGridProgram> preparePreGrid(DeviceId device, [[maybe_unused]] GridGeometry geometry, const PreGridArguments &arguments)
{
    admitPreGrid(arguments);
#if defined(HAVE_CUDA)
    if (device.is_cuda()) return prepareCUDAPreGrid(device, geometry, arguments);
#endif
    refuse("no grid exists for " + device.to_string());
}

std::unique_ptr<const IGridProgram> preparePostGrid(DeviceId device, [[maybe_unused]] GridGeometry geometry, const PostGridArguments &arguments)
{
    admitPostGrid(arguments);
#if defined(HAVE_CUDA)
    if (device.is_cuda()) return prepareCUDAPostGrid(device, geometry, arguments);
#endif
    refuse("no grid exists for " + device.to_string());
}

std::shared_ptr<IChunkSizing> prepareChunkSizing(DeviceId device, const ChunkExtentWords &words)
{
    require({{"positions", words.position}}, 4);
    if (words.capacity <= 0 || words.nextCapacity < 0) refuse("a chunk needs a capacity of at least one row");
    if (!words.requestRows != !words.requestPosition) refuse("the submitted prompt needs its first position and its length");
    if (words.requestRows && !words.rowsAfter) refuse("the rows behind the chunk have no place");
#if defined(HAVE_CUDA)
    if (device.is_cuda()) return prepareCUDAChunkSizing(device, words);
#endif
    refuse("no backend sizes the launches of a chunk on " + device.to_string());
}
} // namespace llaminar2::deepseek41
