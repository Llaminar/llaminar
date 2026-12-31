/**
 * @file DeepSeekV41StreamStage.cpp
 * @brief Bind and run the residual stream operations.
 */
#include "DeepSeekV41StreamStage.h"

#include "../CPULMHeadShadowScreen.h"
#include "../../../../kernels/KernelFactory.h"
#include "../../../../tensors/Tensors.h"
#include "../../../../utils/OpenMPUtils.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
constexpr int kStreams = DeepSeekV41Config::kHCMult, kMix = (2 + kStreams) * kStreams;
std::size_t count(int a, int b = 1) { return static_cast<std::size_t>(a) * static_cast<std::size_t>(b); }
template <class... Functions> struct Overload : Functions... { using Functions::operator()...; };
template <class... Functions> Overload(Functions...) -> Overload<Functions...>;
} // namespace

DeepSeekV41StreamStage::DeepSeekV41StreamStage(Params params)
    : DeepSeekV41Stage(params.device, *params.arena, params.store), params_(std::move(params)),
      shared_(llaminar::v2::kernels::KernelFactory::createDeepSeekV4(params_.device))
{
    if (!params_.model || params_.rows <= 0 || params_.rows > params_.chunkRows)
        throw std::invalid_argument("DeepSeek-V4.1 stream stage needs its model and rows of the chunk");
    const auto &m = *params_.model;
    const auto rows = count(params_.rows), hidden = count(m.hidden), width = count(kStreams, m.hidden);
    const auto first = count(params_.chunkRows - params_.rows);
    identify(static_cast<std::uint64_t>(params_.operation.index()));
    identify(static_cast<std::uint64_t>(m.sinkhornIters));
    identify(m.normEps);
    identify(m.hcEps);
    const auto streams = [&](Access access) { trunk_ = f32(BufferId::HIDDEN_STATE, rows, width, access, "streams", first * width); };
    const auto readWeights = [&](Access access) { pre_ = f32(BufferId::DSV41_PRE, rows, kStreams, access, "read_weights", first * kStreams); };
    const auto writeOperands = [&](Access weights) {
        block_ = f32(BufferId::ATTN_PROJ, rows, hidden, Access::Read, "block");
        post_ = f32(BufferId::DSV41_POST, rows, kStreams, weights, "write_weights");
        comb_ = f32(BufferId::DSV41_COMB, rows, kStreams * kStreams, weights, "stream_mixing");
    };
    std::visit(Overload{
        [&](const Expand &) {
            normalized_ = f32(BufferId::NORMALIZED, rows, hidden, Access::Read, "embedding", first * hidden);
            streams(Access::Write);
            readWeights(Access::Write);
        },
        [&](const EnterFFN &a) {
            streams(Access::ReadWrite);
            readWeights(Access::ReadWrite);
            writeOperands(Access::ReadWrite);
            normalized_ = f32(BufferId::NORMALIZED, rows, hidden, Access::Write, "stream_read");
            norm_ = gain(a.norm, hidden, "ffn_norm");
            mix_ = gain(a.mixer.fn.weight, kMix * width, "hc_ffn_fn");
            mixes_ = f32(BufferId::DSV41_SCRATCH, rows, kMix, Access::Write, "mixes", a.mixes);
            scale_ = gain(a.mixer.scale.weight, 3, "hc_ffn_scale");
            base_ = gain(a.mixer.base.weight, kMix, "hc_ffn_base");
        },
        [&](const WriteFFN &) {
            streams(Access::ReadWrite);
            writeOperands(Access::Read);
        },
        [&](const ReadHead &a) {
            streams(Access::Read);
            readWeights(Access::Read);
            normalized_ = f32(BufferId::NORMALIZED, rows, hidden, Access::Write, "head_input", first * hidden);
            norm_ = gain(a.norm, hidden, "output_norm");
        }}, params_.operation);
}

bool DeepSeekV41StreamStage::execute(IDeviceContext *context)
{
    requireContext(context);
    const auto &m = *params_.model;
    const int rows = params_.rows, hidden = m.hidden;
    const auto write = [&] {
        shared_->hcWrite({.extent = {rows}, .hidden = hidden, .block = block_, .post = post_, .comb = comb_, .trunk = trunk_, .output = trunk_}, nullptr);
    };
    const auto read = [&] {
        deepseek41::cpuHCRead({.rows = rows, .hidden = hidden, .eps = m.normEps, .trunk = trunk_, .pre = pre_, .gain = norm_, .output = normalized_});
    };
    std::visit(Overload{
        [&](const Expand &) {
            const auto work = [&] {
#pragma omp for schedule(static)
                for (int r = 0; r < rows; ++r)
                {
                    for (int s = 0; s < kStreams; ++s) std::copy_n(normalized_ + count(r, hidden), hidden, trunk_ + count(r, kStreams * hidden) + count(s, hidden));
                    float *const pre = pre_ + count(r, kStreams);
                    for (int s = 0; s < kStreams; ++s) pre[s] = s == 0 ? 1.0f : 0.0f;
                }
            };
            OMP_WORKSHARE_REGION(work);
        },
        [&](const EnterFFN &) {
            write();
            read();
            deepseek41::cpuHCMix({.rows = rows, .hidden = hidden, .sinkhornIters = m.sinkhornIters, .normEps = m.normEps, .hcEps = m.hcEps, .trunk = trunk_,
                                  .weight = mix_, .mixes = mixes_, .scale = scale_, .base = base_, .nextPre = pre_, .post = post_, .comb = comb_});
        },
        [&](const WriteFFN &) { write(); },
        [&](const ReadHead &) { read(); }}, params_.operation);
    observe(nullptr);
    return true;
}

WorkspaceRequirements DeepSeekV41StreamStage::getWorkspaceRequirements(int m, int n, int k) const
{
    auto requirements = DeepSeekV41Stage::getWorkspaceRequirements(m, n, k);
    if (std::holds_alternative<Expand>(params_.operation) && params_.device.is_cpu())
        requirements.merge(cpu::lm_head_shadow::terminalWorkspaceRequirements(params_.model->vocab, /*screened=*/false, /*shortlist=*/false));
    return requirements;
}

ComputeStageType DeepSeekV41StreamStage::type() const
{
    return std::visit(Overload{
        [](const Expand &) { return ComputeStageType::DEEPSEEK_V41_STREAM_EXPAND; },
        [](const EnterFFN &) { return ComputeStageType::DEEPSEEK_V41_ENTER_FFN; },
        [](const WriteFFN &) { return ComputeStageType::DEEPSEEK_V41_WRITE_FFN; },
        [](const ReadHead &) { return ComputeStageType::DEEPSEEK_V41_HEAD_READ; }}, params_.operation);
}

std::size_t DeepSeekV41StreamStage::estimatedFlops() const
{
    const auto values = count(params_.rows, kStreams * params_.model->hidden);
    return std::visit(Overload{
        [&](const Expand &) { return std::size_t{0}; },
        [&](const EnterFFN &) { return values * (2 * kStreams + 2 + 4 + 2 * kMix); },
        [&](const WriteFFN &) { return values * (2 * kStreams + 2); },
        [&](const ReadHead &) { return values * 4; }}, params_.operation);
}
} // namespace llaminar2
