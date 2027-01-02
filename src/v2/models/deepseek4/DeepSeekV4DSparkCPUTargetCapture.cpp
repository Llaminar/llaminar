/**
 * @file DeepSeekV4DSparkCPUTargetCapture.cpp
 * @brief Capture the exact manifested feature slice without owning target state or copying the trunk.
 */
#include "DeepSeekV4DSparkCPUTargetCapture.h"
#include "DeepSeekV4BufferId.h"

#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "tensors/Tensors.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Report a broken original binding without selecting another capture route. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU target HC capture: ") + why);
}

/** @brief Check an original contiguous FP32 tensor and sufficient row prefix. */
void requireRoot(const FloatBinding &b, DeviceId device, int rows, std::size_t width)
{
    require(b.tensor && b.tensor->home_device() == device && b.tensor->raw_data() && isValidBufferId(b.buffer) &&
        b.tensor->native_type() == TensorType::FP32 && b.byteOffset == 0 && b.tensor->shape().size() == 2 &&
        b.tensor->shape()[0] >= static_cast<std::size_t>(rows) && b.tensor->shape()[1] == width &&
        static_cast<std::size_t>(rows) <= b.tensor->size_bytes() / sizeof(float) / width,
        "typed root differs from its original CPU row extent or stride");
}

/** @brief Retain two disjoint native views and exactly one optional original prefill count. */
class TargetHCTap final : public IComputeStage
{
public:
    /** @brief Pin immutable CPU geometry, the exact source extent and tape destination. */
    TargetHCTap(DeviceId device, int sourceRows, int retainedRows, int hc, int hidden, int captures, int ordinal,
        FloatBinding trunk, FloatBinding capture, std::optional<NativeIntInput> count, bool wholeResidual)
        : IComputeStage(device), args_{.rows = retainedRows, .hc = hc, .hidden = hidden, .captures = captures, .capture = ordinal,
            .trunk = nullptr, .output = nullptr}, sourceRows_(sourceRows), wholeResidual_(wholeResidual), count_(count), trunk_(trunk), capture_(capture),
          storage_(device, std::array{trunk.tensor, capture.tensor})
    { storage_.seal(); }

    /** @return HC capture runs inside the retained OpenMP team on CPU. */
    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
    { return device().is_cpu() ? CPURetainedTeamMode::CollectiveTeam : CPURetainedTeamMode::None; }

    /** @brief Select the exact live suffix or fixed rows and publish only this layer's feature columns. */
    bool execute(IDeviceContext *context) override
    {
        if (!ensureContext(context, "DeepSeek-V4 CPU target HC capture")) return false;
        storage_.validate();
        const int live = count_ ? *count_->data : sourceRows_;
        require(live >= 0 && live <= sourceRows_, "original prefill live count exceeds its bound");
        auto args = args_;
        args.rows = std::min(live, args.rows);
        if (!args.rows) return true;
        const auto skip = static_cast<std::size_t>(live - args.rows) * args.hc * args.hidden;
        args.trunk = static_cast<const float *>(trunk_.tensor->raw_data()) + skip;
        args.output = static_cast<float *>(capture_.tensor->raw_mutable_data());
        // NextN continues all residual streams; DSpark reads their mean.
        if (wholeResidual_)
        {
            const std::size_t total = static_cast<std::size_t>(args.rows) * args.hc * args.hidden;
            auto copy_work = [&]() {
#pragma omp for schedule(static)
                for (std::size_t i = 0; i < total; ++i)
                    args.output[i] = args.trunk[i];
            };
            OMP_WORKSHARE_REGION(copy_work);
        }
        else runCPUDeepSeekV4DSparkHCCapture(args);
        return true;
    }
    /** @return Participant-local capture/prepare stage category. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable stage tag independent of request and layer values. */
    std::string name() const override { return "dspark_target_cpu_hc_capture"; }
    /** @return Only the original CPU participant may execute this tape write. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::CPU; }
    /** @return Read-only original trunk and the existing partial tape publication. */
    StageBufferContract bufferContract() const override
    { return StageBufferContract::build().addInput(trunk_.buffer, "FP32").addPreallocatedOutput(capture_.buffer, "FP32"); }
    /** @return Complete immutable addresses and geometry, excluding the live count value. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = 0x4453504b48435401ULL;
        const auto mix = [&](std::uint64_t x) { h = (h ^ x) * 1099511628211ULL; };
        mix(storage_.preparedIdentity());
        mix(static_cast<std::uint64_t>(trunk_.buffer)); mix(static_cast<std::uint64_t>(capture_.buffer));
        mix(args_.rows); mix(args_.hc); mix(args_.hidden); mix(args_.captures); mix(args_.capture); mix(sourceRows_); mix(wholeResidual_);
        mix(reinterpret_cast<std::uintptr_t>(count_ ? count_->data : nullptr));
        return h ? h : 1;
    }
    /** @return A sparse tape may legitimately contain zeros. */
    bool allowsZeroOutput() const override { return true; }
protected:
    /** @return Only static tape geometry. */
    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo result;
        result.addScalarInt("capture_ordinal", args_.capture);
        result.addScalarInt("capture_rows", args_.rows);
        return result;
    }
private:
    DSparkHCCaptureArgs args_;
    int sourceRows_;
    bool wholeResidual_; ///< Copy every stream instead of their mean.
    std::optional<NativeIntInput> count_; ///< Borrowed exact original producer, not a second row authority.
    FloatBinding trunk_, capture_;
    PreparedStorage storage_;
};
} // namespace

std::string appendDSparkCPUTargetHCCapture(ComputeGraph &graph, int layer,
    const DeepSeekV4DrafterManifest &manifest, DeviceId device, int rows, int hc, DSparkCPUCaptureRows retention,
    FloatBinding trunk, FloatBinding capture, std::optional<NativeIntInput> count)
{
    const auto layers = manifest.targetLayers();
    const auto it = std::ranges::lower_bound(layers, layer);
    const auto terminal = graph.terminalNode();
    if (it == layers.end() || *it != layer) return terminal;
    const auto *producer = graph.getNode(terminal);
    const int hidden = manifest.hidden();
    require(producer && producer->device == device && device.is_cpu() && device.is_valid() && rows > 0 && hc > 0 &&
        hidden > 0 && static_cast<std::size_t>(hc) <= std::numeric_limits<std::size_t>::max() / hidden,
        "missing original FFN producer or invalid CPU extent");
    require(!count || (retention == DSparkCPUCaptureRows::CommittedSuffix && count->owner == device && count->data &&
        count->capacity == 1 && reinterpret_cast<std::uintptr_t>(count->data) % alignof(std::int32_t) == 0),
        "counted capture must borrow exactly the original CPU prefill cell");
    const int kept = retention == DSparkCPUCaptureRows::CommittedSuffix ? std::min(rows, manifest.captureRows()) : rows;
    requireRoot(trunk, device, rows, static_cast<std::size_t>(hc) * hidden);
    requireRoot(capture, device, kept, manifest.captureWidth());
    require(trunk.buffer != capture.buffer && trunk.tensor != capture.tensor && capture.buffer == deepseek4::DSPARK_CONTEXT_CAPTURE,
        "HC tape must write only its original disjoint capture root");
    const auto name = "layer" + std::to_string(layer) + "_dspark_cpu_hc_capture";
    graph.addNode(name, std::make_unique<TargetHCTap>(device, rows, kept, hc, hidden, static_cast<int>(layers.size()),
        static_cast<int>(it - layers.begin()), trunk, capture, count,
        manifest.method() == DrafterMethod::LearnedNextN), device);
    graph.addDependency(name, terminal);
    graph.setTerminalNode(name);
    return name;
}
} // namespace llaminar2::deepseek4
