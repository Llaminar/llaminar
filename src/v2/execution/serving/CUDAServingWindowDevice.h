/**
 * @file CUDAServingWindowDevice.h
 * @brief The device memory and the captured window of a serving session on one CUDA GPU.
 *
 * Construction allocates everything and captures one graph: open, a loop of { next, one of the bodies with its
 * sampler, after }, close. A window is one launch of that graph. Nothing is allocated, captured or waited for while it
 * runs. The host uploads its orders before the launch and reads one report after it.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/serving/GPUServingCodecTables.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingSession.h"
#include "execution/serving/ServingBodySource.h"
#include "kernels/common/PagedBodyRecorder.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
class GPUServingRecurrentStateBank;
class IGPUGraphCapture;
class IWorkerGPUContext;
class PhysicalMemoryAuthority;

class CUDAServingWindowDevice final : public IServingWindowDevice
{
public:
    /**
     * @brief Allocate, then capture every body. Runs on the worker of the device.
     * @param codec What anchored KV codecs need from the model.
     * @param source Outlives the window. @param recurrent State bank of a hybrid model or null; outlives the window.
     * @throws std::exception with the reason if the session cannot be built.
     */
    CUDAServingWindowDevice(GPUServingGeometry geometry, IWorkerGPUContext &context, std::shared_ptr<PhysicalMemoryAuthority> authority,
                            const GPUServingCodecParameters &codec, IServingBodySource &source, GPUServingRecurrentStateBank *recurrent);
    ~CUDAServingWindowDevice() override;

    int seats() const override;
    int context() const override;
    std::uint64_t arithmeticIdentity() const override;
    bool reusesPrefixes() const override;
    int pageTokens() const override;
    int mostDrafts() const override;
    std::string refuses(const ServingBatchRequest &request) const override;
    bool prepareSeat(int seat, const ServingBatchRequest &request, std::span<const std::int32_t> depth, std::string &error) override;
    bool writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &error) override;
    ServingPageBuffer &staging() override;
    bool stage(std::uint32_t rows, bool image, bool logits, std::string &error) override;
    const ServingPageBuffer *collect(int seat, std::uint32_t first_page, std::uint32_t rows, ServingStateSource state, bool logits, std::string &error) override;
    bool run(std::span<const serving_step::Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error) override;

    /** @return Kernels of the captured window as the limit counts them: with its largest body. */
    std::size_t kernels() const;
    /** @return Free GPU memory that the driver lost while all bodies were captured and the window was built. */
    std::size_t graphBytes() const;
    /** @return Frames that no request holds, read after the last window. For tests and statistics. */
    std::uint32_t freeFrames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace llaminar2
