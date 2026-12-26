/** @file DeepSeekV4SeparateDecodeOutput.inc
 * @brief One decode row's output projection and ring row as launches of their own: the last reference phase of the pre-sum replays.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeOutput.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"

namespace
{
/**
 * @brief The unpartitioned output program with a private trunk, followed by the raw store.
 * @details A tensor-parallel partial ends before the sum and has no HC write. The program always writes HC, so its destination
 * is a buffer that nobody reads. `DecodeOutputReplay` proves the projection against independent kernels in every format.
 */
class SeparateDecodeOutput
{
public:
    SeparateDecodeOutput(llaminar2::DeviceId device, const llaminar2::deepseek4::cuda::AttentionOutputPartialBinding &out,
        std::uint64_t generation, llaminar2::NativeCoResidencyReservation reserve)
        : trunk_(std::size_t(out.columns)), one_(1), raw_(out.raw.value()),
          program_(llaminar2::deepseek4::cuda::DecodeOutputProgram::prepare(device,
              {out.lowRank, out.outputWeights, out.partial.data(),
               {out.lowRank.extent, 1, out.columns, out.partial.data(), one_.data, one_.data, trunk_.data, trunk_.data},
               out.codes, out.scales}, generation, reserve))
    {
        if (out.sum.endpoints) throw std::invalid_argument("the separate decode output does not take part in an inline sum");
        if (cudaMemset(trunk_.data, 0, trunk_.count * sizeof(float)) != cudaSuccess ||
            cudaMemset(one_.data, 0, sizeof(float)) != cudaSuccess)
            throw std::runtime_error("the separate decode output could not clear its private trunk");
    }
    /** @brief Two launches in this order, like the control of `DecodeOutputReplay`. */
    template<class Kernels> void record(Kernels &kernels, void *stream, std::uint64_t generation) const
    {
        program_.record(stream, generation);
        kernels.rawStore(raw_, stream);
    }

private:
    DeviceBuffer<float> trunk_, one_;
    llaminar2::deepseek4::RawStoreArgs raw_;
    llaminar2::deepseek4::cuda::DecodeOutputProgram program_;
};
} // namespace
