/**
 * @file NemoChonkMegakernelStages.cpp
 * @brief Backend-symmetric IComputeStage implementations for NemoChonk persistent
 *        cooperative megakernels (GDP, MQA+DSA, FFN/MoE, Head/MTP).
 */
#include "NemoChonkMegakernelStages.h"

#include "kernels/cpu/nemochonk/CPUNemoChonkMegakernels.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/nemochonk/CUDANemoChonkMegakernels.h"
#endif
#ifdef HAVE_ROCM
#include "kernels/rocm/nemochonk/ROCmNemoChonkMegakernels.h"
#endif
#include "tensors/TensorFactory.h"
#include "transfer/TransferEngine.h"
#include "utils/PerfStatsCollector.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        float fp16BitsToFloat(std::uint16_t h) noexcept
        {
            const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15) << 31;
            const std::uint32_t exp = (h >> 10) & 0x1Fu;
            const std::uint32_t mant = h & 0x3FFu;
            std::uint32_t bits = 0;
            if (exp == 0)
            {
                if (mant == 0)
                    bits = sign;
                else
                {
                    float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                    return sign ? -v : v;
                }
            }
            else if (exp == 31)
                bits = sign | 0x7F800000u | (mant << 13);
            else
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(float));
            return out;
        }

        float bf16BitsToFloat(std::uint16_t b) noexcept
        {
            const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(float));
            return out;
        }

        /** @brief Return a device-resident FP32 pointer for any 1D/small control tensor (converting F16/BF16 once outside capture). */
        const float *resolveFP32ControlPtr(
            TensorBase *t,
            DeviceId device,
            std::vector<std::shared_ptr<TensorBase>> &owned)
        {
            if (!t)
                return nullptr;
            if (t->native_type() == TensorType::FP32)
            {
                if (device.is_gpu())
                {
                    if (!t->gpu_data_ptr())
                        TransferEngine::instance().upload(t, device);
                    return static_cast<const float *>(t->gpu_data_ptr());
                }
                return static_cast<const float *>(t->raw_data());
            }

            // AtomicChat IQ2_M stores small control matrices like hc_*_mix in FP16.
            // Convert once at stage setup (never inside capture) and upload via TransferEngine.
            if (!t->raw_data())
                throw std::invalid_argument("NemoChonk non-FP32 control tensor has no host payload (must be loaded as FP32)");
            const std::size_t n = t->numel();
            auto fp32 = std::make_shared<FP32Tensor>(std::vector<std::size_t>{n});
            auto *dst = fp32->mutable_data();
            if (t->native_type() == TensorType::FP16)
            {
                const auto *src = static_cast<const std::uint16_t *>(t->raw_data());
                for (std::size_t i = 0; i < n; ++i)
                    dst[i] = fp16BitsToFloat(src[i]);
            }
            else if (t->native_type() == TensorType::BF16)
            {
                const auto *src = static_cast<const std::uint16_t *>(t->raw_data());
                for (std::size_t i = 0; i < n; ++i)
                    dst[i] = bf16BitsToFloat(src[i]);
            }
            else
            {
                throw std::invalid_argument("NemoChonk control tensor has unsupported dtype");
            }
            if (device.is_gpu())
            {
                TransferEngine::instance().upload(fp32.get(), device);
                const auto *ptr = static_cast<const float *>(fp32->gpu_data_ptr());
                owned.push_back(std::move(fp32));
                return ptr;
            }
            const auto *ptr = fp32->data();
            owned.push_back(std::move(fp32));
            return ptr;
        }

        float *resolveMutableFloatPtr(TensorBase *t, DeviceId device)
        {
            if (!t)
                return nullptr;
            if (device.is_gpu())
            {
                if (!t->gpu_data_ptr())
                    TransferEngine::instance().upload(t, device);
                if (!t->gpu_data_ptr())
                    throw std::invalid_argument("NemoChonk GPU stage buffer is not device-resident");
                return static_cast<float *>(t->gpu_data_ptr());
            }
            return static_cast<float *>(t->raw_mutable_data());
        }

        const float *resolveConstFloatPtr(TensorBase *t, DeviceId device)
        {
            return resolveMutableFloatPtr(t, device);
        }

        void *resolveScratchPtr(TensorBase *t, DeviceId device)
        {
            if (!t)
                return nullptr;
            if (device.is_gpu())
            {
                if (!t->gpu_data_ptr())
                    TransferEngine::instance().upload(t, device);
                if (!t->gpu_data_ptr())
                    throw std::invalid_argument("NemoChonk GPU scratch buffer is not device-resident");
                return t->gpu_data_ptr();
            }
            return t->raw_mutable_data();
        }

        std::uint32_t *resolveGridBarrierPtr(DeviceId device, std::shared_ptr<TensorBase> &slot)
        {
#ifdef HAVE_CUDA
            if (device.is_cuda())
                cuda::nemochonk::ensureIQTablesInitialized(device.ordinal);
#endif
            if (!device.is_gpu())
                return nullptr;
            if (!slot)
            {
                auto t = std::make_shared<INT32Tensor>(std::vector<std::size_t>{16});
                std::memset(t->raw_mutable_data(), 0, 16 * sizeof(std::int32_t));
                TransferEngine::instance().upload(t.get(), device);
                slot = std::move(t);
            }
            return static_cast<std::uint32_t *>(slot->gpu_data_ptr());
        }

        nemochonk::MatrixDesc resolveMatrixDesc(
            const NemoChonkMatrixRef &ref,
            PreparedWeightStore *store,
            DeviceId device)
        {
            nemochonk::MatrixDesc desc{};
            const bool has_prepared = ref.prepared_ref.kind != PreparedWeightKind::None;
            ITensorGemm *engine = ref.direct_engine
                                      ? ref.direct_engine
                                      : ((store && has_prepared) ? store->gemmKernel(ref.prepared_ref) : nullptr);
            if (!ref.tensor && !engine)
                return desc;

            // 1. Prefer prepared NativeQuantised or floating GPU engine (ExpertGemmRegistry or PreparedWeightStore).
            if (engine)
            {
                DeviceNativeQuantisedMatrixDesc qdesc{};
                if (engine->exportNativeQuantisedMatrixDesc(qdesc) && qdesc.valid())
                {
                    desc.encoding = nemochonk::MatrixEncoding::NativeQuantised;
                    desc.nq = qdesc;
                    desc.rows = qdesc.n;
                    desc.cols = qdesc.k;
                    return desc;
                }
                ContiguousFloatingPointWeightDescriptor fdesc{};
                if (engine->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid())
                {
                    if (fdesc.type == TensorType::FP32)
                        desc.encoding = nemochonk::MatrixEncoding::FP32;
                    else if (fdesc.type == TensorType::FP16)
                        desc.encoding = nemochonk::MatrixEncoding::FP16;
                    else if (fdesc.type == TensorType::BF16)
                        desc.encoding = nemochonk::MatrixEncoding::BF16;
                    else
                        throw std::invalid_argument("NemoChonk unsupported prepared floating weight type");
                    desc.floating_data = fdesc.data;
                    desc.rows = fdesc.n;
                    desc.cols = fdesc.k;
                    return desc;
                }
            }

            // 2. Fallback to direct contiguous floating TensorBase (e.g. FP32 router or unit replay).
            if (!ref.tensor)
                throw std::invalid_argument("NemoChonk matrix operand missing both prepared engine and TensorBase");

            const int rows = ref.rows > 0 ? ref.rows : static_cast<int>(ref.tensor->rows());
            const int cols = ref.cols > 0 ? ref.cols : static_cast<int>(ref.tensor->cols());
            const void *ptr = nullptr;
            if (device.is_gpu())
            {
                if (!ref.tensor->gpu_data_ptr())
                    TransferEngine::instance().upload(ref.tensor, device);
                ptr = ref.tensor->gpu_data_ptr();
            }
            else
            {
                ptr = ref.tensor->raw_data();
            }

            if (ref.tensor->native_type() == TensorType::FP32)
                desc.encoding = nemochonk::MatrixEncoding::FP32;
            else if (ref.tensor->native_type() == TensorType::FP16)
                desc.encoding = nemochonk::MatrixEncoding::FP16;
            else if (ref.tensor->native_type() == TensorType::BF16)
                desc.encoding = nemochonk::MatrixEncoding::BF16;
            else
                throw std::invalid_argument("NemoChonk quantized matrix requires PreparedWeightStore NativeQuantised descriptor");

            desc.floating_data = ptr;
            desc.rows = rows;
            desc.cols = cols;
            return desc;
        }

        nemochonk::PrevEpilogueDesc resolvePrevEpilogue(
            const NemoChonkPrevEpilogueParams &ep,
            PreparedWeightStore *store,
            DeviceId device,
            std::vector<std::shared_ptr<TensorBase>> &owned)
        {
            nemochonk::PrevEpilogueDesc out{};
            out.kind = ep.kind;
            out.rms_eps = ep.rms_eps;
            if (ep.kind == nemochonk::PrevEpilogueKind::None)
                return out;
            out.prev_ar_buf = resolveConstFloatPtr(ep.prev_ar_buf, device);
            out.hc_mix = resolveFP32ControlPtr(ep.hc_mix, device, owned);
            out.hc_write = resolveFP32ControlPtr(ep.hc_write, device, owned);
            out.routed_norm_w = resolveFP32ControlPtr(ep.routed_norm_w, device, owned);
            if (ep.kind == nemochonk::PrevEpilogueKind::MoELatentUpWideResWrite ||
                ep.kind == nemochonk::PrevEpilogueKind::MTPPlainResidualMoELatentUp)
            {
                out.latent_up = resolveMatrixDesc(ep.latent_up, store, device);
            }
            return out;
        }

        bool supportedBackendCommon(ComputeBackendType backend)
        {
            if (backend == ComputeBackendType::CPU)
                return true;
#ifdef HAVE_CUDA
            if (backend == ComputeBackendType::GPU_CUDA)
                return true;
#endif
#ifdef HAVE_ROCM
            if (backend == ComputeBackendType::GPU_ROCM)
                return true;
#endif
            return false;
        }

        void mixHash(std::uint64_t &h, std::uint64_t v) noexcept
        {
            h = (h ^ v) * 1099511628211ull;
        }
    } // namespace

    // =========================================================================
    // NemoChonkGDPMegakernelStage
    // =========================================================================

    NemoChonkGDPMegakernelStage::NemoChonkGDPMegakernelStage(Params params)
        : IComputeStage(params.device), params_(std::move(params))
    {
    }

    bool NemoChonkGDPMegakernelStage::prepareGraphLaunch(IDeviceContext * /*ctx*/, void * /*stream*/)
    {
        bindInvocation();
        return true;
    }

    void NemoChonkGDPMegakernelStage::bindInvocation()
    {
        const DeviceId dev = params_.device;
        inv_ = nemochonk::GDPMegakernelInvocation{};
        inv_.prev_epilogue = resolvePrevEpilogue(params_.prev_epilogue, params_.prepared_store, dev, owned_fp32_controls_);
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.shortcut_out = resolveMutableFloatPtr(params_.shortcut_out, dev);
        inv_.mixer_out = resolveMutableFloatPtr(params_.mixer_out, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, grid_barrier_);

        inv_.hc_attn_read = resolveFP32ControlPtr(params_.hc_attn_read, dev, owned_fp32_controls_);
        inv_.attn_norm_w = resolveFP32ControlPtr(params_.attn_norm_w, dev, owned_fp32_controls_);
        inv_.hc_moe_read = resolveFP32ControlPtr(params_.hc_moe_read, dev, owned_fp32_controls_);
        inv_.ffn_pre_exp_norm_w = resolveFP32ControlPtr(params_.ffn_pre_exp_norm_w, dev, owned_fp32_controls_);
        inv_.has_moe_shortcut = params_.has_moe_shortcut;

        inv_.wq = resolveMatrixDesc(params_.wq, params_.prepared_store, dev);
        for (int p = 0; p < 3; ++p)
        {
            inv_.wk[p] = resolveMatrixDesc(params_.wk[p], params_.prepared_store, dev);
            inv_.wv[p] = resolveMatrixDesc(params_.wv[p], params_.prepared_store, dev);
            inv_.ssm_beta[p] = resolveMatrixDesc(params_.ssm_beta[p], params_.prepared_store, dev);
            inv_.conv_k_w[p] = resolveFP32ControlPtr(params_.conv_k_w[p], dev, owned_fp32_controls_);
            inv_.conv_v_w[p] = resolveFP32ControlPtr(params_.conv_v_w[p], dev, owned_fp32_controls_);
        }
        inv_.wg = resolveMatrixDesc(params_.wg, params_.prepared_store, dev);
        inv_.ssm_alpha = resolveMatrixDesc(params_.ssm_alpha, params_.prepared_store, dev);
        inv_.wo = resolveMatrixDesc(params_.wo, params_.prepared_store, dev);

        inv_.conv_q_w = resolveFP32ControlPtr(params_.conv_q_w, dev, owned_fp32_controls_);
        inv_.ssm_a = resolveFP32ControlPtr(params_.ssm_a, dev, owned_fp32_controls_);
        inv_.ssm_dt_bias = resolveFP32ControlPtr(params_.ssm_dt_bias, dev, owned_fp32_controls_);
        inv_.ssm_norm_w = resolveFP32ControlPtr(params_.ssm_norm_w, dev, owned_fp32_controls_);

        const std::size_t q_dim = static_cast<std::size_t>(params_.h_local) * params_.d_k;
        const std::size_t v_dim = static_cast<std::size_t>(params_.h_local) * params_.d_v;
        const std::size_t local_ch = q_dim + 3 * (q_dim + v_dim);
        const std::size_t conv_stride = 3 * local_ch;
        const std::size_t ssm_stride = static_cast<std::size_t>(params_.h_local) * params_.d_k * params_.d_v;

        inv_.conv_state = resolveMutableFloatPtr(params_.conv_state, dev) +
                          static_cast<std::size_t>(params_.gdp_layer_ordinal) * conv_stride;
        inv_.ssm_state = resolveMutableFloatPtr(params_.ssm_state, dev) +
                         static_cast<std::size_t>(params_.gdp_layer_ordinal) * ssm_stride;
        if (params_.save_mtp_snapshot && params_.conv_snapshot && params_.ssm_snapshot)
        {
            const std::size_t slots = static_cast<std::size_t>(std::max(1, params_.snapshot_slots));
            inv_.conv_snapshot = resolveMutableFloatPtr(params_.conv_snapshot, dev) +
                                 static_cast<std::size_t>(params_.gdp_layer_ordinal) * slots * conv_stride;
            inv_.ssm_snapshot = resolveMutableFloatPtr(params_.ssm_snapshot, dev) +
                                static_cast<std::size_t>(params_.gdp_layer_ordinal) * slots * ssm_stride;
            inv_.save_mtp_snapshot = true;
        }

        inv_.d_model = params_.d_model;
        inv_.h_local = params_.h_local;
        inv_.d_k = params_.d_k;
        inv_.d_v = params_.d_v;
        inv_.max_rows = params_.max_rows;
        inv_.device_live_rows = params_.device_live_rows;
        inv_.rms_eps = params_.rms_eps;
        inv_.decay_min = params_.decay_min;
        if (!inv_.hc_attn_read || !inv_.attn_norm_w || !inv_.conv_q_w ||
            !inv_.ssm_a || !inv_.ssm_dt_bias || !inv_.ssm_norm_w ||
            (inv_.has_moe_shortcut && (!inv_.hc_moe_read || !inv_.ffn_pre_exp_norm_w)))
            throw std::invalid_argument("NemoChonkGDPMegakernelStage L" + std::to_string(params_.layer_idx) +
                                        " missing required control/norm weight pointer");
        for (int p = 0; p < 3; ++p)
        {
            if (!inv_.conv_k_w[p] || !inv_.conv_v_w[p])
                throw std::invalid_argument("NemoChonkGDPMegakernelStage L" + std::to_string(params_.layer_idx) +
                                            " missing conv_k/conv_v weight pointer");
        }
        bound_ = true;
    }

    bool NemoChonkGDPMegakernelStage::supportsBackend(ComputeBackendType backend) const
    {
        return supportedBackendCommon(backend);
    }

    std::uint64_t NemoChonkGDPMegakernelStage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = 0x4E434744504D4B31ull;
        mixHash(h, static_cast<std::uint64_t>(params_.layer_idx));
        mixHash(h, static_cast<std::uint64_t>(params_.max_rows));
        mixHash(h, static_cast<std::uint64_t>(params_.h_local));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.streams ? params_.streams->gpu_data_ptr() : nullptr));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.scratch ? params_.scratch->gpu_data_ptr() : nullptr));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.ssm_state ? params_.ssm_state->gpu_data_ptr() : nullptr));
        mixHash(h, static_cast<std::uint64_t>(params_.prev_epilogue.kind));
        mixHash(h, static_cast<std::uint64_t>(params_.save_mtp_snapshot ? 1 : 0));
        return h;
    }

    bool NemoChonkGDPMegakernelStage::restoreVerifierStateCaptureRow(int row, void *stream)
    {
        if (!params_.save_mtp_snapshot)
            return false;
        if (row < 0)
            return true;
        if (!bound_)
            bindInvocation();
        if (!inv_.conv_state || !inv_.conv_snapshot || !inv_.ssm_state || !inv_.ssm_snapshot || row >= params_.max_rows)
            return false;
        const std::size_t q_dim = static_cast<std::size_t>(params_.h_local) * params_.d_k;
        const std::size_t v_dim = static_cast<std::size_t>(params_.h_local) * params_.d_v;
        const std::size_t conv_elems = 3u * (q_dim + 3u * (q_dim + v_dim));
        const std::size_t ssm_elems = static_cast<std::size_t>(params_.h_local) * params_.d_k * params_.d_v;
        if (!device().is_gpu())
        {
            cpu::nemochonk::restoreGDPSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems, row);
            return true;
        }
        if (!stream)
            return false;
#ifdef HAVE_CUDA
        if (device().is_cuda())
        {
            cuda::nemochonk::launchNemoChonkGDPRestoreSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems,
                row, nullptr, params_.max_rows, static_cast<cudaStream_t>(stream));
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (device().is_rocm())
        {
            rocm::nemochonk::launchNemoChonkGDPRestoreSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems,
                row, nullptr, params_.max_rows, static_cast<hipStream_t>(stream));
            return true;
        }
#endif
        return false;
    }

    bool NemoChonkGDPMegakernelStage::restoreVerifierStateCaptureRowFromDeviceIndex(
        std::span<const int> device_row_index_view, void *stream)
    {
        if (!params_.save_mtp_snapshot || !deviceVerifierStateMetadataCovers(device_row_index_view, 1, 1) || !stream)
            return false;
        if (!bound_)
            bindInvocation();
        if (!inv_.conv_state || !inv_.conv_snapshot || !inv_.ssm_state || !inv_.ssm_snapshot)
            return false;
        const std::size_t q_dim = static_cast<std::size_t>(params_.h_local) * params_.d_k;
        const std::size_t v_dim = static_cast<std::size_t>(params_.h_local) * params_.d_v;
        const std::size_t conv_elems = 3u * (q_dim + 3u * (q_dim + v_dim));
        const std::size_t ssm_elems = static_cast<std::size_t>(params_.h_local) * params_.d_k * params_.d_v;
#ifdef HAVE_CUDA
        if (device().is_cuda())
        {
            cuda::nemochonk::launchNemoChonkGDPRestoreSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems,
                -1, device_row_index_view.data(), params_.max_rows, static_cast<cudaStream_t>(stream));
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (device().is_rocm())
        {
            rocm::nemochonk::launchNemoChonkGDPRestoreSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems,
                -1, device_row_index_view.data(), params_.max_rows, static_cast<hipStream_t>(stream));
            return true;
        }
#endif
        return false;
    }

    StageBufferContract NemoChonkGDPMegakernelStage::bufferContract() const
    {
        auto c = StageBufferContract::build();
        if (params_.prev_epilogue.kind != nemochonk::PrevEpilogueKind::None)
            c.addInput(params_.prev_epilogue.prev_ar_buf_id, "FP32");
        c.addPreallocatedOutput(BufferId::NEMOCHONK_STREAMS, "FP32");
        c.addPreallocatedOutput(BufferId::NEMOCHONK_MIXER_OUT, "FP32");
        if (params_.has_moe_shortcut)
            c.addPreallocatedOutput(BufferId::NEMOCHONK_SHORTCUT, "FP32");
        return c;
    }

    bool NemoChonkGDPMegakernelStage::execute(IDeviceContext *ctx)
    {
        if (!ctx)
            throw std::invalid_argument("NemoChonkGDPMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            cpu::nemochonk::executeGDP(inv_);
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkGDP(inv_, static_cast<cudaStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_gdp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkGDP(inv_, static_cast<hipStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "rocm_gdp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
        throw std::runtime_error("NemoChonkGDPMegakernelStage: unsupported backend");
    }

    // =========================================================================
    // NemoChonkMQADSAMegakernelStage
    // =========================================================================

    NemoChonkMQADSAMegakernelStage::NemoChonkMQADSAMegakernelStage(Params params)
        : IComputeStage(params.device), params_(std::move(params))
    {
    }

    bool NemoChonkMQADSAMegakernelStage::prepareGraphLaunch(IDeviceContext * /*ctx*/, void * /*stream*/)
    {
        bindInvocation();
        return true;
    }

    void NemoChonkMQADSAMegakernelStage::bindInvocation()
    {
        const DeviceId dev = params_.device;
        inv_ = nemochonk::MQADSAMegakernelInvocation{};
        inv_.prev_epilogue = resolvePrevEpilogue(params_.prev_epilogue, params_.prepared_store, dev, owned_fp32_controls_);
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.shortcut_out = resolveMutableFloatPtr(params_.shortcut_out, dev);
        inv_.mixer_out = resolveMutableFloatPtr(params_.mixer_out, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, grid_barrier_);

        inv_.hc_attn_read = resolveFP32ControlPtr(params_.hc_attn_read, dev, owned_fp32_controls_);
        inv_.attn_norm_w = resolveFP32ControlPtr(params_.attn_norm_w, dev, owned_fp32_controls_);
        inv_.hc_moe_read = resolveFP32ControlPtr(params_.hc_moe_read, dev, owned_fp32_controls_);
        inv_.ffn_pre_exp_norm_w = resolveFP32ControlPtr(params_.ffn_pre_exp_norm_w, dev, owned_fp32_controls_);
        inv_.has_moe_shortcut = params_.has_moe_shortcut;
        inv_.is_mtp_plain_residual = params_.is_mtp_plain_residual;

        inv_.wq = resolveMatrixDesc(params_.wq, params_.prepared_store, dev);
        inv_.wk = resolveMatrixDesc(params_.wk, params_.prepared_store, dev);
        inv_.wv = resolveMatrixDesc(params_.wv, params_.prepared_store, dev);
        inv_.wo = resolveMatrixDesc(params_.wo, params_.prepared_store, dev);

        inv_.idx_q_norm_w = resolveFP32ControlPtr(params_.idx_q_norm_w, dev, owned_fp32_controls_);
        inv_.idx_q_norm_b = resolveFP32ControlPtr(params_.idx_q_norm_b, dev, owned_fp32_controls_);
        inv_.idx_k_norm_w = resolveFP32ControlPtr(params_.idx_k_norm_w, dev, owned_fp32_controls_);
        inv_.idx_k_norm_b = resolveFP32ControlPtr(params_.idx_k_norm_b, dev, owned_fp32_controls_);
        inv_.idx_q_b = resolveMatrixDesc(params_.idx_q_b, params_.prepared_store, dev);
        inv_.idx_k = resolveMatrixDesc(params_.idx_k, params_.prepared_store, dev);
        inv_.idx_proj = resolveMatrixDesc(params_.idx_proj, params_.prepared_store, dev);

        const std::size_t kv_layer_stride = static_cast<std::size_t>(params_.max_seq_len) * params_.head_dim;
        const std::size_t idx_layer_stride = static_cast<std::size_t>(params_.max_seq_len) * params_.idx_dim;
        inv_.kv_k_cache = resolveMutableFloatPtr(params_.kv_k_cache, dev) +
                          static_cast<std::size_t>(params_.mqa_layer_ordinal) * kv_layer_stride;
        inv_.kv_v_cache = resolveMutableFloatPtr(params_.kv_v_cache, dev) +
                          static_cast<std::size_t>(params_.mqa_layer_ordinal) * kv_layer_stride;
        inv_.idx_k_cache = resolveMutableFloatPtr(params_.idx_k_cache, dev) +
                           static_cast<std::size_t>(params_.mqa_layer_ordinal) * idx_layer_stride;

        inv_.d_model = params_.d_model;
        inv_.local_q_heads = params_.local_q_heads;
        inv_.head_dim = params_.head_dim;
        inv_.idx_heads = params_.idx_heads;
        inv_.idx_dim = params_.idx_dim;
        inv_.idx_top_k = params_.idx_top_k;
        inv_.max_ctx = params_.max_seq_len;
        inv_.max_rows = params_.max_rows;
        inv_.past_len = params_.past_len;
        inv_.device_live_rows = params_.device_live_rows;
        inv_.device_past_len = params_.device_past_len;
        inv_.device_cached_tokens_mut = params_.device_cached_tokens_mut;
        inv_.device_ring_head_mut = params_.device_ring_head_mut;
        inv_.kv_cache_only = params_.kv_cache_only;
        inv_.rms_eps = params_.rms_eps;
        inv_.ln_eps = params_.ln_eps;
        bound_ = true;
    }

    bool NemoChonkMQADSAMegakernelStage::supportsBackend(ComputeBackendType backend) const
    {
        return supportedBackendCommon(backend);
    }

    std::uint64_t NemoChonkMQADSAMegakernelStage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = 0x4E434D5141445341ull;
        mixHash(h, static_cast<std::uint64_t>(params_.layer_idx));
        mixHash(h, static_cast<std::uint64_t>(params_.max_rows));
        mixHash(h, static_cast<std::uint64_t>(params_.local_q_heads));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.kv_k_cache ? params_.kv_k_cache->gpu_data_ptr() : nullptr));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.scratch ? params_.scratch->gpu_data_ptr() : nullptr));
        mixHash(h, static_cast<std::uint64_t>(params_.prev_epilogue.kind));
        mixHash(h, static_cast<std::uint64_t>(params_.kv_cache_only ? 1 : 0));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.device_past_len));
        return h;
    }

    StageBufferContract NemoChonkMQADSAMegakernelStage::bufferContract() const
    {
        auto c = StageBufferContract::build();
        if (params_.prev_epilogue.kind != nemochonk::PrevEpilogueKind::None)
            c.addInput(params_.prev_epilogue.prev_ar_buf_id, "FP32");
        if (params_.is_mtp_plain_residual)
            c.addInput(params_.streams_buffer_id, "FP32");
        else
            c.addPreallocatedOutput(params_.streams_buffer_id, "FP32");
        if (!params_.kv_cache_only)
            c.addPreallocatedOutput(BufferId::NEMOCHONK_MIXER_OUT, "FP32");
        if (params_.has_moe_shortcut)
            c.addPreallocatedOutput(BufferId::NEMOCHONK_SHORTCUT, "FP32");
        return c;
    }

    bool NemoChonkMQADSAMegakernelStage::execute(IDeviceContext *ctx)
    {
        if (!ctx)
            throw std::invalid_argument("NemoChonkMQADSAMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            cpu::nemochonk::executeMQADSA(inv_);
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkMQADSA(inv_, static_cast<cudaStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_mqa_dsa_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkMQADSA(inv_, static_cast<hipStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "rocm_mqa_dsa_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
        throw std::runtime_error("NemoChonkMQADSAMegakernelStage: unsupported backend");
    }

    // =========================================================================
    // NemoChonkFFNMoEMegakernelStage
    // =========================================================================

    NemoChonkFFNMoEMegakernelStage::NemoChonkFFNMoEMegakernelStage(Params params)
        : IComputeStage(params.device), params_(std::move(params))
    {
    }

    bool NemoChonkFFNMoEMegakernelStage::prepareGraphLaunch(IDeviceContext * /*ctx*/, void * /*stream*/)
    {
        bindInvocation();
        return true;
    }

    void NemoChonkFFNMoEMegakernelStage::bindInvocation()
    {
        const DeviceId dev = params_.device;
        inv_ = nemochonk::FFNMoEMegakernelInvocation{};
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.attn_out = resolveConstFloatPtr(params_.attn_out, dev);
        inv_.shortcut_in = resolveConstFloatPtr(params_.shortcut_in, dev);
        inv_.output_buf = resolveMutableFloatPtr(params_.output_buf, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, grid_barrier_);

        inv_.hc_attn_mix = resolveFP32ControlPtr(params_.hc_attn_mix, dev, owned_fp32_controls_);
        inv_.hc_attn_write = resolveFP32ControlPtr(params_.hc_attn_write, dev, owned_fp32_controls_);
        inv_.hc_ffn_read = resolveFP32ControlPtr(params_.hc_ffn_read, dev, owned_fp32_controls_);
        inv_.ffn_norm_w = resolveFP32ControlPtr(params_.ffn_norm_w, dev, owned_fp32_controls_);
        inv_.is_mtp_plain_residual = params_.is_mtp_plain_residual;
        inv_.is_moe = params_.is_moe;

        if (!params_.is_moe)
        {
            inv_.dense_up = resolveMatrixDesc(params_.dense_up, params_.prepared_store, dev);
            inv_.dense_down = resolveMatrixDesc(params_.dense_down, params_.prepared_store, dev);
        }
        else
        {
            inv_.shared_up = resolveMatrixDesc(params_.shared_up, params_.prepared_store, dev);
            inv_.shared_down = resolveMatrixDesc(params_.shared_down, params_.prepared_store, dev);
            inv_.router_w = resolveMatrixDesc(params_.router_w, params_.prepared_store, dev);
            inv_.router_bias = resolveFP32ControlPtr(params_.router_bias, dev, owned_fp32_controls_);
            inv_.latent_down = resolveMatrixDesc(params_.latent_down, params_.prepared_store, dev);

            const std::size_t E = static_cast<std::size_t>(params_.num_experts);
            const std::size_t desc_bytes = E * sizeof(nemochonk::MatrixDesc);
            const std::size_t desc_i32_words = (desc_bytes + sizeof(std::int32_t) - 1) / sizeof(std::int32_t);
            routed_up_table_ = std::make_shared<INT32Tensor>(std::vector<std::size_t>{desc_i32_words});
            routed_down_table_ = std::make_shared<INT32Tensor>(std::vector<std::size_t>{desc_i32_words});
            auto *up_dst = reinterpret_cast<nemochonk::MatrixDesc *>(routed_up_table_->raw_mutable_data());
            auto *dn_dst = reinterpret_cast<nemochonk::MatrixDesc *>(routed_down_table_->raw_mutable_data());
            std::memset(up_dst, 0, desc_bytes);
            std::memset(dn_dst, 0, desc_bytes);
            bool all_routed_fast = true;
            bool all_routed_cuda_hot = true;
            int resolved_expert_intermediate = 0;
            for (std::size_t e = 0; e < E; ++e)
            {
                if (e < params_.routed_up_exps.size())
                    up_dst[e] = resolveMatrixDesc(params_.routed_up_exps[e], params_.prepared_store, dev);
                if (e < params_.routed_down_exps.size())
                    dn_dst[e] = resolveMatrixDesc(params_.routed_down_exps[e], params_.prepared_store, dev);
                if (up_dst[e].rows > 0 && resolved_expert_intermediate == 0)
                    resolved_expert_intermediate = up_dst[e].rows;
                if (!nemochonk::isFastQ8MXFP4Matrix(up_dst[e]) || !nemochonk::isFastQ8MXFP4Matrix(dn_dst[e]))
                    all_routed_fast = false;
                if ((up_dst[e].rows > 0 && up_dst[e].encoding != nemochonk::MatrixEncoding::NativeQuantised) ||
                    (dn_dst[e].rows > 0 && dn_dst[e].encoding != nemochonk::MatrixEncoding::NativeQuantised) ||
                    !nemochonk::isFastCUDAHotMatrix(up_dst[e]) || !nemochonk::isFastCUDAHotMatrix(dn_dst[e]))
                    all_routed_cuda_hot = false;
            }
            inv_.routed_fast_q8_mxfp4 = all_routed_fast;
            inv_.routed_fast_cuda_hot = all_routed_cuda_hot;
            if (resolved_expert_intermediate > 0)
                inv_.expert_intermediate = resolved_expert_intermediate;
            else
                inv_.expert_intermediate = params_.expert_intermediate;
            if (dev.is_gpu())
            {
                TransferEngine::instance().upload(routed_up_table_.get(), dev);
                TransferEngine::instance().upload(routed_down_table_.get(), dev);
                inv_.routed_up_exps = reinterpret_cast<const nemochonk::MatrixDesc *>(routed_up_table_->gpu_data_ptr());
                inv_.routed_down_exps = reinterpret_cast<const nemochonk::MatrixDesc *>(routed_down_table_->gpu_data_ptr());
            }
            else
            {
                inv_.routed_up_exps = up_dst;
                inv_.routed_down_exps = dn_dst;
            }
        }

        inv_.d_model = params_.d_model;
        inv_.d_latent = params_.d_latent;
        inv_.num_experts = params_.num_experts;
        inv_.top_k = params_.top_k;
        if (inv_.expert_intermediate <= 0)
            inv_.expert_intermediate = params_.expert_intermediate;
        inv_.max_rows = params_.max_rows;
        inv_.device_live_rows = params_.device_live_rows;
        inv_.rms_eps = params_.rms_eps;
        inv_.relu_clamp = params_.relu_clamp;
        inv_.expert_scale = params_.expert_scale;
        inv_.expert_norm = params_.expert_norm;
        inv_.router_bias_on_logits = params_.router_bias_on_logits;
        if (!inv_.ffn_norm_w || (!inv_.is_mtp_plain_residual && (!inv_.hc_attn_mix || !inv_.hc_attn_write || !inv_.hc_ffn_read)))
            throw std::invalid_argument("NemoChonkFFNMoEMegakernelStage L" + std::to_string(params_.layer_idx) +
                                        " missing required FFN/HC weight pointer");
        bound_ = true;
    }

    bool NemoChonkFFNMoEMegakernelStage::supportsBackend(ComputeBackendType backend) const
    {
        return supportedBackendCommon(backend);
    }

    std::uint64_t NemoChonkFFNMoEMegakernelStage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = 0x4E4346464E4D4F45ull;
        mixHash(h, static_cast<std::uint64_t>(params_.layer_idx));
        mixHash(h, static_cast<std::uint64_t>(params_.is_moe ? 1 : 0));
        mixHash(h, static_cast<std::uint64_t>(params_.max_rows));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.output_buf ? params_.output_buf->gpu_data_ptr() : nullptr));
        mixHash(h, reinterpret_cast<std::uintptr_t>(inv_.routed_up_exps));
        return h;
    }

    StageBufferContract NemoChonkFFNMoEMegakernelStage::bufferContract() const
    {
        auto c = StageBufferContract::build();
        c.addInput(BufferId::NEMOCHONK_MIXER_OUT, "FP32");
        c.addInput(params_.streams_buffer_id, "FP32");
        if (params_.is_moe && params_.shortcut_in)
            c.addInput(BufferId::NEMOCHONK_SHORTCUT, "FP32");
        c.addPreallocatedOutput(params_.output_buf_id, "FP32");
        c.addPreallocatedOutput(params_.streams_buffer_id, "FP32");
        return c;
    }

    bool NemoChonkFFNMoEMegakernelStage::execute(IDeviceContext *ctx)
    {
        if (!ctx)
            throw std::invalid_argument("NemoChonkFFNMoEMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            cpu::nemochonk::executeFFNMoE(inv_);
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkFFNMoE(inv_, static_cast<cudaStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_ffn_moe_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkFFNMoE(inv_, static_cast<hipStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "rocm_ffn_moe_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
        throw std::runtime_error("NemoChonkFFNMoEMegakernelStage: unsupported backend");
    }

    // =========================================================================
    // NemoChonkHeadMTPMegakernelStage
    // =========================================================================

    NemoChonkHeadMTPMegakernelStage::NemoChonkHeadMTPMegakernelStage(Params params)
        : IComputeStage(params.device), params_(std::move(params))
    {
    }

    bool NemoChonkHeadMTPMegakernelStage::prepareGraphLaunch(IDeviceContext * /*ctx*/, void * /*stream*/)
    {
        bindInvocation();
        return true;
    }

    void NemoChonkHeadMTPMegakernelStage::bindInvocation()
    {
        const DeviceId dev = params_.device;
        inv_ = nemochonk::HeadMTPMegakernelInvocation{};
        inv_.mode = params_.mode;
        inv_.prev_epilogue = resolvePrevEpilogue(params_.prev_epilogue, params_.prepared_store, dev, owned_fp32_controls_);
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.embd_in = resolveConstFloatPtr(params_.embd_in, dev);
        inv_.hidden_in = resolveConstFloatPtr(params_.hidden_in, dev);
        inv_.output = resolveMutableFloatPtr(params_.output, dev);
        inv_.pre_norm_hidden_out = resolveMutableFloatPtr(params_.pre_norm_hidden_out, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, grid_barrier_);

        inv_.hc_head_read = resolveFP32ControlPtr(params_.hc_head_read, dev, owned_fp32_controls_);
        inv_.norm_w = resolveFP32ControlPtr(params_.norm_w, dev, owned_fp32_controls_);
        inv_.hnorm_w = resolveFP32ControlPtr(params_.hnorm_w, dev, owned_fp32_controls_);
        if (params_.mode == nemochonk::HeadMTPMegakernelInvocation::Mode::MTPInputMix)
            inv_.eh_proj = resolveMatrixDesc(params_.eh_proj, params_.prepared_store, dev);

        inv_.d_model = params_.d_model;
        inv_.d_latent = params_.d_latent;
        inv_.max_rows = params_.max_rows;
        inv_.device_live_rows = params_.device_live_rows;
        inv_.device_cached_tokens_mut = params_.device_cached_tokens_mut;
        inv_.device_ring_head_mut = params_.device_ring_head_mut;
        inv_.max_ctx = params_.max_ctx;
        inv_.rms_eps = params_.rms_eps;
        bound_ = true;
    }

    bool NemoChonkHeadMTPMegakernelStage::supportsBackend(ComputeBackendType backend) const
    {
        return supportedBackendCommon(backend);
    }

    std::uint64_t NemoChonkHeadMTPMegakernelStage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = 0x4E43484541444D54ull;
        mixHash(h, static_cast<std::uint64_t>(params_.mode));
        mixHash(h, static_cast<std::uint64_t>(params_.max_rows));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.output ? params_.output->gpu_data_ptr() : nullptr));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.hidden_in ? params_.hidden_in->gpu_data_ptr() : nullptr));
        mixHash(h, reinterpret_cast<std::uintptr_t>(params_.pre_norm_hidden_out ? params_.pre_norm_hidden_out->gpu_data_ptr() : nullptr));
        mixHash(h, static_cast<std::uint64_t>(params_.prev_epilogue.kind));
        return h;
    }

    StageBufferContract NemoChonkHeadMTPMegakernelStage::bufferContract() const
    {
        auto c = StageBufferContract::build();
        if (params_.prev_epilogue.kind != nemochonk::PrevEpilogueKind::None)
            c.addInput(params_.prev_epilogue.prev_ar_buf_id, "FP32");
        if (params_.mode == nemochonk::HeadMTPMegakernelInvocation::Mode::MTPInputMix)
        {
            c.addInput(params_.embd_buffer_id, "FP32");
            c.addInput(params_.hidden_in_buffer_id, "FP32");
            c.addPreallocatedOutput(params_.output_buffer_id, "FP32");
            return c;
        }
        c.addInput(params_.streams_buffer_id, "FP32");
        c.addPreallocatedOutput(params_.output_buffer_id, "FP32");
        if (params_.pre_norm_hidden_out)
            c.addPreallocatedOutput(params_.pre_norm_hidden_buffer_id, "FP32");
        return c;
    }

    bool NemoChonkHeadMTPMegakernelStage::execute(IDeviceContext *ctx)
    {
        if (!ctx)
            throw std::invalid_argument("NemoChonkHeadMTPMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            cpu::nemochonk::executeHeadMTP(inv_);
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkHeadMTP(inv_, static_cast<cudaStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_head_mtp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkHeadMTP(inv_, static_cast<hipStream_t>(exec.nativeStream()));
            PerfStatsCollector::addCounter("nemochonk_megakernel", "rocm_head_mtp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
        throw std::runtime_error("NemoChonkHeadMTPMegakernelStage: unsupported backend");
    }

} // namespace llaminar2
