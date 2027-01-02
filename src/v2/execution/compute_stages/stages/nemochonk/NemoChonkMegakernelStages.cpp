/**
 * @file NemoChonkMegakernelStages.cpp
 * @brief Backend-symmetric IComputeStage implementations for NemoChonk persistent
 *        cooperative megakernels (GDP, MQA+DSA, FFN/MoE, Head/MTP).
 */
#include "NemoChonkMegakernelStages.h"
#include "../PooledKVBlockForward.h"

#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "kernels/IKVCache.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedPackedWeights.h"
#include "kernels/cpu/nemochonk/CPUNemoChonkMegakernels.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/nemochonk/CUDANemoChonkMegakernels.h"
#endif
#ifdef HAVE_ROCM
#include "kernels/rocm/nemochonk/ROCmNemoChonkMegakernels.h"
#endif
#include "utils/PerfStatsCollector.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Return the FP32 control pointer bound by NemoChonkStageResidency.
         *
         * The graph builder converts FP16/BF16 control tensors to FP32 and makes
         * every control device-resident before stage construction; this stage
         * only reads the pointer and fails fatally on any incomplete binding.
         */
        const float *resolveFP32ControlPtr(TensorBase *t, DeviceId device)
        {
            if (!t)
                return nullptr;
            if (t->native_type() != TensorType::FP32)
                throw std::invalid_argument("NemoChonk control tensor was not converted to FP32 by NemoChonkStageResidency");
            if (device.is_gpu())
            {
                if (!t->gpu_data_ptr())
                    throw std::invalid_argument("NemoChonk GPU control tensor is not device-resident (bind via NemoChonkStageResidency)");
                return static_cast<const float *>(t->gpu_data_ptr());
            }
            return static_cast<const float *>(t->raw_data());
        }

        float *resolveMutableFloatPtr(TensorBase *t, DeviceId device)
        {
            if (!t)
                return nullptr;
            if (device.is_gpu())
            {
                if (!t->gpu_data_ptr())
                    throw std::invalid_argument("NemoChonk GPU stage buffer is not device-resident (bind via NemoChonkStageResidency)");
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
                    throw std::invalid_argument("NemoChonk GPU scratch buffer is not device-resident (bind via NemoChonkStageResidency)");
                return t->gpu_data_ptr();
            }
            return t->raw_mutable_data();
        }

        std::uint32_t *resolveGridBarrierPtr(DeviceId device, const std::shared_ptr<TensorBase> &slot)
        {
#ifdef HAVE_CUDA
            if (device.is_cuda())
                cuda::nemochonk::ensureIQTablesInitialized(device.ordinal);
#endif
            if (!device.is_gpu())
                return nullptr;
            if (!slot || !slot->gpu_data_ptr())
                throw std::invalid_argument("NemoChonk GPU stage has no device-resident grid barrier (bind via NemoChonkStageResidency)");
            return static_cast<std::uint32_t *>(slot->gpu_data_ptr());
        }

        ITensorGemm *preparedEngine(const NemoChonkMatrixRef &ref, PreparedWeightStore *store)
        {
            if (ref.direct_engine)
                return ref.direct_engine;
            const bool has_prepared = ref.prepared_ref.kind != PreparedWeightKind::None;
            return (store && has_prepared) ? store->gemmKernel(ref.prepared_ref) : nullptr;
        }

        nemochonk::PrevEpilogueDesc resolvePrevEpilogue(
            const NemoChonkPrevEpilogueParams &ep,
            PreparedWeightStore *store,
            DeviceId device)
        {
            nemochonk::PrevEpilogueDesc out{};
            out.kind = ep.kind;
            out.rms_eps = ep.rms_eps;
            if (ep.kind == nemochonk::PrevEpilogueKind::None)
                return out;
            out.prev_ar_buf = resolveConstFloatPtr(ep.prev_ar_buf, device);
            out.hc_mix = resolveFP32ControlPtr(ep.hc_mix, device);
            out.hc_write = resolveFP32ControlPtr(ep.hc_write, device);
            out.routed_norm_w = resolveFP32ControlPtr(ep.routed_norm_w, device);
            if (ep.kind == nemochonk::PrevEpilogueKind::MoELatentUpWideResWrite ||
                ep.kind == nemochonk::PrevEpilogueKind::MTPPlainResidualMoELatentUp)
            {
                out.latent_up = resolveNemoChonkMatrixDesc(ep.latent_up, store, device);
            }
            return out;
        }

        cpu::nemochonk::CPUShortcutPrefetchContext resolveCPUShortcutPrefetch(
            const NemoChonkCPUShortcutPrefetchParams &sp,
            int layer_idx,
            PreparedWeightStore *store,
            DeviceId device)
        {
            cpu::nemochonk::CPUShortcutPrefetchContext out{};
            if (device.is_gpu() || !sp.storage_cache || !sp.handoff ||
                !sp.storage_cache->managesLayer(layer_idx))
            {
                return out;
            }
            out.storage_cache = sp.storage_cache.get();
            out.handoff = sp.handoff.get();
            out.layer_idx = layer_idx;
            out.access_phase = sp.access_phase;
            out.router_w = resolveNemoChonkMatrixDesc(sp.router_w, store, device);
            out.router_bias = resolveFP32ControlPtr(sp.router_bias, device);
            out.num_experts = sp.num_experts;
            out.top_k = sp.top_k;
            out.expert_scale = sp.expert_scale;
            out.expert_norm = sp.expert_norm;
            out.router_bias_on_logits = sp.router_bias_on_logits;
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

    bool nemochonkMatrixUsesPreparedEngine(const NemoChonkMatrixRef &ref, PreparedWeightStore *store)
    {
        ITensorGemm *engine = preparedEngine(ref, store);
        if (!engine)
            return false;
        if (const auto *cpu_packed = engine->exportCPUNativeQuantisedPackedWeights();
            cpu_packed && cpu_packed->hasInterleavedData())
        {
            return true;
        }
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) && qdesc.valid())
            return true;
        ContiguousFloatingPointWeightDescriptor fdesc{};
        return engine->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid();
    }

    nemochonk::MatrixDesc resolveNemoChonkMatrixDesc(const NemoChonkMatrixRef &ref, PreparedWeightStore *store, DeviceId device)
    {
        nemochonk::MatrixDesc desc{};
        ITensorGemm *engine = preparedEngine(ref, store);
        if (!ref.tensor && !engine)
            return desc;

        // 1. Prefer prepared NativeQuantised or floating engine (ExpertGemmRegistry or PreparedWeightStore).
        if (engine)
        {
            if (!device.is_gpu())
            {
                if (const auto *cpu_packed = engine->exportCPUNativeQuantisedPackedWeights();
                    cpu_packed && cpu_packed->hasInterleavedData())
                {
                    desc.encoding = nemochonk::MatrixEncoding::CPUNativeQuantised;
                    desc.floating_data = cpu_packed;
                    desc.rows = cpu_packed->N;
                    desc.cols = cpu_packed->K;
                    return desc;
                }
            }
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

        // 2. Contiguous floating TensorBase (e.g. FP32 router), made device-resident by NemoChonkStageResidency.
        if (!ref.tensor)
            throw std::invalid_argument("NemoChonk matrix operand missing both prepared engine and TensorBase");

        const int rows = ref.rows > 0 ? ref.rows : static_cast<int>(ref.tensor->rows());
        const int cols = ref.cols > 0 ? ref.cols : static_cast<int>(ref.tensor->cols());
        const void *ptr = nullptr;
        if (device.is_gpu())
        {
            ptr = ref.tensor->gpu_data_ptr();
            if (!ptr)
                throw std::invalid_argument("NemoChonk floating matrix operand is not device-resident (bind via NemoChonkStageResidency)");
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
        inv_.prev_epilogue = resolvePrevEpilogue(params_.prev_epilogue, params_.prepared_store, dev);
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.shortcut_out = resolveMutableFloatPtr(params_.shortcut_out, dev);
        inv_.mixer_out = resolveMutableFloatPtr(params_.mixer_out, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, params_.grid_barrier);

        inv_.hc_attn_read = resolveFP32ControlPtr(params_.hc_attn_read, dev);
        inv_.attn_norm_w = resolveFP32ControlPtr(params_.attn_norm_w, dev);
        inv_.hc_moe_read = resolveFP32ControlPtr(params_.hc_moe_read, dev);
        inv_.ffn_pre_exp_norm_w = resolveFP32ControlPtr(params_.ffn_pre_exp_norm_w, dev);
        inv_.has_moe_shortcut = params_.has_moe_shortcut;

        inv_.wq = resolveNemoChonkMatrixDesc(params_.wq, params_.prepared_store, dev);
        for (int p = 0; p < 3; ++p)
        {
            inv_.wk[p] = resolveNemoChonkMatrixDesc(params_.wk[p], params_.prepared_store, dev);
            inv_.wv[p] = resolveNemoChonkMatrixDesc(params_.wv[p], params_.prepared_store, dev);
            inv_.ssm_beta[p] = resolveNemoChonkMatrixDesc(params_.ssm_beta[p], params_.prepared_store, dev);
            inv_.conv_k_w[p] = resolveFP32ControlPtr(params_.conv_k_w[p], dev);
            inv_.conv_v_w[p] = resolveFP32ControlPtr(params_.conv_v_w[p], dev);
        }
        inv_.wg = resolveNemoChonkMatrixDesc(params_.wg, params_.prepared_store, dev);
        inv_.ssm_alpha = resolveNemoChonkMatrixDesc(params_.ssm_alpha, params_.prepared_store, dev);
        inv_.wo = resolveNemoChonkMatrixDesc(params_.wo, params_.prepared_store, dev);

        inv_.conv_q_w = resolveFP32ControlPtr(params_.conv_q_w, dev);
        inv_.ssm_a = resolveFP32ControlPtr(params_.ssm_a, dev);
        inv_.ssm_dt_bias = resolveFP32ControlPtr(params_.ssm_dt_bias, dev);
        inv_.ssm_norm_w = resolveFP32ControlPtr(params_.ssm_norm_w, dev);

        const std::size_t q_dim = static_cast<std::size_t>(params_.h_local) * params_.d_k;
        const std::size_t v_dim = static_cast<std::size_t>(params_.h_local) * params_.d_v;
        const std::size_t local_ch = q_dim + 3 * (q_dim + v_dim);
        const std::size_t conv_stride = 3 * local_ch;
        const std::size_t ssm_stride = static_cast<std::size_t>(params_.h_local) * params_.d_k * params_.d_v;

        if (params_.requests.empty())
        {
            inv_.conv_state = resolveMutableFloatPtr(params_.conv_state, dev) +
                              static_cast<std::size_t>(params_.gdp_layer_ordinal) * conv_stride;
            inv_.ssm_state = resolveMutableFloatPtr(params_.ssm_state, dev) +
                             static_cast<std::size_t>(params_.gdp_layer_ordinal) * ssm_stride;
        }
        else
        {
            inv_.conv_state = params_.requests.front().conv_state;
            inv_.ssm_state = params_.requests.front().ssm_state;
        }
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
        inv_.verifier_serial_mode = params_.verifier_serial_mode;
        cpu_shortcut_ctx_ = resolveCPUShortcutPrefetch(
            params_.cpu_shortcut_prefetch, params_.layer_idx, params_.prepared_store, dev);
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

    bool NemoChonkGDPMegakernelStage::planCPUVerifierStateRestoreRows(
        const int *rows, int requests, std::vector<CPUVerifierStateRestorePlan> &plans)
    {
        if (!device().is_cpu() || !params_.save_mtp_snapshot || !rows || requests <= 0 ||
            static_cast<std::size_t>(requests) != std::max<std::size_t>(1, params_.requests.size()))
            return false;
        if (!bound_)
            bindInvocation();
        if (!inv_.save_mtp_snapshot || !inv_.conv_snapshot || !inv_.ssm_snapshot ||
            (params_.requests.empty() && (!inv_.conv_state || !inv_.ssm_state)))
            return false;
        const std::size_t q_dim = static_cast<std::size_t>(params_.h_local) * params_.d_k;
        const std::size_t v_dim = static_cast<std::size_t>(params_.h_local) * params_.d_v;
        const std::size_t conv_elems = 3u * (q_dim + 3u * (q_dim + v_dim));
        const std::size_t ssm_elems = q_dim * static_cast<std::size_t>(params_.d_v);
        const int live_rows = inv_.device_live_rows ? *inv_.device_live_rows : inv_.max_rows;
        // Every request gets the state after its last accepted row.
        for (int request = 0; request < requests; ++request)
        {
            const auto *own = params_.requests.empty() ? nullptr : &params_.requests[static_cast<std::size_t>(request)];
            const int first = own ? own->first_row : 0;
            const int count = own ? own->rows : live_rows;
            const int row = rows[request];
            if (row < 0)
            {
                if (params_.requests.empty())
                    plans.push_back({.status = CPUVerifierStateRestorePlanStatus::NoOp});
                continue;
            }
            if (row < first || row >= first + count || row >= params_.snapshot_slots)
                return false;
            if (row == first + count - 1)
            {
                plans.push_back({
                    .status = CPUVerifierStateRestorePlanStatus::Ready,
                    .kind = CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit,
                });
                continue;
            }
            const auto copy = [&](float *live, const float *saved, std::size_t floats) {
                plans.push_back({.status = CPUVerifierStateRestorePlanStatus::Ready, .destination = live,
                                 .source = saved + static_cast<std::size_t>(row) * floats, .bytes = floats * sizeof(float)});
            };
            copy(own ? own->conv_state : inv_.conv_state, inv_.conv_snapshot, conv_elems);
            copy(own ? own->ssm_state : inv_.ssm_state, inv_.ssm_snapshot, ssm_elems);
        }
        return true;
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
            const int live_rows = inv_.device_live_rows ? *inv_.device_live_rows : inv_.max_rows;
            if (row == live_rows - 1)
                return true;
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
                row, nullptr, params_.max_rows, static_cast<void *>(stream));
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (device().is_rocm())
        {
            rocm::nemochonk::launchNemoChonkGDPRestoreSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems,
                row, nullptr, params_.max_rows, static_cast<void *>(stream));
            return true;
        }
#endif
        return false;
    }

    bool NemoChonkGDPMegakernelStage::restoreVerifierStateCaptureRows(const int *rows, int requests, void *stream)
    {
        if (!params_.save_mtp_snapshot || !rows || requests <= 0 ||
            static_cast<std::size_t>(requests) != std::max<std::size_t>(1, params_.requests.size()))
            return false;
        if (requests == 1 && params_.requests.empty())
            return restoreVerifierStateCaptureRow(rows[0], stream);
        if (device().is_gpu())
            return false;
        if (!bound_)
            bindInvocation();
        if (!inv_.save_mtp_snapshot || !inv_.conv_snapshot || !inv_.ssm_snapshot)
            return false;
        const std::size_t q_dim = static_cast<std::size_t>(params_.h_local) * params_.d_k;
        const std::size_t v_dim = static_cast<std::size_t>(params_.h_local) * params_.d_v;
        const std::size_t conv_elems = 3u * (q_dim + 3u * (q_dim + v_dim));
        const std::size_t ssm_elems = q_dim * static_cast<std::size_t>(params_.d_v);
        const int live_rows = inv_.device_live_rows ? *inv_.device_live_rows : inv_.max_rows;
        for (int request = 0; request < requests; ++request)
        {
            const auto *own = params_.requests.empty() ? nullptr : &params_.requests[static_cast<std::size_t>(request)];
            const int first = own ? own->first_row : 0;
            const int count = own ? own->rows : live_rows;
            const int row = rows[request];
            if (row < 0)
                continue;
            if (row < first || row >= first + count || row >= params_.snapshot_slots)
                return false;
            float *live_conv = own ? own->conv_state : inv_.conv_state;
            float *live_ssm = own ? own->ssm_state : inv_.ssm_state;
            if (!live_conv || !live_ssm)
                return false;
        }
        for (int request = 0; request < requests; ++request)
        {
            const auto *own = params_.requests.empty() ? nullptr : &params_.requests[static_cast<std::size_t>(request)];
            const int first = own ? own->first_row : 0;
            const int count = own ? own->rows : live_rows;
            const int row = rows[request];
            if (row < 0 || row == first + count - 1)
                continue;
            float *live_conv = own ? own->conv_state : inv_.conv_state;
            float *live_ssm = own ? own->ssm_state : inv_.ssm_state;
            cpu::nemochonk::restoreGDPSnapshotRow(
                live_conv, inv_.conv_snapshot, conv_elems,
                live_ssm, inv_.ssm_snapshot, ssm_elems, row);
        }
        return true;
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
                -1, device_row_index_view.data(), params_.max_rows, static_cast<void *>(stream));
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (device().is_rocm())
        {
            rocm::nemochonk::launchNemoChonkGDPRestoreSnapshotRow(
                inv_.conv_state, inv_.conv_snapshot, conv_elems,
                inv_.ssm_state, inv_.ssm_snapshot, ssm_elems,
                -1, device_row_index_view.data(), params_.max_rows, static_cast<void *>(stream));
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
        c.addPreallocatedOutput(nemochonk::NEMOCHONK_STREAMS, "FP32");
        c.addPreallocatedOutput(nemochonk::NEMOCHONK_MIXER_OUT, "FP32");
        if (params_.has_moe_shortcut)
            c.addPreallocatedOutput(nemochonk::NEMOCHONK_SHORTCUT, "FP32");
        return c;
    }

    bool NemoChonkGDPMegakernelStage::execute(IDeviceContext *ctx)
    {
        struct ResetReplayFlag
        {
            bool &flag;
            ~ResetReplayFlag() { flag = false; }
        } reset_replay{has_prefill_replay_rows_};
        if (!ctx)
            throw std::invalid_argument("NemoChonkGDPMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            const auto *sp = cpu_shortcut_ctx_.storage_cache ? &cpu_shortcut_ctx_ : nullptr;
            if (params_.requests.empty())
                cpu::nemochonk::executeGDP(inv_, sp);
            else
                cpu::nemochonk::executeGDP(inv_, params_.requests, sp);
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkGDP(inv_, exec.nativeStream());
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_gdp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkGDP(inv_, exec.nativeStream());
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
        inv_.prev_epilogue = resolvePrevEpilogue(params_.prev_epilogue, params_.prepared_store, dev);
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.shortcut_out = resolveMutableFloatPtr(params_.shortcut_out, dev);
        inv_.mixer_out = resolveMutableFloatPtr(params_.mixer_out, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, params_.grid_barrier);

        inv_.hc_attn_read = resolveFP32ControlPtr(params_.hc_attn_read, dev);
        inv_.attn_norm_w = resolveFP32ControlPtr(params_.attn_norm_w, dev);
        inv_.hc_moe_read = resolveFP32ControlPtr(params_.hc_moe_read, dev);
        inv_.ffn_pre_exp_norm_w = resolveFP32ControlPtr(params_.ffn_pre_exp_norm_w, dev);
        inv_.has_moe_shortcut = params_.has_moe_shortcut;
        inv_.is_mtp_plain_residual = params_.is_mtp_plain_residual;

        inv_.wq = resolveNemoChonkMatrixDesc(params_.wq, params_.prepared_store, dev);
        inv_.wk = resolveNemoChonkMatrixDesc(params_.wk, params_.prepared_store, dev);
        inv_.wv = resolveNemoChonkMatrixDesc(params_.wv, params_.prepared_store, dev);
        inv_.wo = resolveNemoChonkMatrixDesc(params_.wo, params_.prepared_store, dev);

        inv_.idx_q_norm_w = resolveFP32ControlPtr(params_.idx_q_norm_w, dev);
        inv_.idx_q_norm_b = resolveFP32ControlPtr(params_.idx_q_norm_b, dev);
        inv_.idx_k_norm_w = resolveFP32ControlPtr(params_.idx_k_norm_w, dev);
        inv_.idx_k_norm_b = resolveFP32ControlPtr(params_.idx_k_norm_b, dev);
        inv_.idx_q_b = resolveNemoChonkMatrixDesc(params_.idx_q_b, params_.prepared_store, dev);
        inv_.idx_k = resolveNemoChonkMatrixDesc(params_.idx_k, params_.prepared_store, dev);
        inv_.idx_proj = resolveNemoChonkMatrixDesc(params_.idx_proj, params_.prepared_store, dev);

        if (params_.seats.empty())
        {
        const std::size_t kv_layer_stride = static_cast<std::size_t>(params_.max_seq_len) * params_.head_dim;
        const std::size_t idx_layer_stride = static_cast<std::size_t>(params_.max_seq_len) * params_.idx_dim;
        inv_.kv_k_cache = resolveMutableFloatPtr(params_.kv_k_cache, dev) +
                          static_cast<std::size_t>(params_.mqa_layer_ordinal) * kv_layer_stride;
        inv_.kv_v_cache = resolveMutableFloatPtr(params_.kv_v_cache, dev) +
                          static_cast<std::size_t>(params_.mqa_layer_ordinal) * kv_layer_stride;
        inv_.idx_k_cache = resolveMutableFloatPtr(params_.idx_k_cache, dev) +
                           static_cast<std::size_t>(params_.mqa_layer_ordinal) * idx_layer_stride;
        }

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
        inv_.verifier_serial_mode = params_.verifier_serial_mode;
        cpu_shortcut_ctx_ = resolveCPUShortcutPrefetch(
            params_.cpu_shortcut_prefetch, params_.layer_idx, params_.prepared_store, dev);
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
            c.addPreallocatedOutput(nemochonk::NEMOCHONK_MIXER_OUT, "FP32");
        if (params_.has_moe_shortcut)
            c.addPreallocatedOutput(nemochonk::NEMOCHONK_SHORTCUT, "FP32");
        return c;
    }

    bool NemoChonkMQADSAMegakernelStage::execute(IDeviceContext *ctx)
    {
        struct ResetReplayFlag
        {
            bool &flag;
            ~ResetReplayFlag() { flag = false; }
        } reset_replay{has_prefill_replay_rows_};
        if (!ctx)
            throw std::invalid_argument("NemoChonkMQADSAMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            const auto *sp = cpu_shortcut_ctx_.storage_cache ? &cpu_shortcut_ctx_ : nullptr;
            if (params_.seats.empty())
            {
                cpu::nemochonk::executeMQADSA(inv_, sp);
                if (params_.cpu_kv_cache)
                {
                    const int live_rows = inv_.device_live_rows ? *inv_.device_live_rows : inv_.max_rows;
                    params_.cpu_kv_cache->advanceExternalSequenceMetadata(0, live_rows);
                }
                return true;
            }
            const PhysicalPagePool::FrameSection keys_values{static_cast<std::size_t>(params_.section)};
            const PhysicalPagePool::FrameSection index{keys_values.index + 1};
            const int rows = params_.max_rows / static_cast<int>(params_.seats.size());
            const auto width = static_cast<std::size_t>(params_.head_dim) * sizeof(float);
            std::vector<cpu::nemochonk::MQARequest> requests;
            for (auto *seat : params_.seats)
            {
                const auto kv = seat->openRows(keys_values);
                requests.push_back({.first_row = static_cast<int>(requests.size()) * rows, .rows = rows,
                    .key = kv.part(0, width), .value = kv.part(width, width), .index = seat->openRows(index)});
                if (kv.rows() - kv.firstFresh() != rows)
                    throw std::logic_error("NemoChonk serving seats and graph rows disagree");
            }
            cpu::nemochonk::executeMQADSA(inv_, requests, sp);
            for (auto *seat : params_.seats)
            {
                seat->completeRows(keys_values);
                seat->completeRows(index);
            }
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkMQADSA(inv_, exec.nativeStream());
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_mqa_dsa_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkMQADSA(inv_, exec.nativeStream());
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
        cpu_storage_ctx_ = cpu::nemochonk::CPUFFNMoEStorageContext{};
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.attn_out = resolveConstFloatPtr(params_.attn_out, dev);
        inv_.shortcut_in = resolveConstFloatPtr(params_.shortcut_in, dev);
        inv_.output_buf = resolveMutableFloatPtr(params_.output_buf, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, params_.grid_barrier);

        inv_.hc_attn_mix = resolveFP32ControlPtr(params_.hc_attn_mix, dev);
        inv_.hc_attn_write = resolveFP32ControlPtr(params_.hc_attn_write, dev);
        inv_.hc_ffn_read = resolveFP32ControlPtr(params_.hc_ffn_read, dev);
        inv_.ffn_norm_w = resolveFP32ControlPtr(params_.ffn_norm_w, dev);
        inv_.is_mtp_plain_residual = params_.is_mtp_plain_residual;
        inv_.is_moe = params_.is_moe;

        if (!params_.is_moe)
        {
            inv_.dense_up = resolveNemoChonkMatrixDesc(params_.dense_up, params_.prepared_store, dev);
            inv_.dense_down = resolveNemoChonkMatrixDesc(params_.dense_down, params_.prepared_store, dev);
        }
        else
        {
            inv_.shared_up = resolveNemoChonkMatrixDesc(params_.shared_up, params_.prepared_store, dev);
            inv_.shared_down = resolveNemoChonkMatrixDesc(params_.shared_down, params_.prepared_store, dev);
            inv_.router_w = resolveNemoChonkMatrixDesc(params_.router_w, params_.prepared_store, dev);
            inv_.router_bias = resolveFP32ControlPtr(params_.router_bias, dev);
            inv_.latent_down = resolveNemoChonkMatrixDesc(params_.latent_down, params_.prepared_store, dev);

            const bool cpu_ssd_backed =
                !dev.is_gpu() && params_.cpu_expert_storage_cache &&
                params_.cpu_expert_storage_cache->managesLayer(params_.layer_idx);
            if (cpu_ssd_backed)
            {
                cpu_storage_ctx_.storage_cache = params_.cpu_expert_storage_cache.get();
                cpu_storage_ctx_.handoff = params_.cpu_shortcut_handoff.get();
                cpu_storage_ctx_.layer_idx = params_.layer_idx;
                cpu_storage_ctx_.next_moe_layer_idx = params_.next_moe_layer_idx;
                cpu_storage_ctx_.access_phase = params_.cpu_access_phase;
                inv_.expert_intermediate = params_.resolved_expert_intermediate > 0
                    ? params_.resolved_expert_intermediate : params_.expert_intermediate;
            }
            else
            {
                // Routed-expert descriptor tables are resolved and made resident by
                // NemoChonkStageResidency at graph build time; the stage only binds them.
                if (!params_.routed_up_table || !params_.routed_down_table)
                    throw std::invalid_argument("NemoChonkFFNMoEMegakernelStage L" + std::to_string(params_.layer_idx) +
                                                " has no routed-expert descriptor tables (bind via NemoChonkStageResidency)");
                inv_.routed_fast_q8_mxfp4 = params_.routed_fast_q8_mxfp4;
                inv_.routed_fast_cuda_hot = params_.routed_fast_cuda_hot;
                inv_.expert_intermediate = params_.resolved_expert_intermediate > 0
                    ? params_.resolved_expert_intermediate : params_.expert_intermediate;
                if (dev.is_gpu())
                {
                    if (!params_.routed_up_table->gpu_data_ptr() || !params_.routed_down_table->gpu_data_ptr())
                        throw std::invalid_argument("NemoChonkFFNMoEMegakernelStage routed-expert tables are not device-resident");
                    inv_.routed_up_exps = reinterpret_cast<const nemochonk::MatrixDesc *>(params_.routed_up_table->gpu_data_ptr());
                    inv_.routed_down_exps = reinterpret_cast<const nemochonk::MatrixDesc *>(params_.routed_down_table->gpu_data_ptr());
                }
                else
                {
                    inv_.routed_up_exps = reinterpret_cast<const nemochonk::MatrixDesc *>(params_.routed_up_table->raw_data());
                    inv_.routed_down_exps = reinterpret_cast<const nemochonk::MatrixDesc *>(params_.routed_down_table->raw_data());
                }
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
        inv_.verifier_serial_mode = params_.verifier_serial_mode;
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
        c.addInput(nemochonk::NEMOCHONK_MIXER_OUT, "FP32");
        c.addInput(params_.streams_buffer_id, "FP32");
        if (params_.is_moe && params_.shortcut_in)
            c.addInput(nemochonk::NEMOCHONK_SHORTCUT, "FP32");
        c.addPreallocatedOutput(params_.output_buf_id, "FP32");
        c.addPreallocatedOutput(params_.streams_buffer_id, "FP32");
        return c;
    }

    bool NemoChonkFFNMoEMegakernelStage::execute(IDeviceContext *ctx)
    {
        struct ResetReplayFlag
        {
            bool &flag;
            ~ResetReplayFlag() { flag = false; }
        } reset_replay{has_prefill_replay_rows_};
        if (!ctx)
            throw std::invalid_argument("NemoChonkFFNMoEMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            const auto *sc = cpu_storage_ctx_.storage_cache ? &cpu_storage_ctx_ : nullptr;
            cpu::nemochonk::executeFFNMoE(inv_, sc);
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkFFNMoE(inv_, exec.nativeStream());
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_ffn_moe_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkFFNMoE(inv_, exec.nativeStream());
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
        inv_.prev_epilogue = resolvePrevEpilogue(params_.prev_epilogue, params_.prepared_store, dev);
        inv_.streams = resolveMutableFloatPtr(params_.streams, dev);
        inv_.embd_in = resolveConstFloatPtr(params_.embd_in, dev);
        inv_.hidden_in = resolveConstFloatPtr(params_.hidden_in, dev);
        inv_.output = resolveMutableFloatPtr(params_.output, dev);
        inv_.pre_norm_hidden_out = resolveMutableFloatPtr(params_.pre_norm_hidden_out, dev);
        inv_.scratch = resolveScratchPtr(params_.scratch, dev);
        inv_.scratch_bytes = params_.scratch ? (params_.scratch->numel() * sizeof(std::int32_t)) : 0;
        inv_.grid_barrier = resolveGridBarrierPtr(dev, params_.grid_barrier);

        inv_.hc_head_read = resolveFP32ControlPtr(params_.hc_head_read, dev);
        inv_.norm_w = resolveFP32ControlPtr(params_.norm_w, dev);
        inv_.hnorm_w = resolveFP32ControlPtr(params_.hnorm_w, dev);
        if (params_.mode == nemochonk::HeadMTPMegakernelInvocation::Mode::MTPInputMix)
            inv_.eh_proj = resolveNemoChonkMatrixDesc(params_.eh_proj, params_.prepared_store, dev);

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
        struct ResetReplayFlag
        {
            bool &flag;
            ~ResetReplayFlag() { flag = false; }
        } reset_replay{has_prefill_replay_rows_};
        if (!ctx)
            throw std::invalid_argument("NemoChonkHeadMTPMegakernelStage::execute requires non-null IDeviceContext");
        if (!bound_)
            bindInvocation();
        if (ctx->backendType() == ComputeBackendType::CPU)
        {
            cpu::nemochonk::executeHeadMTP(inv_);
            if (params_.cpu_kv_cache)
            {
                const int live_rows = inv_.device_live_rows ? *inv_.device_live_rows : inv_.max_rows;
                params_.cpu_kv_cache->advanceExternalSequenceMetadata(0, live_rows);
            }
            return true;
        }
#ifdef HAVE_CUDA
        if (ctx->backendType() == ComputeBackendType::GPU_CUDA)
        {
            const auto exec = gpuExecution();
            cuda::nemochonk::launchNemoChonkHeadMTP(inv_, exec.nativeStream());
            PerfStatsCollector::addCounter("nemochonk_megakernel", "cuda_head_mtp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
#ifdef HAVE_ROCM
        if (ctx->backendType() == ComputeBackendType::GPU_ROCM)
        {
            const auto exec = gpuExecution();
            rocm::nemochonk::launchNemoChonkHeadMTP(inv_, exec.nativeStream());
            PerfStatsCollector::addCounter("nemochonk_megakernel", "rocm_head_mtp_calls", 1.0,
                                           "graph_capture", device().toString());
            return true;
        }
#endif
        throw std::runtime_error("NemoChonkHeadMTPMegakernelStage: unsupported backend");
    }

} // namespace llaminar2
