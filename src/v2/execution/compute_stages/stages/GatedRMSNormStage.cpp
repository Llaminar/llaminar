/**
 * @file GatedRMSNormStage.cpp
 * @brief Implementation of gated RMS normalization stage
 */

#include "GatedRMSNormStage.h"
#include "../../../tensors/Tensors.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"

#include <cmath>
#include <stdexcept>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
#include "../../../kernels/cpu/simd/AVX2Helpers.h"
#endif

// GPU kernel declarations
#ifdef HAVE_CUDA
extern "C" bool cudaGDN_gated_rmsnorm(
    const float *input, const float *gate, const float *gamma,
    float *output,
    int seq_len, int d_model, int norm_dim, int gamma_period,
    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
    int device_idx, void *stream, const llaminar2::ActivationQ8Target *q8);
#endif
#ifdef HAVE_ROCM
extern "C" bool rocmGDN_gated_rmsnorm(
    const float *input, const float *gate, const float *gamma,
    float *output,
    int seq_len, int d_model, int norm_dim, int gamma_period,
    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
    int device_idx, void *stream);
#endif

namespace llaminar2
{

    // ========================================================================
    // Named ISA implementations: gated_rmsnorm_group
    // Per-group: RMS normalize, apply gamma (with optional +1), gate (with optional SiLU)
    // ========================================================================

    void gated_rmsnorm_group_scalar(const float *input_data, const float *gate_data,
                                    const float *gamma_data, float *output_data,
                                    size_t offset, size_t norm_dim, size_t gamma_period,
                                    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        float sum_sq = 0.0f;
        for (size_t j = 0; j < norm_dim; ++j)
        {
            const float v = input_data[offset + j];
            sum_sq += v * v;
        }
        const float rms = std::sqrt(sum_sq / static_cast<float>(norm_dim) + eps);
        const float inv_rms = 1.0f / rms;

        for (size_t j = 0; j < norm_dim; ++j)
        {
            const float normalized = input_data[offset + j] * inv_rms;
            const float gamma_eff = subtract_one
                                        ? (1.0f + gamma_data[j % gamma_period])
                                        : gamma_data[j % gamma_period];
            const float gate_val = gate_data[offset + j];
            const float gate_act = gate_activation == GatedNormActivation::Identity ? gate_val :
                (gate_activation == GatedNormActivation::SiLU ? gate_val : 1.0f) /
                    (1.0f + std::exp(-gate_val));
            output_data[offset + j] = normalized * gamma_eff * gate_act;
        }
    }

#if defined(__AVX2__)
    void gated_rmsnorm_group_avx2(const float *input_data, const float *gate_data,
                                  const float *gamma_data, float *output_data,
                                  size_t offset, size_t norm_dim, size_t gamma_period,
                                  float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        __m256 vsum_sq = _mm256_setzero_ps();
        const size_t nd_vec = norm_dim & ~static_cast<size_t>(7);
        size_t j = 0;
        for (; j < nd_vec; j += 8)
        {
            __m256 vv = _mm256_loadu_ps(input_data + offset + j);
            vsum_sq = _mm256_fmadd_ps(vv, vv, vsum_sq);
        }
        float sum_sq = avx2::hsum_ps(vsum_sq);
        for (; j < norm_dim; ++j)
        {
            const float v = input_data[offset + j];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(norm_dim) + eps);

        const __m256 vinv_rms = _mm256_set1_ps(inv_rms);
        const __m256 vone = _mm256_set1_ps(1.0f);
        j = 0;
        for (; j < nd_vec; j += 8)
        {
            __m256 vnorm = _mm256_mul_ps(_mm256_loadu_ps(input_data + offset + j), vinv_rms);
            __m256 vgamma = _mm256_loadu_ps(gamma_data + (j % gamma_period));
            if (subtract_one)
                vgamma = _mm256_add_ps(vone, vgamma);
            __m256 vgate = _mm256_loadu_ps(gate_data + offset + j);
            __m256 vgate_act;
            if (gate_activation == GatedNormActivation::SiLU)
                vgate_act = avx2::fast_silu(vgate);
            else if (gate_activation == GatedNormActivation::Sigmoid)
                vgate_act = avx2::fast_sigmoid(vgate);
            else
                vgate_act = vgate;
            _mm256_storeu_ps(output_data + offset + j, _mm256_mul_ps(_mm256_mul_ps(vnorm, vgamma), vgate_act));
        }
        for (; j < norm_dim; ++j)
        {
            const float normalized = input_data[offset + j] * inv_rms;
            const float gamma_eff = subtract_one ? (1.0f + gamma_data[j % gamma_period]) : gamma_data[j % gamma_period];
            const float gate_val = gate_data[offset + j];
            const float gate_act = gate_activation == GatedNormActivation::Identity ? gate_val :
                (gate_activation == GatedNormActivation::SiLU ? gate_val : 1.0f) /
                    (1.0f + std::exp(-gate_val));
            output_data[offset + j] = normalized * gamma_eff * gate_act;
        }
    }
#endif

#if defined(__AVX512F__)
    void gated_rmsnorm_group_avx512(const float *input_data, const float *gate_data,
                                    const float *gamma_data, float *output_data,
                                    size_t offset, size_t norm_dim, size_t gamma_period,
                                    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        __m512 vsum_sq = _mm512_setzero_ps();
        const size_t nd_vec = norm_dim & ~static_cast<size_t>(15);
        size_t j = 0;
        for (; j < nd_vec; j += 16)
        {
            __m512 vv = _mm512_loadu_ps(input_data + offset + j);
            vsum_sq = _mm512_fmadd_ps(vv, vv, vsum_sq);
        }
        float sum_sq = _mm512_reduce_add_ps(vsum_sq);
        for (; j < norm_dim; ++j)
        {
            const float v = input_data[offset + j];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(norm_dim) + eps);

        const __m512 vinv_rms = _mm512_set1_ps(inv_rms);
        const __m512 vone = _mm512_set1_ps(1.0f);
        const __m512 vneg1 = _mm512_set1_ps(-1.0f);
        j = 0;
        for (; j < nd_vec; j += 16)
        {
            __m512 vnorm = _mm512_mul_ps(_mm512_loadu_ps(input_data + offset + j), vinv_rms);
            __m512 vgamma = _mm512_loadu_ps(gamma_data + (j % gamma_period));
            if (subtract_one)
                vgamma = _mm512_add_ps(vone, vgamma);
            __m512 vgate = _mm512_loadu_ps(gate_data + offset + j);
            __m512 vgate_act;
            if (gate_activation != GatedNormActivation::Identity)
            {
                __m512 neg_g = _mm512_mul_ps(vgate, vneg1);
                neg_g = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), neg_g));
                const __m512 vlog2e = _mm512_set1_ps(1.4426950408889634f);
                const __m512 vln2 = _mm512_set1_ps(0.6931471805599453f);
                __m512 neg_g_scaled = _mm512_mul_ps(neg_g, vlog2e);
                __m512 vn = _mm512_roundscale_ps(neg_g_scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m512 vf = _mm512_sub_ps(neg_g_scaled, vn);
                __m512 vp = _mm512_fmadd_ps(_mm512_set1_ps(0.0013333558146428f), vf, _mm512_set1_ps(0.0096181291076285f));
                vp = _mm512_fmadd_ps(vp, vf, _mm512_set1_ps(0.0555041086648216f));
                vp = _mm512_fmadd_ps(vp, vf, _mm512_set1_ps(0.2402265069591007f));
                vp = _mm512_fmadd_ps(vp, vf, vln2);
                vp = _mm512_fmadd_ps(vp, vf, vone);
                __m512i vi_n = _mm512_add_epi32(_mm512_cvtps_epi32(vn), _mm512_set1_epi32(127));
                __m512 v2n = _mm512_castsi512_ps(_mm512_slli_epi32(vi_n, 23));
                __m512 vexp = _mm512_mul_ps(vp, v2n);
                __m512 vsig = _mm512_div_ps(vone, _mm512_add_ps(vone, vexp));
                vgate_act = gate_activation == GatedNormActivation::SiLU
                                ? _mm512_mul_ps(vgate, vsig) : vsig;
            }
            else
            {
                vgate_act = vgate;
            }
            _mm512_storeu_ps(output_data + offset + j, _mm512_mul_ps(_mm512_mul_ps(vnorm, vgamma), vgate_act));
        }
        for (; j < norm_dim; ++j)
        {
            const float normalized = input_data[offset + j] * inv_rms;
            const float gamma_eff = subtract_one ? (1.0f + gamma_data[j % gamma_period]) : gamma_data[j % gamma_period];
            const float gate_val = gate_data[offset + j];
            const float gate_act = gate_activation == GatedNormActivation::Identity ? gate_val :
                (gate_activation == GatedNormActivation::SiLU ? gate_val : 1.0f) /
                    (1.0f + std::exp(-gate_val));
            output_data[offset + j] = normalized * gamma_eff * gate_act;
        }
    }
#endif

    inline void gated_rmsnorm_group(const float *input_data, const float *gate_data,
                                    const float *gamma_data, float *output_data,
                                    size_t offset, size_t norm_dim, size_t gamma_period,
                                    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        const ISALevel isa = activeISALevel();
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            gated_rmsnorm_group_avx512(input_data, gate_data, gamma_data, output_data,
                                       offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            gated_rmsnorm_group_avx2(input_data, gate_data, gamma_data, output_data,
                                     offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
            return;
        }
#endif
        (void)isa;
        gated_rmsnorm_group_scalar(input_data, gate_data, gamma_data, output_data,
                                   offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
    }

    void applyCPUGatedRMSNormGroup(
        const float *input_data, const float *gate_data,
        const float *gamma_data, float *output_data,
        size_t offset, size_t norm_dim, size_t gamma_period,
        float eps, bool subtract_one, GatedNormActivation gate_activation)
    {
        gated_rmsnorm_group(input_data, gate_data, gamma_data, output_data,
                            offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
    }

    GatedRMSNormStage::GatedRMSNormStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (!validGatedNormActivation(params_.gate_activation))
            throw std::invalid_argument("GatedRMSNormStage requires an explicit supported gate activation");
        if (params_.publish_q8)
        {
            if (!params_.device_id.is_cuda() || !params_.output || params_.output->native_type() != TensorType::FP32)
                throw std::invalid_argument("GatedRMSNormStage publishes INT8 rows from FP32 on CUDA only");
            publishQ8(params_.seq_len, params_.feature_dim);
        }
    }

    bool GatedRMSNormStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(ctx, "GatedRMSNormStage"))
            return false;

        if (!ensureRequiredPointers("GatedRMSNormStage",
                                    {{"input", params_.input},
                                     {"gate", params_.gate},
                                     {"output", params_.output},
                                     {"gamma", const_cast<ITensor *>(params_.gamma)}}))
            return false;

        auto *input_base = requireTensorBasePtr(params_.input, "input");
        auto *gate_base = requireTensorBasePtr(params_.gate, "gate");
        auto *output_base = requireTensorBasePtr(params_.output, "output");
        auto *gamma_base = dynamic_cast<const TensorBase *>(params_.gamma);

        if (!input_base || !gate_base || !output_base || !gamma_base)
        {
            LOG_ERROR("[GatedRMSNormStage] Tensor cast failed");
            return false;
        }

        const int seq_len = (params_.seq_len > 0)
                                ? params_.seq_len
                                : static_cast<int>(input_base->rows());

        const size_t backing_dim = input_base->shape().size() > 1 ? input_base->shape()[1] : input_base->numel();
        const size_t d_model = params_.feature_dim > 0
                                   ? static_cast<size_t>(params_.feature_dim)
                                   : backing_dim;
        const size_t gate_dim = gate_base->shape().size() > 1 ? gate_base->shape()[1] : gate_base->numel();
        const size_t output_dim = output_base->shape().size() > 1 ? output_base->shape()[1] : output_base->numel();
        if (d_model == 0 || d_model > backing_dim || d_model > gate_dim || d_model > output_dim)
        {
            LOG_ERROR("[GatedRMSNormStage] Invalid feature width: feature_dim=" << d_model
                                                                                << " input_width=" << backing_dim
                                                                                << " gate_width=" << gate_dim
                                                                                << " output_width=" << output_dim);
            return false;
        }

        // Determine normalization dimension. When norm_dim > 0, normalize
        // over chunks of norm_dim (per-head normalization). Otherwise, full d_model.
        const size_t norm_dim = (params_.norm_dim > 0)
                                    ? static_cast<size_t>(params_.norm_dim)
                                    : d_model;
        if (norm_dim == 0 || (d_model % norm_dim) != 0)
        {
            LOG_ERROR("[GatedRMSNormStage] Invalid norm width: feature_dim=" << d_model
                                                                             << " norm_dim=" << norm_dim);
            return false;
        }
        const float eps = params_.eps;
        const bool subtract_one = params_.subtract_one;
        const llaminar2::GatedNormActivation gate_activation = params_.gate_activation;

        // Gamma weight may be smaller than norm_dim (e.g., [d_v=128] with full-row
        // norm over value_dim=2048). In this case, gamma cycles every gamma_period elements.
        const size_t gamma_numel = gamma_base->numel();
        const size_t gamma_period = (gamma_numel < norm_dim) ? gamma_numel : norm_dim;

        // GPU dispatch path — do NOT call data()/mutable_data() before this check!
        // Those calls trigger D2H transfers when tensors are GPU-authoritative,
        // then the GPU path re-uploads them (wasteful round-trip).
        if (params_.device_id.is_gpu())
        {
            // Coherence is handled by the executor via bufferContract():
            //   - Arena inputs (ATTN_OUTPUT, GDN_Z) via prepareForRead
            //   - Model weights (gamma) via contract.weight_tensors
            //   - Output (ATTN_OUTPUT) via prepareForWrite + markWritten
            const float *inp_gpu = static_cast<const float *>(input_base->active_data_ptr());
            const float *gate_gpu = static_cast<const float *>(gate_base->active_data_ptr());
            const float *gamma_gpu = static_cast<const float *>(gamma_base->active_data_ptr());
            float *out_gpu = static_cast<float *>(output_base->active_mutable_data_ptr());
            int dev_idx = params_.device_id.toKernelDeviceIndex();
            void *stream = gpuStream();

#ifdef HAVE_CUDA
            if (params_.device_id.is_cuda())
            {
                const ActivationQ8Target q8 = q8Target();
                bool ok = cudaGDN_gated_rmsnorm(
                    inp_gpu, gate_gpu, gamma_gpu, out_gpu,
                    seq_len, static_cast<int>(d_model),
                    static_cast<int>(norm_dim), static_cast<int>(gamma_period),
                    eps, subtract_one, gate_activation,
                    dev_idx, stream, publishes() ? &q8 : nullptr);
                if (ok && publishes())
                    PublishedActivationQ8::publish(out_gpu, q8, stream);
                if (!ok)
                {
                    LOG_ERROR("[GatedRMSNormStage] CUDA kernel failed");
                    return false;
                }
                return true;
            }
#endif
#ifdef HAVE_ROCM
            if (params_.device_id.is_rocm())
            {
                bool ok = rocmGDN_gated_rmsnorm(
                    inp_gpu, gate_gpu, gamma_gpu, out_gpu,
                    seq_len, static_cast<int>(d_model),
                    static_cast<int>(norm_dim), static_cast<int>(gamma_period),
                    eps, subtract_one, gate_activation,
                    dev_idx, stream);
                if (!ok)
                {
                    LOG_ERROR("[GatedRMSNormStage] ROCm kernel failed");
                    return false;
                }
                return true;
            }
#endif
        }

        // CPU path: extract host pointers (only reached when NOT on GPU)
        const float *input_data = input_base->data();
        const float *gate_data = gate_base->data();
        const float *gamma_data = gamma_base->data();
        float *output_data = output_base->mutable_data();

        if (!input_data || !gate_data || !gamma_data || !output_data)
        {
            LOG_ERROR("[GatedRMSNormStage] Null data pointer");
            return false;
        }

        const size_t n_groups = d_model / norm_dim;

        const int total_work = seq_len * static_cast<int>(n_groups);

        // Fast serial path for decode (seq_len=1): OMP fork/join overhead
        // dominates when total_work ≤ ~16 items. Run directly.
        if (total_work <= 16)
        {
            for (int work_idx = 0; work_idx < total_work; ++work_idx)
            {
                const int t = work_idx / static_cast<int>(n_groups);
                const size_t g = work_idx % n_groups;
                const size_t offset = static_cast<size_t>(t) * d_model + g * norm_dim;
                gated_rmsnorm_group(input_data, gate_data, gamma_data, output_data,
                                    offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
            }
        }
        else
        {
            auto do_work = [&]()
            {
#pragma omp for schedule(static)
                for (int work_idx = 0; work_idx < total_work; ++work_idx)
                {
                    const int t = work_idx / static_cast<int>(n_groups);
                    const size_t g = work_idx % n_groups;
                    const size_t offset = static_cast<size_t>(t) * d_model + g * norm_dim;
                    gated_rmsnorm_group(input_data, gate_data, gamma_data, output_data,
                                        offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
                }
            };
            OMP_WORKSHARE_REGION(do_work);
        }

        LOG_DEBUG("[GatedRMSNormStage] Executed: seq_len=" << seq_len
                                                           << " d_model=" << d_model
                                                           << " norm_dim=" << norm_dim
                                                           << " n_groups=" << n_groups
                                                           << " gate_activation=" << static_cast<int>(params_.gate_activation)
                                                           << " subtract_one=" << params_.subtract_one);
        return true;
    }

    size_t GatedRMSNormStage::estimatedFlops() const
    {
        auto *input_base = dynamic_cast<TensorBase *>(params_.input);
        if (!input_base)
            return 0;
        // RMSNorm (~3 ops/element) + gate multiply (1 op/element)
        return input_base->numel() * 4;
    }

    size_t GatedRMSNormStage::estimatedMemoryBytes() const
    {
        auto *input_base = dynamic_cast<TensorBase *>(params_.input);
        if (!input_base)
            return 0;
        // Read input + gate + gamma, write output
        return input_base->numel() * 4 * sizeof(float);
    }

    bool GatedRMSNormStage::supportsBackend(ComputeBackendType backend) const
    {
        switch (backend)
        {
        case ComputeBackendType::CPU:
            return true;
#ifdef HAVE_CUDA
        case ComputeBackendType::GPU_CUDA:
            return true;
#endif
#ifdef HAVE_ROCM
        case ComputeBackendType::GPU_ROCM:
            return true;
#endif
        default:
            return false;
        }
    }

    StageDumpInfo GatedRMSNormStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;

        // Use actual seq_len dimensions, not the buffer capacity.
        // Output cols = same as input cols (norm doesn't change dimension).
        auto *out_base = dynamic_cast<const TensorBase *>(params_.output);
        if (out_base)
        {
            const size_t rows = params_.seq_len > 0
                                    ? static_cast<size_t>(params_.seq_len)
                                    : out_base->rows();
            const size_t cols = params_.feature_dim > 0
                                    ? static_cast<size_t>(params_.feature_dim)
                                    : out_base->cols();
            info.addOutput("output", params_.output, rows, cols);
        }

        return info;
    }

    StageBufferRequirements GatedRMSNormStage::getBufferRequirements() const
    {
        return {};
    }

    StageBufferContract GatedRMSNormStage::bufferContract() const
    {
        if (!params_.input_buffer_id || !params_.gate_buffer_id || !params_.output_buffer_id)
            return {};

        StageBufferContract contract;
        if (*params_.input_buffer_id == *params_.output_buffer_id)
        {
            contract.addInOut(*params_.input_buffer_id);
        }
        else
        {
            contract.addInput(*params_.input_buffer_id);
            contract.addOutput(*params_.output_buffer_id);
        }
        contract.addInput(*params_.gate_buffer_id);
        // gamma is a model weight, not arena-managed
        if (params_.gamma)
            contract.addWeight(const_cast<ITensor *>(params_.gamma));
        return contract;
    }

} // namespace llaminar2
