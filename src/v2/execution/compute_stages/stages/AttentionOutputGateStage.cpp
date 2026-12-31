/**
 * @file AttentionOutputGateStage.cpp
 * @brief Apply sigmoid gating to an explicit participant-local packed prefix.
 *
 * Retained arenas can be wider than the sharded prefill activation so they can
 * also hold full decode/GDN outputs. Kernel work, snapshot extents and estimates
 * share the graph's live geometry; none may interpret allocation width as data.
 */

#include "AttentionOutputGateStage.h"
#include "../../../tensors/Tensors.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../../../kernels/cpu/primitives/SIMDFastExp.h"

// GPU kernel declarations
#ifdef HAVE_CUDA
extern "C" bool cudaGDN_attention_output_gate(
    const float *input, const float *gate, float *output,
    int size, int device_idx, void *stream, const llaminar2::ActivationQ8Target *q8);
#endif
#ifdef HAVE_ROCM
extern "C" bool rocmGDN_attention_output_gate(
    const float *input, const float *gate, float *output,
    int size, int device_idx, void *stream);
#endif

namespace llaminar2
{

    // ========================================================================
    // Named ISA implementations: attention_gate_row
    // out[i] = sigmoid(gate[i]) * input[i]
    // ========================================================================

    void attention_gate_row_scalar(const float *gate_row, const float *inp_row,
                                   float *out_row, size_t cols)
    {
        for (size_t j = 0; j < cols; ++j)
        {
            const float sig = cpu::simd_math::fastSigmoidfScalar(gate_row[j]);
            out_row[j] = sig * inp_row[j];
        }
    }

#if defined(__AVX2__)
    void attention_gate_row_avx2(const float *gate_row, const float *inp_row,
                                 float *out_row, size_t cols)
    {
        size_t j = 0;
        const size_t vec_end = cols & ~static_cast<size_t>(7);
        for (; j < vec_end; j += 8)
        {
            __m256 vg = _mm256_loadu_ps(gate_row + j);
            __m256 vsig = cpu::simd_math::fastSigmoidfAVX2(vg);
            __m256 vinp = _mm256_loadu_ps(inp_row + j);
            _mm256_storeu_ps(out_row + j, _mm256_mul_ps(vsig, vinp));
        }
        for (; j < cols; ++j)
        {
            const float sig = cpu::simd_math::fastSigmoidfScalar(gate_row[j]);
            out_row[j] = sig * inp_row[j];
        }
    }
#endif

#if defined(__AVX512F__)
    void attention_gate_row_avx512(const float *gate_row, const float *inp_row,
                                   float *out_row, size_t cols)
    {
        size_t j = 0;
        const size_t vec_end = cols & ~static_cast<size_t>(15);
        for (; j < vec_end; j += 16)
        {
            __m512 vg = _mm512_loadu_ps(gate_row + j);
            __m512 vsig = cpu::simd_math::fastSigmoidfAVX512(vg);
            __m512 vinp = _mm512_loadu_ps(inp_row + j);
            _mm512_storeu_ps(out_row + j, _mm512_mul_ps(vsig, vinp));
        }
        for (; j < cols; ++j)
        {
            const float sig = cpu::simd_math::fastSigmoidfScalar(gate_row[j]);
            out_row[j] = sig * inp_row[j];
        }
    }
#endif

    inline void attention_gate_row(const float *gate_row, const float *inp_row,
                                   float *out_row, size_t cols)
    {
        const ISALevel isa = activeISALevel();
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            attention_gate_row_avx512(gate_row, inp_row, out_row, cols);
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            attention_gate_row_avx2(gate_row, inp_row, out_row, cols);
            return;
        }
#endif
        (void)isa;
        attention_gate_row_scalar(gate_row, inp_row, out_row, cols);
    }

    // ========================================================================
    // End named ISA implementations
    // ========================================================================

    void applyCPUAttentionOutputGateRange(
        const float *gate_row, const float *inp_row, float *out_row, size_t count)
    {
        attention_gate_row(gate_row, inp_row, out_row, count);
    }

    AttentionOutputGateStage::AttentionOutputGateStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        (void)liveElementCount();
        if (params_.publish_q8)
        {
            if (!params_.device_id.is_cuda() || !params_.output || params_.output->native_type() != TensorType::FP32)
                throw std::invalid_argument("AttentionOutputGateStage publishes INT8 rows from FP32 on CUDA only");
            publishQ8(params_.seq_len, params_.feature_dim);
        }
    }

    size_t AttentionOutputGateStage::liveElementCount() const
    {
        if (params_.seq_len <= 0 || params_.feature_dim <= 0 ||
            params_.seq_len > std::numeric_limits<int>::max() / params_.feature_dim)
        {
            throw std::invalid_argument(
                "AttentionOutputGateStage requires positive explicit live rows/columns fitting the native int element-count ABI");
        }
        return static_cast<size_t>(params_.seq_len) * static_cast<size_t>(params_.feature_dim);
    }

    void AttentionOutputGateStage::validateLiveCapacity(
        const TensorBase &tensor, const char *role) const
    {
        if (tensor.numel() < liveElementCount())
            throw std::invalid_argument(
                std::string("AttentionOutputGateStage live prefix exceeds ") + role + " capacity");
    }

    bool AttentionOutputGateStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(ctx, "AttentionOutputGateStage"))
            return false;

        if (!ensureRequiredPointers("AttentionOutputGateStage",
                                    {{"input", params_.input},
                                     {"gate", params_.gate},
                                     {"output", params_.output}}))
            return false;

        auto *input_base = requireTensorBasePtr(params_.input, "input");
        auto *gate_base = requireTensorBasePtr(params_.gate, "gate");
        auto *output_base = requireTensorBasePtr(params_.output, "output");

        if (!input_base || !gate_base || !output_base)
        {
            LOG_ERROR("[AttentionOutputGateStage] Tensor cast failed");
            return false;
        }

        const int seq_len = params_.seq_len;
        const size_t cols = static_cast<size_t>(params_.feature_dim);
        const size_t total = liveElementCount();
        validateLiveCapacity(*input_base, "input");
        validateLiveCapacity(*gate_base, "gate");
        validateLiveCapacity(*output_base, "output");

        // GPU dispatch path
        if (params_.device_id.is_gpu())
        {
            void *stream = gpuStream();
            const StageGPUExecution execution = gpuExecution();
            execution.requirePreparedInput(const_cast<TensorBase *>(input_base));
            execution.requirePreparedInput(const_cast<TensorBase *>(gate_base));
            execution.requirePreparedOutput(output_base);

            const float *inp_gpu = static_cast<const float *>(input_base->gpu_data_ptr());
            const float *gate_gpu = static_cast<const float *>(gate_base->gpu_data_ptr());
            float *out_gpu = static_cast<float *>(output_base->gpu_data_ptr());
            int dev_idx = params_.device_id.toKernelDeviceIndex();

#ifdef HAVE_CUDA
            if (params_.device_id.is_cuda())
            {
                const ActivationQ8Target q8 = q8Target();
                bool ok = cudaGDN_attention_output_gate(
                    inp_gpu, gate_gpu, out_gpu,
                    static_cast<int>(total), dev_idx, stream, publishes() ? &q8 : nullptr);
                if (ok && publishes())
                    PublishedActivationQ8::publish(out_gpu, q8, stream);
                if (!ok)
                {
                    LOG_ERROR("[AttentionOutputGateStage] CUDA kernel failed");
                    return false;
                }
                return true;
            }
#endif
#ifdef HAVE_ROCM
            if (params_.device_id.is_rocm())
            {
                bool ok = rocmGDN_attention_output_gate(
                    inp_gpu, gate_gpu, out_gpu,
                    static_cast<int>(total), dev_idx, stream);
                if (!ok)
                {
                    LOG_ERROR("[AttentionOutputGateStage] ROCm kernel failed");
                    return false;
                }
                return true;
            }
#endif
        }

        const float *input_data = input_base->data();
        const float *gate_data = gate_base->data();
        float *output_data = output_base->mutable_data();

        if (!input_data || !gate_data || !output_data)
        {
            LOG_ERROR("[AttentionOutputGateStage] Null data pointer");
            return false;
        }

        // output[i] = sigmoid(gate[i]) * input[i]
        auto do_work = [&]()
        {
#pragma omp for schedule(static)
            for (int t = 0; t < seq_len; ++t)
            {
                const size_t row_off = static_cast<size_t>(t) * cols;
                attention_gate_row(gate_data + row_off, input_data + row_off,
                                   output_data + row_off, cols);
            }
        };
        OMP_WORKSHARE_REGION(do_work);

        LOG_DEBUG("[AttentionOutputGateStage] Executed: seq_len=" << seq_len
                                                                  << " cols=" << cols
                                                                  << " total=" << total);
        return true;
    }

    size_t AttentionOutputGateStage::estimatedFlops() const
    {
        // sigmoid (4 ops) + multiply (1 op) per element
        return liveElementCount() * 5;
    }

    size_t AttentionOutputGateStage::estimatedMemoryBytes() const
    {
        // Read input + gate, write output (each float)
        return liveElementCount() * 3 * sizeof(float);
    }

    bool AttentionOutputGateStage::supportsBackend(ComputeBackendType backend) const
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

    StageDumpInfo AttentionOutputGateStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        auto *input_base = dynamic_cast<TensorBase *>(params_.input);
        auto *gate_base = dynamic_cast<TensorBase *>(params_.gate);
        auto *output_base = dynamic_cast<TensorBase *>(params_.output);
        (void)liveElementCount();
        const size_t rows = static_cast<size_t>(params_.seq_len);
        const size_t cols = static_cast<size_t>(params_.feature_dim);

        if (input_base)
        {
            validateLiveCapacity(*input_base, "input");
            info.addInput("input", input_base, rows, cols);
        }
        if (gate_base)
        {
            validateLiveCapacity(*gate_base, "gate");
            info.addInput("gate", gate_base, rows, cols);
        }
        if (output_base)
        {
            validateLiveCapacity(*output_base, "output");
            info.addOutput("output", output_base, rows, cols);
        }

        return info;
    }

    StageBufferRequirements AttentionOutputGateStage::getBufferRequirements() const
    {
        return {};
    }

    StageBufferContract AttentionOutputGateStage::bufferContract() const
    {
        StageBufferContract contract;
        if (params_.input_buffer_id)
            contract.addInput(*params_.input_buffer_id);
        if (params_.gate_buffer_id)
            contract.addInput(*params_.gate_buffer_id);
        if (params_.output_buffer_id)
            contract.addOutput(*params_.output_buffer_id);
        return contract;
    }

} // namespace llaminar2
