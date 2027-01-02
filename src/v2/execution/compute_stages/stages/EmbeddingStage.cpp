/**
 * @file EmbeddingStage.cpp
 * @brief Participant-local embedding execution and prepared-weight contracts.
 *
 * Quantized sources consume model-owned native source handles, while native floating
 * sources use their raw resident storage. Wrappers are resolved through the
 * unpacking interface's actual capability, never their C++ inheritance alone.
 */

#include "EmbeddingStage.h"
#include "../../../utils/DebugEnv.h"
#include "../../../tensors/Tensors.h"
#include "../../../transfer/TransferEngine.h"
#include "../../../utils/Logger.h"
#include "../../../utils/KernelProfiler.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../../kernels/KernelFactory.h"
#include "../../../loaders/PreparedWeightStore.h"
#include <cstring>
#include <iomanip>

namespace llaminar2
{

    // =============================================================================
    // EmbeddingStage Implementation
    // =============================================================================

    EmbeddingStage::EmbeddingStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
    }

    bool EmbeddingStage::validatePreparedWeights(std::string *error) const
    {
        auto *embed_base = dynamic_cast<const TensorBase *>(params_.embed_table);
        if (!embed_base || !params_.device_id.is_gpu())
            return true;

        // FP32 weights already resident on GPU do not need prepared embedding data.
        if (!IINT8Unpackable::fromTensor(embed_base))
            return true;

        if (!params_.prepared_store || !params_.prepared_ref.has_value())
        {
            if (error) *error = "EmbeddingStage requires PreparedWeightStore and PreparedWeightRef for quantized GPU embedding";
            return false;
        }

        if (!params_.prepared_store->contains(params_.prepared_ref.value()) ||
            !params_.prepared_store->embeddingHandle(params_.prepared_ref.value()))
        {
            if (error) *error = "EmbeddingStage PreparedWeightRef is not present in PreparedWeightStore or has no embedding handle";
            return false;
        }

        const auto *handle = params_.prepared_store->embeddingHandle(params_.prepared_ref.value());
        const auto expected = NativeEmbeddingLayout::forSource(
            embed_base->native_type(), embed_base->rows(), params_.d_model);
        if (handle->tensor != embed_base || handle->device_id != params_.device_id ||
            !handle->weights || handle->weights->device_id != params_.device_id ||
            handle->weights->layout != expected || !handle->weights->device_data ||
            handle->weights->vocab_size != embed_base->rows() ||
            handle->weights->d_model != params_.d_model)
        {
            if (error) *error = "EmbeddingStage native prepared source/device/layout mismatch";
            return false;
        }
        if (error)
            error->clear();
        return true;
    }

    ITensorEmbedding *EmbeddingStage::getOrCreateKernel()
    {
        // Create kernel using stage's device_id (NOT output tensor's device_ member)
        // This ensures GPU kernels are created when the stage is assigned to GPU,
        // even if the output tensor was allocated with a CPU device initially.
        auto *output_base = dynamic_cast<TensorBase *>(params_.output);
        if (!output_base)
        {
            LOG_ERROR("[EmbeddingStage::getOrCreateKernel] Output not TensorBase");
            return nullptr;
        }

        if (!dynamic_cast<FP32Tensor *>(output_base) &&
            !dynamic_cast<BF16Tensor *>(output_base) &&
            !dynamic_cast<FP16Tensor *>(output_base) &&
            !dynamic_cast<Q8_1Tensor *>(output_base))
        {
            LOG_ERROR("[EmbeddingStage::getOrCreateKernel] Unsupported output tensor type: "
                      << output_base->dtype_name());
            return nullptr;
        }

        auto *kernel = getOrRefreshKernelByTensorType(
            cached_kernel_,
            cached_kernel_tensor_type_,
            output_base,
            [&]()
            {
                return llaminar::v2::kernels::KernelFactory::getOrCreateEmbedding(output_base, params_.device_id);
            });
        if (!kernel)
        {
            LOG_ERROR("[EmbeddingStage::getOrCreateKernel] Failed to resolve embedding kernel for "
                      << output_base->dtype_name());
            return nullptr;
        }

        if (params_.device_id.is_gpu() && params_.prepared_store && params_.prepared_ref.has_value())
        {
            const auto *handle = params_.prepared_store->embeddingHandle(params_.prepared_ref.value());
            if (!handle)
            {
                LOG_ERROR("[EmbeddingStage::getOrCreateKernel] Prepared embedding ref was provided but no handle was found in PreparedWeightStore");
                return nullptr;
            }
            kernel->setPreparedEmbeddingHandle(handle);
        }

        auto dev_type = llaminar::v2::kernels::KernelFactory::getDeviceType(params_.device_id);

        LOG_TRACE("[EmbeddingStage::getOrCreateKernel] Created "
                  << (dev_type == DeviceType::CUDA   ? "CUDA"
                      : dev_type == DeviceType::ROCm ? "ROCm"
                                                     : "CPU")
                  << " embedding kernel for " << output_base->dtype_name() << " output");

        return kernel;
    }

    IWorkspaceConsumer *EmbeddingStage::getKernelAsWorkspaceConsumer()
    {
        auto *kernel = getOrCreateKernel();
        if (!kernel)
        {
            return nullptr;
        }
        return dynamic_cast<IWorkspaceConsumer *>(kernel);
    }

    void EmbeddingStage::prepareForRetainedTeam(IDeviceContext *)
    {
        if (cpuRetainedTeamMode() == CPURetainedTeamMode::None)
            return;
        auto *kernel = getOrCreateKernel();
        auto *embed_table_base = dynamic_cast<const TensorBase *>(params_.embed_table);
        if (kernel && embed_table_base)
        {
            const int local_vocab_size = params_.local_vocab_size > 0
                                             ? params_.local_vocab_size
                                             : static_cast<int>(embed_table_base->rows());
            kernel->setVocabRange(params_.vocab_offset, local_vocab_size);
            kernel->setAllowOutOfRangeTokenIds(allowsZeroOutput());
        }
    }

    bool EmbeddingStage::execute(IDeviceContext *ctx)
    {
        const bool in_collective_team =
            ::llaminar::v2::inLexicalWorkshare() &&
            cpuRetainedTeamMode() == CPURetainedTeamMode::CollectiveTeam;
        if (in_collective_team && cached_kernel_)
        {
            auto *embed_table_base = dynamic_cast<const TensorBase *>(params_.embed_table);
            auto *output_base = dynamic_cast<TensorBase *>(params_.output);
            if (!embed_table_base || !output_base || !params_.token_ids ||
                params_.num_tokens <= 0 || params_.d_model <= 0)
            {
                return false;
            }
            ::llaminar::v2::ScopedCollectiveWorkshare collective_scope;
            return cached_kernel_->apply_tensor(
                embed_table_base, params_.token_ids, params_.num_tokens,
                params_.d_model, output_base, params_.mpi_ctx,
                params_.device_id.toKernelDeviceIndex());
        }

        LOG_TRACE("[EmbeddingStage] Execute: num_tokens=" << params_.num_tokens
                                                          << " d_model=" << params_.d_model
                                                          << " vocab_size=" << params_.vocab_size);

        // Validate inputs
        if (!ensureRequiredPointers("EmbeddingStage", {
                                                          {"embed_table", params_.embed_table},
                                                          {"output", params_.output},
                                                      }))
        {
            return false;
        }

        if (!params_.token_ids && !params_.token_ids_device && !params_.token_batches)
        {
            LOG_ERROR("[EmbeddingStage] No token input provided");
            return false;
        }

        if (params_.num_tokens <= 0 || params_.d_model <= 0)
        {
            LOG_ERROR("[EmbeddingStage] Invalid dimensions");
            return false;
        }

        // Check if output is Q16_1 - needs special handling since there's no native kernel
        if (params_.output->native_type() == TensorType::Q16_1)
        {
            return executeQ16_1Output();
        }

        // Use the same approach as EmbeddingOp in Qwen2Pipeline:
        // Get the embedding kernel from the output tensor (IActivationTensor::createEmbedding)
        // This handles automatic type dispatch for FP32, Q8_1, etc.

        // Cast ITensor* to TensorBase* for CPU operations
        auto *embed_table_base = requireTensorBasePtr(params_.embed_table, "embed_table");
        auto *output_base = requireTensorBasePtr(params_.output, "output");
        if (!embed_table_base || !output_base)
        {
            LOG_ERROR("[EmbeddingStage] GPU tensors not yet supported");
            return false;
        }

        auto *activation = dynamic_cast<IActivationTensor *>(output_base);
        if (!activation)
        {
            LOG_ERROR("[EmbeddingStage] Output tensor must implement IActivationTensor");
            return false;
        }

        // Use cached kernel (enables workspace binding for GPU kernels)
        auto *kernel = getOrCreateKernel();
        if (!kernel)
        {
            LOG_ERROR("[EmbeddingStage] Failed to create embedding kernel");
            return false;
        }

        // Thread GPU stream for graph capture
        bindStageStream(kernel);

        const int local_vocab_size = params_.local_vocab_size > 0
                         ? params_.local_vocab_size
                         : static_cast<int>(embed_table_base->rows());
        kernel->setVocabRange(params_.vocab_offset, local_vocab_size);
        kernel->setAllowOutOfRangeTokenIds(allowsZeroOutput());
        kernel->setDynamicLiveRowsDevice(params_.token_batches ? nullptr : params_.live_rows_device);

        // Handle batched vs single sequence input
        if (params_.token_batches)
        {
            // Batched input: flatten token batches with padding
            const int batch_size = static_cast<int>(params_.token_batches->size());
            const int padded_len = params_.padded_seq_len;
            const int total_positions = batch_size * padded_len;

            std::vector<int> flat_token_ids(total_positions, 0); // Zero-initialized for padding

            int global_idx = 0;
            for (int b = 0; b < batch_size; ++b)
            {
                const auto &tokens = (*params_.token_batches)[b];
                const int seq_len = static_cast<int>(tokens.size());

                // Copy actual tokens
                for (int i = 0; i < seq_len && i < padded_len; ++i)
                {
                    flat_token_ids[global_idx + i] = tokens[i];
                }
                global_idx += padded_len;
            }

            // Delegate to kernel's apply_tensor - handles all type dispatch internally
            if (!kernel->apply_tensor(embed_table_base, flat_token_ids.data(), total_positions,
                                      params_.d_model, output_base, params_.mpi_ctx, params_.device_id.toKernelDeviceIndex()))
            {
                LOG_ERROR("[EmbeddingStage] Kernel apply_tensor failed (batched)");
                return false;
            }

            // Zero out padding positions in output
            // This matches what EmbeddingOp does in its execute_batched
            global_idx = 0;
            for (int b = 0; b < batch_size; ++b)
            {
                const auto &tokens = (*params_.token_batches)[b];
                const int seq_len = static_cast<int>(tokens.size());

                for (int i = seq_len; i < padded_len; ++i)
                {
                    zero_output_row(params_.output, global_idx + i, params_.d_model);
                }
                global_idx += padded_len;
            }
        }
        else
        {
            // Single sequence input: delegate directly to kernel
            // For GPU MTP sidecar/verifier graphs, token_ids may be a harmless
            // stable host shadow while token_ids_device is the real execution
            // source. Rebind the device pointer here as well as in
            // updateDynamicParams(); cached graph stages can be replayed after
            // their token source changes, and this host-side state update keeps
            // the embedding kernel from falling back to the shadow sentinel.
            if (params_.token_ids_device)
            {
                kernel->setDynamicDeviceTokenIds(
                    params_.token_ids_device,
                    params_.num_tokens);
            }
            if (!kernel->apply_tensor(embed_table_base, params_.token_ids, params_.num_tokens,
                                      params_.d_model, output_base, params_.mpi_ctx, params_.device_id.toKernelDeviceIndex()))
            {
                LOG_ERROR("[EmbeddingStage] Kernel apply_tensor failed");
                return false;
            }
        }

        // Direct/manual GPU execution owns its tensor event. Graph-managed
        // execution owns coherence through BufferArena/DeviceGraphExecutor.
        if (params_.device_id.type != DeviceType::CPU && !params_.output_buffer_id.has_value())
        {
            auto *output_base_tb = dynamic_cast<TensorBase *>(params_.output);
            if (output_base_tb)
                gpuExecution().publish(output_base_tb);
        }

        // DEBUG: Log embedding output for parity debugging (guard expensive fp32_data() call)
        // Skip on GPU to avoid D2H transfers in multi-device execution
        if (Logger::getInstance().shouldLog(LogLevel::VERBOSITY_DEBUG) && !params_.device_id.is_gpu())
        {
            const float *out_data = params_.output->fp32_data();
            if (out_data && params_.num_tokens > 0)
            {
                LOG_DEBUG("[EmbeddingStage] output[0:8]=" << std::setprecision(6)
                                                          << out_data[0] << "," << out_data[1] << "," << out_data[2] << "," << out_data[3] << ","
                                                          << out_data[4] << "," << out_data[5] << "," << out_data[6] << "," << out_data[7]
                                                          << " device_id=" << params_.device_id.to_string());
            }
        }

        return true;
    }

    bool EmbeddingStage::executeQ16_1Output()
    {
        // Q16_1 output: Do FP32 embedding lookup, then quantize to Q16_1
        // This is used for HybridQ16 mode where the residual stream is Q16_1
        LOG_DEBUG("[EmbeddingStage] Q16_1 output path: FP32 lookup + quantization");

        auto *q16_output = dynamic_cast<Q16_1Tensor *>(params_.output);
        if (!q16_output)
        {
            LOG_ERROR("[EmbeddingStage] Failed to cast output to Q16_1Tensor");
            return false;
        }

        // Get embedding table data (always FP32)
        const float *embed_data = params_.embed_table->data();
        if (!embed_data)
        {
            LOG_ERROR("[EmbeddingStage] Null embedding table data");
            return false;
        }

        const int num_tokens = params_.token_ids ? params_.num_tokens
                                                 : static_cast<int>(params_.token_batches->size() * params_.padded_seq_len);
        const int d_model = params_.d_model;

        // Allocate temporary FP32 buffer for embedding lookup
        std::vector<float> fp32_buffer(static_cast<size_t>(num_tokens) * d_model);

        // Handle batched vs single sequence input
        if (params_.token_batches)
        {
            // Batched input: flatten token batches with padding
            const int batch_size = static_cast<int>(params_.token_batches->size());
            const int padded_len = params_.padded_seq_len;

            int global_idx = 0;
            for (int b = 0; b < batch_size; ++b)
            {
                const auto &tokens = (*params_.token_batches)[b];
                const int seq_len = static_cast<int>(tokens.size());

                // Copy actual embeddings
                for (int i = 0; i < seq_len && i < padded_len; ++i)
                {
                    const int token_id = tokens[i];
                    std::memcpy(fp32_buffer.data() + (global_idx + i) * d_model,
                                embed_data + token_id * d_model,
                                d_model * sizeof(float));
                }
                // Zero out padding positions
                for (int i = seq_len; i < padded_len; ++i)
                {
                    std::memset(fp32_buffer.data() + (global_idx + i) * d_model, 0, d_model * sizeof(float));
                }
                global_idx += padded_len;
            }
        }
        else
        {
            // Single sequence: direct embedding lookup
            for (int t = 0; t < num_tokens; ++t)
            {
                const int token_id = params_.token_ids[t];
                std::memcpy(fp32_buffer.data() + t * d_model,
                            embed_data + token_id * d_model,
                            d_model * sizeof(float));
            }
        }

        // Quantize FP32 → Q16_1 using the partial copy method
        // Only quantize the rows we actually filled, not the entire tensor
        if (!q16_output->copyFrom_fp32_rows(fp32_buffer.data(), static_cast<size_t>(num_tokens)))
        {
            LOG_ERROR("[EmbeddingStage] Failed to quantize FP32 to Q16_1");
            return false;
        }

        LOG_DEBUG("[EmbeddingStage] Q16_1 output: " << num_tokens << " tokens quantized");
        return true;
    }

    /**
     * @brief Zero out a row of the output tensor (for padding)
     *
     * Handles FP32, Q8_1, and Q16_1 output formats.
     */
    void EmbeddingStage::zero_output_row(ITensor *output, int row_idx, int d_model)
    {
        // Cast to TensorBase for CPU operations
        auto *output_base = dynamic_cast<TensorBase *>(output);
        if (!output_base)
        {
            LOG_ERROR("[EmbeddingStage::zero_output_row] GPU tensors not yet supported");
            return;
        }

        TensorType output_type = output_base->native_type();

        if (output_type == TensorType::FP32)
        {
            float *data = const_cast<float *>(output_base->fp32_data());
            if (data)
            {
                std::memset(data + row_idx * d_model, 0, d_model * sizeof(float));
            }
        }
        else if (output_type == TensorType::Q8_1)
        {
            // For Q8_1, zero out the blocks for this row
            auto *q8_1_output = dynamic_cast<Q8_1Tensor *>(output_base);
            if (q8_1_output)
            {
                // Q8_1 has 32 elements per block
                const int block_size = 32;
                const int blocks_per_row = (d_model + block_size - 1) / block_size;
                Q8_1Block *blocks = q8_1_output->mutable_typed_data();

                if (blocks)
                {
                    for (int b = 0; b < blocks_per_row; ++b)
                    {
                        Q8_1Block &block = blocks[row_idx * blocks_per_row + b];
                        block.d = 0.0f;
                        std::memset(block.qs, 0, 32);
                    }
                }
            }
        }
        else if (output_type == TensorType::Q16_1)
        {
            // For Q16_1, zero out the blocks for this row
            auto *q16_1_output = dynamic_cast<Q16_1Tensor *>(output_base);
            if (q16_1_output)
            {
                // Q16_1 has 32 elements per block
                const int block_size = 32;
                const int blocks_per_row = (d_model + block_size - 1) / block_size;
                Q16_1Block *blocks = q16_1_output->mutable_typed_data();

                if (blocks)
                {
                    for (int b = 0; b < blocks_per_row; ++b)
                    {
                        Q16_1Block &block = blocks[row_idx * blocks_per_row + b];
                        block.d = 0.0f;
                        block.sum_qs = 0;
                        std::memset(block.qs, 0, sizeof(block.qs));
                    }
                }
            }
        }
    }

    size_t EmbeddingStage::estimatedFlops() const
    {
        // Embedding is pure memory ops, no FLOPs
        return 0;
    }

    size_t EmbeddingStage::estimatedMemoryBytes() const
    {
        // Read: embed_table[token_id] for each token
        // Write: output[num_tokens, d_model]
        return params_.num_tokens * params_.d_model * sizeof(float) * 2;
    }

    bool EmbeddingStage::supportsBackend(ComputeBackendType backend) const
    {
        // EmbeddingStage supports GPU backends when CUDA is enabled
        // KernelFactory::createEmbedding() provides CUDA implementation
        switch (backend)
        {
        case ComputeBackendType::CPU:
            return true;
#ifdef HAVE_CUDA
        case ComputeBackendType::GPU_CUDA:
            return true; // CUDAEmbeddingKernelT is available via KernelFactory
#endif
#ifdef HAVE_ROCM
        case ComputeBackendType::GPU_ROCM:
            return false; // ROCm embedding not yet implemented
#endif
        default:
            return false;
        }
    }

    StageDumpInfo EmbeddingStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;

        // Weight: embedding table (must be added for coherence to upload to GPU!)
        if (params_.embed_table)
        {
            info.addWeight("embed_table", params_.embed_table);
        }

        if (params_.output)
        {
            info.addOutput("embeddings", params_.output,
                           params_.num_tokens, params_.d_model);
        }

        info.addScalarInt("num_tokens", params_.num_tokens);
        info.addScalarInt("d_model", params_.d_model);
        info.addScalarInt("vocab_size", params_.vocab_size);
        info.addScalarInt("device_id", params_.device_id.toKernelDeviceIndex());

        return info;
    }

    StageBufferRequirements EmbeddingStage::getBufferRequirements() const
    {
        StageBufferRequirements reqs;

        if (!params_.embed_table || !params_.output)
            return reqs; // Empty if tensors not set

        // WEIGHT buffer (embedding table - read-only)
        BufferTensorType embed_type = toBufferTensorType(params_.embed_table->native_type());
        reqs.addWeight("embed_table",
                       {static_cast<size_t>(params_.vocab_size), static_cast<size_t>(params_.d_model)},
                       embed_type);

        // OUTPUT buffer (embeddings)
        BufferTensorType out_type = toBufferTensorType(params_.output->native_type());
        reqs.addOutput("output",
                       {static_cast<size_t>(params_.num_tokens), static_cast<size_t>(params_.d_model)},
                       out_type);

        // Note: token_ids is a raw int* pointer, not a TensorBase, so we don't
        // declare it as a buffer (it's typically a small CPU array)

        return reqs;
    }

    StageBufferContract EmbeddingStage::bufferContract() const
    {
        if (!params_.output_buffer_id)
            return {};

        auto contract = StageBufferContract::build()
                            .addOutput(*params_.output_buffer_id);
        // Quantized GPU embeddings consume the PreparedWeightStore-owned
        // native-block allocation. Floating-point and CPU embeddings read the raw
        // source tensor directly.
        if (params_.embed_table)
        {
            auto *source = const_cast<ITensor *>(params_.embed_table);
            const auto *base = dynamic_cast<const TensorBase *>(params_.embed_table);
            if (params_.device_id.is_gpu() &&
                IINT8Unpackable::fromTensor(base))
            {
                contract.addPreparedWeight(
                    source,
                    params_.prepared_store,
                    params_.prepared_ref.value_or(PreparedWeightRef{}));
            }
            else
            {
                contract.addWeight(source);
            }
        }
        return contract;
    }

} // namespace llaminar2
