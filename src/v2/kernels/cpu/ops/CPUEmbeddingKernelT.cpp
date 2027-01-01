/**
 * @file CPUEmbeddingKernelT.cpp
 * @brief CPU native-source embedding lookup with explicit activation conversion
 *
 * Quantized source bytes and original scales remain immutable. Only requested
 * vocabulary rows are decoded; output precision belongs to the activation tensor.
 * No source-table requantization or global derived-weight cache is retained.
 *
 * @author David Sanftenberg
 */

#include "CPUEmbeddingKernelT.h"
#include "../../../tensors/SIMDHelpers.h"
#include "../../../tensors/TensorSlice.h"
#include "../../../tensors/FP16Utils.h"
#include "../../../utils/KernelProfiler.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"
#include <cstring>
#include <string>
#include <type_traits>
#include "utils/Logger.h"

namespace llaminar2
{

    namespace
    {
        /**
         * @brief Minimum token count before standalone CPU embedding lookup forks an OpenMP team.
         *
         * Keeps M=1 decode and compact grouped verifier batches fork-free outside a
         * retained team while parallelizing large prefill chunks (e.g. 512..16384 rows)
         * across physical cores with bit-exact independent row evaluation.
         */
        constexpr int kParallelEmbeddingMinRows = 64;

        /**
         * @brief Execute an independent per-row embedding kernel across [0, num_tokens).
         *
         * Inside an enclosing OpenMP region (@ref ::llaminar::v2::inLexicalWorkshare),
         * MasterSingle callers invoke this kernel on Thread 0 alone while workers wait,
         * so execution stays strictly serial unless every worker entered a
         * @ref ::llaminar::v2::ScopedCollectiveWorkshare (`EmbeddingStage` CollectiveTeam).
         * Outside an enclosing team, small batches (< @ref kParallelEmbeddingMinRows)
         * run serially to avoid decode fork overhead, while large prefill chunks fork
         * one tracked team via @ref OMP_WORKSHARE_REGION.
         */
        template <typename RowFn>
        void forEachEmbeddingRow(int num_tokens, RowFn &&fn)
        {
            if (num_tokens <= 1)
            {
                if (num_tokens == 1)
                    fn(0);
                return;
            }
            if (::llaminar::v2::inLexicalWorkshare())
            {
                if (!::llaminar::v2::inCollectiveWorkshare())
                {
                    for (int row = 0; row < num_tokens; ++row)
                        fn(row);
                    return;
                }
            }
            else if (num_tokens < kParallelEmbeddingMinRows)
            {
                for (int row = 0; row < num_tokens; ++row)
                    fn(row);
                return;
            }
            auto work = [&]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < num_tokens; ++row)
                    fn(row);
            };
            OMP_WORKSHARE_REGION(work);
        }
        /**
         * @brief Publish proof that a compact verifier lookup used one grouped API call.
         *
         * Embedding rows are independent, so the economical grouped CPU path is a
         * single loop over M token IDs. M=1 calls are the serial oracle and do not
         * emit this counter.
         */
        void recordCPUGroupedEmbeddingCall(
            const TensorBase *embed_table,
            const TensorBase *output,
            int num_tokens,
            int d_model,
            const char *weight_route)
        {
            if (num_tokens < 2)
                return;
            if (::llaminar::v2::inLexicalWorkshare() && omp_get_thread_num() != 0)
                return;

            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_embedding_grouped_verifier_rows_calls",
                1.0,
                "verifier",
                DeviceId::cpu().to_string(),
                {{"weight_format", tensorTypeName(embed_table->native_type())},
                 {"output_format", tensorTypeName(output->native_type())},
                 {"verifier_rows", std::to_string(num_tokens)},
                 {"d_model", std::to_string(d_model)},
                 {"weight_route", weight_route},
                 {"token_source", "host"},
                 {"invocation_policy", "single_grouped_call"}});
        }

        inline void applyFP32Rows(
            const float *embed_data,
            const int *token_ids,
            int num_tokens,
            int d_model,
            float *output,
            bool vocab_parallel,
            int vocab_offset,
            int local_vocab_size)
        {
            if (!vocab_parallel)
            {
                forEachEmbeddingRow(num_tokens, [&](int i)
                {
                    int token_id = token_ids[i];
                    std::memcpy(output + static_cast<size_t>(i) * d_model,
                                embed_data + static_cast<size_t>(token_id) * d_model,
                                static_cast<size_t>(d_model) * sizeof(float));
                });
                return;
            }
            forEachEmbeddingRow(num_tokens, [&](int i)
            {
                int token_id = token_ids[i];
                int local_id = token_id - vocab_offset;
                if (local_id < 0 || local_id >= local_vocab_size)
                {
                    std::memset(output + static_cast<size_t>(i) * d_model, 0,
                                static_cast<size_t>(d_model) * sizeof(float));
                    return;
                }
                std::memcpy(output + static_cast<size_t>(i) * d_model,
                            embed_data + static_cast<size_t>(local_id) * d_model,
                            static_cast<size_t>(d_model) * sizeof(float));
            });
        }
    } // namespace

    template <typename TensorT>
    bool CPUEmbeddingKernelT<TensorT>::apply(
        const float *embed_data,
        const int *token_ids,
        int num_tokens,
        int d_model,
        float *output,
        const IMPIContext *mpi_ctx,
        int device_idx)
    {
        if constexpr (std::is_same_v<TensorT, FP32Tensor>)
        {
            (void)mpi_ctx;
            (void)device_idx;

            if (!embed_data || !token_ids || !output)
            {
                return false;
            }

            applyFP32Rows(embed_data, token_ids, num_tokens, d_model, output,
                          vocab_parallel_, vocab_offset_, local_vocab_size_);
            return true;
        }
        else
        {
            return false;
        }
    }

    template <typename TensorT>
    bool CPUEmbeddingKernelT<TensorT>::apply_bf16(
        const float *embed_data,
        const int *token_ids,
        int num_tokens,
        int d_model,
        uint16_t *output,
        const IMPIContext *mpi_ctx,
        int device_idx)
    {
        if constexpr (std::is_same_v<TensorT, BF16Tensor>)
        {
            (void)mpi_ctx;
            (void)device_idx;

            if (!embed_data || !token_ids || !output)
            {
                return false;
            }

            // Lookup FP32 embeddings, convert to BF16 (with vocab-parallel sharding support)
            forEachEmbeddingRow(num_tokens, [&](int i)
            {
                int token_id = token_ids[i];
                int local_id = vocab_parallel_ ? token_id - vocab_offset_ : token_id;
                if (vocab_parallel_ && (local_id < 0 || local_id >= local_vocab_size_))
                {
                    // Token belongs to a different rank's shard — output zeros
                    std::memset(output + static_cast<size_t>(i) * d_model, 0,
                                static_cast<size_t>(d_model) * sizeof(uint16_t));
                    return;
                }
                const float *embed_row = embed_data + static_cast<size_t>(local_id) * d_model;
                uint16_t *out_row = output + static_cast<size_t>(i) * d_model;

                for (int j = 0; j < d_model; ++j)
                {
                    out_row[j] = simd::fp32_to_bf16(embed_row[j]);
                }
            });

            return true;
        }
        else
        {
            return false;
        }
    }

    template <typename TensorT>
    bool CPUEmbeddingKernelT<TensorT>::apply_fp16(
        const float *embed_data,
        const int *token_ids,
        int num_tokens,
        int d_model,
        uint16_t *output,
        const IMPIContext *mpi_ctx,
        int device_idx)
    {
        if constexpr (std::is_same_v<TensorT, FP16Tensor>)
        {
            (void)mpi_ctx;
            (void)device_idx;

            if (!embed_data || !token_ids || !output)
            {
                return false;
            }

            // Lookup FP32 embeddings, convert to FP16 (with vocab-parallel sharding support)
            forEachEmbeddingRow(num_tokens, [&](int i)
            {
                int token_id = token_ids[i];
                int local_id = vocab_parallel_ ? token_id - vocab_offset_ : token_id;
                if (vocab_parallel_ && (local_id < 0 || local_id >= local_vocab_size_))
                {
                    // Token belongs to a different rank's shard — output zeros
                    std::memset(output + static_cast<size_t>(i) * d_model, 0,
                                static_cast<size_t>(d_model) * sizeof(uint16_t));
                    return;
                }
                const float *embed_row = embed_data + static_cast<size_t>(local_id) * d_model;
                uint16_t *out_row = output + static_cast<size_t>(i) * d_model;

                for (int j = 0; j < d_model; ++j)
                {
                    out_row[j] = simd::fp32_to_fp16(embed_row[j]);
                }
            });

            return true;
        }
        else
        {
            return false;
        }
    }

    template <typename TensorT>
    bool CPUEmbeddingKernelT<TensorT>::apply_q8_1(
        const float *embed_data,
        const int *token_ids,
        int num_tokens,
        int d_model,
        void *output,
        const IMPIContext *mpi_ctx,
        int device_idx)
    {
        if constexpr (std::is_same_v<TensorT, Q8_1Tensor>)
        {
            (void)mpi_ctx;
            (void)device_idx;

            if (!embed_data || !token_ids || !output)
            {
                return false;
            }

            // Q8_1 block count per row: d_model / 32 (32 elements per block)
            const int blocks_per_row = d_model / 32;
            if (d_model % 32 != 0)
            {
                return false; // d_model must be multiple of 32 for Q8_1
            }

            Q8_1Block *output_blocks = static_cast<Q8_1Block *>(output);

            // Lookup FP32 embeddings, quantize to Q8_1 (with vocab-parallel sharding support)
            forEachEmbeddingRow(num_tokens, [&](int i)
            {
                int token_id = token_ids[i];
                int local_id = vocab_parallel_ ? token_id - vocab_offset_ : token_id;
                Q8_1Block *out_row = output_blocks + static_cast<size_t>(i) * blocks_per_row;

                if (vocab_parallel_ && (local_id < 0 || local_id >= local_vocab_size_))
                {
                    // Token belongs to a different rank's shard — output zero blocks
                    std::memset(out_row, 0, static_cast<size_t>(blocks_per_row) * sizeof(Q8_1Block));
                    return;
                }

                const float *embed_row = embed_data + static_cast<size_t>(local_id) * d_model;

                // Quantize FP32 row to Q8_1 blocks using SIMD primitives
                simd::quantize_fp32_to_q8_1_blocks(embed_row, out_row, d_model);
            });

            return true;
        }
        else
        {
            return false;
        }
    }

    template <typename TensorT>
    bool CPUEmbeddingKernelT<TensorT>::apply_tensor(
        const TensorBase *embed_table,
        const int *token_ids,
        int num_tokens,
        int d_model,
        TensorBase *output,
        const IMPIContext *mpi_ctx,
        int device_idx)
    {
        KERNEL_PROFILE_SCOPE(KernelType::EMBEDDING);
        if (!embed_table || !token_ids || !output || num_tokens <= 0 || d_model <= 0)
        {
            return false;
        }

        if (embed_table->cols() != static_cast<size_t>(d_model) ||
            output->numel() < static_cast<size_t>(num_tokens) * static_cast<size_t>(d_model))
            return false;

        // Compute vocab-parallel sharding state into stack-local variables so
        // CollectiveTeam execution inside a retained OpenMP team never races on
        // kernel member fields.
        int local_vocab_size = 0;
        int vocab_offset = 0;
        if (explicit_vocab_range_)
        {
            local_vocab_size = local_vocab_size_ > 0
                                   ? local_vocab_size_
                                   : static_cast<int>(embed_table->rows());
            vocab_offset = vocab_offset_;
        }
        else
        {
            local_vocab_size = static_cast<int>(embed_table->rows());
            vocab_offset = 0;
            if (mpi_ctx && mpi_ctx->world_size() > 1)
            {
                vocab_offset = mpi_ctx->rank() * local_vocab_size;
            }
        }
        const bool vocab_parallel = explicit_vocab_range_ ||
                                    (mpi_ctx && mpi_ctx->world_size() > 1) ||
                                    vocab_offset != 0 ||
                                    local_vocab_size < static_cast<int>(embed_table->rows());
        if (!::llaminar::v2::inLexicalWorkshare())
        {
            local_vocab_size_ = local_vocab_size;
            vocab_offset_ = vocab_offset;
            vocab_parallel_ = vocab_parallel;
        }

        // =====================================================================
        // Fast path: FP32 embedding table — no dequantization needed
        // =====================================================================
        if (embed_table->native_type() == TensorType::FP32)
        {
            const float *embed_data = embed_table->data();
            if (!embed_data)
                return false;

            if constexpr (std::is_same_v<TensorT, FP32Tensor>)
            {
                if (output->native_type() != TensorType::FP32)
                    return false;
                applyFP32Rows(embed_data, token_ids, num_tokens, d_model,
                              output->mutable_data(), vocab_parallel, vocab_offset, local_vocab_size);
                recordCPUGroupedEmbeddingCall(embed_table, output, num_tokens, d_model, "direct_fp32");
                return true;
            }
            else if constexpr (std::is_same_v<TensorT, BF16Tensor>)
            {
                if (output->native_type() != TensorType::BF16)
                    return false;
                auto *bf16_output = dynamic_cast<BF16Tensor *>(output);
                if (!bf16_output)
                    return false;
                const bool ok = apply_bf16(embed_data, token_ids, num_tokens, d_model,
                                           bf16_output->mutable_typed_data(), mpi_ctx, device_idx);
                if (ok)
                    recordCPUGroupedEmbeddingCall(embed_table, output, num_tokens, d_model, "direct_fp32");
                return ok;
            }
            else if constexpr (std::is_same_v<TensorT, FP16Tensor>)
            {
                if (output->native_type() != TensorType::FP16)
                    return false;
                auto *fp16_output = dynamic_cast<FP16Tensor *>(output);
                if (!fp16_output)
                    return false;
                const bool ok = apply_fp16(embed_data, token_ids, num_tokens, d_model,
                                           fp16_output->mutable_typed_data(), mpi_ctx, device_idx);
                if (ok)
                    recordCPUGroupedEmbeddingCall(embed_table, output, num_tokens, d_model, "direct_fp32");
                return ok;
            }
            else if constexpr (std::is_same_v<TensorT, Q8_1Tensor>)
            {
                if (output->native_type() != TensorType::Q8_1)
                    return false;
                auto *q8_output = dynamic_cast<Q8_1Tensor *>(output);
                if (!q8_output)
                    return false;
                const bool ok = apply_q8_1(embed_data, token_ids, num_tokens, d_model,
                                           q8_output->mutable_typed_data(), mpi_ctx, device_idx);
                if (ok)
                    recordCPUGroupedEmbeddingCall(embed_table, output, num_tokens, d_model, "direct_fp32");
                return ok;
            }
            else
            {
                return false;
            }
        }

        // =====================================================================
        // Native floating path: preserve FP16/BF16 table precision exactly
        // =====================================================================
        if (embed_table->native_type() == TensorType::FP16 ||
            embed_table->native_type() == TensorType::BF16)
        {
            constexpr int kMaxStackEmbeddingWidth = 8192;
            if (d_model > kMaxStackEmbeddingWidth)
            {
                LOG_ERROR("[CPUEmbeddingKernelT] Floating embedding width " << d_model
                                                                            << " exceeds supported stack row width "
                                                                            << kMaxStackEmbeddingWidth);
                return false;
            }

            if constexpr (std::is_same_v<TensorT, FP32Tensor>)
            {
                if (output->native_type() != TensorType::FP32)
                    return false;
            }
            else if constexpr (std::is_same_v<TensorT, BF16Tensor>)
            {
                if (output->native_type() != TensorType::BF16)
                    return false;
            }
            else if constexpr (std::is_same_v<TensorT, FP16Tensor>)
            {
                if (output->native_type() != TensorType::FP16)
                    return false;
            }
            else if constexpr (std::is_same_v<TensorT, Q8_1Tensor>)
            {
                if (output->native_type() != TensorType::Q8_1 || d_model % 32 != 0)
                    return false;
            }
            else
            {
                return false;
            }

            auto *output_bytes = static_cast<uint8_t *>(output->raw_mutable_data());
            /*
             * Graph outputs are arena roots sized for the resident row capacity,
             * not for this invocation's token count. The physical row pitch is
             * therefore storage bytes divided by the tensor's row capacity;
             * dividing by num_tokens wrote every row after the first at a
             * capacity-dependent offset whenever M < capacity.
             */
            const size_t output_rows = output->rows();
            if (output_rows < static_cast<size_t>(num_tokens) ||
                output->cols() != static_cast<size_t>(d_model) || output->size_bytes() % output_rows != 0)
            {
                LOG_ERROR("[CPUEmbeddingKernelT] Floating embedding output shape "
                          << output_rows << "x" << output->cols() << " cannot hold "
                          << num_tokens << "x" << d_model << " rows");
                return false;
            }
            const size_t row_bytes = output->size_bytes() / output_rows;

            forEachEmbeddingRow(num_tokens, [&](int row)
            {
                const int local_id = token_ids[row] - vocab_offset;
                auto *destination = output_bytes + static_cast<size_t>(row) * row_bytes;
                if (local_id < 0 || local_id >= local_vocab_size)
                {
                    std::memset(destination, 0, row_bytes);
                    return;
                }

                if constexpr (std::is_same_v<TensorT, FP32Tensor>)
                {
                    embed_table->to_fp32_row(
                        static_cast<size_t>(local_id),
                        reinterpret_cast<float *>(destination));
                }
                else
                {
                    alignas(64) float row_buffer[kMaxStackEmbeddingWidth];
                    embed_table->to_fp32_row(static_cast<size_t>(local_id), row_buffer);
                    if constexpr (std::is_same_v<TensorT, BF16Tensor>)
                    {
                        auto *typed_destination = reinterpret_cast<uint16_t *>(destination);
                        for (int column = 0; column < d_model; ++column)
                            typed_destination[column] = simd::fp32_to_bf16(row_buffer[column]);
                    }
                    else if constexpr (std::is_same_v<TensorT, FP16Tensor>)
                    {
                        auto *typed_destination = reinterpret_cast<uint16_t *>(destination);
                        for (int column = 0; column < d_model; ++column)
                            typed_destination[column] = simd::fp32_to_fp16(row_buffer[column]);
                    }
                    else if constexpr (std::is_same_v<TensorT, Q8_1Tensor>)
                    {
                        simd::quantize_fp32_to_q8_1_blocks(
                            row_buffer,
                            reinterpret_cast<Q8_1Block *>(destination),
                            d_model);
                    }
                }
            });

            recordCPUGroupedEmbeddingCall(
                embed_table,
                output,
                num_tokens,
                d_model,
                embed_table->native_type() == TensorType::FP16 ? "native_fp16" : "native_bf16");
            return true;
        }

        // =====================================================================
        // Quantized sources keep the exact loader-owned native row. Looking
        // up a row is decoding, not another quantization/preparation operation.
        if (!NativeEmbeddingLayout::supports(embed_table->native_type()) ||
            !embed_table->raw_data() || embed_table->cols() != static_cast<size_t>(d_model))
        {
            LOG_ERROR("[CPUEmbeddingKernelT] Native embedding source is unavailable or incompatible");
            return false;
        }
        if constexpr (std::is_same_v<TensorT, FP32Tensor>)
        {
            if (output->native_type() != TensorType::FP32)
                return false;
            float *out = output->mutable_data();
            forEachEmbeddingRow(num_tokens, [&](int row)
            {
                const int64_t local_id = static_cast<int64_t>(token_ids[row]) - vocab_offset;
                float *destination = out + static_cast<size_t>(row) * d_model;
                if (local_id < 0 || local_id >= local_vocab_size)
                    std::memset(destination, 0, static_cast<size_t>(d_model) * sizeof(float));
                else
                    embed_table->to_fp32_row(static_cast<size_t>(local_id), destination);
            });
        }
        else
        {
            // Slice wrappers retain an already materialized native view. The
            // block decoder uses that view's own row offsets, never global TP
            // coordinates or the original parent's unsliced row zero.
            const TensorBase *native_source = embed_table;
            while (const auto *slice = dynamic_cast<const TensorSlice *>(native_source))
                native_source = slice->inner();
            const auto *decoder = dynamic_cast<const ITensorGemmTileDataProvider *>(native_source);
            const auto native_layout = NativeEmbeddingLayout::forSource(
                embed_table->native_type(), embed_table->rows(), d_model);
            // The decoder's logical tile may be a K32 sub-block of the
            // physical K256 source block. Its own tile size owns iteration;
            // native_layout owns source storage geometry, not decode width.
            if (!decoder || decoder->block_size() == 0u ||
                decoder->block_size() > 256u || decoder->block_size() % 32u != 0u ||
                native_layout.block_elements % decoder->block_size() != 0u ||
                decoder->decoder_cols() != static_cast<size_t>(d_model))
                return false;
            if constexpr (std::is_same_v<TensorT, BF16Tensor>)
            {
                if (output->native_type() != TensorType::BF16) return false;
            }
            else if constexpr (std::is_same_v<TensorT, FP16Tensor>)
            {
                if (output->native_type() != TensorType::FP16) return false;
            }
            else if constexpr (std::is_same_v<TensorT, Q8_1Tensor>)
            {
                if (output->native_type() != TensorType::Q8_1 || d_model % 32 != 0) return false;
            }
            else return false;
            auto *typed_output = dynamic_cast<TensorT *>(output);
            if (!typed_output) return false;
            forEachEmbeddingRow(num_tokens, [&](int row)
            {
                alignas(64) float source_block[256];
                const int64_t local_id = static_cast<int64_t>(token_ids[row]) - vocab_offset;
                if (local_id < 0 || local_id >= local_vocab_size)
                {
                    const size_t bytes_per_row = std::is_same_v<TensorT, Q8_1Tensor>
                        ? static_cast<size_t>(d_model / 32) * sizeof(Q8_1Block)
                        : static_cast<size_t>(d_model) * sizeof(uint16_t);
                    std::memset(static_cast<uint8_t *>(output->raw_mutable_data()) +
                                    static_cast<size_t>(row) * bytes_per_row, 0, bytes_per_row);
                    return;
                }
                const size_t block_values = decoder->block_size();
                for (size_t block = 0, first = 0; first < static_cast<size_t>(d_model);
                     ++block, first += block_values)
                {
                    const size_t count = std::min(block_values, static_cast<size_t>(d_model) - first);
                    decoder->decode_block_at(static_cast<size_t>(local_id), block, source_block);
                    if constexpr (std::is_same_v<TensorT, BF16Tensor>)
                    {
                        auto *destination = typed_output->mutable_typed_data() +
                                            static_cast<size_t>(row) * d_model + first;
                        for (size_t col = 0; col < count; ++col)
                            destination[col] = simd::fp32_to_bf16(source_block[col]);
                    }
                    else if constexpr (std::is_same_v<TensorT, FP16Tensor>)
                    {
                        auto *destination = typed_output->mutable_typed_data() +
                                            static_cast<size_t>(row) * d_model + first;
                        for (size_t col = 0; col < count; ++col)
                            destination[col] = simd::fp32_to_fp16(source_block[col]);
                    }
                    else if constexpr (std::is_same_v<TensorT, Q8_1Tensor>)
                    {
                        auto *destination = typed_output->mutable_typed_data() +
                                            static_cast<size_t>(row) * (d_model / 32) + first / 32;
                        simd::quantize_fp32_to_q8_1_blocks(source_block, destination, static_cast<int>(count));
                    }
                }
            });
        }
        recordCPUGroupedEmbeddingCall(embed_table, output, num_tokens, d_model, "native_quantized");
        return true;
    }

    // Explicit instantiations
    template class CPUEmbeddingKernelT<FP32Tensor>;
    template class CPUEmbeddingKernelT<BF16Tensor>;
    template class CPUEmbeddingKernelT<FP16Tensor>;
    template class CPUEmbeddingKernelT<Q8_1Tensor>;

} // namespace llaminar2
