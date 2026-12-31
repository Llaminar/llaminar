/**
 * @file CPUQwenSparsePages.h
 * @brief Sparse attention over the serving pages of one request.
 *
 * The arithmetic is that of the kernels over a request's own banks; only the
 * address of a row differs.
 */
#pragma once

#include "CPUPagedRows.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"

namespace llaminar2::qwen4exp
{
/**
 * @brief Pool the index keys of the step, then select tokens for every row.
 * @param params As for a bank, without pooled_keys.
 * @param pools One row of 128 FP32 for every four tokens. The pools that the step completes are written.
 */
void cpuQwenSparseIndexer(const QwenSparseIndexer &params, const CPUPagedRows &pools);

/**
 * @brief Attend to the selected tokens.
 * @param params As for a bank. The banks of params.kv describe the first page: codec, tables, head stride.
 * @param keys K of every token, all heads. @param values V of every token, all heads.
 */
void cpuQwenSparseAttention(const QwenSparseAttention &params, const CPUPagedRows &keys, const CPUPagedRows &values);
} // namespace llaminar2::qwen4exp
