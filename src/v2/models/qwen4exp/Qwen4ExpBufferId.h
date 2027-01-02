/**
 * @file Qwen4ExpBufferId.h
 * @brief Model-private BufferId ordinals and diagnostic names for Qwen4Exp (Flash Next).
 */
#pragma once

#include "../../memory/BufferId.h"

#include <array>
#include <cstdint>

namespace llaminar2::qwen4exp
{
    inline constexpr BufferId QFN_HC_NORMALIZED = makeModelBufferId(0);
    inline constexpr BufferId QFN_HC_DOWN = makeModelBufferId(1);
    inline constexpr BufferId QFN_HC_READ_LOGITS = makeModelBufferId(2);
    inline constexpr BufferId QFN_HC_WRITE_LOGITS = makeModelBufferId(3);
    inline constexpr BufferId QFN_NGRAM_ROW_IDS = makeModelBufferId(4);
    inline constexpr BufferId QFN_NGRAM_NATIVE_ROWS = makeModelBufferId(5);
    inline constexpr BufferId QFN_NGRAM_LOOKUP_STATE = makeModelBufferId(6);
    inline constexpr BufferId QFN_NGRAM_SHARD_LOCAL_HEADER = makeModelBufferId(7);
    inline constexpr BufferId QFN_NGRAM_SHARD_HEADERS = makeModelBufferId(8);
    inline constexpr BufferId QFN_NGRAM_SHARD_TRANSPORT_ROWS = makeModelBufferId(9);
    inline constexpr BufferId QFN_NGRAM_SHARD_LOCAL_NATIVE = makeModelBufferId(10);
    inline constexpr BufferId QFN_NGRAM_SHARD_GATHERED_NATIVE = makeModelBufferId(11);
    inline constexpr BufferId QFN_PLE_EMBEDDING = makeModelBufferId(12);
    inline constexpr BufferId QFN_PLE_KEY = makeModelBufferId(13);
    inline constexpr BufferId QFN_PLE_VALUE = makeModelBufferId(14);
    inline constexpr BufferId QFN_PLE_QUERY = makeModelBufferId(15);
    inline constexpr BufferId QFN_PLE_GATED = makeModelBufferId(16);
    inline constexpr BufferId QFN_PLE_NORMALIZED = makeModelBufferId(17);
    inline constexpr BufferId QFN_PLE_TOKEN_HISTORY = makeModelBufferId(18);
    inline constexpr BufferId QFN_PLE_CONV_HISTORY = makeModelBufferId(19);
    inline constexpr BufferId QFN_QSA_QUERY = makeModelBufferId(20);
    inline constexpr BufferId QFN_QSA_RAW_KEY = makeModelBufferId(21);
    inline constexpr BufferId QFN_QSA_PREPARED_QUERY = makeModelBufferId(22);
    inline constexpr BufferId QFN_QSA_SCORES = makeModelBufferId(23);
    inline constexpr BufferId QFN_QSA_SELECTED = makeModelBufferId(24);
    inline constexpr BufferId QFN_QSA_SELECTED_COUNT = makeModelBufferId(25);
    inline constexpr BufferId QFN_QSA_PARTIALS = makeModelBufferId(26);
    inline constexpr BufferId QFN_QSA_OBSERVATIONS = makeModelBufferId(27);
    inline constexpr BufferId QFN_QSA_REPLAY = makeModelBufferId(28);
    inline constexpr BufferId QFN_QSA_POOLED_KEYS = makeModelBufferId(29);
    inline constexpr BufferId QFN_QSA_PARTIAL_KEYS = makeModelBufferId(30);
    inline constexpr BufferId QFN_QSA_POOLED_KEYS_Q8 = makeModelBufferId(31);
    inline constexpr BufferId QFN_QSA_QUERY_Q8_META = makeModelBufferId(32);
    inline constexpr BufferId QFN_QSA_CANDIDATE_RAW_KEYS = makeModelBufferId(33);
    inline constexpr BufferId QFN_QSA_CANDIDATE_COPY_BYTES = makeModelBufferId(34);
    inline constexpr BufferId QFN_PLE_TRANSACTION_LIVE = makeModelBufferId(35);
    inline constexpr BufferId QFN_PLE_RETAINED_TOKENS = makeModelBufferId(36);
    inline constexpr BufferId QFN_PLE_RETAINED_NORMALIZED = makeModelBufferId(37);
    inline constexpr BufferId QFN_PLE_TRANSACTION_COPY_BYTES = makeModelBufferId(38);
    inline constexpr BufferId QFN_PLE_PRIOR_TOKEN_HISTORY = makeModelBufferId(39);
    inline constexpr BufferId QFN_PLE_PRIOR_CONV_HISTORY = makeModelBufferId(40);
    inline constexpr BufferId QFN_QSA_TRANSACTION_PRIOR = makeModelBufferId(41);
    inline constexpr BufferId QFN_QSA_TRANSACTION_PRIOR_TRAFFIC = makeModelBufferId(42);
    inline constexpr BufferId QFN_POOLED_OWNER_CACHE = makeModelBufferId(43);
    inline constexpr BufferId QFN_POOLED_OWNER_FRAME = makeModelBufferId(44);
    inline constexpr BufferId QFN_POOLED_OWNER_NATIVE = makeModelBufferId(45);
    inline constexpr BufferId QFN_POOLED_COORDINATOR_POLICY = makeModelBufferId(46);
    inline constexpr BufferId QFN_POOLED_COORDINATOR_FRAME = makeModelBufferId(47);
    inline constexpr BufferId QFN_POOLED_COORDINATOR_NATIVE = makeModelBufferId(48);
    inline constexpr BufferId QFN_POOLED_SOURCE_FRAME = makeModelBufferId(49);
    inline constexpr BufferId QFN_POOLED_SOURCE_NATIVE = makeModelBufferId(50);
    inline constexpr BufferId QFN_NGRAM_SHARD_PIPELINE_NATIVE = makeModelBufferId(51);

    inline constexpr uint32_t kModelBufferCount = 52;

    inline constexpr std::array<const char *, kModelBufferCount> kModelBufferNames = {
        "QFN_HC_NORMALIZED",
        "QFN_HC_DOWN",
        "QFN_HC_READ_LOGITS",
        "QFN_HC_WRITE_LOGITS",
        "QFN_NGRAM_ROW_IDS",
        "QFN_NGRAM_NATIVE_ROWS",
        "QFN_NGRAM_LOOKUP_STATE",
        "QFN_NGRAM_SHARD_LOCAL_HEADER",
        "QFN_NGRAM_SHARD_HEADERS",
        "QFN_NGRAM_SHARD_TRANSPORT_ROWS",
        "QFN_NGRAM_SHARD_LOCAL_NATIVE",
        "QFN_NGRAM_SHARD_GATHERED_NATIVE",
        "QFN_PLE_EMBEDDING",
        "QFN_PLE_KEY",
        "QFN_PLE_VALUE",
        "QFN_PLE_QUERY",
        "QFN_PLE_GATED",
        "QFN_PLE_NORMALIZED",
        "QFN_PLE_TOKEN_HISTORY",
        "QFN_PLE_CONV_HISTORY",
        "QFN_QSA_QUERY",
        "QFN_QSA_RAW_KEY",
        "QFN_QSA_PREPARED_QUERY",
        "QFN_QSA_SCORES",
        "QFN_QSA_SELECTED",
        "QFN_QSA_SELECTED_COUNT",
        "QFN_QSA_PARTIALS",
        "QFN_QSA_OBSERVATIONS",
        "QFN_QSA_REPLAY",
        "QFN_QSA_POOLED_KEYS",
        "QFN_QSA_PARTIAL_KEYS",
        "QFN_QSA_POOLED_KEYS_Q8",
        "QFN_QSA_QUERY_Q8_META",
        "QFN_QSA_CANDIDATE_RAW_KEYS",
        "QFN_QSA_CANDIDATE_COPY_BYTES",
        "QFN_PLE_TRANSACTION_LIVE",
        "QFN_PLE_RETAINED_TOKENS",
        "QFN_PLE_RETAINED_NORMALIZED",
        "QFN_PLE_TRANSACTION_COPY_BYTES",
        "QFN_PLE_PRIOR_TOKEN_HISTORY",
        "QFN_PLE_PRIOR_CONV_HISTORY",
        "QFN_QSA_TRANSACTION_PRIOR",
        "QFN_QSA_TRANSACTION_PRIOR_TRAFFIC",
        "QFN_POOLED_OWNER_CACHE",
        "QFN_POOLED_OWNER_FRAME",
        "QFN_POOLED_OWNER_NATIVE",
        "QFN_POOLED_COORDINATOR_POLICY",
        "QFN_POOLED_COORDINATOR_FRAME",
        "QFN_POOLED_COORDINATOR_NATIVE",
        "QFN_POOLED_SOURCE_FRAME",
        "QFN_POOLED_SOURCE_NATIVE",
        "QFN_NGRAM_SHARD_PIPELINE_NATIVE",
    };
    static_assert(kModelBufferCount <= kMaxModelPrivateBuffers,
                  "Qwen4Exp model-private BufferId count exceeds kMaxModelPrivateBuffers");
    static_assert(kModelBufferNames.size() == kModelBufferCount,
                  "Qwen4Exp kModelBufferNames must match kModelBufferCount");

    [[nodiscard]] inline const char *bufferIdName(BufferId id) noexcept
    {
        return llaminar2::bufferIdName(id, kModelBufferNames);
    }
} // namespace llaminar2::qwen4exp
