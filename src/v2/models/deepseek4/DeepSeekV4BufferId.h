/**
 * @file DeepSeekV4BufferId.h
 * @brief Model-private BufferId ordinals and diagnostic names for DeepSeek-V4 (including DSpark and NextN).
 */
#pragma once

#include "../../memory/BufferId.h"

#include <array>
#include <cstdint>

namespace llaminar2::deepseek4
{
    inline constexpr BufferId DSV4_HC_MIXES = makeModelBufferId(0);
    inline constexpr BufferId DSV4_HC_POST = makeModelBufferId(1);
    inline constexpr BufferId DSV4_HC_COMB = makeModelBufferId(2);
    inline constexpr BufferId DSV4_QR = makeModelBufferId(3);
    inline constexpr BufferId DSV4_Q = makeModelBufferId(4);
    inline constexpr BufferId DSV4_COMP_KV = makeModelBufferId(5);
    inline constexpr BufferId DSV4_COMP_SCORE = makeModelBufferId(6);
    inline constexpr BufferId DSV4_IDX_Q = makeModelBufferId(7);
    inline constexpr BufferId DSV4_IDX_W = makeModelBufferId(8);
    inline constexpr BufferId DSV4_IDX_KV = makeModelBufferId(9);
    inline constexpr BufferId DSV4_IDX_SCORE = makeModelBufferId(10);
    inline constexpr BufferId DSV4_IDX_SCORES = makeModelBufferId(11);
    inline constexpr BufferId DSV4_IDX_SELECTED = makeModelBufferId(12);
    inline constexpr BufferId DSV4_ATTN = makeModelBufferId(13);
    inline constexpr BufferId DSV4_ATTN_PARTIAL = makeModelBufferId(14);
    inline constexpr BufferId DSV4_OA = makeModelBufferId(15);
    inline constexpr BufferId DSV4_RAW_RING = makeModelBufferId(16);
    inline constexpr BufferId DSV4_COMP_RING_KV = makeModelBufferId(17);
    inline constexpr BufferId DSV4_COMP_RING_SCORE = makeModelBufferId(18);
    inline constexpr BufferId DSV4_COMP_POOL = makeModelBufferId(19);
    inline constexpr BufferId DSV4_IDX_RING_KV = makeModelBufferId(20);
    inline constexpr BufferId DSV4_IDX_RING_SCORE = makeModelBufferId(21);
    inline constexpr BufferId DSV4_IDX_POOL = makeModelBufferId(22);
    inline constexpr BufferId DSV4_IMAGE_BANK = makeModelBufferId(23);
    inline constexpr BufferId DSV4_TERMINAL_ROW = makeModelBufferId(24);
    inline constexpr BufferId DSV4_IMAGE_ROW_MAP = makeModelBufferId(25);
    inline constexpr BufferId DSV4_ROUTE_IDS = makeModelBufferId(26);
    inline constexpr BufferId DSV4_ROUTE_WEIGHTS = makeModelBufferId(27);
    inline constexpr BufferId DSV4_ROUTER_LOGITS = makeModelBufferId(28);

    inline constexpr BufferId DSPARK_VERIFY_PENDING_RAW = makeModelBufferId(29);
    inline constexpr BufferId DSPARK_VERIFY_PENDING_ATTN_POOL = makeModelBufferId(30);
    inline constexpr BufferId DSPARK_VERIFY_PENDING_IDX_POOL = makeModelBufferId(31);
    inline constexpr BufferId DSPARK_VERIFY_PENDING_ATTN_KV = makeModelBufferId(32);
    inline constexpr BufferId DSPARK_VERIFY_PENDING_ATTN_SCORE = makeModelBufferId(33);
    inline constexpr BufferId DSPARK_VERIFY_PENDING_IDX_KV = makeModelBufferId(34);
    inline constexpr BufferId DSPARK_VERIFY_PENDING_IDX_SCORE = makeModelBufferId(35);
    inline constexpr BufferId DSPARK_VERIFY_ATTN_PARTIALS = makeModelBufferId(36);
    inline constexpr BufferId DSPARK_VERIFY_IDX_SCORES = makeModelBufferId(37);
    inline constexpr BufferId DSPARK_VERIFY_IDX_SELECTED = makeModelBufferId(38);
    inline constexpr BufferId DSPARK_VERIFY_DECODE_ROWS = makeModelBufferId(39);
    inline constexpr BufferId DSPARK_CONTEXT_CAPTURE = makeModelBufferId(40);
    inline constexpr BufferId DSPARK_CONTEXT_PROJECTED = makeModelBufferId(41);
    inline constexpr BufferId DSPARK_CONTEXT_LATENT = makeModelBufferId(42);
    inline constexpr BufferId DSPARK_RING = makeModelBufferId(43);
    inline constexpr BufferId DSPARK_TRUNK = makeModelBufferId(44);
    inline constexpr BufferId DSPARK_POSITIONS = makeModelBufferId(45);
    inline constexpr BufferId DSPARK_HC_MIX = makeModelBufferId(46);
    inline constexpr BufferId DSPARK_HC_POST = makeModelBufferId(47);
    inline constexpr BufferId DSPARK_HC_COMB = makeModelBufferId(48);
    inline constexpr BufferId DSPARK_NORMALIZED = makeModelBufferId(49);
    inline constexpr BufferId DSPARK_QUERY_RANK = makeModelBufferId(50);
    inline constexpr BufferId DSPARK_QUERY = makeModelBufferId(51);
    inline constexpr BufferId DSPARK_KV = makeModelBufferId(52);
    inline constexpr BufferId DSPARK_ATTN = makeModelBufferId(53);
    inline constexpr BufferId DSPARK_OUT_RANK = makeModelBufferId(54);
    inline constexpr BufferId DSPARK_OUT = makeModelBufferId(55);
    inline constexpr BufferId DSPARK_CPU_DECODED_CONTEXT = makeModelBufferId(56);
    inline constexpr BufferId DSPARK_ROUTE_IDS = makeModelBufferId(57);
    inline constexpr BufferId DSPARK_ROUTE_WEIGHTS = makeModelBufferId(58);
    inline constexpr BufferId DSPARK_ROUTED = makeModelBufferId(59);
    inline constexpr BufferId DSPARK_SHARED = makeModelBufferId(60);
    inline constexpr BufferId DSPARK_COMBINED = makeModelBufferId(61);
    inline constexpr BufferId DSPARK_SHARED_GATE = makeModelBufferId(62);
    inline constexpr BufferId DSPARK_SHARED_UP = makeModelBufferId(63);
    inline constexpr BufferId DSPARK_BLOCK_IDS = makeModelBufferId(64);
    inline constexpr BufferId DSPARK_EMBEDDING = makeModelBufferId(65);
    inline constexpr BufferId DSPARK_HEAD_RAW = makeModelBufferId(66);
    inline constexpr BufferId DSPARK_LOGITS = makeModelBufferId(67);
    inline constexpr BufferId DSPARK_MARKOV_W1 = makeModelBufferId(68);
    inline constexpr BufferId DSPARK_MARKOV_BIAS = makeModelBufferId(69);
    inline constexpr BufferId DSPARK_CONF_INPUT = makeModelBufferId(70);
    inline constexpr BufferId DSPARK_TOPK_VALS = makeModelBufferId(71);
    inline constexpr BufferId DSPARK_TOPK_IDS = makeModelBufferId(72);
    inline constexpr BufferId DSPARK_CONFIDENCE = makeModelBufferId(73);
    inline constexpr BufferId DSPARK_SUPPORT = makeModelBufferId(74);
    inline constexpr BufferId DSPARK_PROPOSALS = makeModelBufferId(75);
    inline constexpr BufferId DSPARK_PROBABILITY = makeModelBufferId(76);
    inline constexpr BufferId DSPARK_HEAD_MIX = makeModelBufferId(77);
    inline constexpr BufferId DSPARK_VERIFY_ACCEPTED_COUNTS = makeModelBufferId(78);
    inline constexpr BufferId DSPARK_VERIFY_DECISION_RECEIPT = makeModelBufferId(79);
    inline constexpr BufferId DSPARK_VERIFY_GREEDY_IDS = makeModelBufferId(80);
    inline constexpr BufferId DSPARK_VERIFY_GREEDY_VALUES = makeModelBufferId(81);
    inline constexpr BufferId DSPARK_CUDA_CONTROL = makeModelBufferId(82);

    inline constexpr BufferId NEXTN_ROW_TOKENS = makeModelBufferId(83);
    inline constexpr BufferId NEXTN_ROW_POSITIONS = makeModelBufferId(84);
    inline constexpr BufferId NEXTN_EMBEDDING = makeModelBufferId(85);
    inline constexpr BufferId NEXTN_JOINT = makeModelBufferId(86);
    inline constexpr BufferId NEXTN_CONTEXT_TRUNK = makeModelBufferId(87);
    inline constexpr BufferId NEXTN_CONTEXT_MIX = makeModelBufferId(88);
    inline constexpr BufferId NEXTN_CONTEXT_NORM = makeModelBufferId(89);
    inline constexpr BufferId NEXTN_PENDING_RAW = makeModelBufferId(90);

    inline constexpr uint32_t kModelBufferCount = 91;

    inline constexpr std::array<const char *, kModelBufferCount> kModelBufferNames = {
        "DSV4_HC_MIXES",
        "DSV4_HC_POST",
        "DSV4_HC_COMB",
        "DSV4_QR",
        "DSV4_Q",
        "DSV4_COMP_KV",
        "DSV4_COMP_SCORE",
        "DSV4_IDX_Q",
        "DSV4_IDX_W",
        "DSV4_IDX_KV",
        "DSV4_IDX_SCORE",
        "DSV4_IDX_SCORES",
        "DSV4_IDX_SELECTED",
        "DSV4_ATTN",
        "DSV4_ATTN_PARTIAL",
        "DSV4_OA",
        "DSV4_RAW_RING",
        "DSV4_COMP_RING_KV",
        "DSV4_COMP_RING_SCORE",
        "DSV4_COMP_POOL",
        "DSV4_IDX_RING_KV",
        "DSV4_IDX_RING_SCORE",
        "DSV4_IDX_POOL",
        "DSV4_IMAGE_BANK",
        "DSV4_TERMINAL_ROW",
        "DSV4_IMAGE_ROW_MAP",
        "DSV4_ROUTE_IDS",
        "DSV4_ROUTE_WEIGHTS",
        "DSV4_ROUTER_LOGITS",
        "DSPARK_VERIFY_PENDING_RAW",
        "DSPARK_VERIFY_PENDING_ATTN_POOL",
        "DSPARK_VERIFY_PENDING_IDX_POOL",
        "DSPARK_VERIFY_PENDING_ATTN_KV",
        "DSPARK_VERIFY_PENDING_ATTN_SCORE",
        "DSPARK_VERIFY_PENDING_IDX_KV",
        "DSPARK_VERIFY_PENDING_IDX_SCORE",
        "DSPARK_VERIFY_ATTN_PARTIALS",
        "DSPARK_VERIFY_IDX_SCORES",
        "DSPARK_VERIFY_IDX_SELECTED",
        "DSPARK_VERIFY_DECODE_ROWS",
        "DSPARK_CONTEXT_CAPTURE",
        "DSPARK_CONTEXT_PROJECTED",
        "DSPARK_CONTEXT_LATENT",
        "DSPARK_RING",
        "DSPARK_TRUNK",
        "DSPARK_POSITIONS",
        "DSPARK_HC_MIX",
        "DSPARK_HC_POST",
        "DSPARK_HC_COMB",
        "DSPARK_NORMALIZED",
        "DSPARK_QUERY_RANK",
        "DSPARK_QUERY",
        "DSPARK_KV",
        "DSPARK_ATTN",
        "DSPARK_OUT_RANK",
        "DSPARK_OUT",
        "DSPARK_CPU_DECODED_CONTEXT",
        "DSPARK_ROUTE_IDS",
        "DSPARK_ROUTE_WEIGHTS",
        "DSPARK_ROUTED",
        "DSPARK_SHARED",
        "DSPARK_COMBINED",
        "DSPARK_SHARED_GATE",
        "DSPARK_SHARED_UP",
        "DSPARK_BLOCK_IDS",
        "DSPARK_EMBEDDING",
        "DSPARK_HEAD_RAW",
        "DSPARK_LOGITS",
        "DSPARK_MARKOV_W1",
        "DSPARK_MARKOV_BIAS",
        "DSPARK_CONF_INPUT",
        "DSPARK_TOPK_VALS",
        "DSPARK_TOPK_IDS",
        "DSPARK_CONFIDENCE",
        "DSPARK_SUPPORT",
        "DSPARK_PROPOSALS",
        "DSPARK_PROBABILITY",
        "DSPARK_HEAD_MIX",
        "DSPARK_VERIFY_ACCEPTED_COUNTS",
        "DSPARK_VERIFY_DECISION_RECEIPT",
        "DSPARK_VERIFY_GREEDY_IDS",
        "DSPARK_VERIFY_GREEDY_VALUES",
        "DSPARK_CUDA_CONTROL",
        "NEXTN_ROW_TOKENS",
        "NEXTN_ROW_POSITIONS",
        "NEXTN_EMBEDDING",
        "NEXTN_JOINT",
        "NEXTN_CONTEXT_TRUNK",
        "NEXTN_CONTEXT_MIX",
        "NEXTN_CONTEXT_NORM",
        "NEXTN_PENDING_RAW",
    };
    static_assert(kModelBufferCount <= kMaxModelPrivateBuffers,
                  "DeepSeek-V4 model-private BufferId count exceeds kMaxModelPrivateBuffers");
    static_assert(kModelBufferNames.size() == kModelBufferCount,
                  "DeepSeek-V4 kModelBufferNames must match kModelBufferCount");

    [[nodiscard]] inline const char *bufferIdName(BufferId id) noexcept
    {
        return llaminar2::bufferIdName(id, kModelBufferNames);
    }
} // namespace llaminar2::deepseek4
