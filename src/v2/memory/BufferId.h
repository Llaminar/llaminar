/**
 * @file BufferId.h
 * @brief Typed buffer enumeration for the BufferArena system
 *
 * Replaces string-based buffer identification with a compile-time typed enum.
 * Every activation, workspace, and collective staging buffer has a unique id.
 * KV cache buffers use a separate KVBufferId that encodes layer + key/value.
 */

#pragma once

#include <cstdint>
#include <string>

namespace llaminar2
{

    /**
     * @brief Typed identifier for all activation, workspace, and staging buffers.
     *
     * These are the "well-known" buffers that the graph orchestrator registers
     * with BufferArena.  Weights are handled separately (registerExternalBuffer).
     */
    enum class BufferId : uint32_t
    {
        // ── Cross-layer persistent buffers ──────────────────────────────────
        HIDDEN_STATE, ///< Main hidden state [batch, d_model]
        LOGITS,       ///< Final logits [batch, vocab_size]
        LOGITS_LOCAL, ///< Column-parallel partial logits (TP)
        ALL_POSITION_LOGITS,       ///< Verifier logits for every row [seq_len, vocab_size]
        ALL_POSITION_LOGITS_LOCAL, ///< Column-parallel verifier logits [seq_len, local_vocab]
        REQUEST_TOKEN_IDS,         ///< Device-owned request token rows admitted once at the API boundary
        REQUEST_POSITION_IDS,      ///< Device-owned absolute request positions paired with REQUEST_TOKEN_IDS
        REQUEST_BATCH_GEOMETRY,    ///< Device-owned real lengths followed by the padded physical row stride
        PREFILL_CHUNK_TOKEN_IDS,    ///< Captured device materialization of the current request-token bucket
        PREFILL_CHUNK_POSITION_IDS, ///< Captured device materialization of current absolute-position rows
        PREFILL_CHUNK_GEOMETRY,     ///< Captured current real-row count followed by the physical bucket stride
        MTP_SHIFTED_PREFILL_TOKEN_IDS, ///< Device-owned shifted condition tokens produced inside the captured prefill graph
        MTP_SHIFTED_PREFILL_POSITION_IDS, ///< Device-owned shifted positions paired with MTP_SHIFTED_PREFILL_TOKEN_IDS
        MTP_SHIFTED_PREFILL_APPEND_LENGTHS, ///< Device-owned real shifted-KV append width for each request

        // ── Per-layer activation buffers (recycled across layers) ───────────
        NORMALIZED,  ///< RMSNorm output
        RESIDUAL,    ///< Residual stream
        Q_PROJ,      ///< Q projection output
        K_PROJ,      ///< K projection output
        V_PROJ,      ///< V projection output
        K_FULL_PREFILL, ///< Full replicated K projection rows for phase-split decode cache seeding
        V_FULL_PREFILL, ///< Full replicated V projection rows for phase-split decode cache seeding
        Q_ROPE,      ///< Post-RoPE Q
        K_ROPE,      ///< Post-RoPE K
        V_DEQUANT,   ///< Dequantized V
        ATTN_OUTPUT, ///< Attention context output
        ATTN_PROJ,   ///< Wo projection output
        GATE_PROJ,   ///< FFN gate projection
        UP_PROJ,     ///< FFN up projection
        FFN_OUTPUT,  ///< FFN down projection output

        // ── Workspace / scratch buffers ─────────────────────────────────────
        ATTN_SCORES_WORKSPACE,  ///< Attention score scratch
        ATTN_CONTEXT_WORKSPACE, ///< Attention context scratch
        GEMM_WORKSPACE,         ///< GEMM temporary storage
        LM_HEAD_INPUT_ROW,      ///< Stable [1, d_model] scratch row feeding LM head in bucketed prefill
        LM_HEAD_INPUT_ROWS,     ///< Stable [mtp_target_query_rows, d_model] compact verifier rows feeding LM head

        // ── Collective staging buffers ──────────────────────────────────────
        ALLREDUCE_STAGING, ///< Staging buffer for allreduce
        ALLGATHER_STAGING, ///< Staging buffer for allgather

        // ── FFN norm (for Qwen3+ models) ───────────────────────────────────
        FFN_NORMALIZED, ///< FFN-side RMSNorm output

        // ── Quantization intermediaries ─────────────────────────────────────
        Q_QUANTIZED, ///< Q quantized to Q16_1
        K_QUANTIZED, ///< K quantized to Q16_1

        // ── MoE buffers ─────────────────────────────────────────────────────
        MOE_ROUTER_LOGITS,        ///< Router gate logits [batch, num_experts]
        MOE_EXPERT_INDICES,       ///< Top-k expert indices per token
        MOE_EXPERT_WEIGHTS,       ///< Top-k routing weights per token
        MOE_EXPERT_OUTPUT,        ///< Scratch for per-expert FFN output
        MOE_COMBINED_OUTPUT,      ///< Final combined expert output
        MOE_CANONICAL_ROUTE_CONTRIBUTIONS, ///< LocalTP publication: route slots then rank-addressed shared banks
        MOE_SHARED_EXPERT_OUTPUT, ///< Shared expert FFN output
        MOE_SHARED_GATE_OUTPUT,   ///< Shared expert after sigmoid gating
        MOE_GATE_SCRATCH,         ///< Expert gate projection scratch [seq, intermediate]
        MOE_UP_SCRATCH,           ///< Expert up projection scratch [seq, intermediate]

        // ── GDN (Gated Delta Network) buffers ───────────────────────────
        ATTN_OUTPUT_GATE,   ///< Sigmoid gate weight for attention output [batch, d_model]
        GDN_CONV_STATE,     ///< Short convolution causal state [n_heads, conv_kernel-1, head_dim]
        GDN_RECURRENCE_IN,  ///< GDN recurrence input (after conv+silu)
        GDN_RECURRENCE_OUT, ///< GDN recurrence output
        GDN_QKV,            ///< GDN QKV projection output [seq_len, qkv_dim]
        GDN_Z,              ///< GDN gate Z projection [seq_len, n_heads * d_v]
        GDN_ALPHA,          ///< GDN alpha (dt) projection [seq_len, n_heads]
        GDN_BETA,           ///< GDN beta projection [seq_len, n_heads]
        FA_GATE,            ///< FA sigmoid gate (extracted from Q projection) [seq_len, n_heads * d_head]
        FA_Q_RAW,           ///< FA raw Q GEMM output (query+gate interleaved) [seq_len, n_heads * d_head * 2]

        // ── Sampling scratch buffers ────────────────────────────────────────
        ARGMAX_PARTIAL_VALS, ///< Per-block partial max values for two-pass GPU argmax [1, kArgmaxPartials]
        ARGMAX_PARTIAL_IDXS, ///< Per-block partial max indices for two-pass GPU argmax [1, kArgmaxPartials]
        STOCHASTIC_TARGET_TOKEN_IDS, ///< Compact verifier/main distribution token ids [4, 256]
        STOCHASTIC_TARGET_PROBS,     ///< Compact verifier/main distribution probabilities [4, 256]
        STOCHASTIC_DRAFT_TOKEN_IDS,  ///< Compact MTP draft distribution token ids [3, 256]
        STOCHASTIC_DRAFT_PROBS,      ///< Compact MTP draft distribution probabilities [3, 256]
        STOCHASTIC_PROCESSED_LOGITS, ///< Full-vocab processed-logit staging rows [4, vocab]
        STOCHASTIC_TARGET_SAMPLE_TOKENS, ///< Device-resident sampled main/verifier target tokens [1, 4]
        SAMPLING_REQUEST_SEEDS, ///< Request-admitted UINT64 seeds in INT32 [requests,2] byte storage; stable capture address.
        STOCHASTIC_DRAFT_SAMPLE_TOKENS, ///< Device-resident sampled MTP draft tokens [1, 3]
        STOCHASTIC_DRAFT_SAMPLE_PROBS,  ///< Device-resident sampled MTP draft probabilities [1, 3]
        STOCHASTIC_TOPK_PARTIAL_VALS, ///< Target/verifier per-block stochastic top-k partial values [blocks, 32]
        STOCHASTIC_TOPK_PARTIAL_IDXS, ///< Target/verifier per-block stochastic top-k partial indices [blocks, 32]
        STOCHASTIC_DRAFT_TOPK_PARTIAL_VALS, ///< MTP-draft per-block stochastic top-k partial values [blocks, 32]
        STOCHASTIC_DRAFT_TOPK_PARTIAL_IDXS, ///< MTP-draft per-block stochastic top-k partial indices [blocks, 32]
        STOCHASTIC_VERIFY_TOKENS,    ///< Scalar stochastic verifier output tokens [1, 4]
        STOCHASTIC_VERIFY_ACCEPTED,  ///< Scalar stochastic verifier accept flags [1, 4]
        STOCHASTIC_VERIFY_ACCEPT_PROBS, ///< Scalar stochastic verifier accept probabilities [1, 4]
        STOCHASTIC_VERIFY_THRESHOLDS,   ///< Scalar stochastic verifier thresholds [1, 4]
        STOCHASTIC_BATCH_OUTPUT_TOKENS, ///< Reduced stochastic verifier output tokens [request, 5]
        STOCHASTIC_BATCH_OUTPUT_META,   ///< Reduced stochastic verifier metadata [request, 10]
        MTP_FIRST_TRANSACTION_DIAGNOSTIC, ///< Existing exclusive diagnostic bank: transaction zero or bounded depth transaction trace
        MTP_COMMITTED_VERIFIER_IDENTITY, ///< Last response-visible verifier transaction identity [request, fixed record]
        MTP_GENERATION_RESPONSE_TOKENS, ///< Persistent device-owned response ledger [request, max_seq_len]
        MTP_GENERATION_CONTROL,         ///< Persistent device-owned generation controller [request, control_words]
        MTP_GENERATION_DISPATCH_TICKETS, ///< Narrow immutable HIP scheduler snapshots [request, ticket_words]
        MTP_PROMPT_SUFFIX_AUTOMATON,     ///< Device-resident H-14 prompt-suffix automaton flat image (header + states + edges + hash + history)

        // ── Prefix cache restore/harvest staging ───────────────────────────
        PREFIX_K_STAGING,
        PREFIX_V_STAGING,
        PREFIX_HYBRID_STATE_STAGING,
        PREFIX_MTP_K_STAGING,
        PREFIX_MTP_V_STAGING,
        PREFIX_TERMINAL_HIDDEN,
        PREFIX_TERMINAL_LOGITS,

        // ── MTP sidecar graph buffers ───────────────────────────────────────
        MTP_EMBEDDING,
        MTP_NORM_HIDDEN,
        MTP_NORM_EMBEDDING,
        MTP_CONCAT,
        MTP_PROJECTED,
        MTP_HIDDEN,
        MTP_Q_PROJ,
        MTP_K_PROJ,
        MTP_V_PROJ,
        MTP_K_FULL_PREFILL,
        MTP_V_FULL_PREFILL,
        MTP_FA_Q_RAW,
        MTP_FA_GATE,
        MTP_Q_ROPE,
        MTP_K_ROPE,
        MTP_ATTN_OUTPUT,
        MTP_ATTN_PROJ,
        MTP_GATE_PROJ,
        MTP_UP_PROJ,
        MTP_FFN_OUTPUT,
        MTP_LOGITS, ///< Participant output: vocabulary shard or full row according to the resolved terminal-head layout
        MTP_LOGITS_GATHERED, ///< Full-vocabulary explicit-sharded GlobalTP sidecar rows after allgather
        MTP_CONDITION_TOKEN, ///< Arena-owned INT32 condition-token rows for device-resident MTP sidecar input
        MTP_POSITION_IDS, ///< Arena-owned INT32 request positions for device-resident batched MTP sidecar replay
        MTP_VERIFIER_INPUT_TOKENS, ///< Arena-owned INT32 verifier token row fed directly to GPU embedding
        MTP_VERIFIER_STOP_TOKENS, ///< Arena-owned fixed-width INT32 stop-token controls for captured verifier reduction
        MTP_GREEDY_PENALTY_POLICY, ///< Arena-owned request policy read by captured grouped greedy sampling
        MTP_GENERATED_TOKEN_COUNTS, ///< Arena-owned generated-token histogram for presence/frequency penalties
        MTP_VERIFIER_POSITION_IDS, ///< Arena-owned INT32 absolute positions expanded from device-owned live KV counts
        MTP_VERIFIER_REQUEST_LENGTHS, ///< Arena-owned INT32 valid grouped-verifier width for each request row
        MTP_LOGICAL_SEQUENCE_STATE, ///< Arena-owned INT32 published logical-state rows that outlive graph workspace generations
        MTP_LOGICAL_SEQUENCE_STATE_DIAGNOSTIC_SNAPSHOTS, ///< Opt-in device-only phase history for fatal MTP publication diagnostics

        // Fixed identity for the distinct gate/up-owned projection mode.
        MOE_PROJECTION_LOCAL_PACKET, ///< Existing encoded gate/up intermediate, in route order
        MOE_PROJECTION_GATHERED_PACKETS, ///< Participant-major native intermediate gather
        MOE_PROJECTION_ROUTE_COLUMNS, ///< Full-K down dots before ordered top-k folding
        MOE_PROJECTION_LOCAL_COLUMNS, ///< Folded participant output columns
        MOE_PROJECTION_GATHERED_COLUMNS, ///< Participant-major down columns before row assembly

        // Flash Next role-separated activations. Persistent model history is
        // declared separately from transaction scratch and never aliases it.
        QFN_EMBEDDING_ROWS, ///< H-wide vocabulary lookup before branch expansion.
        QFN_HC_NORMALIZED, ///< Four independently normalized branches, retained through block write.
        QFN_HC_DOWN, ///< Low-rank read projection, followed by in-place /4 and SiLU.
        QFN_HC_READ_LOGITS, ///< Per-element four-branch read gates.
        QFN_HC_WRITE_LOGITS, ///< Four scalar branch injection gates per token.
        QFN_NGRAM_ROW_IDS, ///< Packed INT64 lookup coordinates in aligned INT32 arena storage.
        QFN_NGRAM_NATIVE_ROWS, ///< Compact source-native selected rows, never the whole table.
        QFN_NGRAM_LOOKUP_STATE, ///< Retained GPU publication/acknowledgment cursors, one storage lane.
        QFN_NGRAM_SHARD_LOCAL_HEADER, ///< Exact two-INT32 fixed-head validation progress header.
        QFN_NGRAM_SHARD_HEADERS, ///< Ordered P*two-INT32 native header receive bank.
        QFN_NGRAM_SHARD_TRANSPORT_ROWS, ///< Consensus-owned transport count; never original query authority.
        QFN_NGRAM_SHARD_LOCAL_NATIVE, ///< Compact native selected-head packet, allocation only word-rounded.
        QFN_NGRAM_SHARD_GATHERED_NATIVE, ///< Rank-major native packet bank, exact unpadded rank stride.
        QFN_PLE_EMBEDDING, ///< Concatenated sixteen decoded n-gram rows, width H.
        QFN_PLE_KEY, ///< Expanded key projection and in-place branch normalization.
        QFN_PLE_VALUE, ///< Shared H-wide learned value projection.
        QFN_PLE_QUERY, ///< Branch-normalized residual used by the PLE gate.
        QFN_PLE_GATED, ///< Gated value retained until convolution and residual publication.
        QFN_PLE_NORMALIZED, ///< Candidate normalized convolution input, including rejected MTP rows.
        QFN_PLE_TOKEN_HISTORY, ///< Accepted raw token suffix banks, independent of EOS generation stops.
        QFN_PLE_CONV_HISTORY, ///< Accepted dilated convolution history banks.
        QFN_QSA_QUERY, ///< Four indexer query projections per token, replicated across TP heads.
        QFN_QSA_RAW_KEY, ///< Raw indexer keys before pooling, normalization and RoPE.
        QFN_QSA_PREPARED_QUERY, ///< Normalized/rotated compressed-indexer query scratch.
        QFN_QSA_SCORES, ///< Complete-pool scores for actual candidate rows.
        QFN_QSA_SELECTED, ///< Sorted selected logical token indices plus causal incomplete tail.
        QFN_QSA_SELECTED_COUNT, ///< Exact selected-token count for every candidate row.
        QFN_QSA_PARTIALS, ///< Fixed-order GPU attention partitions, shared sequentially across layers.
        QFN_QSA_OBSERVATIONS, ///< Actual native selected-key/value read counters.
        QFN_QSA_REPLAY, ///< Execution-owned immutable transaction base per request/layer.
        QFN_QSA_POOLED_KEYS, ///< Accepted complete indexer pools and overwriteable candidate suffix.
        QFN_QSA_PARTIAL_KEYS, ///< Accepted incomplete raw pool banks.
        QFN_QSA_POOLED_KEYS_Q8, ///< ROCm Phase 2A per-pool symmetric INT8 screening sidecar (136 B/pool).
        QFN_QSA_QUERY_Q8_META, ///< ROCm Phase 2A per-row quantized query and 16-subset Joint ReLU bounds (896 B/row).

        QFN_QSA_CANDIDATE_RAW_KEYS, ///< Retained MTP target keys by local sparse layer and flattened verifier row.
        QFN_QSA_CANDIDATE_COPY_BYTES, ///< Native UINT64 live candidate bytes by sparse layer/request (two INT32 words).

        QFN_PLE_TRANSACTION_LIVE, ///< Immutable verifier transaction live request prefixes.
        QFN_PLE_RETAINED_TOKENS, ///< Intentional retained verifier token candidates.
        QFN_PLE_RETAINED_NORMALIZED, ///< Intentional retained normalized convolution candidates.
        QFN_PLE_TRANSACTION_COPY_BYTES, ///< Exact snapshot and retained native payload observations.
        QFN_PLE_PRIOR_TOKEN_HISTORY, ///< Dedicated immutable verifier original token suffixes.
        QFN_PLE_PRIOR_CONV_HISTORY, ///< Dedicated immutable verifier original nine-row convolution suffixes.
        QFN_QSA_TRANSACTION_PRIOR, ///< Packed immutable original replay and up to three raw tail rows per sparse layer/request.
        QFN_QSA_TRANSACTION_PRIOR_TRAFFIC, ///< Native required metadata bytes and actual live original-tail payload bytes.
        QFN_POOLED_OWNER_CACHE, ///< Exact optional physical owner cache; C0 has no allocation.
        QFN_POOLED_OWNER_FRAME, ///< Original owner frame and both immutable accepted wave banks.
        QFN_POOLED_OWNER_NATIVE, ///< Native owner directed reply/header staging.
        QFN_POOLED_COORDINATOR_POLICY, ///< Independent coordinator sole policy/directory authority.
        QFN_POOLED_COORDINATOR_FRAME, ///< Independent coordinator original coalescing frame.
        QFN_POOLED_COORDINATOR_NATIVE, ///< Native coordinator exact directed plans and radix offsets.
        QFN_POOLED_SOURCE_FRAME, ///< Real provider private response/ACK/original-grant packet banks.
        QFN_POOLED_SOURCE_NATIVE, ///< Existing source protocol, exact invocation and source outcome.
        GDN_PREPARED_QK, ///< Scalar producer-normalized Q/K; transient activation, not recurrent state.
        MTP_LOCAL_HOT_TERMINAL_OBSERVATION, ///< Separate terminal-only packed controller and local report; never execution state.
        QFN_NGRAM_SHARD_PIPELINE_NATIVE, ///< Original fixed-range request/response subspans and storage-only receipt rows.
        // DeepSeek-V4 hyper-connection, compressed sparse attention and routing roles.
        DSV4_HC_MIXES, ///< Hyper-connection mix logits [rows, (2+hc)*hc] (or [rows, hc] for the head).
        DSV4_HC_POST, ///< Hyper-connection write weights [rows, hc] of the pending block.
        DSV4_HC_COMB, ///< Sinkhorn hc x hc combination [rows, hc*hc] of the pending block.
        DSV4_QR, ///< Normalized low-rank query [rows, q_lora_rank].
        DSV4_Q, ///< Per-head normalized rotated queries [rows, heads*head_dim].
        DSV4_COMP_KV, ///< Compressor kv projection [rows, coff*head_dim].
        DSV4_COMP_SCORE, ///< Compressor gate projection [rows, coff*head_dim].
        DSV4_IDX_Q, ///< Indexer rotated queries [rows, index_heads*index_head_dim].
        DSV4_IDX_W, ///< Indexer head weights [rows, index_heads].
        DSV4_IDX_KV, ///< Indexer compressor kv projection [rows, 2*index_head_dim].
        DSV4_IDX_SCORE, ///< Indexer compressor gate projection [rows, 2*index_head_dim].
        DSV4_IDX_SCORES, ///< Bounded indexer score scratch [score_rows, csa_pool_rows] (<= 64 MiB).
        DSV4_IDX_SELECTED, ///< Selected compressed block ids [rows, index_topk].
        DSV4_ATTN, ///< De-rotated sparse attention output [rows, heads*head_dim].
        DSV4_ATTN_PARTIAL, ///< One decode row of split softmax state in padded head tiles.
        DSV4_OA, ///< Grouped low-rank output [rows, groups*rank].
        DSV4_RAW_RING, ///< Persistent packed raw window rings [layer][sequence][window] of 584-byte records (INT32 words).
        DSV4_COMP_RING_KV, ///< Persistent FP32 compressor kv state [layer][sequence][2*ratio] of compressed layers.
        DSV4_COMP_RING_SCORE, ///< Persistent FP32 compressor score(+ape) state of compressed layers.
        DSV4_COMP_POOL, ///< Persistent packed compressed kv pools [layer][sequence][ctx/ratio] (INT32 words).
        DSV4_IDX_RING_KV, ///< Persistent FP32 indexer compressor kv state [layer][sequence][8] of ratio-4 layers.
        DSV4_IDX_RING_SCORE, ///< Persistent FP32 indexer compressor score(+ape) state of ratio-4 layers.
        DSV4_IDX_POOL, ///< Persistent packed MXFP4 indexer key pools [layer][sequence][ctx/4] (INT32 words).
        DSV4_IMAGE_BANK, ///< Vision request rows [sentinels + image slots, d_model] uploaded at admission.
        DSV4_TERMINAL_ROW, ///< Prefill rows behind the last attention and the token of that row [2] (INT32).
        DSV4_IMAGE_ROW_MAP, ///< Vision bank row per absolute position [ctx] (INT32, -1 = token embedding).
        DSV4_ROUTE_IDS, ///< Routed expert ids [rows, top_k] (INT32).
        DSV4_ROUTE_WEIGHTS, ///< Routing weights [rows, top_k].
        DSV4_ROUTER_LOGITS, ///< Router GEMM output [rows, experts].
        DSPARK_VERIFY_PENDING_RAW, ///< Exact tentative rows in the original raw record format.
        DSPARK_VERIFY_PENDING_ATTN_POOL, ///< Newly completed main pool records in original layer order.
        DSPARK_VERIFY_PENDING_IDX_POOL, ///< Newly completed Lightning Indexer key records.
        DSPARK_VERIFY_PENDING_ATTN_KV, ///< Original tentative compressor KV projection rows.
        DSPARK_VERIFY_PENDING_ATTN_SCORE, ///< Original tentative compressor score rows, with APE after publication.
        DSPARK_VERIFY_PENDING_IDX_KV, ///< Original tentative indexer compressor KV projection rows.
        DSPARK_VERIFY_PENDING_IDX_SCORE, ///< Original tentative indexer compressor score rows, with APE after publication.
        DSPARK_VERIFY_ATTN_PARTIALS, ///< CUDA serial-order split summaries, reused across layers.
        DSPARK_VERIFY_IDX_SCORES, ///< Indexer selection workspace, bounded to the selection heap on CPU.
        DSPARK_VERIFY_IDX_SELECTED, ///< Original block IDs in exact row order; no durable cache writes.
        DSPARK_VERIFY_DECODE_ROWS, ///< Persistent memory of verifier rows that run as decode rows: replaced committed state, argument images, banks.
        DSPARK_CONTEXT_CAPTURE, ///< Surviving committed target HC rows.
        DSPARK_CONTEXT_PROJECTED, ///< Main-projection output reused by all draft stages.
        DSPARK_CONTEXT_LATENT, ///< Per-layer KV latent before packed-ring publication.
        DSPARK_RING, ///< One participant's original packed committed draft ring.
        DSPARK_TRUNK, ///< Fixed block's HC residual trunk.
        DSPARK_POSITIONS, ///< Original fixed draft block coordinates.
        DSPARK_HC_MIX, ///< Draft HC mixing logits.
        DSPARK_HC_POST, ///< Per-row draft HC post weights.
        DSPARK_HC_COMB, ///< Draft HC residual mixing matrix.
        DSPARK_NORMALIZED, ///< One normalized model-width row per draft position.
        DSPARK_QUERY_RANK, ///< Draft query low-rank projection.
        DSPARK_QUERY, ///< One rotated query per draft row and head.
        DSPARK_KV, ///< Temporary draft block keys and values.
        DSPARK_ATTN, ///< Noncausal attention output before wo_a.
        DSPARK_OUT_RANK, ///< Grouped draft output projection ranks.
        DSPARK_OUT, ///< Draft output projection before HC publication.
        DSPARK_CPU_DECODED_CONTEXT, ///< CPU live packed-ring decode scratch.
        DSPARK_ROUTE_IDS, ///< Native CPU draft routing expert ordinals.
        DSPARK_ROUTE_WEIGHTS, ///< Draft top-k route weights.
        DSPARK_ROUTED, ///< Completed draft routed expert sum.
        DSPARK_SHARED, ///< Completed draft shared expert output.
        DSPARK_COMBINED, ///< Sum of both draft FFN producers.
        DSPARK_SHARED_GATE, ///< Draft shared expert gate scratch.
        DSPARK_SHARED_UP, ///< Draft shared expert up scratch.
        DSPARK_BLOCK_IDS, ///< Original anchor/noise embedding rows.
        DSPARK_EMBEDDING, ///< Draft block embeddings from the target table.
        DSPARK_HEAD_RAW, ///< Pre-norm draft head rows consumed by confidence.
        DSPARK_LOGITS, ///< Target LM and Markov draft logits.
        DSPARK_MARKOV_W1, ///< Original one-row Markov predecessor lookup.
        DSPARK_MARKOV_BIAS, ///< One prepared W2 bias row before publication.
        DSPARK_CONF_INPUT, ///< One ordered native confidence operand.
        DSPARK_TOPK_VALS, ///< CPU draft partial/support scratch values.
        DSPARK_TOPK_IDS, ///< CPU draft partial support ordinals.
        DSPARK_CONFIDENCE, ///< Native raw confidence for the proposed rows.
        DSPARK_SUPPORT, ///< Exact proposed distribution token support.
        DSPARK_PROPOSALS, ///< Realized draft tokens in Markov order.
        DSPARK_PROBABILITY, ///< Actual compact q consumed by the verifier.
        DSPARK_HEAD_MIX, ///< Fixed draft HC head coefficients, distinct from layer mixer scratch.
        DSPARK_VERIFY_ACCEPTED_COUNTS, ///< Device-owned evaluated and accepted row counts.
        DSPARK_VERIFY_DECISION_RECEIPT, ///< Transient native decision consumed after frontier publication.
        DSPARK_VERIFY_GREEDY_IDS, ///< Target winner IDs and disjoint argmax partials.
        DSPARK_VERIFY_GREEDY_VALUES, ///< Target winner scores and disjoint argmax partials.
        DSPARK_CUDA_CONTROL, ///< CUDA DSpark selector words, native predicates and admitted depth bands.
        NEXTN_ROW_TOKENS, ///< Successor token of each committed or proposed NextN row.
        NEXTN_ROW_POSITIONS, ///< Position of each NextN row; -1 before the first token.
        NEXTN_EMBEDDING, ///< Target embeddings of these tokens.
        NEXTN_JOINT, ///< Normalized [embedding | residual stream] inputs of the joint projection.
        NEXTN_CONTEXT_TRUNK, ///< Joint projection output of committed rows.
        NEXTN_CONTEXT_MIX, ///< HC mixing logits of committed rows.
        NEXTN_CONTEXT_NORM, ///< Normalized attention input of committed rows.
        NEXTN_PENDING_RAW, ///< Packed keys of the running proposal steps; never the committed ring.

        // DeepSeek-V4.1 roots that cross a stage or a layer, request state and stage scratch.
        DSV41_PRE, ///< Read weights of the next sublayer, written by the previous mixer [M, 4].
        DSV41_POST, ///< Write weights of the current sublayer [M, 4].
        DSV41_COMB, ///< Stream mixing of the current sublayer [M, 4, 4].
        DSV41_SHORTLIST, ///< Selected compressed entries [M, top-k] (INT32); several layers read one selection.
        DSV41_CANDIDATES, ///< Candidate blocks of the two-level selection [M, blocks] (INT32).
        DSV41_RING, ///< Packed raw window of every layer.
        DSV41_KV_POOL, ///< Packed compressed KV of the KV sources.
        DSV41_INDEX_POOL, ///< Packed index keys of the KV sources.
        DSV41_CARRY_KV, ///< KV projections of open compressor groups.
        DSV41_CARRY_SCORE, ///< Gate projections of open compressor groups.
        DSV41_TOKEN_HISTORY, ///< Compressed ids of the last n-gram order - 1 tokens (INT32).
        DSV41_PREFIX_SLOTS, ///< Saved copies of the request state above, one per conversation (INT32).
        DSV41_SCRATCH, ///< Overlaid regions of one pre-attention stage, or of one GPU grid.
        DSV41_FFN_OUTPUT, ///< GPU: route outputs, shared output, route weights and ids of one FFN, folded by the next grid.
        DSV41_TOKEN_MAP, ///< GPU: compressed id of every vocabulary id (INT32), constant after setup.
        DSV41_ENGRAM_NATIVE, ///< GPU: table rows received for the current token, in the table's encoding.
        DSV41_ENGRAM_LOOKUP_STATE, ///< GPU: position of the retained lookup protocol, one lane.
        DSV41_CHUNK_WORDS, ///< GPU: rows behind the current prompt chunk, and the rows whose table rows were asked for ahead (INT32).

        // NemoChonk (Mistral 5 Nano/Flash) persistent megakernel & auxiliary state buffers.
        NEMOCHONK_EMBEDDING_ROWS,       ///< H-wide vocabulary lookup before 3-stream wide-res expansion.
        NEMOCHONK_STREAMS,              ///< 3-stream constant wide residual [M, 3, H].
        NEMOCHONK_SHORTCUT,             ///< Pre-mixer wide-res read + ffn_pre_exp_norm for Latent Shortcut MoE [M, H].
        NEMOCHONK_MIXER_OUT,            ///< Mixer output partial [M, H] before PeerPush AllReduce.
        NEMOCHONK_MTP_STREAMS,          ///< MTP blk.40 single-stream residual [M, H].
        NEMOCHONK_GDP_CONV_STATE,       ///< Persistent GDP depthwise conv1d history [num_gdp, reqs, 3, local_channels].
        NEMOCHONK_GDP_RECURRENCE_STATE, ///< Persistent compact GDP state [num_gdp, reqs, h_local, 128, 64] (half llama.cpp size).
        NEMOCHONK_GDP_CONV_SNAPSHOT,    ///< MTP rollback snapshot for GDP conv state.
        NEMOCHONK_GDP_STATE_SNAPSHOT,   ///< MTP rollback snapshot for GDP recurrent state.
        NEMOCHONK_MQA_K_CACHE,          ///< Persistent MQA K cache [num_mqa + mtp, max_ctx, 256].
        NEMOCHONK_MQA_V_CACHE,          ///< Persistent MQA V cache [num_mqa + mtp, max_ctx, 256].
        NEMOCHONK_IDX_K_CACHE,          ///< Persistent DSA Lightning Indexer K cache [num_mqa + mtp, max_ctx, 128].
        NEMOCHONK_IDX_Q,                ///< DSA indexer query scratch [M, 4, 128].
        NEMOCHONK_IDX_W,                ///< DSA indexer head weights scratch [M, 4].
        NEMOCHONK_IDX_SCORES,           ///< DSA indexer causal scores [M, max_ctx].
        NEMOCHONK_IDX_TOPK,             ///< DSA selected top-k KV indices [M, 2048].
        NEMOCHONK_MOE_LATENT,           ///< MoE latent projection [M, 768].
        NEMOCHONK_MOE_FUSED_AR,         ///< Contiguous [shared_partial (H) | routed_partial (768)] single AllReduce bank.
        NEMOCHONK_MEGAKERNEL_SCRATCH,   ///< Overlaid persistent cooperative megakernel scratch bank.
        _COUNT ///< Sentinel – must be last
    };

    /**
     * @brief Convert BufferId to a human-readable string.
     */
    inline const char *bufferIdName(BufferId id)
    {
        switch (id)
        {
        case BufferId::HIDDEN_STATE:
            return "HIDDEN_STATE";
        case BufferId::LOGITS:
            return "LOGITS";
        case BufferId::LOGITS_LOCAL:
            return "LOGITS_LOCAL";
        case BufferId::ALL_POSITION_LOGITS:
            return "ALL_POSITION_LOGITS";
        case BufferId::ALL_POSITION_LOGITS_LOCAL:
            return "ALL_POSITION_LOGITS_LOCAL";
        case BufferId::REQUEST_TOKEN_IDS:
            return "REQUEST_TOKEN_IDS";
        case BufferId::REQUEST_POSITION_IDS:
            return "REQUEST_POSITION_IDS";
        case BufferId::REQUEST_BATCH_GEOMETRY:
            return "REQUEST_BATCH_GEOMETRY";
        case BufferId::PREFILL_CHUNK_TOKEN_IDS:
            return "PREFILL_CHUNK_TOKEN_IDS";
        case BufferId::PREFILL_CHUNK_POSITION_IDS:
            return "PREFILL_CHUNK_POSITION_IDS";
        case BufferId::PREFILL_CHUNK_GEOMETRY:
            return "PREFILL_CHUNK_GEOMETRY";
        case BufferId::NORMALIZED:
            return "NORMALIZED";
        case BufferId::RESIDUAL:
            return "RESIDUAL";
        case BufferId::Q_PROJ:
            return "Q_PROJ";
        case BufferId::K_PROJ:
            return "K_PROJ";
        case BufferId::V_PROJ:
            return "V_PROJ";
        case BufferId::K_FULL_PREFILL:
            return "K_FULL_PREFILL";
        case BufferId::V_FULL_PREFILL:
            return "V_FULL_PREFILL";
        case BufferId::Q_ROPE:
            return "Q_ROPE";
        case BufferId::K_ROPE:
            return "K_ROPE";
        case BufferId::V_DEQUANT:
            return "V_DEQUANT";
        case BufferId::ATTN_OUTPUT:
            return "ATTN_OUTPUT";
        case BufferId::ATTN_PROJ:
            return "ATTN_PROJ";
        case BufferId::GATE_PROJ:
            return "GATE_PROJ";
        case BufferId::UP_PROJ:
            return "UP_PROJ";
        case BufferId::FFN_OUTPUT:
            return "FFN_OUTPUT";
        case BufferId::ATTN_SCORES_WORKSPACE:
            return "ATTN_SCORES_WORKSPACE";
        case BufferId::ATTN_CONTEXT_WORKSPACE:
            return "ATTN_CONTEXT_WORKSPACE";
        case BufferId::GEMM_WORKSPACE:
            return "GEMM_WORKSPACE";
        case BufferId::LM_HEAD_INPUT_ROW:
            return "LM_HEAD_INPUT_ROW";
        case BufferId::LM_HEAD_INPUT_ROWS:
            return "LM_HEAD_INPUT_ROWS";
        case BufferId::ALLREDUCE_STAGING:
            return "ALLREDUCE_STAGING";
        case BufferId::ALLGATHER_STAGING:
            return "ALLGATHER_STAGING";
        case BufferId::FFN_NORMALIZED:
            return "FFN_NORMALIZED";
        case BufferId::Q_QUANTIZED:
            return "Q_QUANTIZED";
        case BufferId::K_QUANTIZED:
            return "K_QUANTIZED";
        case BufferId::MOE_ROUTER_LOGITS:
            return "MOE_ROUTER_LOGITS";
        case BufferId::MOE_EXPERT_INDICES:
            return "MOE_EXPERT_INDICES";
        case BufferId::MOE_EXPERT_WEIGHTS:
            return "MOE_EXPERT_WEIGHTS";
        case BufferId::MOE_EXPERT_OUTPUT:
            return "MOE_EXPERT_OUTPUT";
        case BufferId::MOE_COMBINED_OUTPUT:
            return "MOE_COMBINED_OUTPUT";
        case BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS:
            return "MOE_CANONICAL_ROUTE_CONTRIBUTIONS";
        case BufferId::MOE_PROJECTION_LOCAL_PACKET:
            return "MOE_PROJECTION_LOCAL_PACKET";
        case BufferId::MOE_PROJECTION_GATHERED_PACKETS:
            return "MOE_PROJECTION_GATHERED_PACKETS";
        case BufferId::MOE_PROJECTION_ROUTE_COLUMNS:
            return "MOE_PROJECTION_ROUTE_COLUMNS";
        case BufferId::MOE_PROJECTION_LOCAL_COLUMNS:
            return "MOE_PROJECTION_LOCAL_COLUMNS";
        case BufferId::MOE_PROJECTION_GATHERED_COLUMNS:
            return "MOE_PROJECTION_GATHERED_COLUMNS";
        case BufferId::MOE_SHARED_EXPERT_OUTPUT:
            return "MOE_SHARED_EXPERT_OUTPUT";
        case BufferId::MOE_SHARED_GATE_OUTPUT:
            return "MOE_SHARED_GATE_OUTPUT";
        case BufferId::ARGMAX_PARTIAL_VALS:
            return "ARGMAX_PARTIAL_VALS";
        case BufferId::ARGMAX_PARTIAL_IDXS:
            return "ARGMAX_PARTIAL_IDXS";
        case BufferId::STOCHASTIC_TARGET_TOKEN_IDS:
            return "STOCHASTIC_TARGET_TOKEN_IDS";
        case BufferId::STOCHASTIC_TARGET_PROBS:
            return "STOCHASTIC_TARGET_PROBS";
        case BufferId::STOCHASTIC_DRAFT_TOKEN_IDS:
            return "STOCHASTIC_DRAFT_TOKEN_IDS";
        case BufferId::STOCHASTIC_DRAFT_PROBS:
            return "STOCHASTIC_DRAFT_PROBS";
        case BufferId::STOCHASTIC_PROCESSED_LOGITS:
            return "STOCHASTIC_PROCESSED_LOGITS";
        case BufferId::STOCHASTIC_TARGET_SAMPLE_TOKENS:
            return "STOCHASTIC_TARGET_SAMPLE_TOKENS";
        case BufferId::SAMPLING_REQUEST_SEEDS:
            return "SAMPLING_REQUEST_SEEDS";
        case BufferId::STOCHASTIC_DRAFT_SAMPLE_TOKENS:
            return "STOCHASTIC_DRAFT_SAMPLE_TOKENS";
        case BufferId::STOCHASTIC_DRAFT_SAMPLE_PROBS:
            return "STOCHASTIC_DRAFT_SAMPLE_PROBS";
        case BufferId::STOCHASTIC_TOPK_PARTIAL_VALS:
            return "STOCHASTIC_TOPK_PARTIAL_VALS";
        case BufferId::STOCHASTIC_TOPK_PARTIAL_IDXS:
            return "STOCHASTIC_TOPK_PARTIAL_IDXS";
        case BufferId::STOCHASTIC_DRAFT_TOPK_PARTIAL_VALS:
            return "STOCHASTIC_DRAFT_TOPK_PARTIAL_VALS";
        case BufferId::STOCHASTIC_DRAFT_TOPK_PARTIAL_IDXS:
            return "STOCHASTIC_DRAFT_TOPK_PARTIAL_IDXS";
        case BufferId::STOCHASTIC_VERIFY_TOKENS:
            return "STOCHASTIC_VERIFY_TOKENS";
        case BufferId::STOCHASTIC_VERIFY_ACCEPTED:
            return "STOCHASTIC_VERIFY_ACCEPTED";
        case BufferId::STOCHASTIC_VERIFY_ACCEPT_PROBS:
            return "STOCHASTIC_VERIFY_ACCEPT_PROBS";
        case BufferId::STOCHASTIC_VERIFY_THRESHOLDS:
            return "STOCHASTIC_VERIFY_THRESHOLDS";
        case BufferId::STOCHASTIC_BATCH_OUTPUT_TOKENS:
            return "STOCHASTIC_BATCH_OUTPUT_TOKENS";
        case BufferId::STOCHASTIC_BATCH_OUTPUT_META:
            return "STOCHASTIC_BATCH_OUTPUT_META";
        case BufferId::MTP_FIRST_TRANSACTION_DIAGNOSTIC:
            return "MTP_FIRST_TRANSACTION_DIAGNOSTIC";
        case BufferId::MTP_COMMITTED_VERIFIER_IDENTITY:
            return "MTP_COMMITTED_VERIFIER_IDENTITY";
        case BufferId::MTP_GENERATION_RESPONSE_TOKENS:
            return "MTP_GENERATION_RESPONSE_TOKENS";
        case BufferId::MTP_LOCAL_HOT_TERMINAL_OBSERVATION:
            return "MTP_LOCAL_HOT_TERMINAL_OBSERVATION";
        case BufferId::MTP_GENERATION_CONTROL:
            return "MTP_GENERATION_CONTROL";
        case BufferId::MTP_GENERATION_DISPATCH_TICKETS:
            return "MTP_GENERATION_DISPATCH_TICKETS";
        case BufferId::MTP_PROMPT_SUFFIX_AUTOMATON:
            return "MTP_PROMPT_SUFFIX_AUTOMATON";
        case BufferId::MTP_SHIFTED_PREFILL_TOKEN_IDS:
            return "MTP_SHIFTED_PREFILL_TOKEN_IDS";
        case BufferId::MTP_SHIFTED_PREFILL_POSITION_IDS:
            return "MTP_SHIFTED_PREFILL_POSITION_IDS";
        case BufferId::MTP_SHIFTED_PREFILL_APPEND_LENGTHS:
            return "MTP_SHIFTED_PREFILL_APPEND_LENGTHS";
        case BufferId::PREFIX_K_STAGING:
            return "PREFIX_K_STAGING";
        case BufferId::PREFIX_V_STAGING:
            return "PREFIX_V_STAGING";
        case BufferId::PREFIX_HYBRID_STATE_STAGING:
            return "PREFIX_HYBRID_STATE_STAGING";
        case BufferId::PREFIX_MTP_K_STAGING:
            return "PREFIX_MTP_K_STAGING";
        case BufferId::PREFIX_MTP_V_STAGING:
            return "PREFIX_MTP_V_STAGING";
        case BufferId::PREFIX_TERMINAL_HIDDEN:
            return "PREFIX_TERMINAL_HIDDEN";
        case BufferId::PREFIX_TERMINAL_LOGITS:
            return "PREFIX_TERMINAL_LOGITS";
        case BufferId::MTP_EMBEDDING:
            return "MTP_EMBEDDING";
        case BufferId::MTP_NORM_HIDDEN:
            return "MTP_NORM_HIDDEN";
        case BufferId::MTP_NORM_EMBEDDING:
            return "MTP_NORM_EMBEDDING";
        case BufferId::MTP_CONCAT:
            return "MTP_CONCAT";
        case BufferId::MTP_PROJECTED:
            return "MTP_PROJECTED";
        case BufferId::MTP_HIDDEN:
            return "MTP_HIDDEN";
        case BufferId::MTP_Q_PROJ:
            return "MTP_Q_PROJ";
        case BufferId::MTP_K_PROJ:
            return "MTP_K_PROJ";
        case BufferId::MTP_V_PROJ:
            return "MTP_V_PROJ";
        case BufferId::MTP_K_FULL_PREFILL:
            return "MTP_K_FULL_PREFILL";
        case BufferId::MTP_V_FULL_PREFILL:
            return "MTP_V_FULL_PREFILL";
        case BufferId::MTP_FA_Q_RAW:
            return "MTP_FA_Q_RAW";
        case BufferId::MTP_FA_GATE:
            return "MTP_FA_GATE";
        case BufferId::MTP_Q_ROPE:
            return "MTP_Q_ROPE";
        case BufferId::MTP_K_ROPE:
            return "MTP_K_ROPE";
        case BufferId::MTP_ATTN_OUTPUT:
            return "MTP_ATTN_OUTPUT";
        case BufferId::MTP_ATTN_PROJ:
            return "MTP_ATTN_PROJ";
        case BufferId::MTP_GATE_PROJ:
            return "MTP_GATE_PROJ";
        case BufferId::MTP_UP_PROJ:
            return "MTP_UP_PROJ";
        case BufferId::MTP_FFN_OUTPUT:
            return "MTP_FFN_OUTPUT";
        case BufferId::MTP_LOGITS:
            return "MTP_LOGITS";
        case BufferId::MTP_LOGITS_GATHERED:
            return "MTP_LOGITS_GATHERED";
        case BufferId::MTP_CONDITION_TOKEN:
            return "MTP_CONDITION_TOKEN";
        case BufferId::MTP_POSITION_IDS:
            return "MTP_POSITION_IDS";
        case BufferId::MTP_VERIFIER_INPUT_TOKENS:
            return "MTP_VERIFIER_INPUT_TOKENS";
        case BufferId::MTP_VERIFIER_STOP_TOKENS:
            return "MTP_VERIFIER_STOP_TOKENS";
        case BufferId::MTP_GREEDY_PENALTY_POLICY:
            return "MTP_GREEDY_PENALTY_POLICY";
        case BufferId::MTP_GENERATED_TOKEN_COUNTS:
            return "MTP_GENERATED_TOKEN_COUNTS";
        case BufferId::MTP_VERIFIER_POSITION_IDS:
            return "MTP_VERIFIER_POSITION_IDS";
        case BufferId::MTP_VERIFIER_REQUEST_LENGTHS:
            return "MTP_VERIFIER_REQUEST_LENGTHS";
        case BufferId::MTP_LOGICAL_SEQUENCE_STATE:
            return "MTP_LOGICAL_SEQUENCE_STATE";
        case BufferId::MTP_LOGICAL_SEQUENCE_STATE_DIAGNOSTIC_SNAPSHOTS:
            return "MTP_LOGICAL_SEQUENCE_STATE_DIAGNOSTIC_SNAPSHOTS";
        case BufferId::MOE_GATE_SCRATCH:
            return "MOE_GATE_SCRATCH";
        case BufferId::MOE_UP_SCRATCH:
            return "MOE_UP_SCRATCH";
        case BufferId::ATTN_OUTPUT_GATE:
            return "ATTN_OUTPUT_GATE";
        case BufferId::GDN_CONV_STATE:
            return "GDN_CONV_STATE";
        case BufferId::GDN_RECURRENCE_IN:
            return "GDN_RECURRENCE_IN";
        case BufferId::GDN_RECURRENCE_OUT:
            return "GDN_RECURRENCE_OUT";
        case BufferId::GDN_QKV:
            return "GDN_QKV";
        case BufferId::GDN_Z:
            return "GDN_Z";
        case BufferId::GDN_ALPHA:
            return "GDN_ALPHA";
        case BufferId::GDN_BETA:
            return "GDN_BETA";
        case BufferId::FA_GATE:
            return "FA_GATE";
        case BufferId::FA_Q_RAW:
            return "FA_Q_RAW";
        case BufferId::QFN_EMBEDDING_ROWS: return "QFN_EMBEDDING_ROWS";
        case BufferId::QFN_HC_NORMALIZED: return "QFN_HC_NORMALIZED";
        case BufferId::QFN_HC_DOWN: return "QFN_HC_DOWN";
        case BufferId::QFN_HC_READ_LOGITS: return "QFN_HC_READ_LOGITS";
        case BufferId::QFN_HC_WRITE_LOGITS: return "QFN_HC_WRITE_LOGITS";
        case BufferId::QFN_NGRAM_ROW_IDS: return "QFN_NGRAM_ROW_IDS";
        case BufferId::QFN_NGRAM_NATIVE_ROWS: return "QFN_NGRAM_NATIVE_ROWS";
        case BufferId::QFN_NGRAM_LOOKUP_STATE: return "QFN_NGRAM_LOOKUP_STATE";
        case BufferId::QFN_NGRAM_SHARD_LOCAL_HEADER: return "QFN_NGRAM_SHARD_LOCAL_HEADER";
        case BufferId::QFN_NGRAM_SHARD_HEADERS: return "QFN_NGRAM_SHARD_HEADERS";
        case BufferId::QFN_NGRAM_SHARD_TRANSPORT_ROWS: return "QFN_NGRAM_SHARD_TRANSPORT_ROWS";
        case BufferId::QFN_NGRAM_SHARD_LOCAL_NATIVE: return "QFN_NGRAM_SHARD_LOCAL_NATIVE";
        case BufferId::QFN_NGRAM_SHARD_GATHERED_NATIVE: return "QFN_NGRAM_SHARD_GATHERED_NATIVE";
        case BufferId::QFN_NGRAM_SHARD_PIPELINE_NATIVE: return "QFN_NGRAM_SHARD_PIPELINE_NATIVE";
        case BufferId::QFN_PLE_EMBEDDING: return "QFN_PLE_EMBEDDING";
        case BufferId::QFN_PLE_KEY: return "QFN_PLE_KEY";
        case BufferId::QFN_PLE_VALUE: return "QFN_PLE_VALUE";
        case BufferId::QFN_PLE_QUERY: return "QFN_PLE_QUERY";
        case BufferId::QFN_PLE_GATED: return "QFN_PLE_GATED";
        case BufferId::QFN_PLE_NORMALIZED: return "QFN_PLE_NORMALIZED";
        case BufferId::QFN_PLE_TOKEN_HISTORY: return "QFN_PLE_TOKEN_HISTORY";
        case BufferId::QFN_PLE_CONV_HISTORY: return "QFN_PLE_CONV_HISTORY";
        case BufferId::QFN_QSA_QUERY: return "QFN_QSA_QUERY";
        case BufferId::QFN_QSA_CANDIDATE_RAW_KEYS: return "QFN_QSA_CANDIDATE_RAW_KEYS";
        case BufferId::QFN_QSA_CANDIDATE_COPY_BYTES: return "QFN_QSA_CANDIDATE_COPY_BYTES";
        case BufferId::QFN_QSA_TRANSACTION_PRIOR: return "QFN_QSA_TRANSACTION_PRIOR";
        case BufferId::QFN_QSA_TRANSACTION_PRIOR_TRAFFIC: return "QFN_QSA_TRANSACTION_PRIOR_TRAFFIC";
        case BufferId::QFN_QSA_RAW_KEY: return "QFN_QSA_RAW_KEY";
        case BufferId::QFN_QSA_PREPARED_QUERY: return "QFN_QSA_PREPARED_QUERY";
        case BufferId::QFN_QSA_SCORES: return "QFN_QSA_SCORES";
        case BufferId::QFN_QSA_SELECTED: return "QFN_QSA_SELECTED";
        case BufferId::QFN_QSA_SELECTED_COUNT: return "QFN_QSA_SELECTED_COUNT";
        case BufferId::QFN_QSA_PARTIALS: return "QFN_QSA_PARTIALS";
        case BufferId::QFN_QSA_OBSERVATIONS: return "QFN_QSA_OBSERVATIONS";
        case BufferId::QFN_QSA_REPLAY: return "QFN_QSA_REPLAY";
        case BufferId::QFN_QSA_POOLED_KEYS: return "QFN_QSA_POOLED_KEYS";
        case BufferId::QFN_QSA_PARTIAL_KEYS: return "QFN_QSA_PARTIAL_KEYS";
        case BufferId::QFN_QSA_POOLED_KEYS_Q8: return "QFN_QSA_POOLED_KEYS_Q8";
        case BufferId::QFN_QSA_QUERY_Q8_META: return "QFN_QSA_QUERY_Q8_META";
        case BufferId::QFN_PLE_TRANSACTION_LIVE: return "QFN_PLE_TRANSACTION_LIVE";
        case BufferId::QFN_PLE_RETAINED_TOKENS: return "QFN_PLE_RETAINED_TOKENS";
        case BufferId::QFN_PLE_RETAINED_NORMALIZED: return "QFN_PLE_RETAINED_NORMALIZED";
        case BufferId::QFN_PLE_TRANSACTION_COPY_BYTES: return "QFN_PLE_TRANSACTION_COPY_BYTES";
        case BufferId::QFN_PLE_PRIOR_TOKEN_HISTORY: return "QFN_PLE_PRIOR_TOKEN_HISTORY";
        case BufferId::QFN_PLE_PRIOR_CONV_HISTORY: return "QFN_PLE_PRIOR_CONV_HISTORY";
        case BufferId::QFN_POOLED_OWNER_CACHE:
            return "QFN_POOLED_OWNER_CACHE";
        case BufferId::QFN_POOLED_OWNER_FRAME:
            return "QFN_POOLED_OWNER_FRAME";
        case BufferId::QFN_POOLED_OWNER_NATIVE:
            return "QFN_POOLED_OWNER_NATIVE";
        case BufferId::QFN_POOLED_COORDINATOR_POLICY:
            return "QFN_POOLED_COORDINATOR_POLICY";
        case BufferId::QFN_POOLED_COORDINATOR_FRAME:
            return "QFN_POOLED_COORDINATOR_FRAME";
        case BufferId::QFN_POOLED_COORDINATOR_NATIVE:
            return "QFN_POOLED_COORDINATOR_NATIVE";
        case BufferId::QFN_POOLED_SOURCE_FRAME:return "QFN_POOLED_SOURCE_FRAME";
        case BufferId::QFN_POOLED_SOURCE_NATIVE:return "QFN_POOLED_SOURCE_NATIVE";
        case BufferId::GDN_PREPARED_QK: return "GDN_PREPARED_QK";
        case BufferId::DSV4_HC_MIXES: return "DSV4_HC_MIXES";
        case BufferId::DSV4_HC_POST: return "DSV4_HC_POST";
        case BufferId::DSV4_HC_COMB: return "DSV4_HC_COMB";
        case BufferId::DSV4_QR: return "DSV4_QR";
        case BufferId::DSV4_Q: return "DSV4_Q";
        case BufferId::DSV4_COMP_KV: return "DSV4_COMP_KV";
        case BufferId::DSV4_COMP_SCORE: return "DSV4_COMP_SCORE";
        case BufferId::DSV4_IDX_Q: return "DSV4_IDX_Q";
        case BufferId::DSV4_IDX_W: return "DSV4_IDX_W";
        case BufferId::DSV4_IDX_KV: return "DSV4_IDX_KV";
        case BufferId::DSV4_IDX_SCORE: return "DSV4_IDX_SCORE";
        case BufferId::DSV4_IDX_SCORES: return "DSV4_IDX_SCORES";
        case BufferId::DSV4_IDX_SELECTED: return "DSV4_IDX_SELECTED";
        case BufferId::DSV4_ATTN: return "DSV4_ATTN";
        case BufferId::DSV4_ATTN_PARTIAL: return "DSV4_ATTN_PARTIAL";
        case BufferId::DSV4_OA: return "DSV4_OA";
        case BufferId::DSV4_IMAGE_BANK: return "DSV4_IMAGE_BANK";
        case BufferId::DSV4_TERMINAL_ROW: return "DSV4_TERMINAL_ROW";
        case BufferId::DSV4_IMAGE_ROW_MAP: return "DSV4_IMAGE_ROW_MAP";
        case BufferId::DSV4_RAW_RING: return "DSV4_RAW_RING";
        case BufferId::DSV4_COMP_RING_KV: return "DSV4_COMP_RING_KV";
        case BufferId::DSV4_COMP_RING_SCORE: return "DSV4_COMP_RING_SCORE";
        case BufferId::DSV4_COMP_POOL: return "DSV4_COMP_POOL";
        case BufferId::DSV4_IDX_RING_KV: return "DSV4_IDX_RING_KV";
        case BufferId::DSV4_IDX_RING_SCORE: return "DSV4_IDX_RING_SCORE";
        case BufferId::DSV4_IDX_POOL: return "DSV4_IDX_POOL";
        case BufferId::DSV4_ROUTE_IDS: return "DSV4_ROUTE_IDS";
        case BufferId::DSV4_ROUTE_WEIGHTS: return "DSV4_ROUTE_WEIGHTS";
        case BufferId::DSV4_ROUTER_LOGITS: return "DSV4_ROUTER_LOGITS";
        case BufferId::DSPARK_VERIFY_PENDING_RAW: return "DSPARK_VERIFY_PENDING_RAW";
        case BufferId::DSPARK_VERIFY_PENDING_ATTN_POOL: return "DSPARK_VERIFY_PENDING_ATTN_POOL";
        case BufferId::DSPARK_VERIFY_PENDING_IDX_POOL: return "DSPARK_VERIFY_PENDING_IDX_POOL";
        case BufferId::DSPARK_VERIFY_PENDING_ATTN_KV: return "DSPARK_VERIFY_PENDING_ATTN_KV";
        case BufferId::DSPARK_VERIFY_PENDING_ATTN_SCORE: return "DSPARK_VERIFY_PENDING_ATTN_SCORE";
        case BufferId::DSPARK_VERIFY_PENDING_IDX_KV: return "DSPARK_VERIFY_PENDING_IDX_KV";
        case BufferId::DSPARK_VERIFY_PENDING_IDX_SCORE: return "DSPARK_VERIFY_PENDING_IDX_SCORE";
        case BufferId::DSPARK_VERIFY_ATTN_PARTIALS: return "DSPARK_VERIFY_ATTN_PARTIALS";
        case BufferId::DSPARK_VERIFY_IDX_SCORES: return "DSPARK_VERIFY_IDX_SCORES";
        case BufferId::DSPARK_VERIFY_IDX_SELECTED: return "DSPARK_VERIFY_IDX_SELECTED";
        case BufferId::DSPARK_VERIFY_DECODE_ROWS: return "DSPARK_VERIFY_DECODE_ROWS";
        case BufferId::DSPARK_CONTEXT_CAPTURE: return "DSPARK_CONTEXT_CAPTURE";
        case BufferId::DSPARK_CONTEXT_PROJECTED: return "DSPARK_CONTEXT_PROJECTED";
        case BufferId::DSPARK_CONTEXT_LATENT: return "DSPARK_CONTEXT_LATENT";
        case BufferId::DSPARK_RING: return "DSPARK_RING";
        case BufferId::DSPARK_TRUNK: return "DSPARK_TRUNK";
        case BufferId::DSPARK_POSITIONS: return "DSPARK_POSITIONS";
        case BufferId::DSPARK_HC_MIX: return "DSPARK_HC_MIX";
        case BufferId::DSPARK_HC_POST: return "DSPARK_HC_POST";
        case BufferId::DSPARK_HC_COMB: return "DSPARK_HC_COMB";
        case BufferId::DSPARK_NORMALIZED: return "DSPARK_NORMALIZED";
        case BufferId::DSPARK_QUERY_RANK: return "DSPARK_QUERY_RANK";
        case BufferId::DSPARK_QUERY: return "DSPARK_QUERY";
        case BufferId::DSPARK_KV: return "DSPARK_KV";
        case BufferId::DSPARK_ATTN: return "DSPARK_ATTN";
        case BufferId::DSPARK_OUT_RANK: return "DSPARK_OUT_RANK";
        case BufferId::DSPARK_OUT: return "DSPARK_OUT";
        case BufferId::DSPARK_CPU_DECODED_CONTEXT: return "DSPARK_CPU_DECODED_CONTEXT";
        case BufferId::DSPARK_ROUTE_IDS: return "DSPARK_ROUTE_IDS";
        case BufferId::DSPARK_ROUTE_WEIGHTS: return "DSPARK_ROUTE_WEIGHTS";
        case BufferId::DSPARK_ROUTED: return "DSPARK_ROUTED";
        case BufferId::DSPARK_SHARED: return "DSPARK_SHARED";
        case BufferId::DSPARK_COMBINED: return "DSPARK_COMBINED";
        case BufferId::DSPARK_SHARED_GATE: return "DSPARK_SHARED_GATE";
        case BufferId::DSPARK_SHARED_UP: return "DSPARK_SHARED_UP";
        case BufferId::DSPARK_BLOCK_IDS: return "DSPARK_BLOCK_IDS";
        case BufferId::DSPARK_EMBEDDING: return "DSPARK_EMBEDDING";
        case BufferId::DSPARK_HEAD_RAW: return "DSPARK_HEAD_RAW";
        case BufferId::DSPARK_LOGITS: return "DSPARK_LOGITS";
        case BufferId::DSPARK_MARKOV_W1: return "DSPARK_MARKOV_W1";
        case BufferId::DSPARK_MARKOV_BIAS: return "DSPARK_MARKOV_BIAS";
        case BufferId::DSPARK_CONF_INPUT: return "DSPARK_CONF_INPUT";
        case BufferId::DSPARK_TOPK_VALS: return "DSPARK_TOPK_VALS";
        case BufferId::DSPARK_TOPK_IDS: return "DSPARK_TOPK_IDS";
        case BufferId::DSPARK_CONFIDENCE: return "DSPARK_CONFIDENCE";
        case BufferId::DSPARK_SUPPORT: return "DSPARK_SUPPORT";
        case BufferId::DSPARK_PROPOSALS: return "DSPARK_PROPOSALS";
        case BufferId::DSPARK_PROBABILITY: return "DSPARK_PROBABILITY";
        case BufferId::DSPARK_HEAD_MIX: return "DSPARK_HEAD_MIX";
        case BufferId::DSPARK_VERIFY_ACCEPTED_COUNTS: return "DSPARK_VERIFY_ACCEPTED_COUNTS";
        case BufferId::DSPARK_VERIFY_DECISION_RECEIPT: return "DSPARK_VERIFY_DECISION_RECEIPT";
        case BufferId::DSPARK_VERIFY_GREEDY_IDS: return "DSPARK_VERIFY_GREEDY_IDS";
        case BufferId::DSPARK_VERIFY_GREEDY_VALUES: return "DSPARK_VERIFY_GREEDY_VALUES";
        case BufferId::DSPARK_CUDA_CONTROL: return "DSPARK_CUDA_CONTROL";
        case BufferId::NEXTN_ROW_TOKENS: return "NEXTN_ROW_TOKENS";
        case BufferId::NEXTN_ROW_POSITIONS: return "NEXTN_ROW_POSITIONS";
        case BufferId::NEXTN_EMBEDDING: return "NEXTN_EMBEDDING";
        case BufferId::NEXTN_JOINT: return "NEXTN_JOINT";
        case BufferId::NEXTN_CONTEXT_TRUNK: return "NEXTN_CONTEXT_TRUNK";
        case BufferId::NEXTN_CONTEXT_MIX: return "NEXTN_CONTEXT_MIX";
        case BufferId::NEXTN_CONTEXT_NORM: return "NEXTN_CONTEXT_NORM";
        case BufferId::NEXTN_PENDING_RAW: return "NEXTN_PENDING_RAW";
        case BufferId::DSV41_PRE: return "DSV41_PRE";
        case BufferId::DSV41_POST: return "DSV41_POST";
        case BufferId::DSV41_COMB: return "DSV41_COMB";
        case BufferId::DSV41_SHORTLIST: return "DSV41_SHORTLIST";
        case BufferId::DSV41_CANDIDATES: return "DSV41_CANDIDATES";
        case BufferId::DSV41_RING: return "DSV41_RING";
        case BufferId::DSV41_KV_POOL: return "DSV41_KV_POOL";
        case BufferId::DSV41_INDEX_POOL: return "DSV41_INDEX_POOL";
        case BufferId::DSV41_CARRY_KV: return "DSV41_CARRY_KV";
        case BufferId::DSV41_CARRY_SCORE: return "DSV41_CARRY_SCORE";
        case BufferId::DSV41_TOKEN_HISTORY: return "DSV41_TOKEN_HISTORY";
        case BufferId::DSV41_PREFIX_SLOTS: return "DSV41_PREFIX_SLOTS";
        case BufferId::DSV41_SCRATCH: return "DSV41_SCRATCH";
        case BufferId::DSV41_FFN_OUTPUT: return "DSV41_FFN_OUTPUT";
        case BufferId::DSV41_TOKEN_MAP: return "DSV41_TOKEN_MAP";
        case BufferId::DSV41_ENGRAM_NATIVE: return "DSV41_ENGRAM_NATIVE";
        case BufferId::DSV41_ENGRAM_LOOKUP_STATE: return "DSV41_ENGRAM_LOOKUP_STATE";
        case BufferId::DSV41_CHUNK_WORDS: return "DSV41_CHUNK_WORDS";
        case BufferId::NEMOCHONK_EMBEDDING_ROWS: return "NEMOCHONK_EMBEDDING_ROWS";
        case BufferId::NEMOCHONK_STREAMS: return "NEMOCHONK_STREAMS";
        case BufferId::NEMOCHONK_SHORTCUT: return "NEMOCHONK_SHORTCUT";
        case BufferId::NEMOCHONK_MIXER_OUT: return "NEMOCHONK_MIXER_OUT";
        case BufferId::NEMOCHONK_MTP_STREAMS: return "NEMOCHONK_MTP_STREAMS";
        case BufferId::NEMOCHONK_GDP_CONV_STATE: return "NEMOCHONK_GDP_CONV_STATE";
        case BufferId::NEMOCHONK_GDP_RECURRENCE_STATE: return "NEMOCHONK_GDP_RECURRENCE_STATE";
        case BufferId::NEMOCHONK_GDP_CONV_SNAPSHOT: return "NEMOCHONK_GDP_CONV_SNAPSHOT";
        case BufferId::NEMOCHONK_GDP_STATE_SNAPSHOT: return "NEMOCHONK_GDP_STATE_SNAPSHOT";
        case BufferId::NEMOCHONK_MQA_K_CACHE: return "NEMOCHONK_MQA_K_CACHE";
        case BufferId::NEMOCHONK_MQA_V_CACHE: return "NEMOCHONK_MQA_V_CACHE";
        case BufferId::NEMOCHONK_IDX_K_CACHE: return "NEMOCHONK_IDX_K_CACHE";
        case BufferId::NEMOCHONK_IDX_Q: return "NEMOCHONK_IDX_Q";
        case BufferId::NEMOCHONK_IDX_W: return "NEMOCHONK_IDX_W";
        case BufferId::NEMOCHONK_IDX_SCORES: return "NEMOCHONK_IDX_SCORES";
        case BufferId::NEMOCHONK_IDX_TOPK: return "NEMOCHONK_IDX_TOPK";
        case BufferId::NEMOCHONK_MOE_LATENT: return "NEMOCHONK_MOE_LATENT";
        case BufferId::NEMOCHONK_MOE_FUSED_AR: return "NEMOCHONK_MOE_FUSED_AR";
        case BufferId::NEMOCHONK_MEGAKERNEL_SCRATCH: return "NEMOCHONK_MEGAKERNEL_SCRATCH";
        case BufferId::_COUNT:
            return "_COUNT";
        }
        return "UNKNOWN";
    }

    /**
     * @brief Per-layer KV cache buffer identifier.
     *
     * KV caches are per-layer and don't fit into the fixed BufferId enum.
     * They are registered separately with BufferArena via layer + type.
     */
    struct KVBufferId
    {
        int layer;
        enum Type : uint8_t
        {
            KEY,
            VALUE
        } type;

        bool operator==(const KVBufferId &o) const { return layer == o.layer && type == o.type; }
        bool operator!=(const KVBufferId &o) const { return !(*this == o); }

        std::string to_string() const
        {
            return std::string("KV_") + (type == KEY ? "KEY" : "VALUE") + "_L" + std::to_string(layer);
        }
    };

} // namespace llaminar2
