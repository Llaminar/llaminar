/**
 * @file SnapshotCapture.cpp
 * @brief Converts concrete graph-stage observations into stable parity keys.
 *
 * Snapshot capture is diagnostic-only: graph execution publishes each selected
 * stage's already-produced tensor through its declared stream/event edge, and
 * this component copies that host-visible observation into the semantic names
 * consumed by model parity tests and their CSV evidence.  It deliberately
 * maps by the real producing graph node rather than by a historical model
 * convention so optimized, captured, and heterogeneous paths expose the same
 * numerical checkpoints without changing production arithmetic. Segmented
 * prefill additionally retains each live bucket under an explicit context and
 * joins sequence-shaped values back into one full-prompt checkpoint only after
 * all chunks have published their diagnostic copies.
 * Projection-distributed experts publish per-route output-column shards at
 * the down producer and complete folded rows at the assembly producer; their
 * typed publication contracts prevent the ordinary expert-sum interpretation.
 *
 * HC injection logits, updated trunks and next-branch normalization have exact
 * producer/output identities. Fused normalization publishes its distinct 4H
 * result only when that descriptor exists; H-wide residual reads stay separate.
 *
 * Named router outputs drive both semantic publication and singleton descriptor
 * selection, keeping unrequested probability buffers out of retained arenas.
 *
 * Extracted from DeviceGraphOrchestrator.h (Phase 2 of DGO refactor).
 */

#include "SnapshotCapture.h"
#include "../tensors/SIMDHelpers.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include "utils/Logger.h"

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Resolve the one semantic value owned by a named router output.
         * @param name Unqualified routing producer or selected-route publisher.
         * @param output Actual output descriptor name, including singleton views.
         * @return Its canonical key, or an empty string for an unrelated output.
         *
         * Graph capture asks about each output separately before arena binding.
         * Advertising all router values for one descriptor would retain unused
         * probability storage whose TP row ownership changes below M512, making
         * smaller alternatives exceed the already-captured shared arena.
         */
        std::string routingSnapshotOutputKey(
            const std::string &name, const std::string_view output)
        {
            const auto position = name.find("_moe_routing");
            if (position == std::string::npos)
                return {};
            const std::string prefix = name.substr(0, position);
            if (output == "router_logits" || output == "logits")
                return prefix + "_MOE_ROUTER_OUTPUT";
            if (output == "routing_indices" || output == "indices" ||
                output == "output_indices_tensor")
                return prefix + "_MOE_ROUTING_INDICES";
            if (output == "routing_weights" || output == "weights" ||
                output == "output_weights_tensor")
                return prefix + "_MOE_ROUTING_WEIGHTS";
            return {};
        }

        /**
         * @brief Resolve exact HC producers without residual/projection substring collisions.
         * @param name Concrete unqualified graph producer, retaining layer or predictor identity.
         * @param output Actual output name; empty enumerates possible producer outputs.
         * @return No value for another producer, otherwise only owned semantic keys.
         * @details Injection C is four logits, residual output is 4H, and the next
         * FFN branch norm is 4H. A fused write may expose both latter outputs;
         * its potential inventory never invents a missing normalized descriptor.
         */
        std::optional<std::vector<std::string>> hyperconnectionSnapshotOutputKeys(
            const std::string &name,std::string_view output)
        {
            const auto one=[&](std::string_view suffix,std::string_view operand,
                std::initializer_list<std::string_view> semantics)
                ->std::optional<std::vector<std::string>> {
                if(!name.ends_with(suffix))return std::nullopt;
                std::vector<std::string> keys;
                if(output.empty() || output==operand)
                {
                    const auto prefix=name.substr(0,name.size()-suffix.size());
                    for(const auto semantic:semantics)keys.push_back(prefix+std::string(semantic));
                }
                return keys;
            };
            if(auto keys=one("_hc_attn_write_projection","C",{"_HC_ATTN_WRITE_LOGITS"}))return keys;
            if(auto keys=one("_hc_ffn_write_projection","C",{"_HC_FFN_WRITE_LOGITS"}))return keys;
            if(auto keys=one("_hc_attn_branch_norm","output",{"_GR_NORM"}))return keys;
            if(auto keys=one("_hc_ffn_branch_norm","output",{"_HC_FFN_BRANCH_NORM"}))return keys;
            constexpr std::string_view write="_hc_attn_write";
            if(name.ends_with(write))
            {
                const auto prefix=name.substr(0,name.size()-write.size());
                std::vector<std::string> keys;
                if(output.empty() || output=="output")
                {
                    keys.push_back(prefix+"_GR_WRITE");
                    keys.push_back(prefix+"_ATTENTION_RESIDUAL");
                }
                if(output.empty() || output=="normalized")keys.push_back(prefix+"_HC_FFN_BRANCH_NORM");
                return keys;
            }
            return one("_hc_ffn_write","output",{"_FFN_RESIDUAL"});
        }

        /**
         * @brief Name Flash Next values by their exact producing operation and output.
         * @param name Unqualified graph node, retaining its layer or predictor namespace.
         * @param output Named output; an empty name enumerates all possible semantic keys.
         * @return No value for other operations, otherwise only this producer's keys.
         *
         * Indexer scratch and counters are not mathematical checkpoints. Naming
         * its outputs separately prevents filtered capture from retaining the
         * entire score workspace or publishing a pool as a query tensor.
         */
        std::optional<std::vector<std::string>> flashNextSnapshotOutputKeys(
            const std::string &name, std::string_view output)
        {
            if(auto keys=hyperconnectionSnapshotOutputKeys(name,output))return keys;
            const auto one = [&](std::string_view suffix, std::string_view operand,
                                 std::initializer_list<std::string_view> semantics)
                -> std::optional<std::vector<std::string>>
            {
                if (!name.ends_with(suffix)) return std::nullopt;
                std::vector<std::string> keys;
                if (output.empty() || output == operand)
                {
                    const auto prefix = name.substr(0, name.size() - suffix.size());
                    for (const auto semantic : semantics)
                        keys.push_back(prefix + std::string(semantic));
                }
                return keys;
            };
            // A prepared GDN composite retains two mathematical outputs.
            // Ordinary separate projections expose only C, so actual-output
            // filtering never invents a normalized payload on that program.
            constexpr std::string_view gdn_projection="_gdn_out_proj";
            if(name.ends_with(gdn_projection)) {
                const auto prefix=name.substr(0,name.size()-gdn_projection.size());
                std::vector<std::string> keys;
                if(output.empty()||output=="C")keys.push_back(prefix+"_ATTENTION_OUTPUT");
                if(output.empty()||output=="normalized")keys.push_back(prefix+"_GDN_NORM_GATE_OUTPUT");
                return keys;
            }
            if (auto keys = one("_qsa_query_proj", "C", {"_QSA_INDEXER_RAW_QUERY"})) return keys;
            constexpr std::string_view indexer = "_qsa_indexer";
            if (!name.ends_with(indexer)) return std::nullopt;
            const auto prefix = name.substr(0, name.size() - indexer.size());
            std::vector<std::string> keys;
            for (const auto &[operand, semantic] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
                     {"prepared_query", "_QSA_INDEXER_QUERY"},
                     {"pooled_keys", "_QSA_INDEXER_POOLED_KEYS"},
                     {"selected", "_QSA_SELECTED_INDICES"}})
                if (output.empty() || output == operand)
                    keys.push_back(prefix + std::string(semantic));
            return keys;
        }

        /** @brief Exact graph grammar for the two residual-normalization producers. */
        enum class NormSnapshotKind { Attention, FeedForward };

        /** @brief Parsed stage identity; a model-layer index never means MTP depth. */
        struct NormSnapshotProducer
        {
            NormSnapshotKind kind;
            std::string prefix;
            std::optional<int> layer;
        };

        /** @brief Parse an exact norm suffix and its optional main-layer index.
         * @param name Unqualified node; transaction contexts are handled by callers.
         * @return Producer identity, or no value for an unrelated graph node.
         *
         * MTP prefixes such as MTP2 name a predictor depth. Preserve that
         * namespace, but never decrement its depth to invent another predictor.
         */
        std::optional<NormSnapshotProducer> normSnapshotProducer(const std::string &name)
        {
            constexpr std::string_view attention = "_attn_norm";
            constexpr std::string_view ffn = "_ffn_norm";
            const auto kind = name.ends_with(ffn) ? NormSnapshotKind::FeedForward
                                                 : NormSnapshotKind::Attention;
            const auto suffix = kind == NormSnapshotKind::FeedForward ? ffn : attention;
            if (!name.ends_with(suffix)) return std::nullopt;
            NormSnapshotProducer producer{kind, name.substr(0, name.size() - suffix.size()), {}};
            if (producer.prefix.starts_with("layer"))
            {
                const auto digits = std::string_view(producer.prefix).substr(5);
                int layer = -1;
                const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
                const bool decimal = !digits.empty() && std::all_of(
                    digits.begin(), digits.end(), [](char digit) { return digit >= '0' && digit <= '9'; });
                if (decimal && (digits.size() == 1 || digits.front() != '0') &&
                    parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() && layer >= 0)
                    producer.layer = layer;
            }
            return producer;
        }

        /** @brief Resolve semantic keys from one actual named normalization output.
         * @param name Unqualified graph producer name.
         * @param output Actual name, including singleton descriptor-filtered views.
         * @return Only keys owned by this output; no positional or shape inference.
         */
        std::vector<std::string> normSnapshotOutputKeys(
            const std::string &name, const std::string_view output)
        {
            const auto producer = normSnapshotProducer(name);
            if (!producer) return {};
            const auto normalized = SnapshotCapture::convertStageNameToSnapshotKey(name);
            if (output == "branch_read")
            {
                std::vector<std::string> keys{normalized};
                if (producer->kind == NormSnapshotKind::Attention)
                    keys.push_back(producer->prefix + "_GR_READ");
                return keys;
            }
            if (output == "norm_output" || output == "output") return {normalized};
            if (output != "residual_out") return {};
            std::vector<std::string> keys{normalized + "_RESIDUAL_OUT"};
            if (producer->kind == NormSnapshotKind::FeedForward)
            {
                // The same producer just performed this layer's attention add.
                if (producer->layer)
                    keys.push_back(producer->prefix + "_ATTENTION_RESIDUAL");
            }
            else if (producer->layer && *producer->layer > 0)
            {
                // The next main layer's fused attention norm materializes the
                // preceding layer's complete FFN residual without new arithmetic.
                keys.push_back("layer" + std::to_string(*producer->layer - 1) + "_FFN_RESIDUAL");
            }
            return keys;
        }

        /**
         * @brief Row ownership used when rebuilding a segmented prefill snapshot.
         *
         * Most checkpoints publish one row per real token. Canonical routed
         * expert contributions instead publish one row per `(token, route)`
         * pair and retain the fixed graph bucket's inactive suffix. Terminal
         * values, such as last-token logits, do not describe a token sequence.
         */
        enum class PrefillSnapshotSequenceLayout : std::uint8_t
        {
            LogicalRows,     ///< Exactly one captured row per real token.
            PackedRouteRows, ///< `top_k` captured rows per real token.
            Terminal,        ///< Latest observation is the complete value.
        };

        /** @return True when @p value ends with the exact semantic suffix. */
        bool hasSemanticSuffix(
            const std::string &value,
            const std::string_view suffix) noexcept
        {
            return value.size() >= suffix.size() &&
                   value.compare(
                       value.size() - suffix.size(),
                       suffix.size(),
                       suffix) == 0;
        }

        /**
         * @brief Classify the live-row geometry of one semantic checkpoint.
         *
         * The packed route contribution is named by its typed graph output.
         * All other tensors remain sequence-shaped only when their producer
         * already projected the first fixed bucket down to real token rows.
         */
        PrefillSnapshotSequenceLayout prefillSnapshotSequenceLayout(
            const std::string &semantic_key,
            const StoredSnapshot &first,
            const size_t first_logical_rows) noexcept
        {
            if(first.semantic_axis==SnapshotSemanticAxis::StatePrefixRows)
                return PrefillSnapshotSequenceLayout::Terminal;
            constexpr std::string_view kRouteContributions =
                "_MOE_ROUTE_CONTRIBUTIONS";
            if (hasSemanticSuffix(
                    semantic_key,
                    kRouteContributions) || hasSemanticSuffix(semantic_key, "_MOE_LOCAL_ROUTE_CONTRIBUTIONS") ||
                semantic_key.find("_MOE_OVERLAY_ROUTE_CONTRIBUTIONS_") != std::string::npos)
            {
                return PrefillSnapshotSequenceLayout::PackedRouteRows;
            }
            return first.rows == first_logical_rows
                       ? PrefillSnapshotSequenceLayout::LogicalRows
                       : PrefillSnapshotSequenceLayout::Terminal;
        }

        /**
         * @brief Name the routing-index companion that owns `top_k` geometry.
         * @return Companion key, or an empty string for a non-route checkpoint.
         */
        std::string routingIndexCompanionKey(
            const std::string &semantic_key)
        {
            constexpr std::string_view kRouteContributions =
                "_MOE_ROUTE_CONTRIBUTIONS";
            const auto target = semantic_key.find("_MOE_OVERLAY_ROUTE_CONTRIBUTIONS_");
            if (target != std::string::npos)
                return semantic_key.substr(0, target) + "_MOE_ROUTING_INDICES";
            const std::string_view local = "_MOE_LOCAL_ROUTE_CONTRIBUTIONS";
            const auto suffix = hasSemanticSuffix(semantic_key, local) ? local : kRouteContributions;
            if (!hasSemanticSuffix(semantic_key, suffix)) return {};
            return semantic_key.substr(0, semantic_key.size() - suffix.size()) + "_MOE_ROUTING_INDICES";
        }

        std::string snapshotContextPrefix(const std::string &context)
        {
            std::string result;
            result.reserve(context.size());
            bool previous_underscore = false;
            for (char c : context)
            {
                const unsigned char uc = static_cast<unsigned char>(c);
                if (std::isalnum(uc))
                {
                    result.push_back(static_cast<char>(std::toupper(uc)));
                    previous_underscore = false;
                }
                else if (!previous_underscore)
                {
                    result.push_back('_');
                    previous_underscore = true;
                }
            }
            while (!result.empty() && result.back() == '_')
                result.pop_back();
            return result.empty() ? "CONTEXT" : result;
        }

        /**
         * @brief Name the complete semantic value produced by an embedding join.
         *
         * Vocabulary-parallel embedding stages publish local partials. Their
         * already-existing collective is the finalizer on every participant;
         * the diagnostic suffix must not hide that complete canonical value.
         * Keep the existing name parser as the authority for MTP depth spelling.
         * @return Canonical embedding key, or empty for an unrelated producer.
         */
        std::string finalizedEmbeddingSnapshotKey(const std::string &stage_name)
        {
            if (stage_name != "embedding_allreduce" &&
                !stage_name.ends_with("_embedding_allreduce"))
                return {};
            const auto diagnostic = SnapshotCapture::convertStageNameToSnapshotKey(stage_name);
            constexpr std::string_view suffix = "_ALLREDUCED";
            return diagnostic.substr(0, diagnostic.size() - suffix.size());
        }

        /**
         * @brief Apply the immutable capture bank's context grammar to filter keys.
         * @param context Request/transaction context before the `::` boundary.
         * @param keys Semantic producer keys within that context.
         * @return Qualified keys using exactly the capture publication spelling.
         */
        std::vector<std::string> qualifySnapshotKeys(
            const std::string &context, std::vector<std::string> keys)
        {
            const auto prefix = snapshotContextPrefix(context) + "_";
            for (auto &key : keys)
                key = prefix + key;
            return keys;
        }

        /**
         * @brief Name one ordered cumulative ExpertOverlay contribution.
         *
         * Each graph-native overlay ticket consume copies the routed-expert
         * accumulator back to the continuation participant after exactly one
         * target has returned its sparse rows.  The ordinary
         * `MOE_EXPERT_OUTPUT` key intentionally keeps only the final consume,
         * which is the semantic model checkpoint.  This diagnostic key retains
         * each intermediate cumulative value as well, allowing a parity report
         * to isolate the participant that first introduces a numerical error.
         *
         * @param stage_name Concrete ticket-consume graph node name.
         * @return Stable semantic key, or an empty string for a malformed name.
         */
        std::string overlayTicketCumulativeSnapshotKey(
            const std::string &stage_name)
        {
            constexpr std::string_view kTicketConsume =
                "_moe_overlay_ticket_consume_";
            const size_t marker = stage_name.find(kTicketConsume);
            if (marker == std::string::npos)
                return {};

            const std::string prefix = stage_name.substr(0, marker);
            const std::string participant = stage_name.substr(
                marker + kTicketConsume.size());
            if (prefix.empty() || participant.empty())
                return {};

            return prefix + "_MOE_OVERLAY_CUMULATIVE_" +
                   snapshotContextPrefix(participant);
        }

        /** @brief Name an exact per-target canonical route bank, never its reduced expert row. */
        std::string overlayTicketRouteSnapshotKey(const std::string &stage_name)
        {
            for (const auto marker : {std::string_view("_moe_overlay_canonical_ticket_consume_"),
                                      std::string_view("_moe_overlay_ticket_consume_")})
            {
                const auto position = stage_name.find(marker);
                if (position != std::string::npos && position && position + marker.size() < stage_name.size())
                    return stage_name.substr(0, position) + "_MOE_OVERLAY_ROUTE_CONTRIBUTIONS_" +
                        snapshotContextPrefix(stage_name.substr(position + marker.size()));
            }
            return {};
        }

        /**
         * @brief Resolve the model-layer prefix for a pinned route producer.
         *
         * A LocalTP continuation can publish this evidence through either its
         * overlay-return ordered reducer or the mapped-sparse local reducer.
         * A single-participant continuation publishes the identical views at
         * its final mapped return join, after grouped planning has finalized
         * the invocation-local domain assignment ledger. Projection-distributed
         * execution publishes the same evidence after assembling full rows on
         * every participant. Its down producer publishes column-sharded route
         * addends separately, before folding and scratch reuse. These nodes
         * observe the same runtime authority;
         * the projection output additionally declares complete-value semantics
         * so TP diagnostic aggregation does not sum its identical replicas.
         */
        std::string pinnedRouteEvidencePrefix(
            const std::string &stage_name)
        {
            constexpr std::string_view kOrderedReduce =
                "_moe_overlay_continuation_routes_ordered_reduce";
            constexpr std::string_view kMappedSparseLocalTPReduce =
                "_moe_mapped_routes_ordered_reduce";
            constexpr std::string_view kMappedReturn =
                "_moe_overlay_activation_return_consume";
            size_t marker = stage_name.find(kOrderedReduce);
            if (marker == std::string::npos)
                marker = stage_name.find(kMappedSparseLocalTPReduce);
            if (marker == std::string::npos)
                marker = stage_name.find(kMappedReturn);
            if (marker == std::string::npos && stage_name.ends_with("_projection_assemble"))
                marker = stage_name.size() - std::string_view("_projection_assemble").size();
            if (marker == std::string::npos && stage_name.ends_with("_projection_import_down"))
                marker = stage_name.size() - std::string_view("_projection_import_down").size();
            if (marker == std::string::npos && stage_name.ends_with("_projection_shared_columns"))
                marker = stage_name.size() - std::string_view("_projection_shared_columns").size();
            return marker == std::string::npos
                       ? std::string{}
                       : stage_name.substr(0, marker);
        }

        /**
         * @brief Map one named device view to its stable parity checkpoint.
         *
         * @param prefix Model-layer prefix returned by
         *        @ref pinnedRouteEvidencePrefix.
         * @param output_name Typed StageDumpInfo output name.
         * @return Stable snapshot key, or an empty string for unrelated data.
         */
        std::string pinnedRouteEvidenceKey(
            const std::string &prefix,
            const std::string &output_name)
        {
            if (output_name == "output")
                return prefix + "_MOE_EXPERT_OUTPUT";
            if (output_name == "routed_output")
                return prefix + "_MOE_EXPERT_OUTPUT";
            if (output_name == "shared_output")
                return prefix + "_MOE_SHARED_GATE_OUTPUT";
            if (output_name == "combined_output")
                return prefix + "_MOE_COMBINED_OUTPUT";
            if (output_name == "canonical_route_contributions")
                return prefix + "_MOE_ROUTE_CONTRIBUTIONS";
            if (output_name == "domain_route_participant_ids")
                return prefix + "_MOE_DOMAIN_ROUTE_PARTICIPANT_IDS";
            if (output_name == "runtime_route_weights")
                return prefix + "_MOE_RUNTIME_ROUTE_WEIGHTS";
            if (output_name == "overlay_route_participants_bank0")
                return prefix + "_MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK0";
            if (output_name == "overlay_route_bank0_epoch")
                return prefix + "_MOE_OVERLAY_ROUTE_BANK0_EPOCH";
            if (output_name == "overlay_route_participants_bank1")
                return prefix + "_MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK1";
            if (output_name == "overlay_route_bank1_epoch")
                return prefix + "_MOE_OVERLAY_ROUTE_BANK1_EPOCH";
            if (output_name == "overlay_route_selected_bank")
                return prefix + "_MOE_OVERLAY_ROUTE_SELECTED_BANK";
            return {};
        }

    } // namespace

    // =========================================================================
    // Stage capture routing
    // =========================================================================

    void SnapshotCapture::captureStage(const std::string &name, const StageDumpInfo &dump)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (const size_t context_sep = name.find("::"); context_sep != std::string::npos)
        {
            SnapshotCapture scoped_capture;
            scoped_capture.captureStage(name.substr(context_sep + 2), dump);
            const std::string prefix = snapshotContextPrefix(name.substr(0, context_sep));
            for (const auto &entry : scoped_capture.all())
            {
                snapshots_[prefix + "_" + entry.first] = entry.second;
            }
            return;
        }

        LOG_TRACE("[Snapshot] Callback invoked for stage: " << name
                                                            << " outputs.size=" << dump.outputs.size());

        if (flashNextSnapshotOutputKeys(name, {}))
        {
            for (const auto &output : dump.outputs)
            {
                // Empty names request no actual value; only name-only inventory
                // queries enumerate every potential producer output.
                if(!output.name || !*output.name)continue;
                const auto keys = flashNextSnapshotOutputKeys(name, output.name);
                for (const auto &key : *keys)
                    if (output.data || output.observed_header) storeOutput(key, output);
            }
            return;
        }

        if (const auto key = finalizedEmbeddingSnapshotKey(name); !key.empty())
        {
            if (dump.outputs.empty() || !dump.outputs.front().data)
                return;
            const auto &output = dump.outputs.front();
            auto values = extractFp32FromOutput(output);
            if (values.empty())
                return;

            // Replace the canonical local partial with the ordered collective's
            // complete value. Both names share one immutable payload; old readers
            // still own their earlier partial, and no additional device copy or
            // inference collective is introduced by semantic publication.
            storeSnapshot(key, std::move(values), output.rows, output.cols,
                          SnapshotPublication::CompleteValue);
            snapshots_[key + "_ALLREDUCED"] = snapshots_.at(key);
            return;
        }

        // Handle fused QKV stage — split into separate Q, K, V snapshots
        if (name.find("_qkv_proj") != std::string::npos)
        {
            size_t qkv_pos = name.find("_qkv_proj");
            std::string prefix = name.substr(0, qkv_pos);

            if (dump.outputs.size() >= 3)
            {
                storeOutput(prefix + "_Q_PROJECTION", dump.outputs[0]);
                storeOutput(prefix + "_K_PROJECTION", dump.outputs[1]);
                storeOutput(prefix + "_V_PROJECTION", dump.outputs[2]);
            }
            return;
        }

        /*
         * A K/V-only MTP catch-up graph deliberately omits query projection,
         * but the fused stage still owns two independently meaningful outputs.
         * Never collapse output K into an ambiguous `KV_PROJ` alias and drop V:
         * the canonical K/V names retain their column-parallel schema contract
         * and line up with the same PyTorch checkpoints as the full sidecar.
         */
        if (name.find("_kv_proj") != std::string::npos)
        {
            const size_t kv_pos = name.find("_kv_proj");
            const std::string prefix = name.substr(0, kv_pos);
            if (dump.outputs.size() >= 2)
            {
                storeOutput(prefix + "_K_PROJECTION", dump.outputs[0]);
                storeOutput(prefix + "_V_PROJECTION", dump.outputs[1]);
            }
            return;
        }

        // Handle fused Gate/Up stage — split into separate GATE and UP snapshots
        if (name.find("_gate_up") != std::string::npos)
        {
            size_t pos = name.find("_gate_up");
            std::string prefix = name.substr(0, pos);

            if (dump.outputs.size() >= 2)
            {
                storeOutput(prefix + "_FFN_GATE", dump.outputs[0]);
                storeOutput(prefix + "_FFN_UP", dump.outputs[1]);
            }
            return;
        }

        // Handle fused RoPE stage — captures Q_ROPE and K_ROPE
        if (name.find("_rope") != std::string::npos &&
            name.find("_q_rope") == std::string::npos &&
            name.find("_k_rope") == std::string::npos)
        {
            size_t pos = name.find("_rope");
            std::string prefix = name.substr(0, pos);

            if (dump.outputs.size() >= 2)
            {
                storeOutput(prefix + "_Q_ROPE", dump.outputs[0]);
                storeOutput(prefix + "_K_ROPE", dump.outputs[1]);
            }
            return;
        }

        // Handle GDN 4-way projection — split into QKV, Z, alpha, beta snapshots
        if (name.find("_gdn_proj") != std::string::npos)
        {
            size_t pos = name.find("_gdn_proj");
            std::string prefix = name.substr(0, pos);

            // outputs: [0]=output_qkv, [1]=output_z, [2]=output_a, [3]=output_b
            if (dump.outputs.size() >= 1 && dump.outputs[0].data)
                storeOutput(prefix + "_QKV_PROJECTION", dump.outputs[0]);
            if (dump.outputs.size() >= 2 && dump.outputs[1].data)
                storeOutput(prefix + "_GDN_Z_PROJECTION", dump.outputs[1]);
            if (dump.outputs.size() >= 3 && dump.outputs[2].data)
                storeOutput(prefix + "_GDN_ALPHA", dump.outputs[2]);
            if (dump.outputs.size() >= 4 && dump.outputs[3].data)
                storeOutput(prefix + "_GDN_BETA", dump.outputs[3]);
            return;
        }

        // Handle Qwen3.5 full-attention Q/gate split. The raw q_proj snapshot
        // remains Q_PROJECTION because it matches HuggingFace q_proj output;
        // this extra key exposes the sigmoid gate consumed before Wo.
        if (name.find("_q_gate_split") != std::string::npos)
        {
            size_t pos = name.find("_q_gate_split");
            std::string prefix = name.substr(0, pos);

            if (dump.outputs.size() >= 2 && dump.outputs[1].data)
                storeOutput(prefix + "_FA_GATE", dump.outputs[1]);
            return;
        }

        // Handle debug-only KV append cache snapshots. These outputs are
        // populated only when LLAMINAR_DEBUG_KV_CACHE_SNAPSHOT is enabled and
        // expose the post-append persistent cache rows that attention consumes.
        if (name.find("_kv_append") != std::string::npos)
        {
            size_t pos = name.find("_kv_append");
            std::string prefix = name.substr(0, pos);

            auto storeRowsForSmallAppendSource = [&](const std::string &base_key,
                                                     const StageDumpInfo::OutputBuffer &output)
            {
                if (!output.data || output.rows == 0 || output.cols == 0 || output.rows > 16)
                    return;
                if (std::string(output.dtype ? output.dtype : "") != "FP32")
                    return;

                const auto *fp32 = static_cast<const float *>(output.data);
                for (size_t row = 0; row < output.rows; ++row)
                {
                    auto row_output = output;
                    row_output.data = fp32 + row * output.cols;
                    row_output.rows = 1;
                    row_output.byte_size = output.cols * sizeof(float);
                    row_output.element_size = sizeof(float);
                    storeOutput(base_key + "_ROW" + std::to_string(row), row_output);
                }
            };

            for (const auto &output : dump.outputs)
            {
                const std::string output_name = output.name ? output.name : "";
                if (output_name == "cache_k" && output.data)
                    storeOutput(prefix + "_KV_CACHE_K", output);
                else if (output_name == "cache_v" && output.data)
                    storeOutput(prefix + "_KV_CACHE_V", output);
                else if (output_name == "source_k" && output.data)
                {
                    storeOutput(prefix + "_KV_APPEND_SOURCE_K", output);
                    storeRowsForSmallAppendSource(prefix + "_KV_APPEND_SOURCE_K", output);
                }
                else if (output_name == "source_v" && output.data)
                {
                    storeOutput(prefix + "_KV_APPEND_SOURCE_V", output);
                    storeRowsForSmallAppendSource(prefix + "_KV_APPEND_SOURCE_V", output);
                }
            }
            return;
        }

        // Handle Qwen3.5 full-attention output gate. This is the gated context
        // immediately before Wo, matching HuggingFace o_proj's pre-hook input.
        if (name.find("_attn_output_gate") != std::string::npos)
        {
            size_t pos = name.find("_attn_output_gate");
            std::string prefix = name.substr(0, pos);

            if (!dump.outputs.empty() && dump.outputs[0].data)
                storeOutput(prefix + "_ATTENTION_CONTEXT_GATED", dump.outputs[0]);
            return;
        }

        // Handle attention stage debug snapshots. The normal output is the
        // attention context; optional named outputs expose effective K/V after
        // cache read/conversion, immediately before the attention kernel.
        if (name.find("_attention") != std::string::npos)
        {
            size_t pos = name.find("_attention");
            std::string prefix = name.substr(0, pos);

            auto storeRowsForSmallEffectiveKV = [&](const std::string &base_key,
                                                    const StageDumpInfo::OutputBuffer &output)
            {
                if (!output.data || output.rows == 0 || output.cols == 0 || output.rows > 16)
                    return;
                if (std::string(output.dtype ? output.dtype : "") != "FP32")
                    return;

                const auto *fp32 = static_cast<const float *>(output.data);
                for (size_t row = 0; row < output.rows; ++row)
                {
                    auto row_output = output;
                    row_output.data = fp32 + row * output.cols;
                    row_output.rows = 1;
                    row_output.byte_size = output.cols * sizeof(float);
                    row_output.element_size = sizeof(float);
                    storeOutput(base_key + "_ROW" + std::to_string(row), row_output);
                }
            };

            for (const auto &output : dump.outputs)
            {
                const std::string output_name = output.name ? output.name : "";
                if (output_name == "output" && output.data)
                    storeOutput(prefix + "_ATTENTION_CONTEXT", output);
                else if (output_name == "effective_k" && output.data)
                {
                    storeOutput(prefix + "_ATTENTION_EFFECTIVE_K", output);
                    storeRowsForSmallEffectiveKV(prefix + "_ATTENTION_EFFECTIVE_K", output);
                }
                else if (output_name == "effective_v" && output.data)
                {
                    storeOutput(prefix + "_ATTENTION_EFFECTIVE_V", output);
                    storeRowsForSmallEffectiveKV(prefix + "_ATTENTION_EFFECTIVE_V", output);
                }
                else if (output_name.starts_with("device_kv_count_request_") &&
                         output.data)
                {
                    storeOutput(
                        prefix + "_ATTENTION_DEVICE_KV_COUNT_REQUEST_" +
                            output_name.substr(
                                std::string("device_kv_count_request_").size()),
                        output);
                }
                else if (output_name.starts_with("device_kv_head_request_") &&
                         output.data)
                {
                    storeOutput(
                        prefix + "_ATTENTION_DEVICE_KV_HEAD_REQUEST_" +
                            output_name.substr(
                                std::string("device_kv_head_request_").size()),
                        output);
                }
            }
            return;
        }

        // The completed gather owns the full vocabulary, including when the
        // scoped-capture wrapper retains this publication for an older chunk.
        if (name == "lm_head_allgather")
        {
            if (!dump.outputs.empty() && dump.outputs[0].data)
            {
                const auto &out = dump.outputs[0];
                auto data = extractFp32FromOutput(out);
                LOG_DEBUG("[Snapshot] lm_head_allgather handler: storing as LM_HEAD (overwriting partial), count=" << data.size());
                if (!data.empty())
                    storeSnapshot("LM_HEAD", std::move(data), out.rows, out.cols,
                                  SnapshotPublication::CompleteValue);
            }
            return;
        }

        // Each named output survives singleton descriptor filtering. Retain
        // the legacy norm-residual key and canonical alias as one immutable
        // publication, including explicit row ownership when present.
        if (normSnapshotProducer(name))
        {
            for (const auto &output : dump.outputs)
            {
                const auto keys = normSnapshotOutputKeys(name, output.name ? output.name : "");
                if (keys.empty() || !output.data || !output.rows || !output.cols) continue;
                storeOutput(keys.front(), output);
                const auto stored = snapshots_.find(keys.front());
                if (stored == snapshots_.end()) continue;
                const auto payload = stored->second;
                for (size_t index = 1; index < keys.size(); ++index)
                    snapshots_[keys[index]] = payload;
            }
            return;
        }

        /*
         * The predictor's first RMSNorm publishes its exact read-only input as
         * a typed diagnostic view.  That stage executes inside the sidecar's
         * snapshot context, unlike the earlier mailbox publication that made
         * the row current.  Naming the view here therefore binds the terminal
         * hidden checkpoint to the precise transaction that consumed it while
         * preserving one device-owned value and one producer/consumer event
         * chain.
         */
        if (name.find("_norm_hidden") != std::string::npos)
        {
            bool published_terminal_hidden = false;
            bool published_norm = false;
            const std::string norm_key =
                convertStageNameToSnapshotKey(name);
            for (const auto &output : dump.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                if (output_name == "output" && output.data)
                {
                    storeOutput(norm_key, output);
                    published_norm = true;
                }
                else if (output_name == "mtp_terminal_hidden_input" &&
                         output.data)
                {
                    storeOutput(
                        "MTP_TERMINAL_HIDDEN_ROW_SELECT",
                        output);
                    published_terminal_hidden = true;
                }
            }
            if (published_terminal_hidden || published_norm)
                return;
        }

        // Handle fused MoE FFN stage — split into expert output + routing data
        if (name.find("_moe_ffn") != std::string::npos && dump.outputs.size() >= 4)
        {
            size_t pos = name.find("_moe_ffn");
            std::string prefix = name.substr(0, pos);

            // outputs[0] = expert output [seq_len, d_model]
            // outputs[1] = router logits [seq_len, num_experts]
            // outputs[2] = routing indices [seq_len, top_k] (int as float)
            // outputs[3] = routing weights [seq_len, top_k]
            storeOutput(prefix + "_MOE_EXPERT_OUTPUT", dump.outputs[0]);
            storeOutput(prefix + "_MOE_ROUTER_OUTPUT", dump.outputs[1]);
            storeOutput(prefix + "_MOE_ROUTING_INDICES", dump.outputs[2]);
            storeOutput(prefix + "_MOE_ROUTING_WEIGHTS", dump.outputs[3]);
            return;
        }

        /*
         * Canonical LocalTP publication owns three semantically distinct values
         * at one rooted finalizer. Route each named output explicitly so the
         * snapshot contract follows the graph's real producer rather than a
         * historical stage-name convention.
         */
        if (name.find("_moe_canonical_publication_finalize") !=
            std::string::npos)
        {
            const size_t pos =
                name.find("_moe_canonical_publication_finalize");
            const std::string prefix = name.substr(0, pos);
            for (const auto &output : dump.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                if (output_name == "routed_output" && output.data)
                    storeOutput(prefix + "_MOE_EXPERT_OUTPUT", output,
                                SnapshotPublication::CompleteValue);
                else if (output_name == "shared_output" && output.data)
                    storeOutput(prefix + "_MOE_SHARED_GATE_OUTPUT", output,
                                SnapshotPublication::CompleteValue);
                else if (output_name == "combined_output" && output.data)
                    storeOutput(prefix + "_MOE_COMBINED_OUTPUT", output,
                                SnapshotPublication::CompleteValue);
            }
            return;
        }

        /*
         * A routed-output finalizer consumes two projections of one pinned
         * epoch: overlay-wide expert placement and the invocation-local domain
         * schedule. Capture both only after grouped planning and every required
         * return are complete, before a later layer reuses route scratch. The
         * request ticket selects which durable placement bank applied even if
         * background publication has advanced the newest active bank.
         */
        if (const std::string prefix = pinnedRouteEvidencePrefix(name);
            !prefix.empty())
        {
            for (const auto &output : dump.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                const std::string key =
                    pinnedRouteEvidenceKey(prefix, output_name);
                if (!key.empty() && output.data)
                {
                    if ((output_name == "output" || output_name == "combined_output") && name.ends_with("_projection_assemble"))
                        storeOutput(key, output, SnapshotPublication::CompleteValue);
                    else if (name.ends_with("_projection_shared_columns") &&
                             (output_name == "routed_output" || output_name == "shared_output"))
                        storeOutput(key, output, SnapshotPublication::ColumnPartition);
                    else if (output_name == "canonical_route_contributions" &&
                             name.ends_with("_projection_import_down"))
                        storeOutput(key, output, SnapshotPublication::ColumnPartition);
                    else
                        storeOutput(key, output);
                }
            }
            return;
        }

        /*
         * The Qwen3.6 MoE combined shared-verifier path can fuse routed expert
         * and shared expert output inside MoEExpertComputeStage.  The stage name
         * is still `_moe_expert_ffn`, so route by output name before the generic
         * suffix map labels it as routed-only expert output.
         */
        if (name.find("_moe_expert_ffn") != std::string::npos)
        {
            size_t pos = name.find("_moe_expert_ffn");
            std::string prefix = name.substr(0, pos);
            bool handled_named_output = false;
            for (const auto &output : dump.outputs)
            {
                const std::string output_name = output.name ? output.name : "";
                if (output_name == "combined_output" && output.data)
                {
                    storeOutput(prefix + "_MOE_COMBINED_OUTPUT", output);
                    handled_named_output = true;
                }
                else if ((output_name == "canonical_route_contributions" ||
                          output_name == "local_canonical_route_contributions") && output.data)
                {
                    storeOutput(
                        prefix + (output_name == "local_canonical_route_contributions"
                            ? "_MOE_LOCAL_ROUTE_CONTRIBUTIONS" : "_MOE_ROUTE_CONTRIBUTIONS"),
                        output);
                    handled_named_output = true;
                }
                else if (output_name == "output" && output.data)
                {
                    storeOutput(prefix + "_MOE_EXPERT_OUTPUT", output);
                    handled_named_output = true;
                }
            }
            if (handled_named_output)
                return;
        }

        // Handle shared-expert gate. In the ordinary path the stage has one
        // output, the gated shared contribution. In the fused gate-add path it
        // publishes the unchanged complete routed input, that gated
        // contribution, and the final routed+shared combined row. Route by
        // output name so both paths keep the same semantic snapshot keys.
        if (name.find("_shared_expert_gate") != std::string::npos)
        {
            size_t pos = name.find("_shared_expert_gate");
            std::string prefix = name.substr(0, pos);

            for (const auto &output : dump.outputs)
            {
                const std::string output_name = output.name ? output.name : "";
                if (output_name == "shared_output" && output.data)
                    storeOutput(prefix + "_MOE_SHARED_GATE_OUTPUT", output);
                else if (output_name == "routed_output" && output.data)
                    // The fused gate consumes the complete routed row. Other
                    // participants may still retain earlier expert partials;
                    // those must not be added to this final publication.
                    storeOutput(prefix + "_MOE_EXPERT_OUTPUT", output,
                                SnapshotPublication::CompleteValue);
                else if (output_name == "combined_output" && output.data)
                    storeOutput(prefix + "_MOE_COMBINED_OUTPUT", output);
            }
            return;
        }

        // Routing producers and selected-route publishers expose named outputs.
        // Use the same descriptor authority as filtering: an unknown output must
        // neither capture an unrelated value nor infer semantics from position.
        if (name.find("_moe_routing") != std::string::npos)
        {
            for (const auto &output : dump.outputs)
            {
                const auto key = routingSnapshotOutputKey(
                    name, output.name ? output.name : "");
                if (!key.empty() && output.data)
                    storeOutput(key, output);
            }
            return;
        }

        // A canonical ticket publishes unweighted route slots [M*top_k,H].
        // Only the later ordered reducer owns the mathematical [M,H] expert
        // output. Keep the route bank available under its exact target key.
        if (const auto key = overlayTicketRouteSnapshotKey(name); !key.empty())
        {
            bool canonical = false;
            for (const auto &output : dump.outputs)
                if (output.name && std::string_view(output.name) == "canonical_route_contributions")
                {
                    canonical = true;
                    if (output.data) storeOutput(key, output);
                }
            if (canonical) return;
        }

        /*
         * Preserve the real per-target accumulator before the generic mapping
         * below overwrites `layerN_MOE_EXPERT_OUTPUT` with the final target's
         * result.  This creates diagnostic-only snapshots; it neither changes
         * the ticket protocol nor adds a producer-side copy.
         */
        if (const std::string cumulative_key =
                overlayTicketCumulativeSnapshotKey(name);
            !cumulative_key.empty() && !dump.outputs.empty() &&
            dump.outputs.front().data)
        {
            storeOutput(cumulative_key, dump.outputs.front());
        }

        // Standard single-output stages
        LOG_DEBUG("[Snapshot] Standard path: stage=" << name
                                                     << " outputs.size=" << dump.outputs.size()
                                                     << " out[0].data=" << (dump.outputs.empty() ? nullptr : dump.outputs[0].data));
        if (!dump.outputs.empty() && dump.outputs[0].data)
        {
            const auto &out = dump.outputs[0];
            storeOutput(convertStageNameToSnapshotKey(name), out);
        }
    }

    /**
     * @brief Join context-qualified live rows into the prompt-wide parity view.
     *
     * The graph executor has already waited on each producing stream before
     * this diagnostic boundary. We therefore only copy host-visible FP32
     * values here. The bare semantic key remains the public parity API, while
     * each qualified key stays available for a CSV/artifact consumer that must
     * inspect the exact chunk where a numerical divergence began.
     */
    SnapshotChunkSequenceAggregation
    SnapshotCapture::aggregateSequentialChunkSnapshots(
        const std::vector<SnapshotChunkSequencePart> &chunks)
    {
        SnapshotChunkSequenceAggregation result;
        if (chunks.empty())
        {
            result.error = "cannot aggregate an empty prefill chunk sequence";
            return result;
        }

        struct SequencePieces
        {
            std::vector<StoredSnapshotHandle> snapshots;
            std::vector<bool> present;
        };

        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> prefixes;
        prefixes.reserve(chunks.size());
        for (size_t index = 0; index < chunks.size(); ++index)
        {
            const auto &chunk = chunks[index];
            if (chunk.context.empty() || chunk.logical_rows == 0)
            {
                result.error = "prefill chunk snapshot context is incomplete";
                return result;
            }

            const std::string prefix = snapshotContextPrefix(chunk.context) + "_";
            if (std::find(prefixes.begin(), prefixes.end(), prefix) != prefixes.end())
            {
                result.error = "prefill chunk snapshot contexts are not unique";
                return result;
            }
            prefixes.push_back(prefix);
        }

        std::unordered_map<std::string, SequencePieces> sequences;
        for (const auto &[key, snapshot] : snapshots_)
        {
            for (size_t chunk_index = 0;
                 chunk_index < prefixes.size();
                 ++chunk_index)
            {
                const std::string &prefix = prefixes[chunk_index];
                if (key.compare(0, prefix.size(), prefix) != 0)
                    continue;

                const std::string semantic_key = key.substr(prefix.size());
                if (semantic_key.empty())
                {
                    result.error = "prefill chunk snapshot has an empty semantic key";
                    return result;
                }

                auto [it, inserted] = sequences.try_emplace(semantic_key);
                if (inserted)
                {
                    it->second.snapshots.resize(chunks.size());
                    it->second.present.assign(chunks.size(), false);
                }
                if (it->second.present[chunk_index])
                {
                    result.error = "duplicate prefill chunk snapshot for '" +
                                   semantic_key + "'";
                    return result;
                }

                /*
                 * Keep a shared immutable publication while we insert final
                 * bare aggregates below.  That insertion can rehash the map,
                 * but it cannot invalidate this handle or its FP32 vector.
                 */
                it->second.snapshots[chunk_index] = snapshot;
                it->second.present[chunk_index] = true;
                break;
            }
        }

        for (const auto &[semantic_key, pieces] : sequences)
        {
            if (!pieces.present.front())
            {
                result.error = "prefill chunk sequence for '" + semantic_key +
                               "' has no first chunk";
                return result;
            }

            const StoredSnapshot &first = *pieces.snapshots.front();
            const PrefillSnapshotSequenceLayout layout =
                prefillSnapshotSequenceLayout(
                    semantic_key,
                    first,
                    chunks.front().logical_rows);
            if (layout == PrefillSnapshotSequenceLayout::Terminal)
            {
                /*
                 * Last-token logits and other terminal-state values are
                 * legitimately narrower than an input chunk. Publish the
                 * latest context-qualified observation under the bare key.
                 * DeviceGraphOrchestrator normally captures an unscoped copy
                 * too, but making the aggregation self-contained keeps an
                 * artifact consumer from depending on callback ordering.
                 */
                size_t latest_chunk = pieces.present.size();
                while (latest_chunk > 0 && !pieces.present[latest_chunk - 1])
                    --latest_chunk;
                if (latest_chunk == 0)
                {
                    result.error = "terminal prefill snapshot for '" +
                                   semantic_key + "' has no captured chunk";
                    return result;
                }
                snapshots_[semantic_key] = pieces.snapshots[latest_chunk - 1];
                ++result.terminal_or_nonsequence_keys;
                continue;
            }

            size_t rows_per_logical_row = 1;
            if (layout == PrefillSnapshotSequenceLayout::PackedRouteRows)
            {
                const std::string companion_key =
                    routingIndexCompanionKey(semantic_key);
                const auto companion = sequences.find(companion_key);
                if (companion == sequences.end() ||
                    !companion->second.present.front() ||
                    !companion->second.snapshots.front() ||
                    companion->second.snapshots.front()->cols == 0)
                {
                    result.error =
                        "packed prefill snapshot '" + semantic_key +
                        "' has no routing-index companion geometry";
                    return result;
                }
                rows_per_logical_row =
                    companion->second.snapshots.front()->cols;
            }

            if (first.cols == 0 ||
                first.rows > std::numeric_limits<size_t>::max() / first.cols ||
                first.data.size() != first.rows * first.cols)
            {
                result.error = "prefill chunk sequence for '" + semantic_key +
                               "' has an invalid first-chunk shape";
                return result;
            }

            size_t total_rows = 0;
            SnapshotValues joined = first.data.isInteger()
                ? SnapshotValues(std::vector<std::int64_t>{}) : SnapshotValues{};
            SnapshotOwnedRows joined_ownership;
            for (size_t chunk_index = 0;
                 chunk_index < chunks.size();
                 ++chunk_index)
            {
                if (!pieces.present[chunk_index])
                {
                    result.error = "prefill chunk sequence for '" + semantic_key +
                                   "' is missing chunk " +
                                   std::to_string(chunk_index);
                    return result;
                }

                const StoredSnapshot &piece = *pieces.snapshots[chunk_index];
                const size_t logical_rows = chunks[chunk_index].logical_rows;
                if (logical_rows >
                    std::numeric_limits<size_t>::max() /
                        rows_per_logical_row)
                {
                    result.error = "prefill chunk sequence for '" +
                                   semantic_key +
                                   "' overflows its live-row geometry";
                    return result;
                }
                const size_t live_rows =
                    logical_rows * rows_per_logical_row;
                const bool row_geometry_valid =
                    layout == PrefillSnapshotSequenceLayout::LogicalRows
                        ? piece.rows == live_rows
                        : piece.rows >= live_rows &&
                              piece.rows % rows_per_logical_row == 0;
                if (!row_geometry_valid ||
                    piece.publication != first.publication ||
                    piece.data.isInteger() != first.data.isInteger() ||
                    piece.cols != first.cols ||
                    piece.rows > std::numeric_limits<size_t>::max() / piece.cols ||
                    piece.data.size() != piece.rows * piece.cols ||
                    total_rows > std::numeric_limits<size_t>::max() - live_rows)
                {
                    result.error = "prefill chunk sequence for '" + semantic_key +
                                   "' has inconsistent chunk " +
                                   std::to_string(chunk_index) +
                                   " (expected rows=" +
                                   std::to_string(live_rows) +
                                   ", cols=" + std::to_string(first.cols) +
                                   "; got rows=" + std::to_string(piece.rows) +
                                   ", cols=" + std::to_string(piece.cols) +
                                   ", elements=" + std::to_string(piece.data.size()) +
                                   ")";
                    return result;
                }
                if (piece.publication == SnapshotPublication::RowPartition)
                {
                    validateSnapshotOwnedRows(piece.row_ownership, live_rows);
                    for (const auto &range : piece.row_ownership.intervals)
                        joined_ownership.intervals.push_back({total_rows + range.begin, range.count});
                }
                total_rows += live_rows;

                if (live_rows >
                    std::numeric_limits<size_t>::max() / piece.cols)
                {
                    result.error = "prefill chunk sequence for '" +
                                   semantic_key +
                                   "' overflows its live element count";
                    return result;
                }
                const size_t live_elements = live_rows * piece.cols;
                if (joined.size() > std::numeric_limits<size_t>::max() -
                                        live_elements)
                {
                    result.error = "prefill chunk sequence for '" + semantic_key +
                                   "' overflows diagnostic storage";
                    return result;
                }
                /*
                 * Packed graph tensors retain a fixed-bucket suffix. Routes
                 * are row-major, so the first `logical_rows * top_k` rows are
                 * the only production contributions belonging to this chunk.
                 */
                joined.append(piece.data, live_elements);
            }

            storeSnapshot(
                semantic_key,
                std::move(joined),
                total_rows,
                first.cols,
                first.publication,
                std::move(joined_ownership));
            ++result.aggregated_sequence_keys;
        }

        result.ok = true;
        return result;
    }

    // =========================================================================
    // FP32 extraction from various tensor formats
    // =========================================================================

    std::vector<float> SnapshotCapture::extractFp32FromOutput(const StageDumpInfo::OutputBuffer &out)
    {
        if (!out.data)
            return {};

        size_t count = out.rows * out.cols;
        if (count == 0)
            return {};

        std::vector<float> data(count);
        std::string dtype_str = out.dtype ? out.dtype : "FP32";

        LOG_TRACE("[extractFp32FromOutput] name=" << (out.name ? out.name : "?")
                                                  << " dtype=" << dtype_str
                                                  << " rows=" << out.rows << " cols=" << out.cols);

        // FP32: direct copy
        if (dtype_str == "FP32")
        {
            std::memcpy(data.data(), out.data, count * sizeof(float));
            return data;
        }

        if (dtype_str == "INT32")
        {
            const auto *int_data = static_cast<const int32_t *>(out.data);
            for (size_t i = 0; i < count; ++i)
                data[i] = static_cast<float>(int_data[i]);
            return data;
        }

        // Q8_1: dequantize blocks
        if (dtype_str == "Q8_1")
        {
            const Q8_1Block *blocks = static_cast<const Q8_1Block *>(out.data);
            constexpr int BLOCK_SIZE = 32;
            size_t num_blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;

            for (size_t b = 0; b < num_blocks; ++b)
            {
                const Q8_1Block &block = blocks[b];
                float scale = fp16_to_fp32(block.d);
                for (int i = 0; i < BLOCK_SIZE && b * BLOCK_SIZE + i < count; ++i)
                {
                    data[b * BLOCK_SIZE + i] = static_cast<float>(block.qs[i]) * scale;
                }
            }
            return data;
        }

        // Q16_1 variants: dequantize blocks (block sizes 32, 64, 128)
        if (dtype_str.find("Q16_1") == 0)
        {
            int block_size = 32;
            if (dtype_str.find("_64") != std::string::npos)
                block_size = 64;
            else if (dtype_str.find("_128") != std::string::npos)
                block_size = 128;

            const Q16_1Block *blocks = static_cast<const Q16_1Block *>(out.data);
            size_t num_blocks = (count + block_size - 1) / block_size;

            for (size_t b = 0; b < num_blocks; ++b)
            {
                const Q16_1Block &block = blocks[b];
                float scale = fp16_to_fp32(block.d);
                for (int i = 0; i < block_size && b * block_size + i < count; ++i)
                {
                    data[b * block_size + i] = static_cast<float>(block.qs[i]) * scale;
                }
            }
            return data;
        }

        // BF16 or FP16: convert to FP32
        if (dtype_str == "BF16" || dtype_str == "FP16")
        {
            const uint16_t *half_data = static_cast<const uint16_t *>(out.data);
            for (size_t i = 0; i < count; ++i)
            {
                if (dtype_str == "BF16")
                    data[i] = simd::bf16_to_fp32(half_data[i]);
                else
                    data[i] = simd::fp16_to_fp32(half_data[i]);
            }
            return data;
        }

        throw std::invalid_argument("snapshot dtype requires a supported typed extractor: " + dtype_str);
    }

    // =========================================================================
    // Stage name → snapshot key conversion
    // =========================================================================

    std::string SnapshotCapture::convertStageNameToSnapshotKey(const std::string &stage_name)
    {
        // HC ownership is exact and output-specific in the shared selector.
        // In particular a write_projection is never a completed residual write.
        if(auto keys=hyperconnectionSnapshotOutputKeys(stage_name,{}))return keys->front();
        if (stage_name.find("_moe_expert_ffn_tier") != std::string::npos)
        {
            std::string result = stage_name;
            for (char &c : result)
                c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            return result;
        }

        if (stage_name.find("_moe_sparse_return_reduce") != std::string::npos &&
            stage_name.find("_allreduce") != std::string::npos)
        {
            const size_t pos = stage_name.find("_moe_sparse_return_reduce");
            return stage_name.substr(0, pos) + "_MOE_EXPERT_OUTPUT_ALLREDUCED";
        }

        /*
         * The MTP graph builder names its embedding collective with the
         * implementation-facing lower-case prefix `mtp<depth>`, whereas all
         * other depth-qualified diagnostic keys use the canonical upper-case
         * `MTP<depth>` grammar.  Normalize this one boundary before the generic
         * suffix table runs.  Leaving the prefix lower-case makes
         * extractStageType() correctly reject it as an operational key, so the
         * post-allreduce embedding silently becomes UNKNOWN during LocalTP
         * snapshot combination.
         */
        constexpr std::string_view kEmbeddingAllreduce =
            "_embedding_allreduce";
        if (stage_name.ends_with(kEmbeddingAllreduce))
        {
            std::string prefix = stage_name.substr(
                0, stage_name.size() - kEmbeddingAllreduce.size());
            if (prefix.starts_with("mtp") && prefix.size() > 3)
            {
                const bool numeric_depth = std::all_of(
                    prefix.begin() + 3,
                    prefix.end(),
                    [](unsigned char character)
                    {
                        return std::isdigit(character) != 0;
                    });
                if (numeric_depth)
                    prefix.replace(0, 3, "MTP");
            }
            return prefix + "_EMBEDDING_ALLREDUCED";
        }

        // Ordered vector: longest/most-specific suffixes FIRST to ensure correct
        // prefix extraction. E.g. "_gdn_wo_allreduce" must match before "_wo_allreduce"
        // so the prefix is "layerN" (not "layerN_gdn").
        //
        // Collective stages intentionally publish diagnostic *_ALLREDUCED keys.
        // Canonical row-parallel keys such as ATTENTION_OUTPUT and FFN_DOWN are
        // produced by the per-device partial projection stages and combined by
        // TPSnapshot. This prevents graph-captured collective diagnostics from
        // overwriting the semantic stage snapshot used by parity tests.
        static const std::vector<std::pair<std::string, std::string>> suffix_map = {
            // Flash Next semantic values precede generic projection/norm suffixes.
            {"_ple_hash", "_PLE_HASH_INDICES"},
            {"_ple_gather", "_PLE_GATHER"},
            {"_ple_gate", "_PLE_GATE"},
            {"_ple_convolution", "_PLE_CONVOLUTION"},
            // MTP-prefixed embedding collectives retain the same canonical
            // post-reduction name as the unprefixed model graph.
            {"_embedding_allreduce", "_EMBEDDING_ALLREDUCED"},
            // GDN (Gated Delta Net) linear attention stages — longest suffixes first
            {"_gdn_wo_allreduce", "_ATTENTION_OUTPUT_ALLREDUCED"},
            {"_gdn_out_proj", "_ATTENTION_OUTPUT"},
            {"_gdn_proj", "_QKV_PROJECTION"},
            {"_short_conv", "_GDN_CONV1D_OUTPUT"},
            {"_gdn_recurrence", "_GDN_DELTA_RULE_OUTPUT"},
            {"_gated_norm", "_GDN_NORM_GATE_OUTPUT"},
            // Standard attention stages
            {"_attn_norm", "_ATTENTION_NORM"},
            {"_attn_residual", "_ATTENTION_RESIDUAL"},
            {"_attn_allreduce", "_ATTENTION_OUTPUT_ALLREDUCED"},
            {"_wo_allreduce", "_ATTENTION_OUTPUT_ALLREDUCED"},
            {"_wo_proj", "_ATTENTION_OUTPUT"},
            {"_q_norm", "_Q_NORM"},
            {"_k_norm", "_K_NORM"},
            {"_q_gate_split", "_FA_GATE"},
            {"_q_proj", "_Q_PROJECTION"},
            {"_k_proj", "_K_PROJECTION"},
            {"_v_proj", "_V_PROJECTION"},
            {"_q_rope", "_Q_ROPE"},
            {"_k_rope", "_K_ROPE"},
            {"_attn_output_gate", "_ATTENTION_CONTEXT_GATED"},
            {"_attention", "_ATTENTION_CONTEXT"},
            // FFN stages
            {"_down_allreduce", "_FFN_DOWN_ALLREDUCED"},
            {"_ffn_norm", "_FFN_NORM"},
            {"_ffn_gate", "_FFN_GATE"},
            {"_ffn_up", "_FFN_UP"},
            {"_swiglu", "_FFN_SWIGLU"},
            {"_down_proj", "_FFN_DOWN"},
            {"_ffn_residual", "_FFN_RESIDUAL"},
            // MoE stages
            {"_moe_expert_overlay_fast_allreduce", "_MOE_EXPERT_OUTPUT_ALLREDUCED"},
            {"_moe_overlay_continuation_broadcast", "_MOE_EXPERT_OUTPUT_ALLREDUCED"},
            {"_moe_canonical_publication_finalize", "_MOE_COMBINED_OUTPUT"},
            /*
             * A graph-native ExpertOverlay return is accumulated by CPU/MPI
             * sparse boundaries and copied back to the continuation GPU by a
             * ticket-consume stage.  The final consume in layer order holds
             * the complete routed-expert sum, before shared-expert addition.
             * Mapping it explicitly keeps heterogeneous parity evidence at
             * the same semantic checkpoint as the ordinary MoE expert stage.
             */
            {"_moe_overlay_ticket_consume", "_MOE_EXPERT_OUTPUT"},
            /*
             * A heterogeneous ExpertOverlay continuation root receives the
             * sum of LocalTP shared-expert partials through a rooted
             * collective.  That publication is not another local
             * shared-expert projection: it exists on the root only and the
             * collective stage describes its flat transfer span as
             * `[1,count]`.  Give it a distinct diagnostic identity before the
             * generic `_shared_expert` suffix can mistake it for the
             * row-parallel `[tokens,hidden]` producer and overwrite the root
             * participant's canonical checkpoint.
             */
            {"_shared_expert_reduce_to_overlay_root", "_MOE_SHARED_EXPERT_OUTPUT_REDUCED_TO_OVERLAY_ROOT"},
            {"_shared_expert_allreduce", "_MOE_SHARED_EXPERT_OUTPUT_ALLREDUCED"},
            {"_moe_sparse_return_reduce", "_MOE_EXPERT_OUTPUT"},
            {"_shared_expert_gate", "_MOE_SHARED_GATE_OUTPUT"},
            {"_shared_expert", "_MOE_SHARED_EXPERT_OUTPUT"},
            {"_moe_routed_expert_partial_reduce", "_MOE_EXPERT_OUTPUT"},
            {"_moe_expert_allreduce", "_MOE_EXPERT_OUTPUT_ALLREDUCED"},
            {"_moe_expert_ffn", "_MOE_EXPERT_OUTPUT"},
            {"_moe_combine", "_MOE_COMBINED_OUTPUT"},
            {"_moe_ffn", "_MOE_EXPERT_OUTPUT"},
            {"_moe_add", "_MOE_COMBINED_OUTPUT"},
        };

        // Global stages
        if (stage_name == "embedding")
            return "EMBEDDING";
        if (stage_name == "embedding_allreduce")
            return "EMBEDDING_ALLREDUCED";
        if (stage_name == "final_norm")
            return "FINAL_NORM";
        if (stage_name == "lm_head")
            return "LM_HEAD";

        // Layer-specific stages: extract layer prefix and convert suffix.
        // Uses ordered iteration so longer/more-specific suffixes match first.
        for (const auto &[suffix, replacement] : suffix_map)
        {
            size_t pos = stage_name.find(suffix);
            if (pos != std::string::npos)
            {
                std::string prefix = stage_name.substr(0, pos);
                return prefix + replacement;
            }
        }

        // Fallback: return original name (uppercase)
        std::string result = stage_name;
        for (char &c : result)
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return result;
    }

    std::vector<std::string> SnapshotCapture::possibleKeysForStageName(const std::string &stage_name)
    {
        if (const auto separator = stage_name.find("::"); separator != std::string::npos)
            return qualifySnapshotKeys(stage_name.substr(0, separator),
                possibleKeysForStageName(stage_name.substr(separator + 2)));
        if (stage_name.find("_moe_overlay_canonical_ticket_consume_") != std::string::npos)
            return {overlayTicketRouteSnapshotKey(stage_name)};
        if (auto keys = flashNextSnapshotOutputKeys(stage_name, {})) return *keys;
        if (const auto key = finalizedEmbeddingSnapshotKey(stage_name); !key.empty())
            return {key, key + "_ALLREDUCED"};

        auto prefixBefore = [&](const std::string &needle) -> std::string
        {
            const size_t pos = stage_name.find(needle);
            return pos == std::string::npos ? stage_name : stage_name.substr(0, pos);
        };

        if (stage_name.find("_qkv_proj") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_qkv_proj");
            return {prefix + "_Q_PROJECTION", prefix + "_K_PROJECTION", prefix + "_V_PROJECTION"};
        }
        if (stage_name.find("_kv_proj") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_kv_proj");
            return {prefix + "_K_PROJECTION", prefix + "_V_PROJECTION"};
        }
        if (stage_name.find("_gate_up") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_gate_up");
            return {prefix + "_FFN_GATE", prefix + "_FFN_UP"};
        }
        if (stage_name.find("_rope") != std::string::npos &&
            stage_name.find("_q_rope") == std::string::npos &&
            stage_name.find("_k_rope") == std::string::npos)
        {
            const std::string prefix = prefixBefore("_rope");
            return {prefix + "_Q_ROPE", prefix + "_K_ROPE"};
        }
        if (stage_name.find("_gdn_proj") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_gdn_proj");
            return {prefix + "_QKV_PROJECTION",
                    prefix + "_GDN_Z_PROJECTION",
                    prefix + "_GDN_ALPHA",
                    prefix + "_GDN_BETA"};
        }
        if (stage_name.find("_q_gate_split") != std::string::npos)
        {
            return {prefixBefore("_q_gate_split") + "_FA_GATE"};
        }
        if (stage_name.find("_kv_append") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_kv_append");
            return {prefix + "_KV_CACHE_K",
                    prefix + "_KV_CACHE_V",
                    prefix + "_KV_APPEND_SOURCE_K",
                    prefix + "_KV_APPEND_SOURCE_V"};
        }
        if (stage_name.find("_attn_output_gate") != std::string::npos)
        {
            return {prefixBefore("_attn_output_gate") + "_ATTENTION_CONTEXT_GATED"};
        }
        if (stage_name.find("_gdn_wo_allreduce") != std::string::npos)
        {
            /*
             * Filtered captures are used by the grouped-verifier parity suite to
             * keep long-context diagnostics small.  Collective nodes publish
             * their own post-reduction keys, so the filter must advertise those
             * keys explicitly; otherwise the allreduce stage is skipped and the
             * CSV jumps from a local row-parallel partial to the next replicated
             * consumer.
             */
            return {prefixBefore("_gdn_wo_allreduce") + "_ATTENTION_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_wo_allreduce") != std::string::npos)
        {
            return {prefixBefore("_wo_allreduce") + "_ATTENTION_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_attn_allreduce") != std::string::npos)
        {
            return {prefixBefore("_attn_allreduce") + "_ATTENTION_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_down_allreduce") != std::string::npos)
        {
            return {prefixBefore("_down_allreduce") + "_FFN_DOWN_ALLREDUCED"};
        }
        if (stage_name.find("_shared_expert_allreduce") != std::string::npos)
        {
            return {prefixBefore("_shared_expert_allreduce") + "_MOE_SHARED_EXPERT_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_shared_expert_reduce_to_overlay_root") !=
            std::string::npos)
        {
            return {
                prefixBefore("_shared_expert_reduce_to_overlay_root") +
                "_MOE_SHARED_EXPERT_OUTPUT_REDUCED_TO_OVERLAY_ROOT"};
        }
        if (stage_name.find("_moe_overlay_continuation_broadcast") !=
            std::string::npos)
        {
            return {
                prefixBefore("_moe_overlay_continuation_broadcast") +
                "_MOE_EXPERT_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_moe_expert_overlay_fast_allreduce") != std::string::npos)
        {
            return {prefixBefore("_moe_expert_overlay_fast_allreduce") + "_MOE_EXPERT_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_moe_expert_allreduce") != std::string::npos)
        {
            return {prefixBefore("_moe_expert_allreduce") + "_MOE_EXPERT_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_moe_sparse_return_reduce") != std::string::npos &&
            stage_name.find("_allreduce") != std::string::npos)
        {
            const size_t pos = stage_name.find("_moe_sparse_return_reduce");
            return {stage_name.substr(0, pos) + "_MOE_EXPERT_OUTPUT_ALLREDUCED"};
        }
        if (stage_name.find("_attention") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_attention");
            return {prefix + "_ATTENTION_CONTEXT",
                    prefix + "_ATTENTION_EFFECTIVE_K",
                    prefix + "_ATTENTION_EFFECTIVE_V"};
        }
        if (stage_name == "lm_head_allgather")
        {
            return {"LM_HEAD"};
        }
        if (normSnapshotProducer(stage_name))
        {
            auto keys = normSnapshotOutputKeys(stage_name, "norm_output");
            const auto residual = normSnapshotOutputKeys(stage_name, "residual_out");
            keys.insert(keys.end(), residual.begin(), residual.end());
            // The concrete descriptor decides whether this is a branch read;
            // stage-name admission must also allow its additional checkpoint.
            const auto branch = normSnapshotOutputKeys(stage_name, "branch_read");
            for (const auto &key : branch)
                if (std::find(keys.begin(), keys.end(), key) == keys.end()) keys.push_back(key);
            return keys;
        }
        if (stage_name.find("_moe_ffn") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_moe_ffn");
            return {prefix + "_MOE_EXPERT_OUTPUT",
                    prefix + "_MOE_ROUTER_OUTPUT",
                    prefix + "_MOE_ROUTING_INDICES",
                    prefix + "_MOE_ROUTING_WEIGHTS"};
        }
        if (stage_name.find("_moe_expert_ffn") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_moe_expert_ffn");
            return {prefix + "_MOE_EXPERT_OUTPUT",
                    prefix + "_MOE_COMBINED_OUTPUT", prefix + "_MOE_ROUTE_CONTRIBUTIONS",
                    prefix + "_MOE_LOCAL_ROUTE_CONTRIBUTIONS"};
        }
        if (stage_name.find("_moe_canonical_publication_finalize") !=
            std::string::npos)
        {
            const std::string prefix =
                prefixBefore("_moe_canonical_publication_finalize");
            return {prefix + "_MOE_EXPERT_OUTPUT",
                    prefix + "_MOE_SHARED_GATE_OUTPUT",
                    prefix + "_MOE_COMBINED_OUTPUT"};
        }
        if (const std::string prefix =
                pinnedRouteEvidencePrefix(stage_name);
            !prefix.empty())
        {
            if (stage_name.ends_with("_projection_import_down"))
                return {prefix + "_MOE_ROUTE_CONTRIBUTIONS"};
            std::vector<std::string> keys{
                prefix + "_MOE_DOMAIN_ROUTE_PARTICIPANT_IDS",
                prefix + "_MOE_RUNTIME_ROUTE_WEIGHTS",
                prefix + "_MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK0",
                prefix + "_MOE_OVERLAY_ROUTE_BANK0_EPOCH",
                prefix + "_MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK1",
                prefix + "_MOE_OVERLAY_ROUTE_BANK1_EPOCH",
                prefix + "_MOE_OVERLAY_ROUTE_SELECTED_BANK"};
            keys.insert(keys.begin(), prefix + "_MOE_EXPERT_OUTPUT");
            return keys;
        }
        if (stage_name.find("_shared_expert_gate") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_shared_expert_gate");
            return {prefix + "_MOE_SHARED_GATE_OUTPUT",
                    prefix + "_MOE_COMBINED_OUTPUT"};
        }
        if (const std::string cumulative_key =
                overlayTicketCumulativeSnapshotKey(stage_name);
            !cumulative_key.empty())
        {
            return {convertStageNameToSnapshotKey(stage_name), cumulative_key};
        }
        if (stage_name.find("_moe_routing") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_moe_routing");
            return {prefix + "_MOE_ROUTER_OUTPUT",
                    prefix + "_MOE_ROUTING_INDICES",
                    prefix + "_MOE_ROUTING_WEIGHTS"};
        }

        return {convertStageNameToSnapshotKey(stage_name)};
    }

    std::vector<std::string> SnapshotCapture::possibleKeysForStage(
        const std::string &stage_name,
        const StageDumpInfo &dump_info)
    {
        if (const auto separator = stage_name.find("::"); separator != std::string::npos)
            return qualifySnapshotKeys(stage_name.substr(0, separator),
                possibleKeysForStage(stage_name.substr(separator + 2), dump_info));

        if (const auto route_key = overlayTicketRouteSnapshotKey(stage_name); !route_key.empty())
        {
            std::vector<std::string> keys;
            for (const auto &output : dump_info.outputs)
                if (output.name && std::string_view(output.name) == "canonical_route_contributions")
                    keys.push_back(route_key);
            if (!keys.empty()) return keys;
        }

        if (flashNextSnapshotOutputKeys(stage_name, {}))
        {
            std::vector<std::string> keys;
            for (const auto &output : dump_info.outputs)
            {
                if(!output.name || !*output.name)continue;
                const auto actual = flashNextSnapshotOutputKeys(stage_name, output.name);
                for (const auto &key : *actual)
                    if (std::find(keys.begin(), keys.end(), key) == keys.end()) keys.push_back(key);
            }
            return keys;
        }

        if (stage_name.find("_moe_routing") != std::string::npos)
        {
            std::vector<std::string> keys;
            keys.reserve(dump_info.outputs.size());
            for (const auto &output : dump_info.outputs)
            {
                const auto key = routingSnapshotOutputKey(
                    stage_name, output.name ? output.name : "");
                if (!key.empty() &&
                    std::find(keys.begin(), keys.end(), key) == keys.end())
                    keys.push_back(key);
            }
            return keys;
        }

        if (normSnapshotProducer(stage_name))
        {
            std::vector<std::string> keys;
            for (const auto &output : dump_info.outputs)
            {
                const auto actual = normSnapshotOutputKeys(
                    stage_name, output.name ? output.name : "");
                for (const auto &key : actual)
                    if (std::find(keys.begin(), keys.end(), key) == keys.end())
                        keys.push_back(key);
            }
            return keys;
        }

        auto prefixBefore = [&](const std::string &needle) -> std::string
        {
            const size_t pos = stage_name.find(needle);
            return pos == std::string::npos
                       ? stage_name
                       : stage_name.substr(0, pos);
        };

        auto outputNamesToKeys = [&](const std::string &prefix,
                                     const bool canonical_finalizer)
        {
            std::vector<std::string> keys;
            keys.reserve(dump_info.outputs.size());
            for (const auto &output : dump_info.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                if (output_name == "combined_output")
                    keys.push_back(prefix + "_MOE_COMBINED_OUTPUT");
                else if (output_name == "canonical_route_contributions" ||
                         output_name == "local_canonical_route_contributions")
                {
                    keys.push_back(prefix + (output_name == "local_canonical_route_contributions"
                        ? "_MOE_LOCAL_ROUTE_CONTRIBUTIONS" : "_MOE_ROUTE_CONTRIBUTIONS"));
                }
                else if (canonical_finalizer &&
                         output_name == "routed_output")
                {
                    keys.push_back(prefix + "_MOE_EXPERT_OUTPUT");
                }
                else if (canonical_finalizer &&
                         output_name == "shared_output")
                {
                    keys.push_back(prefix + "_MOE_SHARED_GATE_OUTPUT");
                }
                else if (!canonical_finalizer && output_name == "output")
                    keys.push_back(prefix + "_MOE_EXPERT_OUTPUT");
            }
            return keys;
        };

        if (stage_name.find("_norm_hidden") != std::string::npos)
        {
            std::vector<std::string> keys;
            keys.reserve(dump_info.outputs.size());
            for (const auto &output : dump_info.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                if (output_name == "output")
                {
                    keys.push_back(
                        convertStageNameToSnapshotKey(stage_name));
                }
                else if (output_name == "mtp_terminal_hidden_input")
                {
                    keys.emplace_back(
                        "MTP_TERMINAL_HIDDEN_ROW_SELECT");
                }
            }
            if (!keys.empty())
                return keys;
        }

        if (stage_name.find("_moe_canonical_publication_finalize") !=
            std::string::npos)
        {
            return outputNamesToKeys(
                prefixBefore("_moe_canonical_publication_finalize"),
                /*canonical_finalizer=*/true);
        }
        if (const std::string prefix =
                pinnedRouteEvidencePrefix(stage_name);
            !prefix.empty())
        {
            std::vector<std::string> keys;
            keys.reserve(dump_info.outputs.size());
            for (const auto &output : dump_info.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                const std::string key =
                    pinnedRouteEvidenceKey(prefix, output_name);
                if (!key.empty())
                    keys.push_back(key);
            }
            return keys;
        }
        if (stage_name.find("_moe_expert_ffn") != std::string::npos)
        {
            return outputNamesToKeys(
                prefixBefore("_moe_expert_ffn"),
                /*canonical_finalizer=*/false);
        }
        if (stage_name.find("_shared_expert_gate") != std::string::npos)
        {
            const std::string prefix = prefixBefore("_shared_expert_gate");
            std::vector<std::string> keys;
            keys.reserve(dump_info.outputs.size());
            for (const auto &output : dump_info.outputs)
            {
                const std::string output_name =
                    output.name ? output.name : "";
                if (output_name == "shared_output" || output_name == "output")
                    keys.push_back(prefix + "_MOE_SHARED_GATE_OUTPUT");
                else if (output_name == "routed_output")
                    keys.push_back(prefix + "_MOE_EXPERT_OUTPUT");
                else if (output_name == "combined_output")
                    keys.push_back(prefix + "_MOE_COMBINED_OUTPUT");
            }
            return keys;
        }

        return possibleKeysForStageName(stage_name);
    }

    // =========================================================================
    // Private helpers
    // =========================================================================

    void SnapshotCapture::storeSnapshot(
        const std::string &key,
        SnapshotValues data,
        size_t rows,
        size_t cols,
        SnapshotPublication publication,
        SnapshotOwnedRows row_ownership,
        SnapshotSemanticAxis semantic_axis,
        std::optional<SnapshotAuthoredTokenRowsObservation> authored_token_rows)
    {
        snapshots_[key] = std::make_shared<const StoredSnapshot>(
            StoredSnapshot{
                .data = std::move(data),
                .rows = rows,
                .cols = cols,
                .publication = publication,
                .row_ownership = std::move(row_ownership),
                .semantic_axis = semantic_axis,
                .authored_token_rows = std::move(authored_token_rows),
            });
    }

    void SnapshotCapture::storeOutput(
        const std::string &key,
        const StageDumpInfo::OutputBuffer &source,
        SnapshotPublication publication)
    {
        SnapshotSemanticObservation observation(source);
        const auto &out=observation.view();
        const auto axis=snapshotSemanticAxis(out.semantic_extent);
        if (!out.data && out.rows!=0)
            return;
        if (std::holds_alternative<SnapshotCompactRows>(out.row_layout))
            throw std::logic_error("Compact snapshot rows must be observed before publication");
        SnapshotValues data;
        if (out.dtype && std::strcmp(out.dtype, "INT64") == 0)
        {
            if (out.rows != 0 && out.cols > std::numeric_limits<size_t>::max() / out.rows)
                throw std::overflow_error("integer snapshot shape overflows scalar capacity");
            const auto count = out.rows * out.cols;
            if (count > std::numeric_limits<size_t>::max() / sizeof(std::int64_t) ||
                out.element_size != sizeof(std::int64_t) || out.byte_size < count * sizeof(std::int64_t))
                throw std::invalid_argument("INT64 snapshot requires its complete exact-width byte extent");
            std::vector<std::int64_t> integers(count);
            if(count) std::memcpy(integers.data(), out.data, count * sizeof(std::int64_t));
            data = SnapshotValues(std::move(integers));
        }
        else data = SnapshotValues(extractFp32FromOutput(out));
        if (!data.empty() || (axis!=SnapshotSemanticAxis::Legacy && out.rows==0 && out.cols>0))
        {
            if (const auto *owned = std::get_if<SnapshotOwnedRows>(&out.row_layout))
            {
                if (publication != SnapshotPublication::SchemaPartition)
                    throw std::logic_error("Conflicting explicit snapshot publication policies");
                validateSnapshotOwnedRows(*owned, out.rows);
                storeSnapshot(key, std::move(data), out.rows, out.cols, SnapshotPublication::RowPartition, *owned, axis, observation.authoredTokenRows());
            }
            else storeSnapshot(key, std::move(data), out.rows, out.cols, publication, {}, axis, observation.authoredTokenRows());
        }
    }

} // namespace llaminar2
