/**
 * @file DeepSeekV41Weights.h
 * @brief Typed DeepSeek-V4.1 layer weight roles over any handle (tensor or frozen binding).
 *
 * One declaration names every model-specific GGUF tensor, so frozen bindings, tensor views and graph construction
 * cannot drift. attn_norm, ffn_norm, the router and all experts stay in the shared LayerWeights fields. Roles that a
 * layer kind does not have stay empty; DeepSeekV41Config authenticates which layer must have which role.
 */
#pragma once

#include <string>
#include <type_traits>

namespace llaminar2
{
/** @brief One single-pass mixer: fn [24, 4*H], base [24], scale [3]. */
template <typename Handle> struct DeepSeekV41MixerWeights
{
    Handle fn{}, base{}, scale{};
};

/** @brief Complete DeepSeek-V4.1 layer extension. */
template <typename Handle> struct DeepSeekV41LayerWeights
{
    DeepSeekV41MixerWeights<Handle> hc_attn, hc_ffn;
    Handle q_a{}, q_a_norm{}, q_b{};      ///< Low-rank query.
    Handle kv{}, kv_norm{};               ///< Single latent K == V of the raw window.
    Handle output_a{}, output_b{};        ///< Grouped low-rank output.
    Handle sinks{};                       ///< Per-head attention sinks.
    Handle compressor_kv{}, compressor_gate{}, compressor_norm{}; ///< KV sources; the gate only at ratio 2.
    Handle index_k{}, index_k_norm{};     ///< KV sources.
    Handle index_q_b{}, index_proj{};     ///< Layers that select a shortlist.
    Handle engram_kv{}, engram_gate{};    ///< Engram layers.
    Handle router_bias{}, router_bias_vl{};
};

/** @brief Resolve every layer role from a layer-scoped accessor (missing roles stay empty). */
template <typename Get> auto loadDeepSeekV41LayerWeights(Get get)
{
    using Handle = std::decay_t<decltype(get(std::string{}))>;
    DeepSeekV41LayerWeights<Handle> w;
    w.hc_attn = {get("hc_attn_fn.weight"), get("hc_attn_base.weight"), get("hc_attn_scale.weight")};
    w.hc_ffn = {get("hc_ffn_fn.weight"), get("hc_ffn_base.weight"), get("hc_ffn_scale.weight")};
    w.q_a = get("attn_q_a.weight");
    w.q_a_norm = get("attn_q_a_norm.weight");
    w.q_b = get("attn_q_b.weight");
    w.kv = get("attn_kv.weight");
    w.kv_norm = get("attn_kv_a_norm.weight");
    w.output_a = get("attn_output_a.weight");
    w.output_b = get("attn_output_b.weight");
    w.sinks = get("attn_sinks.weight");
    w.compressor_kv = get("attn_compressor_kv.weight");
    w.compressor_gate = get("attn_compressor_gate.weight");
    w.compressor_norm = get("attn_compressor_norm.weight");
    w.index_k = get("indexer.attn_k.weight");
    w.index_k_norm = get("indexer.k_norm.weight");
    w.index_q_b = get("indexer.attn_q_b.weight");
    w.index_proj = get("indexer.proj.weight");
    w.engram_kv = get("engram_kv.weight");
    w.engram_gate = get("engram_gate.weight");
    w.router_bias = get("exp_probs_b.bias");
    w.router_bias_vl = get("exp_probs_b_vl.bias");
    return w;
}

/** @brief Translate handles while retaining semantic roles and empty optional members. */
template <typename Handle, typename Map>
auto mapDeepSeekV41LayerWeights(const DeepSeekV41LayerWeights<Handle> &s, Map map)
{
    using Result = std::decay_t<decltype(map(s.q_a))>;
    DeepSeekV41LayerWeights<Result> w;
    w.hc_attn = {map(s.hc_attn.fn), map(s.hc_attn.base), map(s.hc_attn.scale)};
    w.hc_ffn = {map(s.hc_ffn.fn), map(s.hc_ffn.base), map(s.hc_ffn.scale)};
    w.q_a = map(s.q_a);
    w.q_a_norm = map(s.q_a_norm);
    w.q_b = map(s.q_b);
    w.kv = map(s.kv);
    w.kv_norm = map(s.kv_norm);
    w.output_a = map(s.output_a);
    w.output_b = map(s.output_b);
    w.sinks = map(s.sinks);
    w.compressor_kv = map(s.compressor_kv);
    w.compressor_gate = map(s.compressor_gate);
    w.compressor_norm = map(s.compressor_norm);
    w.index_k = map(s.index_k);
    w.index_k_norm = map(s.index_k_norm);
    w.index_q_b = map(s.index_q_b);
    w.index_proj = map(s.index_proj);
    w.engram_kv = map(s.engram_kv);
    w.engram_gate = map(s.engram_gate);
    w.router_bias = map(s.router_bias);
    w.router_bias_vl = map(s.router_bias_vl);
    return w;
}
} // namespace llaminar2
