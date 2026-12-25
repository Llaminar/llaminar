/** @file CUDADeepSeekV4PreAttentionFlow.inc
 * @brief Entries and cold admission of the pre-attention dataflow (CUDADeepSeekV4PreAttentionFlow.cuh).
 *
 * The flow computes the same cut as the program with phases in CUDADeepSeekV4DecodePreSum.inc, from the same bound operands. What differs is
 * who runs at the same time: work that a grid barrier used to separate now overlaps. Admission therefore proves once, before capture,
 * that every bank which the flow writes is separate from everything that other blocks may still read or write.
 * Included after CUDADeepSeekV4DecodePreSum.inc.
 */
#include "CUDADeepSeekV4PreAttentionFlow.cuh"
#include <string>
#include <vector>

namespace llaminar2::deepseek4::cuda
{
    template <bool Selected>
    __device__ __forceinline__ void executePreAttentionFlow(const DecodeIngressArgs &before, const ResidentSparseDecode &a, const DecodeOutputArgs &after,
                                                            const decode_flow::PreAttentionWeights &exact, decode_flow::PreAttentionBank &memory, std::uint8_t *storage)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        static_assert(cuda_detail::kThreads == decode_flow::kThreads && kDeepSeekV4SparseAttentionChunks == 4);
        const auto &read = before.read;
        const auto &sparse = a.attention;
        if (read.hc != 4 || read.hidden != 4096 || read.head || read.mixed || !read.gain ||
            before.mix.projections[0].kind != ingress_projection::DecodeKind::F32 || before.queryFinish.heads != sparse.heads ||
            before.queryFinish.headDim != 512 || before.queryFinish.data != sparse.query || !sparse.partial || sparse.format.headDim != 512 ||
            sparse.format.ropeDim != 64 || sparse.rope.ropeDim != 64 || sparse.heads != after.a.groups * 8 ||
            a.groups != (unsigned(sparse.heads) + 15u) / 16u || sparse.window != 128 ||
            ((reinterpret_cast<std::uintptr_t>(sparse.rawRing) | reinterpret_cast<std::uintptr_t>(sparse.pool)) & 3u) ||
            (reinterpret_cast<std::uintptr_t>(after.a.output) & 7u) ||
            (Selected ? (sparse.access != CompressedAccess::Selected || sparse.ratio != 4 || sparse.topK != 512)
                      : !(sparse.access == CompressedAccess::None || (sparse.access == CompressedAccess::All && sparse.ratio == 128))))
            backend::invalidDeviceState();
        if constexpr (Selected)
        {
            const auto &i = a.shortlist.indexer;
            if (a.admittedContext <= 0 || i.heads != 64 || i.format.headDim != 128 || !i.format.fp8() || i.topK != 512 ||
                a.shortlist.work.interval != 4u) backend::invalidDeviceState();
        }
        pre_attention_flow::execute<Selected>(before, a, after, exact, memory, storage);
#else
        backend::invalidDeviceState();
#endif
    }

    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionFlowCSA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, decode_flow::PreAttentionBank *memory)
    {
        extern __shared__ __align__(16) std::uint8_t storage[];
        executePreAttentionFlow<true>(before, a, after, exact, *memory, storage);
    }
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionFlowWindowOrHCA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, decode_flow::PreAttentionBank *memory)
    {
        extern __shared__ __align__(16) std::uint8_t storage[];
        executePreAttentionFlow<false>(before, a, after, exact, *memory, storage);
    }
}

namespace llaminar2::deepseek4::cuda
{
    namespace
    {
        /**
         * @brief Prove that no two concurrent jobs of the flow share bytes by accident.
         *
         * bindPreSum() has checked roles, shapes and the transient attention banks. In the program with phases a barrier also separates every
         * writer from the readers of the phase before it, so an overlay of two finished rows would be harmless there. Here it is not.
         * Declared reuse is ordered by events inside the kernel: heads are finished in place, and the attention output and the low-rank row hold
         * the key products before they receive their results.
         */
        void validatePreAttentionFlow(const PreSumArguments &bound, const NativeAttentionBinding &binding, const AttentionOutputPartialBinding &last)
        {
            const auto &h = bound.ingress;
            const auto &a = binding.attention;
            const auto &wo = last.lowRank;
            if (!binding.flow || reinterpret_cast<std::uintptr_t>(binding.flow) % alignof(decode_flow::PreAttentionBank))
                throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow requires its persistent bank");
            if (binding.indexer && !binding.indexer->format.fp8())
                throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow scores E4M3 index keys only");
            if (h.priorFFN.cohort.present())
                throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow cannot read a route cohort");
            if (reinterpret_cast<std::uintptr_t>(wo.output) % sizeof(float2))
                throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow reads the low-rank row in pairs");
            if (!h.read.gain || reinterpret_cast<std::uintptr_t>(h.read.gain) % sizeof(float2))
                throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow reads the norm weights in pairs");
            struct Range
            {
                const char *role;
                const void *data;
                std::size_t bytes;
            };
            std::vector<Range> written, read;
            const auto floats = [](const char *role, const void *data, std::size_t count) { return Range{role, data, count * sizeof(float)}; };
            const auto hidden = static_cast<std::size_t>(h.read.hidden);
            written.push_back({"dataflow bank", binding.flow, sizeof(*binding.flow)});
            written.push_back(floats("residual streams", h.priorFFN.write.output ? h.priorFFN.write.output : h.read.trunk, 4u * hidden));
            written.push_back(floats("mixer results", h.mix.projections[0].output, h.mix.projections[0].columns));
            written.push_back(floats("normalized row", h.read.output, hidden));
            written.push_back(floats("stream weights", h.read.post, 4u));
            written.push_back(floats("stream combination", h.read.comb, 16u));
            for (unsigned j = 0; j < h.normalized.count; ++j)
                written.push_back(floats("projection of the normalized row", h.normalized.projections[j].output, h.normalized.projections[j].columns));
            for (unsigned j = 0; j < h.bottleneck.count; ++j)
                written.push_back(floats("projection of query A", h.bottleneck.projections[j].output, h.bottleneck.projections[j].columns));
            written.push_back(floats("split attention state", a.partial, deepSeekV4SparseAttentionPartialElements(a.heads, a.format.headDim)));
            written.push_back(floats("attention output", a.output, static_cast<std::size_t>(a.heads) * a.format.headDim));
            written.push_back(floats("low-rank row", wo.output, static_cast<std::size_t>(wo.groups) * wo.rank));
            written.push_back({"output partial", last.partial.data(), last.partial.size_bytes()});
            written.push_back({"raw ring", a.rawRing, static_cast<std::size_t>(a.window) * a.format.entryBytes()});
            const auto state = [&](const char *role, const IngressCompactStateBinding &s) {
                if (!s.pool.pool) return;
                const auto &g = s.pool.geometry;
                const auto cells = 2u * static_cast<std::size_t>(g.ratio) * g.projectionWidth();
                written.push_back(floats(role, s.stateKV, cells));
                written.push_back(floats(role, s.stateScore, cells));
            };
            state("compressor state", h.compressedAttention);
            state("shortlist state", h.compressedIndexer);
            if (a.pool)
                written.push_back({"compressed pool", a.pool, static_cast<std::size_t>(h.compressedAttention.pool.geometry.poolRows) * a.format.entryBytes()});
            if (const auto &i = binding.indexer)
            {
                written.push_back(floats("shortlist scores", i->scores, i->poolRows));
                written.push_back({"shortlist", i->selected, static_cast<std::size_t>(i->topK) * sizeof(std::int32_t)});
                written.push_back({"shortlist pool", i->pool, static_cast<std::size_t>(i->poolRows) * i->format.entryBytes()});
            }
            if (h.priorFFN.write.output) read.push_back(floats("preceding FFN output", h.priorFFN.write.block, hidden));
            if (h.priorFFN.routed) read.push_back(floats("preceding routed output", h.priorFFN.routed, hidden));
            read.push_back(floats("attention sinks", a.sinks, a.heads));
            read.push_back({"position", a.positions, sizeof(std::int32_t)});
            // Codes travel in pieces of sixteen bytes, exponents in words.
            const auto plane = [&](const char *role, const decode_flow::ExactMatrix &m, std::size_t rows, std::size_t width) {
                constexpr std::size_t block = decode_flow::ExactMatrix::kBlock;
                if (!m.codes || !m.exponents || reinterpret_cast<std::uintptr_t>(m.codes) % 16u || reinterpret_cast<std::uintptr_t>(m.exponents) % 4u ||
                    !rows || rows % block || width % block)
                    throw std::invalid_argument(std::string("DeepSeek-V4 pre-attention dataflow has no usable FP8 plane: ") + role);
                read.push_back({role, m.codes, rows * width});
                read.push_back({role, m.exponents, rows / block * (width / block)});
            };
            const auto &normalized = h.normalized.projections;
            const auto &bottleneck = h.bottleneck.projections;
            plane("query A", binding.exact.queryA, normalized[0].columns, hidden);
            plane("raw row", binding.exact.rawKV, normalized[1].columns, hidden);
            plane("query B", binding.exact.queryB, bottleneck[0].columns, normalized[0].columns);
            if (h.bottleneck.count == 2u) plane("index query", binding.exact.indexQuery, bottleneck[1].columns, normalized[0].columns);
            plane("low-rank output", binding.exact.outputA, static_cast<std::size_t>(wo.groups) * wo.rank, wo.groupWidth);
            plane("output", binding.exact.outputB, last.columns, static_cast<std::size_t>(wo.groups) * wo.rank);
            // Everything that breaks the rule is reported at once: the arena decides about all rows together.
            std::string overlaps;
            const auto separate = [&](const Range &x, const Range &y) {
                const auto p = reinterpret_cast<std::uintptr_t>(x.data), q = reinterpret_cast<std::uintptr_t>(y.data);
                if (p && q && (p <= q ? q - p >= x.bytes : p - q >= y.bytes)) return;
                // The arena reuses the row of the preceding FFN for the output partial. That is ordered: every residual worker has read its
                // columns before the hidden row is complete, and the first output column depends on the complete hidden row. Only the very same row
                // may be shared: a shifted one is a wrong binding.
                if (p && p == q && x.data == last.partial.data() && y.data == h.priorFFN.write.block) return;
                overlaps += (overlaps.empty() ? "" : ", ") + std::string(x.role) + " and " + y.role;
            };
            for (std::size_t i = 0; i < written.size(); ++i)
            {
                for (std::size_t j = 0; j < i; ++j) separate(written[i], written[j]);
                for (const auto &r : read) separate(written[i], r);
            }
            if (!overlaps.empty()) throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow cannot overlap: " + overlaps);
        }
    }
}
