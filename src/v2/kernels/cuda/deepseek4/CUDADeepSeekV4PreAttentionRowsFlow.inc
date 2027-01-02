/** @file CUDADeepSeekV4PreAttentionRowsFlow.inc
 * @brief Entries of the pre-attention dataflow for several rows. Included after CUDADeepSeekV4PreAttentionFlow.inc.
 */
#include "CUDADeepSeekV4PreAttentionRowsFlow.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

namespace llaminar2::deepseek4::cuda
{
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    static_assert(sizeof(DecodeIngressArgs) + sizeof(ResidentSparseDecode) + sizeof(DecodeOutputArgs) + sizeof(decode_flow::PreAttentionWeights) +
                  sizeof(PreAttentionRowTable) + 32u < 32764u);
    /** Shared memory of one block: the slab of the one-row program and the launch numbers of the rows. */
    inline constexpr unsigned kRowsSharedBytes = decode_flow::kSharedBytes + 256u;
    inline constexpr unsigned kWideRowsSharedBytes = decode_flow::kSharedBytes + 1280u;
    static_assert(sizeof(PreAttentionRow) <= NativeAttentionRowsGrid::kWideTableRowBytes);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    static_assert(sizeof(pre_attention_rows::Frame<false>) <= kRowsSharedBytes - decode_flow::kSharedBytes);
    static_assert(sizeof(pre_attention_rows::Frame<true>) <= kWideRowsSharedBytes - decode_flow::kSharedBytes);
#endif

    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowCSA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<true>(before, a, after, exact, table, banks, rows, storage);
#else
        backend::invalidDeviceState();
#endif
    }
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowWindowOrHCA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<false>(before, a, after, exact, table, banks, rows, storage);
#else
        backend::invalidDeviceState();
#endif
    }
    /** @brief The rows of a DSpark draft block: committed context and the whole block, nothing committed. */
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowDraftBlock(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<false, true>(before, a, after, exact, table, banks, rows, storage);
#else
        backend::invalidDeviceState();
#endif
    }
    /** @brief Rows of different requests: one for each seat that the body serves. */
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowSeatsCSA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<true, false, true>(before, a, after, exact, table, banks, rows, storage);
#else
        backend::invalidDeviceState();
#endif
    }
    /** @brief Rows of different requests: one for each seat that the body serves. */
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowSeatsWindowOrHCA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<false, false, true>(before, a, after, exact, table, banks, rows, storage);
#else
        backend::invalidDeviceState();
#endif
    }
    /** @brief Single-wave wide serving body (up to 64 rows, optionally device-counted via @p liveRows) on CSA layers. */
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionWideRowsFlowSeatsCSA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionWideRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows, const std::uint32_t *liveRows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if (liveRows)
        {
            const unsigned live = *liveRows;
            if (!live || live > rows) __trap();
            rows = live;
        }
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<true, false, true, true>(before, a, after, exact, table, banks, rows, storage);
#else
        (void)liveRows;
        backend::invalidDeviceState();
#endif
    }
    /** @brief Single-wave wide serving body (up to 64 rows, optionally device-counted via @p liveRows) on Window/HCA layers. */
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionWideRowsFlowSeatsWindowOrHCA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionWideRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows, const std::uint32_t *liveRows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if (liveRows)
        {
            const unsigned live = *liveRows;
            if (!live || live > rows) __trap();
            rows = live;
        }
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<false, false, true, true>(before, a, after, exact, table, banks, rows, storage);
#else
        (void)liveRows;
        backend::invalidDeviceState();
#endif
    }
    /** @brief Single-wave batched DSpark draft blocks across concurrent requests (up to 64 rows). */
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionWideRowsFlowDraftSeats(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a, const __grid_constant__ DecodeOutputArgs after,
        const __grid_constant__ decode_flow::PreAttentionWeights exact, const __grid_constant__ PreAttentionWideRowTable table,
        decode_flow::PreAttentionBank *banks, unsigned rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        extern __shared__ __align__(16) std::uint8_t storage[];
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        pre_attention_rows::execute<false, true, true, true>(before, a, after, exact, table, banks, rows, storage);
#else
        backend::invalidDeviceState();
#endif
    }
}

namespace llaminar2::deepseek4::cuda
{
    struct NativeAttentionRowsGrid::Impl
    {
        NativeCooperativeKernelAdmission admitted;
        DecodeIngressArgs before;                   ///< Arguments of the first row. The rows differ from it only in their table entries.
        ResidentSparseDecode sparse;
        DecodeOutputArgs after;
        decode_flow::PreAttentionWeights exact;
        PreAttentionRowTable table;
        PreAttentionWideRowTable wideTable{};
        bool wide = false;
        bool draftSeats = false;
        decode_flow::PreAttentionBank *banks;
        unsigned rows, blocks;
        std::uint64_t generation;
        std::vector<NativeAttentionProgram> sealed; ///< Keep what the rows borrowed alive.
        const std::uint32_t *liveRows = nullptr;    ///< Optional device live-row count word (wide serving bodies only).
    };

    NativeAttentionRowsGrid NativeAttentionRowsGrid::prepare(DeviceId device, std::span<const NativeAttentionProgram> rows,
        decode_flow::PreAttentionRowMemory memory, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve, PreAttentionRowsKind kind,
        const PreAttentionSeats *seats, unsigned width, void *wideTableDevice, std::size_t wideTableBytes, void *stream,
        const std::uint8_t *reqFirst, const std::uint8_t *reqWidth, const std::uint32_t *liveRows)
    {
        const auto require = [](bool ok, const char *what) {
            if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 pre-attention rows: ") + what);
        };
        const auto count = static_cast<unsigned>(rows.size());
        const bool draftSeats = kind == PreAttentionRowsKind::DraftSeats;
        const bool heterog = reqFirst != nullptr || reqWidth != nullptr;
        require((reqFirst != nullptr) == (reqWidth != nullptr), "heterogeneous pre-attention rows need both reqFirst and reqWidth");
        const bool wide = count > decode_flow::PreAttentionRowsSchedule::kMaxRows || draftSeats || heterog || liveRows != nullptr;
        require(!liveRows || kind == PreAttentionRowsKind::Seats, "device-counted pre-attention rows support serving seats only");
        require(count && count <= (wide ? kPreAttentionWideMaxRows : decode_flow::PreAttentionRowsSchedule::kMaxRows),
            "no rows or more rows than the schedule has");
        require(!wide || (kind == PreAttentionRowsKind::Seats || draftSeats),
            "wide pre-attention rows support serving seats and batched draft seats only");
        require(!wide || (wideTableDevice && wideTableBytes >= static_cast<std::size_t>(count) * sizeof(PreAttentionRow) && stream),
            "wide pre-attention rows need a device row table and stream");
        const auto &first = *rows[0].impl_;
        require(first.decode && first.flow && std::holds_alternative<PreSumArguments>(first.preSum), "the first row is no sealed one-row dataflow");
        const auto &base = std::get<PreSumArguments>(first.preSum);
        require(memory.valid(), "the rows need aligned memory for the arrivals and the scratch of their rounded inputs");
        std::vector<PreAttentionRow> built(count);
        for (unsigned r = 0; r < count; ++r)
        {
            const auto &p = *rows[r].impl_;
            require(p.decode && p.flow && std::holds_alternative<PreSumArguments>(p.preSum) && p.generation == workspaceGeneration,
                "every row must be a sealed one-row dataflow of this workspace");
            const auto &[in, out] = std::get<PreSumArguments>(p.preSum);
            const auto &in0 = base.ingress;
            require(p.flow == first.flow + r, "every row needs the next bank of one array: rows of one launch run at the same time");
            require(p.indexed.has_value() == first.indexed.has_value() && std::memcmp(&p.exact, &first.exact, sizeof(p.exact)) == 0 &&
                p.liveOutputBlocks == first.liveOutputBlocks && p.attention.rawRing == first.attention.rawRing && p.attention.pool == first.attention.pool &&
                p.attention.sinks == first.attention.sinks && p.attention.ratio == first.attention.ratio && p.admittedContext == first.admittedContext &&
                in.read.gain == in0.read.gain && in.read.scale == in0.read.scale && in.read.base == in0.read.base &&
                in.mix.projections[0].floatingWeights == in0.mix.projections[0].floatingWeights &&
                in.compressedAttention.stateKV == in0.compressedAttention.stateKV && in.compressedIndexer.stateKV == in0.compressedIndexer.stateKV,
                "the rows need the weights and the committed state of one layer");
            require(in.normalized.count == in0.normalized.count && in.bottleneck.count == in0.bottleneck.count &&
                (in.priorFFN.write.output != nullptr) == (in0.priorFFN.write.output != nullptr) && !in.priorFFN.cohort.present(),
                "the rows need the same projections and the same kind of preceding block");
            const bool prior = in.priorFFN.write.output != nullptr;
            require(!prior || (in.priorFFN.write.output == in.priorFFN.write.trunk && in.priorFFN.write.output == in.read.trunk &&
                in.priorFFN.write.post == in.read.post && in.priorFFN.write.comb == in.read.comb), "a row must update its residual streams in place");
            auto &row = built[r];
            row = {.prior = prior ? in.priorFFN.write.block : nullptr, .routed = prior ? in.priorFFN.routed : nullptr, .streams = const_cast<float *>(in.read.trunk),
                .mixes = in.mix.projections[0].output, .normalized = in.read.output, .post = in.read.post, .comb = in.read.comb, .position = p.attention.positions,
                .normal = {}, .query = in.bottleneck.projections[0].output, .indexQuery = in.bottleneck.count == 2u ? in.bottleneck.projections[1].output : nullptr,
                .compressorKV = in.compressedAttention.pool.kv, .compressorScore = in.compressedAttention.pool.score,
                .indexerKV = in.compressedIndexer.pool.kv, .indexerScore = in.compressedIndexer.pool.score,
                .indexWeights = p.indexed ? p.indexed->indexer.weights : nullptr, .partial = p.attention.partial, .attention = p.attention.output,
                .low = out.a.output, .output = out.projection, .scores = p.indexed ? p.indexed->indexer.scores : nullptr,
                .selected = p.indexed ? p.indexed->indexer.selected : nullptr, .priorSum = in.priorFFN.sum, .outputSum = out.sum};
            for (unsigned j = 0; j < in.normalized.count; ++j)
            {
                require(in.normalized.projections[j].columns == in0.normalized.projections[j].columns &&
                    in.normalized.projections[j].floatingWeights == in0.normalized.projections[j].floatingWeights, "the rows need the same projections");
                row.normal[j] = in.normalized.projections[j].output;
            }
            require(row.normal[0] == in.queryBottleneck.data && row.normal[1] == in.rawFinish.data && row.normal[1] == p.attention.chunkKV &&
                row.query == p.attention.query, "a projection of a row is not the one that its attention reads");
            for (unsigned earlier = 0; earlier < r; ++earlier)
            {
                const auto &other = built[earlier];
                require(other.position != row.position && other.streams != row.streams && other.normalized != row.normalized && other.query != row.query &&
                    other.partial != row.partial && other.attention != row.attention && other.low != row.low && other.output != row.output &&
                    (!row.scores || (other.scores != row.scores && other.selected != row.selected)), "two rows of one launch share a buffer");
            }
        }
        const bool draft = kind == PreAttentionRowsKind::DraftBlock || draftSeats;
        require(!draft || (!first.indexed && first.attention.access == CompressedAccess::None && !base.ingress.compressedAttention.pool.pool),
            "a draft block has a raw window only");
        const bool serving = kind == PreAttentionRowsKind::Seats;
        require(((serving || draftSeats) ? seats != nullptr : (draft || seats == nullptr)) && (serving || draftSeats || width == 1u),
            "the rows of a serving body, or a draft block on seat rings, take the state of their seats");
        PreAttentionRowTable table{};
        table.inputs = memory.arrivals;
        table.scratch = memory.scratch;
        PreAttentionWideRowTable wideTable{};
        wideTable.inputs = memory.arrivals;
        wideTable.scratch = memory.scratch;
        if (seats)
        {
            require(seats->seat && seats->ring && reinterpret_cast<std::uintptr_t>(seats->ring) % 4u == 0u,
                "a serving body or draft block needs the seat word and aligned raw window");
            if (serving)
            {
                const auto whole = [&](const PreAttentionSeats::Compressor &c, const CompressorGeometry &g) {
                    return c.kv && c.score && c.entries.table && c.entries.entry_bytes == static_cast<std::uint32_t>(g.entryBytes());
                };
                const auto &compressor = base.ingress.compressedAttention.pool, &keys = base.ingress.compressedIndexer.pool;
                require((!compressor.pool || whole(seats->attention, compressor.geometry)) && (!first.indexed || whole(seats->indexer, keys.geometry)),
                    "a serving body needs the raw window, the carry and the pages of its seats");
                require(heterog || (width && count % width == 0u), "every request of a serving body needs the same number of rows");
            }
            else
            {
                require(!seats->attention.kv && !seats->attention.score && !seats->attention.entries.table &&
                    !seats->indexer.kv && !seats->indexer.score && !seats->indexer.entries.table,
                    "a draft block takes a seat word and raw window only");
                if (draftSeats) require(width && count % width == 0u, "batched draft seats need width dividing count");
            }
            table.seats = *seats;
            table.width = width;
            wideTable.seats = *seats;
            wideTable.width = width;
            wideTable.reqFirst = reqFirst;
            wideTable.reqWidth = reqWidth;
        }
        if (wide)
        {
            const auto bytes = static_cast<std::size_t>(count) * sizeof(PreAttentionRow);
            if (cudaMemcpyAsync(wideTableDevice, built.data(), bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess)
                throw std::runtime_error("DeepSeek-V4 wide pre-attention rows: failed to upload row table");
            wideTable.row = static_cast<const PreAttentionRow *>(wideTableDevice);
        }
        else
        {
            for (unsigned r = 0; r < count; ++r) table.row[r] = built[r];
        }
        const auto function = wide
            ? (draftSeats ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionWideRowsFlowDraftSeats)
                : first.indexed ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionWideRowsFlowSeatsCSA)
                                : reinterpret_cast<const void *>(&deepSeekV4PreAttentionWideRowsFlowSeatsWindowOrHCA))
            : (serving ? first.indexed ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowSeatsCSA) : reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowSeatsWindowOrHCA)
                       : draft ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowDraftBlock) : first.indexed ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowCSA)
                             : reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowWindowOrHCA));
        const auto sharedBytes = wide ? kWideRowsSharedBytes : kRowsSharedBytes;
        require(!liveRows || serving, "device-counted liveRows is supported for wide serving bodies only");
        const auto admitted = Native::prepare(device, function, backend::kThreads, sharedBytes, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
        const auto roles = decode_flow::PreAttentionSchedule::of(first.liveOutputBlocks, first.indexed ? 64u : 0u);
        require(admitted.maximumGrid() >= first.liveOutputBlocks && roles.query >= 32u, "the device does not keep a block resident for every job");
        return NativeAttentionRowsGrid(std::make_shared<const Impl>(Impl{admitted, base.ingress,
            ResidentSparseDecode{first.attention, first.raw, first.indexed.value_or(CompetitiveShortlist{}), first.rows.groups, first.admittedContext, first.visit},
            base.output, first.exact, table, wideTable, wide, draftSeats, first.flow, count, first.liveOutputBlocks, workspaceGeneration, {rows.begin(), rows.end()}, liveRows}));
    }

    void NativeAttentionRowsGrid::record(void *stream, std::uint64_t workspaceGeneration) const
    {
        const auto native = static_cast<cudaStream_t>(stream);
        if (workspaceGeneration != impl_->generation || !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows require their original stream and storage generation");
        auto before = impl_->before;
        auto sparse = impl_->sparse;
        auto after = impl_->after;
        auto exact = impl_->exact;
        auto *banks = impl_->banks;
        auto rows = impl_->rows;
        const bool selected = sparse.attention.access == CompressedAccess::Selected;
        const auto roles = decode_flow::PreAttentionSchedule::of(impl_->blocks, selected ? 64u : 0u);
        if (impl_->wide)
        {
            auto wideTable = impl_->wideTable;
            if (!(selected ? pre_attention_flow::admitsRows<true, true>(before, sparse, after, roles, rows) : pre_attention_flow::admitsRows<false, true>(before, sparse, after, roles, rows)))
                throw std::logic_error("DeepSeek-V4 wide pre-attention rows would be launched with arguments that the dataflow does not compute");
            if (impl_->draftSeats)
            {
                void *params[]{&before, &sparse, &after, &exact, &wideTable, &banks, &rows};
                Native::launch(impl_->admitted, params, impl_->blocks, stream, workspaceGeneration);
            }
            else
            {
                auto *liveRows = impl_->liveRows;
                void *params[]{&before, &sparse, &after, &exact, &wideTable, &banks, &rows, &liveRows};
                Native::launch(impl_->admitted, params, impl_->blocks, stream, workspaceGeneration);
            }
            return;
        }
        auto table = impl_->table;
        if (!(selected ? pre_attention_flow::admitsRows<true>(before, sparse, after, roles, rows) : pre_attention_flow::admitsRows<false>(before, sparse, after, roles, rows)))
            throw std::logic_error("DeepSeek-V4 pre-attention rows would be launched with arguments that the dataflow does not compute");
        void *params[]{&before, &sparse, &after, &exact, &table, &banks, &rows};
        Native::launch(impl_->admitted, params, impl_->blocks, stream, workspaceGeneration);
    }
}
