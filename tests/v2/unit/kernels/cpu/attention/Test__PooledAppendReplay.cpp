/**
 * @file Test__PooledAppendReplay.cpp
 * @brief Recorded pooled append+decode replay through the PRODUCTION stage path.
 *
 * The recording (`pooled_append_decode_v1.txt`) contains six exact projected
 * K/V rows and the resulting logical page bytes after each append. Replay
 * those inputs through the current packed append stage and root transaction,
 * comparing layer slices byte-for-byte without requiring the original layout
 * or copy policy.
 *
 * Recording provenance: captured on aarch64 (Apple Silicon VM container),
 * g++-14, production `llaminar2_core` at revision R26 (N1/N2). The K/V rows
 * were generated with std::mt19937 seed 6144 and recorded as exact bit
 * patterns; the bytes were captured from `Snapshot::view().pages()` storage,
 * never reconstructed.
 */
#include "execution/compute_stages/stages/PooledKVAppendStage.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "v2/tensors/Tensors.h"
#include "v2/tensors/TensorFactory.h"
#include "v2/utils/MPIContext.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "planning/PhysicalPagePool.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "PhysicalPagePoolTraceData.h"
#include <gtest/gtest.h>
#include <bit>
#include <cstring>
#include <sstream>
#include <vector>

using namespace llaminar2;
namespace
{
/** @brief One recorded K/V row (K then V, exact bit patterns). */
struct RecordedRow
{
    std::vector<float> values; ///< K row followed by V row.
};
struct RecordedStep
{
    int rows = 0;
    struct RecordedPage
    {
        int rows = 0;
        std::vector<float> bytes;
    };
    std::vector<RecordedPage> pages;
};
struct RecordedTrace
{
    int heads = 0, kv_heads = 0, dimension = 0, page_tokens = 0, total_rows = 0;
    std::vector<RecordedRow> rows;
    std::vector<RecordedStep> steps;
};

/** @brief Strictly read recorded FP32 bit patterns (preserving negative zero). */
std::vector<float> readBitVector(std::istream &input, std::size_t count)
{
    std::vector<float> result(count);
    for (auto &value : result)
    {
        std::string word;
        if (!(input >> word) || word.size() != 8 ||
            word.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::invalid_argument("Invalid recorded pooled FP32 bit pattern");
        value = std::bit_cast<float>(static_cast<std::uint32_t>(std::stoul(word, nullptr, 16)));
    }
    return result;
}

/** @brief Parse+validate the pooled append recording. */
RecordedTrace parsePooledTrace(std::istream &input)
{
    RecordedTrace trace;
    std::string schema;
    if (!(input >> schema) || schema != "pooled-append-v1")
        throw std::invalid_argument("Unsupported pooled append recording schema");
    std::string tag;
    if (!(input >> tag) || tag != "heads") throw std::invalid_argument("Missing heads");
    if (!(input >> trace.heads) || trace.heads <= 0) throw std::invalid_argument("Invalid heads");
    if (!(input >> tag) || tag != "kv_heads" || !(input >> trace.kv_heads) || trace.kv_heads <= 0)
        throw std::invalid_argument("Invalid kv_heads");
    if (!(input >> tag) || tag != "dimension" || !(input >> trace.dimension) || trace.dimension <= 0)
        throw std::invalid_argument("Invalid dimension");
    if (!(input >> tag) || tag != "page_tokens" || !(input >> trace.page_tokens) || trace.page_tokens <= 0)
        throw std::invalid_argument("Invalid page_tokens");
    if (!(input >> tag) || tag != "rows" || !(input >> trace.total_rows) || trace.total_rows <= 0)
        throw std::invalid_argument("Invalid row count");
    for (int r = 0; r < trace.total_rows; ++r)
    {
        std::string row_tag;
        int row_index = 0;
        std::size_t width_2 = 0;
        if (!(input >> row_tag) || row_tag != "kvrow" || !(input >> row_index) ||
            !(input >> width_2) ||
            width_2 != static_cast<std::size_t>(trace.kv_heads * trace.dimension) * 2)
            throw std::invalid_argument("Invalid recorded kvrow header");
        RecordedRow row;
        row.values = readBitVector(input, width_2);
        trace.rows.push_back(std::move(row));
    }
    while (input >> tag)
    {
        if (tag == "end") break;
        if (tag != "step") throw std::invalid_argument("Invalid recorded step tag");
        RecordedStep step;
        std::string sub;
        int step_index = 0;
        if (!(input >> step_index) || !(input >> sub) || sub != "rows" ||
            !(input >> step.rows) || step.rows <= 0)
            throw std::invalid_argument("Invalid step row count");
        std::size_t page_count = 0;
        if (!(input >> sub) || sub != "pages" || !(input >> page_count) || !page_count)
            throw std::invalid_argument("Invalid step page count");
        for (std::size_t p = 0; p < page_count; ++p)
        {
            int page_idx = 0, page_rows = 0;
            std::size_t bytes = 0;
            if (!(input >> sub) || sub != "page" || !(input >> page_idx) ||
                !(input >> sub) || sub != "rows" || !(input >> page_rows) ||
                !(input >> sub) || sub != "bytes" || !(input >> bytes) ||
                !bytes || bytes % 4)
                throw std::invalid_argument("Invalid recorded page header");
            RecordedStep::RecordedPage page;
            page.rows = page_rows;
            page.bytes = readBitVector(input, bytes / 4);
            step.pages.push_back(std::move(page));
        }
        trace.steps.push_back(std::move(step));
    }
    return trace;
}} // namespace

/** @test R26 recorded replay: the production pooled append path at THIS
 * revision reproduces the frozen recording byte-for-byte. */
TEST(PooledAppendReplay, RecordedSixRowDecodeReproducesFrozenBytes)
{
    std::istringstream input(llaminar2::test::pooledAppendDecodeTrace);
    const auto trace = parsePooledTrace(input);
    const auto device = DeviceId::cpu();

    const PhysicalPagePoolGeometry pool_geometry{8,
        static_cast<std::size_t>(trace.page_tokens) * 2 * trace.heads *
            trace.dimension * sizeof(float), 2, 8};
    const CPUFP32PagedKVTableGeometry table_geometry{4, 8, 4, trace.page_tokens, 8};
    const auto placement = CPUStoragePlacement::local();
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device, placement) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device, placement) +
        PooledKVBlockForward::physicalBytes(1, device, placement);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);

    MPIContext mpi{0, 1, MPI_COMM_WORLD};
    TensorFactory factory(mpi);
    const size_t width = static_cast<size_t>(trace.kv_heads * trace.dimension);
    const PhysicalPagePool::FrameLayer layer{0};
    PooledKVBlockForward forward(*pool, *table, device, placement, 1,
        /*slot=*/0, trace.kv_heads, trace.dimension);
    forward.open(5);
    ASSERT_EQ(trace.rows.size(), trace.steps.size());

    for (int step = 0; step < trace.total_rows; ++step)
    {
        auto K = factory.createFP32({1, static_cast<long long>(width)}, device);
        auto V = factory.createFP32({1, static_cast<long long>(width)}, device);
        const auto &row = trace.rows[static_cast<std::size_t>(step)].values;
        std::memcpy(K->mutable_data(), row.data(), width * sizeof(float));
        std::memcpy(V->mutable_data(), row.data() + width, width * sizeof(float));
        ASSERT_TRUE(forward.prepare(1)) << "step " << step << " admission refused";
        PooledKVAppendStage::Params params;
        params.device_id = device;
        params.K = K.get();
        params.V = V.get();
        params.forward = &forward;
        params.layer_idx = 0;
        params.live_rows = 1;
        PooledKVAppendStage stage(params);
        ASSERT_TRUE(stage.execute(nullptr)) << "step " << step << " execute refused";
        const auto &expected = trace.steps[static_cast<std::size_t>(step)];
        ASSERT_TRUE(forward.consumeLayer(layer, [&](const CPUFP32PagedKVView &view) {
            EXPECT_EQ(view.rows(), expected.rows);
            return true;
        }));
        ASSERT_TRUE(forward.ready());
        forward.commit();

        ASSERT_TRUE(forward.publication().live());
        const auto current_view = forward.publication().snapshot.view(layer);
        const auto current_pages = current_view.pageCount();
        ASSERT_EQ(current_pages, expected.pages.size()) << "current page count at step " << step;
        for (std::size_t p = 0; p < current_pages; ++p)
        {
            const auto &page = current_view.pageAt(p);
            EXPECT_EQ(page.rows(), expected.pages[p].rows);
            const auto got = page.storage(layer);
            const auto &want = expected.pages[p].bytes;
            ASSERT_EQ(got.size(), want.size() * sizeof(float))
                << "page " << p << " byte count at step " << step;
            EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size()), 0)
                << "page " << p << " bytes diverge at step " << step;
        }
    }
    EXPECT_EQ(forward.position(), trace.total_rows);
}
