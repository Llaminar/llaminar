/**
 * @file Test__CPUFlashAttentionPagedReplay.cpp
 * @brief Recorded native paged-FP32 kernel inputs, frame order and expected bytes.
 *
 * The retained fixture records a fixed zero-score arithmetic panel, whose
 * integer/power-of-two operands avoid nonzero-score transcendental differences
 * while exercising nonconstant native K/V rows and permuted pages. Cross-ISA
 * replay evidence remains separate from the local capture. Broader nonzero
 * score/shape byte comparisons live in the companion native sweep. This trace
 * does not qualify quantized operands or serving integration. A separate v2
 * recording preserves the exact inputs/oracle while recording native separated
 * row production, one partial-tail copy and its additional scratch-frame state.
 */
#include "v2/kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "PhysicalPagePoolTraceData.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>
#include <bit>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

using namespace llaminar2;
namespace
{
/** @brief Distinct recorded production algorithms; neither is selected after an execution failure. */
enum class FP32PageProducer { RetainedRawBytes, NativeSeparatedRows };
/** @brief Complete recording with explicit empty initial pool and immutable operands. */
struct PagedFP32Trace
{
    int queries = 3, tokens = 17, heads = 4, kv_heads = 2, dimension = 64, page_tokens = 16;
    FP32PageProducer producer = FP32PageProducer::RetainedRawBytes;
    std::vector<size_t> frames{1, 0};
    size_t scratch_frame = 2;
    int first_append_rows = 8;
    std::vector<float> query, key, value, expected;
};
/** @brief Write separated K and V rows into one page, behind an earlier part of it if there is one. */
CPUFP32KVPage writePage(PhysicalPagePool::Grant &grant, PhysicalPagePool::FrameHandle frame, const CPUFP32KVPage *tail,
    std::span<const float> keys, std::span<const float> values, int heads, int dimension)
{
    const auto width = static_cast<std::size_t>(heads * dimension);
    const auto prefix = tail ? tail->storage() : std::span<const std::byte>{};
    auto plan = grant.prepareFreshWrite(frame, (tail ? tail->rows() : 0) + keys.size() / width);
    if (!plan) throw std::logic_error("Recorded native page writer refused");
    if (!prefix.empty()) plan->copyNext(prefix);
    for (std::size_t row = 0; row < keys.size(); row += width)
    {
        plan->copyNext(std::as_bytes(keys.subspan(row, width)));
        plan->copyNext(std::as_bytes(values.subspan(row, width)));
    }
    return CPUFP32KVPage(plan->commit(), heads, dimension);
}

/** @brief Capture/replay actual native paged execution, never reconstruct a contiguous history. */
std::vector<float> execute(const PagedFP32Trace &trace)
{
    const size_t width = static_cast<size_t>(trace.kv_heads * trace.dimension);
    const size_t count = trace.frames.size();
    if (trace.producer != FP32PageProducer::RetainedRawBytes && trace.producer != FP32PageProducer::NativeSeparatedRows)
        throw std::invalid_argument("Unknown recorded FP32 page producer");
    const bool native = trace.producer == FP32PageProducer::NativeSeparatedRows;
    const size_t physical_frames = count + (native ? 1u : 0u);
    const auto geometry = test::testPool(physical_frames,
        test::kvPage(trace.page_tokens, trace.kv_heads, trace.dimension), 1, physical_frames);
    const auto device = DeviceId::cpu();
    const auto bytes = PhysicalPagePool::physicalBytes(geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, geometry, CPUStoragePlacement::local());
    auto request = pool->tryAdmit(physical_frames);
    if (!request) throw std::logic_error("Recorded exact-fit page grant refused");
    std::vector<PhysicalPagePool::FrameHandle> frames;
    for (size_t i = 0; i < physical_frames; ++i) frames.push_back(request->assignFrame());
    std::vector<CPUFP32KVPage> pages;
    pages.reserve(count);
    for (size_t page = 0; page < count; ++page)
    {
        const size_t first = page * trace.page_tokens;
        const size_t live = std::min(static_cast<size_t>(trace.page_tokens), static_cast<size_t>(trace.tokens) - first);
        if (native)
        {
            std::optional<CPUFP32KVPage> tail;
            size_t appended = 0;
            if (page == 0)
            {
                appended = static_cast<size_t>(trace.first_append_rows);
                tail = writePage(*request, frames.at(trace.scratch_frame), nullptr,
                    std::span(trace.key).subspan(first * width, appended * width),
                    std::span(trace.value).subspan(first * width, appended * width), trace.kv_heads, trace.dimension);
            }
            pages.push_back(writePage(*request, frames.at(trace.frames.at(page)), tail ? &*tail : nullptr,
                std::span(trace.key).subspan((first + appended) * width, (live - appended) * width),
                std::span(trace.value).subspan((first + appended) * width, (live - appended) * width),
                trace.kv_heads, trace.dimension));
            if (tail)
            {
                tail.reset();
                request->discardFrame(frames.at(trace.scratch_frame));
            }
            continue;
        }
        std::vector<float> packed(live * 2 * width);
        for (size_t token = 0; token < live; ++token)
        {
            std::copy_n(trace.key.data() + (first + token) * width, width, packed.data() + token * 2 * width);
            std::copy_n(trace.value.data() + (first + token) * width, width, packed.data() + token * 2 * width + width);
        }
        auto write = request->prepareAppend(frames.at(trace.frames.at(page)), live);
        if (!write) throw std::logic_error("Recorded page writer refused");
        write->copyFrom(std::as_bytes(std::span(packed)));
        pages.emplace_back(write->commit(), trace.kv_heads, trace.dimension);
    }
    CPUFP32PagedKVView view(pages, trace.page_tokens);
    request.reset(); pool.reset();
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> kernel;
    std::vector<float> output(trace.query.size(), -999.0f);
    if (!kernel.compute_paged_fp32(trace.query, view, output, trace.queries, trace.heads, false))
        throw std::logic_error("Recorded paged attention invocation refused");
    return output;
}
/** @brief Strictly read one recorded FP32 bit vector, preserving negative zero and all bit patterns. */
std::vector<float> readBank(std::istream &input, const char *name, size_t count)
{
    std::string tag; size_t actual;
    if (!(input >> tag >> actual) || tag != name || actual != count || actual > 1024 * 1024)
        throw std::invalid_argument("Incompatible recorded paged-attention bank");
    std::vector<float> result(actual);
    for (auto &value : result)
    {
        std::string word;
        if (!(input >> word) || word.size() != 8 || word.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::invalid_argument("Invalid recorded FP32 bit pattern");
        value = std::bit_cast<float>(static_cast<uint32_t>(std::stoul(word, nullptr, 16)));
    }
    return result;
}
/** @brief Reject incompatible geometry/policy or incomplete initial state before native execution. */
PagedFP32Trace parse(std::istream &input)
{
    PagedFP32Trace trace;
    std::string schema, initial, policy;
    if (!(input >> schema >> initial >> policy) || initial != "empty-zero-generations" ||
        !((schema == "paged-fp32-v1" && policy == "uniform-zero-score-panel-v1") ||
          (schema == "paged-fp32-v2" && policy == "native-append-half-page-v1")))
        throw std::invalid_argument("Incompatible native paged-attention trace policy/state");
    trace.producer = schema == "paged-fp32-v2" ? FP32PageProducer::NativeSeparatedRows : FP32PageProducer::RetainedRawBytes;
    if (!(input >> trace.queries >> trace.tokens >> trace.heads >> trace.kv_heads >> trace.dimension >> trace.page_tokens) ||
        trace.queries != 3 || trace.tokens != 17 || trace.heads != 4 || trace.kv_heads != 2 ||
        trace.dimension != 64 || trace.page_tokens != 16)
        throw std::invalid_argument("Unsupported recorded panel geometry, not an engine geometry restriction");
    std::string tag;
    size_t count;
    if (!(input >> tag >> count) || tag != "frames" || count != 2) throw std::invalid_argument("Missing native frame order");
    trace.frames.resize(count);
    for (auto &frame : trace.frames) if (!(input >> frame) || frame >= count) throw std::invalid_argument("Invalid recorded native frame");
    if (trace.frames[0] == trace.frames[1]) throw std::invalid_argument("Aliased recorded writable frames");
    if (trace.producer == FP32PageProducer::NativeSeparatedRows)
    {
        std::string split;
        if (!(input >> tag >> trace.scratch_frame >> split >> trace.first_append_rows) ||
            tag != "scratch" || split != "split" || trace.scratch_frame != 2 || trace.first_append_rows != 8)
            throw std::invalid_argument("Incompatible recorded native append scratch/split configuration");
    }
    const size_t query_values = static_cast<size_t>(trace.queries * trace.heads * trace.dimension);
    const size_t kv_values = static_cast<size_t>(trace.tokens * trace.kv_heads * trace.dimension);
    trace.query = readBank(input, "query", query_values);
    trace.key = readBank(input, "key", kv_values);
    trace.value = readBank(input, "value", kv_values);
    trace.expected = readBank(input, "output", query_values);
    if (!(input >> tag) || tag != "end" || (input >> tag)) throw std::invalid_argument("Incomplete/trailing native page trace");
    return trace;
}
/** @brief Retain exact native observed bits after explicit diagnostic capture only. */
void write(std::ostream &output, const PagedFP32Trace &trace)
{
    if (trace.producer != FP32PageProducer::RetainedRawBytes && trace.producer != FP32PageProducer::NativeSeparatedRows)
        throw std::invalid_argument("Unknown recorded FP32 page producer");
    output << std::dec << (trace.producer == FP32PageProducer::NativeSeparatedRows ?
        "paged-fp32-v2 empty-zero-generations native-append-half-page-v1\n" :
        "paged-fp32-v1 empty-zero-generations uniform-zero-score-panel-v1\n")
        << trace.queries << ' ' << trace.tokens << ' ' << trace.heads << ' ' << trace.kv_heads << ' '
        << trace.dimension << ' ' << trace.page_tokens << "\nframes 2 " << trace.frames[0] << ' ' << trace.frames[1] << '\n';
    if (trace.producer == FP32PageProducer::NativeSeparatedRows)
        output << "scratch " << trace.scratch_frame << " split " << trace.first_append_rows << '\n';
    const auto bank = [&](const char *name, const std::vector<float> &values) {
        output << name << ' ' << std::dec << values.size() << '\n';
        bool first = true;
        for (const auto value : values)
        {
            if (!first) output << ' ';
            first = false;
            output << std::hex << std::setw(8) << std::setfill('0') << std::bit_cast<uint32_t>(value);
        }
        output << '\n';
    };
    bank("query", trace.query); bank("key", trace.key); bank("value", trace.value); bank("output", trace.expected);
    output << "end\n";
}
}

/** @test Recorded native query/KV/page inputs replay byte-exactly through optimized attention. */
TEST(CPUFlashAttentionPaged, RecordedFP32InputsReplayExactly)
{
    if (const char *path = std::getenv("LLAMINAR_RECORD_PAGED_FP32_TRACE"))
    {
        PagedFP32Trace trace;
        trace.query.assign(static_cast<size_t>(trace.queries * trace.heads * trace.dimension), 1.0f);
        trace.key.assign(static_cast<size_t>(trace.tokens * trace.kv_heads * trace.dimension), 0.0f);
        trace.value.resize(trace.key.size());
        for (int token = 0; token < trace.tokens; ++token)
        for (int head = 0; head < trace.kv_heads; ++head)
        {
            const size_t row = static_cast<size_t>(token * trace.kv_heads + head) * trace.dimension;
            trace.key[row] = static_cast<float>(token + head + 1);
            trace.key[row + 1] = -trace.key[row];
            for (int d = 0; d < trace.dimension; ++d)
                trace.value[row + d] = static_cast<float>((token + head + d) % 7 - 3) * 0.125f;
        }
        trace.expected = execute(trace);
        CPUFlashAttentionKernelT<ActivationPrecision::FP32> control;
        std::vector<float> contiguous(trace.query.size());
        ASSERT_TRUE(control.compute_decode(trace.query.data(), trace.key.data(), trace.value.data(),
            contiguous.data(), trace.queries, trace.tokens, trace.heads, trace.kv_heads, trace.dimension, false));
        ASSERT_EQ(std::memcmp(contiguous.data(), trace.expected.data(), contiguous.size() * sizeof(float)), 0);
        std::ofstream output(path);
        ASSERT_TRUE(output.good()); write(output, trace); output.close(); ASSERT_TRUE(output.good());
        std::ifstream saved(path); const auto replay = parse(saved); const auto actual = execute(replay);
        EXPECT_EQ(std::memcmp(actual.data(), replay.expected.data(), actual.size() * sizeof(float)), 0);
        return;
    }
    std::istringstream input(llaminar2::test::pagedFP32AttentionTrace);
    const auto trace = parse(input); const auto actual = execute(trace);
    EXPECT_EQ(std::memcmp(actual.data(), trace.expected.data(), actual.size() * sizeof(float)), 0);
}

/** @test Recorded native inputs replay through partial-tail production and optimized attention without rebaselining. */
TEST(CPUFlashAttentionPaged, RecordedNativeAppendInputsReplayExactly)
{
    if (const char *path = std::getenv("LLAMINAR_RECORD_PAGED_FP32_APPEND_TRACE"))
    {
        // The prior native recording is the numerical oracle, not a new expected
        // stream. Only the explicitly recorded producer/scratch configuration changes.
        std::istringstream original(llaminar2::test::pagedFP32AttentionTrace);
        auto trace = parse(original);
        trace.producer = FP32PageProducer::NativeSeparatedRows;
        const auto observed = execute(trace);
        ASSERT_EQ(observed.size(), trace.expected.size());
        ASSERT_EQ(std::memcmp(observed.data(), trace.expected.data(), observed.size() * sizeof(float)), 0);
        trace.expected = observed;
        std::ofstream output(path);
        ASSERT_TRUE(output.good()); write(output, trace); output.close(); ASSERT_TRUE(output.good());
        std::ifstream captured(path);
        const auto retained = parse(captured);
        const auto repeated = execute(retained);
        EXPECT_EQ(std::memcmp(repeated.data(), retained.expected.data(), repeated.size() * sizeof(float)), 0);
        return;
    }
    std::istringstream input(llaminar2::test::pagedFP32AppendTrace);
    const auto trace = parse(input);
    ASSERT_EQ(trace.producer, FP32PageProducer::NativeSeparatedRows);
    const auto observed = execute(trace);
    EXPECT_EQ(std::memcmp(observed.data(), trace.expected.data(), observed.size() * sizeof(float)), 0);
}

/** @test Replay the frozen operands into one named layer of permuted block frames. */
TEST(CPUFlashAttentionPaged, RecordedOperandsReplayOnNamedLayerOfPackedFrames)
{
    // The numerical oracle, partial extent and frame order are the original
    // recording. Only placement changes: adjacent layers hold distinguishable
    // control values so accidentally reading layer zero cannot pass.
    std::istringstream input(llaminar2::test::pagedFP32AttentionTrace);
    const auto trace = parse(input);
    constexpr std::size_t layers = 3, target = 1;
    using Section = PhysicalPagePool::FrameSection;
    const auto width = static_cast<std::size_t>(trace.kv_heads) * trace.dimension;
    const auto count = trace.frames.size();
    const auto pool_geometry = test::testPool(count,
        test::kvPage(trace.page_tokens, trace.kv_heads, trace.dimension, KVStorageFormat::FP32, layers), 1, count);
    const CPUFP32PagedKVTableGeometry table_geometry{count, 2, 2, trace.page_tokens, count};
    const auto device = DeviceId::cpu();
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    auto grant = pool->tryAdmit(count);
    ASSERT_TRUE(grant);
    std::vector<PhysicalPagePool::FrameHandle> frames;
    for (std::size_t i = 0; i < count; ++i) frames.push_back(grant->assignFrame());
    auto update = table->tryBeginUpdate();
    ASSERT_TRUE(update);
    CPUFP32PagedKVTable::Snapshot prior;
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> kernel;
    std::vector<float> output(trace.expected.size(), -777.f);
    bool consumed_before_commit = false;
    for (std::size_t page = 0; page < count; ++page)
    {
        const auto first = page * trace.page_tokens;
        const auto live = std::min<std::size_t>(trace.page_tokens, trace.tokens - first);
        std::vector<float> packed(live * 2 * width, 0.f);
        auto write = grant->prepareAppend(frames.at(trace.frames.at(page)), live);
        ASSERT_TRUE(write);
        for (std::size_t layer = 0; layer < layers; ++layer)
        {
            for (std::size_t row = 0; row < live; ++row)
            {
                auto *key = packed.data() + row * 2 * width;
                if (layer == target)
                {
                    std::copy_n(trace.key.data() + (first + row) * width, width, key);
                    std::copy_n(trace.value.data() + (first + row) * width, width, key + width);
                }
                else
                {
                    std::fill_n(key, width, 0.f);
                    std::fill_n(key + width, width, static_cast<float>(layer + 5));
                }
            }
            write->copyNext(Section{layer}, std::as_bytes(std::span(packed)));
            if (page + 1 == count && layer == target)
            {
                EXPECT_THROW(write->stagedSection(Section{target + 1}), std::logic_error);
                EXPECT_THROW(write->commit(), std::logic_error);
                const auto staged = write->stagedSection(Section{target});
                const std::span suffix(&staged, 1);
                const auto consume = [&](const CPUFP32PagedKVView &view) {
                    consumed_before_commit = true;
                    EXPECT_TRUE(view.hasStagedRows());
                    EXPECT_EQ(view.rows(), trace.tokens);
                    EXPECT_EQ(view.operandAt(page).rows, 1);
                    EXPECT_EQ(view.operandAt(page).storage.data(), staged.bytes().data());
                    EXPECT_THROW(view.pageAt(page), std::logic_error);
                    return kernel.compute_paged_fp32(trace.query, view, output, trace.queries, trace.heads, false);
                };
                EXPECT_THROW(update->consumeStaged(Section{0}, suffix, trace.kv_heads,
                    trace.dimension, consume), std::invalid_argument);
                EXPECT_FALSE(consumed_before_commit);
                ASSERT_TRUE(update->consumeStaged(Section{target}, suffix, trace.kv_heads,
                    trace.dimension, consume));
                EXPECT_EQ(std::memcmp(output.data(), trace.expected.data(), output.size() * sizeof(float)), 0);
            }
        }
        update->append(CPUFP32KVPage(write->commit(), trace.kv_heads, trace.dimension));
        if (page == 0)
        {
            prior = update->commit();
            update = table->tryBeginUpdate();
            ASSERT_TRUE(update);
            update->retainFullPrefix(prior, 1);
        }
    }
    ASSERT_TRUE(consumed_before_commit);
    auto publication = update->commit();
    prior = {};
    EXPECT_THROW(publication.view(), std::logic_error);
    EXPECT_THROW(publication.view(Section{layers}), std::out_of_range);
    auto reader = publication.tryBorrow();
    ASSERT_TRUE(reader);
    publication = {};
    grant.reset();
    table.reset();
    pool.reset();

    const auto selected = reader->view(Section{target});
    const auto neighbor = reader->view(Section{0});
    ASSERT_EQ(selected.operandAt(1).rows, 1);
    ASSERT_EQ(selected.operandAt(1).storage.size(), 2 * width * sizeof(float));
    ASSERT_EQ(selected.operandAt(0).storage.data() - neighbor.operandAt(0).storage.data(),
        static_cast<std::ptrdiff_t>(target * pool_geometry.page.sections.front().bytes(trace.page_tokens)));
    EXPECT_EQ(selected.pageAt(0).frameIdentity(), neighbor.pageAt(0).frameIdentity());
    EXPECT_EQ(selected.prefix(3).operandAt(0).storage.size(), 3 * 2 * width * sizeof(float));

    std::fill(output.begin(), output.end(), -777.f);
    ASSERT_TRUE(kernel.compute_paged_fp32(trace.query, selected, output, trace.queries, trace.heads, false));
    EXPECT_EQ(std::memcmp(output.data(), trace.expected.data(), output.size() * sizeof(float)), 0);
    ASSERT_TRUE(kernel.compute_paged_fp32(trace.query, neighbor, output, trace.queries, trace.heads, false));
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](float value) { return value == 5.f; }));
}

/** @test Missing state, changed policy/geometry and truncated payloads fail before kernel submission. */
TEST(CPUFlashAttentionPaged, IncompleteRecordedInputsAreRejected)
{
    for (const std::string text : {"", "paged-fp32-v2 empty-zero-generations uniform-zero-score-panel-v1\n",
        "paged-fp32-v1 empty-zero-generations uniform-zero-score-panel-v1\n3 17 4 2 64 16\nframes 2 1 0\nquery 768\n",
        "paged-fp32-v2 empty-zero-generations native-append-half-page-v1\n3 17 4 2 64 16\nframes 2 1 0\nscratch 0 split 8\n",
        "paged-fp32-v2 empty-zero-generations native-append-half-page-v1\n3 17 4 2 64 16\nframes 2 1 0\nscratch 2 split 0\n"})
    {
        std::istringstream input(text);
        EXPECT_THROW(parse(input), std::exception);
    }
}
