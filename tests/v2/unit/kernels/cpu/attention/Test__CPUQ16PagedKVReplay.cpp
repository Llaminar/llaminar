/**
 * @file Test__CPUQ16PagedKVReplay.cpp
 * @brief Restore recorded native Q16_1 operands and compare packed graph stages to ring decode.
 *
 * The trace starts from empty storage, records separate FP32 projection banks
 * and freezes ring-produced output bits for both basis policies. One and three
 * live seats exercise ragged histories, private-tail extension, new blocks and
 * independent same-step decodes. Neither the fixture nor the production path
 * gathers an FP32 KV history.
 */
#include "Q16PagedAttentionTraceData.h"
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/PooledKVAppendStage.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/prefix_cache/PooledPrefixStore.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "kernels/cpu/rotation/ActivationRotation.h"
#include "planning/PagedKVInstance.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"

#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int kDimension = 32;
constexpr int kKVHeads = 2;
constexpr int kQueryHeads = 4;
constexpr int kWidth = kDimension * kKVHeads;
constexpr int kQueryWidth = kDimension * kQueryHeads;
constexpr int kPage = 8;
constexpr int kChunk = 16;
constexpr int kContext = 32;
constexpr int kDecode = 2;
constexpr std::array kPrefixes{3, 8, 11};
constexpr auto kSchema = "paged-q16-v1 empty-zero-generations head-major-ring q16-adaptive-hadamard42";

/** @brief One request's exact projection rows and independent frozen ring outputs. */
struct RecordedSeat
{
    int prefix;
    std::vector<float> q, k, v;
    std::array<std::vector<float>, 2> output;
};
using Recording = std::array<RecordedSeat, kPrefixes.size()>;

/** @brief Fail clearly at the first missing operation receipt. */
void require(bool ok, const char *why)
{
    if (!ok) throw std::logic_error(why);
}

/** @return The live rows of one page. */
int rowsIn(const PooledKVBlockForward::ResidentPrefix &prefix, std::size_t page)
{
    return std::min(prefix.pageTokens(), prefix.rows() - static_cast<int>(page) * prefix.pageTokens());
}

/** @brief Strict FP32 bank reader: no defaulted values, sizes, or partial data. */
std::vector<float> readBank(std::istream &input, const char *name, std::size_t count)
{
    std::string tag;
    std::size_t given;
    if (!(input >> tag >> given) || tag != name || count != given)
        throw std::invalid_argument("Invalid recorded Q16 bank membership");
    std::vector<float> bank(count);
    for (auto &value : bank)
    {
        std::string word;
        if (!(input >> word) || word.size() != 8 || word.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::invalid_argument("Invalid recorded Q16 bank bits");
        value = std::bit_cast<float>(static_cast<std::uint32_t>(std::stoul(word, nullptr, 16)));
    }
    return bank;
}

/** @brief Authenticate original input geometry, lifecycle and both basis policies. */
Recording parse(std::istream &input)
{
    std::string header;
    int dim, kv_heads, query_heads, page, chunk, context, decode, seats;
    if (!std::getline(input, header) || header != kSchema ||
        !(input >> dim >> kv_heads >> query_heads >> page >> chunk >> context >> decode >> seats) ||
        dim != kDimension || kv_heads != kKVHeads || query_heads != kQueryHeads || page != kPage ||
        chunk != kChunk || context != kContext || decode != kDecode || seats != static_cast<int>(kPrefixes.size()))
        throw std::invalid_argument("Incompatible recorded Q16 attention contract");
    Recording result;
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        auto &seat = result[i];
        std::string tag;
        if (!(input >> tag >> seat.prefix) || tag != "prefix" || seat.prefix != kPrefixes[i])
            throw std::invalid_argument("Incompatible recorded Q16 request shape");
        const auto tokens = seat.prefix + kDecode;
        seat.q = readBank(input, "q", tokens * kQueryWidth);
        seat.k = readBank(input, "k", tokens * kWidth);
        seat.v = readBank(input, "v", tokens * kWidth);
        seat.output[0] = readBank(input, "unrotated", tokens * kQueryWidth);
        seat.output[1] = readBank(input, "rotated42", tokens * kQueryWidth);
    }
    std::string end;
    if (!(input >> end) || end != "end" || (input >> end))
        throw std::invalid_argument("Incomplete/trailing recorded Q16 attention state");
    return result;
}

/** @brief Test-only participant using actual CPU KV stage and tensor contracts. */
struct Participant
{
    const DeviceId cpu = DeviceId::cpu();
    MPIContext mpi{0, 1, MPI_COMM_WORLD};
    CPUDeviceContext context{cpu};
    TensorFactory factory{mpi};
    ActivationRotation rotation{kDimension, kDimension, 42};

    /** @brief Build an exact FP32 tensor from a retained test operand bank. */
    auto tensor(std::span<const float> data, int width)
    {
        auto result = factory.createFP32({data.size() / width, static_cast<std::size_t>(width)}, cpu);
        std::memcpy(result->mutable_data(), data.data(), data.size_bytes());
        return result;
    }
};

/** @brief Record or verify serial Q16 ring using the original append and native attention program. */
std::vector<float> runRing(const RecordedSeat &seat, bool rotated)
{
    Participant fx;
    CPURingKVCacheQ16_1 cache(fx.mpi, 1, 1, kContext, kKVHeads, kDimension, fx.cpu,
        KVCacheLayoutMode::HEAD_MAJOR);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> attention;
    std::vector<float> result;
    for (int at = 0; at < seat.prefix + kDecode;)
    {
        const int rows = at == 0 ? seat.prefix : 1;
        auto q = fx.tensor(std::span(seat.q).subspan(at * kQueryWidth, rows * kQueryWidth), kQueryWidth);
        auto k = fx.tensor(std::span(seat.k).subspan(at * kWidth, rows * kWidth), kWidth);
        auto v = fx.tensor(std::span(seat.v).subspan(at * kWidth, rows * kWidth), kWidth);
        auto out = fx.factory.createFP32({static_cast<std::size_t>(rows), kQueryWidth}, fx.cpu);
        KVCacheAppendStage::Params append;
        append.device_id = fx.cpu;
        append.K = k.get();
        append.V = v.get();
        append.kv_cache = &cache;
        append.layer_idx = 0;
        append.seq_idx = 0;
        append.batch_size = 1;
        append.seq_len = append.num_tokens = rows;
        append.head_dim = kDimension;
        append.kv_rotation = rotated ? &fx.rotation : nullptr;
        require(KVCacheAppendStage(append).execute(&fx.context), "Recorded ring append refused");
        const ITensor *key = nullptr, *value = nullptr;
        int visible = 0;
        require(cache.get_kv(0, 0, &key, &value, &visible) && visible == at + rows,
            "Recorded ring extent differs from input frontier");
        if (rotated) fx.rotation.rotate_rows_inplace(q->mutable_data(), rows, kQueryWidth);
        require(attention.compute_tensor(q.get(), key, value, out.get(), 1, rows, visible,
            kQueryHeads, kKVHeads, kDimension, true), "Recorded native ring attention refused");
        if (rotated) fx.rotation.inverse_rotate_rows_inplace(out->mutable_data(), rows, kQueryWidth);
        result.insert(result.end(), out->data(), out->data() + rows * kQueryWidth);
        at += rows;
    }
    return result;
}

/** @brief Materialize one exact Q16 owner and replay the recorded packed graph-stage operations. */
std::vector<std::vector<float>> runPacked(const Recording &trace, int seats, bool rotated,
    const PagedKVTierLimits &tiers)
{
    Participant fx;
    constexpr std::size_t available = 4u << 20;
    const PhysicalMemoryResource resource{0, fx.cpu, available, available};
    const auto plan = test::planServingKV(PhysicalMemoryBOMBuilder(resource).build(), tiers, {kPage, kChunk},
        seats, kContext, 1, kKVHeads, kDimension, KVStorageFormat::Q16_1);
    require(plan.has_value(), "Recorded packed plan refused");
    PhysicalMemoryPlanBuilder admitted;
    admitted.add(resource, PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(admitted.build()), 0);
    auto instance = PagedKVInstance::create(authority, *plan, fx.cpu);
    require(instance && plan->disk.has_value() == tiers.diskEnabled() && authority->rankComplete(), "Packed exact PMA BOM not materialized");
    std::unique_ptr<PooledPrefixStore> disk;
    if (plan->disk)
        disk = std::make_unique<PooledPrefixStore>(PooledPrefixStore::Config{.directory = plan->disk->directory,
            .quota = plan->disk->quota_bytes, .page_bytes = instance->pool().geometry().page.bytes(), .producer = 1, .wakeup = {}});
    const auto *basis = rotated ? &fx.rotation : nullptr;
    std::vector<std::vector<float>> outputs(seats);
    const auto step = [&](int first, int count, int rows, bool prefill) {
        std::vector<float> query;
        std::vector<PooledKVBlockForward *> members;
        int longest = 0;
        for (int i = first; i < first + count; ++i)
        {
            auto &forward = instance->forwardSeat(i);
            const auto &seat = trace[i];
            const int at = forward.position();
            require(forward.prepare(rows), "Recorded packed suffix refused before append");
            query.insert(query.end(), seat.q.begin() + at * kQueryWidth,
                seat.q.begin() + (at + rows) * kQueryWidth);
            longest = std::max(longest, at + rows);
            auto k = fx.tensor(std::span(seat.k).subspan(at * kWidth, rows * kWidth), kWidth);
            auto v = fx.tensor(std::span(seat.v).subspan(at * kWidth, rows * kWidth), kWidth);
            PooledKVAppendStage::Params append;
            append.device_id = fx.cpu;
            append.K = k.get();
            append.V = v.get();
            append.forward = &forward;
            append.layer_idx = 0;
            append.live_rows = rows;
            append.kv_rotation = basis;
            require(PooledKVAppendStage(append).execute(&fx.context), "Recorded packed Q16 append refused");
            members.push_back(&forward);
        }
        auto q = fx.tensor(query, kQueryWidth);
        auto out = fx.factory.createFP32({query.size() / kQueryWidth, kQueryWidth}, fx.cpu);
        AttentionComputeStage::Params attention;
        attention.device_id = fx.cpu;
        attention.Q = q.get();
        attention.output = out.get();
        attention.batch_size = count;
        attention.seq_len = rows;
        attention.kv_len = longest;
        attention.n_heads = kQueryHeads;
        attention.n_kv_heads = kKVHeads;
        attention.head_dim = kDimension;
        attention.causal = true;
        attention.window_size = -1;
        attention.mpi_ctx = &fx.mpi;
        attention.pooled_forwards = members;
        attention.pooled_layer = 0;
        attention.kv_rotation = basis;
        require(AttentionComputeStage(attention).execute(&fx.context), "Recorded packed Q16 attention refused");
        for (int i = 0; i < count; ++i)
        {
            const auto *start = out->data() + i * rows * kQueryWidth;
            outputs[first + i].insert(outputs[first + i].end(), start, start + rows * kQueryWidth);
            members[i]->commit();
            require(members[i]->position() == (prefill ? trace[first + i].prefix :
                static_cast<int>(outputs[first + i].size() / kQueryWidth)), "Packed published frontier mismatch");
        }
    };
    for (int i = 0; i < seats; ++i)
    {
        instance->forwardSeat(i).open(100 + i);
        step(i, 1, trace[i].prefix, true);
        if (disk)
        {
            // Retire the originating seat before reading its pages. Subsequent
            // attention must consume restored native pages, never the old root.
            auto &seat = instance->forwardSeat(i);
            const auto original = seat.retainResidentPrefix(trace[i].prefix);
            require(original && original->format() == KVStorageFormat::Q16_1, "Q16 prompt backing lost its codec");
            std::vector<std::vector<std::byte>> expected;
            std::vector<PooledPrefixStore::Write> writes;
            StoredPrompt prompt;
            prompt.tokens.assign(static_cast<std::size_t>(trace[i].prefix), i + 1);
            for (std::size_t page = 0; page < original->framePages(); ++page)
            {
                auto parts = original->pageBytes(page, rowsIn(*original, page));
                auto &bytes = expected.emplace_back();
                for (const auto &part : parts) bytes.insert(bytes.end(), part.begin(), part.end());
                writes.push_back({disk->allocate(bytes.size()), std::move(parts)});
                prompt.pages.push_back(writes.back().extent);
            }
            const auto finish = [&] { while (disk->busy()) { disk->wait(); (void)disk->poll(); } };
            const auto ok = [](const PooledPrefixStore::Outcome &outcome) { require(outcome.ok(), "Q16 prompt disk transfer failed"); };
            const auto entry = disk->write(std::move(writes), std::move(prompt), ok);
            require(entry.has_value(), "Q16 prompt disk publication refused");
            finish();
            seat.clear();
            seat.open(200 + i);
            auto import = seat.importResident(nullptr, trace[i].prefix);
            require(import.has_value(), "Q16 restore has no frames");
            std::vector<PooledPrefixStore::Read> reads;
            for (std::size_t page = 0; page < import->endPage(); ++page)
                reads.push_back({disk->prompt(*entry).pages[page], import->pageTarget(page)});
            disk->read(std::move(reads), nullptr, ok);
            finish();
            const auto restored = import->commit();
            require(restored && restored->rows() == trace[i].prefix, "Q16 restore changed the prompt frontier");
            for (std::size_t page = 0; page < expected.size(); ++page)
            {
                std::vector<std::byte> bytes;
                for (const auto &part : restored->pageBytes(page, rowsIn(*restored, page))) bytes.insert(bytes.end(), part.begin(), part.end());
                require(bytes == expected[page] && !(restored->frame(page) == original->frame(page)), "Q16 disk payload changed");
            }
            require(seat.attachPrefix(*restored, trace[i].prefix) && seat.position() == trace[i].prefix,
                "Q16 restored prompt did not attach");
            disk->erase(*entry);
        }
    }
    for (int repeat = 0; repeat < kDecode; ++repeat)
        step(0, seats, 1, false);

    auto &source = instance->forwardSeat(0);
    const auto ref = source.publication().ref;
    auto backing = source.retainResidentPrefix(source.position());
    require(backing && backing->format() == KVStorageFormat::Q16_1, "Retained backing lost its codec");
    const auto free = instance->pool().unprotectedFrames();
    for (std::size_t page = 0; page < backing->framePages(); ++page)
    {
        std::vector<std::byte> retained, direct;
        for (const auto part : backing->pageBytes(page, rowsIn(*backing, page))) retained.insert(retained.end(), part.begin(), part.end());
        const auto &live = *source.publication().snapshot.pageAt(page);
        for (std::size_t layer = 0; layer < instance->pool().geometry().page.sections.size(); ++layer)
        {
            const auto all = live.storage(PhysicalPagePool::FrameSection{layer});
            const auto part = all.first(retained.size() / instance->pool().geometry().page.sections.size());
            direct.insert(direct.end(), part.begin(), part.end());
        }
        require(retained == direct, "Q16 backing differs from committed native bytes");
    }
    require(source.publication().ref == ref && backing->rows() == source.position() &&
        instance->pool().unprotectedFrames() == free && authority->rankComplete(),
        "Reading a backing changed the binding, custody or occupancy");
    return outputs;
}

/** @brief Capture exact stimuli and original ring oracle only on explicit recording request. */
void record(std::ostream &output)
{
    output << kSchema << '\n' << kDimension << ' ' << kKVHeads << ' ' << kQueryHeads << ' '
        << kPage << ' ' << kChunk << ' ' << kContext << ' ' << kDecode << ' ' << kPrefixes.size() << '\n';
    std::uint32_t seed = 0xa43b2179;
    const auto makeBank = [&](std::size_t size) {
        std::vector<float> values(size);
        for (auto &value : values)
        {
            seed = 1664525u * seed + 1013904223u;
            value = static_cast<float>(static_cast<int>(seed >> 23) - 256) / 512.0f;
        }
        return values;
    };
    const auto writeBank = [&](const char *name, const std::vector<float> &values) {
        output << name << ' ' << std::dec << values.size() << '\n';
        for (std::size_t i = 0; i < values.size(); ++i)
            output << std::hex << std::setw(8) << std::setfill('0') << std::bit_cast<std::uint32_t>(values[i])
                << (i % 16 == 15 || i + 1 == values.size() ? '\n' : ' ');
    };
    for (const int prefix : kPrefixes)
    {
        const auto rows = prefix + kDecode;
        const RecordedSeat seat{prefix, makeBank(rows * kQueryWidth), makeBank(rows * kWidth), makeBank(rows * kWidth), {}};
        output << "prefix " << std::dec << prefix << '\n';
        writeBank("q", seat.q);
        writeBank("k", seat.k);
        writeBank("v", seat.v);
        writeBank("unrotated", runRing(seat, false));
        writeBank("rotated42", runRing(seat, true));
    }
    output << "end\n";
}
/**
 * @brief Compare a ring's outputs with the recording.
 *
 * The recording comes from an ARM64 machine and holds there byte for byte. The
 * vector kernels of other instruction sets add in another order, so their
 * last bits differ: by 5e-7 of the largest value at most with AVX-512.
 */
void expectRecorded(const std::vector<float> &ring, const std::vector<float> &recorded)
{
    ASSERT_EQ(ring.size(), recorded.size());
#if defined(__aarch64__)
    EXPECT_EQ(std::memcmp(ring.data(), recorded.data(), ring.size() * sizeof(float)), 0);
#else
    float largest = 0.0f, difference = 0.0f;
    for (std::size_t i = 0; i < ring.size(); ++i)
    {
        ASSERT_TRUE(std::isfinite(ring[i])) << i;
        largest = std::max(largest, std::abs(recorded[i]));
        difference = std::max(difference, std::abs(ring[i] - recorded[i]));
    }
    EXPECT_LE(difference, 2e-6f * largest);
#endif
}
} // namespace

/** @test Independent serial Q16 ring and native packed stage agree for both basis policies. */
TEST(CPUQ16PagedKV, RecordedRingBoundariesReplayAtOneAndThreeSeats)
{
    if (const char *path = std::getenv("LLAMINAR_RECORD_PAGED_Q16_TRACE"))
    {
        std::ofstream output(path);
        ASSERT_TRUE(output.good());
        record(output);
        output.close();
        ASSERT_TRUE(output.good());
        return;
    }
    char path[] = "/tmp/llaminar-q16-replay-XXXXXX";
    ASSERT_NE(::mkdtemp(path), nullptr);
    struct Scratch
    {
        std::filesystem::path dir;
        ~Scratch() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } scratch{path};
    std::istringstream input(test::pagedQ16AttentionTrace);
    const auto trace = parse(input);
    for (const bool rotated : {false, true})
    {
        SCOPED_TRACE(rotated);
        std::vector<std::vector<float>> rings;
        for (const auto &seat : trace)
        {
            const auto &ring = rings.emplace_back(runRing(seat, rotated));
            expectRecorded(ring, seat.output[rotated]);
        }
        for (const int seats : {1, 3})
        {
            SCOPED_TRACE(seats);
            // Both retained and disk-restored histories must match the ring of
            // this machine byte for byte, across fresh PMA instances.
            for (const auto &tiers : {PagedKVTierLimits{},
                     PagedKVTierLimits{.disk_cap_bytes = 1u << 20, .disk_dir = path}})
            for (int replay = 0; replay < 2; ++replay)
            {
                SCOPED_TRACE(tiers.diskEnabled());
                const auto packed = runPacked(trace, seats, rotated, tiers);
                for (int i = 0; i < seats; ++i)
                {
                    SCOPED_TRACE(i);
                    const auto &ring = rings[static_cast<std::size_t>(i)];
                    ASSERT_EQ(packed[i].size(), ring.size());
                    EXPECT_EQ(std::memcmp(packed[i].data(), ring.data(), ring.size() * sizeof(float)), 0);
                }
            }
        }
    }
}
} // namespace llaminar2
