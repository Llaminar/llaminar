/**
 * @file Test__ImmutableRowTableNUMA.cpp
 * @brief Actual owned-RAM NUMA placement and pre-read capability rejection.
 *
 * The shared NUMA authority supplies a one-page OS capability control. A private
 * sparse source never enters the page cache before construction. Successful
 * construction is checked through the kernel's physical-page query, independent
 * of the admitted resource identity. Rejection must leave native source pages
 * cold. No GPU, model, payload checksum, page migration or timing gate is used.
 */
#include "loaders/ImmutableRowTable.h"
#include "memory/NUMAAllocator.h"
#include <gtest/gtest.h>
#include "utils/HostPageSize.h"
#include "utils/NUMATopology.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <fcntl.h>
#include <numa.h>
#include <numaif.h>
#include <sched.h>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>

namespace llaminar2::test
{
namespace
{
/** @brief An unread native source with no initial physical file-cache pages. */
class SparseRows final
{
public:
    static constexpr size_t Bytes=32u*1024u*1024u;
    std::string path;
    /** @brief Create only file metadata; native rows are never written or read. */
    SparseRows()
    {
        char pattern[]="/tmp/llaminar-ram-numa-XXXXXX";int fd=::mkstemp(pattern);
        if(fd<0)throw std::runtime_error("cannot create native RAM placement source");
        path=pattern;const auto status=::ftruncate(fd,Bytes);::close(fd);
        if(status){::unlink(path.c_str());throw std::runtime_error("cannot size placement source");}
    }
    /** @brief Retire the fixture after all exact owner and observation mappings. */
    ~SparseRows(){::unlink(path.c_str());}
    /** @return Native F32 page rows, preserving literal zero bytes as live data. */
    ImmutableRowTableSource source() const
    {
        return {.path=path,.tensor_name="fixture.ple.weight",.rows=Bytes/4096,
                .row_elements=1024,.format=GGUFTensorType::F32};
    }
    /** @return Whether the distant native source page remains physically cold. */
    bool cold() const
    {
        int fd=::open(path.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("cannot inspect native source");
        void*view=::mmap(nullptr,Bytes,PROT_READ,MAP_SHARED,fd,0);::close(fd);
        if(view==MAP_FAILED)throw std::runtime_error("cannot map placement observation");
        // mincore requires a page-aligned address and length: probe the last
        // whole host page instead of assuming 4 KiB pages.
        const auto page=llaminar2::hostPageBytes();
        unsigned char resident=0;const auto status=::mincore(static_cast<char*>(view)+Bytes-page,page,&resident);
        ::munmap(view,Bytes);if(status)throw std::runtime_error("cannot query native source residency");
        return !(resident&1u);
    }
};
/** @brief Admit the exact same RAM owner that construction must materialize. */
std::shared_ptr<PhysicalMemoryAuthority> authority(const ImmutableRowTableSource &source,DeviceId device)
{
    const auto policy = ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM,llaminar2::hostPageBytes(),1);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0,.device=device,.total_bytes=1ull<<30,.admission_available_bytes=1ull<<30},
             PhysicalMemoryOwner::ImmutableTableStorage,ImmutableRowTable::physicalBytes(source,policy));
    return std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()),0);
}
/** @brief Preserve the caller's exact thread policy while forcing a contrasting source socket. */
class SourceSocket final
{
    cpu_set_t affinity_{};std::array<unsigned long,16> nodes_{};int mode_=MPOL_DEFAULT;
    bool policy_bound_=false;
public:
    /** @brief Establish an actual source socket, independently from the table's target node. */
    SourceSocket(int cpu,int node)
    {
        if(::sched_getaffinity(0,sizeof(affinity_),&affinity_))
            throw std::runtime_error("cannot capture source socket state");
        // A kernel without NUMA support exposes no memory-policy API; there the
        // source socket is the CPU affinity alone and no policy is bound.
        policy_bound_=::get_mempolicy(&mode_,nodes_.data(),nodes_.size()*64,nullptr,0)==0;
        if(!policy_bound_&&!llaminar2::nonNUMAKernelSingleNode(0))
            throw std::runtime_error("cannot capture source socket state");
        cpu_set_t target;CPU_ZERO(&target);CPU_SET(cpu,&target);
        if(::sched_setaffinity(0,sizeof(target),&target))throw std::runtime_error("cannot bind source CPU");
        if(!policy_bound_)return;
        auto selected=nodes_;selected.fill(0);selected.at(node/64)|=1ul<<(node%64);
        if(::set_mempolicy(MPOL_BIND,selected.data(),selected.size()*64))
        {
            ::sched_setaffinity(0,sizeof(affinity_),&affinity_);
            throw std::runtime_error("cannot bind source memory policy");
        }
    }
    /** @brief Restore exact incoming thread state after the owned table has retired. */
    ~SourceSocket()
    {
        if(policy_bound_)
            ::set_mempolicy(mode_,mode_==MPOL_DEFAULT?nullptr:nodes_.data(),mode_==MPOL_DEFAULT?0:nodes_.size()*64);
        ::sched_setaffinity(0,sizeof(affinity_),&affinity_);
    }
};
/** @brief A kernel-observed anonymous read-only virtual interval. */
struct Range{uintptr_t begin,end;bool operator==(const Range&) const=default;};
/** @return Exact anonymous immutable VMAs; no payload address is inferred from a model role. */
std::vector<Range> immutableAnonymousRanges()
{
    std::ifstream maps("/proc/self/maps");if(!maps)throw std::runtime_error("cannot inspect process mappings");
    std::vector<Range> result;std::string line;
    while(std::getline(maps,line))
    {
        std::istringstream fields(line);std::string interval,permissions,offset,device,inode,path;
        fields>>interval>>permissions>>offset>>device>>inode;std::getline(fields,path);
        if(permissions!="r--p" || path.find_first_not_of(' ')!=std::string::npos)continue;
        const auto dash=interval.find('-');result.push_back({std::stoull(interval.substr(0,dash),nullptr,16),
                                                           std::stoull(interval.substr(dash+1),nullptr,16)});
    }
    return result;
}
/** @return Newly materialized immutable intervals, excluding every pre-existing page. */
std::vector<Range> addedRanges(const std::vector<Range>&before,const std::vector<Range>&after)
{
    std::vector<Range> result;
    for(const auto range:after)
    {
        auto cursor=range.begin;
        for(const auto old:before)
        {
            if(old.end<=cursor || old.begin>=range.end)continue;
            if(old.begin>cursor)result.push_back({cursor,old.begin});
            cursor=std::max(cursor,old.end);
        }
        if(cursor<range.end)result.push_back({cursor,range.end});
    }
    return result;
}

/** @test Actual owned RAM resides on its admitted node even when pread runs elsewhere. */
TEST(ImmutableRowTableNUMA, OwnedRAMIsCertifiedOrRejectedBeforeNativeRead)
{
    auto &numa=NUMAAllocator::instance();
    const int cpu=::sched_getcpu();ASSERT_GE(cpu,0);
    const int source_node=::numa_node_of_cpu(cpu);
    // Explicit NUMA0 and NUMA1 cases share CPU0 accounting and either certify real placement or
    // reject through the same OS authority before reading a fresh source.
    for(const int target:{0,1})
    {
    SCOPED_TRACE(target);SparseRows file;
    const DeviceId device=DeviceId::cpu();
    const auto source=file.source();auto memory=authority(source,device);
    void *control=::mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    ASSERT_NE(control,MAP_FAILED);
    const bool capable=numa.prepareExternalReceiveRangeOnNode(control,4096,target);
    ::munmap(control,4096);
    const auto policy = ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM,llaminar2::hostPageBytes(),1);
    if(!capable)
    {
        EXPECT_THROW(ImmutableRowTable(source,policy,device,memory,ImmutableRowTableHostPlacement::onNode(target)),std::runtime_error);
        EXPECT_TRUE(file.cold());continue;
    }
    SourceSocket placement(cpu,source_node);
    const auto before=immutableAnonymousRanges();
    {
        ImmutableRowTable table(source,policy,device,memory,ImmutableRowTableHostPlacement::onNode(target));
        auto added=addedRanges(before,immutableAnonymousRanges());
        added.erase(std::remove_if(added.begin(),added.end(),[](auto r){return r.end-r.begin!=SparseRows::Bytes;}),added.end());
        ASSERT_EQ(added.size(),1u) << "One exact, separately owned RAM mapping must become immutable";
        for(const auto offset:{size_t{0},SparseRows::Bytes/2,SparseRows::Bytes-4096})
            if(numa.isNUMAAvailable())
                EXPECT_EQ(numa.getNUMANodeForAddress(reinterpret_cast<void*>(added[0].begin+offset)),target);
            else
                // Kernel without NUMA support: the address-to-node query is
                // unobservable; the single implicit node owns every page, which
                // the capability probe above already certified.
                EXPECT_EQ(numa.getNUMANodeForAddress(reinterpret_cast<void*>(added[0].begin+offset)),-1);
        EXPECT_EQ(table.hostDevice(),device);
        EXPECT_EQ(memory->claimedBytes(device,PhysicalMemoryOwner::ImmutableTableStorage,
                  PhysicalMemoryMaterializationKind::NewAllocation),SparseRows::Bytes);
    }
    EXPECT_EQ(memory->claimedBytes(device,PhysicalMemoryOwner::ImmutableTableStorage,
              PhysicalMemoryMaterializationKind::NewAllocation),0u);
    }
}

/** @test A table over two nodes is one range for its reader. Each part lies on its node, and the reader claims only its own. */
TEST(ImmutableRowTableNUMA, LentPartLiesOnItsNodeAndIsNotClaimedByTheReader)
{
    auto &numa=NUMAAllocator::instance();
    void *control=::mmap(nullptr,llaminar2::hostPageBytes(),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    ASSERT_NE(control,MAP_FAILED);
    const bool capable=numa.isNUMAAvailable() && numa.prepareExternalReceiveRangeOnNode(control,llaminar2::hostPageBytes(),0) &&
        numa.prepareExternalReceiveRangeOnNode(control,llaminar2::hostPageBytes(),1);
    ::munmap(control,llaminar2::hostPageBytes());
    if(!capable)GTEST_SKIP()<<"this process cannot place memory on two nodes";
    SparseRows file;
    for(const std::uint32_t row:{0u,5000u,8191u})
    {
        std::fstream native(file.path,std::ios::in|std::ios::out|std::ios::binary);
        native.seekp(static_cast<std::streamoff>(row)*4096);
        native.write(reinterpret_cast<const char*>(&row),sizeof(row));
    }
    const DeviceId device=DeviceId::cpu();const auto source=file.source();auto memory=authority(source,device);
    const auto policy=ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM,llaminar2::hostPageBytes(),1);
    constexpr std::size_t lent=SparseRows::Bytes/4;
    const auto placed=ImmutableRowTableHostPlacement::onNode(0).withLentParts({{.world_rank=1,.node=1,.bytes=lent}});
    const auto before=immutableAnonymousRanges();
    {
        ImmutableRowTable table(source,policy,device,memory,placed);
        auto added=addedRanges(before,immutableAnonymousRanges());
        // The kernel may list the two parts as one or as two neighbours.
        std::sort(added.begin(),added.end(),[](auto a,auto b){return a.begin<b.begin;});
        std::uintptr_t begin=0;
        for(std::size_t i=0;i<added.size()&&!begin;++i)
        {
            auto end=added[i].end;
            for(std::size_t j=i+1;j<added.size()&&added[j].begin==end;++j)end=added[j].end;
            if(end-added[i].begin==SparseRows::Bytes)begin=added[i].begin;
        }
        ASSERT_NE(begin,0u);
        const auto cut=SparseRows::Bytes-lent;
        for(const auto &[offset,node]:{std::pair{std::size_t{0},0},{cut-4096,0},{cut,1},{SparseRows::Bytes-4096,1}})
            EXPECT_EQ(numa.getNUMANodeForAddress(reinterpret_cast<void*>(begin+offset)),node)<<offset;
        EXPECT_EQ(memory->claimedBytes(device,PhysicalMemoryOwner::ImmutableTableStorage,PhysicalMemoryMaterializationKind::NewAllocation),cut);
        std::vector<std::byte> rows(3*4096);
        const std::array<std::int64_t,3> ids{8191,0,5000};
        table.gather(ids,rows);
        for(std::size_t i=0;i<ids.size();++i)
        {
            std::uint32_t value;std::memcpy(&value,rows.data()+i*4096,sizeof(value));
            EXPECT_EQ(value,static_cast<std::uint32_t>(ids[i]));
        }
    }
    EXPECT_THROW((ImmutableRowTable(source,ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::MemoryMapped,1u<<20,1),device,memory,placed)),std::invalid_argument);
    using Placement=ImmutableRowTableHostPlacement;
    EXPECT_THROW((void)Placement::taskPolicy().withLentParts({{1,1,lent}}),std::invalid_argument);
    for(const auto &bad:std::vector<std::vector<Placement::LentPart>>{{{1,0,lent}},{{1,1,0}},{{-1,1,lent}},{{1,1,lent},{2,1,lent}}})
        EXPECT_THROW((void)Placement::onNode(0).withLentParts(bad),std::invalid_argument);
    EXPECT_THROW((void)placed.homeBytes(lent-1),std::invalid_argument);
}

/** @test A fictitious RAM node cannot cause native source reads or retain its lease. */
TEST(ImmutableRowTableNUMA, InvalidOwnedNodeRejectsBeforeReadingPayload)
{
    SparseRows file;const auto source=file.source();const DeviceId device=DeviceId::cpu();
    auto memory=authority(source,device);
    EXPECT_THROW(ImmutableRowTable(source,ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM,llaminar2::hostPageBytes(),1),device,memory,ImmutableRowTableHostPlacement::onNode(INT_MAX)),std::runtime_error);
    EXPECT_TRUE(file.cold());
    EXPECT_EQ(memory->claimedBytes(device,PhysicalMemoryOwner::ImmutableTableStorage,
              PhysicalMemoryMaterializationKind::NewAllocation),0u);
}

/** @return Whether the mapping containing @p address carries the kernel's huge-page advice flag. */
bool carriesHugePageAdvice(uintptr_t address)
{
    std::ifstream smaps("/proc/self/smaps");if(!smaps)throw std::runtime_error("cannot inspect mapping flags");
    std::string line;bool selected=false;
    while(std::getline(smaps,line))
    {
        std::istringstream fields(line);std::string first;fields>>first;
        const auto dash=first.find('-');
        if(dash!=std::string::npos && first.back()!=':')
            selected=std::stoull(first.substr(0,dash),nullptr,16)<=address &&
                     address<std::stoull(first.substr(dash+1),nullptr,16);
        else if(selected && first=="VmFlags:")
        {
            for(std::string flag;fields>>flag;)if(flag=="hg")return true;
            return false;
        }
    }
    throw std::runtime_error("mapping flags are not observable");
}

/**
 * @test An exact-node table must not request huge pages; a task-policy table must.
 *
 * A hinted fault may leave the bound node when it has no free huge page. The
 * advice flag is checked instead of page placement, so the result does not
 * depend on how much memory happens to be free.
 */
TEST(ImmutableRowTableNUMA, OnlyTaskPolicyRequestsHugePages)
{
    const auto page=llaminar2::hostPageBytes();
    void *control=::mmap(nullptr,page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    ASSERT_NE(control,MAP_FAILED);
    const bool advice_supported=::madvise(control,page,MADV_HUGEPAGE)==0;
    ::munmap(control,page);
    if(!advice_supported)GTEST_SKIP()<<"kernel has no transparent huge pages";
    const int node=::numa_node_of_cpu(::sched_getcpu());
    if(node<0)GTEST_SKIP()<<"kernel exposes no NUMA node";
    SparseRows file;const auto source=file.source();const DeviceId device=DeviceId::cpu();
    auto memory=authority(source,device);
    const auto policy=ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM,page,1);
    for(const bool exact:{true,false})
    {
        SCOPED_TRACE(exact?"exact node":"task policy");
        const auto before=immutableAnonymousRanges();
        ImmutableRowTable table(source,policy,device,memory,
            exact?ImmutableRowTableHostPlacement::onNode(node):ImmutableRowTableHostPlacement::taskPolicy());
        auto added=addedRanges(before,immutableAnonymousRanges());
        added.erase(std::remove_if(added.begin(),added.end(),[](auto r){return r.end-r.begin!=SparseRows::Bytes;}),added.end());
        ASSERT_EQ(added.size(),1u);
        EXPECT_EQ(carriesHugePageAdvice(added[0].begin),!exact);
    }
}

/** @test Parallel RAM materialization (>32 MiB) preserves exact bytes across worker chunks and NUMA placement. */
TEST(ImmutableRowTableNUMA, ParallelLargeRAMTablePreservesEveryByteAcrossWorkers)
{
    constexpr size_t kRowBytes = 4096u;
    constexpr size_t kRows = 12288u; // 48 MiB -> spans 3 x 16 MiB parallel pread chunks
    constexpr size_t kTotalBytes = kRows * kRowBytes;
    char pattern[] = "/tmp/llaminar-ram-parallel-XXXXXX";
    const int fd = ::mkstemp(pattern);
    ASSERT_GE(fd, 0);
    const std::string path = pattern;
    struct UnlinkGuard
    {
        std::string p;
        ~UnlinkGuard() { ::unlink(p.c_str()); }
    } unlink_guard{path};

    // Write distinct deterministic header/tail words at every row across all chunks.
    ASSERT_EQ(::ftruncate(fd, static_cast<off_t>(kTotalBytes)), 0);
    const std::array<size_t, 8> probe_rows = {0u, 1u, 4095u, 4096u, 8191u, 8192u, 10000u, kRows - 1u};
    for (const size_t row : probe_rows)
    {
        std::array<uint32_t, 1024> buf{};
        for (size_t i = 0; i < buf.size(); ++i)
            buf[i] = static_cast<uint32_t>((row + 1u) * 2654435761u ^ (i * 40503u));
        const ssize_t written = ::pwrite(fd, buf.data(), kRowBytes, static_cast<off_t>(row * kRowBytes));
        ASSERT_EQ(written, static_cast<ssize_t>(kRowBytes));
    }
    ::close(fd);

    const ImmutableRowTableSource source{
        .path = path,
        .tensor_name = "fixture.parallel_ple.weight",
        .rows = kRows,
        .row_elements = 1024u,
        .format = GGUFTensorType::F32};
    const DeviceId device = DeviceId::cpu();
    auto memory = authority(source, device);
    const auto policy = ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM, 4096, 1);

    auto &numa = NUMAAllocator::instance();
    const int cpu = ::sched_getcpu();
    ASSERT_GE(cpu, 0);
    const int target = ::numa_node_of_cpu(cpu);
    void *probe = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(probe, MAP_FAILED);
    const bool capable = numa.prepareExternalReceiveRangeOnNode(probe, 4096, target);
    ::munmap(probe, 4096);
    const auto host_placement = capable
        ? ImmutableRowTableHostPlacement::onNode(target)
        : ImmutableRowTableHostPlacement::taskPolicy();

    ImmutableRowTable table(source, policy, device, memory, host_placement);
    std::vector<int64_t> ids;
    ids.reserve(probe_rows.size());
    for (const size_t row : probe_rows)
        ids.push_back(static_cast<int64_t>(row));
    std::vector<std::byte> gathered(ids.size() * kRowBytes, std::byte{0xAA});
    table.gather(ids, gathered);

    for (size_t k = 0; k < probe_rows.size(); ++k)
    {
        const size_t row = probe_rows[k];
        std::array<uint32_t, 1024> expected{};
        for (size_t i = 0; i < expected.size(); ++i)
            expected[i] = static_cast<uint32_t>((row + 1u) * 2654435761u ^ (i * 40503u));
        EXPECT_EQ(std::memcmp(gathered.data() + k * kRowBytes, expected.data(), kRowBytes), 0)
            << "Mismatch on row " << row;
    }
}
} // namespace
} // namespace llaminar2::test
