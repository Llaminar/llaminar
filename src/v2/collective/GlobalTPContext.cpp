/**
 * @file GlobalTPContext.cpp
 * @brief Implementation of GLOBAL tensor parallelism context
 *
 * Provides concrete implementation of IGlobalTPContext for managing
 * tensor parallelism across multiple MPI ranks using UPI/MPI.
 * Parent rank numbers and the resolved local CPU endpoint are construction
 * inputs. Neither a WORLD query nor a fabricated CPU node supplies identity.
 * Replicated CPU prefill uses original packet/source authority for live-size
 * transport choice without adding a count exchange or changing generic gathers.
 *
 * @author David Sanftenberg
 * @date February 2026
 */

#include "GlobalTPContext.h"
#include "backends/ShmemSpinBackend.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "CollectiveTimeoutPolicy.h"
#include "DeviceGroup.h"
#include "backends/ShmemSpinBackend.h"
#include "execution/runner/RankInitializationLifecycle.h"
#include "execution/moe/ExpertShardSourceSelection.h"
#include "execution/moe/MoEOverlaySparseCollective.h"
#include "../tensors/Tensors.h"
#include "../utils/DebugEnv.h"
#include "../utils/Logger.h"
#include "../utils/NodeDetection.h"
#include <chrono>
#include <cstring>
#include <mpi.h>
#include <thread>
#include <utility>
#include <algorithm>
#include <limits>
#include <set>

namespace llaminar2
{
    namespace
    {
        /** Fixed tag on the communicator reserved solely for rooted publication. */
        constexpr int kRootedPublicationTag = 0;

        /**
         * @brief Actively progress one MPI collective with the standard fatal timeout.
         *
         * Same-node Open MPI commonly relies on the calling thread to progress
         * segmented collectives. Sleeping here can add one scheduler quantum per
         * segment, so the loop deliberately drives `MPI_Test` continuously. A
         * timeout makes communicator ordering unknowable and therefore aborts the
         * job instead of returning control to an inference path that could limp on.
         *
         * @param request Live nonblocking MPI request.
         * @param operation Human-readable operation identity.
         * @param domain_id Tensor-parallel domain identifier.
         * @param domain_rank Rank within the domain.
         * @param domain_size Number of participants.
         * @param payload_elements Logical FP32 payload elements for diagnostics.
         * @return true when MPI reports successful completion.
         */
        bool waitForGlobalTPCollective(
            MPI_Request &request,
            const std::string &operation,
            int domain_id,
            int domain_rank,
            int domain_size,
            size_t payload_elements)
        {
            const int timeout_ms =
                collective_timeout_policy::effectiveCollectTimeoutMs(
                    debugEnv().tp_collect_timeout_ms);
            const auto deadline =
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(timeout_ms);
            int complete = 0;
            int result = MPI_SUCCESS;
            while (!complete)
            {
                result = MPI_Test(&request, &complete, MPI_STATUS_IGNORE);
                if (result != MPI_SUCCESS || complete)
                    break;
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    LOG_ERROR("GlobalTPContext " << operation
                              << " timed out after " << timeout_ms
                              << "ms; domain=" << domain_id
                              << " rank=" << domain_rank << "/" << domain_size
                              << " payload_elements=" << payload_elements
                              << "; aborting MPI job because collective order is indeterminate");
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return false;
                }
            }
            if (result != MPI_SUCCESS)
            {
                LOG_ERROR("GlobalTPContext " << operation
                          << " failed with MPI code " << result
                          << " domain=" << domain_id
                          << " rank=" << domain_rank << "/" << domain_size);
                return false;
            }
            return true;
        }

        /**
         * @brief Actively progress a preallocated set of MPI requests together.
         *
         * Root posts every packed-route receive before waiting.  Testing the set
         * as one transaction gives all peers equal progress and applies one
         * standard timeout to the protocol, rather than accidentally granting a
         * separate timeout window to every participant.
         *
         * @param requests Persistent request array; null entries are permitted.
         * @param request_count Number of entries in `requests`.
         * @param operation Human-readable operation identity.
         * @param domain_id Tensor-parallel domain identifier.
         * @param domain_rank Rank within the domain.
         * @param domain_size Number of participants.
         * @param payload_elements Total FP32 payload elements for diagnostics.
         * @return true only when every request completes successfully.
         */
        bool waitForGlobalTPRequests(
            MPI_Request *requests,
            int request_count,
            const char *operation,
            int domain_id,
            int domain_rank,
            int domain_size,
            size_t payload_elements)
        {
            const int timeout_ms =
                collective_timeout_policy::effectiveCollectTimeoutMs(
                    debugEnv().tp_collect_timeout_ms);
            const auto deadline =
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(timeout_ms);
            int complete = 0;
            int result = MPI_SUCCESS;
            while (!complete)
            {
                result = MPI_Testall(
                    request_count,
                    requests,
                    &complete,
                    MPI_STATUSES_IGNORE);
                if (result != MPI_SUCCESS || complete)
                    break;
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    LOG_ERROR("GlobalTPContext " << operation
                              << " timed out after " << timeout_ms
                              << "ms; domain=" << domain_id
                              << " rank=" << domain_rank << "/" << domain_size
                              << " payload_elements=" << payload_elements
                              << "; aborting MPI job because message ownership is indeterminate");
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return false;
                }
            }
            if (result != MPI_SUCCESS)
            {
                LOG_ERROR("GlobalTPContext " << operation
                          << " failed with MPI code " << result
                          << " domain=" << domain_id
                          << " rank=" << domain_rank << "/" << domain_size);
                return false;
            }
            return true;
        }
    } // namespace

    // =============================================================================
    // Private Constructor
    // =============================================================================

    GlobalTPContext::GlobalTPContext(
        MPI_Comm domain_comm,
        int domain_id,
        int my_rank_in_domain,
        int domain_size,
        std::vector<int> world_ranks,
        bool owns_communicator,
        CollectiveBackendType backend_type,
        std::vector<int> node_ids,
        std::optional<GlobalDeviceAddress> local_device,
        std::shared_ptr<PhysicalMemoryAuthority> original_memory)
        : domain_comm_(domain_comm),
          rooted_publication_comm_(MPI_COMM_NULL),
          domain_id_(domain_id),
          my_rank_in_domain_(my_rank_in_domain),
          domain_size_(domain_size),
          world_ranks_(std::move(world_ranks)),
          local_device_(std::move(local_device)),
          node_ids_(std::move(node_ids)),
          all_same_node_(false),
          node_count_(0),
          owns_communicator_(owns_communicator),
          backend_type_(backend_type),
          backend_(nullptr),
          rooted_record_requests_(
              static_cast<size_t>(std::max(0, domain_size)),
              MPI_REQUEST_NULL),
          rooted_record_source_seen_(
              static_cast<size_t>(std::max(0, domain_size)),
              uint8_t{0})
    {
        /*
         * Point-to-point tags are scoped by communicator.  Duplicating once at
         * setup makes it impossible for packed publication to match the generic
         * send/receive API's tag zero, even if future orchestration overlaps the
         * two protocols.  A failed duplication leaves no valid execution
         * topology, so abort instead of silently sharing the domain lane.
         */
        if (domain_comm_ != MPI_COMM_NULL && domain_size_ > 1)
        {
            const int duplicate_result =
                MPI_Comm_dup(domain_comm_, &rooted_publication_comm_);
            if (duplicate_result != MPI_SUCCESS ||
                rooted_publication_comm_ == MPI_COMM_NULL)
            {
                LOG_ERROR("GlobalTPContext failed to create the private rooted "
                          "publication communicator for domain "
                          << domain_id_ << " rank " << my_rank_in_domain_
                          << "/" << domain_size_
                          << " MPI code=" << duplicate_result);
                requestAbort();
                return;
            }
        }

        // Auto-detect node IDs if not provided
        if (node_ids_.empty() && domain_comm_ != MPI_COMM_NULL)
        {
            detectNodeIds();
        }

        // Compute cached node topology fields
        if (!node_ids_.empty())
        {
            std::set<int> unique_nodes(node_ids_.begin(), node_ids_.end());
            node_count_ = static_cast<int>(unique_nodes.size());
            all_same_node_ = (node_count_ == 1);
        }
        else
        {
            // No node info available (e.g., null communicator)
            node_count_ = domain_size_;
            all_same_node_ = (domain_size_ <= 1);
        }
        // Create collective backend. Same-node UPI domains use ShmemSpin as an
        // opportunistic fast path for supported allreduces, while retaining UPI
        // as the fallback backend for unsupported collectives and init failures.
        if (domain_comm_ != MPI_COMM_NULL)
        {
            // Build the device group (needed by both backends)
            DeviceGroup group;
            group.name = "global_tp_domain_" + std::to_string(domain_id);
            group.scope = CollectiveScope::LOCAL; // Cross-socket on same node
            for (int i = 0; i < domain_size_; ++i)
            {
                group.devices.push_back(DeviceId::cpu());
            }

            CollectiveBackendType effective_backend = backend_type_;
            if (effective_backend == CollectiveBackendType::AUTO)
                effective_backend = CollectiveBackendType::UPI;

            auto create_upi_backend = [&]() -> std::unique_ptr<ICollectiveBackend>
            {
                auto upi = std::make_unique<UPICollectiveBackend>(domain_comm_, nullptr);
                if (!upi->initialize(group))
                {
                    LOG_ERROR("GlobalTPContext: Failed to initialize UPICollectiveBackend for domain "
                              << domain_id_ << " requested_backend="
                              << collectiveBackendTypeToString(backend_type_)
                              << " error=" << upi->lastError());
                    return nullptr;
                }
                return upi;
            };

            if (effective_backend == CollectiveBackendType::UPI && all_same_node_ && domain_size_ > 1)
            {
                backend_type_ = effective_backend;
                auto upi_fallback = std::make_unique<UPICollectiveBackend>(domain_comm_, nullptr);
                auto shmem = std::make_unique<ShmemSpinBackend>(
                    domain_id_, my_rank_in_domain_, std::move(upi_fallback),original_memory);

                if (shmem->initialize(group))
                {
                    backend_ = std::move(shmem);
                    LOG_DEBUG("GlobalTPContext: Using ShmemSpinBackend for domain " << domain_id_
                                                                                    << " (same-node UPI fast path, domain_size="
                                                                                    << domain_size_ << ")");
                }
                else
                {
                    if(original_memory)throw std::runtime_error("Admitted CPU expert domain failed its selected SharedSpin construction: "+shmem->lastError());
                    LOG_WARN("GlobalTPContext: ShmemSpinBackend unavailable for domain " << domain_id_
                                                                                         << "; falling back to UPI (error="
                                                                                         << shmem->lastError() << ")");
                    backend_ = create_upi_backend();
                }
            }
            else if (effective_backend == CollectiveBackendType::UPI ||
                     effective_backend == CollectiveBackendType::MPI)
            {
                backend_type_ = effective_backend;
                backend_ = create_upi_backend();
                if (backend_)
                {
                    LOG_DEBUG("GlobalTPContext: Using UPICollectiveBackend for domain " << domain_id_
                                                                                        << " (domain_size=" << domain_size_
                                                                                        << ", all_same_node=" << all_same_node_
                                                                                        << ", requested_backend="
                                                                                        << collectiveBackendTypeToString(backend_type_) << ")");
                }
            }
            else
            {
                LOG_ERROR("GlobalTPContext: Unsupported backend "
                          << collectiveBackendTypeToString(backend_type_)
                          << " for CPU cross-rank GlobalTP domain " << domain_id_);
            }

            if (backend_)
            {
                LOG_DEBUG("GlobalTPContext: Created for domain " << domain_id_
                                                                 << " with rank " << my_rank_in_domain_
                                                                 << "/" << domain_size_
                                                                 << " (owns_comm=" << owns_communicator_
                                                                 << ", all_same_node=" << all_same_node_
                                                                 << ", node_count=" << node_count_
                                                                 << ", backend=" << backend_->name() << ")");
            }
        }
    }

    // =============================================================================
    // Factory Methods
    // =============================================================================

    std::unique_ptr<GlobalTPContext> GlobalTPContext::createWithSplit(MPI_Comm base,int id,int color,
        int key,std::optional<GlobalDeviceAddress> local,const std::string& hostfile,CollectiveBackendType backend) {
        return createWithSplitImpl(base,id,color,key,std::move(local),hostfile,backend,{});
    }

    std::shared_ptr<GlobalTPContext> GlobalTPContext::createAdmittedCPUExpertDomain(MPI_Comm base,
        const NativeCPUCollectiveProgram& program,
        std::variant<NativeCPUCollectiveProgram::DomainUse,NativeCPUCollectiveProgram::ProcessUse> use) {
        if(base==MPI_COMM_NULL)throw std::invalid_argument("CPU expert domain requires its original parent communicator");
        int rank=-1;MPI_Comm_rank(base,&rank);
        const auto members=program.participants();
        const auto member=std::find_if(members.begin(),members.end(),[&](const auto& p){return p.world_rank==rank;});
        const bool included=member!=members.end();
        const auto ready=RankInitializationLifecycle::execute({0,"cpu_expert_domain_original_commitment"},[&]{
            const bool original=std::visit([&](const auto& scope) {
                return scope.originalWorldRank()==rank && scope.program()==program;
            },use);
            return original && (included?std::holds_alternative<NativeCPUCollectiveProgram::DomainUse>(use):
                std::holds_alternative<NativeCPUCollectiveProgram::ProcessUse>(use));
        },[&](auto identity,auto outcome){return MPIRankInitializationConsensus::reach(base,identity,outcome);});
        if(!ready.succeeded())throw std::invalid_argument(ready.diagnostic("CPU expert domain admission"));
        const auto memory=std::visit([](const auto& scope){return scope.originalMemory();},use);
        std::visit([](auto& scope){scope.beginNative();},use);
        try {
            auto original=createWithSplitImpl(base,program.domainId(),included?0:MPI_UNDEFINED,
                included?static_cast<int>(member-members.begin()):0,
                included?std::optional{member->address}:std::nullopt,"",program.backend(),included?memory:std::shared_ptr<PhysicalMemoryAuthority>{});
            if(!included) {
                std::get<NativeCPUCollectiveProgram::ProcessUse>(use).retireAfterNativeSplit();
                return {};
            }
            if(!original || !original->backend_ ||
               (!original->all_same_node_ && program.backend()!=CollectiveBackendType::MPI) ||
               original->world_ranks_.size()!=members.size())throw std::runtime_error("CPU expert domain lost original native membership/backend");
            for(size_t i=0;i<members.size();++i)if(original->world_ranks_[i]!=members[i].world_rank)
                throw std::runtime_error("CPU expert domain reordered original members");
            original->cpu_program_use_.emplace(std::move(std::get<NativeCPUCollectiveProgram::DomainUse>(use)));
            auto retained=std::shared_ptr<GlobalTPContext>(std::move(original));
            retained->original_cpu_owner_=retained;
            retained->original_cpu_parent_=base;
            return retained;
        } catch(...) {
            // A failed native collective construction cannot publish reusable
            // duties or let another member continue a mismatched constructor.
            MPI_Abort(base,1);std::terminate();
        }
    }

    bool GlobalTPContext::authenticatesOriginalCPUExpertBorrow(const std::shared_ptr<IGlobalTPContext>& borrower) const noexcept {
        return borrower.get()==this && cpu_program_use_ && !cpu_program_retired_ && backend_ && domain_comm_!=MPI_COMM_NULL &&
            !original_cpu_owner_.owner_before(borrower) && !borrower.owner_before(original_cpu_owner_);
    }

    bool GlobalTPContext::authenticatesOriginalCPUExpertBorrow(
        const std::shared_ptr<IGlobalTPContext>& borrower, MPI_Comm parent) const noexcept
    {
        return parent != MPI_COMM_NULL && parent == original_cpu_parent_ &&
            authenticatesOriginalCPUExpertBorrow(borrower);
    }

    bool GlobalTPContext::retireOriginalCPUExpertDomain() {
        if(cpu_program_retired_)return true;
        if(!cpu_program_use_)throw std::logic_error("Ordinary CPU domain has no admitted expert retirement duty");
        if(original_cpu_owner_.use_count()!=1)
            throw std::logic_error("CPU expert domain cannot retire while original graph/worker/completion borrowers remain");
        for(const auto request:rooted_record_requests_)if(request!=MPI_REQUEST_NULL)
            throw std::logic_error("CPU expert domain still owns a live original native request");
        auto* shared=dynamic_cast<ShmemSpinBackend*>(backend_.get());
        if(shared && !shared->closeOriginalExpertMapping()) {
            MPI_Abort(domain_comm_,1);std::terminate();
        }
        // Existing original-domain bounded MPI control is the terminal
        // acknowledgement: every member reaches it only AFTER local unmap.
        MPI_Request retired=MPI_REQUEST_NULL;
        if(MPI_Ibarrier(domain_comm_,&retired)!=MPI_SUCCESS ||
           !waitForGlobalTPCollective(retired,"cpu_expert_terminal_unmap",domain_id_,my_rank_in_domain_,domain_size_,0)) {
            MPI_Abort(domain_comm_,1);std::terminate();
        }
        if(shared)shared->retireOriginalExpertBacking();
        backend_.reset();
        if(rooted_publication_comm_!=MPI_COMM_NULL && MPI_Comm_free(&rooted_publication_comm_)!=MPI_SUCCESS) {
            MPI_Abort(domain_comm_,1);std::terminate();
        }
        if(owns_communicator_ && domain_comm_!=MPI_COMM_NULL && MPI_Comm_free(&domain_comm_)!=MPI_SUCCESS)std::terminate();
        cpu_program_use_->retireAfterNativeDestruction();
        cpu_program_use_.reset();cpu_program_retired_=true;
        abort_requested_.store(true,std::memory_order_release);
        return true;
    }

    std::unique_ptr<GlobalTPContext> GlobalTPContext::createWithSplitImpl(
        MPI_Comm base_comm,
        int domain_id,
        int color,
        int key,
        std::optional<GlobalDeviceAddress> local_device,
        const std::string &hostfile_path,
        CollectiveBackendType backend_type,std::shared_ptr<PhysicalMemoryAuthority> original_memory)
    {
        if (base_comm == MPI_COMM_NULL)
        {
            LOG_ERROR("GlobalTPContext::createWithSplit - base_comm is null");
            return nullptr;
        }

        // Reject asymmetric unresolved endpoints collectively before any peer
        // enters the split. Rank IDs must never supply a NUMA/device address.
        const auto ready = RankInitializationLifecycle::execute(
            {0, "global_tp_endpoint_binding"}, [&] {
                return color == MPI_UNDEFINED ? !local_device.has_value()
                    : local_device && local_device->isCPU() && local_device->numa_node >= 0;
            }, [&](auto identity, auto outcome) {
                return MPIRankInitializationConsensus::reach(base_comm, identity, outcome);
            });
        if (!ready.succeeded())
            throw std::invalid_argument(ready.diagnostic("GlobalTP admission"));

        // Create new communicator via MPI_Comm_split
        MPI_Comm new_comm;
        int err = MPI_Comm_split(base_comm, color, key, &new_comm);
        if (err != MPI_SUCCESS)
        {
            LOG_ERROR("GlobalTPContext::createWithSplit - MPI_Comm_split failed with error " << err);
            return nullptr;
        }

        // Non-participant: color == MPI_UNDEFINED produces MPI_COMM_NULL.
        // Return nullptr gracefully so the caller knows this rank is not in the domain.
        if (new_comm == MPI_COMM_NULL)
        {
            LOG_DEBUG("GlobalTPContext::createWithSplit - rank excluded from domain " << domain_id
                                                                                      << " (color=MPI_UNDEFINED)");
            return nullptr;
        }

        // Get our position in the new domain communicator
        int my_rank, domain_size;
        MPI_Comm_rank(new_comm, &my_rank);
        MPI_Comm_size(new_comm, &domain_size);

        // Get our world rank from the base communicator
        int my_base_rank;
        MPI_Comm_rank(base_comm, &my_base_rank);

        // Gather all base_comm ranks that are in this domain
        // This gives us the "world ranks" relative to base_comm
        std::vector<int> world_ranks(domain_size);
        MPI_Allgather(&my_base_rank, 1, MPI_INT,
                      world_ranks.data(), 1, MPI_INT,
                      new_comm);

        LOG_DEBUG("GlobalTPContext::createWithSplit - Created domain " << domain_id
                                                                       << " with color=" << color << ", key=" << key
                                                                       << ", size=" << domain_size);

        // MPI shared-memory membership owns physical node IDs; hostfile names
        // are launch provenance and cannot invent a second physical node map.
        // Doing this here (before constructor) means we pass node_ids directly,
        // and the constructor skips detectNodeIds() since node_ids will be non-empty.
        auto detection = NodeDetection::detect(new_comm, hostfile_path);

        // Create context - we own the communicator since we created it
        return std::unique_ptr<GlobalTPContext>(new GlobalTPContext(
            new_comm,
            domain_id,
            my_rank,
            domain_size,
            std::move(world_ranks),
            true, // owns_communicator = true (we created it)
            backend_type,
            std::move(detection.node_ids), std::move(local_device),std::move(original_memory)));
    }

    std::unique_ptr<GlobalTPContext> GlobalTPContext::createForTest(
        MPI_Comm comm,
        int domain_id,
        std::vector<int> world_ranks,
        std::vector<int> node_ids,
        CollectiveBackendType backend_type)
    {
        if (comm == MPI_COMM_NULL)
        {
            LOG_ERROR("GlobalTPContext::createForTest - communicator is null");
            return nullptr;
        }

        // Get rank and size from the communicator
        int my_rank, domain_size;
        MPI_Comm_rank(comm, &my_rank);
        MPI_Comm_size(comm, &domain_size);

        // Validate world_ranks size
        if (static_cast<int>(world_ranks.size()) != domain_size)
        {
            LOG_WARN("GlobalTPContext::createForTest - world_ranks size (" << world_ranks.size()
                                                                           << ") differs from comm size (" << domain_size << ")");
        }

        LOG_DEBUG("GlobalTPContext::createForTest - Created test context for domain " << domain_id
                                                                                      << " with size=" << domain_size);

        // Create context - test controls lifetime, we don't own it
        return std::unique_ptr<GlobalTPContext>(new GlobalTPContext(
            comm,
            domain_id,
            my_rank,
            domain_size,
            std::move(world_ranks),
            false, // owns_communicator = false (test owns it)
            backend_type,
            std::move(node_ids)));
    }

    // =============================================================================
    // Destructor
    // =============================================================================

    GlobalTPContext::~GlobalTPContext()
    {
        if(cpu_program_use_)std::terminate(); // Explicit terminal owner, never a destructor collective.
        // Guard against static destruction after MPI_Finalize.
        int mpi_finalized = 0;
        MPI_Finalized(&mpi_finalized);
        if (!mpi_finalized)
        {
            if (rooted_publication_comm_ != MPI_COMM_NULL)
            {
                MPI_Comm_free(&rooted_publication_comm_);
            }
            if (owns_communicator_ && domain_comm_ != MPI_COMM_NULL)
            {
                LOG_DEBUG("GlobalTPContext: Freeing owned communicator for domain " << domain_id_);
                MPI_Comm_free(&domain_comm_);
            }
        }
        rooted_publication_comm_ = MPI_COMM_NULL;
        domain_comm_ = MPI_COMM_NULL;
    }

    // =============================================================================
    // Move Operations
    // =============================================================================

    GlobalTPContext::GlobalTPContext(GlobalTPContext &&other) noexcept
        : domain_comm_(other.domain_comm_),
          rooted_publication_comm_(other.rooted_publication_comm_),
          domain_id_(other.domain_id_),
          my_rank_in_domain_(other.my_rank_in_domain_),
          domain_size_(other.domain_size_),
          world_ranks_(std::move(other.world_ranks_)),
          local_device_(std::move(other.local_device_)),
          node_ids_(std::move(other.node_ids_)),
          all_same_node_(other.all_same_node_),
          node_count_(other.node_count_),
          owns_communicator_(other.owns_communicator_),
          backend_type_(other.backend_type_),
          backend_(std::move(other.backend_)),
          abort_requested_(
              other.abort_requested_.load(std::memory_order_acquire)),
          rooted_record_requests_(
              std::move(other.rooted_record_requests_)),
          rooted_record_source_seen_(
              std::move(other.rooted_record_source_seen_)),
          allreduce_sequence_(
              other.allreduce_sequence_.load(std::memory_order_acquire))
    {
        if(other.cpu_program_use_)std::terminate(); // An admitted context is address-stable while borrowed.
        // Clear source to prevent double-free
        other.domain_comm_ = MPI_COMM_NULL;
        other.rooted_publication_comm_ = MPI_COMM_NULL;
        other.owns_communicator_ = false;
        other.domain_id_ = -1;
        other.my_rank_in_domain_ = -1;
        other.domain_size_ = 0;
        other.all_same_node_ = false;
        other.node_count_ = 0;
    }

    GlobalTPContext &GlobalTPContext::operator=(GlobalTPContext &&other) noexcept
    {
        if (this != &other)
        {
            if(cpu_program_use_ || other.cpu_program_use_)std::terminate();
            // Release both communicator contexts currently owned by this object.
            int mpi_finalized = 0;
            MPI_Finalized(&mpi_finalized);
            if (!mpi_finalized)
            {
                if (rooted_publication_comm_ != MPI_COMM_NULL)
                    MPI_Comm_free(&rooted_publication_comm_);
                if (owns_communicator_ && domain_comm_ != MPI_COMM_NULL)
                    MPI_Comm_free(&domain_comm_);
            }

            // Transfer ownership
            domain_comm_ = other.domain_comm_;
            rooted_publication_comm_ = other.rooted_publication_comm_;
            domain_id_ = other.domain_id_;
            my_rank_in_domain_ = other.my_rank_in_domain_;
            domain_size_ = other.domain_size_;
            world_ranks_ = std::move(other.world_ranks_);
            local_device_ = std::move(other.local_device_);
            node_ids_ = std::move(other.node_ids_);
            all_same_node_ = other.all_same_node_;
            node_count_ = other.node_count_;
            owns_communicator_ = other.owns_communicator_;
            backend_type_ = other.backend_type_;
            backend_ = std::move(other.backend_);
            abort_requested_.store(other.abort_requested_.load(std::memory_order_acquire), std::memory_order_release);
            rooted_record_requests_ =
                std::move(other.rooted_record_requests_);
            rooted_record_source_seen_ =
                std::move(other.rooted_record_source_seen_);
            allreduce_sequence_.store(
                other.allreduce_sequence_.load(std::memory_order_acquire),
                std::memory_order_release);

            // Clear source to prevent double-free
            other.domain_comm_ = MPI_COMM_NULL;
            other.rooted_publication_comm_ = MPI_COMM_NULL;
            other.owns_communicator_ = false;
            other.domain_id_ = -1;
            other.my_rank_in_domain_ = -1;
            other.domain_size_ = 0;
            other.all_same_node_ = false;
            other.node_count_ = 0;
        }
        return *this;
    }

    // =============================================================================
    // ITPContext Implementation
    // =============================================================================

    int GlobalTPContext::degree() const
    {
        return domain_size_;
    }

    int GlobalTPContext::myIndex() const
    {
        return my_rank_in_domain_;
    }

    bool GlobalTPContext::allreduce(TensorBase *tensor)
    {
        return allreduce(tensor, "", 0);
    }

    bool GlobalTPContext::allreduce(TensorBase *tensor, const std::string &stage_name, size_t count)
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allreduce - abort already requested for domain " << domain_id_);
            return false;
        }

        if (!tensor)
        {
            LOG_ERROR("GlobalTPContext::allreduce - tensor is null");
            return false;
        }

        if (!backend_)
        {
            LOG_ERROR("GlobalTPContext::allreduce - backend not initialized");
            return false;
        }

        // Get mutable data pointer and element count
        float *data = tensor->mutable_data();
        if (!data)
        {
            LOG_ERROR("GlobalTPContext::allreduce - tensor has no mutable data (may be read-only or non-FP32)");
            return false;
        }

        const size_t tensor_numel = tensor->numel();
        const size_t effective_count = (count > 0) ? count : tensor_numel;

        if (effective_count > tensor_numel)
        {
            LOG_ERROR("GlobalTPContext::allreduce - effective_count=" << effective_count
                                                                      << " exceeds tensor numel=" << tensor_numel);
            return false;
        }

        if (effective_count == 0)
        {
            LOG_WARN("GlobalTPContext::allreduce - tensor has zero elements");
            return true; // Nothing to reduce
        }

        const uint64_t sequence =
            allreduce_sequence_.fetch_add(
                1,
                std::memory_order_acq_rel) +
            1;
        const char *const diagnostic_stage =
            stage_name.empty() ? "(none)" : stage_name.c_str();
        if (debugEnv().tp_collective_contract_trace)
        {
            LOG_DEBUG("[TP_COLLECTIVE_CONTRACT] event=globaltp_allreduce_enter"
                      << " domain=" << domain_id_
                      << " rank=" << my_rank_in_domain_
                      << " sequence=" << sequence
                      << " stage=" << diagnostic_stage
                      << " count=" << effective_count
                      << " backend=" << backend_->name());
        }

        const bool success = backend_->allreduce(
            data,
            effective_count,
            CollectiveDataType::FLOAT32,
            CollectiveOp::ALLREDUCE_SUM);
        if (debugEnv().tp_collective_contract_trace)
        {
            LOG_DEBUG("[TP_COLLECTIVE_CONTRACT] event=globaltp_allreduce_exit"
                      << " domain=" << domain_id_
                      << " rank=" << my_rank_in_domain_
                      << " sequence=" << sequence
                      << " stage=" << diagnostic_stage
                      << " count=" << effective_count
                      << " backend=" << backend_->name()
                      << " success=" << (success ? "true" : "false"));
        }
        return success;
    }

    bool GlobalTPContext::allreduceFloats(float *data, size_t count)
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allreduceFloats - abort already requested for domain " << domain_id_);
            return false;
        }
        if (!backend_ || (count > 0 && !data))
        {
            LOG_ERROR("GlobalTPContext::allreduceFloats - invalid backend or buffer for domain " << domain_id_);
            return false;
        }
        if (count == 0)
            return true;
        return backend_->allreduce(data, count, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
    }

    namespace
    {
        CollectiveDataType wireDataTypeForGlobalAllreducePrecision(const std::string &precision) noexcept
        {
            if (precision == "fp16" || precision == "f16")
                return CollectiveDataType::FLOAT16;
            if (precision == "bf16")
                return CollectiveDataType::BFLOAT16;
            return CollectiveDataType::FLOAT32;
        }
    } // namespace

    bool GlobalTPContext::allreduceWithPrecision(
        TensorBase *tensor,
        const std::string &stage_name,
        size_t count,
        const std::string &precision)
    {
        const CollectiveDataType wire_dtype = wireDataTypeForGlobalAllreducePrecision(precision);
        if (wire_dtype == CollectiveDataType::FLOAT32)
            return allreduce(tensor, stage_name, count);

        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allreduceWithPrecision - abort already requested for domain " << domain_id_);
            return false;
        }
        if (!tensor)
        {
            LOG_ERROR("GlobalTPContext::allreduceWithPrecision - tensor is null");
            return false;
        }
        if (!backend_)
        {
            LOG_ERROR("GlobalTPContext::allreduceWithPrecision - backend not initialized");
            return false;
        }
        float *data = tensor->mutable_data();
        if (!data)
        {
            LOG_ERROR("GlobalTPContext::allreduceWithPrecision - tensor has no mutable FP32 data");
            return false;
        }
        const size_t tensor_numel = tensor->numel();
        const size_t effective_count = (count > 0) ? count : tensor_numel;
        if (effective_count > tensor_numel)
        {
            LOG_ERROR("GlobalTPContext::allreduceWithPrecision - effective_count=" << effective_count
                                                                                   << " exceeds tensor numel=" << tensor_numel);
            return false;
        }
        if (effective_count == 0)
            return true;

        const uint64_t sequence =
            allreduce_sequence_.fetch_add(1, std::memory_order_acq_rel) + 1;
        const char *const diagnostic_stage =
            stage_name.empty() ? "(none)" : stage_name.c_str();
        if (debugEnv().tp_collective_contract_trace)
        {
            LOG_DEBUG("[TP_COLLECTIVE_CONTRACT] event=globaltp_allreduce_enter"
                      << " domain=" << domain_id_
                      << " rank=" << my_rank_in_domain_
                      << " sequence=" << sequence
                      << " stage=" << diagnostic_stage
                      << " count=" << effective_count
                      << " wire_precision=" << precision
                      << " backend=" << backend_->name());
        }

        bool success = false;
        if (auto *upi = dynamic_cast<UPICollectiveBackend *>(backend_.get()))
        {
            success = upi->allreduceFP32WithWirePrecision(
                data, effective_count, wire_dtype, CollectiveOp::ALLREDUCE_SUM);
        }
        else
        {
            success = backend_->allreduce(
                data, effective_count, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
        }
        if (debugEnv().tp_collective_contract_trace)
        {
            LOG_DEBUG("[TP_COLLECTIVE_CONTRACT] event=globaltp_allreduce_exit"
                      << " domain=" << domain_id_
                      << " rank=" << my_rank_in_domain_
                      << " sequence=" << sequence
                      << " stage=" << diagnostic_stage
                      << " count=" << effective_count
                      << " wire_precision=" << precision
                      << " backend=" << backend_->name()
                      << " success=" << (success ? "true" : "false"));
        }
        return success;
    }

    bool GlobalTPContext::allreduceFloatsWithPrecision(
        float *data,
        size_t count,
        const std::string &precision)
    {
        const CollectiveDataType wire_dtype = wireDataTypeForGlobalAllreducePrecision(precision);
        if (wire_dtype == CollectiveDataType::FLOAT32)
            return allreduceFloats(data, count);
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allreduceFloatsWithPrecision - abort already requested for domain " << domain_id_);
            return false;
        }
        if (!backend_ || (count > 0 && !data))
        {
            LOG_ERROR("GlobalTPContext::allreduceFloatsWithPrecision - invalid backend or buffer for domain " << domain_id_);
            return false;
        }
        if (count == 0)
            return true;
        if (auto *upi = dynamic_cast<UPICollectiveBackend *>(backend_.get()))
        {
            return upi->allreduceFP32WithWirePrecision(
                data, count, wire_dtype, CollectiveOp::ALLREDUCE_SUM);
        }
        return backend_->allreduce(data, count, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
    }

    bool GlobalTPContext::broadcast(TensorBase *tensor, int source_index)
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::broadcast - abort already requested for domain " << domain_id_);
            return false;
        }

        if (!tensor)
        {
            LOG_ERROR("GlobalTPContext::broadcast - tensor is null");
            return false;
        }

        if (!backend_)
        {
            LOG_ERROR("GlobalTPContext::broadcast - backend not initialized");
            return false;
        }

        if (source_index < 0 || source_index >= domain_size_)
        {
            LOG_ERROR("GlobalTPContext::broadcast - invalid source_index " << source_index
                                                                           << " (domain_size=" << domain_size_ << ")");
            return false;
        }

        // Get mutable data pointer and element count
        float *data = tensor->mutable_data();
        if (!data)
        {
            LOG_ERROR("GlobalTPContext::broadcast - tensor has no mutable data");
            return false;
        }

        size_t count = tensor->numel();
        if (count == 0)
        {
            LOG_WARN("GlobalTPContext::broadcast - tensor has zero elements");
            return true; // Nothing to broadcast
        }

        // Delegate to UPI backend
        return backend_->broadcast(data, count, CollectiveDataType::FLOAT32, source_index);
    }

    bool GlobalTPContext::allgather(const TensorBase *local_shard, TensorBase *global_tensor)
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allgather - abort already requested for domain " << domain_id_);
            return false;
        }

        if (!local_shard)
        {
            LOG_ERROR("GlobalTPContext::allgather - local_shard is null");
            return false;
        }

        if (!global_tensor)
        {
            LOG_ERROR("GlobalTPContext::allgather - global_tensor is null");
            return false;
        }

        if (!backend_)
        {
            LOG_ERROR("GlobalTPContext::allgather - backend not initialized");
            return false;
        }

        // Get const data pointer from local shard
        const float *send_data = local_shard->data();
        if (!send_data)
        {
            LOG_ERROR("GlobalTPContext::allgather - local_shard has no data");
            return false;
        }

        // Get mutable data pointer for global tensor
        float *recv_data = global_tensor->mutable_data();
        if (!recv_data)
        {
            LOG_ERROR("GlobalTPContext::allgather - global_tensor has no mutable data");
            return false;
        }

        size_t local_count = local_shard->numel();
        size_t expected_global = local_count * domain_size_;
        size_t actual_global = global_tensor->numel();

        if (actual_global != expected_global)
        {
            LOG_ERROR("GlobalTPContext::allgather - size mismatch: local=" << local_count
                                                                           << ", expected_global=" << expected_global
                                                                           << ", actual_global=" << actual_global);
            return false;
        }

        // Delegate to UPI backend
        return backend_->allgather(send_data, recv_data, local_count, CollectiveDataType::FLOAT32);
    }

    bool GlobalTPContext::allgatherFloats(const float *send_data, float *recv_data, size_t send_count)
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allgatherFloats - abort already requested for domain " << domain_id_);
            return false;
        }
        if (!backend_ || (send_count > 0 && (!send_data || !recv_data)))
        {
            LOG_ERROR("GlobalTPContext::allgatherFloats - invalid backend or buffer for domain " << domain_id_);
            return false;
        }
        if (send_count == 0)
            return true;
        return backend_->allgather(send_data, recv_data, send_count, CollectiveDataType::FLOAT32);
    }

    bool GlobalTPContext::hasFastInTeamShmemAllgather() const noexcept
    {
        return !isAbortRequested() &&
               scope() == TPScope::NODE_LOCAL &&
               domain_size_ >= 2 &&
               my_rank_in_domain_ >= 0 &&
               my_rank_in_domain_ < domain_size_ &&
               dynamic_cast<const ShmemSpinBackend *>(backend_.get()) != nullptr;
    }

    bool GlobalTPContext::reduceScatterRowSliceFloats(float *full_buffer, int total_rows, int row_width)
    {
        if (isAbortRequested())
            return false;
        if (!backend_ || total_rows <= 0 || row_width <= 0 || !full_buffer)
            return false;
        if (domain_size_ <= 1)
            return true;
        if (auto *shmem = dynamic_cast<ShmemSpinBackend *>(backend_.get()))
        {
            return shmem->reduceScatterRowSliceFloats(full_buffer, total_rows, row_width);
        }
        if (auto *upi = dynamic_cast<UPICollectiveBackend *>(backend_.get()))
        {
            if (upi->reduceScatterRowSliceFloats(full_buffer, total_rows, row_width))
                return true;
        }
        // Fallback for non-ShmemSpin global backends: full FP32 allreduce leaves every slice exact.
        return backend_->allreduce(
            full_buffer,
            static_cast<size_t>(total_rows) * static_cast<size_t>(row_width),
            CollectiveDataType::FLOAT32,
            CollectiveOp::ALLREDUCE_SUM);
    }

    bool GlobalTPContext::allgatherRowSlicesFloats(float *full_buffer, int total_rows, int row_width)
    {
        if (isAbortRequested())
            return false;
        if (!backend_ || total_rows <= 0 || row_width <= 0 || !full_buffer)
            return false;
        if (domain_size_ <= 1)
            return true;
        std::vector<int> counts(static_cast<size_t>(domain_size_), 0);
        std::vector<int> displs(static_cast<size_t>(domain_size_), 0);
        for (int r = 0; r < domain_size_; ++r)
        {
            const auto sl = computeQwen4ExpSPRowSlice(total_rows, r, domain_size_);
            counts[static_cast<size_t>(r)] = sl.row_count * row_width;
            displs[static_cast<size_t>(r)] = sl.row_start * row_width;
        }
        const auto my_sl = computeQwen4ExpSPRowSlice(total_rows, my_rank_in_domain_, domain_size_);
        const float *send_ptr = full_buffer + static_cast<size_t>(my_sl.row_start) * static_cast<size_t>(row_width);
        return backend_->allgatherv(
            send_ptr,
            static_cast<size_t>(my_sl.row_count) * static_cast<size_t>(row_width),
            full_buffer,
            counts,
            displs,
            CollectiveDataType::FLOAT32);
    }

    bool GlobalTPContext::broadcastFloats(float *data, size_t count, int root_rank)
    {
        if (isAbortRequested())
            return false;
        if (!backend_ || (count > 0 && !data) || root_rank < 0 || root_rank >= domain_size_)
            return false;
        if (count == 0 || domain_size_ <= 1)
            return true;
        return backend_->broadcast(data, count, CollectiveDataType::FLOAT32, root_rank);
    }

    void GlobalTPContext::requestAbort()
    {
        const bool was_set = abort_requested_.exchange(true, std::memory_order_acq_rel);
        if (was_set)
            return;

        LOG_ERROR("GlobalTPContext: Abort requested for domain " << domain_id_
                                                                 << " rank " << my_rank_in_domain_ << "/" << domain_size_
                                                                 << "; aborting backend and MPI job to avoid rank desynchronization");
        if (backend_)
            backend_->abort();

        if (domain_comm_ != MPI_COMM_NULL && domain_size_ > 1)
            MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // =============================================================================
    // IGlobalTPContext Implementation
    // =============================================================================

    MPI_Comm GlobalTPContext::communicator() const
    {
        return domain_comm_;
    }

    int GlobalTPContext::domainId() const
    {
        return domain_id_;
    }

    const std::vector<int> &GlobalTPContext::worldRanks() const
    {
        return world_ranks_;
    }

    GlobalDeviceAddress GlobalTPContext::localDevice() const
    {
        if (!local_device_)
            throw std::logic_error("Membership-only test GlobalTP context has no bound CPU endpoint");
        return *local_device_;
    }

    void GlobalTPContext::barrier() const
    {
        if (domain_comm_ == MPI_COMM_NULL)
            return;

        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);

        MPI_Request request = MPI_REQUEST_NULL;
        int result = MPI_Ibarrier(domain_comm_, &request);
        if (result != MPI_SUCCESS)
        {
            LOG_ERROR("GlobalTPContext::barrier - MPI_Ibarrier failed with code " << result
                                                                                  << " on domain " << domain_id_ << " rank " << my_rank_in_domain_
                                                                                  << "/" << domain_size_);
            return;
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        int complete = 0;
        while (!complete)
        {
            result = MPI_Test(&request, &complete, MPI_STATUS_IGNORE);
            if (result != MPI_SUCCESS || complete)
                break;

            if (std::chrono::steady_clock::now() >= deadline)
            {
                LOG_ERROR("GlobalTPContext::barrier timed out after " << timeout_ms
                                                                      << "ms on domain " << domain_id_ << " rank " << my_rank_in_domain_
                                                                      << "/" << domain_size_
                                                                      << "; aborting MPI job to avoid rank desynchronization");
                if (backend_)
                    backend_->abort();
                MPI_Abort(MPI_COMM_WORLD, 1);
                return;
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        if (result != MPI_SUCCESS)
        {
            LOG_ERROR("GlobalTPContext::barrier - MPI_Test failed with code " << result
                                                                              << " on domain " << domain_id_ << " rank " << my_rank_in_domain_
                                                                              << "/" << domain_size_);
        }
    }

    bool GlobalTPContext::allgatherBytes(const void *send_data, void *recv_data, size_t byte_count) const
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::allgatherBytes - abort already requested for domain "
                      << domain_id_);
            return false;
        }
        if (domain_comm_ == MPI_COMM_NULL || !send_data || !recv_data || byte_count == 0)
        {
            LOG_ERROR("GlobalTPContext::allgatherBytes - invalid arguments for domain "
                      << domain_id_);
            return false;
        }
        if (byte_count > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            LOG_ERROR("GlobalTPContext::allgatherBytes - byte_count too large for MPI_Allgather: "
                      << byte_count);
            return false;
        }

        const int count = static_cast<int>(byte_count);
        if (domain_size_ == 2)
        {
            const int peer = 1 - my_rank_in_domain_;
            auto *dst = static_cast<std::byte *>(recv_data);
            MPI_Request reqs[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
            int result = MPI_Irecv(dst + static_cast<size_t>(peer) * byte_count,
                                   count, MPI_BYTE, peer, 0x4147, domain_comm_, &reqs[0]);
            if (result == MPI_SUCCESS)
            {
                result = MPI_Isend(send_data, count, MPI_BYTE, peer, 0x4147, domain_comm_, &reqs[1]);
            }
            std::memcpy(dst + static_cast<size_t>(my_rank_in_domain_) * byte_count,
                        send_data, byte_count);
            if (result == MPI_SUCCESS)
            {
                result = MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
            }
            if (result != MPI_SUCCESS)
            {
                LOG_ERROR("GlobalTPContext::allgatherBytes - 2-rank P2P exchange failed with code "
                          << result << " on domain " << domain_id_ << " rank "
                          << my_rank_in_domain_ << "/" << domain_size_);
                return false;
            }
            return true;
        }
        const int result = MPI_Allgather(send_data, count, MPI_BYTE,
                                         recv_data, count, MPI_BYTE,
                                         domain_comm_);
        if (result != MPI_SUCCESS)
        {
            LOG_ERROR("GlobalTPContext::allgatherBytes - MPI_Allgather failed with code "
                      << result << " on domain " << domain_id_ << " rank "
                      << my_rank_in_domain_ << "/" << domain_size_);
            return false;
        }
        return true;
    }

    bool GlobalTPContext::gatherVariableFloatRecordsToRoot(
        const float *local, size_t count, float *root, size_t capacity, size_t width,
        int root_index, size_t &gathered, const std::string &stage) {
        return gatherVariableFloatRecordsToRootImpl(local,count,root,capacity,width,
                                                   root_index,gathered,stage,{});
    }

    bool GlobalTPContext::gatherVariableFloatRecordsToRoot(
        const float *local, size_t count, float *root, size_t capacity, size_t width,
        int root_index, size_t &gathered, const std::string &stage,
        std::span<RootedFloatRecordRange> ranges) {
        gathered=0;
        if ((my_rank_in_domain_==root_index && ranges.size()!=static_cast<size_t>(domain_size_)) ||
            (my_rank_in_domain_!=root_index && !ranges.empty())) return false;
        return gatherVariableFloatRecordsToRootImpl(local,count,root,capacity,width,
                                                   root_index,gathered,stage,ranges);
    }

    bool GlobalTPContext::gatherReplicatedCPUExpertPrefillRoutesToRoot(
        const ExpertShardSourceSelection& source,const MoEOverlaySparseRows& packet,
        const std::shared_ptr<IGlobalTPContext>& owner,const float* local,float* root,
        size_t capacity,int root_index,size_t& gathered,const std::string& stage,
        std::span<RootedFloatRecordRange> ranges,CPURootedPublicationTransport& selected)
    {
        gathered=0;
        selected=CPURootedPublicationTransport::MPIBandwidth;
        const auto& cohort=source.cohort();
        const size_t maximum=std::numeric_limits<size_t>::max();
        const auto reject=[&](const char* reason) {
            LOG_ERROR("GlobalTPContext replicated CPU prefill rejected: reason="<<reason
                <<" domain="<<domain_id_<<" member="<<my_rank_in_domain_
                <<" stage="<<stage<<" layer="<<source.layer()
                <<" live_records="<<packet.live_entry_count);
            return false;
        };
        if(!authenticatesOriginalCPUExpertBorrow(owner) || !cohort ||
           (scope()!=TPScope::NODE_LOCAL && scope()!=TPScope::GLOBAL) || domain_size_<=1 || my_rank_in_domain_<0 ||
           my_rank_in_domain_>=domain_size_ || root_index<0 || root_index>=domain_size_ ||
           (my_rank_in_domain_==root_index && local!=root) ||
           source.participantIndex()!=static_cast<size_t>(my_rank_in_domain_) ||
           cohort->participants().size()!=static_cast<size_t>(domain_size_) ||
           world_ranks_.size()!=cohort->participants().size() ||
           packet.key.histogram_source!=ExpertHistogramSource::PrefillChunk ||
           !packet.key.isValid() || packet.key.layer_idx!=source.layer() ||
           !packet.residency_epoch || packet.target_participant!=source.participant().participant_id ||
           packet.d_model<=0 || packet.d_model!=source.ownership().geometry().model_columns ||
           packet.top_k<=0 || packet.live_entry_count>packet.entry_capacity ||
           packet.live_entry_count>capacity/static_cast<size_t>(domain_size_))
            return reject("original_source_packet_authority");
        for(size_t member=0;member<cohort->participants().size();++member)
            if(world_ranks_[member]!=cohort->participants()[member].world_rank)
                return reject("original_cohort_rank_order");
        const size_t width=static_cast<size_t>(packet.d_model)+1u;
        if(width>maximum/sizeof(float) || capacity>maximum/(width*sizeof(float)))
            return reject("original_byte_geometry_overflow");
        const size_t declared_bytes=capacity*width*sizeof(float);
        const size_t per_member_bytes=packet.live_entry_count*width*sizeof(float);
        // All members' producer lanes resolve the SAME acquired cohort target
        // from the SAME pinned routing ledger. Their exact nonzero slot set is
        // replicated; only down-projection channels differ. The canonical shard
        // combiner independently requires this same slot set for every source.
        // Thus every member selects identically before sending, without adding
        // a shared header round to the original MPI message-envelope protocol.
        if(dynamic_cast<ShmemSpinBackend*>(backend_.get()))
            selected=CPURootedPublicationTransportPolicy::selectReplicatedPrefillGather(
                declared_bytes,per_member_bytes);
        static_assert(CPURootedPublicationTransportPolicy::kReplicatedParallelGatherMinMemberBytes==
            ShmemSpinArena::CHUNK_CAPACITY*sizeof(float));
        return gatherVariableFloatRecordsToRootImpl(local,packet.live_entry_count,root,capacity,width,
            root_index,gathered,stage,ranges,selected);
    }

    bool GlobalTPContext::gatherReplicatedCPUExpertRoutesToRoot(
        const ExpertShardSourceSelection& source,const MoEOverlaySparseRows& packet,
        const std::shared_ptr<IGlobalTPContext>& owner,const float* local,float* root,
        size_t capacity,int root_index,size_t& gathered,const std::string& stage,
        std::span<RootedFloatRecordRange> ranges,CPURootedPublicationTransport& selected,
        std::optional<size_t> record_count_override)
    {
        gathered=0;
        selected=CPURootedPublicationTransport::MPIBandwidth;
        const auto& cohort=source.cohort();
        const size_t maximum=std::numeric_limits<size_t>::max();
        const size_t effective_records=record_count_override.value_or(packet.live_entry_count);
        const auto reject=[&](const char* reason) {
            LOG_ERROR("GlobalTPContext replicated CPU route gather rejected: reason="<<reason
                <<" domain="<<domain_id_<<" member="<<my_rank_in_domain_
                <<" stage="<<stage<<" layer="<<source.layer()
                <<" live_records="<<effective_records);
            return false;
        };
        const bool valid_phase =
            packet.key.histogram_source == ExpertHistogramSource::PrefillChunk ||
            packet.key.histogram_source == ExpertHistogramSource::DecodeToken ||
            packet.key.histogram_source == ExpertHistogramSource::GroupedVerifier;
        if(!authenticatesOriginalCPUExpertBorrow(owner) || !cohort ||
           (scope()!=TPScope::NODE_LOCAL && scope()!=TPScope::GLOBAL) || domain_size_<=1 || my_rank_in_domain_<0 ||
           my_rank_in_domain_>=domain_size_ || root_index<0 || root_index>=domain_size_ ||
           (!record_count_override.has_value() && my_rank_in_domain_==root_index && local!=root) ||
           source.participantIndex()!=static_cast<size_t>(my_rank_in_domain_) ||
           cohort->participants().size()!=static_cast<size_t>(domain_size_) ||
           world_ranks_.size()!=cohort->participants().size() ||
           !valid_phase ||
           !packet.key.isValid() || packet.key.layer_idx!=source.layer() ||
           !packet.residency_epoch || packet.target_participant!=source.participant().participant_id ||
           packet.d_model<=0 || packet.d_model!=source.ownership().geometry().model_columns ||
           packet.top_k<=0 || packet.live_entry_count>packet.entry_capacity ||
           effective_records>packet.live_entry_count ||
           effective_records>capacity/static_cast<size_t>(domain_size_))
            return reject("original_source_packet_authority");
        for(size_t member=0;member<cohort->participants().size();++member)
            if(world_ranks_[member]!=cohort->participants()[member].world_rank)
                return reject("original_cohort_rank_order");
        const size_t width=static_cast<size_t>(packet.d_model)+1u;
        if(width>maximum/sizeof(float) || capacity>maximum/(width*sizeof(float)))
            return reject("original_byte_geometry_overflow");
        const size_t per_member_bytes=effective_records*width*sizeof(float);
        // Every cohort member observes the identical replicated live route set
        // across PrefillChunk, DecodeToken, and GroupedVerifier even when the
        // continuation root and remote follower allocate different bucket row
        // capacities. Deriving transport strictly from per_member_bytes avoids
        // capacity-induced rank divergence and keeps decode/verifier on 2-epoch ShmemSpin.
        if(dynamic_cast<ShmemSpinBackend*>(backend_.get()))
            selected=CPURootedPublicationTransportPolicy::selectReplicatedCohortGather(
                per_member_bytes);
        if(effective_records==0u)
        {
            // Zero-volume bypass: all cohort members hold the identical authenticated
            // empty route count (`0` live entries), so skip the cross-socket ShmemSpin/MPI
            // barrier completely and communicate zero bytes on empty layers.
            if(isAbortRequested() || domain_comm_==MPI_COMM_NULL ||
               rooted_publication_comm_==MPI_COMM_NULL || domain_size_<=1 ||
               my_rank_in_domain_<0 || my_rank_in_domain_>=domain_size_ ||
               root_index<0 || root_index>=domain_size_)
                return reject("original_empty_domain_state");
            if(!ranges.empty())
            {
                if(ranges.size()!=static_cast<size_t>(domain_size_))
                    return reject("original_empty_range_capacity");
                if(my_rank_in_domain_==root_index)
                {
                    for(int m=0;m<domain_size_;++m)
                        ranges[static_cast<size_t>(m)]=RootedFloatRecordRange{
                            .participant=m,.first_record=0u,.record_count=0u};
                }
                else
                {
                    for(auto &range:ranges)
                        range={};
                }
            }
            gathered=0u;
            return true;
        }
        return gatherVariableFloatRecordsToRootImpl(local,effective_records,root,capacity,width,
            root_index,gathered,stage,ranges,selected);
    }

    bool GlobalTPContext::gatherVariableFloatRecordsToRootImpl(
        const float *local_records,
        size_t local_record_count,
        float *root_records,
        size_t root_record_capacity,
        size_t record_width_elements,
        int root_index,
        size_t &gathered_record_count,
        const std::string &stage_name,
        std::span<RootedFloatRecordRange> source_ranges,
        std::optional<CPURootedPublicationTransport> original_selection)
    {
        gathered_record_count = 0u;
        for (auto &range:source_ranges) range={};
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::gatherVariableFloatRecordsToRoot "
                      "entered after abort; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name)
                      << " domain=" << domain_id_);
            return false;
        }
        if (domain_comm_ == MPI_COMM_NULL ||
            rooted_publication_comm_ == MPI_COMM_NULL || domain_size_ <= 1 ||
            my_rank_in_domain_ < 0 || my_rank_in_domain_ >= domain_size_ ||
            root_index < 0 || root_index >= domain_size_ ||
            (local_record_count > 0u && !local_records) ||
            (my_rank_in_domain_ == root_index && !root_records) ||
            root_record_capacity == 0u ||
            record_width_elements == 0u ||
            local_record_count > root_record_capacity ||
            rooted_record_requests_.size() !=
                static_cast<size_t>(domain_size_) ||
            rooted_record_source_seen_.size() !=
                static_cast<size_t>(domain_size_))
        {
            LOG_ERROR("GlobalTPContext::gatherVariableFloatRecordsToRoot "
                      "received an invalid persistent gather contract"
                      << " stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name)
                      << " domain=" << domain_id_
                      << " rank=" << my_rank_in_domain_ << "/" << domain_size_
                      << " root=" << root_index
                      << " local_records=" << local_record_count
                      << " capacity=" << root_record_capacity
                      << " record_width=" << record_width_elements);
            return false;
        }
        if (root_record_capacity >
                std::numeric_limits<size_t>::max() / record_width_elements ||
            local_record_count >
                std::numeric_limits<size_t>::max() / record_width_elements)
        {
            LOG_ERROR("GlobalTPContext packed record element count overflow; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name));
            return false;
        }
        const size_t local_elements =
            local_record_count * record_width_elements;

        /*
         * Same-node UPI has two first-class rooted transports. The typed policy
         * selects shared memory in the measured latency regime and the private
         * MPI message lane through the original intermediate-size regime. The
         * private replicated-prefill entry may select parallel shared copies for
         * proven full remote chunks. Selection is complete before communication;
         * a runtime failure is fatal and never
         * causes a retry through the other transport. Cross-node and explicitly
         * selected MPI domains always use the private message lane below.
         */
        const size_t packed_transaction_bytes =
            root_record_capacity * record_width_elements * sizeof(float);
        if (auto *const shmem_backend =
                dynamic_cast<ShmemSpinBackend *>(backend_.get());
            shmem_backend &&
            original_selection.value_or(CPURootedPublicationTransportPolicy::select(
                CPURootedPublicationOperation::PackedRecordGather,
                packed_transaction_bytes)) != CPURootedPublicationTransport::MPIBandwidth)
        {
            if (!shmem_backend->gatherVariableFloatRecordsToRoot(
                    local_records,
                    local_record_count,
                    root_records,
                    root_record_capacity,
                    record_width_elements,
                    root_index,
                    gathered_record_count, source_ranges))
            {
                LOG_ERROR("GlobalTPContext native shared-memory packed route "
                          "publication failed; stage="
                          << (stage_name.empty() ? "(unnamed)" : stage_name)
                          << " domain=" << domain_id_
                          << " rank=" << my_rank_in_domain_ << "/"
                          << domain_size_ << " error="
                          << shmem_backend->lastError());
                requestAbort();
                return false;
            }
            return true;
        }

        if (local_elements >
            static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            LOG_ERROR("GlobalTPContext packed route contribution exceeds the "
                      "portable MPI count range; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name)
                      << " elements=" << local_elements);
            return false;
        }

        /*
         * Non-root contributes one self-describing MPI message.  The message
         * envelope is the record count: no count collective, allocation, or
         * dense padding is needed before payload movement can begin.
         */
        if (my_rank_in_domain_ != root_index)
        {
            float empty_message_storage = 0.0f;
            const float *send_records =
                local_records ? local_records : &empty_message_storage;
            MPI_Request send_request = MPI_REQUEST_NULL;
            const int send_result = MPI_Isend(
                send_records,
                static_cast<int>(local_elements),
                MPI_FLOAT,
                root_index,
                kRootedPublicationTag,
                rooted_publication_comm_,
                &send_request);
            if (send_result != MPI_SUCCESS ||
                !waitForGlobalTPCollective(
                    send_request,
                    "MPI_Isend(packed route records)",
                    domain_id_,
                    my_rank_in_domain_,
                    domain_size_,
                    local_elements))
            {
                requestAbort();
                return false;
            }
            return true;
        }

        /*
         * Root's own records already live in the gather arena in production.
         * Preserve that zero-copy case while supporting distinct buffers in
         * tests and future callers.  Remote blocks append in arrival order;
         * their embedded canonical slot IDs, not packed position, define fold
         * order later.
         */
        if (local_elements > 0u && local_records != root_records)
        {
            std::memmove(
                root_records,
                local_records,
                local_elements * sizeof(float));
        }

        std::fill(
            rooted_record_requests_.begin(),
            rooted_record_requests_.end(),
            MPI_REQUEST_NULL);
        std::fill(
            rooted_record_source_seen_.begin(),
            rooted_record_source_seen_.end(),
            uint8_t{0});
        rooted_record_source_seen_[static_cast<size_t>(root_index)] = uint8_t{1};

        if (!source_ranges.empty())
            source_ranges[static_cast<size_t>(root_index)]={root_index,0,local_record_count};

        size_t total_records = local_record_count;
        size_t total_elements = local_elements;
        int matched_remote_participants = 0;
        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);
        const auto probe_deadline =
            std::chrono::steady_clock::now() +
            std::chrono::milliseconds(timeout_ms);

        while (matched_remote_participants < domain_size_ - 1)
        {
            int message_available = 0;
            MPI_Message message = MPI_MESSAGE_NULL;
            MPI_Status status{};
            // A completed eager send may let a contributor enter the next
            // gather while another contributor is still publishing this one.
            // Match only missing sources: MPI's per-source ordering then keeps
            // each source's next message queued for the next invocation, with
            // no extra metadata, communicator, barrier or payload padding.
            int probe_result = MPI_SUCCESS;
            for (int candidate = 0; candidate < domain_size_; ++candidate)
            {
                if (rooted_record_source_seen_[static_cast<size_t>(candidate)] != 0u)
                    continue;
                probe_result = MPI_Improbe(
                    candidate,
                    kRootedPublicationTag,
                    rooted_publication_comm_,
                    &message_available,
                    &message,
                    &status);
                if (probe_result != MPI_SUCCESS || message_available)
                    break;
            }
            if (probe_result != MPI_SUCCESS)
            {
                LOG_ERROR("GlobalTPContext MPI_Improbe failed for packed route "
                          "publication; stage="
                          << (stage_name.empty() ? "(unnamed)" : stage_name)
                          << " MPI code=" << probe_result);
                requestAbort();
                return false;
            }
            if (!message_available)
            {
                if (std::chrono::steady_clock::now() >= probe_deadline)
                {
                    LOG_ERROR("GlobalTPContext packed route message discovery "
                              "timed out after " << timeout_ms << "ms; stage="
                              << (stage_name.empty() ? "(unnamed)" : stage_name)
                              << " domain=" << domain_id_
                              << " rank=" << my_rank_in_domain_ << "/"
                              << domain_size_
                              << " matched=" << matched_remote_participants
                              << "/" << (domain_size_ - 1));
                    requestAbort();
                    return false;
                }
                continue;
            }

            const int source = status.MPI_SOURCE;
            if (source < 0 || source >= domain_size_ || source == root_index ||
                rooted_record_source_seen_[static_cast<size_t>(source)] != 0u)
            {
                LOG_ERROR("GlobalTPContext received a duplicate or invalid "
                          "packed route source; stage="
                          << (stage_name.empty() ? "(unnamed)" : stage_name)
                          << " source=" << source << " root=" << root_index);
                requestAbort();
                return false;
            }

            int remote_elements_int = 0;
            const int count_result =
                MPI_Get_count(&status, MPI_FLOAT, &remote_elements_int);
            if (count_result != MPI_SUCCESS || remote_elements_int < 0 ||
                static_cast<size_t>(remote_elements_int) %
                        record_width_elements !=
                    0u)
            {
                LOG_ERROR("GlobalTPContext received a malformed packed route "
                          "message; stage="
                          << (stage_name.empty() ? "(unnamed)" : stage_name)
                          << " source=" << source
                          << " elements=" << remote_elements_int
                          << " record_width=" << record_width_elements
                          << " MPI code=" << count_result);
                requestAbort();
                return false;
            }

            const size_t remote_elements =
                static_cast<size_t>(remote_elements_int);
            const size_t remote_records =
                remote_elements / record_width_elements;
            if (remote_records > root_record_capacity - total_records)
            {
                LOG_ERROR("GlobalTPContext packed route messages exceed root "
                          "capacity; stage="
                          << (stage_name.empty() ? "(unnamed)" : stage_name)
                          << " source=" << source
                          << " accumulated_records=" << total_records
                          << " remote_records=" << remote_records
                          << " capacity=" << root_record_capacity);
                requestAbort();
                return false;
            }

            const int receive_result = MPI_Imrecv(
                root_records + total_elements,
                remote_elements_int,
                MPI_FLOAT,
                &message,
                &rooted_record_requests_[static_cast<size_t>(source)]);
            if (receive_result != MPI_SUCCESS)
            {
                LOG_ERROR("GlobalTPContext MPI_Imrecv failed for packed route "
                          "publication; stage="
                          << (stage_name.empty() ? "(unnamed)" : stage_name)
                          << " source=" << source
                          << " MPI code=" << receive_result);
                requestAbort();
                return false;
            }

            if (!source_ranges.empty())
                source_ranges[static_cast<size_t>(source)]={source,total_records,remote_records};
            rooted_record_source_seen_[static_cast<size_t>(source)] = uint8_t{1};
            total_records += remote_records;
            total_elements += remote_elements;
            ++matched_remote_participants;
        }

        if (!waitForGlobalTPRequests(
                rooted_record_requests_.data(),
                domain_size_,
                "MPI_Imrecv(packed route records)",
                domain_id_,
                my_rank_in_domain_,
                domain_size_,
                total_elements))
        {
            requestAbort();
            return false;
        }

        if (!source_ranges.empty() && !validRootedFloatRecordRanges(source_ranges,total_records)) {
            requestAbort();
            return false;
        }
        gathered_record_count = total_records;
        return true;
    }

    bool GlobalTPContext::broadcastFloatElements(
        TensorBase *tensor,
        size_t element_count,
        int root_index,
        const std::string &stage_name)
    {
        if (isAbortRequested())
        {
            LOG_ERROR("GlobalTPContext::broadcastFloatElements entered after "
                      "abort; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name)
                      << " domain=" << domain_id_);
            return false;
        }
        if (!backend_ || !tensor || element_count == 0u ||
            element_count > tensor->numel() ||
            root_index < 0 || root_index >= domain_size_)
        {
            LOG_ERROR("GlobalTPContext::broadcastFloatElements received an "
                      "invalid compact broadcast contract"
                      << " stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name)
                      << " elements=" << element_count
                      << " tensor_elements=" << (tensor ? tensor->numel() : 0u)
                      << " root=" << root_index
                      << " degree=" << domain_size_);
            return false;
        }
        float *data = tensor->mutable_data();
        if (!data)
        {
            LOG_ERROR("GlobalTPContext::broadcastFloatElements could not access "
                      "host tensor storage; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name));
            return false;
        }
        if (element_count >
            std::numeric_limits<size_t>::max() / sizeof(float))
        {
            LOG_ERROR("GlobalTPContext compact rooted broadcast byte count "
                      "overflow; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name));
            return false;
        }

        const size_t payload_bytes = element_count * sizeof(float);
        const bool use_mpi_bandwidth_transport =
            dynamic_cast<ShmemSpinBackend *>(backend_.get()) != nullptr &&
            CPURootedPublicationTransportPolicy::select(
                CPURootedPublicationOperation::CompactOutputBroadcast,
                payload_bytes) ==
                CPURootedPublicationTransport::MPIBandwidth;
        bool broadcast_ok = true;
        if (use_mpi_bandwidth_transport)
        {
            size_t offset = 0u;
            while (offset < element_count)
            {
                const size_t chunk_elements = std::min(
                    element_count - offset,
                    static_cast<size_t>(std::numeric_limits<int>::max()));
                MPI_Request request = MPI_REQUEST_NULL;
                const int result = MPI_Ibcast(
                    data + offset,
                    static_cast<int>(chunk_elements),
                    MPI_FLOAT,
                    root_index,
                    domain_comm_,
                    &request);
                if (result != MPI_SUCCESS ||
                    !waitForGlobalTPCollective(
                        request,
                        "MPI_Ibcast(compact canonical output)",
                        domain_id_,
                        my_rank_in_domain_,
                        domain_size_,
                        chunk_elements))
                {
                    broadcast_ok = false;
                    break;
                }
                offset += chunk_elements;
            }
        }
        else
        {
            broadcast_ok = backend_->broadcast(
                data,
                element_count,
                CollectiveDataType::FLOAT32,
                root_index);
        }
        if (!broadcast_ok)
        {
            LOG_ERROR("GlobalTPContext compact rooted broadcast failed; stage="
                      << (stage_name.empty() ? "(unnamed)" : stage_name)
                      << " backend=" << backend_->name()
                      << " error=" << backend_->lastError());
            requestAbort();
            return false;
        }
        return true;
    }

    bool GlobalTPContext::send(const TensorBase *tensor, int dest_index)
    {
        if (!tensor)
        {
            LOG_ERROR("GlobalTPContext::send - tensor is null");
            return false;
        }

        if (dest_index < 0 || dest_index >= domain_size_)
        {
            LOG_ERROR("GlobalTPContext::send - invalid dest_index " << dest_index
                                                                    << " (domain_size=" << domain_size_ << ")");
            return false;
        }

        if (domain_comm_ == MPI_COMM_NULL)
        {
            LOG_ERROR("GlobalTPContext::send - communicator is null");
            return false;
        }

        // Get const data pointer
        const float *data = tensor->data();
        if (!data)
        {
            LOG_ERROR("GlobalTPContext::send - tensor has no data");
            return false;
        }

        size_t count = tensor->numel();
        if (count == 0)
        {
            LOG_WARN("GlobalTPContext::send - tensor has zero elements");
            return true; // Nothing to send
        }

        // Map dest_index to world rank for logging, but use dest_index for domain comm
        int dest_world_rank = (static_cast<size_t>(dest_index) < world_ranks_.size())
                                  ? world_ranks_[dest_index]
                                  : -1;

        LOG_DEBUG("GlobalTPContext::send - Sending " << count << " floats to domain_index="
                                                     << dest_index << " (world_rank=" << dest_world_rank << ")");

        // Use MPI_Send with dest_index (rank within domain communicator)
        int err = MPI_Send(data, static_cast<int>(count), MPI_FLOAT,
                           dest_index, 0, domain_comm_);

        if (err != MPI_SUCCESS)
        {
            LOG_ERROR("GlobalTPContext::send - MPI_Send failed with error " << err);
            return false;
        }

        return true;
    }

    bool GlobalTPContext::recv(TensorBase *tensor, int source_index)
    {
        if (!tensor)
        {
            LOG_ERROR("GlobalTPContext::recv - tensor is null");
            return false;
        }

        if (source_index < 0 || source_index >= domain_size_)
        {
            LOG_ERROR("GlobalTPContext::recv - invalid source_index " << source_index
                                                                      << " (domain_size=" << domain_size_ << ")");
            return false;
        }

        if (domain_comm_ == MPI_COMM_NULL)
        {
            LOG_ERROR("GlobalTPContext::recv - communicator is null");
            return false;
        }

        // Get mutable data pointer
        float *data = tensor->mutable_data();
        if (!data)
        {
            LOG_ERROR("GlobalTPContext::recv - tensor has no mutable data");
            return false;
        }

        size_t count = tensor->numel();
        if (count == 0)
        {
            LOG_WARN("GlobalTPContext::recv - tensor has zero elements");
            return true; // Nothing to receive
        }

        // Map source_index to world rank for logging
        int source_world_rank = (static_cast<size_t>(source_index) < world_ranks_.size())
                                    ? world_ranks_[source_index]
                                    : -1;

        LOG_DEBUG("GlobalTPContext::recv - Receiving " << count << " floats from domain_index="
                                                       << source_index << " (world_rank=" << source_world_rank << ")");

        // Use MPI_Recv with source_index (rank within domain communicator)
        MPI_Status status;
        int err = MPI_Recv(data, static_cast<int>(count), MPI_FLOAT,
                           source_index, 0, domain_comm_, &status);

        if (err != MPI_SUCCESS)
        {
            LOG_ERROR("GlobalTPContext::recv - MPI_Recv failed with error " << err);
            return false;
        }

        return true;
    }

    // =============================================================================
    // Additional Methods
    // =============================================================================

    bool GlobalTPContext::isValid() const
    {
        return domain_comm_ != MPI_COMM_NULL && domain_size_ > 0 &&
               (domain_size_ == 1 ||
                rooted_publication_comm_ != MPI_COMM_NULL);
    }

    // =============================================================================
    // Node Awareness
    // =============================================================================

    TPScope GlobalTPContext::scope() const
    {
        return all_same_node_ ? TPScope::NODE_LOCAL : TPScope::GLOBAL;
    }

    bool GlobalTPContext::isAllRanksOnSameNode() const
    {
        return all_same_node_;
    }

    int GlobalTPContext::nodeId(int domain_index) const
    {
        if (domain_index < 0 || static_cast<size_t>(domain_index) >= node_ids_.size())
        {
            return -1;
        }
        return node_ids_[domain_index];
    }

    const std::vector<int> &GlobalTPContext::nodeIds() const
    {
        return node_ids_;
    }

    int GlobalTPContext::nodeCount() const
    {
        return node_count_;
    }

    std::string GlobalTPContext::collectiveBackendNameForDiagnostics() const
    {
        return backend_ ? backend_->name() : "none";
    }

    void GlobalTPContext::detectNodeIds()
    {
        if (domain_comm_ == MPI_COMM_NULL || domain_size_ <= 0)
        {
            return;
        }

        // Delegate to canonical physical shared-memory node detection.
        auto detection = NodeDetection::detect(domain_comm_);
        node_ids_ = std::move(detection.node_ids);
        // node_count_ and all_same_node_ are computed by the caller
    }

} // namespace llaminar2
