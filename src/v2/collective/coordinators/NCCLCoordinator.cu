/**
 * @file NCCLCoordinator.cu
 * @brief Implementation of dedicated coordinator thread for NCCL collective operations
 * @author David Sanftenberg
 * @date February 2026
 *
 * This file implements the NCCLCoordinator class, which provides:
 * - Dedicated worker thread for all NCCL operations
 * - Per-device CUDA streams and completion events
 * - Proper ncclGroupStart/End semantics for multi-GPU collectives
 * - Thread-safe work queue for operation submission
 * - Mutex-owned complete readiness publication before callers may retire the owner
 *
 * Setup and grouped host transactions use the coordinator worker. Captured
 * participant-local operations enqueue directly on their caller's explicit
 * stream; each participant retains a consistent communicator operation order.
 * No coordinator queue, default stream or host wait is inserted into those
 * captured operations, including output-partitioned sum/reduce-scatter.
 * Independent collective control inherits the admitted OpenMP partition;
 * construction restores its caller before waiting for native initialization.
 */

#include "NCCLCoordinator.h"
#include "backends/NativeDeviceBinding.h"
#include "backends/BackendManager.h"
#include "../NativeReduceScatterContract.h"
#include "../NativeCollectiveRowsContract.h"
#include "../CUDAPeerPushQuote.h"
#include "../NativeCollectiveProcessMemory.h"
#include "../NativeCollectiveQualifiedLimits.h"
#include "../backends/CUDAPeerPushResources.h"
#include "../../utils/DebugEnv.h"
#include "../../utils/Logger.h"
#include "../../utils/PerfStatsCollector.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "utils/ScopedOpenMPPartitionAffinity.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <future>
#include <optional>
#include <utility>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#ifdef HAVE_NCCL
#include "../backends/NCCLDynamicLoader.h"
#include "../backends/NCCLNetworkPolicy.h"
// Use the dynamically loaded NCCL types and functions
namespace nccl = llaminar2::nccl_dynamic;
#endif

namespace llaminar2
{
    /** @brief One quoted CUDA model attachment owning PMA leases and direct-P2P inbox storage. */
    struct NCCLCoordinator::RankOrderedAttachment final
    {
        std::shared_ptr<PhysicalMemoryAuthority> memory;
        std::vector<PhysicalMemoryOwnerReservation> host_reservations;
        std::vector<PhysicalMemoryOwnerReservation> device_reservations;
        // Reverse member destruction frees GPU allocations before returning PMA reservations.
        std::vector<std::unique_ptr<CUDAPeerPushResources>> storage;
    };

    namespace nccl_backend_detail
    {
        bool cudaEnablePeerAccessDevice(int peer_device);
    }

    namespace
    {
        constexpr const char *kNCCLGraphMixingEnvironment =
            "NCCL_GRAPH_MIXING_SUPPORT";
        // Economical envelope for CUDA PCIe/PXB In-Band LL direct P2P collectives:
        // covers single-row M=1 decode allreduces (<= 4096 elements, ~3.0 us vs
        // ~11.9 us NCCL) while preserving NCCL's bulk PCIe/DMA engine (~12.9 GB/s,
        // 99% PCIe Gen3 x16 roofline) for M>=2 verifier/prefill and asymmetric
        // rooted Reduce/Broadcast collectives.
        constexpr std::size_t kCUDAPeerPushLLEconomicalMaxFP32 = 4096u;
        constexpr std::size_t kCUDAPeerPushLLEconomicalMaxFP16 = 4096u;

#ifdef HAVE_NCCL
        /**
         * @brief RAII guard restoring the calling thread's active CUDA device.
         *
         * Multi-device collective submission loops iterate across all participant
         * ordinals on the winning rendezvous thread. Restoring the caller's device
         * prevents subsequent captured operations on that thread from inheriting
         * another participant's active CUDA device.
         */
        class ScopedCudaDeviceRestore final
        {
        public:
            ScopedCudaDeviceRestore() noexcept
            {
                valid_ = (cudaGetDevice(&saved_device_) == cudaSuccess && saved_device_ >= 0);
            }
            ~ScopedCudaDeviceRestore() noexcept
            {
                if (valid_)
                {
                    (void)cudaSetDevice(saved_device_);
                }
            }
            ScopedCudaDeviceRestore(const ScopedCudaDeviceRestore &) = delete;
            ScopedCudaDeviceRestore &operator=(const ScopedCudaDeviceRestore &) = delete;

        private:
            int saved_device_ = -1;
            bool valid_ = false;
        };
#endif

        /**
         * @brief Install Llaminar's process-wide NCCL graph ordering policy.
         *
         * NCCL's graph-mixing protocol records an event at every captured
         * collective and inserts a root wait when a communicator may be mixed
         * between eager and captured launches. CUDA conditional bodies reject
         * those event nodes. Llaminar has a stronger ordering authority: every
         * operation on a communicator enters this coordinator and every
         * producer/consumer edge names an explicit stream. Disabling NCCL's
         * redundant protocol therefore preserves the coordinator DAG while
         * keeping captured collective fragments legal inside WHILE/SWITCH.
         *
         * The variable must be fixed before the NCCL shared object or any
         * communicator is initialized. A conflicting external value is a fatal
         * configuration error; silently overriding it would make graph
         * behavior depend on initialization order.
         *
         * @param error Receives an actionable diagnostic on failure.
         * @return true when the process environment contains the required value.
         */
        bool installNCCLGraphOrderingPolicy(std::string &error)
        {
            const auto &configured =
                debugEnv().runtime_debug.nccl_graph_mixing_support;
            if (configured && *configured != "0")
            {
                error = std::string(kNCCLGraphMixingEnvironment) +
                        " must be 0 because Llaminar owns communicator "
                        "ordering and CUDA conditional graphs forbid NCCL's "
                        "mixing event nodes; received '" + *configured + "'";
                return false;
            }

            if (!configured &&
                ::setenv(kNCCLGraphMixingEnvironment, "0", /*overwrite=*/0) != 0)
            {
                error = std::string("Could not install ") +
                        kNCCLGraphMixingEnvironment +
                        "=0 before NCCL initialization (errno=" +
                        std::to_string(errno) + ")";
                return false;
            }
            return true;
        }
    }

    // ============================================================================
    // Helper Macros for Error Checking
    // ============================================================================

#define CUDA_CHECK(call, msg)                                                \
    do                                                                       \
    {                                                                        \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess)                                              \
        {                                                                    \
            last_error_ = std::string(msg) + ": " + cudaGetErrorString(err); \
            LOG_ERROR("[NCCLCoordinator] " << last_error_);                  \
            return false;                                                    \
        }                                                                    \
    } while (0)

// CUDA cleanup macro that silently handles "driver shutting down" errors
// These are expected during process exit when CUDA runtime shuts down before
// our cleanup code runs. We log at TRACE level for debugging if needed.
#define CUDA_CHECK_VOID(call)                                                              \
    do                                                                                     \
    {                                                                                      \
        cudaError_t err = (call);                                                          \
        if (err != cudaSuccess)                                                            \
        {                                                                                  \
            if (err == cudaErrorCudartUnloading)                                           \
            {                                                                              \
                LOG_TRACE("[NCCLCoordinator] " << #call                                    \
                                               << " skipped: CUDA runtime shutting down"); \
            }                                                                              \
            else                                                                           \
            {                                                                              \
                LOG_WARN("[NCCLCoordinator] " << #call << " failed: "                      \
                                              << cudaGetErrorString(err));                 \
            }                                                                              \
        }                                                                                  \
    } while (0)

#ifdef HAVE_NCCL
#define NCCL_CHECK(call, msg)                                                    \
    do                                                                           \
    {                                                                            \
        nccl::ncclResult_t r = (call);                                           \
        if (r != nccl::ncclSuccess)                                              \
        {                                                                        \
            last_error_ = std::string(msg) + ": " + nccl::ncclGetErrorString(r); \
            LOG_ERROR("[NCCLCoordinator] " << last_error_);                      \
            return false;                                                        \
        }                                                                        \
    } while (0)
#endif

    // ============================================================================
    // Type Conversion Helpers
    // ============================================================================

#ifdef HAVE_NCCL
    static nccl::ncclDataType_t toNcclDataType(CollectiveDataType dtype)
    {
        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
            return nccl::ncclFloat;
        case CollectiveDataType::FLOAT16:
            return nccl::ncclHalf;
        case CollectiveDataType::BFLOAT16:
            return nccl::ncclBfloat16;
        case CollectiveDataType::INT32:
            return nccl::ncclInt32;
        case CollectiveDataType::INT8:
            return nccl::ncclInt8;
        default:
            return nccl::ncclFloat;
        }
    }

    static nccl::ncclDataType_t toNcclDataTypeInt(int dtype_int)
    {
        switch (dtype_int)
        {
        case 0: // FLOAT32
            return nccl::ncclFloat;
        case 1: // FLOAT16
            return nccl::ncclHalf;
        case 2: // BFLOAT16
            return nccl::ncclBfloat16;
        case 3: // INT32
            return nccl::ncclInt32;
        case 4: // INT8
            return nccl::ncclInt8;
        default:
            return nccl::ncclFloat;
        }
    }

    static nccl::ncclRedOp_t toNcclRedOp(CollectiveOp op)
    {
        switch (op)
        {
        case CollectiveOp::ALLREDUCE_SUM:
        case CollectiveOp::REDUCE_SCATTER:
            return nccl::ncclSum;
        case CollectiveOp::ALLREDUCE_MAX:
            return nccl::ncclMax;
        case CollectiveOp::ALLREDUCE_MIN:
            return nccl::ncclMin;
        default:
            return nccl::ncclSum;
        }
    }

    static nccl::ncclRedOp_t toNcclRedOpInt(int op_int)
    {
        switch (op_int)
        {
        case 0: // SUM
            return nccl::ncclSum;
        case 1: // PROD
            return nccl::ncclProd;
        case 2: // MIN
            return nccl::ncclMin;
        case 3: // MAX
            return nccl::ncclMax;
        default:
            return nccl::ncclSum;
        }
    }

    static int toDataTypeInt(CollectiveDataType dtype)
    {
        return static_cast<int>(dtype);
    }

    static int toOpInt(CollectiveOp op)
    {
        switch (op)
        {
        case CollectiveOp::ALLREDUCE_SUM:
        case CollectiveOp::REDUCE_SCATTER:
            return 0; // SUM
        case CollectiveOp::ALLREDUCE_MAX:
            return 3; // MAX
        case CollectiveOp::ALLREDUCE_MIN:
            return 2; // MIN
        default:
            return 0; // SUM
        }
    }
#endif

    // ============================================================================
    // Constructor / Destructor
    // ============================================================================

    NCCLCoordinator::NCCLCoordinator()
    {
        LOG_DEBUG("[NCCLCoordinator] Created");
    }

    NCCLCoordinator::NCCLCoordinator(RankOrderedPeerPushRequest request)
        : rank_ordered_request_(request)
    {
        LOG_DEBUG("[NCCLCoordinator] Created");
    }

    NCCLCoordinator::~NCCLCoordinator()
    {
        LOG_DEBUG("[NCCLCoordinator] Destroying");
        if (initialized_.load() || running_.load() || coordinator_thread_.joinable())
        {
            shutdown();
        }
        LOG_DEBUG("[NCCLCoordinator] Destroyed");
    }

    // ============================================================================
    // Lifecycle
    // ============================================================================

    bool NCCLCoordinator::initialize(const std::vector<int> &device_ordinals)
    {
#ifdef HAVE_NCCL
        if (initialized_.load())
        {
            LOG_WARN("[NCCLCoordinator] Already initialized, shutting down first");
            shutdown();
        }

        if (device_ordinals.empty())
        {
            last_error_ = "No device ordinals provided";
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            return false;
        }

        // Authenticate all participants before creating a worker or native
        // resources. The worker later borrows these same immutable records.
        try
        {
            initializeCUDAHardwareMetadata();
            for (const int ordinal : device_ordinals)
                (void)cudaHardwareMetadata().at(ordinal);
        }
        catch (const std::exception &error)
        {
            last_error_ = std::string("NCCL physical device admission: ") + error.what();
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            return false;
        }

        if (!installNCCLGraphOrderingPolicy(last_error_))
        {
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            return false;
        }

        // Ensure NCCL is loaded
        if (!nccl::load())
        {
            const char *err = nccl::getLastError();
            last_error_ = std::string("Failed to load NCCL: ") + (err ? err : "unknown error");
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            return false;
        }

        // Store device ordinals
        device_ordinals_ = device_ordinals;
        num_devices_ = static_cast<int>(device_ordinals.size());

        LOG_DEBUG("[NCCLCoordinator] Initializing with " << num_devices_ << " devices: "
                                                         << [&]()
                  {
                  std::string s;
                  for (int i = 0; i < num_devices_; ++i)
                  {
                      if (i > 0) s += ", ";
                      s += std::to_string(device_ordinals_[i]);
                  }
                  return s; }());

        // Reset state
        init_success_.store(false);
        init_complete_.store(false);
        running_.store(false);

        {
            // Native initializer/proxy children inherit this control worker's
            // admitted partition. Native setup may further bind its own thread;
            // restore only the creator before waiting for that independent work.
            const ScopedOpenMPPartitionAffinity control_affinity;
            coordinator_thread_ = std::thread(&NCCLCoordinator::coordinatorLoop, this);
        }

        // Wait for initialization to complete
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]()
                           { return init_complete_.load(); });
        }

        if (!init_success_.load())
        {
            // Initialization failed - join thread
            if (coordinator_thread_.joinable())
            {
                coordinator_thread_.join();
            }
            LOG_ERROR("[NCCLCoordinator] Initialization failed: " << last_error_);
            return false;
        }

        initialized_.store(true);
        LOG_INFO("[NCCLCoordinator] Initialized with " << num_devices_ << " GPU(s)");
        return true;
#else
        last_error_ = "NCCL not available (HAVE_NCCL not defined)";
        LOG_ERROR("[NCCLCoordinator] " << last_error_);
        return false;
#endif
    }

    void NCCLCoordinator::shutdown()
    {
        if (!initialized_.load() && !running_.load() && !coordinator_thread_.joinable())
        {
            return;
        }

        LOG_DEBUG("[NCCLCoordinator] Shutting down");

        // Signal coordinator thread to stop
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            running_.store(false);
        }
        queue_cv_.notify_all();

        // Wait for coordinator thread to finish
        if (coordinator_thread_.joinable())
        {
            coordinator_thread_.join();
        }

        initialized_.store(false);
        LOG_INFO("[NCCLCoordinator] Shutdown complete");
    }

    void NCCLCoordinator::abortCommunicators()
    {
#ifdef HAVE_NCCL
        std::lock_guard<std::mutex> abort_lock(abort_mutex_);

        /*
         * NVIDIA requires every active rank in a communicator to enter
         * ncclCommAbort. A serial loop is therefore self-deadlocking for a
         * single-process clique: rank zero can wait for rank one before the
         * host has even called rank one's abort. This was observed directly in
         * CUDAx2 failure teardown as pncclCommAbort waiting forever while the
         * RankOrchestrator destructor joined the failure-callback thread.
         *
         * First close admission and detach every handle from ordinary cleanup.
         * Then launch one host thread per active local rank, so all ranks enter
         * NCCL before this owner joins any of them. Thread creation is confined
         * to the fatal teardown path; no inference or graph-capture path can
         * reach it.
         */
        initialized_.store(false, std::memory_order_release);

        std::vector<void *> communicators = comms_;
        size_t active_count = 0;
        for (void *communicator : communicators)
            active_count += communicator != nullptr ? 1U : 0U;

        LOG_WARN("[NCCLCoordinator] Aborting " << active_count
                                                << " active communicator ranks concurrently");

        std::vector<cudaError_t> device_results(
            communicators.size(), cudaSuccess);
        std::vector<nccl::ncclResult_t> abort_results(
            communicators.size(), nccl::ncclSuccess);
        std::vector<std::thread> abort_threads;
        abort_threads.reserve(active_count);

        {
            // Outer host retirement grants independent abort helpers the rank's
            // admitted partition. An active OpenMP caller instead retains its
            // assigned compute/subpartition mask; this any-thread failure API
            // must not expand placement beyond that caller's explicit context.
            std::optional<ScopedOpenMPPartitionAffinity> control_affinity;
            if (active_count != 0 && omp_get_level() == 0)
                control_affinity.emplace();
            for (size_t rank = 0; rank < communicators.size(); ++rank)
            {
                if (!communicators[rank])
                    continue;
                abort_threads.emplace_back([&, rank]()
                {
                    if (rank >= device_ordinals_.size())
                    {
                        device_results[rank] = cudaErrorInvalidDevice;
                        abort_results[rank] = nccl::ncclInvalidArgument;
                        return;
                    }
                    device_results[rank] = cudaSetDevice(device_ordinals_[rank]);
                    if (device_results[rank] != cudaSuccess)
                    {
                        abort_results[rank] = nccl::ncclUnhandledCudaError;
                        return;
                    }
                    abort_results[rank] = nccl::ncclCommAbort(
                        static_cast<nccl::ncclComm_t>(communicators[rank]));
                });
            }
        } // Restore the creator before joining helpers or cleaning handles.

        /* All active ranks have entered their abort call before any join. */
        for (std::thread &thread : abort_threads)
            thread.join();

        /*
         * Keep the published handle table read-only while abort interrupts a
         * caller that already passed the admission flag. Once every NCCL abort
         * has returned, no operation can still own a live handle and ordinary
         * coordinator cleanup must see only null entries.
         */
        // Their memory stays charged to the process on purpose: after an abort nobody can say what came back, and a plan may be too
        // careful but never too small. A start that is refused before it was charged keeps its first reading for cleanupOnThread().
        charged_setup_bytes_.clear();
        std::fill(comms_.begin(), comms_.end(), nullptr);

        for (size_t rank = 0; rank < communicators.size(); ++rank)
        {
            if (!communicators[rank])
                continue;
            if (device_results[rank] != cudaSuccess)
            {
                LOG_ERROR("[NCCLCoordinator] Fatal CUDA device selection failure while aborting rank "
                          << rank << " device="
                          << (rank < device_ordinals_.size()
                                  ? device_ordinals_[rank]
                                  : -1)
                          << " error="
                          << cudaGetErrorString(device_results[rank]));
                continue;
            }
            if (abort_results[rank] != nccl::ncclSuccess)
            {
                LOG_ERROR("[NCCLCoordinator] ncclCommAbort failed for rank "
                          << rank << " device=" << device_ordinals_[rank]
                          << " error="
                          << nccl::ncclGetErrorString(abort_results[rank]));
            }
        }

        // Signal coordinator thread to stop (it may be waiting)
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            running_.store(false);
        }
        queue_cv_.notify_all();

        LOG_WARN("[NCCLCoordinator] Concurrent communicator abort complete");
#else
        LOG_WARN("[NCCLCoordinator] abortCommunicators() called but NCCL not available");
#endif
    }

    // ============================================================================
    // Synchronization with Device Workers
    // ============================================================================

    void *NCCLCoordinator::getCompletionEvent(int device_idx) const
    {
        if (device_idx < 0 || device_idx >= static_cast<int>(completion_events_.size()))
        {
            LOG_ERROR("[NCCLCoordinator] Invalid device_idx " << device_idx);
            return nullptr;
        }
        return completion_events_[device_idx];
    }

    void NCCLCoordinator::waitForDeviceEvent(int device_idx, void *worker_event)
    {
#ifdef HAVE_NCCL
        if (device_idx < 0 || device_idx >= static_cast<int>(streams_.size()))
        {
            LOG_ERROR("[NCCLCoordinator] Invalid device_idx " << device_idx);
            return;
        }

        if (worker_event == nullptr)
        {
            return;
        }

        cudaStream_t stream = static_cast<cudaStream_t>(streams_[device_idx]);
        cudaEvent_t event = static_cast<cudaEvent_t>(worker_event);

        CUDA_CHECK_VOID(cudaStreamWaitEvent(stream, event, 0));
#endif
    }

    void NCCLCoordinator::setComputeStreams(const std::vector<void *> &compute_streams)
    {
#ifdef HAVE_NCCL
        if (static_cast<int>(compute_streams.size()) != num_devices_)
        {
            LOG_ERROR("[NCCLCoordinator] setComputeStreams: expected " << num_devices_
                                                                       << " streams, got " << compute_streams.size());
            return;
        }

        compute_streams_ = compute_streams;

        // Pre-create events for stream-level pre-sync
        // Destroy any existing events first
        for (auto &evt : compute_events_)
        {
            if (evt)
                CUDA_CHECK_VOID(cudaEventDestroy(static_cast<cudaEvent_t>(evt)));
        }
        compute_events_.resize(num_devices_);

        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                LOG_ERROR("[NCCLCoordinator] setComputeStreams: cudaSetDevice failed for device "
                          << device_ordinals_[i] << ": " << cudaGetErrorString(err));
                compute_streams_.clear();
                compute_events_.clear();
                return;
            }

            cudaEvent_t evt;
            err = cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
            if (err != cudaSuccess)
            {
                LOG_ERROR("[NCCLCoordinator] setComputeStreams: cudaEventCreate failed for device "
                          << device_ordinals_[i] << ": " << cudaGetErrorString(err));
                compute_streams_.clear();
                compute_events_.clear();
                return;
            }
            compute_events_[i] = static_cast<void *>(evt);
        }

        LOG_INFO("[NCCLCoordinator] Registered " << num_devices_ << " compute streams for stream-level pre-sync");
#endif
    }

    // ============================================================================
    // Work Queue Implementation
    // ============================================================================

    void NCCLCoordinator::enqueueWork(std::function<void()> work)
    {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            work_queue_.push(std::move(work));
        }
        queue_cv_.notify_one();
    }

    // ============================================================================
    // Coordinator Thread Implementation
    // ============================================================================

    /**
     * @brief Initialize, atomically publish readiness, then drain the original work queue.
     * @note Readiness and shutdown use the same predicate mutex. The complete
     * running outcome precedes init_complete so an immediate owner retirement
     * cannot be overwritten or lose its notification before worker waiting.
     */
    void NCCLCoordinator::coordinatorLoop()
    {
        LOG_TRACE("[NCCLCoordinator] Coordinator thread starting");

        // Initialize on this thread
        initializeOnThread();

        // Publish the whole ready outcome while holding the constructor's
        // predicate mutex. An immediate shutdown may clear running_ after this
        // publication; the worker must never overwrite that stop afterwards.
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            running_.store(init_success_.load());
            init_complete_.store(true);
        }
        queue_cv_.notify_all();

        if (!init_success_.load())
        {
            LOG_ERROR("[NCCLCoordinator] Initialization failed on coordinator thread");
            return;
        }

        LOG_TRACE("[NCCLCoordinator] Coordinator loop started");

        // Main work loop
        while (true)
        {
            std::function<void()> work;

            {
                std::unique_lock<std::mutex> lock(queue_mutex_);

                // Wait for work or shutdown
                queue_cv_.wait(lock, [this]()
                               { return !running_.load() || !work_queue_.empty(); });

                // Check for shutdown (drain queue first)
                if (!running_.load() && work_queue_.empty())
                {
                    break;
                }

                // Dequeue work
                if (!work_queue_.empty())
                {
                    work = std::move(work_queue_.front());
                    work_queue_.pop();
                }
            }

            // Execute work outside of lock
            if (work)
            {
                try
                {
                    work();
                }
                catch (const std::exception &e)
                {
                    LOG_ERROR("[NCCLCoordinator] Exception in work: " << e.what());
                }
                catch (...)
                {
                    LOG_ERROR("[NCCLCoordinator] Unknown exception in work");
                }
            }
        }

        // Cleanup before exiting
        cleanupOnThread();
        LOG_TRACE("[NCCLCoordinator] Coordinator loop exited");
    }

    void NCCLCoordinator::initializeOnThread()
    {
#ifdef HAVE_NCCL
        LOG_TRACE("[NCCLCoordinator] Initializing NCCL resources on coordinator thread");

        // Resize vectors
        comms_.resize(num_devices_, nullptr);
        streams_.resize(num_devices_, nullptr);
        completion_events_.resize(num_devices_, nullptr);

        // Step 1: Create per-device streams and events
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " +
                              cudaGetErrorString(err);
                LOG_ERROR("[NCCLCoordinator] " << last_error_);
                cleanupOnThread();
                return;
            }

            // Create stream (non-blocking for better concurrency)
            cudaStream_t stream;
            err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaStreamCreate failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " +
                              cudaGetErrorString(err);
                LOG_ERROR("[NCCLCoordinator] " << last_error_);
                cleanupOnThread();
                return;
            }
            streams_[i] = static_cast<void *>(stream);

            // Create completion event (disable timing for performance)
            cudaEvent_t event;
            err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaEventCreate failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " +
                              cudaGetErrorString(err);
                LOG_ERROR("[NCCLCoordinator] " << last_error_);
                cleanupOnThread();
                return;
            }
            completion_events_[i] = static_cast<void *>(event);

            LOG_TRACE("[NCCLCoordinator] Created stream and event for device " << device_ordinals_[i]);
        }

        const auto free_before = freeBytesOnThread();
        if (!free_before)
        {
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            cleanupOnThread();
            return;
        }
        setup_free_bytes_ = *free_before;

        // Step 2: Create the shared communicator identity. Each rank below
        // receives this exact value, which lets NCCL construct one clique.
        nccl::ncclUniqueId unique_id{};
        const nccl::ncclResult_t id_result = nccl::ncclGetUniqueId(&unique_id);
        if (id_result != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGetUniqueId failed: ") +
                          nccl::ncclGetErrorString(id_result);
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            cleanupOnThread();
            return;
        }

        // Step 3: Initialize all ranks concurrently. Blocking rank
        // initialization is a clique operation: launching one host thread per
        // rank allows every participant to rendezvous without the global
        // environment mutation required by ncclCommInitAll.
        //
        // netName configures only NCCL's network module. NCCL still evaluates
        // CUDA P2P first and shared memory second, so enabling P2P on this host
        // in the future requires no code change.
        // Authenticate the complete physical pair once during construction.
        // Peer reachability, not a launch-time guess, distinguishes this SHM
        // measurement from a future peer/NVLink-connected installation.
        std::vector<NCCLCardIdentity> cards;
        cards.reserve(num_devices_);
        for (int i = 0; i < num_devices_; ++i)
        {
            const auto &card = cudaHardwareMetadata().at(device_ordinals_[i]);
            cards.push_back({.name = card.name, .ordinal = device_ordinals_[i],
                .architecture_major = card.sm_major, .architecture_minor = card.sm_minor,
                .multiprocessors = card.sm_count, .memory_bytes = card.total_memory});
        }
        std::vector<NCCLPeerAccess> directed_peers;
        if (num_devices_ == 2)
            for (int i = 0; i < 2; ++i)
            {
                int available = 0;
                if (const auto error = cudaDeviceCanAccessPeer(&available, device_ordinals_[i], device_ordinals_[1 - i]); error != cudaSuccess)
                {
                    last_error_ = std::string("NCCL profile peer identity: ") + cudaGetErrorString(error);
                    LOG_ERROR("[NCCLCoordinator] " << last_error_);
                    cleanupOnThread();
                    return;
                }
                directed_peers.push_back(available ? NCCLPeerAccess::Available : NCCLPeerAccess::Unavailable);
            }
        communicator_policy_ = selectNCCLCommunicatorPolicy(CollectiveScope::LOCAL, cards, directed_peers);
        std::vector<nccl::ncclResult_t> init_results(
            num_devices_,
            nccl::ncclInternalError);
        std::vector<std::string> cuda_errors(num_devices_);
        std::vector<std::thread> init_threads;
        init_threads.reserve(num_devices_);

        for (int i = 0; i < num_devices_; ++i)
        {
            init_threads.emplace_back([&, i]()
                                      {
                const cudaError_t set_device_result =
                    cudaSetDevice(device_ordinals_[i]);
                if (set_device_result != cudaSuccess)
                {
                    cuda_errors[i] = cudaGetErrorString(set_device_result);
                    return;
                }

                nccl::ncclComm_t comm = nullptr;
                init_results[i] = nccl::ncclCommInitRankWithPolicy(
                    &comm,
                    num_devices_,
                    unique_id,
                    i,
                    communicator_policy_);
                if (init_results[i] == nccl::ncclSuccess)
                {
                    comms_[i] = static_cast<void *>(comm);
                } });
        }

        for (std::thread &thread : init_threads)
        {
            thread.join();
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            if (!cuda_errors[i].empty())
            {
                last_error_ = "cudaSetDevice failed for NCCL rank " +
                              std::to_string(i) + ": " + cuda_errors[i];
                LOG_ERROR("[NCCLCoordinator] " << last_error_);
                cleanupOnThread();
                return;
            }
            if (init_results[i] != nccl::ncclSuccess)
            {
                last_error_ = "ncclCommInitRankConfig failed for NCCL rank " +
                              std::to_string(i) + ": " +
                              nccl::ncclGetErrorString(init_results[i]);
                LOG_ERROR("[NCCLCoordinator] " << last_error_);
                cleanupOnThread();
                return;
            }
            LOG_TRACE("[NCCLCoordinator] Initialized NCCL comm for device " << device_ordinals_[i]);
            PerfStatsCollector::addCounter("collective", "native_communicator_profile_bindings", 1.0,
                "setup", DeviceId::cuda(device_ordinals_[i]).toString(),
                {{"profile", std::string(ncclCommunicatorProfileName(communicator_policy_.profile))},
                 {"requested_channel_budget", std::to_string(ncclCommunicatorChannelBudget(communicator_policy_.profile))},
                 {"network", "Socket"}});
        }

        if (!connectCommunicatorsOnThread() || !chargeSetupMemoryOnThread())
        {
            LOG_ERROR("[NCCLCoordinator] " << last_error_);
            cleanupOnThread();
            return;
        }

        // Evaluate arbitrary-size (N >= 2) complete directed CUDA P2P clique for direct peer-push.
        rank_ordered_push_selected_ = false;
        rank_ordered_resources_.clear();
        rank_ordered_state_ = RankOrderedPreparationState::Unselected;
        if (rank_ordered_request_ == RankOrderedPeerPushRequest::Required ||
            (rank_ordered_request_ == RankOrderedPeerPushRequest::Automatic && num_devices_ >= 2))
        {
            bool complete_p2p = (num_devices_ >= 2);
            for (int i = 0; complete_p2p && i < num_devices_; ++i)
            {
                for (int j = 0; complete_p2p && j < num_devices_; ++j)
                {
                    if (i == j) continue;
                    int can_access = 0;
                    const cudaError_t err = cudaDeviceCanAccessPeer(&can_access, device_ordinals_[i], device_ordinals_[j]);
                    if (err != cudaSuccess)
                    {
                        last_error_ = std::string("CUDA peer access query failed: ") + cudaGetErrorString(err);
                        LOG_ERROR("[NCCLCoordinator] " << last_error_);
                        cleanupOnThread();
                        return;
                    }
                    complete_p2p = can_access != 0;
                }
            }
            try
            {
                // Recheck the live communicator, never trust an earlier plan's observation.
                std::size_t min_residency = std::numeric_limits<std::size_t>::max();
                for (int i = 0; complete_p2p && i < num_devices_; ++i)
                {
                    std::size_t capacity = 0;
                    if (cudaSetDevice(device_ordinals_[i]) != cudaSuccess || !cudaPeerPushResidentCapacity(capacity))
                        throw std::runtime_error("CUDA peer-push residency query failed on ordinal " +
                                                 std::to_string(device_ordinals_[i]));
                    min_residency = std::min(min_residency, capacity);
                }
                rank_ordered_resources_ = quoteCUDAPeerPush(device_ordinals_, rank_ordered_request_,
                    complete_p2p ? PeerAccessCoverage::Complete : PeerAccessCoverage::Partial, min_residency);
                if (!rank_ordered_resources_.empty())
                {
                    rank_ordered_push_selected_ = true;
                    rank_ordered_bank_elements_ = cudaPeerPushBankElements(min_residency);
                    rank_ordered_state_ = RankOrderedPreparationState::Quoted;
                    LOG_INFO("[NCCLCoordinator] Quoted CUDA direct P2P peer-push for "
                             << num_devices_ << " GPUs (blocks=" << PeerPushLayout::blocksFor(rank_ordered_bank_elements_)
                             << ", residency=" << min_residency
                             << ", bytes/gpu=" << rank_ordered_resources_.front().device_bytes << ")");
                }
            }
            catch (const std::exception &error)
            {
                last_error_ = std::string("CUDA direct peer-push cold quotation failed: ") + error.what();
                LOG_ERROR("[NCCLCoordinator] " << last_error_);
                cleanupOnThread();
                return;
            }
        }

        init_success_.store(true);
        LOG_INFO("[NCCLCoordinator] Native communicator profile="
            << ncclCommunicatorProfileName(communicator_policy_.profile)
            << " requested_channel_budget=" << ncclCommunicatorChannelBudget(communicator_policy_.profile));
        LOG_DEBUG("[NCCLCoordinator] NCCL resources initialized on coordinator thread");
#else
        last_error_ = "NCCL not available (HAVE_NCCL not defined)";
        LOG_ERROR("[NCCLCoordinator] " << last_error_);
#endif
    }

    std::optional<std::vector<long long>> NCCLCoordinator::freeBytesOnThread()
    {
#ifdef HAVE_NCCL
        std::vector<long long> result;
        for (const int ordinal : device_ordinals_)
        {
            std::size_t free = 0, total = 0;
            auto error = cudaSetDevice(ordinal);
            if (error == cudaSuccess) error = cudaMemGetInfo(&free, &total);
            if (error != cudaSuccess)
            {
                last_error_ = "NCCL setup memory: free bytes of device " + std::to_string(ordinal) +
                              " could not be read: " + cudaGetErrorString(error);
                return std::nullopt;
            }
            result.push_back(static_cast<long long>(free));
        }
        return result;
#else
        return std::nullopt;
#endif
    }

    bool NCCLCoordinator::chargeSetupMemoryOnThread()
    {
#ifdef HAVE_NCCL
        const auto free_after = freeBytesOnThread();
        if (!free_after) return false;
        const auto before = std::exchange(setup_free_bytes_, {});
        bool good = true;
        for (std::size_t i = 0; i < before.size(); ++i)
        {
            const auto taken = before[i] - (*free_after)[i];
            const auto device = DeviceId::cuda(device_ordinals_[i]);
            const auto bound = static_cast<long long>(nativeCollectiveUpperBytes(
                DeviceType::CUDA, 1, NativeCollectiveProcessMemory::heldBytes(device) != 0u, num_devices_ == 2).value());
            const auto held = NativeCollectiveProcessMemory::charge(device, taken);
            charged_setup_bytes_.push_back(static_cast<std::size_t>(std::max(taken, 0ll)));
            LOG_INFO("[NCCLCoordinator] Setup memory on cuda:" << device_ordinals_[i] << ": this communicator "
                     << taken << " bytes (bound " << bound << "), held by NCCL in this process " << held << " bytes");
            if (taken > bound)
                LOG_WARN("[NCCLCoordinator] " << cudaHardwareMetadata().at(device_ordinals_[i]).name << " took " << taken
                         << " bytes for a communicator, more than the bound of " << bound
                         << "; the plan uses the real amount, the row in NativeCollectiveQualifiedLimits.h needs a new value");
            if (held > 0) continue;
            last_error_ = "NCCL setup memory: device " + std::to_string(device_ordinals_[i]) + " holds " + std::to_string(held) +
                          " bytes with a live communicator; something else changed its memory in that moment";
            good = false;
        }
        return good;
#else
        return false;
#endif
    }

    bool NCCLCoordinator::connectCommunicatorsOnThread()
    {
#ifdef HAVE_NCCL
        constexpr auto deadline = std::chrono::seconds(30);
        // Sums from 2 MiB on take a further buffer, once in a process. FP32 takes the largest one, which the other sums and
        // reduce-scatter share: 52 MiB beside the 658 MiB of the communicator on H100 with NCCL's automatic profile.
        constexpr std::size_t sum_values = (std::size_t{2} << 20) / sizeof(float);
        const std::size_t capacity = std::max(sum_values, static_cast<std::size_t>(num_devices_) + 1u);
        std::vector<float *> values(static_cast<std::size_t>(num_devices_), nullptr);
        const auto fail = [this](const char *what, int device, const char *why)
        {
            last_error_ = std::string("NCCL setup collective: ") + what + " failed for device " +
                          std::to_string(device_ordinals_[device]) + ": " + why;
            return false;
        };
        IBackend *const backend = getCUDABackend();
        if (!backend) return fail("backend allocation", 0, "CUDA backend is unavailable");
        const auto run = [&]
        {
            for (int i = 0; i < num_devices_; ++i)
            {
                const auto bytes = capacity * sizeof(float);
                if (const auto error = cudaSetDevice(device_ordinals_[i]); error != cudaSuccess)
                    return fail("cudaSetDevice", i, cudaGetErrorString(error));
                values[i] = static_cast<float *>(backend->allocate(bytes, device_ordinals_[i]));
                if (!values[i]) return fail("backend allocation", i, "CUDA backend returned null");
                if (const auto error = cudaMemsetAsync(values[i], 0, bytes, static_cast<cudaStream_t>(streams_[i])); error != cudaSuccess)
                    return fail("cudaMemsetAsync", i, cudaGetErrorString(error));
            }
            // NCCL may connect the algorithms of a sum and of a gather separately.
            for (const bool gather : {false, true})
            {
                auto result = nccl::ncclGroupStart();
                if (result != nccl::ncclSuccess) return fail("ncclGroupStart", 0, nccl::ncclGetErrorString(result));
                int failed = -1;
                for (int i = 0; i < num_devices_ && failed < 0; ++i)
                {
                    const auto type = toNcclDataTypeInt(toDataTypeInt(CollectiveDataType::FLOAT32));
                    const auto comm = static_cast<nccl::ncclComm_t>(comms_[i]);
                    const auto stream = static_cast<cudaStream_t>(streams_[i]);
                    if (const auto error = cudaSetDevice(device_ordinals_[i]); error != cudaSuccess)
                    {
                        (void)nccl::ncclGroupEnd();
                        return fail("cudaSetDevice", i, cudaGetErrorString(error));
                    }
                    result = gather
                        ? nccl::ncclAllGather(values[i], values[i] + 1, 1, type, comm, stream)
                        : nccl::ncclAllReduce(values[i], values[i], sum_values, type,
                              toNcclRedOpInt(toOpInt(CollectiveOp::ALLREDUCE_SUM)), comm, stream);
                    if (result != nccl::ncclSuccess) failed = i;
                }
                const auto ended = nccl::ncclGroupEnd();
                if (failed >= 0) return fail(gather ? "ncclAllGather" : "ncclAllReduce", failed, nccl::ncclGetErrorString(result));
                if (ended != nccl::ncclSuccess) return fail("ncclGroupEnd", 0, nccl::ncclGetErrorString(ended));
            }
            return true;
        };
        bool good = run();
        // Also after a failure: a buffer may only go back once no queued work can touch it.
        const auto until = std::chrono::steady_clock::now() + deadline;
        for (int i = 0; i < num_devices_; ++i)
        {
            if (!values[i]) continue;
            cudaError_t state = cudaSetDevice(device_ordinals_[i]);
            if (state == cudaSuccess)
                while ((state = cudaStreamQuery(static_cast<cudaStream_t>(streams_[i]))) == cudaErrorNotReady &&
                       std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
            if (state == cudaSuccess)
            {
                try
                {
                    backend->free(values[i], device_ordinals_[i]);
                }
                catch (const std::exception &error)
                {
                    if (good) good = fail("backend free", i, error.what());
                }
                continue;
            }
            if (good) good = fail("completion", i, state == cudaErrorNotReady ? "no end within 30 s" : cudaGetErrorString(state));
            // The start is refused. Destroying would wait for the same work, so all ranks abort together. The buffers that this
            // work may still touch stay with the process.
            abortCommunicators();
            return false;
        }
        return good;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    void NCCLCoordinator::cleanupOnThread()
    {
#ifdef HAVE_NCCL
        LOG_TRACE("[NCCLCoordinator] Cleaning up NCCL resources on coordinator thread");

        const bool charged = !charged_setup_bytes_.empty();
        const auto failure = last_error_;
        const auto free_before = charged ? freeBytesOnThread() : std::nullopt;

        // Destroy NCCL communicators
        for (int i = 0; i < static_cast<int>(comms_.size()); ++i)
        {
            if (comms_[i] != nullptr)
            {
                if (i < static_cast<int>(device_ordinals_.size()))
                {
                    CUDA_CHECK_VOID(cudaSetDevice(device_ordinals_[i]));
                }
                nccl::ncclCommDestroy(static_cast<nccl::ncclComm_t>(comms_[i]));
                comms_[i] = nullptr;
            }
        }
        comms_.clear();

        // NCCL keeps a part for the process. An unreadable card stays charged in full; a refused start is charged with what is left of it.
        if (charged || !setup_free_bytes_.empty())
        {
            const auto free_after = freeBytesOnThread();
            for (std::size_t i = 0; free_after && i < free_after->size(); ++i)
            {
                const auto device = DeviceId::cuda(device_ordinals_[i]);
                if (!charged)
                    (void)NativeCollectiveProcessMemory::charge(device, std::max(setup_free_bytes_[i] - (*free_after)[i], 0ll));
                else if (free_before)
                    (void)NativeCollectiveProcessMemory::release(device, (*free_after)[i] - (*free_before)[i], charged_setup_bytes_[i]);
            }
            charged_setup_bytes_.clear();
            setup_free_bytes_.clear();
        }
        last_error_ = failure; // The reason of a refused start survives this cleanup.

        // Release peer-push PMA-owned device buffers before tearing down streams.
        rank_ordered_state_ = RankOrderedPreparationState::Retired;
        rank_ordered_attachment_.reset();
        rank_ordered_resources_.clear();

        // Destroy completion events
        for (int i = 0; i < static_cast<int>(completion_events_.size()); ++i)
        {
            if (completion_events_[i] != nullptr)
            {
                if (i < static_cast<int>(device_ordinals_.size()))
                {
                    CUDA_CHECK_VOID(cudaSetDevice(device_ordinals_[i]));
                }
                CUDA_CHECK_VOID(cudaEventDestroy(static_cast<cudaEvent_t>(completion_events_[i])));
                completion_events_[i] = nullptr;
            }
        }
        completion_events_.clear();

        // Destroy streams
        for (int i = 0; i < static_cast<int>(streams_.size()); ++i)
        {
            if (streams_[i] != nullptr)
            {
                if (i < static_cast<int>(device_ordinals_.size()))
                {
                    CUDA_CHECK_VOID(cudaSetDevice(device_ordinals_[i]));
                }
                CUDA_CHECK_VOID(cudaStreamDestroy(static_cast<cudaStream_t>(streams_[i])));
                streams_[i] = nullptr;
            }
        }
        streams_.clear();

        LOG_TRACE("[NCCLCoordinator] Cleanup complete");
#endif
    }

    // ============================================================================
    // Collective Operations - Public API (thread-safe, queued)
    // ============================================================================

    bool NCCLCoordinator::allreduceMulti(const std::vector<void *> &buffers, size_t count,
                                         CollectiveDataType dtype, CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") doesn't match device count (" + std::to_string(num_devices_) + ")";
            return false;
        }

        return submitAndWait([&]()
                             { return doAllreduceMulti(buffers, count, toDataTypeInt(dtype), toOpInt(op)); });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceMultiAndSynchronize(const std::vector<void *> &buffers, size_t count,
                                                       CollectiveDataType dtype, CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") doesn't match device count (" + std::to_string(num_devices_) + ")";
            return false;
        }

        return submitAndWait([&]()
                             {
            if (!doAllreduceMulti(buffers, count, toDataTypeInt(dtype), toOpInt(op)))
            {
                return false;
            }
            return doSynchronizeAll(); });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceMultiWithComputeDeps(const std::vector<void *> &buffers, size_t count,
                                                        CollectiveDataType dtype, CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count (" + std::to_string(buffers.size()) +
                          ") doesn't match device count (" + std::to_string(num_devices_) + ")";
            return false;
        }

        // Compute-stream registration is the ownership contract for this API.
        if (compute_streams_.empty() ||
            static_cast<int>(compute_streams_.size()) != num_devices_)
        {
            last_error_ =
                "allreduceMultiWithComputeDeps requires one registered compute stream per device; "
                "synchronous fallback is forbidden";
            return false;
        }

        // Direct execution on caller thread — bypasses submitAndWait coordinator
        // thread roundtrip (~25-35µs savings per call). Safe because:
        // 1. LocalTPContext barrier ensures only ONE thread calls this at a time
        // 2. Coordinator thread is sleeping (no queued work during inference)
        // 3. direct_exec_mutex_ prevents any rare concurrent coordinator access
        {
            std::lock_guard<std::mutex> lock(direct_exec_mutex_);
            if (!doAllreduceMulti(buffers, count, toDataTypeInt(dtype), toOpInt(op)))
            {
                return false;
            }
            return doInsertComputeStreamDeps();
        }
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceMultiOnStreams(const std::vector<void *> &buffers, size_t count,
                                                  CollectiveDataType dtype, CollectiveOp op,
                                                  const std::vector<void *> &streams)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_devices_) ||
            streams.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer/stream count does not match device count";
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            if (!buffers[i])
            {
                last_error_ = "Null allreduce buffer for device " + std::to_string(i);
                return false;
            }
            if (!streams[i])
            {
                last_error_ = "Null allreduce stream for device " + std::to_string(i);
                return false;
            }
        }

        ScopedCudaDeviceRestore restore_caller_device;
        std::lock_guard<std::mutex> lock(direct_exec_mutex_);

        if (rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            (dtype == CollectiveDataType::FLOAT32 || dtype == CollectiveDataType::FLOAT16) &&
            op == CollectiveOp::ALLREDUCE_SUM &&
            count > 0 && count <= (dtype == CollectiveDataType::FLOAT32 ? kCUDAPeerPushLLEconomicalMaxFP32 : kCUDAPeerPushLLEconomicalMaxFP16))
        {
            for (int i = 0; i < num_devices_; ++i)
            {
                cudaError_t err = cudaSetDevice(device_ordinals_[i]);
                if (err != cudaSuccess)
                {
                    last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                    return false;
                }
                const bool accepted = (dtype == CollectiveDataType::FLOAT32)
                    ? launchCUDAPeerPushFP32(
                          rank_ordered_attachment_->storage.at(i)->binding(),
                          static_cast<const float *>(buffers[i]),
                          static_cast<float *>(buffers[i]),
                          nullptr, 1, count, nullptr, nullptr, streams[i])
                    : launchCUDAPeerPushFP16(
                          rank_ordered_attachment_->storage.at(i)->binding(),
                          buffers[i], buffers[i],
                          nullptr, 1, count, nullptr, nullptr, streams[i]);
                if (!accepted)
                {
                    last_error_ = "CUDA peer-push multi-stream allreduce enqueue failed";
                    return false;
                }
            }
            return true;
        }

        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams[i]);
            r = nccl::ncclAllReduce(
                buffers[i], buffers[i], count,
                toNcclDataTypeInt(toDataTypeInt(dtype)), toNcclRedOpInt(toOpInt(op)),
                comm, stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclAllReduce(on-stream group) failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " +
                              nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceWithSidebandsMultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
        const std::vector<void *> &streams,
        const std::vector<NativeCollectiveRows> &live_rows)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_devices_) ||
            streams.size() != static_cast<size_t>(num_devices_) ||
            (!live_rows.empty() && live_rows.size() != static_cast<size_t>(num_devices_)))
        {
            last_error_ = "Buffer/stream count does not match device count";
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            // Validate the complete bundle before opening a native group. Each
            // GPU owns a distinct count pointer, never a host-read row value.
            if (!live_rows.empty() &&
                (live_rows[i].bankElements() != count ||
                 live_rows[i].elementsPerRow() != live_rows.front().elementsPerRow() ||
                 (live_rows[i].rows().countOwner() != nullptr) !=
                     (live_rows.front().rows().countOwner() != nullptr) ||
                 !nativeCollectiveRowsValid(NativeRowCollective::AllReduce,
                     buffers[i], buffers[i], live_rows[i], dtype, op, num_devices_, i, streams[i])))
            {
                last_error_ = "Grouped allreduce live-row binding mismatch at participant " + std::to_string(i);
                return false;
            }
            if (!buffers[i])
            {
                last_error_ = "Null anchor allreduce buffer for device " + std::to_string(i);
                return false;
            }
            if (!streams[i])
            {
                last_error_ = "Null grouped bundle stream for device " + std::to_string(i);
                return false;
            }
        }

        for (size_t sideband_idx = 0; sideband_idx < sidebands.size(); ++sideband_idx)
        {
            const auto &sideband = sidebands[sideband_idx];
            if (sideband.count == 0)
            {
                last_error_ = "Zero-count grouped sideband " + std::to_string(sideband_idx);
                return false;
            }
            if (sideband.kind == CollectiveSidebandOp::Broadcast &&
                (sideband.root < 0 || sideband.root >= num_devices_))
            {
                last_error_ = "Invalid grouped sideband broadcast root " +
                              std::to_string(sideband.root);
                return false;
            }
            if (sideband.recv_buffers.size() != static_cast<size_t>(num_devices_))
            {
                last_error_ = "Grouped sideband recv buffer count mismatch at index " +
                              std::to_string(sideband_idx);
                return false;
            }
            if ((sideband.kind == CollectiveSidebandOp::Allgather ||
                 sideband.kind == CollectiveSidebandOp::Broadcast) &&
                sideband.send_buffers.size() != static_cast<size_t>(num_devices_))
            {
                last_error_ = "Grouped sideband send buffer count mismatch at index " +
                              std::to_string(sideband_idx);
                return false;
            }
            for (int i = 0; i < num_devices_; ++i)
            {
                if (!sideband.recv_buffers[static_cast<size_t>(i)])
                {
                    last_error_ = "Null grouped sideband recv buffer at sideband " +
                                  std::to_string(sideband_idx) + " device " + std::to_string(i);
                    return false;
                }
                if ((sideband.kind == CollectiveSidebandOp::Allgather ||
                     sideband.kind == CollectiveSidebandOp::Broadcast) &&
                    !sideband.send_buffers[static_cast<size_t>(i)])
                {
                    last_error_ = "Null grouped sideband send buffer at sideband " +
                                  std::to_string(sideband_idx) + " device " + std::to_string(i);
                    return false;
                }
            }
        }

        ScopedCudaDeviceRestore restore_caller_device;
        std::lock_guard<std::mutex> lock(direct_exec_mutex_);

        if (sidebands.empty() &&
            rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            (dtype == CollectiveDataType::FLOAT32 || dtype == CollectiveDataType::FLOAT16) &&
            op == CollectiveOp::ALLREDUCE_SUM &&
            count > 0 && count <= (dtype == CollectiveDataType::FLOAT32 ? kCUDAPeerPushLLEconomicalMaxFP32 : kCUDAPeerPushLLEconomicalMaxFP16))
        {
            const bool use_rows = !live_rows.empty();
            bool rows_ok = !use_rows || live_rows.size() == static_cast<size_t>(num_devices_);
            for (int i = 0; rows_ok && use_rows && i < num_devices_; ++i)
                rows_ok = useNativeRankOrderedPush(true, live_rows[i].rows().capacity(), live_rows[i].elementsPerRow());
            if (rows_ok)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    cudaError_t err = cudaSetDevice(device_ordinals_[i]);
                    if (err != cudaSuccess)
                    {
                        last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                        return false;
                    }
                    const bool accepted = (dtype == CollectiveDataType::FLOAT32)
                        ? launchCUDAPeerPushFP32(
                              rank_ordered_attachment_->storage.at(i)->binding(),
                              static_cast<const float *>(buffers[i]),
                              static_cast<float *>(buffers[i]),
                              use_rows ? live_rows[i].rows().countOwner() : nullptr,
                              use_rows ? live_rows[i].rows().capacity() : 1,
                              use_rows ? live_rows[i].elementsPerRow() : count,
                              use_rows ? live_rows[i].payloadReceipt() : nullptr,
                              nullptr,
                              streams[i])
                        : launchCUDAPeerPushFP16(
                              rank_ordered_attachment_->storage.at(i)->binding(),
                              buffers[i],
                              buffers[i],
                              use_rows ? live_rows[i].rows().countOwner() : nullptr,
                              use_rows ? live_rows[i].rows().capacity() : 1,
                              use_rows ? live_rows[i].elementsPerRow() : count,
                              use_rows ? live_rows[i].payloadReceipt() : nullptr,
                              nullptr,
                              streams[i]);
                    if (!accepted)
                    {
                        last_error_ = "CUDA peer-push sideband-free multi-stream allreduce enqueue failed";
                        return false;
                    }
                }
                return true;
            }
        }

        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams[i]);
            r = live_rows.empty()
                ? nccl::ncclAllReduce(buffers[i], buffers[i], count,
                    toNcclDataTypeInt(toDataTypeInt(dtype)), toNcclRedOpInt(toOpInt(op)), comm, stream)
                : nccl::nativeRows(NativeRowCollective::AllReduce,
                    buffers[i], buffers[i], live_rows[i],
                    toNcclDataTypeInt(toDataTypeInt(dtype)), toNcclRedOpInt(toOpInt(op)),
                    nullptr, comm, stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclAllReduce(grouped bundle anchor) failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " +
                              nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        for (size_t sideband_idx = 0; sideband_idx < sidebands.size(); ++sideband_idx)
        {
            const auto &sideband = sidebands[sideband_idx];
            for (int i = 0; i < num_devices_; ++i)
            {
                cudaError_t err = cudaSetDevice(device_ordinals_[i]);
                if (err != cudaSuccess)
                {
                    last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                    nccl::ncclGroupEnd();
                    return false;
                }

                nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
                cudaStream_t stream = static_cast<cudaStream_t>(streams[i]);
                const auto nccl_dtype = toNcclDataTypeInt(toDataTypeInt(sideband.dtype));
                switch (sideband.kind)
                {
                case CollectiveSidebandOp::AllreduceSum:
                    r = nccl::ncclAllReduce(
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.count,
                        nccl_dtype,
                        nccl::ncclSum,
                        comm,
                        stream);
                    break;
                case CollectiveSidebandOp::Allgather:
                    r = nccl::ncclAllGather(
                        sideband.send_buffers[static_cast<size_t>(i)],
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.count,
                        nccl_dtype,
                        comm,
                        stream);
                    break;
                case CollectiveSidebandOp::Broadcast:
                    r = nccl::ncclBroadcast(
                        sideband.send_buffers[static_cast<size_t>(i)],
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.count,
                        nccl_dtype,
                        sideband.root,
                        comm,
                        stream);
                    break;
                }

                if (r != nccl::ncclSuccess)
                {
                    last_error_ = std::string("NCCL grouped sideband failed at sideband ") +
                                  std::to_string(sideband_idx) + " device " +
                                  std::to_string(device_ordinals_[i]) + ": " +
                                  nccl::ncclGetErrorString(r);
                    nccl::ncclGroupEnd();
                    return false;
                }
            }
        }

        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        return true;
#else
        (void)buffers;
        (void)count;
        (void)dtype;
        (void)op;
        (void)sidebands;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::collectiveSidebandsMultiOnStreams(
        const std::vector<CollectiveSidebandMultiOnStreamsOp> &sidebands,
        const std::vector<void *> &streams)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }
        if (sidebands.empty())
        {
            last_error_ =
                "collectiveSidebandsMultiOnStreams requires at least one sideband";
            return false;
        }
        if (streams.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Stream count does not match device count";
            return false;
        }
        for (int i = 0; i < num_devices_; ++i)
        {
            if (!streams[static_cast<size_t>(i)])
            {
                last_error_ = "Null grouped sideband stream for device " +
                              std::to_string(i);
                return false;
            }
        }

        /*
         * Validate the complete descriptor matrix before entering ncclGroupStart.
         * Once the first operation is submitted, returning before every peer has
         * submitted the same sequence can poison the communicator. Keeping all
         * shape and pointer checks ahead of the group makes partial publication
         * structurally impossible.
         */
        for (size_t sideband_index = 0;
             sideband_index < sidebands.size();
             ++sideband_index)
        {
            const auto &sideband = sidebands[sideband_index];
            if (sideband.count == 0 ||
                sideband.recv_buffers.size() !=
                    static_cast<size_t>(num_devices_))
            {
                last_error_ =
                    "Invalid grouped sideband descriptor at index " +
                    std::to_string(sideband_index);
                return false;
            }
            if (sideband.kind == CollectiveSidebandOp::Broadcast &&
                (sideband.root < 0 || sideband.root >= num_devices_))
            {
                last_error_ = "Invalid grouped sideband broadcast root " +
                              std::to_string(sideband.root);
                return false;
            }
            const bool requires_send_buffers =
                sideband.kind == CollectiveSidebandOp::Allgather ||
                sideband.kind == CollectiveSidebandOp::Broadcast;
            if (requires_send_buffers &&
                sideband.send_buffers.size() !=
                    static_cast<size_t>(num_devices_))
            {
                last_error_ =
                    "Grouped sideband send buffer count mismatch at index " +
                    std::to_string(sideband_index);
                return false;
            }
            for (int i = 0; i < num_devices_; ++i)
            {
                if (!sideband.recv_buffers[static_cast<size_t>(i)] ||
                    (requires_send_buffers &&
                     !sideband.send_buffers[static_cast<size_t>(i)]))
                {
                    last_error_ =
                        "Null grouped sideband buffer at sideband " +
                        std::to_string(sideband_index) + " device " +
                        std::to_string(i);
                    return false;
                }
            }
        }

        ScopedCudaDeviceRestore restore_caller_device;
        std::lock_guard<std::mutex> lock(direct_exec_mutex_);
        nccl::ncclResult_t result = nccl::ncclGroupStart();
        if (result != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") +
                          nccl::ncclGetErrorString(result);
            return false;
        }

        for (size_t sideband_index = 0;
             sideband_index < sidebands.size();
             ++sideband_index)
        {
            const auto &sideband = sidebands[sideband_index];
            for (int i = 0; i < num_devices_; ++i)
            {
                const cudaError_t set_device =
                    cudaSetDevice(device_ordinals_[static_cast<size_t>(i)]);
                if (set_device != cudaSuccess)
                {
                    last_error_ = std::string("cudaSetDevice failed: ") +
                                  cudaGetErrorString(set_device);
                    nccl::ncclGroupEnd();
                    return false;
                }

                const auto comm =
                    static_cast<nccl::ncclComm_t>(
                        comms_[static_cast<size_t>(i)]);
                const auto stream =
                    static_cast<cudaStream_t>(
                        streams[static_cast<size_t>(i)]);
                const auto dtype =
                    toNcclDataTypeInt(toDataTypeInt(sideband.dtype));
                switch (sideband.kind)
                {
                case CollectiveSidebandOp::AllreduceSum:
                    result = nccl::ncclAllReduce(
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.count,
                        dtype,
                        nccl::ncclSum,
                        comm,
                        stream);
                    break;
                case CollectiveSidebandOp::Allgather:
                    result = nccl::ncclAllGather(
                        sideband.send_buffers[static_cast<size_t>(i)],
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.count,
                        dtype,
                        comm,
                        stream);
                    break;
                case CollectiveSidebandOp::Broadcast:
                    result = nccl::ncclBroadcast(
                        sideband.send_buffers[static_cast<size_t>(i)],
                        sideband.recv_buffers[static_cast<size_t>(i)],
                        sideband.count,
                        dtype,
                        sideband.root,
                        comm,
                        stream);
                    break;
                }
                if (result != nccl::ncclSuccess)
                {
                    last_error_ =
                        "NCCL grouped sideband publication failed at sideband " +
                        std::to_string(sideband_index) + " device " +
                        std::to_string(device_ordinals_[static_cast<size_t>(i)]) +
                        ": " + nccl::ncclGetErrorString(result);
                    nccl::ncclGroupEnd();
                    return false;
                }
            }
        }

        result = nccl::ncclGroupEnd();
        if (result != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") +
                          nccl::ncclGetErrorString(result);
            return false;
        }
        return true;
#else
        (void)sidebands;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceSingleDeviceAsync(void *buffer, size_t count,
                                                     CollectiveDataType dtype, CollectiveOp op,
                                                     int device_idx)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }

        if (!buffer)
        {
            last_error_ = "Null buffer for device " + std::to_string(device_idx);
            return false;
        }

        if (compute_streams_.empty() ||
            static_cast<int>(compute_streams_.size()) != num_devices_)
        {
            last_error_ = "Compute streams not registered";
            return false;
        }

        const int ordinal = device_ordinals_[device_idx];
        cudaStream_t compute_stream = static_cast<cudaStream_t>(compute_streams_[device_idx]);
        cudaEvent_t compute_event = static_cast<cudaEvent_t>(compute_events_[device_idx]);
        cudaStream_t nccl_stream = static_cast<cudaStream_t>(streams_[device_idx]);
        cudaEvent_t completion_event = static_cast<cudaEvent_t>(completion_events_[device_idx]);
        nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[device_idx]);

        cudaError_t err;

        err = cudaSetDevice(ordinal);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
            return false;
        }

        // Pre-sync: compute → NCCL
        err = cudaEventRecord(compute_event, compute_stream);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaEventRecord(compute) failed: ") + cudaGetErrorString(err);
            return false;
        }

        err = cudaStreamWaitEvent(nccl_stream, compute_event, 0);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaStreamWaitEvent(nccl←compute) failed: ") + cudaGetErrorString(err);
            return false;
        }

        // Non-grouped allreduce — NCCL matches calls internally
        nccl::ncclResult_t r = nccl::ncclAllReduce(
            buffer, buffer, count,
            toNcclDataTypeInt(toDataTypeInt(dtype)), toNcclRedOpInt(toOpInt(op)),
            comm, nccl_stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclAllReduce failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Post-sync: NCCL → compute
        err = cudaEventRecord(completion_event, nccl_stream);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaEventRecord(completion) failed: ") + cudaGetErrorString(err);
            return false;
        }

        err = cudaStreamWaitEvent(compute_stream, completion_event, 0);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaStreamWaitEvent(compute←nccl) failed: ") + cudaGetErrorString(err);
            return false;
        }

        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceSingleDeviceOnStream(void *buffer, size_t count,
                                                        CollectiveDataType dtype, CollectiveOp op,
                                                        int device_idx, void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }

        if (!buffer)
        {
            last_error_ = "Null buffer for device " + std::to_string(device_idx);
            return false;
        }

        if (!stream)
        {
            last_error_ = "Null stream for device " + std::to_string(device_idx);
            return false;
        }

        // Per-device resources (no locking needed — each device_idx is accessed
        // by exactly one thread in the barrier-free TP path)
        const int ordinal = device_ordinals_[device_idx];
        nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[device_idx]);
        cudaStream_t caller_stream = static_cast<cudaStream_t>(stream);

        // Observe actual thread state; another collective or runtime call may have changed it.
        const auto binding = bindNativeDevice(ordinal,
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }

        // 2. Launch allreduce directly on the caller's stream.
        //    No cross-stream event sync needed — the caller's stream provides
        //    ordering (prior compute → allreduce → subsequent compute).
        if (rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            (dtype == CollectiveDataType::FLOAT32 || dtype == CollectiveDataType::FLOAT16) &&
            op == CollectiveOp::ALLREDUCE_SUM &&
            count > 0 && count <= (dtype == CollectiveDataType::FLOAT32 ? kCUDAPeerPushLLEconomicalMaxFP32 : kCUDAPeerPushLLEconomicalMaxFP16))
        {
            const bool accepted = (dtype == CollectiveDataType::FLOAT32)
                ? launchCUDAPeerPushFP32(
                      rank_ordered_attachment_->storage.at(device_idx)->binding(),
                      static_cast<const float *>(buffer),
                      static_cast<float *>(buffer),
                      nullptr, 1, count, nullptr, nullptr, caller_stream)
                : launchCUDAPeerPushFP16(
                      rank_ordered_attachment_->storage.at(device_idx)->binding(),
                      buffer, buffer,
                      nullptr, 1, count, nullptr, nullptr, caller_stream);
            if (!accepted)
            {
                last_error_ = "CUDA peer-push single-device allreduce enqueue failed";
                return false;
            }
            return true;
        }
        nccl::ncclResult_t r = nccl::ncclAllReduce(
            buffer, buffer, count,
            toNcclDataTypeInt(toDataTypeInt(dtype)), toNcclRedOpInt(toOpInt(op)),
            comm, caller_stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclAllReduce(on-stream) failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        return true;
#else
        (void)buffer;
        (void)count;
        (void)dtype;
        (void)op;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    /** @copydoc ICollectiveBackend::signalNativeCompletionAbort */
    bool NCCLCoordinator::signalNativeCompletionAbort()
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || comms_.size() != static_cast<std::size_t>(num_devices_)) return false;
        for (const auto comm : comms_)
            if (!comm || nccl::signalNativeCompletionAbort(static_cast<nccl::ncclComm_t>(comm)) != nccl::ncclSuccess)
                return false;
        return true;
#else
        return false;
#endif
    }

    /** @copydoc ICollectiveBackend::nativeCompletionAuthority */
    NativeCompletionAuthority NCCLCoordinator::nativeCompletionAuthority(int participant)
    {
#ifdef HAVE_NCCL
        if (initialized_.load() && participant >= 0 && participant < num_devices_) {
            ncclLlaminarCompletionAuthority original{};
            if (nccl::nativeCompletionAuthority(static_cast<nccl::ncclComm_t>(comms_[participant]), &original) == nccl::ncclSuccess &&
                original.abortFlag && original.deviceCommunicator)
                return NativeCompletionAuthority(original);
        }
#else
        (void)participant;
#endif
        return {};
    }

    /** @copydoc ICollectiveBackend::nativeTransferBytesOnStream */
    NativeCollectiveEnqueueResult NCCLCoordinator::nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes, NativeByteEdge edge, int participant, void* stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || !payload ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            (!edge.contains(num_devices_,participant) || !bytes.participantValid(num_devices_, participant, edge.producer())))
        {
            return NativeCollectiveEnqueueResult::failure("NCCL addressed bytes changed its original participant/root/buffer/stream");
        }
        const auto selected = cudaSetDevice(device_ordinals_[participant]);
        if (selected != cudaSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL addressed bytes device selection failed: ") + cudaGetErrorString(selected));
        }
        const auto producer_error = cudaGetLastError();
        if (producer_error != cudaSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL addressed bytes original producer failed: ") + cudaGetErrorString(producer_error));
        }
        const auto result = nccl::nativeTransferBytes(payload, bytes, edge, participant,
            static_cast<nccl::ncclComm_t>(comms_[participant]), stream);
        if (result != nccl::ncclSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL addressed bytes enqueue failed: ") +
                nccl::ncclGetErrorString(result));
        }
        const auto enqueue_error = cudaGetLastError();
        if (enqueue_error != cudaSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL addressed bytes runtime enqueue failed: ") + cudaGetErrorString(enqueue_error));
        }
        return NativeCollectiveEnqueueResult::success();
#else
        (void)payload; (void)bytes; (void)edge; (void)participant; (void)stream;
        return NativeCollectiveEnqueueResult::failure("NCCL not available");
#endif
    }

    /** @copydoc ICollectiveBackend::nativeBroadcastBytesOnStream */
    NativeCollectiveEnqueueResult NCCLCoordinator::nativeBroadcastBytesOnStream(const void* send, void* receive,
        const NativeCollectiveBytes& bytes, int root, int participant, void* stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || !send || !receive ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !bytes.participantValid(num_devices_, participant, root))
        {
            return NativeCollectiveEnqueueResult::failure("NCCL byte Broadcast changed its original participant/root/buffer/stream");
        }
        const auto selected = cudaSetDevice(device_ordinals_[participant]);
        if (selected != cudaSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL byte Broadcast device selection failed: ") + cudaGetErrorString(selected));
        }
        const auto producer_error = cudaGetLastError();
        if (producer_error != cudaSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL byte Broadcast original producer failed: ") + cudaGetErrorString(producer_error));
        }
        const auto result = nccl::nativeBroadcastBytes(send, receive, bytes, root,
            static_cast<nccl::ncclComm_t>(comms_[participant]), stream);
        if (result != nccl::ncclSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL byte Broadcast enqueue failed: ") +
                nccl::ncclGetErrorString(result));
        }
        const auto enqueue_error = cudaGetLastError();
        if (enqueue_error != cudaSuccess)
        {
            return NativeCollectiveEnqueueResult::failure(std::string("NCCL byte Broadcast runtime enqueue failed: ") + cudaGetErrorString(enqueue_error));
        }
        return NativeCollectiveEnqueueResult::success();
#else
        (void)send; (void)receive; (void)bytes; (void)root; (void)participant; (void)stream;
        return NativeCollectiveEnqueueResult::failure("NCCL not available");
#endif
    }

    std::vector<RankOrderedNativeResources> NCCLCoordinator::rankOrderedResources() const
    {
        return rank_ordered_resources_;
    }

    std::size_t NCCLCoordinator::inlinePeerPushChannels() const noexcept
    {
        if (!hasRankOrderedPeerPush() || !rank_ordered_bank_elements_) return 0u;
        return PeerPushLayout::inlineChannelsFor(rank_ordered_bank_elements_);
    }

    bool NCCLCoordinator::supportsFusedFP32ViaFP16AllreduceMultiOnStreams() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_.load() &&
               rank_ordered_state_ == RankOrderedPreparationState::Ready &&
               rank_ordered_attachment_ != nullptr;
#else
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceFP32ViaFP16MultiOnStreams(
        const std::vector<void *> &buffers,
        size_t count,
        const std::vector<void *> &streams,
        const std::vector<NativeCollectiveRows> &live_rows)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }
        if (buffers.size() != static_cast<size_t>(num_devices_) ||
            streams.size() != static_cast<size_t>(num_devices_) ||
            (!live_rows.empty() && live_rows.size() != static_cast<size_t>(num_devices_)))
        {
            last_error_ = "Buffer/stream/rows count does not match device count";
            return false;
        }
        std::lock_guard<std::mutex> lock(direct_exec_mutex_);
        if (rank_ordered_state_ != RankOrderedPreparationState::Ready || !rank_ordered_attachment_)
        {
            last_error_ = "CUDA peer-push resources not ready for fused FP32-via-FP16 allreduce";
            return false;
        }
        if (count == 0)
        {
            last_error_ = "CUDA fused FP32-via-FP16 peer-push count must be positive";
            return false;
        }
        const bool use_rows = !live_rows.empty();
        ScopedCudaDeviceRestore restore_caller_device;
        for (int i = 0; i < num_devices_; ++i)
        {
            if (!buffers[i] || !streams[i])
            {
                last_error_ = "Null buffer or stream in CUDA fused FP32-via-FP16 allreduce";
                return false;
            }
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                return false;
            }
            const bool accepted = launchCUDAPeerPushFP32ViaFP16(
                rank_ordered_attachment_->storage.at(i)->binding(),
                static_cast<const float *>(buffers[i]),
                static_cast<float *>(buffers[i]),
                use_rows ? live_rows[i].rows().countOwner() : nullptr,
                use_rows ? live_rows[i].rows().capacity() : 1,
                use_rows ? live_rows[i].elementsPerRow() : count,
                use_rows ? live_rows[i].payloadReceipt() : nullptr,
                nullptr,
                streams[i]);
            if (!accepted)
            {
                last_error_ = "CUDA fused FP32-via-FP16 peer-push enqueue failed";
                return false;
            }
        }
        return true;
#else
        (void)buffers; (void)count; (void)streams; (void)live_rows;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduceFP32ViaFP16SingleDeviceOnStream(
        void *buffer,
        size_t count,
        const NativeCollectiveRows *live_rows,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() ||
            rank_ordered_state_ != RankOrderedPreparationState::Ready ||
            !rank_ordered_attachment_ ||
            device_idx < 0 || device_idx >= num_devices_ ||
            !buffer || !stream ||
            count == 0)
        {
            last_error_ = "CUDA fused FP32-via-FP16 single-device peer-push invalid state or arguments";
            return false;
        }
        const auto binding = bindNativeDevice(device_ordinals_[device_idx],
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }
        const bool accepted = launchCUDAPeerPushFP32ViaFP16(
            rank_ordered_attachment_->storage.at(device_idx)->binding(),
            static_cast<const float *>(buffer),
            static_cast<float *>(buffer),
            live_rows ? live_rows->rows().countOwner() : nullptr,
            live_rows ? live_rows->rows().capacity() : 1,
            live_rows ? live_rows->elementsPerRow() : count,
            live_rows ? live_rows->payloadReceipt() : nullptr,
            nullptr,
            stream);
        if (!accepted)
        {
            last_error_ = "CUDA fused FP32-via-FP16 single-device peer-push enqueue failed";
            return false;
        }
        return true;
#else
        (void)buffer; (void)count; (void)live_rows; (void)device_idx; (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::prepareRankOrderedResources(const std::shared_ptr<PhysicalMemoryAuthority> &memory)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || !memory || rank_ordered_resources_.size() != comms_.size() ||
            rank_ordered_resources_.empty())
            throw std::logic_error("NCCL peer-push preparation requires its original cold quote and admitted PMA");
        if (rank_ordered_state_ == RankOrderedPreparationState::Ready)
        {
            const auto &owner = rank_ordered_attachment_->memory;
            if (memory != owner || memory.owner_before(owner) || owner.owner_before(memory))
                throw std::logic_error("NCCL peer-push cannot borrow storage admitted by another PMA");
            return true;
        }
        if (rank_ordered_state_ != RankOrderedPreparationState::Quoted || rank_ordered_attachment_)
            throw std::logic_error("Failed/active NCCL peer preparation must retire; it cannot be retried");

        auto attachment = std::make_unique<RankOrderedAttachment>();
        attachment->memory = memory;
        for (const auto &resource : rank_ordered_resources_)
        {
            attachment->device_reservations.push_back(memory->reserveNewAllocations(
                resource.device, PhysicalMemoryOwner::LocalCollective, resource.device_bytes));
            if (resource.hostBytes())
                attachment->host_reservations.push_back(memory->reserveNewAllocations(
                    DeviceId::cpu(), PhysicalMemoryOwner::LocalCollective, resource.hostBytes()));
        }

        auto prepare = std::make_shared<std::packaged_task<void()>>([this]
        {
            auto &owned = *rank_ordered_attachment_;
            const auto layout = PeerPushLayout::create(rank_ordered_bank_elements_, num_devices_,
                PeerPushLayout::blocksFor(rank_ordered_bank_elements_));
            std::vector<PeerPushEndpoint> endpoints;
            endpoints.reserve(comms_.size());
            for (std::size_t i = 0; i < comms_.size(); ++i)
            {
                const auto device = rank_ordered_resources_[i].device;
                if (cudaSetDevice(device.ordinal) != cudaSuccess)
                    throw std::runtime_error("NCCL peer push cannot select its original participant");
                for (const auto peer : device_ordinals_)
                {
                    if (peer == device.ordinal) continue;
                    int can_access = 0;
                    if (cudaDeviceCanAccessPeer(&can_access, device.ordinal, peer) != cudaSuccess ||
                        can_access == 0 ||
                        !nccl_backend_detail::cudaEnablePeerAccessDevice(peer))
                        throw std::runtime_error("NCCL direct peer push requires every original directed P2P edge");
                }
                ncclLlaminarCompletionAuthority original{};
                if (nccl::nativeCompletionAuthority(static_cast<nccl::ncclComm_t>(comms_[i]), &original) != nccl::ncclSuccess ||
                    !original.abortFlag)
                    throw std::runtime_error("NCCL peer push lost the original native abort authority");
                if (layout.inboxBytes() + layout.flagBytes() + layout.channelTableBytes() != rank_ordered_resources_[i].device_bytes)
                    throw std::logic_error("NCCL peer-push layout changed after admission");
                auto storage = CUDAPeerPushResources::create(device, owned.device_reservations[i],
                    layout, static_cast<int>(i), original.abortFlag, streams_[i]);
                endpoints.push_back(storage->endpoint());
                owned.storage.push_back(std::move(storage));
            }
            for (std::size_t i = 0; i < endpoints.size(); ++i)
            {
                if (cudaSetDevice(device_ordinals_[i]) != cudaSuccess)
                    throw std::runtime_error("NCCL peer push cannot publish on its original participant");
                owned.storage[i]->publish(endpoints, streams_[i]);
            }
        });
        auto done = prepare->get_future();
        rank_ordered_attachment_ = std::move(attachment);
        rank_ordered_state_ = RankOrderedPreparationState::Preparing;
        try
        {
            enqueueWork([prepare] { (*prepare)(); });
            done.get();
        }
        catch (...)
        {
            rank_ordered_state_ = RankOrderedPreparationState::Failed;
            throw;
        }
        rank_ordered_state_ = RankOrderedPreparationState::Ready;
        LOG_INFO("[NCCLCoordinator] CUDA direct P2P peer-push resources prepared and ready for "
                 << num_devices_ << " GPUs");
        return true;
#else
        (void)memory;
        return false;
#endif
    }

    void NCCLCoordinator::retireRankOrderedAttachmentAfterGraphRelease() noexcept
    {
        if (rank_ordered_state_ != RankOrderedPreparationState::Ready)
            return;
        rank_ordered_attachment_.reset();
        rank_ordered_state_ = RankOrderedPreparationState::Quoted;
    }

    bool NCCLCoordinator::rankOrderedFP32OnStream(const void *send, void *banks, void *output,
        const NativeCollectiveRows &rows, int participant, void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || rank_ordered_state_ != RankOrderedPreparationState::Ready || !banks ||
            !nativeCollectiveRowsValid(NativeRowCollective::AllReduce, send, output, rows,
                CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM, num_devices_, participant, stream))
            return false;
        if (cudaSetDevice(device_ordinals_[participant]) != cudaSuccess || cudaGetLastError() != cudaSuccess)
            return false;
        const bool accepted = launchCUDAPeerPushFP32(rank_ordered_attachment_->storage.at(participant)->binding(),
            static_cast<const float *>(send), static_cast<float *>(output), rows.rows().countOwner(),
            rows.rows().capacity(), rows.elementsPerRow(), rows.payloadReceipt(), nullptr, stream);
        if (!accepted)
        {
            LOG_ERROR("NCCL CUDA direct peer-push enqueue failed participant=" << participant);
            return false;
        }
        const auto enqueue_error = cudaGetLastError();
        if (enqueue_error != cudaSuccess)
        {
            LOG_ERROR("NCCL native rank-ordered runtime enqueue failed participant=" << participant
                      << " status=" << cudaGetErrorString(enqueue_error));
            return false;
        }
        return true;
#else
        (void)send; (void)banks; (void)output; (void)rows; (void)participant; (void)stream;
        return false;
#endif
    }

    bool NCCLCoordinator::nativeRowsOnStream(
        NativeRowCollective operation, const void *send, void *receive,
        const NativeCollectiveRows &rows, CollectiveDataType dtype,
        CollectiveOp reduction, int participant, void *stream, unsigned long long *payload_bytes)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || !nativeCollectiveRowsValid(operation, send, receive, rows,
                dtype, reduction, num_devices_, participant, stream))
        {
            last_error_ = "NCCL live-row collective has invalid native row/buffer/stream geometry";
            return false;
        }
        // Another operation may change this host thread's current GPU between
        // graph recordings. Select the actual owner; never cache that assumption.
        const auto selected = cudaSetDevice(device_ordinals_[participant]);
        if (selected != cudaSuccess)
        {
            last_error_ = std::string("NCCL live-row device selection failed: ") + cudaGetErrorString(selected);
            return false;
        }
        const auto producer_error = cudaGetLastError();
        if (producer_error != cudaSuccess)
        {
            last_error_ = std::string("NCCL live-row producer failed: ") + cudaGetErrorString(producer_error);
            return false;
        }
        if (operation == NativeRowCollective::AllReduce &&
            rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            (dtype == CollectiveDataType::FLOAT32 || dtype == CollectiveDataType::FLOAT16) &&
            reduction == CollectiveOp::ALLREDUCE_SUM &&
            useNativeRankOrderedPush(true, rows.rows().capacity(), rows.elementsPerRow()) &&
            rows.bankElements() <= (dtype == CollectiveDataType::FLOAT32 ? kCUDAPeerPushLLEconomicalMaxFP32 : kCUDAPeerPushLLEconomicalMaxFP16))
        {
            const bool accepted = (dtype == CollectiveDataType::FLOAT32)
                ? launchCUDAPeerPushFP32(
                      rank_ordered_attachment_->storage.at(participant)->binding(),
                      static_cast<const float *>(send),
                      static_cast<float *>(receive),
                      rows.rows().countOwner(),
                      rows.rows().capacity(),
                      rows.elementsPerRow(),
                      payload_bytes,
                      nullptr,
                      stream)
                : launchCUDAPeerPushFP16(
                      rank_ordered_attachment_->storage.at(participant)->binding(),
                      send,
                      receive,
                      rows.rows().countOwner(),
                      rows.rows().capacity(),
                      rows.elementsPerRow(),
                      payload_bytes,
                      nullptr,
                      stream);
            if (!accepted)
            {
                last_error_ = "CUDA peer-push native-rows allreduce enqueue failed";
                return false;
            }
            return true;
        }
        if (operation == NativeRowCollective::AllGather &&
            rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            dtype == CollectiveDataType::FLOAT32 &&
            rows.bankElements() <= kCUDAPeerPushLLEconomicalMaxFP32)
        {
            if (payload_bytes && rows.payloadReceipt() && payload_bytes != rows.payloadReceipt())
            {
                last_error_ = "NCCL live-row peer-push allgather has conflicting payload receipt pointers";
                return false;
            }
            unsigned long long *effective_receipt = rows.payloadReceipt() ? rows.payloadReceipt() : payload_bytes;
            const bool accepted = launchCUDAPeerPushAllGatherFP32(
                rank_ordered_attachment_->storage.at(participant)->binding(),
                static_cast<const float *>(send),
                static_cast<float *>(receive),
                rows.rows().countOwner(),
                rows.rows().capacity(),
                rows.elementsPerRow(),
                effective_receipt,
                nullptr,
                stream);
            if (!accepted)
            {
                last_error_ = "CUDA peer-push native-rows allgather enqueue failed";
                return false;
            }
            return true;
        }
        const auto native_op = operation == NativeRowCollective::AllGather ? nccl::ncclSum :
            toNcclRedOpInt(toOpInt(reduction));
        const auto result = nccl::nativeRows(operation, send, receive, rows,
            toNcclDataTypeInt(toDataTypeInt(dtype)), native_op, payload_bytes,
            static_cast<nccl::ncclComm_t>(comms_[participant]), stream);
        if (result != nccl::ncclSuccess)
        {
            last_error_ = std::string("NCCL live-row enqueue failed: ") + nccl::ncclGetErrorString(result);
            return false;
        }
        const auto enqueue_error = cudaGetLastError();
        if (enqueue_error != cudaSuccess)
        {
            last_error_ = std::string("NCCL live-row runtime enqueue failed: ") + cudaGetErrorString(enqueue_error);
            return false;
        }
        return true;
#else
        (void)operation; (void)send; (void)receive; (void)rows; (void)dtype;
        (void)reduction; (void)participant; (void)stream; (void)payload_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::reduceScatterSingleDeviceOnStream(
        const void *send_buf, void *recv_buf, size_t receive_count,
        CollectiveDataType dtype, int device_idx, void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || !nativeReduceScatterBuffersValid(
                send_buf, recv_buf, receive_count, dtype, num_devices_, device_idx, stream))
        {
            last_error_ = "NCCL reduce-scatter has an invalid communicator, stream or disjoint buffer geometry";
            return false;
        }
        // Never cache an assumed current device here: another operation on
        // this host thread may have selected a different participant since the
        // last capture. Replay has no host-side device-selection work.
        const auto selected = cudaSetDevice(device_ordinals_[device_idx]);
        if (selected != cudaSuccess)
        {
            last_error_ = std::string("cudaSetDevice before reduce-scatter failed: ") + cudaGetErrorString(selected);
            return false;
        }
        const auto producer_error = cudaGetLastError();
        if (producer_error != cudaSuccess)
        {
            last_error_ = std::string("NCCL reduce-scatter producer launch failed: ") + cudaGetErrorString(producer_error);
            return false;
        }
        const auto result = nccl::ncclReduceScatter(send_buf, recv_buf, receive_count,
            toNcclDataTypeInt(toDataTypeInt(dtype)), nccl::ncclSum,
            static_cast<nccl::ncclComm_t>(comms_[device_idx]), static_cast<cudaStream_t>(stream));
        if (result != nccl::ncclSuccess)
        {
            last_error_ = std::string("NCCL native reduce-scatter failed: ") + nccl::ncclGetErrorString(result);
            return false;
        }
        // Attribute sticky enqueue failures here, not to the next model kernel.
        // Later asynchronous execution errors remain owned by graph completion.
        const auto enqueue_error = cudaGetLastError();
        if (enqueue_error != cudaSuccess)
        {
            last_error_ = std::string("NCCL reduce-scatter runtime enqueue failed: ") + cudaGetErrorString(enqueue_error);
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)receive_count;
        (void)dtype; (void)device_idx; (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allgatherSingleDeviceOnStream(const void *send_buf,
                                                        void *recv_buf,
                                                        size_t send_count,
                                                        CollectiveDataType dtype,
                                                        int device_idx,
                                                        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }

        if (!send_buf || !recv_buf)
        {
            last_error_ = "Null allgather buffer for device " + std::to_string(device_idx);
            return false;
        }

        if (!stream)
        {
            last_error_ = "Null stream for device " + std::to_string(device_idx);
            return false;
        }

        const int ordinal = device_ordinals_[device_idx];
        nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[device_idx]);
        cudaStream_t caller_stream = static_cast<cudaStream_t>(stream);

        const auto binding = bindNativeDevice(ordinal,
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }

        /*
         * CUDA launch errors are thread-local and sticky.  Consume producer
         * state before entering NCCL, then consume NCCL's own CUDA launch
         * state immediately after enqueue.  Without both boundaries, an
         * allocation or capture error from the collective is misreported by
         * whichever ordinary kernel happens to call cudaGetLastError next.
         * This is a fatal attribution contract; it does not retry, synchronize,
         * or select another collective implementation.
         */
        const cudaError_t producer_error = cudaGetLastError();
        if (producer_error != cudaSuccess)
        {
            last_error_ =
                std::string("CUDA producer launch state failed before ncclAllGather(on-stream): ") +
                cudaGetErrorString(producer_error);
            return false;
        }

        nccl::ncclResult_t r = nccl::ncclAllGather(
            send_buf,
            recv_buf,
            send_count,
            toNcclDataTypeInt(toDataTypeInt(dtype)),
            comm,
            caller_stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclAllGather(on-stream) failed: ") +
                          nccl::ncclGetErrorString(r);
            return false;
        }

        const cudaError_t collective_launch_error = cudaGetLastError();
        if (collective_launch_error != cudaSuccess)
        {
            last_error_ =
                std::string("CUDA runtime rejected ncclAllGather(on-stream) enqueue: ") +
                cudaGetErrorString(collective_launch_error);
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)send_count;
        (void)dtype;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::broadcastSingleDeviceOnStream(const void *send_buf,
                                                        void *recv_buf,
                                                        size_t count,
                                                        CollectiveDataType dtype,
                                                        int root,
                                                        int device_idx,
                                                        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }

        if (root < 0 || root >= num_devices_)
        {
            last_error_ = "Invalid broadcast root " + std::to_string(root) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }

        if (!send_buf || !recv_buf)
        {
            last_error_ = "Null broadcast buffer for device " + std::to_string(device_idx);
            return false;
        }

        if (!stream)
        {
            last_error_ = "Null stream for device " + std::to_string(device_idx);
            return false;
        }

        const int ordinal = device_ordinals_[device_idx];
        nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[device_idx]);
        cudaStream_t caller_stream = static_cast<cudaStream_t>(stream);

        const auto binding = bindNativeDevice(ordinal,
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }

        if (rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            (dtype == CollectiveDataType::FLOAT32 || dtype == CollectiveDataType::INT32) &&
            count > 0 &&
            (reinterpret_cast<std::uintptr_t>(send_buf) % alignof(std::uint32_t) == 0u) &&
            (reinterpret_cast<std::uintptr_t>(recv_buf) % alignof(std::uint32_t) == 0u))
        {
            const bool accepted = launchCUDAPeerPushBroadcastFP32(
                rank_ordered_attachment_->storage.at(device_idx)->binding(),
                static_cast<const float *>(send_buf),
                static_cast<float *>(recv_buf),
                root,
                count,
                caller_stream);
            if (!accepted)
            {
                last_error_ = "CUDA peer-push broadcast enqueue failed";
                return false;
            }
            return true;
        }

        nccl::ncclResult_t r = nccl::ncclBroadcast(
            send_buf,
            recv_buf,
            count,
            toNcclDataTypeInt(toDataTypeInt(dtype)),
            root,
            comm,
            caller_stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclBroadcast(on-stream) failed: ") +
                          nccl::ncclGetErrorString(r);
            return false;
        }

        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        (void)dtype;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::supportsFusedFP32ViaFP16BroadcastSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_.load() &&
               rank_ordered_state_ == RankOrderedPreparationState::Ready &&
               rank_ordered_attachment_ != nullptr;
#else
        return false;
#endif
    }

    bool NCCLCoordinator::broadcastFP32ViaFP16SingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() ||
            rank_ordered_state_ != RankOrderedPreparationState::Ready ||
            !rank_ordered_attachment_ ||
            device_idx < 0 || device_idx >= num_devices_ ||
            root < 0 || root >= num_devices_ ||
            !send_buf || !recv_buf || !stream || count == 0)
        {
            last_error_ = "CUDA fused FP32-via-FP16 broadcast invalid state or arguments";
            return false;
        }
        const int ordinal = device_ordinals_[device_idx];
        const auto binding = bindNativeDevice(ordinal,
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }
        const bool accepted = launchCUDAPeerPushBroadcastFP32ViaFP16(
            rank_ordered_attachment_->storage.at(device_idx)->binding(),
            static_cast<const float *>(send_buf),
            static_cast<float *>(recv_buf),
            root,
            count,
            static_cast<cudaStream_t>(stream));
        if (!accepted)
        {
            last_error_ = "CUDA fused FP32-via-FP16 peer-push broadcast enqueue failed";
            return false;
        }
        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::supportsPeerPushRowShardedSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_.load() &&
               rank_ordered_state_ == RankOrderedPreparationState::Ready &&
               rank_ordered_attachment_ != nullptr;
#else
        return false;
#endif
    }

    bool NCCLCoordinator::announcePeerBank(int device_idx, std::uint16_t *bank)
    {
#ifdef HAVE_NCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream() || num_devices_ != PeerPushBank::participants ||
            device_idx < 0 || device_idx >= num_devices_ || !bank)
            return false;
        rank_ordered_attachment_->storage.at(1 - device_idx)->acceptBank(device_idx, bank);
        return true;
#else
        (void)device_idx;
        (void)bank;
        return false;
#endif
    }

    bool NCCLCoordinator::exportPeerPushBinding(int device_idx, PeerPushBinding &out_binding) const noexcept
    {
#ifdef HAVE_NCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream() ||
            device_idx < 0 || device_idx >= num_devices_)
            return false;
        out_binding = rank_ordered_attachment_->storage.at(device_idx)->binding();
        return out_binding.endpoints != nullptr && out_binding.layout.participants >= 2;
#else
        (void)device_idx;
        (void)out_binding;
        return false;
#endif
    }

    bool NCCLCoordinator::peerPushReduceScatterRowsSingleDeviceOnStream(
        const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
        std::size_t rows, std::size_t columns, bool via_fp16,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_NCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream() ||
            device_idx < 0 || device_idx >= num_devices_ ||
            !send_buf || !recv_buf || !stream || rows == 0 || columns == 0)
        {
            last_error_ = "CUDA row-sharded PeerPush ReduceScatter invalid state or arguments";
            return false;
        }
        const auto binding = bindNativeDevice(device_ordinals_[device_idx],
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }
        const auto &pb = rank_ordered_attachment_->storage.at(device_idx)->binding();
        const bool ok = via_fp16
            ? launchCUDAPeerPushReduceScatterRowsFP32ViaFP16(
                  pb, send_buf, recv_buf, live_rows, rows, columns, payload_bytes, metadata_bytes, stream)
            : launchCUDAPeerPushReduceScatterRowsFP32(
                  pb, send_buf, recv_buf, live_rows, rows, columns, payload_bytes, metadata_bytes, stream);
        if (!ok)
        {
            last_error_ = "CUDA row-sharded PeerPush ReduceScatter enqueue failed";
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
        (void)via_fp16; (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::peerPushAllGatherRowsFP32SingleDeviceOnStream(
        const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
        std::size_t rows, std::size_t columns,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_NCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream() ||
            device_idx < 0 || device_idx >= num_devices_ ||
            !send_buf || !recv_buf || !stream || rows == 0 || columns == 0)
        {
            last_error_ = "CUDA row-sharded PeerPush AllGather invalid state or arguments";
            return false;
        }
        const auto binding = bindNativeDevice(device_ordinals_[device_idx],
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }
        if (!launchCUDAPeerPushAllGatherRowsFP32(
                rank_ordered_attachment_->storage.at(device_idx)->binding(),
                send_buf, recv_buf, live_rows, rows, columns, payload_bytes, metadata_bytes, stream))
        {
            last_error_ = "CUDA row-sharded PeerPush AllGather enqueue failed";
            return false;
        }
        return true;
#else
        (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
        (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::peerPushBroadcastLastRowFP32SingleDeviceOnStream(
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        int device_idx, void *stream,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes)
    {
#ifdef HAVE_NCCL
        if (!supportsPeerPushRowShardedSingleDeviceOnStream() ||
            device_idx < 0 || device_idx >= num_devices_ ||
            !trunk_shard || !trunk_row0 || !stream || rows == 0 || trunk_cols == 0)
        {
            last_error_ = "CUDA row-sharded PeerPush LastRow broadcast invalid state or arguments";
            return false;
        }
        const auto binding = bindNativeDevice(device_ordinals_[device_idx],
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }
        if (!launchCUDAPeerPushBroadcastLastRowFP32(
                rank_ordered_attachment_->storage.at(device_idx)->binding(),
                trunk_shard, trunk_row0, trunk_cols, gates_shard, gates_row0, gate_cols,
                live_rows, rows, payload_bytes, metadata_bytes, stream))
        {
            last_error_ = "CUDA row-sharded PeerPush LastRow broadcast enqueue failed";
            return false;
        }
        return true;
#else
        (void)trunk_shard; (void)trunk_row0; (void)trunk_cols; (void)gates_shard;
        (void)gates_row0; (void)gate_cols; (void)live_rows; (void)rows;
        (void)device_idx; (void)stream; (void)payload_bytes; (void)metadata_bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::reduceSingleDeviceOnStream(
        const void *send_buf,
        void *recv_buf,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }
        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }
        if (root < 0 || root >= num_devices_)
        {
            last_error_ = "Invalid reduce root " + std::to_string(root) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }
        if (!send_buf || !recv_buf || count == 0)
        {
            last_error_ = "Invalid reduce buffer/count for device " +
                          std::to_string(device_idx);
            return false;
        }
        if (!stream)
        {
            last_error_ = "Null reduce stream for device " +
                          std::to_string(device_idx);
            return false;
        }

        const int ordinal = device_ordinals_[device_idx];
        const auto comm =
            static_cast<nccl::ncclComm_t>(comms_[device_idx]);
        const auto caller_stream = static_cast<cudaStream_t>(stream);

        const auto binding = bindNativeDevice(ordinal,
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }

        const nccl::ncclResult_t result = nccl::ncclReduce(
            send_buf,
            recv_buf,
            count,
            toNcclDataTypeInt(toDataTypeInt(dtype)),
            toNcclRedOpInt(toOpInt(op)),
            root,
            comm,
            caller_stream);
        if (result != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclReduce(on-stream) failed: ") +
                          nccl::ncclGetErrorString(result);
            return false;
        }
        return true;
#else
        (void)send_buf;
        (void)recv_buf;
        (void)count;
        (void)dtype;
        (void)op;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::groupedP2PSingleDeviceOnStream(
        const std::vector<CollectiveP2POp> &ops,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }
        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }
        if (!stream)
        {
            last_error_ = "Null stream for grouped P2P device " + std::to_string(device_idx);
            return false;
        }
        if (ops.empty())
            return true;

        const int ordinal = device_ordinals_[device_idx];
        nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[device_idx]);
        cudaStream_t caller_stream = static_cast<cudaStream_t>(stream);

        const auto binding = bindNativeDevice(ordinal,
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }

        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart(grouped P2P) failed: ") +
                          nccl::ncclGetErrorString(r);
            return false;
        }

        for (const auto &op : ops)
        {
            if (op.peer < 0 || op.peer >= num_devices_ || op.peer == device_idx)
            {
                last_error_ = "Invalid grouped P2P peer " + std::to_string(op.peer) +
                              " for device " + std::to_string(device_idx);
                nccl::ncclGroupEnd();
                return false;
            }
            const auto dtype_int = toNcclDataTypeInt(toDataTypeInt(op.dtype));
            if (op.kind == CollectiveP2POpKind::Send)
            {
                if (!op.send_buffer || op.count == 0)
                {
                    last_error_ = "Invalid grouped P2P send buffer/count";
                    nccl::ncclGroupEnd();
                    return false;
                }
                r = nccl::ncclSend(
                    op.send_buffer,
                    op.count,
                    dtype_int,
                    op.peer,
                    comm,
                    caller_stream);
            }
            else
            {
                if (!op.recv_buffer || op.count == 0)
                {
                    last_error_ = "Invalid grouped P2P recv buffer/count";
                    nccl::ncclGroupEnd();
                    return false;
                }
                r = nccl::ncclRecv(
                    op.recv_buffer,
                    op.count,
                    dtype_int,
                    op.peer,
                    comm,
                    caller_stream);
            }
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("nccl grouped P2P op failed: ") +
                              nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd(grouped P2P) failed: ") +
                          nccl::ncclGetErrorString(r);
            return false;
        }
        return true;
#else
        (void)ops;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::broadcastMultiOnStreams(const std::vector<const void *> &send_buffers,
                                                  const std::vector<void *> &recv_buffers,
                                                  size_t count,
                                                  CollectiveDataType dtype,
                                                  int root,
                                                  const std::vector<void *> &streams)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (root < 0 || root >= num_devices_)
        {
            last_error_ = "Invalid broadcast root " + std::to_string(root);
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_devices_) ||
            recv_buffers.size() != static_cast<size_t>(num_devices_) ||
            streams.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer/stream count does not match device count";
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            if (!send_buffers[i] || !recv_buffers[i])
            {
                last_error_ = "Null broadcast buffer for device " + std::to_string(i);
                return false;
            }
            if (!streams[i])
            {
                last_error_ = "Null broadcast stream for device " + std::to_string(i);
                return false;
            }
        }

        ScopedCudaDeviceRestore restore_caller_device;
        std::lock_guard<std::mutex> lock(direct_exec_mutex_);

        if (rank_ordered_state_ == RankOrderedPreparationState::Ready &&
            rank_ordered_attachment_ &&
            (dtype == CollectiveDataType::FLOAT32 || dtype == CollectiveDataType::INT32) &&
            count > 0)
        {
            bool aligned_ok = true;
            for (int i = 0; i < num_devices_; ++i)
            {
                if ((reinterpret_cast<std::uintptr_t>(send_buffers[i]) % alignof(std::uint32_t) != 0u) ||
                    (reinterpret_cast<std::uintptr_t>(recv_buffers[i]) % alignof(std::uint32_t) != 0u))
                {
                    aligned_ok = false;
                    break;
                }
            }
            if (aligned_ok)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    cudaError_t err = cudaSetDevice(device_ordinals_[i]);
                    if (err != cudaSuccess)
                    {
                        last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                        return false;
                    }
                    const bool accepted = launchCUDAPeerPushBroadcastFP32(
                        rank_ordered_attachment_->storage.at(i)->binding(),
                        static_cast<const float *>(send_buffers[i]),
                        static_cast<float *>(recv_buffers[i]),
                        root,
                        count,
                        streams[i]);
                    if (!accepted)
                    {
                        last_error_ = "CUDA peer-push multi-stream broadcast enqueue failed";
                        return false;
                    }
                }
                return true;
            }
        }

        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams[i]);
            r = nccl::ncclBroadcast(
                send_buffers[i],
                recv_buffers[i],
                count,
                toNcclDataTypeInt(toDataTypeInt(dtype)),
                root,
                comm,
                stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclBroadcast(on-stream group) failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " +
                              nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        return true;
#else
        (void)send_buffers;
        (void)recv_buffers;
        (void)count;
        (void)dtype;
        (void)root;
        (void)streams;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::supportsPackedBroadcastSingleDeviceOnStream() const noexcept
    {
#ifdef HAVE_NCCL
        return initialized_.load() &&
               rank_ordered_state_ == RankOrderedPreparationState::Ready &&
               rank_ordered_attachment_ != nullptr &&
               num_devices_ >= 2;
#else
        return false;
#endif
    }

    bool NCCLCoordinator::broadcastPackedSingleDeviceOnStream(
        const PeerPushPackedBroadcastPacket &packet,
        int root,
        int device_idx,
        void *stream)
    {
#ifdef HAVE_NCCL
        if (!supportsPackedBroadcastSingleDeviceOnStream())
        {
            last_error_ = "CUDA direct peer-push packed broadcast is not ready";
            return false;
        }
        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx " + std::to_string(device_idx) +
                          " (num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }
        if (root < 0 || root >= num_devices_)
        {
            last_error_ = "Invalid packed broadcast root " + std::to_string(root);
            return false;
        }
        if (!stream)
        {
            last_error_ = "Null packed broadcast stream for device " + std::to_string(device_idx);
            return false;
        }
        const auto binding = bindNativeDevice(device_ordinals_[device_idx],
            [](int *observed) { return cudaGetDevice(observed); },
            [](int selected) { return cudaSetDevice(selected); });
        if (!binding.succeeded())
        {
            last_error_ = std::string(binding.step == NativeDeviceBindingStep::CurrentDeviceQuery
                ? "cudaGetDevice failed: " : "cudaSetDevice failed: ") +
                cudaGetErrorString(static_cast<cudaError_t>(binding.native_status));
            return false;
        }
        if (!launchCUDAPeerPushBroadcastPacked(
                rank_ordered_attachment_->storage.at(device_idx)->binding(),
                packet,
                root,
                stream))
        {
            last_error_ = "CUDA peer-push packed broadcast enqueue failed";
            return false;
        }
        return true;
#else
        (void)packet;
        (void)root;
        (void)device_idx;
        (void)stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allgatherMulti(const std::vector<const void *> &send_buffers,
                                         const std::vector<void *> &recv_buffers,
                                         size_t send_count, CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_devices_) ||
            recv_buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count doesn't match device count";
            return false;
        }

        return submitAndWait([&]()
                             { return doAllgatherMulti(send_buffers, recv_buffers, send_count, toDataTypeInt(dtype)); });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allgatherMultiWithComputeDeps(
        const std::vector<const void *> &send_buffers,
        const std::vector<void *> &recv_buffers,
        size_t send_count,
        CollectiveDataType dtype)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_devices_) ||
            recv_buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count doesn't match device count";
            return false;
        }

        if (compute_streams_.empty() ||
            static_cast<int>(compute_streams_.size()) != num_devices_)
        {
            LOG_DEBUG("[NCCLCoordinator] allgatherMultiWithComputeDeps: no compute streams, "
                      "falling back to synchronous allgather");
            return submitAndWait([&]()
                                 {
                if (!doAllgatherMulti(send_buffers, recv_buffers, send_count, toDataTypeInt(dtype)))
                    return false;
                return doSynchronizeAll(); });
        }

        {
            std::lock_guard<std::mutex> lock(direct_exec_mutex_);
            if (!doAllgatherMulti(send_buffers, recv_buffers, send_count, toDataTypeInt(dtype)))
                return false;
            return doInsertComputeStreamDeps();
        }
#else
        (void)send_buffers;
        (void)recv_buffers;
        (void)send_count;
        (void)dtype;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::broadcastMulti(const std::vector<void *> &buffers, size_t count,
                                         CollectiveDataType dtype, int root)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count doesn't match device count";
            return false;
        }

        if (root < 0 || root >= num_devices_)
        {
            last_error_ = "Invalid root device: " + std::to_string(root);
            return false;
        }

        return submitAndWait([&]()
                             { return doBroadcastMulti(buffers, count, toDataTypeInt(dtype), root); });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::reduceScatterMulti(const std::vector<const void *> &send_buffers,
                                             const std::vector<void *> &recv_buffers,
                                             size_t recv_count, CollectiveDataType dtype,
                                             CollectiveOp op)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (send_buffers.size() != static_cast<size_t>(num_devices_) ||
            recv_buffers.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = "Buffer count doesn't match device count";
            return false;
        }

        return submitAndWait([&]()
                             { return doReduceScatterMulti(send_buffers, recv_buffers, recv_count,
                                                           toDataTypeInt(dtype), toOpInt(op)); });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::allreduce(void *buffer, size_t count, CollectiveDataType dtype,
                                    CollectiveOp op, int device_idx)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (device_idx < 0 || device_idx >= num_devices_)
        {
            last_error_ = "Invalid device_idx: " + std::to_string(device_idx);
            return false;
        }

        return submitAndWait([&]()
                             {
        cudaError_t err = cudaSetDevice(device_ordinals_[device_idx]);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
            return false;
        }

        nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[device_idx]);
        cudaStream_t stream = static_cast<cudaStream_t>(streams_[device_idx]);

        nccl::ncclResult_t r = nccl::ncclAllReduce(buffer, buffer, count,
                                                   toNcclDataType(dtype), toNcclRedOp(op),
                                                   comm, stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclAllReduce failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Record completion event
        err = cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[device_idx]), stream);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaEventRecord failed: ") + cudaGetErrorString(err);
            return false;
        }

        return true; });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::synchronize()
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        return submitAndWait([&]()
                             { return doSynchronizeAll(); });
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doSynchronizeAll()
    {
#ifdef HAVE_NCCL
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                return false;
            }

            // Stream-level sync on the NCCL stream only.
            // NCCL guarantees that when the user-provided stream completes,
            // all internal NCCL work is also complete.
            cudaStream_t nccl_stream = static_cast<cudaStream_t>(streams_[i]);
            err = cudaStreamSynchronize(nccl_stream);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaStreamSynchronize failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " + cudaGetErrorString(err);
                return false;
            }
        }
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doInsertComputeStreamDeps()
    {
#ifdef HAVE_NCCL
        // Insert GPU-side dependencies: make each compute stream wait for the
        // NCCL completion event. This ensures the compute stream cannot execute
        // post-allreduce kernels until NCCL has finished, WITHOUT blocking the
        // host thread. The host returns immediately after these API calls.
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed in doInsertComputeStreamDeps: ") +
                              cudaGetErrorString(err);
                return false;
            }

            cudaStream_t compute_stream = static_cast<cudaStream_t>(compute_streams_[i]);
            cudaEvent_t completion_event = static_cast<cudaEvent_t>(completion_events_[i]);

            err = cudaStreamWaitEvent(compute_stream, completion_event, 0);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaStreamWaitEvent(compute, nccl_completion) failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " + cudaGetErrorString(err);
                return false;
            }
        }

        LOG_TRACE("[NCCLCoordinator] Inserted compute stream deps for " << num_devices_ << " devices");
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::copy(void *dst_ptr, int dst_device_idx,
                               const void *src_ptr, int src_device_idx,
                               size_t bytes)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load())
        {
            last_error_ = "NCCLCoordinator not initialized";
            return false;
        }

        if (bytes == 0)
        {
            return true; // No-op for zero bytes
        }

        if (!dst_ptr || !src_ptr)
        {
            last_error_ = "NCCLCoordinator::copy: null buffer pointer";
            return false;
        }

        if (dst_device_idx < 0 || dst_device_idx >= num_devices_ ||
            src_device_idx < 0 || src_device_idx >= num_devices_)
        {
            last_error_ = "NCCLCoordinator::copy: device index out of range (src=" +
                          std::to_string(src_device_idx) + " dst=" + std::to_string(dst_device_idx) +
                          " num_devices=" + std::to_string(num_devices_) + ")";
            return false;
        }

        // Same device - use cudaMemcpyAsync on coordinator stream (synchronous wait)
        if (src_device_idx == dst_device_idx)
        {
            return submitAndWait([&]()
                                 {
            cudaError_t err = cudaSetDevice(device_ordinals_[src_device_idx]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                return false;
            }

            cudaStream_t stream = static_cast<cudaStream_t>(streams_[src_device_idx]);
            err = cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(err);
                return false;
            }
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(err);
                return false;
            }
            return true; });
        }

        // Different devices - use NCCL send/recv with synchronization
        return submitAndWait([&]()
                             { return doCopy(dst_ptr, dst_device_idx, src_ptr, src_device_idx, bytes, /*wait_for_completion=*/true,
                                             streams_[src_device_idx], streams_[dst_device_idx]); });
#else
        (void)dst_ptr;
        (void)dst_device_idx;
        (void)src_ptr;
        (void)src_device_idx;
        (void)bytes;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::copyOnStreams(
        void *dst_ptr, int dst_device_idx,
        const void *src_ptr, int src_device_idx,
        size_t bytes, void *source_stream, void *destination_stream)
    {
#ifdef HAVE_NCCL
        if (!initialized_.load() || !dst_ptr || !src_ptr || bytes == 0u ||
            !source_stream || !destination_stream ||
            dst_device_idx < 0 || dst_device_idx >= num_devices_ ||
            src_device_idx < 0 || src_device_idx >= num_devices_ ||
            dst_device_idx == src_device_idx)
        {
            last_error_ = "NCCLCoordinator::copyOnStreams: invalid cross-device stream binding";
            return false;
        }
        // A queue round trip serializes communicator use, not GPU completion.
        // Send and receive remain ordered solely by the supplied device DAG.
        return submitAndWait([&]() {
            return doCopy(dst_ptr, dst_device_idx, src_ptr, src_device_idx,
                          bytes, false, source_stream, destination_stream);
        });
#else
        (void)dst_ptr;
        (void)dst_device_idx;
        (void)src_ptr;
        (void)src_device_idx;
        (void)bytes;
        (void)source_stream;
        (void)destination_stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    // ============================================================================
    // Internal Collective Implementations (called ON coordinator thread)
    // ============================================================================

    bool NCCLCoordinator::doInsertCollectiveInputDeps(const char *operation)
    {
#ifdef HAVE_NCCL
        if (compute_streams_.size() != static_cast<size_t>(num_devices_) ||
            compute_events_.size() != static_cast<size_t>(num_devices_))
        {
            last_error_ = std::string(operation) +
                          " requires one registered compute stream and event per device";
            return false;
        }

        for (int i = 0; i < num_devices_; ++i)
        {
            if (!compute_streams_[i] || !compute_events_[i] || !streams_[i])
            {
                last_error_ = std::string(operation) +
                              " encountered an uninitialized stream/event slot for device " +
                              std::to_string(device_ordinals_[i]);
                return false;
            }

            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed before ") +
                              operation + ": " + cudaGetErrorString(err);
                return false;
            }

            auto compute_stream =
                static_cast<cudaStream_t>(compute_streams_[i]);
            auto compute_event =
                static_cast<cudaEvent_t>(compute_events_[i]);
            auto collective_stream =
                static_cast<cudaStream_t>(streams_[i]);
            err = cudaEventRecord(compute_event, compute_stream);
            if (err == cudaSuccess)
                err = cudaStreamWaitEvent(collective_stream, compute_event, 0);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("CUDA event handoff failed before ") +
                              operation + " on device " +
                              std::to_string(device_ordinals_[i]) + ": " +
                              cudaGetErrorString(err);
                return false;
            }
        }
        return true;
#else
        (void)operation;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doAllreduceMulti(const std::vector<void *> &buffers, size_t count,
                                           int dtype_int, int op_int)
    {
#ifdef HAVE_NCCL
        if (!doInsertCollectiveInputDeps("NCCL allreduce"))
            return false;

        // Start NCCL group for multi-GPU operation
        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Issue allreduce for each device
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams_[i]);

            r = nccl::ncclAllReduce(buffers[i], buffers[i], count,
                                    toNcclDataTypeInt(dtype_int), toNcclRedOpInt(op_int),
                                    comm, stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclAllReduce failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " + nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        // End NCCL group
        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Record completion events for all devices
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice for event record failed: ") + cudaGetErrorString(err);
                return false;
            }

            err = cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[i]),
                                  static_cast<cudaStream_t>(streams_[i]));
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaEventRecord failed: ") + cudaGetErrorString(err);
                return false;
            }
        }

        LOG_TRACE("[NCCLCoordinator] AllreduceMulti completed: " << count << " elements");
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doAllgatherMulti(const std::vector<const void *> &send_buffers,
                                           const std::vector<void *> &recv_buffers,
                                           size_t send_count, int dtype_int)
    {
#ifdef HAVE_NCCL
        if (!doInsertCollectiveInputDeps("NCCL allgather"))
            return false;

        // Start NCCL group
        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Issue allgather for each device
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams_[i]);

            r = nccl::ncclAllGather(send_buffers[i], recv_buffers[i], send_count,
                                    toNcclDataTypeInt(dtype_int), comm, stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclAllGather failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " + nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        // End NCCL group
        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Record completion events
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice for event record failed: ") + cudaGetErrorString(err);
                return false;
            }

            err = cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[i]),
                                  static_cast<cudaStream_t>(streams_[i]));
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaEventRecord failed: ") + cudaGetErrorString(err);
                return false;
            }
        }

        LOG_TRACE("[NCCLCoordinator] AllgatherMulti completed: " << send_count << " elements per device");
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doBroadcastMulti(const std::vector<void *> &buffers, size_t count,
                                           int dtype_int, int root)
    {
#ifdef HAVE_NCCL
        if (!doInsertCollectiveInputDeps("NCCL broadcast"))
            return false;

        // Start NCCL group
        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Issue broadcast for each device
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams_[i]);

            // ncclBroadcast: sendbuff and recvbuff can be the same for in-place
            r = nccl::ncclBroadcast(buffers[i], buffers[i], count,
                                    toNcclDataTypeInt(dtype_int), root, comm, stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclBroadcast failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " + nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        // End NCCL group
        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Record completion events
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice for event record failed: ") + cudaGetErrorString(err);
                return false;
            }

            err = cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[i]),
                                  static_cast<cudaStream_t>(streams_[i]));
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaEventRecord failed: ") + cudaGetErrorString(err);
                return false;
            }
        }

        LOG_TRACE("[NCCLCoordinator] BroadcastMulti completed: " << count << " elements from root " << root);
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doReduceScatterMulti(const std::vector<const void *> &send_buffers,
                                               const std::vector<void *> &recv_buffers,
                                               size_t recv_count, int dtype_int, int op_int)
    {
#ifdef HAVE_NCCL
        if (!doInsertCollectiveInputDeps("NCCL reduce-scatter"))
            return false;

        // Start NCCL group
        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Issue reduce-scatter for each device
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
                nccl::ncclGroupEnd();
                return false;
            }

            nccl::ncclComm_t comm = static_cast<nccl::ncclComm_t>(comms_[i]);
            cudaStream_t stream = static_cast<cudaStream_t>(streams_[i]);

            r = nccl::ncclReduceScatter(send_buffers[i], recv_buffers[i], recv_count,
                                        toNcclDataTypeInt(dtype_int), toNcclRedOpInt(op_int),
                                        comm, stream);
            if (r != nccl::ncclSuccess)
            {
                last_error_ = std::string("ncclReduceScatter failed for device ") +
                              std::to_string(device_ordinals_[i]) + ": " + nccl::ncclGetErrorString(r);
                nccl::ncclGroupEnd();
                return false;
            }
        }

        // End NCCL group
        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Record completion events
        for (int i = 0; i < num_devices_; ++i)
        {
            cudaError_t err = cudaSetDevice(device_ordinals_[i]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice for event record failed: ") + cudaGetErrorString(err);
                return false;
            }

            err = cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[i]),
                                  static_cast<cudaStream_t>(streams_[i]));
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaEventRecord failed: ") + cudaGetErrorString(err);
                return false;
            }
        }

        LOG_TRACE("[NCCLCoordinator] ReduceScatterMulti completed: " << recv_count << " elements per device");
        return true;
#else
        last_error_ = "NCCL not available";
        return false;
#endif
    }

    bool NCCLCoordinator::doCopy(void *dst_ptr, int dst_device_idx,
                                 const void *src_ptr, int src_device_idx,
                                 size_t bytes, bool wait_for_completion,
                                 void *source_stream, void *destination_stream)
    {
#ifdef HAVE_NCCL
        // Start NCCL group for paired send/recv
        nccl::ncclResult_t r = nccl::ncclGroupStart();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupStart failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        // Issue send from source device
        cudaError_t err = cudaSetDevice(device_ordinals_[src_device_idx]);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaSetDevice (src) failed: ") + cudaGetErrorString(err);
            nccl::ncclGroupEnd();
            return false;
        }

        nccl::ncclComm_t src_comm = static_cast<nccl::ncclComm_t>(comms_[src_device_idx]);
        cudaStream_t src_stream = static_cast<cudaStream_t>(source_stream);

        // ncclSend: peer rank is the destination device index within the communicator
        r = nccl::ncclSend(src_ptr, bytes, nccl::ncclInt8, dst_device_idx, src_comm, src_stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclSend failed: ") + nccl::ncclGetErrorString(r);
            nccl::ncclGroupEnd();
            return false;
        }

        // Issue recv on destination device
        err = cudaSetDevice(device_ordinals_[dst_device_idx]);
        if (err != cudaSuccess)
        {
            last_error_ = std::string("cudaSetDevice (dst) failed: ") + cudaGetErrorString(err);
            nccl::ncclGroupEnd();
            return false;
        }

        nccl::ncclComm_t dst_comm = static_cast<nccl::ncclComm_t>(comms_[dst_device_idx]);
        cudaStream_t dst_stream = static_cast<cudaStream_t>(destination_stream);

        // ncclRecv: peer rank is the source device index within the communicator
        r = nccl::ncclRecv(dst_ptr, bytes, nccl::ncclInt8, src_device_idx, dst_comm, dst_stream);
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclRecv failed: ") + nccl::ncclGetErrorString(r);
            nccl::ncclGroupEnd();
            return false;
        }

        // End NCCL group - this enqueues the actual transfer on the streams
        r = nccl::ncclGroupEnd();
        if (r != nccl::ncclSuccess)
        {
            last_error_ = std::string("ncclGroupEnd failed: ") + nccl::ncclGetErrorString(r);
            return false;
        }

        if (wait_for_completion)
        {
            // Synchronize both streams to ensure copy is complete
            err = cudaSetDevice(device_ordinals_[src_device_idx]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice (sync src) failed: ") + cudaGetErrorString(err);
                return false;
            }
            err = cudaStreamSynchronize(src_stream);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaStreamSynchronize (src) failed: ") + cudaGetErrorString(err);
                return false;
            }

            err = cudaSetDevice(device_ordinals_[dst_device_idx]);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaSetDevice (sync dst) failed: ") + cudaGetErrorString(err);
                return false;
            }
            err = cudaStreamSynchronize(dst_stream);
            if (err != cudaSuccess)
            {
                last_error_ = std::string("cudaStreamSynchronize (dst) failed: ") + cudaGetErrorString(err);
                return false;
            }
        }

        // Record completion events (for both sync and async paths)
        err = cudaSetDevice(device_ordinals_[src_device_idx]);
        if (err == cudaSuccess)
        {
            CUDA_CHECK_VOID(cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[src_device_idx]), src_stream));
        }
        err = cudaSetDevice(device_ordinals_[dst_device_idx]);
        if (err == cudaSuccess)
        {
            CUDA_CHECK_VOID(cudaEventRecord(static_cast<cudaEvent_t>(completion_events_[dst_device_idx]), dst_stream));
        }

        LOG_DEBUG("[NCCLCoordinator] Copy " << (wait_for_completion ? "completed" : "enqueued")
                                            << ": " << bytes << " bytes from device "
                                            << device_ordinals_[src_device_idx] << " to device " << device_ordinals_[dst_device_idx]);
        return true;
#else
        (void)dst_ptr;
        (void)dst_device_idx;
        (void)src_ptr;
        (void)src_device_idx;
        (void)bytes;
        (void)wait_for_completion;
        (void)source_stream;
        (void)destination_stream;
        last_error_ = "NCCL not available";
        return false;
#endif
    }

} // namespace llaminar2
