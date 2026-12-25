/**
 * @file CUDAGraphCapture.cu
 * @brief CUDA graph capture, replay, and device-controlled graph composition.
 *
 * CUDA conditional nodes accept a narrower set of body-node types than an
 * ordinary captured graph. Event record/wait nodes, host nodes, allocation
 * nodes, and nested conditionals cannot be cloned into transaction bodies.
 * Retained ordered timelines instead record fragments directly in their final
 * parent, preserving conditional handle identity without cloning or recapture.
 * The same timeline may import an independently recorded complete graph, such
 * as a persistent collective. Open or foreign fragment views remain invalid;
 * only fragments belonging to this owner may reuse its in-place frontiers.
 * Cloned conditional-body compositions authenticate source graphs recursively.
 * Ordering must be expressed by the graph's native dependency edges at the
 * producer; graph composition never rewrites a captured lifecycle after the
 * fact. Before instantiation, an owner-only transitive reduction removes
 * redundant full-completion edges without changing that lifecycle's ordering.
 * Mapped peer waits occupy a single sleeping warp rather than a batch-memory
 * scheduling channel: outstanding waits from distinct graph executables must
 * not prevent an independent controller or DMA producer from making progress.
 * Planning callers prepare captured-kernel context requirements before native
 * executable construction. Context-private storage receives a measured PMA
 * lease with context lifetime, so executable-pool observations cannot consume
 * that allocation or pretend graph destruction returned it.
 */

#ifdef HAVE_CUDA

#include "backends/cuda/CUDALiveLaunchMemoryContract.h"
#include "backends/detail/GPUFlatGraphInspection.h"
#include "CUDAGraphCapture.h"
#include "NvidiaDeviceContext.h"
#include "CUDADriverApi.h"
#include "CUDABackend.h"
#include "../BackendManager.h"
#include "../GPUGraphComputeNodeBudget.h"
#include "../GPUGraphKernelCensus.h"
#include "../NativeParallelGraphBranch.h"
#include "../NativeGraphDependencyReduction.h"
#include "../../utils/Logger.h"
#include "transfer/TransferEngine.h"
#include "../../utils/PerfStatsCollector.h"

#include <cuda.h>
#include <cuda/atomic>

#include <algorithm>
#include <utility>
#include <array>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Tracks native CUDA conditional node bodies owned by a root graph.
         *
         * CUDA runtime APIs return conditional body graphs only at node creation
         * (`cudaGraphAddNode`), without a later query getter. Every conditional
         * creation site inside this translation unit registers its bodies under
         * the owning root `cudaGraph_t` and unregisters them before `cudaGraphDestroy`.
         */
        class CudaConditionalNodeRegistry
        {
        public:
            struct Entry
            {
                cudaGraph_t owner_graph = nullptr;
                detail::GPUGraphNodeCategory category = detail::GPUGraphNodeCategory::NonCompute;
                std::vector<cudaGraph_t> bodies;
            };

            static CudaConditionalNodeRegistry &instance()
            {
                static CudaConditionalNodeRegistry registry;
                return registry;
            }

            void registerNode(
                cudaGraph_t owner_graph,
                cudaGraphNode_t node,
                detail::GPUGraphNodeCategory category,
                const cudaGraph_t *bodies,
                std::size_t body_count)
            {
                if (!owner_graph || !node)
                    return;
                std::lock_guard<std::mutex> lock(mutex_);
                Entry entry;
                entry.owner_graph = owner_graph;
                entry.category = category;
                if (bodies && body_count > 0u)
                    entry.bodies.assign(bodies, bodies + body_count);
                entries_[node] = std::move(entry);
                by_owner_[owner_graph].push_back(node);
            }

            void unregisterGraph(cudaGraph_t owner_graph)
            {
                if (!owner_graph)
                    return;
                std::lock_guard<std::mutex> lock(mutex_);
                const auto it = by_owner_.find(owner_graph);
                if (it == by_owner_.end())
                    return;
                for (const cudaGraphNode_t node : it->second)
                    entries_.erase(node);
                by_owner_.erase(it);
            }

            bool lookup(
                cudaGraphNode_t node,
                detail::GPUGraphNodeCategory *category_out,
                std::vector<cudaGraph_t> *bodies_out) const
            {
                std::lock_guard<std::mutex> lock(mutex_);
                const auto it = entries_.find(node);
                if (it == entries_.end())
                    return false;
                if (category_out)
                    *category_out = it->second.category;
                if (bodies_out)
                    *bodies_out = it->second.bodies;
                return true;
            }

        private:
            mutable std::mutex mutex_;
            std::unordered_map<cudaGraphNode_t, Entry> entries_;
            std::unordered_map<cudaGraph_t, std::vector<cudaGraphNode_t>> by_owner_;
        };

        /** @brief CUDA native graph adapter for the hard compute-node ceiling. */
        struct CUDAComputeNodeBudgetAPI
        {
            using Graph = cudaGraph_t;
            using Node = cudaGraphNode_t;
            using Error = cudaError_t;
            static constexpr Error success = cudaSuccess;

            static const char *errorString(Error status) { return cudaGetErrorString(status); }

            static Error nodes(Graph graph, Node *out, std::size_t *count)
            {
                return cudaGraphGetNodes(graph, out, count);
            }

            static Error classify(Node node, detail::GPUGraphNodeCategory *out)
            {
                // Use the CUDA Driver API rather than cudaGraphNodeGetType so
                // driver-only node types (such as CU_GRAPH_NODE_TYPE_BATCH_MEM_OP
                // emitted by cuStreamWaitValue32/cuStreamWriteValue32) classify
                // cleanly as NonCompute instead of returning cudaErrorUnknown.
                CUgraphNodeType cu_type = CU_GRAPH_NODE_TYPE_EMPTY;
                const CUresult cu_status =
                    llaminar2::CUDADriverApi::instance().graphNodeGetType(
                        reinterpret_cast<CUgraphNode>(node), &cu_type);
                if (cu_status != CUDA_SUCCESS)
                    return cudaErrorUnknown;
                switch (cu_type)
                {
                case CU_GRAPH_NODE_TYPE_KERNEL:
                    *out = detail::GPUGraphNodeCategory::Compute;
                    return cudaSuccess;
                case CU_GRAPH_NODE_TYPE_GRAPH:
                    *out = detail::GPUGraphNodeCategory::ChildGraph;
                    return cudaSuccess;
#if CUDART_VERSION >= 12030
                case CU_GRAPH_NODE_TYPE_CONDITIONAL:
                    return CudaConditionalNodeRegistry::instance().lookup(node, out, nullptr)
                               ? cudaSuccess
                               : cudaErrorInvalidValue;
#endif
                default:
                    *out = detail::GPUGraphNodeCategory::NonCompute;
                    return cudaSuccess;
                }
            }

            static Error childGraph(Node node, Graph *out)
            {
                return cudaGraphChildGraphNodeGetGraph(node, out);
            }

            static Error conditionalGraphs(Node node, std::vector<Graph> &out)
            {
#if CUDART_VERSION >= 12030
                return CudaConditionalNodeRegistry::instance().lookup(node, nullptr, &out)
                           ? cudaSuccess
                           : cudaErrorInvalidValue;
#else
                (void)node;
                out.clear();
                return cudaSuccess;
#endif
            }
        };
    } // namespace

#if CUDART_VERSION >= 12030
    void registerCUDAConditionalGraphNode(
        cudaGraph_t owner_graph,
        cudaGraphNode_t node,
        const cudaConditionalNodeParams &params)
    {
        detail::GPUGraphNodeCategory category = detail::GPUGraphNodeCategory::ConditionalIf;
        switch (params.type)
        {
        case cudaGraphCondTypeIf:
            category = detail::GPUGraphNodeCategory::ConditionalIf;
            break;
        case cudaGraphCondTypeWhile:
            category = detail::GPUGraphNodeCategory::ConditionalWhile;
            break;
        case cudaGraphCondTypeSwitch:
            category = detail::GPUGraphNodeCategory::ConditionalSwitch;
            break;
        }
        CudaConditionalNodeRegistry::instance().registerNode(
            owner_graph, node, category, params.phGraph_out, params.size);
    }
#endif

    /**
     * @brief One native graph definition shared by its owner and recording views.
     *
     * Conditional handles are born in this definition and never cloned. Views
     * keep storage alive but cannot instantiate it. Only the owner seals the
     * complete fragment set, then creates the sole executable.
     */
    struct CUDAGraphCapture::OrderedTimelineRecording
    {
        enum class State { Open, Recording, Sealed, Failed };
        cudaGraph_t graph = nullptr;
        int device_ordinal = -1;
        State state = State::Open;
        std::size_t fragment_count = 0u;
        bool requires_device_node_upload = false;
        std::vector<DeferredLaunchSite> deferred_launches;

        /** @brief Release the definition once the last owner/view is retired. */
        ~OrderedTimelineRecording()
        {
            if (graph)
            {
                CudaConditionalNodeRegistry::instance().unregisterGraph(graph);
                if (cudaSetDevice(device_ordinal) != cudaSuccess ||
                    cudaGraphDestroy(graph) != cudaSuccess)
                {
                    LOG_ERROR("[CUDAGraphCapture] Failed to retire ordered timeline definition");
                    std::terminate();
                }
            }
        }
    };

    namespace
    {
        /** @brief Lossless CUDA edge operations for the common setup compiler. */
        struct CUDADependencyReductionAPI
        {
            using Graph = cudaGraph_t;
            using Node = cudaGraphNode_t;
#if CUDART_VERSION >= 12030
            using EdgeData = cudaGraphEdgeData;
#else
            /** @brief Older CUDA graphs expose full-completion edges only. */
            struct EdgeData {};
#endif
            static constexpr auto success = cudaSuccess;
            static constexpr auto nodes = cudaGraphGetNodes;
            static constexpr auto errorString = cudaGetErrorString;

            /** @brief Read all native edge annotations, never a lossy projection. */
            static cudaError_t edges(Graph graph, Node *from, Node *to,
                                     EdgeData *data, std::size_t *count)
            {
#if CUDART_VERSION >= 13000
                return cudaGraphGetEdges(graph, from, to, data, count);
#elif CUDART_VERSION >= 12030
                return cudaGraphGetEdges_v2(graph, from, to, data, count);
#else
                return cudaGraphGetEdges(graph, from, to, count);
#endif
            }

            /** @brief Preserve programmatic/launch ports and unknown annotations. */
            static detail::NativeDependencyKind kind(const EdgeData &data)
            {
#if CUDART_VERSION >= 12030
                if (data.from_port != 0 || data.to_port != 0 || data.type != 0 ||
                    std::any_of(std::begin(data.reserved), std::end(data.reserved),
                                [](auto byte) { return byte != 0; }))
                    return detail::NativeDependencyKind::PreserveNative;
#endif
                return detail::NativeDependencyKind::FullCompletion;
            }

            /** @brief Remove exactly the proved edges with their original metadata. */
            static cudaError_t remove(Graph graph, const Node *from, const Node *to,
                                      const EdgeData *data, std::size_t count)
            {
#if CUDART_VERSION >= 13000
                return cudaGraphRemoveDependencies(graph, from, to, data, count);
#elif CUDART_VERSION >= 12030
                return cudaGraphRemoveDependencies_v2(graph, from, to, data, count);
#else
                return cudaGraphRemoveDependencies(graph, from, to, count);
#endif
            }
        };

        /**
         * @brief Acquire a peer timeline without blocking a CUDA work channel.
         *
         * Native batch-memory waits can starve unrelated submissions when
         * distinct retained graphs expose several pending peers. A one-thread
         * kernel leaves copy engines and other SMs available to the producer.
         * The sleep limits polling traffic; the final system-acquire load
         * orders the peer's payload before dependent graph work consumes it.
         */
        __global__ void waitSystemAcquireValue64(
            std::uint64_t *signal,
            std::uint64_t value)
        {
            cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> word(*signal);
            while (word.load(cuda::memory_order_acquire) < value)
                __nanosleep(128u);
        }

        /**
         * @brief Append one single-warp system-acquire wait at an exact frontier.
         * @return CUDA validation or graph construction status.
         *
         * Active capture and explicit timeline composition use this same
         * lowering so transaction construction cannot change progress semantics.
         */
        cudaError_t addSystemWaitValue64Node(
            cudaGraphNode_t *node,
            cudaGraph_t graph,
            const cudaGraphNode_t *dependencies,
            std::size_t dependency_count,
            void *signal,
            std::uint64_t value) noexcept
        {
            if (!node || !graph || !signal || value == 0u ||
                (dependency_count > 0u && !dependencies) ||
                (reinterpret_cast<std::uintptr_t>(signal) &
                 (alignof(std::uint64_t) - 1u)) != 0u)
                return cudaErrorInvalidValue;
            auto *signal_argument = static_cast<std::uint64_t *>(signal);
            void *arguments[] = {&signal_argument, &value};
            cudaKernelNodeParams params{};
            params.func = reinterpret_cast<void *>(waitSystemAcquireValue64);
            params.gridDim = dim3(1u, 1u, 1u);
            params.blockDim = dim3(1u, 1u, 1u);
            params.kernelParams = arguments;
            return cudaGraphAddKernelNode(
                node, graph, dependencies, dependency_count, &params);
        }

        /**
         * @brief Publish mapped timeline state after flushing prior GPU writes.
         *
         * A driver batch-memory write can make its signal visible to another
         * vendor before mapped writes inside a preceding child graph have
         * reached system scope. The explicit fence and aligned volatile store
         * make the publication edge part of the retained device transaction.
         */
        __global__ void publishSystemReleaseValue64(
            std::uint64_t *signal,
            std::uint64_t value)
        {
            if (blockIdx.x == 0u && threadIdx.x == 0u)
            {
                __threadfence_system();
                *reinterpret_cast<volatile std::uint64_t *>(signal) = value;
            }
        }

        /**
         * @brief Append one system-release mapped publication kernel node.
         * @return CUDA status from validation or graph construction.
         */
        cudaError_t addSystemReleaseValue64Node(
            cudaGraphNode_t *node,
            cudaGraph_t graph,
            const cudaGraphNode_t *dependencies,
            std::size_t dependency_count,
            void *signal,
            std::uint64_t value) noexcept
        {
            if (!node || !graph || !signal || value == 0u ||
                (dependency_count > 0u && !dependencies) ||
                (reinterpret_cast<std::uintptr_t>(signal) &
                 (alignof(std::uint64_t) - 1u)) != 0u)
            {
                return cudaErrorInvalidValue;
            }
            auto *signal_argument = static_cast<std::uint64_t *>(signal);
            std::uint64_t value_argument = value;
            void *arguments[] = {&signal_argument, &value_argument};
            cudaKernelNodeParams params{};
            params.func = reinterpret_cast<void *>(publishSystemReleaseValue64);
            params.gridDim = dim3(1u, 1u, 1u);
            params.blockDim = dim3(1u, 1u, 1u);
            params.sharedMemBytes = 0u;
            params.kernelParams = arguments;
            params.extra = nullptr;
            return cudaGraphAddKernelNode(
                node,
                graph,
                dependencies,
                dependency_count,
                &params);
        }
    } // namespace

    bool appendCUDAActiveCaptureTimelineWait64(
        cudaStream_t stream,
        void *signal,
        std::uint64_t value) noexcept
    {
        if (!stream || !signal || value == 0u ||
            (reinterpret_cast<std::uintptr_t>(signal) &
             (alignof(std::uint64_t) - 1u)) != 0u)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] Active timeline wait has an invalid stream, signal, or value");
            return false;
        }

        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        unsigned long long capture_id = 0u;
        cudaGraph_t graph = nullptr;
        const cudaGraphNode_t *dependencies = nullptr;
        const cudaGraphEdgeData *edge_data = nullptr;
        std::size_t dependency_count = 0u;
        cudaError_t runtime_status = cudaStreamGetCaptureInfo(
            stream,
            &capture_status,
            &capture_id,
            &graph,
            &dependencies,
            &edge_data,
            &dependency_count);
        if (runtime_status != cudaSuccess ||
            capture_status != cudaStreamCaptureStatusActive || !graph ||
            capture_id == 0u ||
            (dependency_count != 0u && !dependencies))
        {
            LOG_ERROR(
                "[CUDAGraphCapture] Active timeline wait could not resolve its capture frontier: "
                << cudaGetErrorString(runtime_status));
            return false;
        }

        cudaGraphNode_t runtime_node = nullptr;
        runtime_status = addSystemWaitValue64Node(
            &runtime_node, graph, dependencies, dependency_count, signal, value);
        if (runtime_status != cudaSuccess || !runtime_node)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] addSystemWaitValue64Node(active timeline wait) failed: "
                << cudaGetErrorString(runtime_status));
            return false;
        }
        runtime_status = cudaStreamUpdateCaptureDependencies(
            stream,
            &runtime_node,
            /*dependencyData=*/nullptr,
            1u,
            cudaStreamSetCaptureDependencies);
        if (runtime_status != cudaSuccess)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] cudaStreamUpdateCaptureDependencies(active timeline wait) failed: "
                << cudaGetErrorString(runtime_status));
            return false;
        }
        return true;
    }

    namespace
    {
        /** @brief Original full-completion edges borrowed from one active native capture. */
        struct EarlyPacketFrontier
        {
            cudaGraph_t graph = nullptr;
            unsigned long long capture_id = 0;
            std::span<const cudaGraphNode_t> nodes;
        };

        /** @brief Validate status, stream and default memory ordering before redirecting a frontier. */
        EarlyPacketFrontier readEarlyPacketFrontier(cudaStream_t stream)
        {
            if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
                throw std::invalid_argument("CUDA early packet requires its original explicit stream");
            cudaStreamCaptureStatus status{};
            EarlyPacketFrontier result;
            const cudaGraphNode_t* nodes = nullptr;
            const cudaGraphEdgeData* edges = nullptr;
            std::size_t count = 0;
            if (cudaStreamGetCaptureInfo(stream, &status, &result.capture_id, &result.graph,
                    &nodes, &edges, &count) != cudaSuccess || status != cudaStreamCaptureStatusActive ||
                !result.graph || !result.capture_id || (count && (!nodes || !edges)))
                throw std::logic_error("CUDA early packet lost its active native capture frontier");
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto& edge = edges[i];
                if (edge.type || edge.from_port || edge.to_port ||
                    std::any_of(std::begin(edge.reserved), std::end(edge.reserved), [](auto value) { return value != 0; }))
                    throw std::logic_error("CUDA early packet requires full-completion native dependency edges");
            }
            result.nodes = std::span(nodes, count);
            return result;
        }

        /** @brief Redirect the exact stream's next recorded operations to a checked native frontier. */
        void setEarlyPacketFrontier(cudaStream_t stream, std::span<cudaGraphNode_t> nodes, unsigned flags)
        {
            const auto status = cudaStreamUpdateCaptureDependencies(stream, nodes.data(), nullptr, nodes.size(), flags);
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("CUDA early packet frontier update failed: ") + cudaGetErrorString(status));
        }
    }

    /** @copydoc CUDAEarlyPacketPublication::prepare */
    void CUDAEarlyPacketPublication::prepare(void* stream)
    {
        const auto native = static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
            cudaStreamIsCapturing(native, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("CUDA early packet requires cold preparation on its original stream");
        stream_ = native;
        graph_ = nullptr;
        capture_id_ = 0;
        producer_frontier_.clear();
        packet_frontier_.clear();
    }

    /** @copydoc CUDAEarlyPacketPublication::recordCompletedProducer */
    void CUDAEarlyPacketPublication::recordCompletedProducer(void* stream)
    {
        const auto native = static_cast<cudaStream_t>(stream);
        const auto fork = readEarlyPacketFrontier(native);
        if (native != stream_ || fork.nodes.empty() || (graph_ == fork.graph && capture_id_ == fork.capture_id))
            throw std::logic_error("CUDA early packet requires one completed producer on its prepared capture stream");
        graph_ = fork.graph;
        capture_id_ = fork.capture_id;
        producer_frontier_.assign(fork.nodes.begin(), fork.nodes.end());
        packet_frontier_.clear();
    }

    /** @copydoc CUDAEarlyPacketPublication::recordConsumer */
    bool CUDAEarlyPacketPublication::recordConsumer(void* stream, const std::function<bool()>& record)
    {
        const auto native = static_cast<cudaStream_t>(stream);
        const auto primary = readEarlyPacketFrontier(native);
        if (!record || native != stream_ || primary.graph != graph_ || primary.capture_id != capture_id_ ||
            primary.nodes.empty() || producer_frontier_.empty())
            throw std::logic_error("CUDA early packet consumer crossed its original producer's native capture unit");

        auto& fork = packet_frontier_.empty() ? producer_frontier_ : packet_frontier_;
        std::vector<cudaGraphNode_t> join(primary.nodes.begin(), primary.nodes.end());
        std::erase_if(join, [&](const auto node) {
            return std::find(fork.begin(), fork.end(), node) != fork.end();
        });
        if (join.empty())
            throw std::logic_error("CUDA early packet consumer lost the independent arithmetic completion");

        setEarlyPacketFrontier(native, fork, cudaStreamSetCaptureDependencies);
        if (!record())
            return false;
        const auto packet = readEarlyPacketFrontier(native);
        if (packet.graph != graph_ || packet.capture_id != capture_id_ || packet.nodes.empty() ||
            std::equal(packet.nodes.begin(), packet.nodes.end(), fork.begin(), fork.end()))
            throw std::logic_error("CUDA early packet consumer did not record a new native completion");
        packet_frontier_.assign(packet.nodes.begin(), packet.nodes.end());
        setEarlyPacketFrontier(native, join, cudaStreamAddCaptureDependencies);
        return true;
    }

    std::shared_ptr<IEarlyPacketPublication> makeCUDAEarlyPacketPublication()
    {
        return std::make_shared<CUDAEarlyPacketPublication>();
    }

    bool appendCUDAActiveCaptureTimelinePublish64(
        cudaStream_t stream,
        void *signal,
        std::uint64_t value) noexcept
    {
        if (!stream || !signal || value == 0u ||
            (reinterpret_cast<std::uintptr_t>(signal) &
             (alignof(std::uint64_t) - 1u)) != 0u)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] Active timeline publication has an invalid stream, signal, or value");
            return false;
        }

        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        unsigned long long capture_id = 0u;
        cudaGraph_t graph = nullptr;
        const cudaGraphNode_t *dependencies = nullptr;
        const cudaGraphEdgeData *edge_data = nullptr;
        std::size_t dependency_count = 0u;
        cudaError_t status = cudaStreamGetCaptureInfo(
            stream,
            &capture_status,
            &capture_id,
            &graph,
            &dependencies,
            &edge_data,
            &dependency_count);
        if (status != cudaSuccess ||
            capture_status != cudaStreamCaptureStatusActive || !graph ||
            capture_id == 0u ||
            (dependency_count != 0u && !dependencies))
        {
            LOG_ERROR(
                "[CUDAGraphCapture] Active timeline publication could not resolve its capture frontier: "
                << cudaGetErrorString(status));
            return false;
        }

        cudaGraphNode_t node = nullptr;
        status = addSystemReleaseValue64Node(
            &node,
            graph,
            dependencies,
            dependency_count,
            signal,
            value);
        if (status != cudaSuccess || !node)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] addSystemReleaseValue64Node(active timeline publication) failed: "
                << cudaGetErrorString(status));
            return false;
        }
        status = cudaStreamUpdateCaptureDependencies(
            stream,
            &node,
            /*dependencyData=*/nullptr,
            1u,
            cudaStreamSetCaptureDependencies);
        if (status != cudaSuccess)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] cudaStreamUpdateCaptureDependencies(active timeline publication) failed: "
                << cudaGetErrorString(status));
            return false;
        }
        return true;
    }

#if CUDART_VERSION >= 12030
    namespace
    {
        // The retained capture controller records synchronously on one worker.
        // Keep this borrowed identity within its lexical recording scope.
        thread_local const CUDAGraphCapture *final_timeline_capture = nullptr;
    }

    ScopedCUDAFinalTimelineRecording::ScopedCUDAFinalTimelineRecording(
        const IGPUGraphCapture &capture) noexcept
        : previous_(final_timeline_capture)
    {
        const auto *native = dynamic_cast<const CUDAGraphCapture *>(&capture);
        final_timeline_capture =
            native && native->native_capture_active_ &&
                native->recording_role_ == CUDAGraphCapture::RecordingRole::Fragment &&
                native->fragment_state_ == CUDAGraphCapture::FragmentState::Recording
            ? native : nullptr;
    }

    ScopedCUDAFinalTimelineRecording::~ScopedCUDAFinalTimelineRecording()
    {
        final_timeline_capture = previous_;
    }

    bool ScopedCUDAFinalTimelineRecording::admitsConditionalOn(cudaStream_t stream) noexcept
    {
        return final_timeline_capture && final_timeline_capture->native_capture_active_ &&
            final_timeline_capture->stream_ == stream;
    }

#if CUDART_VERSION >= 12080
    /** @copydoc ScopedCUDAFinalTimelineRecording::requireDeviceGridOn */
    cudaGraph_t ScopedCUDAFinalTimelineRecording::requireDeviceGridOn(cudaStream_t stream)
    {
        if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
            !admitsConditionalOn(stream) || !final_timeline_capture->timeline_recording_ ||
            final_timeline_capture->timeline_recording_->state !=
                CUDAGraphCapture::OrderedTimelineRecording::State::Recording)
            throw std::logic_error("Device-sized CUDA work requires its exact final timeline recording");
        auto& recording = *final_timeline_capture->timeline_recording_;
        recording.requires_device_node_upload = true;
        return recording.graph;
    }

    /** @copydoc appendCUDADeviceSizedKernels */
    void appendCUDADeviceSizedKernels(cudaStream_t stream,
        std::span<const cudaKernelNodeParams> launches,
        const std::function<bool(std::span<const cudaGraphDeviceNode_t>)>& publish)
    {
        if (launches.empty() || !publish ||
            std::any_of(launches.begin(), launches.end(), [](const auto& launch) { return !launch.func; }))
            throw std::invalid_argument("Device-sized CUDA work requires ordered native arithmetic and a plan publisher");
        const auto graph = ScopedCUDAFinalTimelineRecording::requireDeviceGridOn(stream);
        const auto require = [](cudaError_t status, const char* operation) {
            if (status != cudaSuccess)
                throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
        };
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        unsigned long long capture = 0;
        cudaGraph_t observed = nullptr;
        const cudaGraphNode_t* frontier = nullptr;
        const cudaGraphEdgeData* edges = nullptr;
        std::size_t count = 0;
        require(cudaStreamGetCaptureInfo(stream, &status, &capture, &observed, &frontier, &edges, &count),
            "read device-sized CUDA capture frontier");
        if (status != cudaStreamCaptureStatusActive || observed != graph || (count && (!frontier || !edges)))
            throw std::logic_error("Device-sized CUDA arithmetic lost its original native capture");
        std::vector<cudaGraphNode_t> incoming;
        if (count)
            incoming.assign(frontier, frontier + count);
        std::vector<cudaGraphNode_t> nodes;
        std::vector<cudaGraphDeviceNode_t> handles;
        nodes.reserve(launches.size());
        handles.reserve(launches.size());
        for (const auto& launch : launches)
        {
            cudaGraphNode_t node = nullptr;
            require(cudaGraphAddKernelNode(&node, graph, nullptr, 0, &launch), "append device-sized CUDA arithmetic");
            cudaKernelNodeAttrValue attribute{};
            attribute.deviceUpdatableKernelNode.deviceUpdatable = 1;
            require(cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &attribute),
                "mark device-sized CUDA arithmetic");
            require(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &attribute),
                "borrow device-sized CUDA arithmetic handle");
            if (!attribute.deviceUpdatableKernelNode.devNode)
                throw std::logic_error("CUDA device-sized arithmetic did not publish its device node handle");
            nodes.push_back(node);
            handles.push_back(attribute.deviceUpdatableKernelNode.devNode);
        }

        if (!publish(handles))
            throw std::runtime_error("Device-sized CUDA plan publisher did not record successfully");
        unsigned long long current_capture = 0;
        require(cudaStreamGetCaptureInfo(stream, &status, &current_capture, &observed, &frontier, &edges, &count),
            "read device-sized CUDA plan completion");
        if (status != cudaStreamCaptureStatusActive || current_capture != capture || observed != graph ||
            !count || !frontier || !edges || std::equal(incoming.begin(), incoming.end(), frontier, frontier + count))
            throw std::logic_error("Device-sized CUDA plan publisher did not produce an original completion frontier");
        // Full-memory ordering is required because the publisher authors the
        // arithmetic grid as well as every packed descriptor and live count.
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto& edge = edges[i];
            if (edge.from_port || edge.to_port || edge.type ||
                std::any_of(std::begin(edge.reserved), std::end(edge.reserved), [](auto byte) { return byte != 0; }))
                throw std::logic_error("Device-sized CUDA work requires the plan's full-completion edge");
            require(cudaGraphAddDependencies(graph, frontier + i, nodes.data(), nullptr, 1),
                "order device-sized CUDA arithmetic after plan");
        }
        for (std::size_t i = 1; i < nodes.size(); ++i)
            require(cudaGraphAddDependencies(graph, &nodes[i - 1], &nodes[i], nullptr, 1),
                "order device-sized CUDA arithmetic phases");
        require(cudaStreamUpdateCaptureDependencies(stream, &nodes.back(), nullptr, 1, cudaStreamSetCaptureDependencies),
            "publish device-sized CUDA completion frontier");
    }
#endif

    CUDAActiveCaptureConditional::CUDAActiveCaptureConditional(
        cudaStream_t stream,
        CUDAActiveCaptureConditionalKind kind)
        : stream_(stream), kind_(kind)
    {
        if (!stream_)
        {
            (void)fail(
                "CUDA active-capture conditional requires an explicit non-default stream");
            return;
        }

        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        const cudaGraphNode_t *dependencies = nullptr;
        const cudaGraphEdgeData *edge_data = nullptr;
        std::size_t dependency_count = 0;
        cudaError_t status = cudaStreamGetCaptureInfo(
            stream_,
            &capture_status,
            &capture_id_,
            &parent_graph_,
            &dependencies,
            &edge_data,
            &dependency_count);
        if (status != cudaSuccess)
        {
            (void)fail("cudaStreamGetCaptureInfo(active conditional)", status);
            return;
        }
        if (capture_status != cudaStreamCaptureStatusActive || !parent_graph_)
        {
            (void)fail(
                "CUDA active-capture conditional was requested outside an active stream capture");
            return;
        }
        if (dependency_count > 0 && (!dependencies || !edge_data))
        {
            (void)fail(
                "CUDA active-capture dependency frontier omitted node or edge metadata");
            return;
        }

        if (dependency_count > 0)
        {
            incoming_dependencies_.assign(
                dependencies,
                dependencies + dependency_count);
            incoming_edge_data_.assign(
                edge_data,
                edge_data + dependency_count);
        }

        status = cudaGraphConditionalHandleCreate(
            &condition_,
            parent_graph_,
            /*defaultLaunchValue=*/0,
            cudaGraphCondAssignDefault);
        if (status != cudaSuccess)
        {
            (void)fail(
                "cudaGraphConditionalHandleCreate(active conditional)",
                status);
            return;
        }
        state_ = State::AwaitingPredicate;
    }

    bool CUDAActiveCaptureConditional::ready() const noexcept
    {
        return state_ == State::AwaitingPredicate && condition_ != 0 &&
               parent_graph_ != nullptr && stream_ != nullptr;
    }

    bool CUDAActiveCaptureConditional::bindPublishedPredicate()
    {
        if (!ready())
            return fail(
                "CUDA active-capture conditional predicate frontier was bound out of lifecycle order");

        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        unsigned long long current_capture_id = 0;
        cudaGraph_t current_graph = nullptr;
        const cudaGraphNode_t *dependencies = nullptr;
        const cudaGraphEdgeData *edge_data = nullptr;
        std::size_t dependency_count = 0;
        cudaError_t status = cudaStreamGetCaptureInfo(
            stream_,
            &capture_status,
            &current_capture_id,
            &current_graph,
            &dependencies,
            &edge_data,
            &dependency_count);
        if (status != cudaSuccess)
            return fail(
                "cudaStreamGetCaptureInfo(bind published predicate)",
                status);
        if (capture_status != cudaStreamCaptureStatusActive ||
            current_capture_id != capture_id_ || current_graph != parent_graph_)
        {
            return fail(
                "CUDA active-capture conditional predicate publisher lost its parent capture identity");
        }
        if (dependency_count == 0 || !dependencies || !edge_data)
            return fail(
                "CUDA active-capture conditional predicate publisher produced no dependency frontier");

        const bool frontier_unchanged =
            dependency_count == incoming_dependencies_.size() &&
            std::equal(
                dependencies,
                dependencies + dependency_count,
                incoming_dependencies_.begin());
        if (frontier_unchanged)
            return fail(
                "CUDA active-capture conditional predicate publisher enqueued no graph operation");

        state_ = State::AwaitingBranches;
        return true;
    }

    bool CUDAActiveCaptureConditional::beginBranches()
    {
        if (state_ != State::AwaitingBranches)
            return fail(
                "CUDA active-capture conditional branches were begun out of lifecycle order");

        std::vector<cudaGraphNode_t> dependencies;
        std::vector<cudaGraphEdgeData> edge_data;
        if (!queryCurrentFrontier(
                dependencies,
                edge_data,
                "begin conditional branches"))
        {
            return false;
        }
        return materializeBranches(dependencies, edge_data);
    }

    bool CUDAActiveCaptureConditional::beginBranchesWithConcurrentRootKernel(
        const cudaKernelNodeParams &params,
        const char *semantic_name)
    {
        if (state_ != State::AwaitingBranches ||
            kind_ != CUDAActiveCaptureConditionalKind::IfOnly ||
            concurrent_root_node_)
        {
            return fail(
                "CUDA concurrent-root conditional was begun out of lifecycle order or with a two-body topology");
        }
        if (!semantic_name || semantic_name[0] == '\0' || !params.func ||
            params.gridDim.x == 0 || params.gridDim.y == 0 ||
            params.gridDim.z == 0 || params.blockDim.x == 0 ||
            params.blockDim.y == 0 || params.blockDim.z == 0 ||
            (params.kernelParams && params.extra))
        {
            return fail(
                "CUDA concurrent-root conditional has invalid semantic identity or launch parameters");
        }

        std::vector<cudaGraphNode_t> dependencies;
        std::vector<cudaGraphEdgeData> edge_data;
        if (!queryCurrentFrontier(
                dependencies,
                edge_data,
                "begin concurrent-root conditional branches"))
        {
            return false;
        }

        const cudaError_t root_status = cudaGraphAddKernelNode(
            &concurrent_root_node_,
            parent_graph_,
            dependencies.data(),
            dependencies.size(),
            &params);
        if (root_status != cudaSuccess)
        {
            return fail(
                std::string("cudaGraphAddKernelNode(concurrent root '") +
                semantic_name + "'): " + cudaGetErrorString(root_status));
        }

        return materializeBranches(dependencies, edge_data);
    }

    bool CUDAActiveCaptureConditional::queryCurrentFrontier(
        std::vector<cudaGraphNode_t> &dependencies_out,
        std::vector<cudaGraphEdgeData> &edge_data_out,
        const char *operation)
    {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        unsigned long long current_capture_id = 0;
        cudaGraph_t current_graph = nullptr;
        const cudaGraphNode_t *dependencies = nullptr;
        const cudaGraphEdgeData *edge_data = nullptr;
        std::size_t dependency_count = 0;
        cudaError_t status = cudaStreamGetCaptureInfo(
            stream_,
            &capture_status,
            &current_capture_id,
            &current_graph,
            &dependencies,
            &edge_data,
            &dependency_count);
        if (status != cudaSuccess)
        {
            const std::string capture_operation =
                std::string("cudaStreamGetCaptureInfo(") +
                (operation ? operation : "query current frontier") + ")";
            return fail(capture_operation.c_str(), status);
        }
        if (capture_status != cudaStreamCaptureStatusActive ||
            current_capture_id != capture_id_ || current_graph != parent_graph_)
        {
            return fail(
                "CUDA active-capture conditional lost its parent identity before branch construction");
        }
        if (dependency_count == 0 || !dependencies || !edge_data)
            return fail(
                "CUDA active-capture conditional has no prepared branch-input frontier");

        dependencies_out.assign(
            dependencies,
            dependencies + dependency_count);
        edge_data_out.assign(edge_data, edge_data + dependency_count);
        return true;
    }

    bool CUDAActiveCaptureConditional::materializeBranches(
        const std::vector<cudaGraphNode_t> &dependencies,
        const std::vector<cudaGraphEdgeData> &edge_data)
    {
        if (state_ != State::AwaitingBranches || dependencies.empty() ||
            dependencies.size() != edge_data.size())
        {
            return fail(
                "CUDA active-capture conditional received an invalid prepared frontier");
        }
        cudaGraphNodeParams conditional_params{};
        conditional_params.type = cudaGraphNodeTypeConditional;
        conditional_params.conditional.handle = condition_;
        conditional_params.conditional.type = cudaGraphCondTypeIf;
        conditional_params.conditional.size =
            kind_ == CUDAActiveCaptureConditionalKind::IfOnly ? 1 : 2;
        const cudaError_t status = cudaGraphAddNode(
            &conditional_node_,
            parent_graph_,
            dependencies.data(),
            edge_data.data(),
            dependencies.size(),
            &conditional_params);
        if (status != cudaSuccess)
            return fail("cudaGraphAddNode(active conditional)", status);
        if (!conditional_params.conditional.phGraph_out ||
            !conditional_params.conditional.phGraph_out[0] ||
            (kind_ == CUDAActiveCaptureConditionalKind::IfElse &&
             !conditional_params.conditional.phGraph_out[1]))
        {
            return fail(
                "CUDA did not materialize the declared active-capture conditional bodies");
        }

        branch_graphs_[branchIndex(
            CUDAActiveCaptureConditionalBranch::IfNonZero)] =
            conditional_params.conditional.phGraph_out[0];
        if (kind_ == CUDAActiveCaptureConditionalKind::IfElse)
        {
            branch_graphs_[branchIndex(
                CUDAActiveCaptureConditionalBranch::ElseZero)] =
                conditional_params.conditional.phGraph_out[1];
        }
        CudaConditionalNodeRegistry::instance().registerNode(
            parent_graph_,
            conditional_node_,
            detail::GPUGraphNodeCategory::ConditionalIf,
            conditional_params.conditional.phGraph_out,
            conditional_params.conditional.size);
        state_ = State::BuildingBranches;
        return true;
    }

    bool CUDAActiveCaptureConditional::appendKernel(
        CUDAActiveCaptureConditionalBranch branch,
        const cudaKernelNodeParams &params,
        const char *semantic_name)
    {
        return appendKernel(branch, params, semantic_name, CUDACapturedKernelGrid::Ordinary);
    }

    bool CUDAActiveCaptureConditional::appendKernel(
        CUDAActiveCaptureConditionalBranch branch,
        const cudaKernelNodeParams &params,
        const char *semantic_name,
        CUDACapturedKernelGrid grid)
    {
        const std::size_t index = branchIndex(branch);
        if (state_ != State::BuildingBranches || index >= branch_graphs_.size() ||
            (branch == CUDAActiveCaptureConditionalBranch::ElseZero &&
             kind_ == CUDAActiveCaptureConditionalKind::IfOnly))
            return fail(
                "CUDA active-capture conditional branch kernel was appended out of lifecycle order");
        if (!semantic_name || semantic_name[0] == '\0' || !branch_graphs_[index] ||
            (grid != CUDACapturedKernelGrid::Ordinary && grid != CUDACapturedKernelGrid::Cooperative) ||
            !params.func || params.gridDim.x == 0 || params.gridDim.y == 0 ||
            params.gridDim.z == 0 || params.blockDim.x == 0 ||
            params.blockDim.y == 0 || params.blockDim.z == 0 ||
            (params.kernelParams && params.extra))
        {
            return fail(
                "CUDA active-capture conditional branch has invalid semantic identity or launch parameters");
        }

        cudaGraphNode_t node = nullptr;
        const cudaGraphNode_t dependency = branch_tails_[index];
        const cudaError_t status = cudaGraphAddKernelNode(
            &node,
            branch_graphs_[index],
            dependency ? &dependency : nullptr,
            dependency ? 1 : 0,
            &params);
        if (status != cudaSuccess)
        {
            return fail(
                std::string("cudaGraphAddKernelNode(active branch '") +
                semantic_name + "'): " + cudaGetErrorString(status));
        }
        if (grid == CUDACapturedKernelGrid::Cooperative)
        {
            cudaKernelNodeAttrValue attribute{};
            attribute.cooperative = 1;
            const auto result = cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeCooperative, &attribute);
            if (result != cudaSuccess)
                return fail("cudaGraphKernelNodeSetAttribute(cooperative conditional kernel)", result);
        }
        branch_tails_[index] = node;
        ++branch_node_counts_[index];
        return true;
    }

    /** @copydoc CUDAActiveCaptureConditional::appendMappedHostCopy */
    bool CUDAActiveCaptureConditional::appendMappedHostCopy(
        CUDAActiveCaptureConditionalBranch branch, const DeviceToMappedHostCopy &copy)
    {
        const auto index = branchIndex(branch);
        if (state_ != State::BuildingBranches || index >= branch_graphs_.size() ||
            !branch_graphs_[index] || branch != CUDAActiveCaptureConditionalBranch::IfNonZero)
            return fail("CUDA mapped host copy requires an active positive conditional body");

        int ordinal = -1;
        // The active capture already authenticates its exact stream and parent.
        // CUDA forbids stream-device queries during capture.
        const auto device_status = cudaGetDevice(&ordinal);
        if (device_status != cudaSuccess)
            return fail("cudaGetDevice(active mapped host copy)", device_status);
        if (copy.device() != DeviceId::cuda(ordinal))
            return fail("CUDA mapped host copy belongs to a different device");

        const auto dependency = branch_tails_[index];
        auto& tail = branch_tails_[index];
        const auto status = cudaGraphAddMemcpyNode1D(&tail, branch_graphs_[index],
            dependency ? &dependency : nullptr, dependency ? 1u : 0u,
            copy.destination(), copy.source(), copy.bytes(), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess)
            return fail("cudaGraphAddMemcpyNode1D(active mapped host copy)", status);
        ++branch_node_counts_[index];
        return true;
    }

    bool CUDAActiveCaptureConditional::commit()
    {
        if (state_ != State::BuildingBranches || !conditional_node_)
            return fail(
                "CUDA active-capture conditional was committed out of lifecycle order");
        if (branch_node_counts_[0] == 0 ||
            (kind_ == CUDAActiveCaptureConditionalKind::IfElse &&
             branch_node_counts_[1] == 0))
            return fail(
                "CUDA active-capture conditional requires every declared body to be non-empty");

        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        unsigned long long current_capture_id = 0;
        cudaGraph_t current_graph = nullptr;
        cudaError_t status = cudaStreamGetCaptureInfo(
            stream_,
            &capture_status,
            &current_capture_id,
            &current_graph,
            /*dependencies_out=*/nullptr,
            /*edgeData_out=*/nullptr,
            /*numDependencies_out=*/nullptr);
        if (status != cudaSuccess)
            return fail("cudaStreamGetCaptureInfo(commit conditional)", status);
        if (capture_status != cudaStreamCaptureStatusActive ||
            current_capture_id != capture_id_ || current_graph != parent_graph_)
        {
            return fail(
                "CUDA active-capture conditional lost its parent capture identity before commit");
        }

        std::array<cudaGraphNode_t, 2> new_tails{
            conditional_node_,
            concurrent_root_node_,
        };
        const std::size_t new_tail_count =
            concurrent_root_node_ ? 2 : 1;
        status = cudaStreamUpdateCaptureDependencies(
            stream_,
            new_tails.data(),
            /*dependencyData=*/nullptr,
            new_tail_count,
            cudaStreamSetCaptureDependencies);
        if (status != cudaSuccess)
        {
            return fail(
                "cudaStreamUpdateCaptureDependencies(commit conditional)",
                status);
        }
        state_ = State::Committed;
        return true;
    }

    bool CUDAActiveCaptureConditional::fail(
        const char *operation,
        cudaError_t status)
    {
        return fail(
            std::string(operation ? operation : "unknown CUDA operation") +
            ": " + cudaGetErrorString(status));
    }

    bool CUDAActiveCaptureConditional::fail(const std::string &message)
    {
        if (error_.empty())
        {
            error_ = message;
            LOG_ERROR("[CUDAActiveCaptureConditional] " << error_);
        }
        state_ = State::Failed;
        return false;
    }
#endif

    namespace
    {
        /**
         * @brief Return a stable diagnostic name for one CUDA graph node type.
         *
         * CUDA's instantiation log frequently reports only `invalid argument`.
         * Keeping the native enum and a readable name together makes a fragment
         * contract failure actionable without relying on driver-specific text.
         */
        const char *cudaGraphNodeTypeName(cudaGraphNodeType type) noexcept
        {
            switch (type)
            {
            case cudaGraphNodeTypeKernel:
                return "kernel";
            case cudaGraphNodeTypeMemcpy:
                return "memcpy";
            case cudaGraphNodeTypeMemset:
                return "memset";
            case cudaGraphNodeTypeHost:
                return "host";
            case cudaGraphNodeTypeGraph:
                return "child_graph";
            case cudaGraphNodeTypeEmpty:
                return "empty";
            case cudaGraphNodeTypeWaitEvent:
                return "event_wait";
            case cudaGraphNodeTypeEventRecord:
                return "event_record";
            case cudaGraphNodeTypeExtSemaphoreSignal:
                return "external_semaphore_signal";
            case cudaGraphNodeTypeExtSemaphoreWait:
                return "external_semaphore_wait";
            case cudaGraphNodeTypeMemAlloc:
                return "memory_allocation";
            case cudaGraphNodeTypeMemFree:
                return "memory_free";
            case cudaGraphNodeTypeConditional:
                return "conditional";
            case cudaGraphNodeTypeCount:
                return "invalid";
            }
            return "unknown";
        }

        /**
         * @brief Recursively authenticate one captured CUDA conditional fragment.
         *
         * CUDA WHILE/IF/SWITCH bodies admit only kernels, memcpy, memset, empty,
         * and child-graph nodes in the reusable fragments composed here. Child
         * graphs are traversed recursively so a forbidden event or nested
         * conditional cannot pass the parent contract and fail later with an
         * opaque instantiation error.
         *
         * This validation runs only while publishing a new executable. Its small
         * host vectors cannot enter captured replay or the inference hot path.
         *
         * @param graph Graph (or nested child graph) being authenticated.
         * @param fragment Semantic producer role supplied by the composition API.
         * @param fragment_index Position in producer-to-consumer transaction order.
         * @param graph_path Recursive child path used in fatal diagnostics.
         * @return true only when every recursively reachable node is legal.
         */
        bool validateCudaConditionalBodyFragmentGraph(
            cudaGraph_t graph,
            const char *fragment,
            size_t fragment_index,
            const std::string &graph_path)
        {
            size_t node_count = 0;
            cudaError_t error = cudaGraphGetNodes(graph, nullptr, &node_count);
            if (error != cudaSuccess)
            {
                LOG_ERROR("[CUDAGraphCapture] Cannot enumerate conditional-body fragment"
                          << " fragment=" << fragment
                          << " index=" << fragment_index
                          << " path=" << graph_path
                          << " error=" << cudaGetErrorString(error));
                return false;
            }
            if (node_count == 0)
            {
                LOG_ERROR("[CUDAGraphCapture] Conditional-body fragment contains an empty graph"
                          << " fragment=" << fragment
                          << " index=" << fragment_index
                          << " path=" << graph_path);
                return false;
            }

            std::vector<cudaGraphNode_t> nodes(node_count);
            error = cudaGraphGetNodes(graph, nodes.data(), &node_count);
            if (error != cudaSuccess)
            {
                LOG_ERROR("[CUDAGraphCapture] Cannot read conditional-body fragment nodes"
                          << " fragment=" << fragment
                          << " index=" << fragment_index
                          << " path=" << graph_path
                          << " error=" << cudaGetErrorString(error));
                return false;
            }
            nodes.resize(node_count);

            for (size_t node_index = 0; node_index < nodes.size(); ++node_index)
            {
                cudaGraphNodeType type = cudaGraphNodeTypeCount;
                error = cudaGraphNodeGetType(nodes[node_index], &type);
                if (error != cudaSuccess)
                {
                    LOG_ERROR("[CUDAGraphCapture] Cannot classify conditional-body fragment node"
                              << " fragment=" << fragment
                              << " index=" << fragment_index
                              << " path=" << graph_path
                              << " node=" << node_index
                              << " error=" << cudaGetErrorString(error));
                    return false;
                }

                switch (type)
                {
                case cudaGraphNodeTypeKernel:
                case cudaGraphNodeTypeMemcpy:
                case cudaGraphNodeTypeMemset:
                case cudaGraphNodeTypeEmpty:
                    break;
                case cudaGraphNodeTypeGraph:
                {
                    cudaGraph_t child_graph = nullptr;
                    error = cudaGraphChildGraphNodeGetGraph(
                        nodes[node_index], &child_graph);
                    if (error != cudaSuccess || !child_graph)
                    {
                        LOG_ERROR("[CUDAGraphCapture] Cannot inspect nested conditional-body child graph"
                                  << " fragment=" << fragment
                                  << " index=" << fragment_index
                                  << " path=" << graph_path
                                  << " node=" << node_index
                                  << " error=" << cudaGetErrorString(error));
                        return false;
                    }
                    const std::string child_path =
                        graph_path + "/child[" +
                        std::to_string(node_index) + "]";
                    if (!validateCudaConditionalBodyFragmentGraph(
                            child_graph,
                            fragment,
                            fragment_index,
                            child_path))
                    {
                        return false;
                    }
                    break;
                }
                case cudaGraphNodeTypeConditional:
                    LOG_ERROR("[CUDAGraphCapture] Conditional-body fragment cannot be cloned as a child because it already contains a conditional node"
                              << " fragment=" << fragment
                              << " index=" << fragment_index
                              << " path=" << graph_path
                              << " node=" << node_index);
                    return false;
                default:
                    LOG_ERROR("[CUDAGraphCapture] Conditional-body fragment contains a forbidden node"
                              << " fragment=" << fragment
                              << " index=" << fragment_index
                              << " path=" << graph_path
                              << " node=" << node_index
                              << " node_type=" << cudaGraphNodeTypeName(type)
                              << " node_type_value=" << static_cast<int>(type));
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Render a CUDA driver result without losing its symbolic name.
         *
         * Graphs captured through libraries such as NCCL may contain driver
         * kernel handles that the CUDA runtime graph-query API cannot decode.
         * Inventory therefore uses the driver graph API uniformly and reports
         * both the stable driver enum and the optional explanatory string.
         */
        std::string cudaDriverErrorString(CUresult status)
        {
            const char *name = nullptr;
            const char *description = nullptr;
            (void)llaminar2::CUDADriverApi::instance().getErrorName(status, &name);
            (void)llaminar2::CUDADriverApi::instance().getErrorString(status, &description);
            return std::string(name ? name : "CUDA_ERROR_UNKNOWN") +
                   " (" + (description ? description : "no description") + ")";
        }

        /**
         * @brief Recursively append every CUDA kernel node in one captured graph.
         *
         * CUDA represents a captured stage hierarchy with child-graph nodes. A
         * shallow walk would therefore undercount the production workload and
         * hide precisely the small launches needed for fusion analysis. This
         * routine follows every child and registered conditional body without
         * instantiating, replaying, synchronizing, or reading device memory.
         * Unlike the compute budget, inventory includes all alternative branches
         * and describes a WHILE body once regardless of iteration count.
         *
         * @param graph Current graph in the recursive traversal.
         * @param graph_path Stable diagnostic path rooted at `root`.
         * @param nesting_depth Number of child-graph edges already traversed.
         * @param kernel_nodes Destination inventory.
         * @param error Receives a precise native-API failure.
         * @param selected_nodes Optional fragment-local roots/nodes; nested child
         *        graphs are still traversed recursively. Null inspects the whole graph.
         * @return true only when every reachable node was inspected.
         */
        bool inspectCudaKernelNodesRecursive(
            CUgraph graph,
            const std::string &graph_path,
            size_t nesting_depth,
            std::vector<GPUGraphKernelNodeInfo> &kernel_nodes,
            std::string &error,
            const std::vector<cudaGraphNode_t> *selected_nodes = nullptr)
        {
            size_t node_count = 0;
            CUresult status = selected_nodes ? CUDA_SUCCESS :
                llaminar2::CUDADriverApi::instance().graphGetNodes(graph, nullptr, &node_count);
            if (status != CUDA_SUCCESS)
            {
                error = "cuGraphGetNodes(count) failed at " + graph_path +
                        ": " + cudaDriverErrorString(status);
                return false;
            }

            std::vector<CUgraphNode> nodes(node_count);
            if (selected_nodes)
                for (const auto node : *selected_nodes)
                    nodes.push_back(reinterpret_cast<CUgraphNode>(node));
            if (node_count > 0)
            {
                status = llaminar2::CUDADriverApi::instance().graphGetNodes(graph, nodes.data(), &node_count);
                if (status != CUDA_SUCCESS)
                {
                    error = "cuGraphGetNodes(nodes) failed at " + graph_path +
                            ": " + cudaDriverErrorString(status);
                    return false;
                }
                nodes.resize(node_count);
            }

            for (size_t node_index = 0; node_index < nodes.size(); ++node_index)
            {
                const std::string node_path =
                    graph_path + "/node[" + std::to_string(node_index) + "]";
                CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
                status = llaminar2::CUDADriverApi::instance().graphNodeGetType(nodes[node_index], &type);
                if (status != CUDA_SUCCESS)
                {
                    error = "cuGraphNodeGetType failed at " + node_path +
                            ": " + cudaDriverErrorString(status);
                    return false;
                }

                if (type == CU_GRAPH_NODE_TYPE_KERNEL)
                {
                    CUDA_KERNEL_NODE_PARAMS params{};
                    status = llaminar2::CUDADriverApi::instance().graphKernelNodeGetParams(
                        nodes[node_index], &params);
                    if (status != CUDA_SUCCESS)
                    {
                        error = "cuGraphKernelNodeGetParams failed at " +
                                node_path + ": " +
                                cudaDriverErrorString(status);
                        return false;
                    }

                    const char *driver_name = nullptr;
                    CUresult name_status = CUDA_ERROR_INVALID_HANDLE;
                    uintptr_t function_identity = 0;
                    CUfunction function = nullptr;
                    if (params.func != nullptr)
                    {
                        function = params.func;
                        function_identity =
                            reinterpret_cast<uintptr_t>(params.func);
                        name_status = llaminar2::CUDADriverApi::instance().funcGetName(&driver_name, params.func);
                    }
#if CUDA_VERSION >= 12000
                    else if (params.kern != nullptr)
                    {
                        function_identity =
                            reinterpret_cast<uintptr_t>(params.kern);
                        name_status = llaminar2::CUDADriverApi::instance().kernelGetName(&driver_name, params.kern);
                        status = llaminar2::CUDADriverApi::instance().kernelGetFunction(&function, params.kern);
                        if (status != CUDA_SUCCESS || function == nullptr)
                        {
                            error = "cuKernelGetFunction failed at " +
                                    node_path + ": " +
                                    cudaDriverErrorString(status);
                            return false;
                        }
                    }
#endif
                    else
                    {
                        error = "CUDA kernel node has neither CUfunction nor "
                                "CUkernel identity at " + node_path;
                        return false;
                    }
                    const bool name_resolved =
                        name_status == CUDA_SUCCESS && driver_name != nullptr &&
                        driver_name[0] != '\0';

                    auto requireFunctionAttribute =
                        [&](CUfunction_attribute attribute,
                            const char *attribute_name,
                            int &value) -> bool
                    {
                        status = llaminar2::CUDADriverApi::instance().funcGetAttribute(
                            &value,
                            attribute,
                            function);
                        if (status == CUDA_SUCCESS)
                            return true;
                        error = std::string("cuFuncGetAttribute(") +
                                attribute_name + ") failed at " + node_path +
                                ": " + cudaDriverErrorString(status);
                        return false;
                    };

                    int registers_per_thread = 0;
                    int static_shared_memory_bytes = 0;
                    int local_memory_bytes_per_thread = 0;
                    int max_threads_per_block = 0;
                    if (!requireFunctionAttribute(
                            CU_FUNC_ATTRIBUTE_NUM_REGS,
                            "NUM_REGS",
                            registers_per_thread) ||
                        !requireFunctionAttribute(
                            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                            "SHARED_SIZE_BYTES",
                            static_shared_memory_bytes) ||
                        !requireFunctionAttribute(
                            CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                            "LOCAL_SIZE_BYTES",
                            local_memory_bytes_per_thread) ||
                        !requireFunctionAttribute(
                            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                            "MAX_THREADS_PER_BLOCK",
                            max_threads_per_block))
                    {
                        return false;
                    }

                    // Zero is a genuine compiler result for an empty kernel.
                    // A negative result is malformed, not an unknown value to
                    // turn into a valid zero-register observation.
                    if (registers_per_thread < 0)
                    {
                        error = "CUDA kernel node has a negative register count at " + node_path;
                        return false;
                    }

                    const uint64_t captured_block_threads =
                        static_cast<uint64_t>(params.blockDimX) *
                        static_cast<uint64_t>(params.blockDimY) *
                        static_cast<uint64_t>(params.blockDimZ);
                    if (captured_block_threads == 0 ||
                        captured_block_threads >
                            static_cast<uint64_t>(
                                std::numeric_limits<int>::max()))
                    {
                        error = "CUDA kernel node has invalid flattened block "
                                "size at " +
                                node_path;
                        return false;
                    }
                    int max_active_blocks_per_sm = 0;
                    status = llaminar2::CUDADriverApi::instance().occupancyMaxActiveBlocksPerMultiprocessor(
                        &max_active_blocks_per_sm,
                        function,
                        static_cast<int>(captured_block_threads),
                        params.sharedMemBytes);
                    if (status != CUDA_SUCCESS ||
                        max_active_blocks_per_sm <= 0)
                    {
                        error = "cuOccupancyMaxActiveBlocksPerMultiprocessor "
                                "failed at " +
                                node_path + ": " +
                                cudaDriverErrorString(status);
                        return false;
                    }
                    kernel_nodes.push_back(GPUGraphKernelNodeInfo{
                        .name = name_resolved ? driver_name : "unresolved_kernel",
                        .graph_path = node_path,
                        .function_identity = function_identity,
                        .grid_x = params.gridDimX,
                        .grid_y = params.gridDimY,
                        .grid_z = params.gridDimZ,
                        .block_x = params.blockDimX,
                        .block_y = params.blockDimY,
                        .block_z = params.blockDimZ,
                        .dynamic_shared_memory_bytes = params.sharedMemBytes,
                        .static_shared_memory_bytes = static_cast<size_t>(
                            std::max(0, static_shared_memory_bytes)),
                        .local_memory_bytes_per_thread = static_cast<size_t>(
                            std::max(0, local_memory_bytes_per_thread)),
                        .registers_per_thread = static_cast<uint32_t>(
                            registers_per_thread),
                        .max_threads_per_block = static_cast<uint32_t>(
                            std::max(0, max_threads_per_block)),
                        .max_active_blocks_per_sm = static_cast<uint32_t>(
                            max_active_blocks_per_sm),
                        .nesting_depth = nesting_depth,
                        .name_resolved = name_resolved,
                    });
                    continue;
                }

#if CUDART_VERSION >= 12030
                if (type == CU_GRAPH_NODE_TYPE_CONDITIONAL)
                {
                    // CUDA exposes body handles only at node creation. Reuse the
                    // owner's budget registry, including for non-cloneable parents.
                    std::vector<cudaGraph_t> bodies;
                    const auto node = reinterpret_cast<cudaGraphNode_t>(nodes[node_index]);
                    if (CUDAComputeNodeBudgetAPI::conditionalGraphs(node, bodies) != cudaSuccess || bodies.empty())
                    {
                        error = "missing CUDA conditional body inventory at " + node_path;
                        return false;
                    }
                    for (size_t i = 0; i < bodies.size(); ++i)
                    {
                        const auto path = node_path + "/body[" + std::to_string(i) + "]";
                        if (!bodies[i])
                        {
                            error = "null CUDA conditional body at " + path;
                            return false;
                        }
                        if (!inspectCudaKernelNodesRecursive(reinterpret_cast<CUgraph>(bodies[i]),
                                path, nesting_depth + 1, kernel_nodes, error))
                            return false;
                    }
                    continue;
                }
#endif
                if (type == CU_GRAPH_NODE_TYPE_GRAPH)
                {
                    CUgraph child_graph = nullptr;
                    status = llaminar2::CUDADriverApi::instance().graphChildGraphNodeGetGraph(
                        nodes[node_index], &child_graph);
                    if (status != CUDA_SUCCESS || child_graph == nullptr)
                    {
                        error = "cuGraphChildGraphNodeGetGraph failed at " +
                                node_path + ": " +
                                cudaDriverErrorString(status);
                        return false;
                    }
                    if (!inspectCudaKernelNodesRecursive(
                            child_graph,
                            node_path + "/child",
                            nesting_depth + 1,
                            kernel_nodes,
                            error))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

    }

#if CUDART_VERSION >= 12030
    /**
     * @brief Publish the continuation value for one CUDA conditional loop.
     *
     * This deliberately tiny control kernel runs once after a complete MTP
     * transaction graph.  One thread is cheaper than a reduction for the
     * production single-request lane, while the bounded request-row scan also
     * handles request batching without atomics or temporary storage.
     */
    __global__ void updateDeviceControlledLoopCondition(
        cudaGraphConditionalHandle handle,
        const int *control_rows,
        int control_stride,
        int request_count,
        int healthy_index,
        int complete_index)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;

        unsigned int continue_loop = 0;
        for (int request = 0; request < request_count; ++request)
        {
            const int *row =
                control_rows + static_cast<size_t>(request) * control_stride;
            if (row[healthy_index] == 0)
            {
                continue_loop = 0;
                break;
            }
            continue_loop |= row[complete_index] == 0 ? 1u : 0u;
        }
        cudaGraphSetConditional(handle, continue_loop);
    }

    /**
     * @brief Publish one fragment-local IF condition from persistent device state.
     *
     * The compile-time polarity preserves the original non-zero predicate's
     * instructions. Zero selects an ordinary prefill entry directly from the
     * controller's pending-row word; it needs neither an inverted device flag
     * nor a host shadow. For non-zero predicates, fatal sentinels remain true
     * so the owning fragment can publish its precise terminal diagnostic.
     * @tparam NonZero Whether a non-zero word admits the complete fragment.
     */
    template <bool NonZero>
    __global__ void updateDeviceControlledFragmentCondition(
        cudaGraphConditionalHandle handle,
        const uint32_t *condition_word)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;
        cudaGraphSetConditional(
            handle,
            condition_word && ((*condition_word != 0u) == NonZero) ? 1u : 0u);
    }

    /** @brief Select the branch of a SWITCH by a device word; a value without a branch runs none. */
    __global__ void updateDeviceControlledCase(
        cudaGraphConditionalHandle handle,
        const uint32_t *condition_word)
    {
        cudaGraphSetConditional(handle, *condition_word);
    }

    /**
     * @brief Select the only admitted branch of a native SWITCH from its device-owned one-hot words.
     * @details No branch executes when every word is zero. Two admitted branches are a corrupt controller, and
     * running either would commit state the other also claims.
     */
    __global__ void updateDeviceControlledExclusiveBranch(
        cudaGraphConditionalHandle handle, const uint32_t *condition_words, unsigned branches)
    {
        unsigned selected = branches, admitted = 0;
        for (unsigned branch = 0; branch < branches; ++branch)
            if (condition_words[branch]) { selected = branch; ++admitted; }
        if (admitted > 1) asm volatile("trap;");
        cudaGraphSetConditional(handle, selected);
    }

    /**
     * @brief Publish whether a validated transaction selector reaches one threshold.
     *
     * The full definition follows the common fragment appender. Declaring the
     * exact kernel signature here lets the appender reject selector predicates;
     * the selector-aware composer groups adjacent fragments behind one launch.
     */
    __global__ void updateDeviceControlledSelectorThresholdCondition(
        cudaGraphConditionalHandle handle,
        int *control_rows,
        int control_stride,
        int request_count,
        int healthy_index,
        int complete_index,
        int selector_index,
        int error_index,
        int minimum_selector,
        int maximum_selector,
        int invalid_selector_error,
        int fragment_threshold,
        const uint32_t *optional_gate_word);

    namespace
    {
        /**
         * @brief Validate unconditional arrivals without consulting stale device state.
         * @param owner Destination's immutable device/context identity.
         * @param fragments Ordered participant-local command producers/receivers.
         * @return True when every entry is a legal nonempty captured device graph.
         *
         * Arrival uses the same structural restrictions as a loop body, so this
         * phase cannot smuggle host callbacks or host/device copies into replay.
         */
        bool validateLoopEntry(const CUDAGraphCapture &owner,
            std::span<const DeviceControlledLoopEntryFragment> fragments)
        {
            for (size_t index = 0; index < fragments.size(); ++index)
            {
                const auto &fragment = fragments[index];
                const auto *source = dynamic_cast<const CUDAGraphCapture *>(fragment.capture);
                if (!fragment.valid() || !source || source == &owner ||
                    source->deviceOrdinal() != owner.deviceOrdinal() ||
                    !source->graph() || source->nodeCount() == 0)
                {
                    LOG_ERROR("[CUDAGraphCapture] Invalid unconditional loop entry"
                              << " index=" << index
                              << " name=" << (fragment.name ? fragment.name : "<unnamed>"));
                    return false;
                }
                if (!validateCudaConditionalBodyFragmentGraph(
                        source->graph(), fragment.name, index, "entry"))
                    return false;
            }
            return true;
        }

        /**
         * @brief Authenticate once-only initialization before replacing native graph ownership.
         * @param owner Destination's immutable device/context identity.
         * @param fragments Borrowed producers preceding the first WHILE admission.
         * @return True only when every child is a nonempty compatible recorded graph.
         *
         * Use the same node restrictions as the repeated transaction: setup may
         * not hide host callbacks, transfers or an external event dependency.
         * Empty initialization is the existing MTP continuation program.
         */
        bool validateLoopInitialization(
            const CUDAGraphCapture &owner,
            std::span<const DeviceControlledLoopFragment> fragments)
        {
            for (size_t index = 0; index < fragments.size(); ++index)
            {
                const auto &fragment = fragments[index];
                const auto *source = dynamic_cast<const CUDAGraphCapture *>(fragment.capture);
                if (!fragment.valid() ||
                    isSelectorThresholdConditional(fragment.execution) ||
                    !source || source == &owner ||
                    source->deviceOrdinal() != owner.deviceOrdinal() ||
                    !source->graph() || source->nodeCount() == 0)
                {
                    LOG_ERROR("[CUDAGraphCapture] Invalid once-only loop initialization"
                              << " index=" << index
                              << " name=" << (fragment.name ? fragment.name : "<unnamed>"));
                    return false;
                }
                if (!validateCudaConditionalBodyFragmentGraph(
                        source->graph(), fragment.name, index, "initialization"))
                    return false;
            }
            return true;
        }

        /**
         * @brief Result of lowering one typed transaction fragment.
         *
         * CUDA reports failures through an error code, while a malformed
         * conditional body can also be discovered after a successful node
         * insertion. Carrying the operation name keeps the parent builder's
         * fatal diagnostic precise without duplicating the lowering policy.
         */
        struct DeviceControlledFragmentAppendResult
        {
            cudaGraphNode_t tail = nullptr;
            cudaError_t error = cudaSuccess;
            const char *operation = nullptr;

            /** @return true when @ref tail identifies the complete fragment. */
            [[nodiscard]] bool succeeded() const noexcept
            {
                return error == cudaSuccess && operation == nullptr && tail;
            }
        };

        /**
         * @brief Append arrivals before any controller predicate in the native parent.
         * @param graph Native parent under construction.
         * @param dependency Optional completed local-initialization node.
         * @param fragments Already validated unconditional recordings in producer order.
         * @return Final dependency, unchanged when entry is empty.
         *
         * A normal child node preserves the complete collective DAG without
         * wrapping a conditional graph in another graph (CUDA forbids that).
         * Empty entry adds no nodes. Callers check error, not succeeded(), since
         * its null dependency deliberately denotes the original root predicate.
         */
        DeviceControlledFragmentAppendResult appendLoopEntry(CUDAGraphCapture &owner, cudaGraph_t graph, cudaGraphNode_t dependency,
            std::span<const DeviceControlledLoopEntryFragment> fragments)
        {
            DeviceControlledFragmentAppendResult result{.tail = dependency};
            for (const auto &fragment : fragments)
            {
                const auto *source = static_cast<const CUDAGraphCapture *>(fragment.capture);
                const cudaGraphNode_t dependency = result.tail;
                result.error = owner.importKernelLaunchTemplate(&result.tail, graph,
                    dependency ? &dependency : nullptr, dependency ? 1 : 0, *source);
                if (result.error != cudaSuccess)
                {
                    result.operation = "cudaGraphAddChildGraphNode(unconditional loop entry)";
                    return result;
                }
            }
            return result;
        }

        /**
         * @brief Append one typed fragment to a native conditional transaction.
         *
         * This is the single lowering authority shared by fixed-depth WHILE
         * bodies and dynamic-depth SWITCH branches. An unconditional fragment
         * becomes one ordered child graph. A conditional fragment becomes an
         * exact device-word read followed by a native IF whose body owns the
         * child graph. No host observation, launch split, or alternate replay
         * path is introduced.
         *
         * @param transaction_graph WHILE body or SWITCH branch receiving work.
         * @param dependency Tail of the preceding transaction fragment.
         * @param fragment Typed execution policy and persistent predicate.
         * @param cuda_fragment Validated CUDA capture supplying the child graph.
         * @return Complete tail identity or a precise fatal CUDA operation.
         */
        /**
         * @brief Forward declaration for multi-fragment device-word IF lowering.
         */
        DeviceControlledFragmentAppendResult appendDeviceControlledWordGroup(
            CUDAGraphCapture &owner,
            cudaGraph_t transaction_graph,
            cudaGraphNode_t dependency,
            const DeviceControlledLoopFragment &representative,
            std::span<const CUDAGraphCapture *const> cuda_fragments);

        DeviceControlledFragmentAppendResult appendDeviceControlledFragment(
            CUDAGraphCapture &owner,
            cudaGraph_t transaction_graph,
            cudaGraphNode_t dependency,
            const DeviceControlledLoopFragment &fragment,
            const CUDAGraphCapture &cuda_fragment)
        {
            DeviceControlledFragmentAppendResult result;
            if (fragment.execution ==
                DeviceControlledLoopFragmentExecution::Always)
            {
                result.error = owner.importKernelLaunchTemplate(
                    &result.tail,
                    transaction_graph,
                    dependency ? &dependency : nullptr,
                    dependency ? 1 : 0,
                    cuda_fragment);
                if (result.error != cudaSuccess)
                    result.operation =
                        "cudaGraphAddChildGraphNode(transaction fragment)";
                return result;
            }

            if (isSelectorThresholdConditional(fragment.execution) ||
                fragment.execution == DeviceControlledLoopFragmentExecution::CaseOfDeviceWord)
            {
                result.error = cudaErrorInvalidValue;
                result.operation =
                    "a fragment selected by threshold or case requires a composer that sees its group";
                return result;
            }

            const CUDAGraphCapture *single_fragment = &cuda_fragment;
            return appendDeviceControlledWordGroup(
                owner,
                transaction_graph,
                dependency,
                fragment,
                std::span<const CUDAGraphCapture *const>(&single_fragment, 1u));
        }

        /**
         * @brief Append alternatives behind one native SWITCH: branch i runs when the device word is i.
         * @param fragments Consecutive fragments of one device word, with cases 0, 1, 2 and so on. Several
         *        fragments of one case run in their order.
         */
        DeviceControlledFragmentAppendResult appendDeviceControlledCases(
            CUDAGraphCapture &owner,
            cudaGraph_t transaction_graph,
            cudaGraphNode_t dependency,
            std::span<const DeviceControlledLoopFragment> fragments,
            std::span<const CUDAGraphCapture *const> cuda_fragments)
        {
            DeviceControlledFragmentAppendResult result;
            const auto step = [&](const char *operation, cudaError_t error) {
                result.error = error;
                result.operation = error == cudaSuccess ? nullptr : operation;
                return error == cudaSuccess;
            };
            int last_case = -1;
            for (const auto &fragment : fragments)
            {
                if (fragment.case_index != last_case && fragment.case_index != last_case + 1)
                    last_case = -1;
                else
                    last_case = fragment.case_index;
                if (last_case < 0)
                {
                    step("SWITCH cases must be 0, 1, 2 and so on", cudaErrorInvalidValue);
                    return result;
                }
            }
            cudaGraphConditionalHandle handle = 0;
            if (!step("cudaGraphConditionalHandleCreate(SWITCH)",
                    cudaGraphConditionalHandleCreate(&handle, transaction_graph, 0, 0)))
                return result;
            const uint32_t *word = fragments.front().condition_word_device;
            void *arguments[] = {&handle, &word};
            cudaKernelNodeParams selector{};
            selector.func = reinterpret_cast<void *>(updateDeviceControlledCase);
            selector.gridDim = selector.blockDim = dim3(1, 1, 1);
            selector.kernelParams = arguments;
            cudaGraphNode_t selected = nullptr;
            if (!step("cudaGraphAddKernelNode(SWITCH selector)",
                    cudaGraphAddKernelNode(&selected, transaction_graph, dependency ? &dependency : nullptr, dependency ? 1 : 0, &selector)))
                return result;
            cudaGraphNodeParams branches{};
            branches.type = cudaGraphNodeTypeConditional;
            branches.conditional.handle = handle;
            branches.conditional.type = cudaGraphCondTypeSwitch;
            branches.conditional.size = static_cast<unsigned int>(last_case + 1);
            if (!step("cudaGraphAddNode(SWITCH)",
                    cudaGraphAddNode(&result.tail, transaction_graph, &selected, nullptr, 1, &branches)))
                return result;
            CudaConditionalNodeRegistry::instance().registerNode(transaction_graph, result.tail,
                detail::GPUGraphNodeCategory::ConditionalSwitch, branches.conditional.phGraph_out, branches.conditional.size);
            cudaGraphNode_t body = nullptr; // The last node of the case so far.
            for (std::size_t i = 0; i < fragments.size(); ++i)
            {
                if (i == 0 || fragments[i].case_index != fragments[i - 1].case_index) body = nullptr;
                const cudaGraphNode_t before = body;
                if (!step("SWITCH branch import",
                        owner.importKernelLaunchTemplate(&body, branches.conditional.phGraph_out[fragments[i].case_index],
                            before ? &before : nullptr, before ? 1 : 0, *cuda_fragments[i])))
                    return result;
            }
            return result;
        }

        /**
         * @brief Append one or more consecutive fragments sharing the exact same
         *        device-word predicate behind ONE native CUDA conditional IF node.
         *
         * Collapsing adjacent fragments that share `(execution, condition_word_device)`
         * (for example all neural draft hops guarded by `&header->next_neural_active`)
         * emits ONE predicate kernel and ONE IF node instead of N separate pairs,
         * keeping non-matching overhead under ~2 us/tx while skipping the entire
         * chain in one hardware branch when the device word clears.
         */
        DeviceControlledFragmentAppendResult appendDeviceControlledWordGroup(
            CUDAGraphCapture &owner,
            cudaGraph_t transaction_graph,
            cudaGraphNode_t dependency,
            const DeviceControlledLoopFragment &representative,
            std::span<const CUDAGraphCapture *const> cuda_fragments)
        {
            DeviceControlledFragmentAppendResult result;
            if (!isDeviceWordConditional(representative.execution) ||
                !representative.condition_word_device ||
                cuda_fragments.empty())
            {
                result.error = cudaErrorInvalidValue;
                result.operation =
                    "appendDeviceControlledWordGroup(invalid device-word group)";
                return result;
            }

            cudaGraphConditionalHandle condition = 0;
            result.error = cudaGraphConditionalHandleCreate(
                &condition,
                transaction_graph,
                /*defaultLaunchValue=*/0,
                cudaGraphCondAssignDefault);
            if (result.error != cudaSuccess)
            {
                result.operation =
                    "cudaGraphConditionalHandleCreate(fragment IF)";
                return result;
            }

            cudaGraphConditionalHandle condition_arg = condition;
            const uint32_t *condition_word_arg =
                representative.condition_word_device;
            void *condition_args[] = {
                &condition_arg,
                &condition_word_arg};
            cudaKernelNodeParams condition_params{};
            condition_params.func = representative.execution ==
                    DeviceControlledLoopFragmentExecution::IfDeviceWordZero
                ? reinterpret_cast<void *>(updateDeviceControlledFragmentCondition<false>)
                : reinterpret_cast<void *>(updateDeviceControlledFragmentCondition<true>);
            condition_params.gridDim = dim3(1, 1, 1);
            condition_params.blockDim = dim3(1, 1, 1);
            condition_params.sharedMemBytes = 0;
            condition_params.kernelParams = condition_args;
            condition_params.extra = nullptr;

            cudaGraphNode_t condition_node = nullptr;
            result.error = cudaGraphAddKernelNode(
                &condition_node,
                transaction_graph,
                dependency ? &dependency : nullptr,
                dependency ? 1 : 0,
                &condition_params);
            if (result.error != cudaSuccess)
            {
                result.operation =
                    "cudaGraphAddKernelNode(fragment IF predicate)";
                return result;
            }

            cudaGraphNodeParams if_params{};
            if_params.type = cudaGraphNodeTypeConditional;
            if_params.conditional.handle = condition;
            if_params.conditional.type = cudaGraphCondTypeIf;
            if_params.conditional.size = 1;
            result.error = cudaGraphAddNode(
                &result.tail,
                transaction_graph,
                &condition_node,
                /*dependencyData=*/nullptr,
                /*numDependencies=*/1,
                &if_params);
            if (result.error != cudaSuccess)
            {
                result.operation = "cudaGraphAddNode(fragment IF)";
                return result;
            }
            if (!if_params.conditional.phGraph_out ||
                !if_params.conditional.phGraph_out[0])
            {
                result.error = cudaErrorInvalidValue;
                result.operation = "cudaGraphAddNode(fragment IF body)";
                return result;
            }
            CudaConditionalNodeRegistry::instance().registerNode(
                owner.graph(),
                result.tail,
                detail::GPUGraphNodeCategory::ConditionalIf,
                if_params.conditional.phGraph_out,
                if_params.conditional.size);

            cudaGraph_t group_body = if_params.conditional.phGraph_out[0];
            cudaGraphNode_t group_tail = nullptr;
            for (const CUDAGraphCapture *cuda_fragment : cuda_fragments)
            {
                cudaGraphNode_t child_node = nullptr;
                result.error = owner.importKernelLaunchTemplate(
                    &child_node,
                    group_body,
                    group_tail ? &group_tail : nullptr,
                    group_tail ? 1 : 0,
                    *cuda_fragment);
                if (result.error != cudaSuccess)
                {
                    result.operation =
                        "cudaGraphAddChildGraphNode(fragment IF body)";
                    return result;
                }
                group_tail = child_node;
            }
            return result;
        }

        /**
         * @brief Append mutually exclusive fragments as the branches of one native SWITCH.
         * @param fragments Consecutive ExclusiveDeviceWordBranch fragments with consecutive condition words.
         * @param captures Validated CUDA captures in the same order.
         * @return Tail that later work waits for, whichever branch executed.
         */
        DeviceControlledFragmentAppendResult appendDeviceControlledExclusiveGroup(
            CUDAGraphCapture &owner,
            cudaGraph_t transaction_graph,
            cudaGraphNode_t dependency,
            std::span<const DeviceControlledLoopFragment> fragments,
            std::span<const CUDAGraphCapture *const> captures)
        {
            DeviceControlledFragmentAppendResult result{.error = cudaErrorInvalidValue,
                .operation = "appendDeviceControlledExclusiveGroup(invalid branches)"};
            if (fragments.empty() || fragments.size() != captures.size()) return result;
            const auto *words = fragments.front().condition_word_device;
            for (std::size_t i = 0; i < fragments.size(); ++i)
                if (fragments[i].condition_word_device != words + i) return result;
            const auto check = [&](cudaError_t error, const char *operation) {
                result.error = error;
                result.operation = error == cudaSuccess ? nullptr : operation;
                return error == cudaSuccess;
            };
            cudaGraphConditionalHandle condition = 0;
            auto branches = static_cast<unsigned>(fragments.size());
            if (!check(cudaGraphConditionalHandleCreate(&condition, transaction_graph, branches, cudaGraphCondAssignDefault),
                    "cudaGraphConditionalHandleCreate(SWITCH)"))
                return result;
            void *arguments[]{&condition, &words, &branches};
            cudaKernelNodeParams selector{};
            selector.func = reinterpret_cast<void *>(updateDeviceControlledExclusiveBranch);
            selector.gridDim = selector.blockDim = dim3(1, 1, 1);
            selector.kernelParams = arguments;
            cudaGraphNode_t selection = nullptr;
            if (!check(cudaGraphAddKernelNode(&selection, transaction_graph, dependency ? &dependency : nullptr,
                    dependency ? 1 : 0, &selector), "cudaGraphAddKernelNode(SWITCH selector)"))
                return result;
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = condition;
            params.conditional.type = cudaGraphCondTypeSwitch;
            params.conditional.size = branches;
            if (!check(cudaGraphAddNode(&result.tail, transaction_graph, &selection, nullptr, 1, &params), "cudaGraphAddNode(SWITCH)"))
                return result;
            if (!params.conditional.phGraph_out)
            {
                check(cudaErrorInvalidValue, "cudaGraphAddNode(SWITCH branches)");
                return result;
            }
            CudaConditionalNodeRegistry::instance().registerNode(owner.graph(), result.tail,
                detail::GPUGraphNodeCategory::ConditionalSwitch, params.conditional.phGraph_out, params.conditional.size);
            for (std::size_t i = 0; i < captures.size(); ++i)
            {
                cudaGraphNode_t child = nullptr;
                if (!check(params.conditional.phGraph_out[i]
                        ? owner.importKernelLaunchTemplate(&child, params.conditional.phGraph_out[i], nullptr, 0, *captures[i])
                        : cudaErrorInvalidValue, "cudaGraphAddChildGraphNode(SWITCH branch)"))
                    return result;
            }
            return result;
        }

        /**
         * @brief Place local once-only work behind its own admission decision.
         * @param graph Parent owning the predicate's native conditional handle.
         * @param entry_predicate First device health/completion check, already in graph.
         * @param predicate Canonical device-owned request rows and field geometry.
         * @param predicate_params Local authority's device-owned predicate kernel.
         * @param fragments Authenticated initialization producers and device-word guards.
         * @return Completed initialization IF, before the unconditional arrival.
         *
         * Terminal or corrupt input executes no sampler or model work. A valid
         * prefill sample may itself make the request terminal. Its subsequent
         * command exchange must still execute; the caller appends that exchange
         * and only then re-evaluates whether model work is permitted.
         */
        DeviceControlledFragmentAppendResult appendGuardedLoopInitialization(
            CUDAGraphCapture &owner,
            cudaGraph_t graph, cudaGraphNode_t entry_predicate,
            const DeviceControlledLoopPredicate &predicate,
            const cudaKernelNodeParams &predicate_params,
            std::span<const DeviceControlledLoopFragment> fragments)
        {
            DeviceControlledFragmentAppendResult result{.tail = entry_predicate};
            if (fragments.empty())
                return result;

            // CUDA requires one native handle per conditional node. Both
            // predicates read the same request authority, but the once-only IF
            // must not alias the WHILE's native scheduling handle. Retarget the
            // entry node before instantiation; the later recheck and loop-tail
            // predicate continue to publish the original WHILE handle.
            cudaGraphConditionalHandle initialization_condition = 0;
            result.error = cudaGraphConditionalHandleCreate(
                &initialization_condition, graph, 0, cudaGraphCondAssignDefault);
            if (result.error != cudaSuccess)
            {
                result.operation = "cudaGraphConditionalHandleCreate(initialization IF)";
                return result;
            }
            const int *control_rows = predicate.control_rows_device;
            int control_stride = predicate.control_stride;
            int request_count = predicate.request_count;
            int healthy_index = predicate.healthy_index;
            int complete_index = predicate.complete_index;
            void *initialization_arguments[] = {
                &initialization_condition, &control_rows, &control_stride,
                &request_count, &healthy_index, &complete_index};
            cudaKernelNodeParams initialization_predicate = predicate_params;
            initialization_predicate.kernelParams = initialization_arguments;
            result.error = cudaGraphKernelNodeSetParams(
                entry_predicate, &initialization_predicate);
            if (result.error != cudaSuccess)
            {
                result.operation = "cudaGraphKernelNodeSetParams(initialization predicate)";
                return result;
            }
            cudaGraphNodeParams initialization_params{};
            initialization_params.type = cudaGraphNodeTypeConditional;
            initialization_params.conditional.handle = initialization_condition;
            initialization_params.conditional.type = cudaGraphCondTypeIf;
            initialization_params.conditional.size = 1;
            cudaGraphNode_t initialization_node = nullptr;
            result.error = cudaGraphAddNode(&initialization_node, graph,
                &entry_predicate, nullptr, 1, &initialization_params);
            if (result.error != cudaSuccess ||
                !initialization_params.conditional.phGraph_out ||
                !initialization_params.conditional.phGraph_out[0])
            {
                if (result.error == cudaSuccess)
                    result.error = cudaErrorInvalidValue;
                result.operation = "cudaGraphAddNode(guarded initialization)";
                return result;
            }
            CudaConditionalNodeRegistry::instance().registerNode(
                owner.graph(),
                initialization_node,
                detail::GPUGraphNodeCategory::ConditionalIf,
                initialization_params.conditional.phGraph_out,
                initialization_params.conditional.size);
            cudaGraphNode_t tail = nullptr;
            for (const auto &fragment : fragments)
            {
                const auto appended = appendDeviceControlledFragment(
                    owner, initialization_params.conditional.phGraph_out[0], tail,
                    fragment, *static_cast<const CUDAGraphCapture *>(fragment.capture));
                if (!appended.succeeded())
                    return appended;
                tail = appended.tail;
            }
            result.tail = initialization_node;
            return result;
        }

        /**
         * @brief Lower the single shared initialization/arrival/admission lifecycle.
         * @param graph Parent owning all native conditional handles.
         * @param predicate Participant-local authority or received command layout.
         * @param predicate_params WHILE condition publisher for that layout.
         * @param program Borrowed local initialization, mandatory arrival and body.
         * @return Final loop-entry predicate, or a precise construction error.
         *
         * Followers with no local initialization read no predicate until the
         * command has arrived. A tail samples first when admitted, but always
         * sends the resulting command, including EOS and terminal replays.
         * Empty arrival has exactly the former single-device node inventory.
         */
        DeviceControlledFragmentAppendResult appendLoopPrelude(CUDAGraphCapture &owner, cudaGraph_t graph,
            const DeviceControlledLoopPredicate &predicate,
            const cudaKernelNodeParams &predicate_params,
            const DeviceControlledLoopProgram &program)
        {
            DeviceControlledFragmentAppendResult result;
            if (!program.initialization.empty())
            {
                result.error = cudaGraphAddKernelNode(&result.tail, graph, nullptr, 0, &predicate_params);
                if (result.error != cudaSuccess)
                {
                    result.operation = "cudaGraphAddKernelNode(local initialization admission)";
                    return result;
                }
                result = appendGuardedLoopInitialization(owner, graph, result.tail, predicate,
                    predicate_params, program.initialization);
                if (!result.succeeded()) return result;
            }
            result = appendLoopEntry(owner, graph, result.tail, program.entry);
            if (result.error != cudaSuccess) return result;
            const cudaGraphNode_t dependency = result.tail;
            result.error = cudaGraphAddKernelNode(&result.tail, graph,
                dependency ? &dependency : nullptr, dependency ? 1 : 0, &predicate_params);
            if (result.error != cudaSuccess)
                result.operation = "cudaGraphAddKernelNode(post-arrival loop predicate)";
            return result;
        }
    }
#endif

#if CUDART_VERSION >= 12030
    namespace
    {
        /**
         * @brief Validate one selector batch and poison every live row on error.
         *
         * Both the transaction-entry validator and every monotonic depth gate
         * use this one arithmetic authority. Revalidation is deliberate: if a
         * prefix fragment illegally mutates the selector, the next gate turns
         * that lifecycle violation into the same stable terminal error instead
         * of silently changing transaction width midway through an iteration.
         *
         * @return The agreed legal selector, or -1 after publishing failure.
         */
        __device__ int validateDeviceControlledSelector(
            int *control_rows,
            int control_stride,
            int request_count,
            int healthy_index,
            int complete_index,
            int selector_index,
            int error_index,
            int minimum_selector,
            int maximum_selector,
            int invalid_selector_error)
        {
            int selected = -1;
            bool invalid = false;
            for (int request = 0; request < request_count; ++request)
            {
                int *row = control_rows +
                    static_cast<size_t>(request) * control_stride;
                if (row[healthy_index] == 0 || row[complete_index] != 0)
                    continue;

                const int candidate = row[selector_index];
                if (candidate < minimum_selector ||
                    candidate > maximum_selector ||
                    (selected >= 0 && selected != candidate))
                {
                    invalid = true;
                    break;
                }
                selected = candidate;
            }

            if (selected < 0)
                invalid = true;
            if (!invalid)
                return selected;

            for (int request = 0; request < request_count; ++request)
            {
                int *row = control_rows +
                    static_cast<size_t>(request) * control_stride;
                if (row[complete_index] == 0)
                {
                    row[healthy_index] = 0;
                    row[complete_index] = 1;
                    row[error_index] = invalid_selector_error;
                }
            }
            return -1;
        }
    }

    /**
     * @brief Admit one complete linear transaction only for a legal selector.
     *
     * Failure marks the controller terminal before CUDA enters the transaction
     * IF body, so neither the unconditional prefix nor the shared tail can run.
     */
    __global__ void updateDeviceControlledSelectorValidityCondition(
        cudaGraphConditionalHandle handle,
        int *control_rows,
        int control_stride,
        int request_count,
        int healthy_index,
        int complete_index,
        int selector_index,
        int error_index,
        int minimum_selector,
        int maximum_selector,
        int invalid_selector_error)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;
        const int selected = validateDeviceControlledSelector(
            control_rows,
            control_stride,
            request_count,
            healthy_index,
            complete_index,
            selector_index,
            error_index,
            minimum_selector,
            maximum_selector,
            invalid_selector_error);
        cudaGraphSetConditional(handle, selected >= 0 ? 1u : 0u);
    }

    /**
     * @brief Publish whether the current legal selector reaches one width gate.
     *
     * Adjacent fragments with the same threshold share this predicate and one
     * native IF body. The selector is revalidated before the group so an
     * accidental prefix mutation fails closed without executing a partial group.
     */
    __global__ void updateDeviceControlledSelectorThresholdCondition(
        cudaGraphConditionalHandle handle,
        int *control_rows,
        int control_stride,
        int request_count,
        int healthy_index,
        int complete_index,
        int selector_index,
        int error_index,
        int minimum_selector,
        int maximum_selector,
        int invalid_selector_error,
        int fragment_threshold,
        const uint32_t *optional_gate_word)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;
        const int selected = validateDeviceControlledSelector(
            control_rows,
            control_stride,
            request_count,
            healthy_index,
            complete_index,
            selector_index,
            error_index,
            minimum_selector,
            maximum_selector,
            invalid_selector_error);
        const bool word_allows =
            !optional_gate_word || (*optional_gate_word != 0u);
        cudaGraphSetConditional(
            handle,
            (word_allows && selected >= fragment_threshold) ? 1u : 0u);
    }
#endif

    // Best-effort error logging for CUDA cleanup paths (destructors, reset(),
    // resource-clear-before-reuse). Failure here typically means the GPU state is
    // already corrupted, but we are tearing down anyway — logging at WARN keeps
    // diagnostics visible without escalating during shutdown/error rollback,
    // where throwing or logging at ERROR could mask the real failure or trigger
    // std::terminate from a destructor on stack unwind.
    //
    // cudaErrorCudartUnloading is silenced because it's expected during process
    // exit when the CUDA runtime tears down before our cleanup code runs.
#define CUDA_WARN_IF_FAIL(call)                                                             \
    do                                                                                      \
    {                                                                                       \
        cudaError_t _err = (call);                                                          \
        if (_err != cudaSuccess)                                                            \
        {                                                                                   \
            if (_err == cudaErrorCudartUnloading)                                           \
            {                                                                               \
                LOG_TRACE("[CUDAGraphCapture] " << #call                                    \
                                                << " skipped: CUDA runtime shutting down"); \
            }                                                                               \
            else                                                                            \
            {                                                                               \
                LOG_WARN("[CUDAGraphCapture] " << #call << " failed: "                      \
                                               << cudaGetErrorString(_err) << " ("          \
                                               << __FILE__ << ":" << __LINE__ << ")");      \
            }                                                                               \
        }                                                                                   \
    } while (0)

    namespace
    {
        // Capture may borrow auxiliary streams, but the cold stage submission and
        // native begin/end belong to the same worker thread. Match by SDK graph
        // identity, not the stream that happened to record this particular node.
        thread_local std::vector<CUDAGraphCapture *> active_cuda_definitions;
    }

    std::vector<CUDAGraphCapture::DeferredLaunchSite> &CUDAGraphCapture::deferredLaunchSites() noexcept
    {
        return timeline_recording_ ? timeline_recording_->deferred_launches : deferred_launches_;
    }

    const std::vector<CUDAGraphCapture::DeferredLaunchSite> &CUDAGraphCapture::deferredLaunchSites() const noexcept
    {
        return timeline_recording_ ? timeline_recording_->deferred_launches : deferred_launches_;
    }

    void CUDAGraphCapture::moveActiveCaptureRegistration(CUDAGraphCapture &source) noexcept
    {
        if (!native_capture_active_)
            return;
        const auto found = std::find(active_cuda_definitions.begin(), active_cuda_definitions.end(), &source);
        if (found == active_cuda_definitions.end())
            std::terminate();
        *found = this;
    }

    /** @copydoc llaminar2::appendCUDADeferredKernelLaunch */
    cudaError_t appendCUDADeferredKernelLaunch(cudaStream_t stream, const cudaKernelNodeParams &control,
        std::size_t control_argument_count, const cudaKernelNodeParams &work, CUDACapturedKernelGrid grid)
    {
        const CUDACapturedKernelWork one{work, grid};
        return appendCUDADeferredKernelChain(stream, control, control_argument_count, {&one, 1u});
    }

    /** @copydoc llaminar2::appendCUDADeferredKernelChain */
    cudaError_t appendCUDADeferredKernelChain(cudaStream_t stream, const cudaKernelNodeParams &control,
        std::size_t control_argument_count, std::span<const CUDACapturedKernelWork> work)
    {
        return appendCUDASharedDeferredKernelChain(stream, {}, 0, &control, control_argument_count, work);
    }

    /** @copydoc llaminar2::appendCUDASharedDeferredKernelChain */
    cudaError_t appendCUDASharedDeferredKernelChain(cudaStream_t stream,
        const std::shared_ptr<const CUDASharedDeferredKernelGroup> &group, std::size_t first_role,
        const cudaKernelNodeParams *control, std::size_t control_argument_count,
        std::span<const CUDACapturedKernelWork> work)
    {
#if CUDART_VERSION < 13000
        (void)stream; (void)group; (void)first_role; (void)control; (void)control_argument_count; (void)work;
        return cudaErrorNotSupported;
#else
        const auto roles = group ? group->roles : work.size();
        if (!stream || work.empty() || first_role >= roles || work.size() > roles - first_role ||
            (!group && first_role) || ((first_role == 0) != (control != nullptr)))
            return cudaErrorInvalidValue;
        if (control)
        {
            if (!control->func || control->extra || !control->kernelParams || control_argument_count < roles)
                return cudaErrorInvalidValue;
            for (std::size_t i = 0; i < roles; ++i)
                if (!control->kernelParams[i] ||
                    *static_cast<const cudaGraphDeviceNode_t *>(control->kernelParams[i]) != 0)
                    return cudaErrorInvalidValue;
        }
        else if (control_argument_count)
            return cudaErrorInvalidValue;
        for (const auto &kernel : work)
            if (!kernel.params.func || (kernel.grid != CUDACapturedKernelGrid::Ordinary &&
                kernel.grid != CUDACapturedKernelGrid::Cooperative))
                return cudaErrorInvalidValue;
        int driver = 0;
        auto err = cudaDriverGetVersion(&driver);
        if (err != cudaSuccess || driver < 13000)
        {
            LOG_ERROR("CUDA device-owned launch sizing requires driver API 13000 or newer; driver API=" << driver);
            return err == cudaSuccess ? cudaErrorNotSupported : err;
        }
        cudaStreamCaptureStatus status{};
        cudaGraph_t destination{};
        const cudaGraphNode_t *incoming{};
        const cudaGraphEdgeData *edges{};
        std::size_t count = 0;
        err = cudaStreamGetCaptureInfo(stream, &status, nullptr, &destination, &incoming, &edges, &count);
        if (err != cudaSuccess || status != cudaStreamCaptureStatusActive || !destination)
            return err == cudaSuccess ? cudaErrorStreamCaptureUnsupported : err;
        for (std::size_t i = 0; edges && i < count; ++i)
            if (edges[i].from_port || edges[i].to_port || edges[i].type ||
                std::any_of(edges[i].reserved, edges[i].reserved + sizeof(edges[i].reserved), [](auto byte) { return byte != 0; }))
                return cudaErrorNotSupported;
        CUDAGraphCapture *owner = nullptr;
        for (auto *active : active_cuda_definitions)
        {
            cudaGraph_t graph{};
            cudaStreamCaptureStatus owner_status{};
            if (cudaStreamGetCaptureInfo(active->stream_, &owner_status, nullptr, &graph, nullptr, nullptr, nullptr) != cudaSuccess)
                return cudaErrorInvalidValue;
            if (owner_status == cudaStreamCaptureStatusActive && graph == destination)
            {
                if (owner)
                    return cudaErrorInvalidValue;
                owner = active;
            }
        }
        if (!owner)
            return cudaErrorStreamCaptureUnsupported;
        auto &sites = owner->deferredLaunchSites();
        auto existing = sites.end();
        if (group)
            existing = std::find_if(sites.begin(), sites.end(), [&](const auto &site) {
                return site.scope == destination && site.group == group;
            });
        if ((!first_role && existing != sites.end()) ||
            (first_role && (existing == sites.end() || existing->path.size() != 1u ||
                            existing->definitions() != first_role || existing->group_stream != stream)))
            return cudaErrorInvalidValue;

        // Keep each contribution on its original edges. Later children contain
        // work only; fresh handles are not attached until the complete DAG is known.
        cudaGraph_t chain{};
        cudaGraphNode_t producer{}, anchor{};
        err = cudaGraphCreate(&chain, 0);
        if (err == cudaSuccess && control) err = cudaGraphAddKernelNode(&producer, chain, nullptr, 0, control);
        for (const auto &role : work)
        {
            if (err != cudaSuccess) break;
            cudaGraphNode_t kernel{};
            err = cudaGraphAddKernelNode(&kernel, chain, producer ? &producer : nullptr, producer ? 1u : 0u, &role.params);
            if (err == cudaSuccess && role.grid == CUDACapturedKernelGrid::Cooperative)
            {
                // Every clone inherits this site's original cooperation.
                cudaKernelNodeAttrValue cooperative{};
                cooperative.cooperative = 1;
                err = cudaGraphKernelNodeSetAttribute(kernel, cudaKernelNodeAttributeCooperative, &cooperative);
            }
            producer = kernel;
        }
        if (err == cudaSuccess) err = cudaGraphAddChildGraphNode(&anchor, destination, incoming, count, chain);
        if (chain && cudaGraphDestroy(chain) != cudaSuccess)
            std::terminate();
        if (err == cudaSuccess)
            err = cudaStreamUpdateCaptureDependencies(stream, &anchor, nullptr, 1, cudaStreamSetCaptureDependencies);
        if (err == cudaSuccess)
        {
            if (existing == sites.end())
                sites.push_back({destination, {anchor}, control_argument_count, work.size(), group, group ? stream : nullptr, {}});
            else
                existing->continuations.push_back({{anchor}, work.size()});
        }
        return err;
#endif
    }

    cudaError_t CUDAGraphCapture::mapDeferredLaunchSite(const DeferredLaunchSite &site,
        cudaGraph_t destination, DeferredLaunchSite &mapped)
    {
        mapped = {destination, {}, site.control_argument_count, site.work_kernel_count,
                  site.group, site.group_stream, {}};
        const auto map_path = [destination](const auto &originals, auto &clones) -> cudaError_t {
            cudaGraph_t scope = destination;
            clones.reserve(originals.size());
            for (auto original : originals)
            {
                cudaGraphNode_t clone{};
                const auto find = cudaGraphNodeFindInClone(&clone, original, scope);
                if (find != cudaSuccess) return find;
                clones.push_back(clone);
                const auto child = cudaGraphChildGraphNodeGetGraph(clone, &scope);
                if (child != cudaSuccess) return child;
            }
            return cudaSuccess;
        };
        auto status = map_path(site.path, mapped.path);
        if (status != cudaSuccess) return status;
        for (const auto &part : site.continuations)
        {
            mapped.continuations.push_back({{}, part.work_kernel_count});
            status = map_path(part.path, mapped.continuations.back().path);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }

    cudaError_t CUDAGraphCapture::importKernelLaunchTemplate(cudaGraphNode_t *node, cudaGraph_t destination,
        const cudaGraphNode_t *dependencies, std::size_t count, const CUDAGraphCapture &source)
    {
        if (source.definition_consumed_ || &source == this ||
            std::any_of(source.deferredLaunchSites().begin(), source.deferredLaunchSites().end(),
                [&](const auto &site) {
                    return site.scope != source.graph() || (site.group && site.definitions() != site.group->roles);
                }))
            return cudaErrorNotSupported;
        const auto status = cudaGraphAddChildGraphNode(node, destination, dependencies, count, source.graph());
        if (status != cudaSuccess || source.deferredLaunchSites().empty())
            return status;
        cudaGraph_t child{};
        const auto query = cudaGraphChildGraphNodeGetGraph(*node, &child);
        if (query != cudaSuccess) return query;
        for (const auto &site : source.deferredLaunchSites())
        {
            DeferredLaunchSite mapped{};
            const auto result = mapDeferredLaunchSite(site, child, mapped);
            if (result != cudaSuccess) return result;
            mapped.scope = destination;
            mapped.path.insert(mapped.path.begin(), *node);
            for (auto &part : mapped.continuations)
                part.path.insert(part.path.begin(), *node);
            deferredLaunchSites().push_back(std::move(mapped));
        }
        return cudaSuccess;
    }

    std::size_t CUDAGraphCapture::liveLaunchReservationBytes() const
    {
        // Quote real mutable native bindings, not the number of selectors
        // or the number of importable children that own those bindings.
        std::size_t bindings = 0u;
        for (const auto &site : deferredLaunchSites()) bindings += site.definitions();
        return quoteCUDALiveLaunchReservationBytes(bindings);
    }

    cudaError_t CUDAGraphCapture::instantiateDeferredLaunches()
    {
#if CUDART_VERSION < 13000
        return cudaErrorNotSupported;
#else
        // Conditional scopes are native to their containing graph, which can
        // neither be cloned nor imported. Ordinary source definitions keep
        // their unbound pairs even when the original also needs an executable.
        std::size_t count = 0;
        auto status = cudaGraphGetNodes(graph_, nullptr, &count);
        if (status != cudaSuccess) return status;
        std::vector<cudaGraphNode_t> roots(count);
        status = cudaGraphGetNodes(graph_, roots.data(), &count);
        if (status != cudaSuccess) return status;
        bool consumes_definition = false;
        for (auto node : roots)
        {
            cudaGraphNodeType kind{};
            status = cudaGraphNodeGetType(node, &kind);
            if (status != cudaSuccess) return status;
            consumes_definition |= kind == cudaGraphNodeTypeConditional;
        }
        if (definition_consumed_)
            return cudaErrorNotSupported;
        cudaGraph_t definition = graph_;
        if (!consumes_definition)
        {
            status = cudaGraphClone(&definition, graph_);
            if (status != cudaSuccess) return status;
        }
        // Transitive import/clone rejection is independent of the driver's
        // checks, which do not reject a raw clone of every enclosing graph.
        definition_consumed_ = consumes_definition;
        std::unordered_set<cudaGraphDeviceNode_t> handles;
        const auto is_completion = [](const cudaGraphEdgeData &edge) {
            return !edge.from_port && !edge.to_port && !edge.type &&
                std::all_of(std::begin(edge.reserved), std::end(edge.reserved), [](auto byte) { return byte == 0; });
        };
        // A common stream/order in the source is not proof after CUDA DAG
        // composition. Require a full-completion path between sibling anchors.
        const auto require_completion = [&](cudaGraphNode_t producer, cudaGraphNode_t consumer) -> cudaError_t {
            std::vector<cudaGraphNode_t> pending{consumer};
            std::unordered_set<cudaGraphNode_t> visited;
            while (!pending.empty())
            {
                const auto current = pending.back();
                pending.pop_back();
                if (current == producer) return cudaSuccess;
                if (!visited.insert(current).second) continue;
                std::size_t n = 0;
                auto err = cudaGraphNodeGetDependencies(current, nullptr, nullptr, &n);
                if (err != cudaSuccess) return err;
                if (!n) continue;
                std::vector<cudaGraphNode_t> parents(n);
                std::vector<cudaGraphEdgeData> edges(n);
                err = cudaGraphNodeGetDependencies(current, parents.data(), edges.data(), &n);
                if (err != cudaSuccess) return err;
                for (std::size_t i = 0; i < n; ++i)
                    if (is_completion(edges[i])) pending.push_back(parents[i]);
            }
            return cudaErrorInvalidValue;
        };
        const auto lower = [&]() -> cudaError_t
        {
            for (const auto &site : deferredLaunchSites())
            {
                DeferredLaunchSite mapped{};
                if (consumes_definition)
                    mapped = site;
                else
                {
                    if (site.scope != graph_) return cudaErrorInvalidValue;
                    const auto find = mapDeferredLaunchSite(site, definition, mapped);
                    if (find != cudaSuccess) return find;
                }
                const auto definitions = mapped.definitions();
                if (mapped.path.empty() || !mapped.work_kernel_count ||
                    (mapped.group && mapped.group->roles != definitions) ||
                    mapped.control_argument_count < definitions) return cudaErrorInvalidValue;
                // Validate the captured control frontier before mutating any
                // work definition. Each continuation is in the same scope as
                // the preceding child and cannot execute before it completes.
                auto prior_anchor = mapped.path.back();
                for (const auto &part : mapped.continuations)
                {
                    if (!part.work_kernel_count || part.path.size() != mapped.path.size() ||
                        !std::equal(mapped.path.begin(), std::prev(mapped.path.end()), part.path.begin()))
                        return cudaErrorInvalidValue;
                    const auto status = require_completion(prior_anchor, part.path.back());
                    if (status != cudaSuccess) return status;
                    prior_anchor = part.path.back();
                }
                cudaGraph_t chain{};
                auto err = cudaGraphChildGraphNodeGetGraph(mapped.path.back(), &chain);
                if (err != cudaSuccess) return err;
                std::size_t nodes = 0;
                err = cudaGraphGetNodes(chain, nullptr, &nodes);
                if (err != cudaSuccess) return err;
                if (nodes != mapped.work_kernel_count + 1u) return cudaErrorInvalidValue;
                cudaGraphNode_t gate{};
                std::size_t one = 1u;
                err = cudaGraphGetRootNodes(chain, &gate, &one);
                if (err != cudaSuccess || one != 1u) return err == cudaSuccess ? cudaErrorInvalidValue : err;
                cudaKernelNodeParams control{};
                err = cudaGraphKernelNodeGetParams(gate, &control);
                if (err != cudaSuccess || !control.kernelParams) return err == cudaSuccess ? cudaErrorInvalidValue : err;
                std::vector<void *> arguments(control.kernelParams, control.kernelParams + mapped.control_argument_count);
                std::vector<cudaGraphDeviceNode_t> ordered(definitions);
                std::size_t i = 0;
                const auto bind_chain = [&](cudaGraphNode_t previous, cudaGraphNode_t first,
                                            std::size_t count) -> cudaError_t {
                    for (std::size_t n = 0; n < count; ++n, ++i)
                    {
                        if (!arguments[i] || *static_cast<const cudaGraphDeviceNode_t *>(arguments[i]) != 0)
                            return cudaErrorNotSupported;
                        cudaGraphNode_t work = first;
                        if (previous)
                        {
                            std::size_t one = 1;
                            cudaGraphEdgeData edge{};
                            const auto next = cudaGraphNodeGetDependentNodes(previous, &work, &edge, &one);
                            if (next != cudaSuccess) return next;
                            if (one != 1 || !is_completion(edge)) return cudaErrorInvalidValue;
                        }
                        cudaKernelNodeAttrValue attr{};
                        attr.deviceUpdatableKernelNode.deviceUpdatable = 1;
                        auto status = cudaGraphKernelNodeSetAttribute(work, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &attr);
                        if (status == cudaSuccess)
                            status = cudaGraphKernelNodeGetAttribute(work, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &attr);
                        if (status != cudaSuccess) return status;
                        ordered[i] = attr.deviceUpdatableKernelNode.devNode;
                        if (!attr.deviceUpdatableKernelNode.deviceUpdatable ||
                            !ordered[i] || !handles.insert(ordered[i]).second) return cudaErrorNotSupported;
                        arguments[i] = &ordered[i];
                        previous = work;
                    }
                    std::size_t exits = 0;
                    const auto status = cudaGraphNodeGetDependentNodes(previous, nullptr, nullptr, &exits);
                    return status == cudaSuccess && exits ? cudaErrorInvalidValue : status;
                };
                err = bind_chain(gate, nullptr, mapped.work_kernel_count);
                if (err != cudaSuccess) return err;
                for (const auto &part : mapped.continuations)
                {
                    err = cudaGraphChildGraphNodeGetGraph(part.path.back(), &chain);
                    if (err != cudaSuccess) return err;
                    err = cudaGraphGetNodes(chain, nullptr, &nodes);
                    if (err != cudaSuccess) return err;
                    if (nodes != part.work_kernel_count) return cudaErrorInvalidValue;
                    cudaGraphNode_t root{};
                    one = 1;
                    err = cudaGraphGetRootNodes(chain, &root, &one);
                    if (err != cudaSuccess) return err;
                    if (one != 1) return cudaErrorInvalidValue;
                    err = bind_chain(nullptr, root, part.work_kernel_count);
                    if (err != cudaSuccess) return err;
                }
                control.kernelParams = arguments.data();
                err = cudaGraphKernelNodeSetParams(gate, &control);
                if (err != cudaSuccess) return err;
            }
            auto err = cudaGraphInstantiateWithFlags(&exec_, definition, cudaGraphInstantiateFlagUseNodePriority);
            if (err == cudaSuccess)
                err = cudaGraphUpload(exec_, stream_);
            if (err != cudaSuccess && exec_)
            {
                if (cudaGraphExecDestroy(exec_) != cudaSuccess) std::terminate();
                exec_ = nullptr;
            }
            return err;
        };
        status = lower();
        if (!consumes_definition && cudaGraphDestroy(definition) != cudaSuccess)
            std::terminate();
        lowered_live_launch_sites_ = status == cudaSuccess ? handles.size() : 0u;
        return status;
#endif
    }

    CUDAGraphCapture::CUDAGraphCapture(
        cudaStream_t stream,
        int device_ordinal)
        : stream_(stream), device_ordinal_(device_ordinal)
    {
        if (!stream_ || device_ordinal_ < 0)
        {
            throw std::invalid_argument(
                "CUDAGraphCapture requires an explicit stream and CUDA ordinal");
        }
        // Direct graph users also prepare native metadata before recording.
        (void)CUDADriverApi::instance();
    }

    CUDAGraphCapture::CUDAGraphCapture(
        cudaStream_t stream, int device_ordinal, NvidiaDeviceContext &owner)
        : CUDAGraphCapture(stream, device_ordinal)
    {
        if (owner.deviceOrdinal() != device_ordinal)
            throw std::invalid_argument("CUDA capture requires its exact worker device owner");
        projection_context_lifetime_ = owner.retainProjectionContextOwner();
        projection_owner_ = &owner;
    }

    void CUDAGraphCapture::releaseNativeCaptureSubmission()
    {
        cudaStreamCaptureStatus status{};
        if (cudaStreamIsCapturing(stream_, &status) != cudaSuccess ||
            status != cudaStreamCaptureStatusNone)
        {
            LOG_ERROR("[CUDAGraphCapture] Cannot prove native capture retired before projection resource release");
            std::terminate();
        }
        const auto found = std::find(active_cuda_definitions.begin(), active_cuda_definitions.end(), this);
        if (found == active_cuda_definitions.end()) std::terminate();
        active_cuda_definitions.erase(found);
        native_capture_active_ = false;
        projection_submission_.reset();
    }

    CUDAGraphCapture::~CUDAGraphCapture() { reset(); }

    CUDAGraphCapture::CUDAGraphCapture(CUDAGraphCapture &&other) noexcept
        : stream_(other.stream_), device_ordinal_(other.device_ordinal_),
          graph_(other.graph_), exec_(other.exec_), node_count_(other.node_count_),
          compute_node_count_(other.compute_node_count_),
          resident_memory_bytes_(other.resident_memory_bytes_),
          ordered_timeline_timing_events_(
              std::move(other.ordered_timeline_timing_events_)),
          ordered_timeline_timing_pending_(
              other.ordered_timeline_timing_pending_)
    {
        projection_owner_ = other.projection_owner_;
        projection_context_lifetime_ = std::move(other.projection_context_lifetime_);
        native_capture_active_ = std::exchange(other.native_capture_active_, false);
        moveActiveCaptureRegistration(other);
        deferred_launches_ = std::move(other.deferred_launches_);
        lowered_live_launch_sites_ = std::exchange(other.lowered_live_launch_sites_, 0u);
        definition_consumed_ = std::exchange(other.definition_consumed_, false);
        if (other.projection_submission_)
        {
            projection_submission_.emplace(std::move(*other.projection_submission_));
            other.projection_submission_.reset();
        }
        other.projection_owner_ = nullptr;
        timeline_recording_ = std::move(other.timeline_recording_);
        recording_role_ = other.recording_role_;
        fragment_state_ = other.fragment_state_;
        fragment_entry_ = other.fragment_entry_;
        fragment_exit_ = other.fragment_exit_;
        fragment_nodes_ = std::move(other.fragment_nodes_);
        other.stream_ = nullptr;
        other.device_ordinal_ = -1;
        definition_scope_=std::move(other.definition_scope_);
        fragment_frontiers_=std::move(other.fragment_frontiers_);
        other.graph_ = nullptr;
        other.exec_ = nullptr;
        other.node_count_ = 0;
        other.compute_node_count_ = 0u;
        other.resident_memory_bytes_ = 0u;
        other.ordered_timeline_timing_pending_ = false;
    }

    CUDAGraphCapture &CUDAGraphCapture::operator=(CUDAGraphCapture &&other) noexcept
    {
        if (this != &other)
        {
            reset();
            stream_ = other.stream_;
            device_ordinal_ = other.device_ordinal_;
            graph_ = other.graph_;
            exec_ = other.exec_;
            node_count_ = other.node_count_;
            compute_node_count_ = other.compute_node_count_;
            resident_memory_bytes_ = other.resident_memory_bytes_;
            ordered_timeline_timing_events_ =
                std::move(other.ordered_timeline_timing_events_);
            ordered_timeline_timing_pending_ =
                other.ordered_timeline_timing_pending_;
            projection_owner_ = other.projection_owner_;
            projection_context_lifetime_ = std::move(other.projection_context_lifetime_);
            native_capture_active_ = std::exchange(other.native_capture_active_, false);
            moveActiveCaptureRegistration(other);
            deferred_launches_ = std::move(other.deferred_launches_);
            lowered_live_launch_sites_ = std::exchange(other.lowered_live_launch_sites_, 0u);
            definition_consumed_ = std::exchange(other.definition_consumed_, false);
            if (other.projection_submission_)
            {
                projection_submission_.emplace(std::move(*other.projection_submission_));
                other.projection_submission_.reset();
            }
            other.projection_owner_ = nullptr;
            timeline_recording_ = std::move(other.timeline_recording_);
            recording_role_ = other.recording_role_;
            fragment_state_ = other.fragment_state_;
            fragment_entry_ = other.fragment_entry_;
            fragment_exit_ = other.fragment_exit_;
            fragment_nodes_ = std::move(other.fragment_nodes_);
            other.stream_ = nullptr;
            other.device_ordinal_ = -1;
            definition_scope_=std::move(other.definition_scope_);
            fragment_frontiers_=std::move(other.fragment_frontiers_);
            other.graph_ = nullptr;
            other.exec_ = nullptr;
            other.node_count_ = 0;
            other.compute_node_count_ = 0u;
            other.resident_memory_bytes_ = 0u;
            other.ordered_timeline_timing_pending_ = false;
        }
        return *this;
    }

    std::size_t CUDAGraphCapture::enforceComputeNodeBudgetOrReset(
        const char *operation,
        std::span<const cudaGraphNode_t> selected_nodes)
    {
        try
        {
            const std::size_t compute_nodes =
                detail::countAndEnforceRecordedGPUGraphComputeNodes<CUDAComputeNodeBudgetAPI>(
                    graph_, "CUDA", operation, selected_nodes);
            compute_node_count_ = compute_nodes;
            return compute_nodes;
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &)
        {
            logRejectedGraphKernels(*this, "RejectedGraphKernel", std::string("backend=CUDA boundary=") + operation,
                [&](std::vector<GPUGraphKernelNodeInfo> &kernels, std::string &error) {
                    // Every branch of a switch is listed; the limit counts only the largest.
                    std::vector<cudaGraphNode_t> nodes(selected_nodes.begin(), selected_nodes.end());
                    std::size_t count = 0;
                    if (nodes.empty() && cudaGraphGetNodes(graph_, nullptr, &count) == cudaSuccess)
                    {
                        nodes.resize(count);
                        if (count && cudaGraphGetNodes(graph_, nodes.data(), &count) != cudaSuccess) nodes.clear();
                    }
                    for (const auto node : nodes)
                    {
                        std::vector<cudaGraph_t> branches;
                        if (!CudaConditionalNodeRegistry::instance().lookup(node, nullptr, &branches)) continue;
                        for (const auto branch : branches)
                            if (branch && !inspectCudaKernelNodesRecursive(reinterpret_cast<CUgraph>(branch), "branch", 1, kernels, error))
                                return false;
                    }
                    return true;
                });
            if (timeline_recording_ && recording_role_ == RecordingRole::Fragment)
                timeline_recording_->state = OrderedTimelineRecording::State::Failed;
            reset();
            throw;
        }
    }

    bool CUDAGraphCapture::activateOwner(const char *operation) const noexcept
    {
        if (!stream_ || device_ordinal_ < 0)
        {
            LOG_ERROR("[CUDAGraphCapture] "
                      << (operation ? operation : "graph operation")
                      << " has no valid CUDA owner"
                      << " stream=" << static_cast<void *>(stream_)
                      << " device=" << device_ordinal_);
            return false;
        }

        const cudaError_t error = cudaSetDevice(device_ordinal_);
        if (error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaSetDevice(" << device_ordinal_
                      << ") failed before "
                      << (operation ? operation : "graph operation") << ": "
                      << cudaGetErrorString(error));
            return false;
        }
        return true;
    }

    bool CUDAGraphCapture::beginCapture()
    {
        definition_scope_.reset();
        fragment_frontiers_.clear();
        if (!activateOwner("beginCapture"))
            return false;
        if (recording_role_ == RecordingRole::Fragment && !timeline_recording_)
            return false;

        if (native_capture_active_)
            throw std::logic_error("CUDA native capture cannot begin twice");
        std::optional<GPUProjectionSubmission> submission;
        if (projection_owner_)
            submission.emplace(projection_owner_->acquireProjectionSubmission(
                stream_, GPUProjectionSubmissionKind::Capture));

        if (timeline_recording_)
        {
            if (recording_role_ != RecordingRole::Fragment ||
                fragment_state_ != FragmentState::Unrecorded ||
                timeline_recording_->state != OrderedTimelineRecording::State::Open)
                return false;
            // Each unit starts as an independent branch in the final owner.
            // Sealing later joins these exact frontiers in declared order; no
            // node or conditional handle is copied or submitted a second time.
            auto error = cudaGraphAddEmptyNode(&fragment_entry_, graph_, nullptr, 0u);
            if (error == cudaSuccess)
                error = cudaStreamBeginCaptureToGraph(
                    stream_, graph_, &fragment_entry_, nullptr, 1u,
                    cudaStreamCaptureModeRelaxed);
            if (error != cudaSuccess)
            {
                timeline_recording_->state = OrderedTimelineRecording::State::Failed;
                LOG_ERROR("[CUDAGraphCapture] Cannot record into ordered timeline: "
                          << cudaGetErrorString(error));
                return false;
            }
            native_capture_active_ = true;
            active_cuda_definitions.push_back(this);
            if (submission) projection_submission_.emplace(std::move(*submission));
            fragment_state_ = FragmentState::Recording;
            timeline_recording_->state = OrderedTimelineRecording::State::Recording;
            return true;
        }

        deferred_launches_.clear();
        definition_consumed_ = false;
        // Destroy any previous graph (but keep exec_ for tryUpdate)
        if (graph_)
        {
            const cudaError_t destroy_error = cudaGraphDestroy(graph_);
            if (destroy_error != cudaSuccess)
            {
                LOG_ERROR("[CUDAGraphCapture] Cannot begin a new capture because "
                          "destroying the prior captured graph failed: "
                          << cudaGetErrorString(destroy_error));
                return false;
            }
            graph_ = nullptr;
            node_count_ = 0;
            destroyOrderedTimelineTimingEvents();
        }

        cudaError_t err = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaStreamBeginCapture failed: " << cudaGetErrorString(err));
            return false;
        }
        native_capture_active_ = true;
        active_cuda_definitions.push_back(this);
        if (submission) projection_submission_.emplace(std::move(*submission));
        return true;
    }

    bool CUDAGraphCapture::appendActiveCaptureChild(const IGPUGraphCapture &child)
    {
        const auto *recorded = dynamic_cast<const CUDAGraphCapture *>(&child);
        if (!native_capture_active_ || !recorded || recorded == this ||
            recorded->device_ordinal_ != device_ordinal_ || recorded->projection_owner_ != projection_owner_ ||
            recorded->recording_role_ != RecordingRole::Owner || recorded->native_capture_active_ ||
            !recorded->graph_ || !recorded->node_count_ || recorded->exec_ ||
            !activateOwner("appendActiveCaptureChild"))
            return false;

        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        unsigned long long capture_id = 0;
        cudaGraph_t destination = nullptr;
        const cudaGraphNode_t *dependencies = nullptr;
        const cudaGraphEdgeData *edge_data = nullptr;
        std::size_t count = 0;
        const auto query = cudaStreamGetCaptureInfo(stream_, &status, &capture_id,
            &destination, &dependencies, &edge_data, &count);
        if (query != cudaSuccess || status != cudaStreamCaptureStatusActive || !capture_id ||
            !destination || destination == recorded->graph_ || (graph_ && destination != graph_) ||
            (count && !dependencies))
        {
            LOG_ERROR("[CUDAGraphCapture] Shared child could not resolve its active stream frontier: "
                      << cudaGetErrorString(query));
            return false;
        }
        // A child has one ordinary entry. Do not reinterpret programmatic
        // launch/partial completion edges as full-memory dependencies.
        for (std::size_t i = 0; edge_data && i < count; ++i)
        {
            const auto &edge = edge_data[i];
            if (edge.from_port || edge.to_port || edge.type ||
                std::any_of(edge.reserved, edge.reserved + sizeof(edge.reserved), [](auto byte) { return byte != 0; }))
            {
                LOG_ERROR("[CUDAGraphCapture] Shared child requires full-completion frontier edges");
                return false;
            }
        }
        cudaGraphNode_t node = nullptr;
        auto result = importKernelLaunchTemplate(&node, destination, dependencies, count, *recorded);
        if (result == cudaSuccess && node)
            result = cudaStreamUpdateCaptureDependencies(stream_, &node, nullptr, 1u, cudaStreamSetCaptureDependencies);
        if (result != cudaSuccess || !node)
        {
            LOG_ERROR("[CUDAGraphCapture] Shared child frontier import failed: " << cudaGetErrorString(result));
            return false;
        }
        return true;
    }

    bool CUDAGraphCapture::endCapture()
    {
        if (!native_capture_active_) return false;
        if (!activateOwner("endCapture"))
            return false;
        if (recording_role_ == RecordingRole::Fragment && !timeline_recording_)
            return false;

        if (timeline_recording_)
        {
            if (recording_role_ != RecordingRole::Fragment ||
                fragment_state_ != FragmentState::Recording ||
                timeline_recording_->state != OrderedTimelineRecording::State::Recording)
                return false;
            cudaStreamCaptureStatus capture_status{};
            cudaGraph_t captured = nullptr;
            const cudaGraphNode_t *frontier = nullptr;
            size_t frontier_count = 0u;
            auto error = cudaStreamGetCaptureInfo(
                stream_, &capture_status, nullptr, &captured, &frontier, nullptr, &frontier_count);
            if (error == cudaSuccess && captured == graph_ && frontier_count != 0u)
                error = cudaGraphAddEmptyNode(
                    &fragment_exit_, graph_, frontier, frontier_count);
            else if (error == cudaSuccess)
                error = cudaErrorInvalidValue;
            const auto end_error = cudaStreamEndCapture(stream_, &captured);
            releaseNativeCaptureSubmission();
            if (error == cudaSuccess)
                error = end_error;
            if (error != cudaSuccess || captured != graph_)
            {
                timeline_recording_->state = OrderedTimelineRecording::State::Failed;
                LOG_ERROR("[CUDAGraphCapture] Cannot seal ordered timeline fragment: "
                          << cudaGetErrorString(error));
                return false;
            }

            // Walk only this entry's descendants, not the growing whole graph.
            // This keeps construction O(total nodes) across many model layers.
            fragment_nodes_ = {fragment_entry_};
            std::unordered_set<cudaGraphNode_t> visited{fragment_entry_};
            for (size_t index = 0u; index < fragment_nodes_.size(); ++index)
            {
                size_t count = 0u;
                error = cudaGraphNodeGetDependentNodes(fragment_nodes_[index], nullptr, nullptr, &count);
                std::vector<cudaGraphNode_t> children(count);
                if (error == cudaSuccess && count != 0u)
                    error = cudaGraphNodeGetDependentNodes(
                        fragment_nodes_[index], children.data(), nullptr, &count);
                if (error != cudaSuccess)
                {
                    timeline_recording_->state = OrderedTimelineRecording::State::Failed;
                    return false;
                }
                for (const auto child : children)
                    if (visited.insert(child).second)
                        fragment_nodes_.push_back(child);
            }
            node_count_ = fragment_nodes_.size();
            fragment_state_ = FragmentState::Recorded;
            timeline_recording_->state = OrderedTimelineRecording::State::Open;
            (void)enforceComputeNodeBudgetOrReset("endCapture(fragment)", fragment_nodes_);
            return true;
        }

        cudaError_t err = cudaStreamEndCapture(stream_, &graph_);
        releaseNativeCaptureSubmission();
        if (err != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaStreamEndCapture failed: " << cudaGetErrorString(err));
            graph_ = nullptr;
            return false;
        }
        if (!graph_)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaStreamEndCapture produced null graph");
            return false;
        }

        // Cache node count and enforce hard compute-node ceiling before exposing graph.
        size_t count = 0;
        err = cudaGraphGetNodes(graph_, nullptr, &count);
        if (err == cudaSuccess)
        {
            node_count_ = count;
        }
        (void)enforceComputeNodeBudgetOrReset("endCapture");
        LOG_DEBUG("[CUDAGraphCapture] Captured graph with " << node_count_ << " nodes ("
                  << compute_node_count_ << " compute)");
        return true;
    }

    bool CUDAGraphCapture::prepareRuntimeContextStorage(
        const std::shared_ptr<PhysicalMemoryAuthority> &memory)
    {
        if (recording_role_ != RecordingRole::Owner || !graph_ || exec_ ||
            !activateOwner("prepareRuntimeContextStorage")) return false;
        std::vector<GPUGraphKernelNodeInfo> kernels;
        std::string error;
        if (!inspectKernelNodes(kernels, &error))
            throw std::runtime_error("CUDA context requirement inspection failed: " + error);
        std::size_t required = 0u;
        for (const auto &kernel : kernels)
            required = std::max(required, kernel.local_memory_bytes_per_thread);
        auto *backend = dynamic_cast<CUDABackend *>(getBackendFor(DeviceId::cuda(device_ordinal_)));
        if (!backend) throw std::runtime_error("CUDA captured-context preparation lost its owning backend");
        backend->prepareNativeExecutionContextStorage(required, device_ordinal_, stream_, memory);
        return true;
    }

    /**
     * @brief Compile one sealed owner's exact DAG, preserving all ordering.
     * @return False on invalid ownership or any native compilation failure.
     *
     * Dependency simplification is cold, owner-only work. Fragments cannot
     * mutate shared timeline storage; replay and request reset never run it.
     */
    bool CUDAGraphCapture::instantiate()
    {
        if (recording_role_ == RecordingRole::Fragment)
            return false;
        if (timeline_recording_ &&
            (recording_role_ != RecordingRole::Owner ||
             timeline_recording_->state != OrderedTimelineRecording::State::Sealed))
            return false;
        if (!activateOwner("instantiate"))
            return false;

        if (!graph_)
        {
            LOG_ERROR("[CUDAGraphCapture] Cannot instantiate: no captured graph");
            return false;
        }
        // Destroy old executable
        if (exec_)
        {
            const cudaError_t destroy_error = cudaGraphExecDestroy(exec_);
            if (destroy_error != cudaSuccess)
            {
                LOG_ERROR("[CUDAGraphCapture] Cannot replace graph executable because "
                          "destroying the prior executable failed: "
                          << cudaGetErrorString(destroy_error));
                return false;
            }
            exec_ = nullptr;
            lowered_live_launch_sites_ = 0u;
            resident_memory_bytes_ = 0u;
        }

        // Enforce compute-node budget outside dependency-reduction try/catch so
        // GPUGraphComputeNodeBudgetExceededError always propagates fatally.
        (void)enforceComputeNodeBudgetOrReset("instantiate");

        try
        {
            const auto reduced = detail::reduceNativeGraphDependencies<CUDADependencyReductionAPI>(graph_);
            LOG_DEBUG("[CUDAGraphCapture] Dependency reduction nodes=" << reduced.nodes
                      << " edges=" << reduced.edges << " removed=" << reduced.removed);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[CUDAGraphCapture] Cannot compile native dependency DAG: " << error.what());
            return false;
        }

        /*
         * CUDA normally assigns every graph kernel the launch stream's
         * priority, discarding the priorities of streams that participated in
         * capture. That would make a latency-critical transfer-progress branch
         * sit behind the main inference wave again. Preserve each kernel node's
         * captured stream priority for every production executable; ordinary
         * single-stream graphs retain exactly their prior scheduling semantics.
         *
         * `cudaGraphInstantiateWithParams` currently accepts this flag on CUDA
         * 13 but publishes an executable whose queried flags omit it. Use the
         * dedicated flags entrypoint that the latency proof exercises. Older
         * headers retain the bounded diagnostic buffer because they cannot
         * express node-priority instantiation.
         */
        const auto live_launch_pool_quote = liveLaunchReservationBytes();
        cudaGraphNode_t error_node = nullptr;
        std::array<char, 8192> instantiate_log{};
        std::size_t free_bytes_before = 0u;
        std::size_t total_bytes_before = 0u;
        const cudaError_t memory_before_status = cudaMemGetInfo(
            &free_bytes_before,
            &total_bytes_before);
        if (memory_before_status != cudaSuccess)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] Cannot account graph-executable VRAM before instantiation: "
                << cudaGetErrorString(memory_before_status));
            return false;
        }
#if CUDART_VERSION >= 11040
        cudaError_t err = deferredLaunchSites().empty()
            ? cudaGraphInstantiateWithFlags(&exec_, graph_, cudaGraphInstantiateFlagUseNodePriority)
            : instantiateDeferredLaunches();
#else
        cudaError_t err = cudaGraphInstantiate(
            &exec_,
            graph_,
            &error_node,
            instantiate_log.data(),
            instantiate_log.size());
#endif
        if (err != cudaSuccess)
        {
            cudaGraphNodeType error_node_type = cudaGraphNodeTypeCount;
            const cudaError_t type_error =
                error_node
                    ? cudaGraphNodeGetType(error_node, &error_node_type)
                    : cudaErrorInvalidValue;
            LOG_ERROR("[CUDAGraphCapture] cudaGraphInstantiate failed: "
                      << cudaGetErrorString(err)
                      << " error_node=" << static_cast<const void *>(error_node)
                      << " error_node_type="
                      << (type_error == cudaSuccess
                              ? static_cast<int>(error_node_type)
                              : -1)
                      << " detail='" << instantiate_log.data() << "'");
            exec_ = nullptr;
            return false;
        }
        if (timeline_recording_ && timeline_recording_->requires_device_node_upload)
        {
            err = cudaGraphUpload(exec_, stream_);
            if (err != cudaSuccess)
            {
                LOG_ERROR("[CUDAGraphCapture] Cannot upload the device-updatable timeline: " << cudaGetErrorString(err));
                if (cudaGraphExecDestroy(exec_) != cudaSuccess)
                    std::terminate();
                exec_ = nullptr;
                return false;
            }
        }
        std::size_t free_bytes_after = 0u;
        std::size_t total_bytes_after = 0u;
        const cudaError_t memory_after_status = cudaMemGetInfo(
            &free_bytes_after,
            &total_bytes_after);
        if (memory_after_status != cudaSuccess ||
            total_bytes_after != total_bytes_before)
        {
            LOG_ERROR(
                "[CUDAGraphCapture] Cannot account graph-executable VRAM after instantiation: status="
                << cudaGetErrorString(memory_after_status)
                << " total_before=" << total_bytes_before
                << " total_after=" << total_bytes_after);
            const cudaError_t destroy_error = cudaGraphExecDestroy(exec_);
            if (destroy_error != cudaSuccess)
            {
                LOG_ERROR(
                    "[CUDAGraphCapture] Failed to destroy an executable after its VRAM accounting failed: "
                    << cudaGetErrorString(destroy_error));
            }
            exec_ = nullptr;
            lowered_live_launch_sites_ = 0u;
            return false;
        }
        /*
         * Native graph storage is opaque to Llaminar's allocators. Measuring
         * the setup-only free-memory delta gives complete-family certification
         * a concrete observation without adding a query to replay. CUDA owns a
         * shared graph pool: this delta is pool growth triggered by the current
         * executable, not memory attributable to that executable alone. The
         * PhysicalMemoryAuthority therefore commits the admitted family extent;
         * comparing this value with one per-slot unit would falsely reject the
         * first graph that grows storage later consumed by its siblings. An
         * apparent free-memory increase is reported as zero because the driver
         * may retire unrelated deferred state at this exact setup boundary.
         */
        const std::size_t resident_delta_bytes =
            free_bytes_before > free_bytes_after
                ? free_bytes_before - free_bytes_after
                : 0u;
        resident_memory_bytes_ = resident_delta_bytes;
        if (PerfStatsCollector::isRecordFamilyEnabled("forward_graph", "cuda_lowered_arrival_sites"))
            PerfStatsCollector::addCounter("forward_graph", "cuda_lowered_arrival_sites",
                static_cast<double>(lowered_live_launch_sites_), "graph_setup",
                DeviceId::cuda(device_ordinal_).toString());
        LOG_DEBUG(
            "[CUDAGraphCapture] Instantiated graph executable ("
            << node_count_
            << " nodes, captured node priorities requested, resident_delta_bytes="
            << resident_delta_bytes << ", live_launch_pool_quote_bytes="
            << live_launch_pool_quote << ", free_bytes_after=" << free_bytes_after << ")");
        return true;
    }

    bool CUDAGraphCapture::launch()
    {
        return launchOnStream(static_cast<void *>(stream_));
    }

    bool CUDAGraphCapture::launchOnStream(void *stream) const
    {
        if (!activateOwner("launchOnStream"))
            return false;

        if (!exec_ || !stream || (lowered_live_launch_sites_ != 0u && stream != stream_))
        {
            LOG_ERROR("[CUDAGraphCapture] Cannot launch: executable or its exact admitted submission stream is missing");
            return false;
        }
        cudaError_t err = cudaGraphLaunch(
            exec_,
            static_cast<cudaStream_t>(stream));
        if (err != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaGraphLaunch failed: " << cudaGetErrorString(err));
            return false;
        }
        if (!ordered_timeline_timing_events_.empty())
            ordered_timeline_timing_pending_ = true;
        return true;
    }

    bool CUDAGraphCapture::buildDeviceControlledTransaction(
        std::span<const DeviceControlledLoopFragment> ordered_fragments)
    {
        if (timeline_recording_ || recording_role_ != RecordingRole::Owner)
            return false;
#if CUDART_VERSION < 12030
        (void)ordered_fragments;
        LOG_ERROR("[CUDAGraphCapture] Device-controlled graph transactions require CUDA 12.3 or newer");
        return false;
#else
        if (!activateOwner("buildDeviceControlledTransaction"))
            return false;
        if (ordered_fragments.empty())
        {
            LOG_ERROR("[CUDAGraphCapture] A device-controlled transaction requires at least one fragment");
            return false;
        }

        size_t transaction_node_count = 0;
        std::vector<const CUDAGraphCapture *> validated_fragments;
        validated_fragments.reserve(ordered_fragments.size());
        for (size_t fragment_index = 0;
             fragment_index < ordered_fragments.size();
             ++fragment_index)
        {
            const DeviceControlledLoopFragment &fragment =
                ordered_fragments[fragment_index];
            const auto *cuda_fragment =
                dynamic_cast<const CUDAGraphCapture *>(fragment.capture);
            if (!fragment.valid() || !cuda_fragment || cuda_fragment == this ||
                cuda_fragment->deviceOrdinal() != device_ordinal_ ||
                !cuda_fragment->graph() || cuda_fragment->nodeCount() == 0)
            {
                LOG_ERROR(
                    "[CUDAGraphCapture] Invalid one-shot transaction fragment"
                    << " index=" << fragment_index
                    << " name=" << (fragment.name ? fragment.name : "<unnamed>")
                    << " execution=" << static_cast<int>(fragment.execution)
                    << " condition_word="
                    << static_cast<const void *>(fragment.condition_word_device)
                    << " backend="
                    << (fragment.capture
                            ? fragment.capture->backendName()
                            : "<null>")
                    << " nodes="
                    << (fragment.capture
                            ? fragment.capture->nodeCount()
                            : 0)
                    << " self=" << (cuda_fragment == this)
                    << " parent_device=" << device_ordinal_
                    << " fragment_device="
                    << (cuda_fragment ? cuda_fragment->deviceOrdinal() : -1));
                return false;
            }
            if (!validateCudaConditionalBodyFragmentGraph(
                    cuda_fragment->graph(),
                    fragment.name,
                    fragment_index,
                    "root"))
            {
                return false;
            }
            validated_fragments.push_back(cuda_fragment);
            transaction_node_count += cuda_fragment->nodeCount();
        }

        reset();
        cudaError_t error = cudaGraphCreate(&graph_, 0);
        if (error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaGraphCreate failed for one-shot transaction: "
                      << cudaGetErrorString(error));
            return false;
        }

        auto fail = [&](const char *operation, cudaError_t operation_error)
        {
            LOG_ERROR("[CUDAGraphCapture] " << operation
                      << " failed for one-shot transaction: "
                      << cudaGetErrorString(operation_error));
            reset();
            return false;
        };

        cudaGraphNode_t transaction_tail = nullptr;
        size_t conditional_fragment_count = 0;
        for (size_t fragment_index = 0;
             fragment_index < ordered_fragments.size();
             ++fragment_index)
        {
            const DeviceControlledLoopFragment &fragment =
                ordered_fragments[fragment_index];
            const DeviceControlledFragmentAppendResult appended =
                appendDeviceControlledFragment(
                    *this, graph_,
                    transaction_tail,
                    fragment,
                    *validated_fragments[fragment_index]);
            if (!appended.succeeded())
                return fail(appended.operation, appended.error);
            transaction_tail = appended.tail;
            conditional_fragment_count += isDeviceWordConditional(fragment.execution) ? 1u : 0u;
        }

        size_t count = 0;
        error = cudaGraphGetNodes(graph_, nullptr, &count);
        if (error != cudaSuccess)
            return fail("cudaGraphGetNodes", error);
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("buildDeviceControlledTransaction");
        LOG_DEBUG("[CUDAGraphCapture] Built one-shot device-controlled transaction"
                  << " parent_nodes=" << node_count_
                  << " fragments=" << ordered_fragments.size()
                  << " conditional_fragments=" << conditional_fragment_count
                  << " transaction_nodes=" << transaction_node_count);
        return transaction_tail != nullptr;
#endif
    }

    std::unique_ptr<IGPUGraphCapture> CUDAGraphCapture::createOrderedTimelineFragment()
    {
        if (!activateOwner("createOrderedTimelineFragment") || exec_ ||
            recording_role_ != RecordingRole::Owner || node_count_ != 0u ||
            (timeline_recording_ &&
             timeline_recording_->state != OrderedTimelineRecording::State::Open))
            return nullptr;
        if (!timeline_recording_)
        {
            if (graph_)
                return nullptr;
            auto recording = std::make_shared<OrderedTimelineRecording>();
            recording->device_ordinal = device_ordinal_;
            if (cudaGraphCreate(&recording->graph, 0u) != cudaSuccess)
                return nullptr;
            timeline_recording_ = std::move(recording);
            graph_ = timeline_recording_->graph;
        }
        auto fragment = projection_owner_
            ? std::make_unique<CUDAGraphCapture>(stream_, device_ordinal_, *projection_owner_)
            : std::make_unique<CUDAGraphCapture>(stream_, device_ordinal_);
        fragment->timeline_recording_ = timeline_recording_;
        fragment->recording_role_ = RecordingRole::Fragment;
        fragment->graph_ = graph_;
        ++timeline_recording_->fragment_count;
        return fragment;
    }

    bool CUDAGraphCapture::buildOrderedTimelineTransaction(
        std::span<const GPUOrderedTimelineStep> ordered_steps,
        GPUOrderedTimelineInstrumentation instrumentation)
    {
        if (recording_role_ != RecordingRole::Owner ||
            !activateOwner("buildOrderedTimelineTransaction") ||
            ordered_steps.empty())
        {
            LOG_ERROR("[CUDAGraphCapture] Ordered timeline transaction requires an exact owner and non-empty steps");
            return false;
        }

        if (timeline_recording_ &&
            (recording_role_ != RecordingRole::Owner ||
             timeline_recording_->state != OrderedTimelineRecording::State::Open))
            return false;
        std::unordered_set<const CUDAGraphCapture *> recorded_fragments;
        std::vector<const CUDAGraphCapture *> fragments(
            ordered_steps.size(), nullptr);
        for (std::size_t index = 0u; index < ordered_steps.size(); ++index)
        {
            const auto &step = ordered_steps[index];
            if (!step.valid())
            {
                LOG_ERROR("[CUDAGraphCapture] Invalid ordered timeline step index="
                          << index);
                return false;
            }
            if (step.kind !=
                GPUOrderedTimelineStepKind::CapturedFragment)
            {
                continue;
            }
            const auto *fragment =
                dynamic_cast<const CUDAGraphCapture *>(step.capture);
            if (!fragment || fragment == this ||
                fragment->deviceOrdinal() != device_ordinal_ ||
                !fragment->graph() || fragment->nodeCount() == 0u)
            {
                LOG_ERROR("[CUDAGraphCapture] Ordered timeline fragment has incompatible ownership"
                          << " index=" << index
                          << " name=" << step.name);
                return false;
            }
            fragments[index] = fragment;
            const bool owned_fragment = timeline_recording_ &&
                fragment->timeline_recording_ == timeline_recording_;
            if (owned_fragment &&
                (fragment->recording_role_ != RecordingRole::Fragment ||
                 fragment->fragment_state_ != FragmentState::Recorded ||
                 !recorded_fragments.insert(fragment).second))
                return false;
            if (!owned_fragment &&
                (fragment->recording_role_ != RecordingRole::Owner ||
                 (fragment->timeline_recording_ &&
                  fragment->timeline_recording_->state != OrderedTimelineRecording::State::Sealed)))
            {
                LOG_ERROR("[CUDAGraphCapture] Timeline import requires a complete source owner"
                          << " index=" << index << " name=" << step.name);
                return false;
            }
        }

        if (timeline_recording_ &&
            recorded_fragments.size() != timeline_recording_->fragment_count)
            return false;
        definition_scope_.reset();
        fragment_frontiers_.clear();
        if (!timeline_recording_)
            reset();
        cudaError_t runtime_error = timeline_recording_ ? cudaSuccess :
            cudaGraphCreate(&graph_, 0u);
        if (runtime_error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaGraphCreate failed for ordered timeline transaction: "
                      << cudaGetErrorString(runtime_error));
            return false;
        }
        auto failRuntime = [&](const char *operation, cudaError_t error)
        {
            LOG_ERROR("[CUDAGraphCapture] " << operation
                      << " failed for ordered timeline transaction: "
                      << cudaGetErrorString(error));
            reset();
            return false;
        };
        if (instrumentation ==
            GPUOrderedTimelineInstrumentation::PerStepEvents)
        {
            ordered_timeline_timing_events_.reserve(ordered_steps.size());
            for (const auto &step : ordered_steps)
            {
                OrderedTimelineTimingEvents timing{
                    .name = step.name,
                    .kind = step.kind,
                };
                runtime_error = cudaEventCreate(&timing.start);
                if (runtime_error != cudaSuccess)
                    return failRuntime("cudaEventCreate(timeline start)", runtime_error);
                runtime_error = cudaEventCreate(&timing.stop);
                if (runtime_error != cudaSuccess)
                {
                    (void)cudaEventDestroy(timing.start);
                    return failRuntime("cudaEventCreate(timeline stop)", runtime_error);
                }
                ordered_timeline_timing_events_.push_back(
                    std::move(timing));
            }
        }

        cudaGraphNode_t tail = nullptr;
        for (std::size_t index = 0u; index < ordered_steps.size(); ++index)
        {
            const auto &step = ordered_steps[index];
            if (!ordered_timeline_timing_events_.empty())
            {
                cudaGraphNode_t timing_start = nullptr;
                runtime_error = cudaGraphAddEventRecordNode(
                    &timing_start,
                    graph_,
                    tail ? &tail : nullptr,
                    tail ? 1u : 0u,
                    ordered_timeline_timing_events_[index].start);
                if (runtime_error != cudaSuccess)
                    return failRuntime(
                        "cudaGraphAddEventRecordNode(timeline start)",
                        runtime_error);
                tail = timing_start;
            }
            if (step.kind ==
                GPUOrderedTimelineStepKind::CapturedFragment)
            {
                if (timeline_recording_ && fragments[index]->timeline_recording_ == timeline_recording_)
                {
                    const auto *fragment = fragments[index];
                    if (tail)
                        runtime_error = cudaGraphAddDependencies(
                            graph_, &tail, &fragment->fragment_entry_, nullptr, 1u);
                    if (runtime_error != cudaSuccess)
                        return failRuntime("cudaGraphAddDependencies(fragment entry)", runtime_error);
                    tail = fragment->fragment_exit_;
                }
                else
                {
                cudaGraphNode_t node = nullptr;
                runtime_error = importKernelLaunchTemplate(
                    &node,
                    graph_,
                    tail ? &tail : nullptr,
                    tail ? 1u : 0u,
                    *fragments[index]);
                if (runtime_error != cudaSuccess)
                {
                    // A fragment name ties a native composition error back to
                    // its declarative stage. Inventory only on failure: graph
                    // diagnostics must not add work to successful replay.
                    LOG_ERROR("[CUDAGraphCapture] Rejected ordered timeline child"
                              << " index=" << index << " name=" << step.name
                              << " nodes=" << fragments[index]->nodeCount());
                    size_t count = 0u;
                    if (cudaGraphGetNodes(fragments[index]->graph(), nullptr,
                                          &count) == cudaSuccess)
                    {
                        std::vector<cudaGraphNode_t> nodes(count);
                        if (cudaGraphGetNodes(fragments[index]->graph(),
                                              nodes.data(), &count) == cudaSuccess)
                        {
                            std::array<size_t, cudaGraphNodeTypeCount> census{};
                            for (const auto source_node : nodes)
                            {
                                cudaGraphNodeType type = cudaGraphNodeTypeCount;
                                if (cudaGraphNodeGetType(source_node, &type) ==
                                        cudaSuccess && type < cudaGraphNodeTypeCount)
                                    ++census[type];
                            }
                            for (size_t type = 0u; type < census.size(); ++type)
                                if (census[type] != 0u)
                                    LOG_ERROR("[CUDAGraphCapture] Rejected child node inventory"
                                              << " name=" << step.name
                                              << " type=" << cudaGraphNodeTypeName(
                                                     static_cast<cudaGraphNodeType>(type))
                                              << " count=" << census[type]);
                        }
                    }
                    return failRuntime(
                        "cudaGraphAddChildGraphNode", runtime_error);
                }
                tail = node;
                }
                fragment_frontiers_.remember(fragments[index],fragments[index]->definitionScope(),
                    fragments[index]->graph(),fragments[index]->nodeCount(),std::span<const cudaGraphNode_t>(&tail,1));
            }
            else
            {
                if (step.kind == GPUOrderedTimelineStepKind::WaitValue64)
                {
                    cudaGraphNode_t node = nullptr;
                    runtime_error = addSystemWaitValue64Node(
                        &node, graph_, tail ? &tail : nullptr,
                        tail ? 1u : 0u, step.signal, step.value);
                    if (runtime_error != cudaSuccess)
                        return failRuntime("addSystemWaitValue64Node", runtime_error);
                    tail = node;
                }
                else
                {
                    cudaGraphNode_t node = nullptr;
                    runtime_error = addSystemReleaseValue64Node(
                        &node,
                        graph_,
                        tail ? &tail : nullptr,
                        tail ? 1u : 0u,
                        step.signal,
                        step.value);
                    if (runtime_error != cudaSuccess)
                    {
                        return failRuntime(
                            "addSystemReleaseValue64Node", runtime_error);
                    }
                    tail = node;
                }
            }

            if (!ordered_timeline_timing_events_.empty())
            {
                cudaGraphNode_t timing_stop = nullptr;
                runtime_error = cudaGraphAddEventRecordNode(
                    &timing_stop,
                    graph_,
                    &tail,
                    1u,
                    ordered_timeline_timing_events_[index].stop);
                if (runtime_error != cudaSuccess)
                    return failRuntime(
                        "cudaGraphAddEventRecordNode(timeline stop)",
                        runtime_error);
                tail = timing_stop;
            }
        }

        std::size_t count = 0u;
        runtime_error = cudaGraphGetNodes(graph_, nullptr, &count);
        if (runtime_error != cudaSuccess)
            return failRuntime("cudaGraphGetNodes", runtime_error);
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("buildOrderedTimelineTransaction");
        if (timeline_recording_)
        {
            timeline_recording_->state = OrderedTimelineRecording::State::Sealed;
            return tail != nullptr && node_count_ != 0u;
        }
        const std::size_t expected_node_count =
            ordered_steps.size() *
            (ordered_timeline_timing_events_.empty() ? 1u : 3u);
        return tail != nullptr && node_count_ == expected_node_count;
    }

    namespace
    {
        /** @brief Exact CUDA operations for the shared cold branch-DAG builder. */
        struct CUDAParallelGraphAPI
        {
            using Graph = cudaGraph_t;
            using Node = cudaGraphNode_t;
            using Error = cudaError_t;
            static constexpr Error success = cudaSuccess;
            static constexpr Error invalid = cudaErrorInvalidValue;
            /** @brief Query the owner's nodes without executing device work. */
            static Error nodes(Graph g, Node *n, std::size_t *s) { return cudaGraphGetNodes(g, n, s); }
            /** @brief Query a node's complete incoming frontier. */
            static Error dependencies(Node n, Node *d, std::size_t *s) { return cudaGraphNodeGetDependencies(n, d, nullptr, s); }
            /** @brief Query a node's complete outgoing frontier. */
            static Error dependents(Node n, Node *d, std::size_t *s) { return cudaGraphNodeGetDependentNodes(n, d, nullptr, s); }
            /** @brief Clone only a small branch fragment, never the original body. */
            static Error child(Node *n, Graph g, const Node *d, std::size_t s, Graph c) { return cudaGraphAddChildGraphNode(n, g, d, s, c); }
            /** @brief Bind an explicit native producer/consumer edge set. */
            static Error edges(Graph g, const Node *f, const Node *t, std::size_t s) { return cudaGraphAddDependencies(g, f, t, nullptr, s); }
            /** @brief Join the bounded worker and the inference-owned Close. */
            static Error empty(Node *n, Graph g, const Node *d, std::size_t s) { return cudaGraphAddEmptyNode(n, g, d, s); }
        };
    }

    bool CUDAGraphCapture::appendFiniteBodyAfterCapturedFragment(
        const IGPUGraphCapture& producer, const IGPUGraphCapture& body)
    {
        const std::array<const IGPUGraphCapture*, 1> producers{&producer};
        return appendFiniteBodyAfterCapturedFragment(producers, body);
    }

    bool CUDAGraphCapture::appendFiniteBodyAfterCapturedFragment(
        std::span<const IGPUGraphCapture* const> producers, const IGPUGraphCapture& body)
    {
        if (!activateOwner("appendFiniteBodyAfterCapturedFragment") || !graph_ || exec_ ||
            !node_count_ || native_capture_active_ || recording_role_ != RecordingRole::Owner || producers.empty()) return false;
        const auto* auxiliary = dynamic_cast<const CUDAGraphCapture*>(&body);
        if (!auxiliary || auxiliary == this || auxiliary->deviceOrdinal() != device_ordinal_ ||
            auxiliary->projection_owner_ != projection_owner_ || !auxiliary->graph() ||
            auxiliary->graph() == graph_ || !auxiliary->nodeCount() || auxiliary->hasExecutable() ||
            auxiliary->native_capture_active_ || auxiliary->recording_role_ != RecordingRole::Owner ||
            fragment_frontiers_.alreadyAttached(auxiliary, auxiliary->definitionScope(), auxiliary->graph())) return false;

        using Definition = typename decltype(fragment_frontiers_)::Definition;
        std::vector<Definition> original_definitions;
        for (const auto* producer : producers)
        {
            const auto* original = dynamic_cast<const CUDAGraphCapture*>(producer);
            if (!original || original == this || original == auxiliary ||
                original->deviceOrdinal() != device_ordinal_ || original->projection_owner_ != projection_owner_ ||
                !original->graph() || !original->nodeCount() || original->hasExecutable() ||
                original->native_capture_active_) return false;
            original_definitions.push_back({original, original->definition_scope_, original->graph(), original->nodeCount()});
        }
        const auto frontier = fragment_frontiers_.requireJoined(original_definitions);
        if (frontier.empty()) return false;
        // Only these exact original exits gate the new body. Existing later
        // main units remain independent; normal parent completion joins every
        // finite child. Retaining the actual child exit permits the next body
        // to join prior local Retire with genuine accepted-history publication.
        const auto result = detail::appendNativeFiniteBodyAfterFrontier<CUDAParallelGraphAPI>(graph_, auxiliary->graph(), frontier,
            [&](auto *node, auto graph, const cudaGraphNode_t *deps, auto count, auto) {
                return importKernelLaunchTemplate(node, graph, deps, count, *auxiliary);
            });
        if (result.error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] Finite producer attachment failed operation=" << result.operation
                      << " error=" << cudaGetErrorString(result.error));
            return false;
        }
        definition_scope_.reset();
        fragment_frontiers_.attached(auxiliary, auxiliary->definitionScope(), auxiliary->graph(),
            auxiliary->nodeCount(), result.appended_exit);
        std::size_t count = 0;
        if (cudaGraphGetNodes(graph_, nullptr, &count) != cudaSuccess) return false;
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("appendFiniteBodyAfterCapturedFragment");
        return true;
    }

    bool CUDAGraphCapture::appendFiniteBodySiblings(std::span<const IGPUGraphCapture* const> originals)
    {
        if(!activateOwner("appendFiniteBodySiblings") || !graph_ || exec_ || !node_count_ || native_capture_active_ || recording_role_ != RecordingRole::Owner || originals.empty())return false;
        cudaStreamCaptureStatus status{};
        if(cudaStreamIsCapturing(stream_,&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone)return false;
        std::vector<cudaGraph_t> siblings;siblings.reserve(originals.size());
        std::vector<const CUDAGraphCapture *> sources;sources.reserve(originals.size());
        for(const auto* original:originals){
            const auto* sibling=dynamic_cast<const CUDAGraphCapture*>(original);
            if(!sibling || sibling==this || sibling->deviceOrdinal()!=device_ordinal_ ||
               sibling->recording_role_!=RecordingRole::Owner || !sibling->graph() || sibling->graph()==graph_ || !sibling->nodeCount() || sibling->hasExecutable() || sibling->native_capture_active_ ||
               std::find(siblings.begin(),siblings.end(),sibling->graph())!=siblings.end())return false;
            siblings.push_back(sibling->graph());
            sources.push_back(sibling);
        }
        const auto result=detail::appendNativeFiniteBodySiblings<CUDAParallelGraphAPI>(graph_,siblings,
            [&](auto *node, auto graph, const cudaGraphNode_t *deps, auto count, auto source) {
                const auto index = std::find(siblings.begin(), siblings.end(), source) - siblings.begin();
                return importKernelLaunchTemplate(node, graph, deps, count, *sources.at(index));
            });
        if(result.error!=cudaSuccess){
            LOG_ERROR("[CUDAGraphCapture] Finite sibling assembly failed operation="<<result.operation<<" error="<<cudaGetErrorString(result.error));
            return false;
        }
        std::size_t count=0;if(cudaGraphGetNodes(graph_,nullptr,&count)!=cudaSuccess)return false;
        node_count_=count;
        (void)enforceComputeNodeBudgetOrReset("appendFiniteBodySiblings");
        return true;
    }

    bool CUDAGraphCapture::appendParallelBranch(
        const GPUCapturedParallelBranch &branch)
    {
        if (!activateOwner("appendParallelBranch") || !graph_ || exec_ ||
            node_count_ == 0u || recording_role_ != RecordingRole::Owner)
        {
            LOG_ERROR("[CUDAGraphCapture] Parallel decoration requires a sealed uninstantiated graph owner");
            return false;
        }
        cudaStreamCaptureStatus status{};
        if (cudaStreamIsCapturing(stream_, &status) != cudaSuccess ||
            status != cudaStreamCaptureStatusNone)
        {
            LOG_ERROR("[CUDAGraphCapture] Parallel decoration cannot mutate an active recording");
            return false;
        }
        const IGPUGraphCapture *sources[] = {&branch.open, &branch.worker, &branch.close};
        std::array<cudaGraph_t, 3> fragments{};
        std::vector<const CUDAGraphCapture *> import_sources;
        import_sources.reserve(fragments.size() + branch.body_siblings.size());
        for (std::size_t i = 0u; i < fragments.size(); ++i)
        {
            const auto *source = dynamic_cast<const CUDAGraphCapture *>(sources[i]);
            if (!source || source == this || source->deviceOrdinal() != device_ordinal_ ||
                !source->graph() || source->graph() == graph_ || source->nodeCount() == 0u ||
                source->hasExecutable())
            {
                LOG_ERROR("[CUDAGraphCapture] Parallel fragment has incompatible graph/device ownership index=" << i);
                return false;
            }
            fragments[i] = source->graph();
            import_sources.push_back(source);
        }
        // Every finite sibling is a cold original definition. Reject aliases
        // of Open/progress/Close: a progress-as-body alias would make Close
        // wait for the very worker whose device loop waits for Close.
        std::vector<cudaGraph_t> siblings;
        siblings.reserve(branch.body_siblings.size());
        for (const auto* original : branch.body_siblings)
        {
            const auto* sibling = dynamic_cast<const CUDAGraphCapture*>(original);
            if (!sibling || sibling == this || sibling->deviceOrdinal() != device_ordinal_ ||
                !sibling->graph() || sibling->graph() == graph_ || !sibling->nodeCount() || sibling->hasExecutable() ||
                std::find(fragments.begin(), fragments.end(), sibling->graph()) != fragments.end() ||
                std::find(siblings.begin(), siblings.end(), sibling->graph()) != siblings.end())
            {
                LOG_ERROR("[CUDAGraphCapture] Finite body sibling has incompatible original graph ownership");
                return false;
            }
            siblings.push_back(sibling->graph());
            import_sources.push_back(sibling);
        }
        const auto result = detail::appendNativeParallelBranch<CUDAParallelGraphAPI>(graph_, fragments, siblings,
            [&](auto *node, auto graph, const cudaGraphNode_t *deps, auto count, auto source) {
                const auto found = std::find_if(import_sources.begin(), import_sources.end(),
                    [&](const auto *candidate) { return candidate->graph() == source; });
                if (found == import_sources.end()) return cudaErrorInvalidValue;
                return importKernelLaunchTemplate(node, graph, deps, count, **found);
            });
        if (result.error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] Parallel graph assembly failed operation=" <<
                      result.operation << " error=" << cudaGetErrorString(result.error));
            return false;
        }
        std::size_t count = 0u;
        if (cudaGraphGetNodes(graph_, nullptr, &count) != cudaSuccess)
            return false;
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("appendParallelBranch");
        return true;
    }

    GPUOrderedTimelineTimingSnapshot
    CUDAGraphCapture::consumeOrderedTimelineTiming()
    {
        GPUOrderedTimelineTimingSnapshot snapshot;
        if (ordered_timeline_timing_events_.empty())
            return snapshot;
        if (!ordered_timeline_timing_pending_)
        {
            snapshot.state =
                GPUOrderedTimelineTimingState::AwaitingLaunch;
            return snapshot;
        }
        if (!activateOwner("consumeOrderedTimelineTiming"))
        {
            snapshot.state = GPUOrderedTimelineTimingState::Failed;
            snapshot.error = "could not activate the immutable CUDA graph owner";
            return snapshot;
        }

        const cudaError_t query =
            cudaEventQuery(ordered_timeline_timing_events_.back().stop);
        if (query == cudaErrorNotReady)
        {
            snapshot.state = GPUOrderedTimelineTimingState::Pending;
            return snapshot;
        }
        if (query != cudaSuccess)
        {
            snapshot.state = GPUOrderedTimelineTimingState::Failed;
            snapshot.error = std::string("cudaEventQuery failed: ") +
                             cudaGetErrorString(query);
            return snapshot;
        }

        snapshot.samples.reserve(ordered_timeline_timing_events_.size());
        for (const auto &timing : ordered_timeline_timing_events_)
        {
            float elapsed_ms = 0.0f;
            const cudaError_t elapsed =
                cudaEventElapsedTime(&elapsed_ms, timing.start, timing.stop);
            if (elapsed != cudaSuccess)
            {
                snapshot.samples.clear();
                snapshot.state = GPUOrderedTimelineTimingState::Failed;
                snapshot.error = std::string("cudaEventElapsedTime failed: ") +
                                 cudaGetErrorString(elapsed);
                return snapshot;
            }
            snapshot.samples.push_back({
                .name = timing.name,
                .kind = timing.kind,
                .elapsed_ms = static_cast<double>(elapsed_ms),
            });
        }
        ordered_timeline_timing_pending_ = false;
        snapshot.state = GPUOrderedTimelineTimingState::Complete;
        return snapshot;
    }

    /** @copydoc IGPUGraphCapture::buildDeviceControlledWhileLoop */
    bool CUDAGraphCapture::buildDeviceControlledWhileLoop(
        const DeviceControlledLoopProgram &program,
        const DeviceControlledLoopPredicate &predicate)
    {
        const auto ordered_body_fragments = program.iteration;
        if (timeline_recording_ || recording_role_ != RecordingRole::Owner)
            return false;
#if CUDART_VERSION < 12030
        (void)ordered_body_fragments;
        (void)predicate;
        LOG_ERROR("[CUDAGraphCapture] Device-controlled graph loops require CUDA 12.3 or newer");
        return false;
#else
        if (!activateOwner("buildDeviceControlledWhileLoop"))
            return false;

        if (ordered_body_fragments.empty() || !predicate.valid())
        {
            LOG_ERROR("[CUDAGraphCapture] Invalid device-controlled loop contract"
                      << " fragments=" << ordered_body_fragments.size()
                      << " predicate_valid=" << predicate.valid());
            return false;
        }
        if (!validateLoopEntry(*this, program.entry) || !validateLoopEntry(*this, program.terminal) ||
            !validateLoopInitialization(*this, program.initialization))
            return false;

        size_t transaction_node_count = 0;
        std::vector<const CUDAGraphCapture *> validated_fragments;
        const size_t fragment_count = ordered_body_fragments.size();
        validated_fragments.reserve(fragment_count);
        // Validate the complete program before replacing an existing graph.
        // Every fragment lies behind the same request-health admission edge.
        for (size_t fragment_index = 0;
             fragment_index < fragment_count;
             ++fragment_index)
        {
            const DeviceControlledLoopFragment &fragment = ordered_body_fragments[fragment_index];
            const auto *cuda_fragment =
                dynamic_cast<const CUDAGraphCapture *>(fragment.capture);
            if (!fragment.valid() || !cuda_fragment || cuda_fragment == this ||
                cuda_fragment->deviceOrdinal() != device_ordinal_ ||
                !cuda_fragment->graph() || cuda_fragment->nodeCount() == 0)
            {
                LOG_ERROR(
                    "[CUDAGraphCapture] Invalid device-loop fragment"
                    << " index=" << fragment_index
                    << " name=" << (fragment.name ? fragment.name : "<unnamed>")
                    << " execution=" << static_cast<int>(fragment.execution)
                    << " condition_word="
                    << static_cast<const void *>(fragment.condition_word_device)
                    << " backend="
                    << (fragment.capture
                            ? fragment.capture->backendName()
                            : "<null>")
                    << " nodes="
                    << (fragment.capture
                            ? fragment.capture->nodeCount()
                            : 0)
                    << " self=" << (cuda_fragment == this)
                    << " parent_device=" << device_ordinal_
                    << " fragment_device="
                    << (cuda_fragment ? cuda_fragment->deviceOrdinal() : -1));
                return false;
            }
            if (!validateCudaConditionalBodyFragmentGraph(
                    cuda_fragment->graph(),
                    fragment.name,
                    fragment_index,
                    "root"))
            {
                return false;
            }
            validated_fragments.push_back(cuda_fragment);
            transaction_node_count += cuda_fragment->nodeCount();
        }

        reset();
        cudaError_t error = cudaGraphCreate(&graph_, 0);
        if (error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaGraphCreate failed for device loop: "
                      << cudaGetErrorString(error));
            return false;
        }

        auto fail = [&](const char *operation, cudaError_t operation_error)
        {
            LOG_ERROR("[CUDAGraphCapture] " << operation
                      << " failed for device loop: "
                      << cudaGetErrorString(operation_error));
            reset();
            return false;
        };

        cudaGraphConditionalHandle condition = 0;
        error = cudaGraphConditionalHandleCreate(
            &condition,
            graph_,
            /*defaultLaunchValue=*/0,
            cudaGraphCondAssignDefault);
        if (error != cudaSuccess)
            return fail("cudaGraphConditionalHandleCreate", error);

        /*
         * A reusable parent graph can be launched after its controller became
         * terminal (for example when the capture/materialization transaction
         * consumed the final response budget). Evaluate the live device rows
         * before entering the WHILE node so terminal input executes zero body
         * iterations. A default-true conditional would append one stale extra
         * transaction on every such launch.
         */
        cudaGraphConditionalHandle condition_arg = condition;
        const int *control_rows_arg = predicate.control_rows_device;
        int control_stride_arg = predicate.control_stride;
        int request_count_arg = predicate.request_count;
        int healthy_index_arg = predicate.healthy_index;
        int complete_index_arg = predicate.complete_index;
        void *kernel_args[] = {
            &condition_arg,
            &control_rows_arg,
            &control_stride_arg,
            &request_count_arg,
            &healthy_index_arg,
            &complete_index_arg};

        cudaKernelNodeParams predicate_params{};
        predicate_params.func =
            reinterpret_cast<void *>(updateDeviceControlledLoopCondition);
        predicate_params.gridDim = dim3(1, 1, 1);
        predicate_params.blockDim = dim3(1, 1, 1);
        predicate_params.sharedMemBytes = 0;
        predicate_params.kernelParams = kernel_args;
        predicate_params.extra = nullptr;

        const auto prelude = appendLoopPrelude(*this, graph_, predicate, predicate_params, program);
        if (!prelude.succeeded()) return fail(prelude.operation, prelude.error);
        const cudaGraphNode_t initial_predicate_node = prelude.tail;

        cudaGraphNodeParams conditional_params{};
        conditional_params.type = cudaGraphNodeTypeConditional;
        conditional_params.conditional.handle = condition;
        conditional_params.conditional.type = cudaGraphCondTypeWhile;
        conditional_params.conditional.size = 1;

        cudaGraphNode_t conditional_node = nullptr;
        error = cudaGraphAddNode(
            &conditional_node,
            graph_,
            &initial_predicate_node,
            /*dependencyData=*/nullptr,
            /*numDependencies=*/1,
            &conditional_params);
        if (error != cudaSuccess)
            return fail("cudaGraphAddNode(WHILE)", error);
        if (!conditional_params.conditional.phGraph_out ||
            !conditional_params.conditional.phGraph_out[0])
        {
            LOG_ERROR("[CUDAGraphCapture] CUDA did not return a WHILE body graph");
            reset();
            return false;
        }
        CudaConditionalNodeRegistry::instance().registerNode(
            graph_,
            conditional_node,
            detail::GPUGraphNodeCategory::ConditionalWhile,
            conditional_params.conditional.phGraph_out,
            conditional_params.conditional.size);

        cudaGraph_t loop_body = conditional_params.conditional.phGraph_out[0];
        cudaGraphNode_t transaction_tail = nullptr;
        size_t conditional_fragment_count = 0;
        size_t fragment_index = 0;
        while (fragment_index < ordered_body_fragments.size())
        {
            const DeviceControlledLoopFragment &fragment =
                ordered_body_fragments[fragment_index];
            if (fragment.execution == DeviceControlledLoopFragmentExecution::CaseOfDeviceWord)
            {
                size_t group_end = fragment_index;
                while (group_end < ordered_body_fragments.size() &&
                       ordered_body_fragments[group_end].execution == fragment.execution &&
                       ordered_body_fragments[group_end].condition_word_device == fragment.condition_word_device)
                    ++group_end;
                const size_t cases = group_end - fragment_index;
                const auto appended = appendDeviceControlledCases(*this, loop_body, transaction_tail,
                    ordered_body_fragments.subspan(fragment_index, cases),
                    std::span<const CUDAGraphCapture *const>(validated_fragments.data() + fragment_index, cases));
                if (!appended.succeeded())
                    return fail(appended.operation, appended.error);
                transaction_tail = appended.tail;
                conditional_fragment_count += cases;
                fragment_index = group_end;
                continue;
            }
            if (fragment.execution == DeviceControlledLoopFragmentExecution::ExclusiveDeviceWordBranch)
            {
                size_t group_end = fragment_index;
                while (group_end < ordered_body_fragments.size() &&
                       ordered_body_fragments[group_end].execution == fragment.execution)
                    ++group_end;
                const auto count = group_end - fragment_index;
                const auto appended = appendDeviceControlledExclusiveGroup(*this, loop_body, transaction_tail,
                    ordered_body_fragments.subspan(fragment_index, count),
                    std::span<const CUDAGraphCapture *const>(validated_fragments.data() + fragment_index, count));
                if (!appended.succeeded())
                    return fail(appended.operation, appended.error);
                transaction_tail = appended.tail;
                conditional_fragment_count += count;
                fragment_index = group_end;
                continue;
            }
            if (isDeviceWordConditional(fragment.execution))
            {
                const size_t group_begin = fragment_index;
                size_t group_end = group_begin;
                while (group_end < ordered_body_fragments.size() &&
                       ordered_body_fragments[group_end].execution ==
                           fragment.execution &&
                       ordered_body_fragments[group_end].condition_word_device ==
                           fragment.condition_word_device)
                {
                    ++group_end;
                }
                const DeviceControlledFragmentAppendResult appended =
                    appendDeviceControlledWordGroup(
                        *this,
                        loop_body,
                        transaction_tail,
                        fragment,
                        std::span<const CUDAGraphCapture *const>(
                            validated_fragments.data() + group_begin,
                            group_end - group_begin));
                if (!appended.succeeded())
                    return fail(appended.operation, appended.error);
                transaction_tail = appended.tail;
                conditional_fragment_count += (group_end - group_begin);
                fragment_index = group_end;
                continue;
            }
            const CUDAGraphCapture *cuda_fragment =
                validated_fragments[fragment_index];
            const DeviceControlledFragmentAppendResult appended =
                appendDeviceControlledFragment(
                    *this, loop_body,
                    transaction_tail,
                    fragment,
                    *cuda_fragment);
            if (!appended.succeeded())
                return fail(appended.operation, appended.error);
            transaction_tail = appended.tail;
            ++fragment_index;
        }

        cudaGraphNode_t predicate_node = nullptr;
        error = cudaGraphAddKernelNode(
            &predicate_node,
            loop_body,
            &transaction_tail,
            /*numDependencies=*/1,
            &predicate_params);
        if (error != cudaSuccess)
            return fail("cudaGraphAddKernelNode(loop predicate)", error);

        const auto terminal=appendLoopEntry(*this, graph_,conditional_node,program.terminal);
        if(!terminal.succeeded())return fail(terminal.operation,terminal.error);

        size_t count = 0;
        error = cudaGraphGetNodes(graph_, nullptr, &count);
        if (error != cudaSuccess)
            return fail("cudaGraphGetNodes", error);
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("buildDeviceControlledWhileLoop");
        LOG_DEBUG("[CUDAGraphCapture] Built device-controlled WHILE graph"
                  << " parent_nodes=" << node_count_
                  << " initialization_fragments=" << program.initialization.size()
                  << " fragments=" << ordered_body_fragments.size()
                  << " conditional_fragments=" << conditional_fragment_count
                  << " transaction_nodes=" << transaction_node_count
                  << " requests=" << predicate.request_count);
        return true;
#endif
    }

    bool CUDAGraphCapture::buildDeviceControlledSelectorWhileLoop(
        const DeviceControlledLoopProgram &program,
        const DeviceControlledLoopPredicate &predicate,
        const DeviceControlledLoopSelector &selector_policy)
    {
        const auto ordered_body_fragments = program.iteration;
        if (timeline_recording_ || recording_role_ != RecordingRole::Owner)
            return false;
#if CUDART_VERSION < 12030
        (void)ordered_body_fragments;
        (void)predicate;
        (void)selector_policy;
        LOG_ERROR("[CUDAGraphCapture] Device-controlled selector/WHILE graphs require CUDA 12.3 or newer");
        return false;
#else
        if (!activateOwner("buildDeviceControlledSelectorWhileLoop"))
            return false;

        const bool shared_control_authority =
            predicate.control_rows_device ==
                selector_policy.control_rows_device &&
            predicate.control_stride == selector_policy.control_stride &&
            predicate.request_count == selector_policy.request_count &&
            predicate.healthy_index == selector_policy.healthy_index &&
            predicate.complete_index == selector_policy.complete_index;
        if (ordered_body_fragments.empty() || !predicate.valid() ||
            !selector_policy.valid() || !shared_control_authority ||
            selector_policy.maximum_selector <=
                selector_policy.minimum_selector)
        {
            LOG_ERROR("[CUDAGraphCapture] Invalid device-controlled selector/WHILE contract"
                      << " fragments=" << ordered_body_fragments.size()
                      << " predicate_valid=" << predicate.valid()
                      << " selector_valid=" << selector_policy.valid()
                      << " shared_authority=" << shared_control_authority
                      << " selector_range=["
                      << selector_policy.minimum_selector << ','
                      << selector_policy.maximum_selector << ']');
            return false;
        }

        size_t transaction_node_count = 0;
        size_t selector_gated_fragment_count = 0;
        size_t selector_group_count = 0;
        size_t device_word_fragment_count = 0;
        bool selector_region_started = false;
        bool selector_region_closed = false;
        int previous_threshold = selector_policy.minimum_selector;
        std::vector<const CUDAGraphCapture *> validated_fragments;
        validated_fragments.reserve(ordered_body_fragments.size());
        for (size_t fragment_index = 0;
             fragment_index < ordered_body_fragments.size();
             ++fragment_index)
        {
            const DeviceControlledLoopFragment &fragment =
                ordered_body_fragments[fragment_index];
            const auto *cuda_fragment =
                dynamic_cast<const CUDAGraphCapture *>(fragment.capture);
            if (!fragment.valid() || !cuda_fragment ||
                cuda_fragment == this ||
                cuda_fragment->deviceOrdinal() != device_ordinal_ ||
                !cuda_fragment->graph() ||
                cuda_fragment->nodeCount() == 0)
            {
                LOG_ERROR("[CUDAGraphCapture] Invalid selector/WHILE transaction fragment"
                          << " fragment=" << fragment_index
                          << " name="
                          << (fragment.name ? fragment.name : "<unnamed>")
                          << " execution="
                          << static_cast<int>(fragment.execution)
                          << " threshold=" << fragment.minimum_selector
                          << " backend="
                          << (fragment.capture
                                  ? fragment.capture->backendName()
                                  : "<null>")
                          << " nodes="
                          << (fragment.capture
                                  ? fragment.capture->nodeCount()
                                  : 0)
                          << " parent_device=" << device_ordinal_
                          << " fragment_device="
                          << (cuda_fragment
                                  ? cuda_fragment->deviceOrdinal()
                                  : -1));
                return false;
            }

            if (isSelectorThresholdConditional(fragment.execution))
            {
                if (selector_region_closed ||
                    fragment.minimum_selector <=
                        selector_policy.minimum_selector ||
                    fragment.minimum_selector >
                        selector_policy.maximum_selector ||
                    fragment.minimum_selector < previous_threshold)
                {
                    LOG_ERROR("[CUDAGraphCapture] Selector-gated fragments must form one monotonic region"
                              << " fragment=" << fragment_index
                              << " threshold=" << fragment.minimum_selector
                              << " previous_threshold=" << previous_threshold
                              << " region_closed=" << selector_region_closed
                              << " selector_range=["
                              << selector_policy.minimum_selector << ','
                              << selector_policy.maximum_selector << ']');
                    return false;
                }
                if (!selector_region_started ||
                    fragment.minimum_selector != previous_threshold)
                {
                    ++selector_group_count;
                }
                selector_region_started = true;
                previous_threshold = fragment.minimum_selector;
                ++selector_gated_fragment_count;
            }
            else
            {
                if (selector_region_started)
                    selector_region_closed = true;
                if (isDeviceWordConditional(fragment.execution))
                {
                    ++device_word_fragment_count;
                }
            }

            if (!validateCudaConditionalBodyFragmentGraph(
                    cuda_fragment->graph(),
                    fragment.name,
                    fragment_index,
                    "selector_linear_transaction"))
            {
                return false;
            }
            validated_fragments.push_back(cuda_fragment);
            transaction_node_count += cuda_fragment->nodeCount();
        }
        if (!selector_region_started || selector_group_count == 0)
        {
            LOG_ERROR("[CUDAGraphCapture] Selector/WHILE transaction has no selector-gated prefix groups");
            return false;
        }
        if (!validateLoopEntry(*this, program.entry) || !validateLoopEntry(*this, program.terminal) ||
            !validateLoopInitialization(*this, program.initialization))
            return false;

        reset();
        cudaError_t error = cudaGraphCreate(&graph_, 0);
        if (error != cudaSuccess)
        {
            LOG_ERROR("[CUDAGraphCapture] cudaGraphCreate failed for device selector/WHILE: "
                      << cudaGetErrorString(error));
            return false;
        }

        auto fail = [&](const char *operation, cudaError_t operation_error)
        {
            LOG_ERROR("[CUDAGraphCapture] " << operation
                      << " failed for device selector/WHILE: "
                      << cudaGetErrorString(operation_error));
            reset();
            return false;
        };

        cudaGraphConditionalHandle loop_condition = 0;
        error = cudaGraphConditionalHandleCreate(
            &loop_condition,
            graph_,
            /*defaultLaunchValue=*/0,
            cudaGraphCondAssignDefault);
        if (error != cudaSuccess)
            return fail("cudaGraphConditionalHandleCreate(WHILE)", error);

        cudaGraphConditionalHandle loop_condition_arg = loop_condition;
        const int *predicate_rows_arg = predicate.control_rows_device;
        int predicate_stride_arg = predicate.control_stride;
        int predicate_requests_arg = predicate.request_count;
        int predicate_healthy_arg = predicate.healthy_index;
        int predicate_complete_arg = predicate.complete_index;
        void *predicate_args[] = {
            &loop_condition_arg,
            &predicate_rows_arg,
            &predicate_stride_arg,
            &predicate_requests_arg,
            &predicate_healthy_arg,
            &predicate_complete_arg};

        cudaKernelNodeParams predicate_params{};
        predicate_params.func =
            reinterpret_cast<void *>(updateDeviceControlledLoopCondition);
        predicate_params.gridDim = dim3(1, 1, 1);
        predicate_params.blockDim = dim3(1, 1, 1);
        predicate_params.sharedMemBytes = 0;
        predicate_params.kernelParams = predicate_args;
        predicate_params.extra = nullptr;

        const auto prelude = appendLoopPrelude(*this, graph_, predicate, predicate_params, program);
        if (!prelude.succeeded()) return fail(prelude.operation, prelude.error);
        const cudaGraphNode_t initial_predicate_node = prelude.tail;

        cudaGraphNodeParams while_params{};
        while_params.type = cudaGraphNodeTypeConditional;
        while_params.conditional.handle = loop_condition;
        while_params.conditional.type = cudaGraphCondTypeWhile;
        while_params.conditional.size = 1;

        cudaGraphNode_t while_node = nullptr;
        error = cudaGraphAddNode(
            &while_node,
            graph_,
            &initial_predicate_node,
            /*dependencyData=*/nullptr,
            /*numDependencies=*/1,
            &while_params);
        if (error != cudaSuccess)
            return fail("cudaGraphAddNode(WHILE)", error);
        if (!while_params.conditional.phGraph_out ||
            !while_params.conditional.phGraph_out[0])
        {
            LOG_ERROR("[CUDAGraphCapture] CUDA did not return a selector/WHILE body graph");
            reset();
            return false;
        }
        CudaConditionalNodeRegistry::instance().registerNode(
            graph_,
            while_node,
            detail::GPUGraphNodeCategory::ConditionalWhile,
            while_params.conditional.phGraph_out,
            while_params.conditional.size);

        cudaGraph_t loop_body = while_params.conditional.phGraph_out[0];
        cudaGraphConditionalHandle transaction_condition = 0;
        error = cudaGraphConditionalHandleCreate(
            &transaction_condition,
            loop_body,
            /*defaultLaunchValue=*/0,
            cudaGraphCondAssignDefault);
        if (error != cudaSuccess)
        {
            return fail(
                "cudaGraphConditionalHandleCreate(selector validation IF)",
                error);
        }

        cudaGraphConditionalHandle transaction_condition_arg =
            transaction_condition;
        int *selector_rows_arg = selector_policy.control_rows_device;
        int selector_stride_arg = selector_policy.control_stride;
        int selector_requests_arg = selector_policy.request_count;
        int selector_healthy_arg = selector_policy.healthy_index;
        int selector_complete_arg = selector_policy.complete_index;
        int selector_index_arg = selector_policy.selector_index;
        int selector_error_arg = selector_policy.error_index;
        int selector_minimum_arg = selector_policy.minimum_selector;
        int selector_maximum_arg = selector_policy.maximum_selector;
        int selector_invalid_error_arg =
            selector_policy.invalid_selector_error;
        void *selector_validation_args[] = {
            &transaction_condition_arg,
            &selector_rows_arg,
            &selector_stride_arg,
            &selector_requests_arg,
            &selector_healthy_arg,
            &selector_complete_arg,
            &selector_index_arg,
            &selector_error_arg,
            &selector_minimum_arg,
            &selector_maximum_arg,
            &selector_invalid_error_arg};

        cudaKernelNodeParams selector_validation_params{};
        selector_validation_params.func = reinterpret_cast<void *>(
            updateDeviceControlledSelectorValidityCondition);
        selector_validation_params.gridDim = dim3(1, 1, 1);
        selector_validation_params.blockDim = dim3(1, 1, 1);
        selector_validation_params.sharedMemBytes = 0;
        selector_validation_params.kernelParams =
            selector_validation_args;
        selector_validation_params.extra = nullptr;

        cudaGraphNode_t selector_validation_node = nullptr;
        error = cudaGraphAddKernelNode(
            &selector_validation_node,
            loop_body,
            /*dependencies=*/nullptr,
            /*numDependencies=*/0,
            &selector_validation_params);
        if (error != cudaSuccess)
        {
            return fail(
                "cudaGraphAddKernelNode(selector validation)",
                error);
        }

        cudaGraphNodeParams transaction_if_params{};
        transaction_if_params.type = cudaGraphNodeTypeConditional;
        transaction_if_params.conditional.handle = transaction_condition;
        transaction_if_params.conditional.type = cudaGraphCondTypeIf;
        transaction_if_params.conditional.size = 1;

        cudaGraphNode_t transaction_if_node = nullptr;
        error = cudaGraphAddNode(
            &transaction_if_node,
            loop_body,
            &selector_validation_node,
            /*dependencyData=*/nullptr,
            /*numDependencies=*/1,
            &transaction_if_params);
        if (error != cudaSuccess)
            return fail("cudaGraphAddNode(selector validation IF)", error);
        if (!transaction_if_params.conditional.phGraph_out ||
            !transaction_if_params.conditional.phGraph_out[0])
        {
            LOG_ERROR("[CUDAGraphCapture] CUDA did not return the validated transaction IF body");
            reset();
            return false;
        }
        CudaConditionalNodeRegistry::instance().registerNode(
            graph_,
            transaction_if_node,
            detail::GPUGraphNodeCategory::ConditionalIf,
            transaction_if_params.conditional.phGraph_out,
            transaction_if_params.conditional.size);

        cudaGraph_t transaction_graph =
            transaction_if_params.conditional.phGraph_out[0];
        cudaGraphNode_t transaction_tail = nullptr;
        size_t fragment_index = 0;
        while (fragment_index < ordered_body_fragments.size())
        {
            const DeviceControlledLoopFragment &fragment =
                ordered_body_fragments[fragment_index];
            if (!isSelectorThresholdConditional(fragment.execution))
            {
                if (isDeviceWordConditional(fragment.execution))
                {
                    const size_t group_begin = fragment_index;
                    size_t group_end = group_begin;
                    while (group_end < ordered_body_fragments.size() &&
                           ordered_body_fragments[group_end].execution ==
                               fragment.execution &&
                           ordered_body_fragments[group_end].condition_word_device ==
                               fragment.condition_word_device)
                    {
                        ++group_end;
                    }
                    const DeviceControlledFragmentAppendResult appended =
                        appendDeviceControlledWordGroup(
                            *this,
                            transaction_graph,
                            transaction_tail,
                            fragment,
                            std::span<const CUDAGraphCapture *const>(
                                validated_fragments.data() + group_begin,
                                group_end - group_begin));
                    if (!appended.succeeded())
                        return fail(appended.operation, appended.error);
                    transaction_tail = appended.tail;
                    fragment_index = group_end;
                    continue;
                }
                const DeviceControlledFragmentAppendResult appended =
                    appendDeviceControlledFragment(
                        *this, transaction_graph,
                        transaction_tail,
                        fragment,
                        *validated_fragments[fragment_index]);
                if (!appended.succeeded())
                    return fail(appended.operation, appended.error);
                transaction_tail = appended.tail;
                ++fragment_index;
                continue;
            }

            const int threshold = fragment.minimum_selector;
            const auto group_execution = fragment.execution;
            const uint32_t *group_gate_word_arg = fragment.condition_word_device;
            const size_t group_begin = fragment_index;
            size_t group_end = group_begin;
            while (group_end < ordered_body_fragments.size() &&
                   ordered_body_fragments[group_end].execution ==
                       group_execution &&
                   ordered_body_fragments[group_end].minimum_selector ==
                       threshold &&
                   ordered_body_fragments[group_end].condition_word_device ==
                       group_gate_word_arg)
            {
                ++group_end;
            }

            cudaGraphConditionalHandle group_condition = 0;
            error = cudaGraphConditionalHandleCreate(
                &group_condition,
                transaction_graph,
                /*defaultLaunchValue=*/0,
                cudaGraphCondAssignDefault);
            if (error != cudaSuccess)
            {
                return fail(
                    "cudaGraphConditionalHandleCreate(selector threshold IF)",
                    error);
            }

            cudaGraphConditionalHandle group_condition_arg = group_condition;
            int group_threshold_arg = threshold;
            void *group_condition_args[] = {
                &group_condition_arg,
                &selector_rows_arg,
                &selector_stride_arg,
                &selector_requests_arg,
                &selector_healthy_arg,
                &selector_complete_arg,
                &selector_index_arg,
                &selector_error_arg,
                &selector_minimum_arg,
                &selector_maximum_arg,
                &selector_invalid_error_arg,
                &group_threshold_arg,
                &group_gate_word_arg};

            cudaKernelNodeParams group_condition_params{};
            group_condition_params.func = reinterpret_cast<void *>(
                updateDeviceControlledSelectorThresholdCondition);
            group_condition_params.gridDim = dim3(1, 1, 1);
            group_condition_params.blockDim = dim3(1, 1, 1);
            group_condition_params.sharedMemBytes = 0;
            group_condition_params.kernelParams = group_condition_args;
            group_condition_params.extra = nullptr;

            cudaGraphNode_t group_condition_node = nullptr;
            error = cudaGraphAddKernelNode(
                &group_condition_node,
                transaction_graph,
                transaction_tail ? &transaction_tail : nullptr,
                transaction_tail ? 1 : 0,
                &group_condition_params);
            if (error != cudaSuccess)
            {
                return fail(
                    "cudaGraphAddKernelNode(selector threshold)",
                    error);
            }

            cudaGraphNodeParams group_if_params{};
            group_if_params.type = cudaGraphNodeTypeConditional;
            group_if_params.conditional.handle = group_condition;
            group_if_params.conditional.type = cudaGraphCondTypeIf;
            group_if_params.conditional.size = 1;

            cudaGraphNode_t group_if_node = nullptr;
            error = cudaGraphAddNode(
                &group_if_node,
                transaction_graph,
                &group_condition_node,
                /*dependencyData=*/nullptr,
                /*numDependencies=*/1,
                &group_if_params);
            if (error != cudaSuccess)
                return fail("cudaGraphAddNode(selector threshold IF)", error);
            if (!group_if_params.conditional.phGraph_out ||
                !group_if_params.conditional.phGraph_out[0])
            {
                LOG_ERROR("[CUDAGraphCapture] CUDA did not return a selector threshold IF body");
                reset();
                return false;
            }
            CudaConditionalNodeRegistry::instance().registerNode(
                graph_,
                group_if_node,
                detail::GPUGraphNodeCategory::ConditionalIf,
                group_if_params.conditional.phGraph_out,
                group_if_params.conditional.size);

            cudaGraph_t group_graph =
                group_if_params.conditional.phGraph_out[0];
            cudaGraphNode_t group_tail = nullptr;
            for (size_t grouped = group_begin;
                 grouped < group_end;
                 ++grouped)
            {
                cudaGraphNode_t child_node = nullptr;
                error = importKernelLaunchTemplate(
                    &child_node,
                    group_graph,
                    group_tail ? &group_tail : nullptr,
                    group_tail ? 1 : 0,
                    *validated_fragments[grouped]);
                if (error != cudaSuccess)
                {
                    return fail(
                        "cudaGraphAddChildGraphNode(selector threshold group)",
                        error);
                }
                group_tail = child_node;
            }

            transaction_tail = group_if_node;
            fragment_index = group_end;
        }

        cudaGraphNode_t predicate_node = nullptr;
        error = cudaGraphAddKernelNode(
            &predicate_node,
            loop_body,
            &transaction_if_node,
            /*numDependencies=*/1,
            &predicate_params);
        if (error != cudaSuccess)
            return fail("cudaGraphAddKernelNode(loop predicate)", error);

        const auto terminal=appendLoopEntry(*this, graph_,while_node,program.terminal);
        if(!terminal.succeeded())return fail(terminal.operation,terminal.error);

        size_t count = 0;
        error = cudaGraphGetNodes(graph_, nullptr, &count);
        if (error != cudaSuccess)
            return fail("cudaGraphGetNodes", error);
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("buildDeviceControlledSelectorWhileLoop");
        LOG_DEBUG("[CUDAGraphCapture] Built device-controlled selector/WHILE graph"
                  << " parent_nodes=" << node_count_
                  << " fragments=" << ordered_body_fragments.size()
                  << " selector_gated_fragments="
                  << selector_gated_fragment_count
                  << " selector_groups=" << selector_group_count
                  << " device_word_fragments="
                  << device_word_fragment_count
                  << " selector_range=["
                  << selector_policy.minimum_selector << ','
                  << selector_policy.maximum_selector << ']'
                  << " transaction_nodes=" << transaction_node_count
                  << " requests=" << predicate.request_count);
        return transaction_tail != nullptr;
#endif
    }
    GraphUpdateResult CUDAGraphCapture::tryUpdate()
    {
        if (!supportsExecutableUpdate())
            return GraphUpdateResult::Failed;
        if (!activateOwner("tryUpdate"))
            return GraphUpdateResult::Failed;

        if (!exec_ || !graph_)
        {
            return GraphUpdateResult::Failed;
        }

        // Enforce Layer-1 compute-node budget before transplanting into executable.
        (void)enforceComputeNodeBudgetOrReset("tryUpdate");

        // Use 4-arg version with cudaGraphExecUpdateResult for CUDA 10-12 compatibility
        cudaGraphExecUpdateResult update_result = cudaGraphExecUpdateError;
        cudaError_t err = cudaGraphExecUpdate(exec_, graph_, nullptr, &update_result);

        if (err == cudaSuccess && update_result == cudaGraphExecUpdateSuccess)
        {
            LOG_TRACE("[CUDAGraphCapture] Graph executable updated in-place");
            return GraphUpdateResult::Success;
        }

        if (update_result == cudaGraphExecUpdateErrorTopologyChanged ||
            update_result == cudaGraphExecUpdateErrorNodeTypeChanged ||
            update_result == cudaGraphExecUpdateErrorNotSupported)
        {
            LOG_WARN("[CUDAGraphCapture] Graph update needs reinstantiation: result="
                     << static_cast<int>(update_result));
            return GraphUpdateResult::NeedsReinstantiate;
        }

        LOG_WARN("[CUDAGraphCapture] Graph update failed: " << cudaGetErrorString(err)
                                                            << " result=" << static_cast<int>(update_result));
        return GraphUpdateResult::Failed;
    }

    bool CUDAGraphCapture::hasExecutable() const
    {
        return exec_ != nullptr;
    }

    size_t CUDAGraphCapture::nodeCount() const
    {
        return node_count_;
    }

    bool CUDAGraphCapture::inspectFlatGraphStructure(const GPUFlatGraphLimits& limits,
        std::span<std::byte> scratch,GPUFlatGraphStructure& observed,std::string* error)const
    {
        observed={};if(error)error->clear();
        if(!activateOwner("inspectFlatGraphStructure") || !graph_){
            if(error)*error="Flat graph inspection lost its original backend owner/definition";
            return false;
        }
        struct API {
            using Node=cudaGraphNode_t;
            cudaGraph_t graph;
            bool nodes(Node* values,std::size_t* count){return cudaGraphGetNodes(graph,values,count)==cudaSuccess;}
            bool edges(Node* from,Node* to,std::size_t* count){return cudaGraphGetEdges(graph,from,to,nullptr,count)==cudaSuccess;}
            bool kind(Node node,GPUFlatGraphNodeKind& value){
                cudaGraphNodeType native;
                if(cudaGraphNodeGetType(node,&native)!=cudaSuccess)return false;
                switch(native){
                case cudaGraphNodeTypeKernel:value=GPUFlatGraphNodeKind::Kernel;return true;
                case cudaGraphNodeTypeMemcpy:value=GPUFlatGraphNodeKind::Copy;return true;
                case cudaGraphNodeTypeMemset:value=GPUFlatGraphNodeKind::Set;return true;
                case cudaGraphNodeTypeEmpty:value=GPUFlatGraphNodeKind::Empty;return true;
                case cudaGraphNodeTypeWaitEvent:value=GPUFlatGraphNodeKind::EventWait;return true;
                case cudaGraphNodeTypeEventRecord:value=GPUFlatGraphNodeKind::EventRecord;return true;
                default:return false;
                }
            }
        } api{graph_};
        return detail::inspectFlatGraph(api,limits,scratch,observed,error);
    }

    bool CUDAGraphCapture::validateFlatHelperNodeKinds(std::string *error) const
    {
        const auto fail = [&](const std::string &detail)
        {
            if (error)
                *error = "CUDA bounded helper shape: " + detail;
            return false;
        };
        if (!activateOwner("validateFlatHelperNodeKinds") || !graph_)
            return fail("missing owner or native graph");
        size_t count = 0u;
        auto status = cudaGraphGetNodes(graph_, nullptr, &count);
        if (status != cudaSuccess)
            return fail(cudaGetErrorString(status));
        if (count != nodeCount() || count == 0u ||
            count > GPUGraphMemoryContract::kBoundedFlatHelperMaxNodes)
            return fail("helper must own one complete bounded native graph");
        // Inspect only node kinds: resolving kernel symbols/occupancy here
        // would turn a tiny setup guard into unnecessary profiler work.
        std::array<cudaGraphNode_t, GPUGraphMemoryContract::kBoundedFlatHelperMaxNodes> nodes{};
        status = cudaGraphGetNodes(graph_, nodes.data(), &count);
        if (status != cudaSuccess)
            return fail(cudaGetErrorString(status));
        for (size_t index = 0; index < count; ++index)
        {
            cudaGraphNodeType kind;
            status = cudaGraphNodeGetType(nodes[index], &kind);
            if (status != cudaSuccess)
                return fail(cudaGetErrorString(status));
            if (kind != cudaGraphNodeTypeKernel && kind != cudaGraphNodeTypeMemcpy &&
                kind != cudaGraphNodeTypeMemset)
                return fail("forbidden nested/control node at index=" + std::to_string(index) +
                            " kind=" + std::to_string(static_cast<int>(kind)));
        }
        return true;
    }

    bool CUDAGraphCapture::inspectKernelNodes(
        std::vector<GPUGraphKernelNodeInfo> &kernel_nodes,
        std::string *error) const
    {
        kernel_nodes.clear();
        if (error)
            error->clear();
        if (!activateOwner("inspect kernel nodes"))
        {
            if (error)
                *error = "failed to activate the CUDA graph owner device";
            return false;
        }
        if (graph_ == nullptr)
        {
            if (error)
                *error = "cannot inspect CUDA kernel nodes without a captured graph";
            return false;
        }

        std::string inspection_error;
        if (!inspectCudaKernelNodesRecursive(
                reinterpret_cast<CUgraph>(graph_),
                "root",
                0,
                kernel_nodes,
                inspection_error,
                recording_role_ == RecordingRole::Fragment ? &fragment_nodes_ : nullptr))
        {
            kernel_nodes.clear();
            if (error)
                *error = std::move(inspection_error);
            return false;
        }
        return true;
    }

    void CUDAGraphCapture::destroyOrderedTimelineTimingEvents() noexcept
    {
        for (auto &timing : ordered_timeline_timing_events_)
        {
            if (timing.start)
                CUDA_WARN_IF_FAIL(cudaEventDestroy(timing.start));
            if (timing.stop)
                CUDA_WARN_IF_FAIL(cudaEventDestroy(timing.stop));
            timing.start = nullptr;
            timing.stop = nullptr;
        }
        ordered_timeline_timing_events_.clear();
        ordered_timeline_timing_pending_ = false;
    }

    /**
     * @brief Destroy original native handles before clearing ownership/accounting state.
     * @note Failed activation or native teardown is fatal: returning would let an
     * enclosing PMA retirement owner falsely publish successful handle destruction.
     */
    void CUDAGraphCapture::reset()
    {
        definition_scope_.reset();
        fragment_frontiers_.clear();
        if (native_capture_active_)
        {
            // Invalidated capture still must leave native capture before its
            // side streams may be used by a different submission owner. Abort
            // directly instead of calling endCapture() so teardown never throws.
            if (!activateOwner("abortCapture"))
                std::terminate();
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(stream_, &abandoned);
            releaseNativeCaptureSubmission();
            if (abandoned && (!timeline_recording_ || abandoned != graph_))
            {
                CudaConditionalNodeRegistry::instance().unregisterGraph(abandoned);
                if (cudaGraphDestroy(abandoned) != cudaSuccess)
                    std::terminate();
            }
            if (native_capture_active_)
                std::terminate();
        }
        if ((exec_ || graph_) && device_ordinal_ >= 0)
        {
            if(cudaSetDevice(device_ordinal_)!=cudaSuccess) {
                LOG_ERROR("[CUDAGraphCapture] Cannot activate original graph owner before teardown");
                std::terminate();
            }
        }
        if (exec_)
        {
            if(cudaGraphExecDestroy(exec_)!=cudaSuccess) {
                LOG_ERROR("[CUDAGraphCapture] Native executable teardown failed before handle/accounting release");
                std::terminate();
            }
            exec_ = nullptr;
        }
        resident_memory_bytes_ = 0u;
        if (graph_)
        {
            if (!timeline_recording_)
            {
                CudaConditionalNodeRegistry::instance().unregisterGraph(graph_);
                if (cudaGraphDestroy(graph_)!=cudaSuccess) {
                    LOG_ERROR("[CUDAGraphCapture] Native graph teardown failed before handle/accounting release");
                    std::terminate();
                }
            }
            graph_ = nullptr;
        }
        // Invalidating the owner revokes any surviving fragment views. Their
        // shared definition remains alive only for safe diagnostic destruction.
        if (timeline_recording_ && recording_role_ == RecordingRole::Owner)
            timeline_recording_->state = OrderedTimelineRecording::State::Failed;
        timeline_recording_.reset();
        deferred_launches_.clear();
        lowered_live_launch_sites_ = 0u;
        definition_consumed_ = false;
        fragment_nodes_.clear();
        fragment_entry_ = nullptr;
        fragment_exit_ = nullptr;
        fragment_state_ = FragmentState::Unrecorded;
        destroyOrderedTimelineTimingEvents();
        node_count_ = 0;
        compute_node_count_ = 0u;
    }

} // namespace llaminar2

#endif // HAVE_CUDA
