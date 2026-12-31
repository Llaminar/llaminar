/**
 * @file UPIBackend.cpp
 * @brief UPI-based collective backend implementation
 *
 * Implements cross-socket CPU tensor parallelism using MPI over UPI.
 * Uses domain-specific MPI communicators for isolated collective operations.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include "UPIBackend.h"
#include "../CollectiveTimeoutPolicy.h"
#include "../../models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "../../utils/DebugEnv.h"
#include "../../utils/Logger.h"
#include "../../utils/NodeTopology.h"
#include "../../utils/OpenMPUtils.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2
{
    namespace
    {
        // Distinct private tag blocks on p2p_comm_ (duplicated from domain_comm_)
        // so 2-rank full-duplex P2P collectives and pipelined chunks never collide.
        constexpr int kTagAllreduce2Rank = 1000;
        constexpr int kTagAllgather2Rank = 1100;
        constexpr int kTagAllgatherv2Rank = 1200;
        constexpr int kTagReduceScatter2Rank = 1300;
        constexpr int kTagReduceScatterRowSlice2Rank = 1400;
        constexpr int kTagBroadcast2Rank = 1500;
        constexpr size_t kStripeThresholdBytes = 2u * 1024u * 1024u;
        constexpr size_t kStripeChunkBytes = 1024u * 1024u;
        constexpr size_t kStripeBatchChunks = 8u;

        bool waitForCollectiveRequests(
            MPI_Request *requests,
            int request_count,
            int timeout_ms,
            const std::string &operation,
            int domain_rank,
            int domain_size,
            size_t count,
            std::string &last_error)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            int complete = 0;
            int result = MPI_SUCCESS;
            while (!complete)
            {
                result = MPI_Testall(request_count, requests, &complete, MPI_STATUSES_IGNORE);
                if (result != MPI_SUCCESS || complete)
                    break;

                if (std::chrono::steady_clock::now() >= deadline)
                {
                    last_error = operation + " timed out after " + std::to_string(timeout_ms) +
                                 "ms on domain rank " + std::to_string(domain_rank) +
                                 "/" + std::to_string(domain_size) +
                                 " (count=" + std::to_string(count) + ")";
                    LOG_ERROR("UPICollectiveBackend - " << last_error
                              << "; aborting MPI job to avoid rank desynchronization");
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return false;
                }
            }

            if (result != MPI_SUCCESS)
            {
                last_error = operation + " failed with code " + std::to_string(result);
                LOG_ERROR("UPICollectiveBackend - " << last_error);
                return false;
            }

            return true;
        }

        constexpr int kMaxDirectP2PRanks = 4;

        /**
         * @brief Full-duplex 1-hop all-to-all byte exchange for 2..4 ranks with 1 MiB pipelining.
         *
         * Payloads <= 2 MiB fit comfortably inside Linux's default 4 MiB tcp_wmem
         * autotuning ceiling and complete in one eager burst. Payloads > 2 MiB
         * (e.g. 4 MiB M=512 FP32 AllReduces) would otherwise exceed tcp_wmem in a
         * single send and stall OpenMPI's single-threaded TCP progress loop; posting
         * concurrent 1 MiB eager fragments keeps every peer link draining at wire
         * speed and finishes in a single cross-host RTT for P in {2, 3, 4}.
         */
        bool exchangeSmallRankPipelinedBytes(
            const void *send_buf,
            const std::array<uint8_t *, kMaxDirectP2PRanks> &peer_recv_ptrs,
            size_t total_bytes,
            int domain_rank,
            int domain_size,
            int base_tag,
            MPI_Comm comm,
            int timeout_ms,
            const std::string &operation,
            size_t logical_count,
            std::string &last_error)
        {
            const auto *src = static_cast<const uint8_t *>(send_buf);
            if (total_bytes <= kStripeThresholdBytes)
            {
                std::array<MPI_Request, 2u * static_cast<size_t>(kMaxDirectP2PRanks)> reqs{};
                int req_count = 0;
                for (int peer = 0; peer < domain_size; ++peer)
                {
                    if (peer == domain_rank)
                        continue;
                    const int r_rc = MPI_Irecv(
                        peer_recv_ptrs[static_cast<size_t>(peer)],
                        static_cast<int>(total_bytes),
                        MPI_BYTE, peer, base_tag, comm, &reqs[req_count++]);
                    const int s_rc = (r_rc == MPI_SUCCESS)
                        ? MPI_Isend(src, static_cast<int>(total_bytes), MPI_BYTE, peer, base_tag, comm, &reqs[req_count++])
                        : r_rc;
                    if (r_rc != MPI_SUCCESS || s_rc != MPI_SUCCESS)
                    {
                        last_error = operation + " failed with code " + std::to_string(r_rc != MPI_SUCCESS ? r_rc : s_rc);
                        LOG_ERROR("UPICollectiveBackend - " << last_error);
                        return false;
                    }
                }
                return waitForCollectiveRequests(
                    reqs.data(), req_count, timeout_ms, operation, domain_rank, domain_size, logical_count, last_error);
            }

            std::vector<MPI_Request> reqs;
            reqs.reserve(2u * static_cast<size_t>(domain_size - 1) * kStripeBatchChunks);
            size_t offset = 0;
            while (offset < total_bytes)
            {
                reqs.clear();
                for (size_t c = 0; c < kStripeBatchChunks && offset < total_bytes; ++c)
                {
                    const size_t chunk = std::min(kStripeChunkBytes, total_bytes - offset);
                    const int tag = base_tag + static_cast<int>(c);
                    for (int peer = 0; peer < domain_size; ++peer)
                    {
                        if (peer == domain_rank)
                            continue;
                        MPI_Request r_req = MPI_REQUEST_NULL;
                        MPI_Request s_req = MPI_REQUEST_NULL;
                        const int r_rc = MPI_Irecv(
                            peer_recv_ptrs[static_cast<size_t>(peer)] + offset,
                            static_cast<int>(chunk), MPI_BYTE, peer, tag, comm, &r_req);
                        const int s_rc = (r_rc == MPI_SUCCESS)
                            ? MPI_Isend(src + offset, static_cast<int>(chunk), MPI_BYTE, peer, tag, comm, &s_req)
                            : r_rc;
                        if (r_rc != MPI_SUCCESS || s_rc != MPI_SUCCESS)
                        {
                            last_error = operation + " pipelined chunk failed with code " +
                                         std::to_string(r_rc != MPI_SUCCESS ? r_rc : s_rc);
                            LOG_ERROR("UPICollectiveBackend - " << last_error);
                            return false;
                        }
                        reqs.push_back(r_req);
                        reqs.push_back(s_req);
                    }
                    offset += chunk;
                }
                if (!waitForCollectiveRequests(
                        reqs.data(), static_cast<int>(reqs.size()), timeout_ms, operation,
                        domain_rank, domain_size, logical_count, last_error))
                {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Single-pass, aliasing-safe, rank-ordered FP32 SIMD reduction for 2..4 ranks.
         *
         * Loads all P input lanes into registers before writing dst[i], so dst may safely
         * alias any rank_ptrs[r] (including r >= 2) while eliminating extra DRAM passes.
         * Always evaluates op(...op(rank0, rank1)..., rank_{P-1}) in strict ascending rank
         * order so bit-exact 0-ULP IEEE-754 parity holds across every rank.
         */
        void reduceSmallRankFloatOrderedRange(
            float *dst,
            const std::array<const float *, kMaxDirectP2PRanks> &rank_ptrs,
            int domain_size,
            size_t begin,
            size_t len,
            CollectiveOp op) noexcept
        {
            float *out = dst + begin;
            const float *r0 = rank_ptrs[0] + begin;
            const float *r1 = rank_ptrs[1] + begin;
            const float *r2 = (domain_size >= 3) ? (rank_ptrs[2] + begin) : nullptr;
            const float *r3 = (domain_size >= 4) ? (rank_ptrs[3] + begin) : nullptr;

            auto scalarOp = [&](float a, float b) noexcept -> float {
                if (op == CollectiveOp::ALLREDUCE_SUM)
                    return a + b;
                if (op == CollectiveOp::ALLREDUCE_MAX)
                    return (a > b) ? a : b;
                return (a < b) ? a : b;
            };

            size_t i = 0;
#if defined(__AVX512F__)
            auto vecOp512 = [&](__m512 a, __m512 b) noexcept -> __m512 {
                if (op == CollectiveOp::ALLREDUCE_SUM)
                    return _mm512_add_ps(a, b);
                if (op == CollectiveOp::ALLREDUCE_MAX)
                    return _mm512_max_ps(a, b);
                return _mm512_min_ps(a, b);
            };
            if (domain_size == 2)
            {
                for (; i + 16u <= len; i += 16u)
                {
                    const __m512 v0 = _mm512_loadu_ps(r0 + i);
                    const __m512 v1 = _mm512_loadu_ps(r1 + i);
                    _mm512_storeu_ps(out + i, vecOp512(v0, v1));
                }
            }
            else if (domain_size == 3)
            {
                for (; i + 16u <= len; i += 16u)
                {
                    const __m512 v0 = _mm512_loadu_ps(r0 + i);
                    const __m512 v1 = _mm512_loadu_ps(r1 + i);
                    const __m512 v2 = _mm512_loadu_ps(r2 + i);
                    _mm512_storeu_ps(out + i, vecOp512(vecOp512(v0, v1), v2));
                }
            }
            else if (domain_size == 4)
            {
                for (; i + 16u <= len; i += 16u)
                {
                    const __m512 v0 = _mm512_loadu_ps(r0 + i);
                    const __m512 v1 = _mm512_loadu_ps(r1 + i);
                    const __m512 v2 = _mm512_loadu_ps(r2 + i);
                    const __m512 v3 = _mm512_loadu_ps(r3 + i);
                    _mm512_storeu_ps(out + i, vecOp512(vecOp512(vecOp512(v0, v1), v2), v3));
                }
            }
#elif defined(__AVX2__)
            auto vecOp256 = [&](__m256 a, __m256 b) noexcept -> __m256 {
                if (op == CollectiveOp::ALLREDUCE_SUM)
                    return _mm256_add_ps(a, b);
                if (op == CollectiveOp::ALLREDUCE_MAX)
                    return _mm256_max_ps(a, b);
                return _mm256_min_ps(a, b);
            };
            if (domain_size == 2)
            {
                for (; i + 8u <= len; i += 8u)
                {
                    const __m256 v0 = _mm256_loadu_ps(r0 + i);
                    const __m256 v1 = _mm256_loadu_ps(r1 + i);
                    _mm256_storeu_ps(out + i, vecOp256(v0, v1));
                }
            }
            else if (domain_size == 3)
            {
                for (; i + 8u <= len; i += 8u)
                {
                    const __m256 v0 = _mm256_loadu_ps(r0 + i);
                    const __m256 v1 = _mm256_loadu_ps(r1 + i);
                    const __m256 v2 = _mm256_loadu_ps(r2 + i);
                    _mm256_storeu_ps(out + i, vecOp256(vecOp256(v0, v1), v2));
                }
            }
            else if (domain_size == 4)
            {
                for (; i + 8u <= len; i += 8u)
                {
                    const __m256 v0 = _mm256_loadu_ps(r0 + i);
                    const __m256 v1 = _mm256_loadu_ps(r1 + i);
                    const __m256 v2 = _mm256_loadu_ps(r2 + i);
                    const __m256 v3 = _mm256_loadu_ps(r3 + i);
                    _mm256_storeu_ps(out + i, vecOp256(vecOp256(vecOp256(v0, v1), v2), v3));
                }
            }
#endif
            for (; i < len; ++i)
            {
                float acc = scalarOp(r0[i], r1[i]);
                if (domain_size >= 3)
                    acc = scalarOp(acc, r2[i]);
                if (domain_size >= 4)
                    acc = scalarOp(acc, r3[i]);
                out[i] = acc;
            }
        }

        /**
         * @brief Deterministic rank-ordered FP32 reduction for 2..4 ranks (0-ULP rank agreement).
         */
        void reduceSmallRankFloatOrdered(
            float *dst,
            const std::array<const float *, kMaxDirectP2PRanks> &rank_ptrs,
            int domain_size,
            size_t count,
            CollectiveOp op) noexcept
        {
#ifdef _OPENMP
            if (count >= 65536u && !omp_in_parallel())
            {
                const int nthreads = omp_get_max_threads();
                if (nthreads > 1)
                {
                    ::llaminar::v2::noteOpenMPTeamFork();
                    #pragma omp parallel num_threads(nthreads)
                    {
                        const int tid = omp_get_thread_num();
                        const int nt = omp_get_num_threads();
                        const size_t begin = (count * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                        const size_t end = (count * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                        if (end > begin)
                            reduceSmallRankFloatOrderedRange(dst, rank_ptrs, domain_size, begin, end - begin, op);
                    }
                    return;
                }
            }
#endif
            reduceSmallRankFloatOrderedRange(dst, rank_ptrs, domain_size, 0u, count, op);
        }

        size_t collectiveElementBytes(CollectiveDataType dtype) noexcept
        {
            switch (dtype)
            {
            case CollectiveDataType::FLOAT32:
            case CollectiveDataType::INT32:
                return 4u;
            case CollectiveDataType::FLOAT16:
            case CollectiveDataType::BFLOAT16:
                return 2u;
            case CollectiveDataType::INT8:
                return 1u;
            default:
                return 4u;
            }
        }

        /**
         * @brief Drive one nonblocking MPI collective to completion with a fatal timeout.
         *
         * Open MPI's segmented collective algorithms may advance only a bounded
         * amount of work on each `MPI_Test()` call when no asynchronous progress
         * thread is enabled.  The inference thread must therefore keep calling
         * `MPI_Test()` continuously.  Sleeping between calls does not merely save
         * CPU time: it throttles protocol progress and can add one sleep interval
         * for every transport segment.  At the Qwen3.6-35B prefill geometry that
         * turned a roughly two-millisecond same-node allreduce into an 84 ms one.
         *
         * The caller is synchronously waiting for this collective before it can
         * execute the dependent graph stage, so active progress is the economical
         * use of the rank's orchestration thread.  The deadline remains mandatory;
         * a timed-out request leaves collective ordering indeterminate and aborts
         * the entire MPI job rather than permitting inference to continue.
         *
         * @param request Live nonblocking MPI request owned by the caller.
         * @param timeout_ms Positive fatal timeout in milliseconds.
         * @param operation Human-readable MPI operation name for diagnostics.
         * @param domain_rank Rank within the collective's domain communicator.
         * @param domain_size Number of ranks in the collective domain.
         * @param count Number of logical elements in the operation payload.
         * @param last_error Destination for a precise failure diagnostic.
         * @return true when MPI completed the request successfully; false only
         *         for an MPI error. A timeout terminates the MPI job.
         */
        bool waitForCollectiveRequest(
            MPI_Request &request,
            int timeout_ms,
            const std::string &operation,
            int domain_rank,
            int domain_size,
            size_t count,
            std::string &last_error)
        {
            return waitForCollectiveRequests(
                &request, 1, timeout_ms, operation, domain_rank, domain_size, count, last_error);
        }
    } // namespace

    // =============================================================================
    // Constructor / Destructor
    // =============================================================================

    UPICollectiveBackend::UPICollectiveBackend(MPI_Comm domain_comm,
                                               const NodeTopology *topology)
        : domain_comm_(domain_comm), domain_rank_(-1), domain_size_(0), bandwidth_gbps_(estimateBandwidth(topology))
    {
        if (domain_comm_ != MPI_COMM_NULL)
        {
            MPI_Comm_rank(domain_comm_, &domain_rank_);
            MPI_Comm_size(domain_comm_, &domain_size_);

            if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks)
            {
                if (MPI_Comm_dup(domain_comm_, &p2p_comm_) != MPI_SUCCESS)
                    p2p_comm_ = MPI_COMM_NULL;
            }

            LOG_DEBUG("UPICollectiveBackend: Created with domain_rank=" << domain_rank_
                                                                        << ", domain_size=" << domain_size_
                                                                        << ", p2p_fast_path=" << (p2p_comm_ != MPI_COMM_NULL ? "enabled" : "disabled")
                                                                        << ", estimated_bandwidth=" << bandwidth_gbps_ << " GB/s");
        }
        else
        {
            LOG_WARN("UPICollectiveBackend: Created with MPI_COMM_NULL communicator");
        }
    }

    UPICollectiveBackend::~UPICollectiveBackend()
    {
        shutdown();
        if (p2p_comm_ != MPI_COMM_NULL)
        {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized)
                MPI_Comm_free(&p2p_comm_);
            p2p_comm_ = MPI_COMM_NULL;
        }
        // NOTE: We do NOT free domain_comm_ here - the caller owns it
        // (typically TPDomainBuilder or similar creates and manages the communicator)
    }

    // =============================================================================
    // Capability Queries
    // =============================================================================

    bool UPICollectiveBackend::supportsDevice(DeviceType type) const
    {
        // UPI operates on host memory only - CPU is directly supported
        return type == DeviceType::CPU;
    }

    bool UPICollectiveBackend::supportsDirectTransfer(DeviceId src, DeviceId dst) const
    {
        // UPI can only directly transfer between CPU buffers
        // Both should ideally be NUMA-local for optimal performance
        return src.type == DeviceType::CPU && dst.type == DeviceType::CPU;
    }

    bool UPICollectiveBackend::isAvailable() const
    {
        // Available if we have a valid communicator with at least 1 rank
        return domain_comm_ != MPI_COMM_NULL && domain_size_ > 0;
    }

    // =============================================================================
    // Lifecycle
    // =============================================================================

    bool UPICollectiveBackend::initialize(const DeviceGroup &group)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "Cannot initialize UPI backend with null communicator";
            LOG_ERROR("UPICollectiveBackend::initialize - " << last_error_);
            return false;
        }

        // Validate group scope - UPI is used for LOCAL scope (same node, cross-socket)
        if (group.scope != CollectiveScope::LOCAL)
        {
            LOG_WARN("UPICollectiveBackend: Expected LOCAL scope for cross-socket CPU TP, got "
                     << (group.scope == CollectiveScope::GLOBAL ? "GLOBAL" : "unknown"));
        }

        group_ = group;
        initialized_ = true;

        LOG_DEBUG("UPICollectiveBackend initialized for group '" << group.name
                                                                 << "' with " << domain_size_ << " ranks over UPI");

        return true;
    }

    bool UPICollectiveBackend::isInitialized() const
    {
        return initialized_;
    }

    void UPICollectiveBackend::shutdown()
    {
        if (initialized_)
        {
            LOG_DEBUG("UPICollectiveBackend shutdown");
        }
        initialized_ = false;
        // NOTE: We do NOT free domain_comm_ - caller owns it
    }

    // =============================================================================
    // Collective Operations
    // =============================================================================

    bool UPICollectiveBackend::allreduce(
        void *buffer,
        size_t count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }

        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }

        if (count == 0 || domain_size_ <= 1)
            return true;

        // FP16/BF16 reductions require special handling — MPI has no native
        // half-precision reduction ops. Use allgather + local FP32 reduce.
        if ((dtype == CollectiveDataType::FLOAT16 || dtype == CollectiveDataType::BFLOAT16) &&
            (op == CollectiveOp::ALLREDUCE_SUM || op == CollectiveOp::ALLREDUCE_MAX || op == CollectiveOp::ALLREDUCE_MIN))
        {
            return allreduceHalfPrecision(buffer, count, dtype, op);
        }

        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);

        // Small-rank (2..4) full-duplex 1-hop exchange + deterministic rank-ordered
        // SIMD reduction. Completes in a single cross-host RTT instead of multi-hop
        // MPI_Iallreduce trees while preserving 0-ULP bit-exact rank agreement
        // (evaluating op(...op(rank0, rank1)..., rank_{P-1}) identically on every rank).
        if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks && p2p_comm_ != MPI_COMM_NULL &&
            dtype == CollectiveDataType::FLOAT32 &&
            (op == CollectiveOp::ALLREDUCE_SUM || op == CollectiveOp::ALLREDUCE_MAX || op == CollectiveOp::ALLREDUCE_MIN) &&
            count <= static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(float))
        {
            const size_t num_peers = static_cast<size_t>(domain_size_ - 1);
            const size_t required_scratch = num_peers * count;
            if (peer_recv_scratch_.size() < required_scratch)
                peer_recv_scratch_.resize(required_scratch);
            float *local = static_cast<float *>(buffer);
            std::array<uint8_t *, kMaxDirectP2PRanks> peer_recv_ptrs{};
            std::array<const float *, kMaxDirectP2PRanks> rank_ptrs{};
            size_t slot = 0;
            for (int r = 0; r < domain_size_; ++r)
            {
                if (r == domain_rank_)
                {
                    rank_ptrs[static_cast<size_t>(r)] = local;
                }
                else
                {
                    float *peer_slot = peer_recv_scratch_.data() + slot * count;
                    peer_recv_ptrs[static_cast<size_t>(r)] = reinterpret_cast<uint8_t *>(peer_slot);
                    rank_ptrs[static_cast<size_t>(r)] = peer_slot;
                    ++slot;
                }
            }
            if (!exchangeSmallRankPipelinedBytes(
                    local, peer_recv_ptrs, count * sizeof(float), domain_rank_, domain_size_,
                    kTagAllreduce2Rank, p2p_comm_, timeout_ms, "MPI_Irecv/Isend(allreduce_p2p)",
                    count, last_error_))
            {
                return false;
            }
            reduceSmallRankFloatOrdered(local, rank_ptrs, domain_size_, count, op);
            return true;
        }

        MPI_Datatype mpi_dtype = toMPIDatatype(dtype);
        MPI_Op mpi_op = toMPIOp(op);

        int result = MPI_SUCCESS;
        MPI_Request request = MPI_REQUEST_NULL;
        result = MPI_Iallreduce(
            MPI_IN_PLACE,
            buffer,
            static_cast<int>(count),
            mpi_dtype,
            mpi_op,
            domain_comm_,
            &request);
        if (result == MPI_SUCCESS &&
            !waitForCollectiveRequest(request,
                                      timeout_ms,
                                      "MPI_Iallreduce",
                                      domain_rank_,
                                      domain_size_,
                                      count,
                                      last_error_))
        {
            return false;
        }

        if (result != MPI_SUCCESS)
        {
            last_error_ = "MPI_Allreduce failed with code " + std::to_string(result);
            LOG_ERROR("UPICollectiveBackend::allreduce - " << last_error_);
            return false;
        }

        return true;
    }

    bool UPICollectiveBackend::allgather(
        const void *send_buf,
        void *recv_buf,
        size_t send_count,
        CollectiveDataType dtype)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }

        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }

        if (send_count == 0)
            return true;

        MPI_Datatype mpi_dtype = toMPIDatatype(dtype);

        if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks && p2p_comm_ != MPI_COMM_NULL)
        {
            const size_t elem_bytes = collectiveElementBytes(dtype);
            if (send_count <= static_cast<size_t>(std::numeric_limits<int>::max()) / elem_bytes)
            {
                const size_t slice_bytes = send_count * elem_bytes;
                auto *recv_bytes = static_cast<uint8_t *>(recv_buf);
                uint8_t *my_dst = recv_bytes + static_cast<size_t>(domain_rank_) * slice_bytes;
                std::array<uint8_t *, kMaxDirectP2PRanks> peer_recv_ptrs{};
                for (int r = 0; r < domain_size_; ++r)
                {
                    if (r != domain_rank_)
                        peer_recv_ptrs[static_cast<size_t>(r)] = recv_bytes + static_cast<size_t>(r) * slice_bytes;
                }
                const int timeout_ms =
                    collective_timeout_policy::effectiveCollectTimeoutMs(
                        debugEnv().tp_collect_timeout_ms);
                if (!exchangeSmallRankPipelinedBytes(
                        send_buf, peer_recv_ptrs, slice_bytes, domain_rank_, domain_size_,
                        kTagAllgather2Rank, p2p_comm_, timeout_ms, "MPI_Irecv/Isend(allgather_p2p)",
                        send_count, last_error_))
                {
                    return false;
                }
                if (send_buf != my_dst)
                    std::memmove(my_dst, send_buf, slice_bytes);
                return true;
            }
        }

        int result = MPI_Allgather(
            send_buf,
            static_cast<int>(send_count),
            mpi_dtype,
            recv_buf,
            static_cast<int>(send_count),
            mpi_dtype,
            domain_comm_);

        if (result != MPI_SUCCESS)
        {
            last_error_ = "MPI_Allgather failed with code " + std::to_string(result);
            LOG_ERROR("UPICollectiveBackend::allgather - " << last_error_);
            return false;
        }

        return true;
    }

    bool UPICollectiveBackend::allgatherv(
        const void *send_buf,
        size_t send_count,
        void *recv_buf,
        const std::vector<int> &recv_counts,
        const std::vector<int> &displacements,
        CollectiveDataType dtype)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }

        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }

        MPI_Datatype mpi_dtype = toMPIDatatype(dtype);
        const size_t elem_bytes = collectiveElementBytes(dtype);

        if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks && p2p_comm_ != MPI_COMM_NULL &&
            recv_counts.size() == static_cast<size_t>(domain_size_) &&
            displacements.size() == static_cast<size_t>(domain_size_) &&
            send_count <= static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            auto *recv_bytes = static_cast<uint8_t *>(recv_buf);
            const int my_disp = displacements[static_cast<size_t>(domain_rank_)];
            uint8_t *my_dst = recv_bytes + static_cast<size_t>(my_disp) * elem_bytes;
            const int timeout_ms =
                collective_timeout_policy::effectiveCollectTimeoutMs(
                    debugEnv().tp_collect_timeout_ms);
            std::array<MPI_Request, 2u * static_cast<size_t>(kMaxDirectP2PRanks)> reqs{};
            int nreqs = 0;
            for (int peer = 0; peer < domain_size_; ++peer)
            {
                if (peer == domain_rank_)
                    continue;
                const int peer_count = recv_counts[static_cast<size_t>(peer)];
                const int peer_disp = displacements[static_cast<size_t>(peer)];
                if (peer_count > 0)
                {
                    uint8_t *peer_dst = recv_bytes + static_cast<size_t>(peer_disp) * elem_bytes;
                    const int rc = MPI_Irecv(
                        peer_dst, peer_count, mpi_dtype, peer, kTagAllgatherv2Rank, p2p_comm_, &reqs[nreqs++]);
                    if (rc != MPI_SUCCESS)
                    {
                        last_error_ = "Small-rank P2P allgatherv irecv failed with code " + std::to_string(rc);
                        LOG_ERROR("UPICollectiveBackend::allgatherv - " << last_error_);
                        return false;
                    }
                }
                if (send_count > 0)
                {
                    const int rc = MPI_Isend(
                        send_buf, static_cast<int>(send_count), mpi_dtype, peer, kTagAllgatherv2Rank, p2p_comm_, &reqs[nreqs++]);
                    if (rc != MPI_SUCCESS)
                    {
                        last_error_ = "Small-rank P2P allgatherv isend failed with code " + std::to_string(rc);
                        LOG_ERROR("UPICollectiveBackend::allgatherv - " << last_error_);
                        return false;
                    }
                }
            }
            if (send_count > 0 && send_buf != my_dst)
                std::memmove(my_dst, send_buf, send_count * elem_bytes);
            if (nreqs > 0 &&
                !waitForCollectiveRequests(
                    reqs.data(), nreqs, timeout_ms, "MPI_Irecv/Isend(allgatherv_p2p)",
                    domain_rank_, domain_size_, send_count, last_error_))
            {
                return false;
            }
            return true;
        }

        const bool in_place_alias =
            domain_rank_ >= 0 &&
            static_cast<size_t>(domain_rank_) < displacements.size() &&
            send_buf == (static_cast<const uint8_t *>(recv_buf) +
                         static_cast<size_t>(displacements[static_cast<size_t>(domain_rank_)]) * elem_bytes);

        int result = MPI_Allgatherv(
            in_place_alias ? MPI_IN_PLACE : send_buf,
            in_place_alias ? 0 : static_cast<int>(send_count),
            in_place_alias ? MPI_DATATYPE_NULL : mpi_dtype,
            recv_buf,
            recv_counts.data(),
            displacements.data(),
            mpi_dtype,
            domain_comm_);

        if (result != MPI_SUCCESS)
        {
            last_error_ = "MPI_Allgatherv failed with code " + std::to_string(result);
            LOG_ERROR("UPICollectiveBackend::allgatherv - " << last_error_);
            return false;
        }

        return true;
    }

    bool UPICollectiveBackend::reduceScatter(
        const void *send_buf,
        void *recv_buf,
        size_t recv_count,
        CollectiveDataType dtype,
        CollectiveOp op)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }

        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }

        if (recv_count == 0)
            return true;

        if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks && p2p_comm_ != MPI_COMM_NULL &&
            dtype == CollectiveDataType::FLOAT32 &&
            (op == CollectiveOp::ALLREDUCE_SUM || op == CollectiveOp::ALLREDUCE_MAX || op == CollectiveOp::ALLREDUCE_MIN) &&
            recv_count <= static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            const size_t num_peers = static_cast<size_t>(domain_size_ - 1);
            const size_t required_scratch = num_peers * recv_count;
            if (peer_recv_scratch_.size() < required_scratch)
                peer_recv_scratch_.resize(required_scratch);
            const auto *src = static_cast<const float *>(send_buf);
            const int timeout_ms =
                collective_timeout_policy::effectiveCollectTimeoutMs(
                    debugEnv().tp_collect_timeout_ms);
            std::array<MPI_Request, 2u * static_cast<size_t>(kMaxDirectP2PRanks)> reqs{};
            std::array<const float *, kMaxDirectP2PRanks> rank_ptrs{};
            int nreqs = 0;
            size_t slot = 0;
            for (int r = 0; r < domain_size_; ++r)
            {
                if (r == domain_rank_)
                {
                    rank_ptrs[static_cast<size_t>(r)] = src + static_cast<size_t>(r) * recv_count;
                    continue;
                }
                float *peer_buf = peer_recv_scratch_.data() + slot * recv_count;
                const float *peer_slice = src + static_cast<size_t>(r) * recv_count;
                rank_ptrs[static_cast<size_t>(r)] = peer_buf;
                ++slot;
                const int r_rc = MPI_Irecv(
                    peer_buf, static_cast<int>(recv_count), MPI_FLOAT, r, kTagReduceScatter2Rank, p2p_comm_, &reqs[nreqs++]);
                const int s_rc = (r_rc == MPI_SUCCESS)
                    ? MPI_Isend(peer_slice, static_cast<int>(recv_count), MPI_FLOAT, r, kTagReduceScatter2Rank, p2p_comm_, &reqs[nreqs++])
                    : r_rc;
                if (r_rc != MPI_SUCCESS || s_rc != MPI_SUCCESS)
                {
                    last_error_ = "Small-rank P2P reduceScatter failed with code " +
                                  std::to_string(r_rc != MPI_SUCCESS ? r_rc : s_rc);
                    LOG_ERROR("UPICollectiveBackend::reduceScatter - " << last_error_);
                    return false;
                }
            }
            if (!waitForCollectiveRequests(
                    reqs.data(), nreqs, timeout_ms, "MPI_Irecv/Isend(reduceScatter_p2p)",
                    domain_rank_, domain_size_, recv_count, last_error_))
            {
                return false;
            }
            reduceSmallRankFloatOrdered(static_cast<float *>(recv_buf), rank_ptrs, domain_size_, recv_count, op);
            return true;
        }

        MPI_Datatype mpi_dtype = toMPIDatatype(dtype);
        MPI_Op mpi_op = toMPIOp(op);

        // MPI_Reduce_scatter requires an array of recvcounts (one per rank)
        // For uniform distribution, all ranks get the same count
        std::vector<int> recvcounts(domain_size_, static_cast<int>(recv_count));

        int result = MPI_Reduce_scatter(
            send_buf,
            recv_buf,
            recvcounts.data(),
            mpi_dtype,
            mpi_op,
            domain_comm_);

        if (result != MPI_SUCCESS)
        {
            last_error_ = "MPI_Reduce_scatter failed with code " + std::to_string(result);
            LOG_ERROR("UPICollectiveBackend::reduceScatter - " << last_error_);
            return false;
        }

        return true;
    }

    bool UPICollectiveBackend::reduceScatterRowSliceFloats(
        float *full_buffer,
        int total_rows,
        int row_width)
    {
        if (!initialized_ || domain_comm_ == MPI_COMM_NULL || p2p_comm_ == MPI_COMM_NULL ||
            domain_size_ < 2 || domain_size_ > kMaxDirectP2PRanks ||
            !full_buffer || total_rows <= 0 || row_width <= 0)
        {
            return false;
        }
        const auto my_sl = computeQwen4ExpSPRowSlice(total_rows, domain_rank_, domain_size_);
        const size_t my_count = static_cast<size_t>(my_sl.row_count) * static_cast<size_t>(row_width);
        if (my_count > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            return false;
        }
        const size_t num_peers = static_cast<size_t>(domain_size_ - 1);
        const size_t required_scratch = num_peers * my_count;
        if (required_scratch > 0 && peer_recv_scratch_.size() < required_scratch)
            peer_recv_scratch_.resize(required_scratch);
        float *my_ptr = full_buffer + static_cast<size_t>(my_sl.row_start) * static_cast<size_t>(row_width);
        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);
        std::array<MPI_Request, 2u * static_cast<size_t>(kMaxDirectP2PRanks)> reqs{};
        std::array<const float *, kMaxDirectP2PRanks> rank_ptrs{};
        int nreqs = 0;
        size_t slot = 0;
        for (int r = 0; r < domain_size_; ++r)
        {
            if (r == domain_rank_)
            {
                rank_ptrs[static_cast<size_t>(r)] = my_ptr;
                continue;
            }
            const auto peer_sl = computeQwen4ExpSPRowSlice(total_rows, r, domain_size_);
            const size_t peer_count = static_cast<size_t>(peer_sl.row_count) * static_cast<size_t>(row_width);
            if (peer_count > static_cast<size_t>(std::numeric_limits<int>::max()))
            {
                return false;
            }
            float *peer_buf = (my_count > 0) ? (peer_recv_scratch_.data() + slot * my_count) : nullptr;
            rank_ptrs[static_cast<size_t>(r)] = peer_buf;
            ++slot;
            if (my_count > 0)
            {
                const int rc = MPI_Irecv(
                    peer_buf, static_cast<int>(my_count), MPI_FLOAT, r, kTagReduceScatterRowSlice2Rank, p2p_comm_, &reqs[nreqs++]);
                if (rc != MPI_SUCCESS)
                {
                    last_error_ = "Small-rank row-slice reduceScatter irecv failed with code " + std::to_string(rc);
                    LOG_ERROR("UPICollectiveBackend::reduceScatterRowSliceFloats - " << last_error_);
                    return false;
                }
            }
            if (peer_count > 0)
            {
                const float *peer_send_ptr =
                    full_buffer + static_cast<size_t>(peer_sl.row_start) * static_cast<size_t>(row_width);
                const int rc = MPI_Isend(
                    peer_send_ptr, static_cast<int>(peer_count), MPI_FLOAT, r, kTagReduceScatterRowSlice2Rank, p2p_comm_, &reqs[nreqs++]);
                if (rc != MPI_SUCCESS)
                {
                    last_error_ = "Small-rank row-slice reduceScatter isend failed with code " + std::to_string(rc);
                    LOG_ERROR("UPICollectiveBackend::reduceScatterRowSliceFloats - " << last_error_);
                    return false;
                }
            }
        }
        if (nreqs > 0 &&
            !waitForCollectiveRequests(
                reqs.data(), nreqs, timeout_ms, "MPI_Irecv/Isend(reduceScatterRowSlice_p2p)",
                domain_rank_, domain_size_, my_count, last_error_))
        {
            return false;
        }
        if (my_count > 0)
        {
            reduceSmallRankFloatOrdered(my_ptr, rank_ptrs, domain_size_, my_count, CollectiveOp::ALLREDUCE_SUM);
        }
        return true;
    }

    bool UPICollectiveBackend::broadcast(
        void *buffer,
        size_t count,
        CollectiveDataType dtype,
        int root_rank)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }

        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }

        if (count == 0 || domain_size_ <= 1)
            return true;

        MPI_Datatype mpi_dtype = toMPIDatatype(dtype);
        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);

        if (domain_size_ == 2 && p2p_comm_ != MPI_COMM_NULL &&
            (root_rank == 0 || root_rank == 1) &&
            count <= static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            const int peer = 1 - domain_rank_;
            MPI_Request req = MPI_REQUEST_NULL;
            const int rc = (domain_rank_ == root_rank)
                ? MPI_Isend(buffer, static_cast<int>(count), mpi_dtype, peer, kTagBroadcast2Rank, p2p_comm_, &req)
                : MPI_Irecv(buffer, static_cast<int>(count), mpi_dtype, root_rank, kTagBroadcast2Rank, p2p_comm_, &req);
            if (rc != MPI_SUCCESS)
            {
                last_error_ = "2-rank P2P broadcast failed with code " + std::to_string(rc);
                LOG_ERROR("UPICollectiveBackend::broadcast - " << last_error_);
                return false;
            }
            return waitForCollectiveRequest(
                req, timeout_ms, "MPI_Isend/Irecv(broadcast2)",
                domain_rank_, domain_size_, count, last_error_);
        }

        int result = MPI_SUCCESS;
        MPI_Request request = MPI_REQUEST_NULL;
        result = MPI_Ibcast(
            buffer,
            static_cast<int>(count),
            mpi_dtype,
            root_rank,
            domain_comm_,
            &request);
        if (result == MPI_SUCCESS &&
            !waitForCollectiveRequest(request,
                                      timeout_ms,
                                      "MPI_Ibcast",
                                      domain_rank_,
                                      domain_size_,
                                      count,
                                      last_error_))
        {
            return false;
        }

        if (result != MPI_SUCCESS)
        {
            last_error_ = "MPI_Bcast failed with code " + std::to_string(result);
            LOG_ERROR("UPICollectiveBackend::broadcast - " << last_error_);
            return false;
        }

        return true;
    }

    bool UPICollectiveBackend::synchronize()
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }

        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }

        int result = MPI_SUCCESS;
        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);
        MPI_Request request = MPI_REQUEST_NULL;
        result = MPI_Ibarrier(domain_comm_, &request);
        if (result == MPI_SUCCESS &&
            !waitForCollectiveRequest(request,
                                      timeout_ms,
                                      "MPI_Ibarrier",
                                      domain_rank_,
                                      domain_size_,
                                      0,
                                      last_error_))
        {
            return false;
        }

        if (result != MPI_SUCCESS)
        {
            last_error_ = "MPI_Barrier failed with code " + std::to_string(result);
            LOG_ERROR("UPICollectiveBackend::synchronize - " << last_error_);
            return false;
        }

        return true;
    }

    // =============================================================================
    // Static Helpers
    // =============================================================================

    MPI_Datatype UPICollectiveBackend::toMPIDatatype(CollectiveDataType dtype)
    {
        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
            return MPI_FLOAT;
        case CollectiveDataType::FLOAT16:
            // FP16 doesn't have native MPI type - use MPI_UINT16_T for raw bytes
            // Note: Reduction operations (SUM/MAX/MIN) won't work correctly for FP16
            // with this approach - would need custom MPI_Op for true FP16 reduction
            return MPI_UINT16_T;
        case CollectiveDataType::BFLOAT16:
            // BF16 doesn't have native MPI type - use MPI_UINT16_T for raw bytes
            // Same caveat as FP16 for reduction operations
            return MPI_UINT16_T;
        case CollectiveDataType::INT32:
            return MPI_INT;
        case CollectiveDataType::INT8:
            return MPI_INT8_T;
        default:
            LOG_WARN("UPICollectiveBackend::toMPIDatatype - Unknown dtype, defaulting to MPI_BYTE");
            return MPI_BYTE;
        }
    }

    MPI_Op UPICollectiveBackend::toMPIOp(CollectiveOp op)
    {
        switch (op)
        {
        case CollectiveOp::ALLREDUCE_SUM:
            return MPI_SUM;
        case CollectiveOp::ALLREDUCE_MAX:
            return MPI_MAX;
        case CollectiveOp::ALLREDUCE_MIN:
            return MPI_MIN;
        default:
            // For non-reduction ops (ALLGATHER, BROADCAST), return SUM as default
            // (caller should not use reduction op for non-reduction collectives)
            return MPI_SUM;
        }
    }

    // =========================================================================
    // Half-Precision Wire Transport & Allreduce (SIMD FP16/BF16 + FP32 Reduce)
    // =========================================================================

    namespace
    {
        constexpr float kFP16MaxFinite = 65504.0f;

        // BF16 ↔ FP32: upper 16 bits of IEEE-754 float (exact RNE rounding on narrow)
        inline float upi_bf16_to_float(uint16_t bf)
        {
            uint32_t f = static_cast<uint32_t>(bf) << 16;
            float result;
            std::memcpy(&result, &f, sizeof(float));
            return result;
        }

        inline uint16_t upi_float_to_bf16(float val)
        {
            uint32_t bits;
            std::memcpy(&bits, &val, sizeof(float));
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
                return static_cast<uint16_t>((bits >> 16) | 0x0040u);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            return static_cast<uint16_t>(bits >> 16);
        }

        // FP16 ↔ FP32: software IEEE-754 half-precision (exact RNE)
        inline float upi_fp16_to_float(uint16_t h)
        {
            uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x3FFu;
            uint32_t f;

            if (exp == 0)
            {
                if (mant == 0)
                    f = sign;
                else
                {
                    exp = 1;
                    while (!(mant & 0x400u))
                    {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x3FFu;
                    f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
                }
            }
            else if (exp == 31)
                f = sign | 0x7F800000u | (mant << 13);
            else
                f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);

            float result;
            std::memcpy(&result, &f, sizeof(float));
            return result;
        }

        inline uint16_t upi_float_to_fp16_clamped(float val)
        {
            if (val > kFP16MaxFinite)
                val = kFP16MaxFinite;
            else if (val < -kFP16MaxFinite)
                val = -kFP16MaxFinite;
            uint32_t bits;
            std::memcpy(&bits, &val, sizeof(float));
            uint32_t sign = (bits >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = bits & 0x7FFFFFu;

            if (exp <= 0)
            {
                if (exp < -10)
                    return static_cast<uint16_t>(sign);
                mant |= 0x800000u;
                uint32_t shift = static_cast<uint32_t>(1 - exp + 13);
                uint32_t round_bit = 1u << (shift - 1);
                uint32_t remainder = mant & ((1u << shift) - 1);
                mant >>= shift;
                if (remainder > round_bit || (remainder == round_bit && (mant & 1)))
                    mant++;
                return static_cast<uint16_t>(sign | mant);
            }
            else if (exp >= 31)
            {
                if (exp == (0xFF - 127 + 15) && mant)
                    return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13));
                return static_cast<uint16_t>(sign | 0x7C00u);
            }

            uint32_t round_bit = 1u << 12;
            uint32_t remainder = mant & 0x1FFFu;
            mant >>= 13;
            if (remainder > round_bit || (remainder == round_bit && (mant & 1)))
                mant++;
            if (mant >= 0x400u)
            {
                mant = 0;
                exp++;
                if (exp >= 31)
                    return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
        }

        // Narrow FP32 -> FP16/BF16 with hardware SIMD (clamping finite FP16 inputs to +-65504
        // to prevent Inf/NaN poisoning on activation outliers while leaving [-65504, 65504] exact).
        void convertFloatToHalfSIMD(
            const float *src,
            uint16_t *dst,
            size_t count,
            CollectiveDataType wire_dtype) noexcept
        {
            const bool is_bf16 = (wire_dtype == CollectiveDataType::BFLOAT16);
            size_t i = 0;
#if defined(__AVX512F__)
            if (is_bf16)
            {
                const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
                const __m512i inf_bits = _mm512_set1_epi32(0x7F800000);
                const __m512i round_bias = _mm512_set1_epi32(0x7FFF);
                const __m512i one = _mm512_set1_epi32(1);
                const __m512i qnan_bit = _mm512_set1_epi32(0x0040);
                for (; i + 16 <= count; i += 16)
                {
                    const __m512i bits = _mm512_castps_si512(_mm512_loadu_ps(src + i));
                    const __mmask16 nan_mask = _mm512_cmpgt_epu32_mask(
                        _mm512_and_si512(bits, abs_mask), inf_bits);
                    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
                    const __m512i rounded = _mm512_srli_epi32(
                        _mm512_add_epi32(bits, _mm512_add_epi32(round_bias, lsb)), 16);
                    const __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(bits, 16), qnan_bit);
                    const __m512i out32 = _mm512_mask_mov_epi32(rounded, nan_mask, nan_val);
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i *>(dst + i), _mm512_cvtepi32_epi16(out32));
                }
            }
            else
            {
                const __m512 lo = _mm512_set1_ps(-kFP16MaxFinite);
                const __m512 hi = _mm512_set1_ps(kFP16MaxFinite);
                for (; i + 16 <= count; i += 16)
                {
                    const __m512 v = _mm512_loadu_ps(src + i);
                    const __m512 clamped = _mm512_min_ps(hi, _mm512_max_ps(lo, v));
                    const __m256i h = _mm512_cvtps_ph(clamped, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), h);
                }
            }
#elif defined(__AVX2__) && defined(__F16C__)
            if (is_bf16)
            {
                const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
                const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
                const __m256i round_bias = _mm256_set1_epi32(0x7FFF);
                const __m256i one = _mm256_set1_epi32(1);
                const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
                for (; i + 8 <= count; i += 8)
                {
                    const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(src + i));
                    const __m256i nan_mask = _mm256_cmpgt_epi32(
                        _mm256_and_si256(bits, abs_mask), inf_bits);
                    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one);
                    const __m256i rounded = _mm256_srli_epi32(
                        _mm256_add_epi32(bits, _mm256_add_epi32(round_bias, lsb)), 16);
                    const __m256i nan_val = _mm256_or_si256(_mm256_srli_epi32(bits, 16), qnan_bit);
                    const __m256i out32 = _mm256_blendv_epi8(rounded, nan_val, nan_mask);
                    const __m256i packed = _mm256_packus_epi32(out32, out32);
                    const __m256i perm = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
                    _mm_storeu_si128(
                        reinterpret_cast<__m128i *>(dst + i), _mm256_castsi256_si128(perm));
                }
            }
            else
            {
                const __m256 lo = _mm256_set1_ps(-kFP16MaxFinite);
                const __m256 hi = _mm256_set1_ps(kFP16MaxFinite);
                for (; i + 8 <= count; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(src + i);
                    const __m256 clamped = _mm256_min_ps(hi, _mm256_max_ps(lo, v));
                    const __m128i h = _mm256_cvtps_ph(clamped, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
                }
            }
#endif
            if (is_bf16)
            {
                for (; i < count; ++i)
                    dst[i] = upi_float_to_bf16(src[i]);
            }
            else
            {
                for (; i < count; ++i)
                    dst[i] = upi_float_to_fp16_clamped(src[i]);
            }
        }

        // Widen P half-precision rank slices and reduce in canonical rank order (0..P-1)
        // directly into FP32 dst. Reading every rank (including self) from its narrowed
        // 16-bit slice guarantees 0-ULP bit-exact cross-rank agreement and overflow-free sums.
        void reduceHalfRanksToFloatOrdered(
            float *dst,
            const uint16_t *const *rank_ptrs,
            int num_ranks,
            size_t count,
            CollectiveDataType wire_dtype,
            CollectiveOp op) noexcept
        {
            const bool is_bf16 = (wire_dtype == CollectiveDataType::BFLOAT16);
            size_t i = 0;
#if defined(__AVX512F__)
            auto loadWiden16 = [is_bf16](const uint16_t *ptr) noexcept -> __m512 {
                const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr));
                if (is_bf16)
                    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
                return _mm512_cvtph_ps(h);
            };
            if (op == CollectiveOp::ALLREDUCE_SUM)
            {
                for (; i + 16 <= count; i += 16)
                {
                    __m512 acc = loadWiden16(rank_ptrs[0] + i);
                    for (int r = 1; r < num_ranks; ++r)
                        acc = _mm512_add_ps(acc, loadWiden16(rank_ptrs[r] + i));
                    _mm512_storeu_ps(dst + i, acc);
                }
            }
            else if (op == CollectiveOp::ALLREDUCE_MAX)
            {
                for (; i + 16 <= count; i += 16)
                {
                    __m512 acc = loadWiden16(rank_ptrs[0] + i);
                    for (int r = 1; r < num_ranks; ++r)
                        acc = _mm512_max_ps(acc, loadWiden16(rank_ptrs[r] + i));
                    _mm512_storeu_ps(dst + i, acc);
                }
            }
            else if (op == CollectiveOp::ALLREDUCE_MIN)
            {
                for (; i + 16 <= count; i += 16)
                {
                    __m512 acc = loadWiden16(rank_ptrs[0] + i);
                    for (int r = 1; r < num_ranks; ++r)
                        acc = _mm512_min_ps(acc, loadWiden16(rank_ptrs[r] + i));
                    _mm512_storeu_ps(dst + i, acc);
                }
            }
#elif defined(__AVX2__) && defined(__F16C__)
            auto loadWiden8 = [is_bf16](const uint16_t *ptr) noexcept -> __m256 {
                const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr));
                if (is_bf16)
                    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                return _mm256_cvtph_ps(h);
            };
            if (op == CollectiveOp::ALLREDUCE_SUM)
            {
                for (; i + 8 <= count; i += 8)
                {
                    __m256 acc = loadWiden8(rank_ptrs[0] + i);
                    for (int r = 1; r < num_ranks; ++r)
                        acc = _mm256_add_ps(acc, loadWiden8(rank_ptrs[r] + i));
                    _mm256_storeu_ps(dst + i, acc);
                }
            }
            else if (op == CollectiveOp::ALLREDUCE_MAX)
            {
                for (; i + 8 <= count; i += 8)
                {
                    __m256 acc = loadWiden8(rank_ptrs[0] + i);
                    for (int r = 1; r < num_ranks; ++r)
                        acc = _mm256_max_ps(acc, loadWiden8(rank_ptrs[r] + i));
                    _mm256_storeu_ps(dst + i, acc);
                }
            }
            else if (op == CollectiveOp::ALLREDUCE_MIN)
            {
                for (; i + 8 <= count; i += 8)
                {
                    __m256 acc = loadWiden8(rank_ptrs[0] + i);
                    for (int r = 1; r < num_ranks; ++r)
                        acc = _mm256_min_ps(acc, loadWiden8(rank_ptrs[r] + i));
                    _mm256_storeu_ps(dst + i, acc);
                }
            }
#endif
            for (; i < count; ++i)
            {
                float acc = is_bf16 ? upi_bf16_to_float(rank_ptrs[0][i])
                                    : upi_fp16_to_float(rank_ptrs[0][i]);
                for (int r = 1; r < num_ranks; ++r)
                {
                    const float v = is_bf16 ? upi_bf16_to_float(rank_ptrs[r][i])
                                            : upi_fp16_to_float(rank_ptrs[r][i]);
                    if (op == CollectiveOp::ALLREDUCE_SUM)
                        acc += v;
                    else if (op == CollectiveOp::ALLREDUCE_MAX)
                        acc = (v > acc) ? v : acc;
                    else if (op == CollectiveOp::ALLREDUCE_MIN)
                        acc = (v < acc) ? v : acc;
                }
                dst[i] = acc;
            }
        }
    } // anonymous namespace

    bool UPICollectiveBackend::allreduceFP32WithWirePrecision(
        float *buffer,
        size_t count,
        CollectiveDataType wire_dtype,
        CollectiveOp op)
    {
        if (domain_comm_ == MPI_COMM_NULL)
        {
            last_error_ = "UPI backend has null communicator";
            return false;
        }
        if (!initialized_)
        {
            last_error_ = "UPI backend not initialized";
            return false;
        }
        if (count == 0 || domain_size_ <= 1)
            return true;
        if (wire_dtype == CollectiveDataType::FLOAT32 ||
            (wire_dtype != CollectiveDataType::FLOAT16 && wire_dtype != CollectiveDataType::BFLOAT16) ||
            (op != CollectiveOp::ALLREDUCE_SUM && op != CollectiveOp::ALLREDUCE_MAX && op != CollectiveOp::ALLREDUCE_MIN) ||
            count > static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(uint16_t))
        {
            return allreduce(buffer, count, CollectiveDataType::FLOAT32, op);
        }

        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);

        if (half_send_scratch_.size() < count)
            half_send_scratch_.resize(count);
        convertFloatToHalfSIMD(buffer, half_send_scratch_.data(), count, wire_dtype);

        if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks && p2p_comm_ != MPI_COMM_NULL)
        {
            const size_t num_peers = static_cast<size_t>(domain_size_ - 1);
            const size_t required_recv = num_peers * count;
            if (half_recv_scratch_.size() < required_recv)
                half_recv_scratch_.resize(required_recv);
            std::array<uint8_t *, kMaxDirectP2PRanks> peer_recv_ptrs{};
            std::array<const uint16_t *, kMaxDirectP2PRanks> rank_ptrs{};
            size_t slot = 0;
            for (int r = 0; r < domain_size_; ++r)
            {
                if (r == domain_rank_)
                {
                    rank_ptrs[static_cast<size_t>(r)] = half_send_scratch_.data();
                }
                else
                {
                    uint16_t *peer_slot = half_recv_scratch_.data() + slot * count;
                    peer_recv_ptrs[static_cast<size_t>(r)] = reinterpret_cast<uint8_t *>(peer_slot);
                    rank_ptrs[static_cast<size_t>(r)] = peer_slot;
                    ++slot;
                }
            }
            if (!exchangeSmallRankPipelinedBytes(
                    half_send_scratch_.data(), peer_recv_ptrs, count * sizeof(uint16_t),
                    domain_rank_, domain_size_, kTagAllreduce2Rank, p2p_comm_, timeout_ms,
                    "MPI_Irecv/Isend(allreduce_half_wire_p2p)", count, last_error_))
            {
                return false;
            }
            reduceHalfRanksToFloatOrdered(
                buffer, rank_ptrs.data(), domain_size_, count, wire_dtype, op);
            return true;
        }

        const size_t total_gathered = count * static_cast<size_t>(domain_size_);
        if (half_recv_scratch_.size() < total_gathered)
            half_recv_scratch_.resize(total_gathered);
        MPI_Request request = MPI_REQUEST_NULL;
        const int result = MPI_Iallgather(
            half_send_scratch_.data(),
            static_cast<int>(count),
            MPI_UINT16_T,
            half_recv_scratch_.data(),
            static_cast<int>(count),
            MPI_UINT16_T,
            domain_comm_,
            &request);
        if (result != MPI_SUCCESS ||
            !waitForCollectiveRequest(
                request, timeout_ms, "MPI_Iallgather(allreduce_half_wire)",
                domain_rank_, domain_size_, count, last_error_))
        {
            if (result != MPI_SUCCESS)
            {
                last_error_ = "MPI_Iallgather (half-precision wire allreduce) failed with code " + std::to_string(result);
                LOG_ERROR("UPICollectiveBackend::allreduceFP32WithWirePrecision - " << last_error_);
            }
            return false;
        }
        std::vector<const uint16_t *> rank_ptrs(static_cast<size_t>(domain_size_));
        for (int r = 0; r < domain_size_; ++r)
            rank_ptrs[static_cast<size_t>(r)] = half_recv_scratch_.data() + static_cast<size_t>(r) * count;
        reduceHalfRanksToFloatOrdered(
            buffer, rank_ptrs.data(), domain_size_, count, wire_dtype, op);
        return true;
    }

    bool UPICollectiveBackend::allreduceHalfPrecision(
        void *buffer, size_t count, CollectiveDataType dtype, CollectiveOp op)
    {
        if (count == 0 || domain_size_ <= 1)
            return true;
        const int timeout_ms =
            collective_timeout_policy::effectiveCollectTimeoutMs(
                debugEnv().tp_collect_timeout_ms);
        auto *local = static_cast<uint16_t *>(buffer);
        if (peer_recv_scratch_.size() < count)
            peer_recv_scratch_.resize(count);

        if (domain_size_ >= 2 && domain_size_ <= kMaxDirectP2PRanks && p2p_comm_ != MPI_COMM_NULL &&
            count <= static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(uint16_t))
        {
            const size_t num_peers = static_cast<size_t>(domain_size_ - 1);
            const size_t required_recv = num_peers * count;
            if (half_recv_scratch_.size() < required_recv)
                half_recv_scratch_.resize(required_recv);
            std::array<uint8_t *, kMaxDirectP2PRanks> peer_recv_ptrs{};
            std::array<const uint16_t *, kMaxDirectP2PRanks> rank_ptrs{};
            size_t slot = 0;
            for (int r = 0; r < domain_size_; ++r)
            {
                if (r == domain_rank_)
                {
                    rank_ptrs[static_cast<size_t>(r)] = local;
                }
                else
                {
                    uint16_t *peer_slot = half_recv_scratch_.data() + slot * count;
                    peer_recv_ptrs[static_cast<size_t>(r)] = reinterpret_cast<uint8_t *>(peer_slot);
                    rank_ptrs[static_cast<size_t>(r)] = peer_slot;
                    ++slot;
                }
            }
            if (!exchangeSmallRankPipelinedBytes(
                    local, peer_recv_ptrs, count * sizeof(uint16_t),
                    domain_rank_, domain_size_, kTagAllreduce2Rank, p2p_comm_, timeout_ms,
                    "MPI_Irecv/Isend(allreduce_half_p2p)", count, last_error_))
            {
                return false;
            }
            reduceHalfRanksToFloatOrdered(
                peer_recv_scratch_.data(), rank_ptrs.data(), domain_size_, count, dtype, op);
            convertFloatToHalfSIMD(peer_recv_scratch_.data(), local, count, dtype);
            return true;
        }

        const size_t total_gathered = count * static_cast<size_t>(domain_size_);
        if (half_recv_scratch_.size() < total_gathered)
            half_recv_scratch_.resize(total_gathered);
        MPI_Request request = MPI_REQUEST_NULL;
        const int result = MPI_Iallgather(
            local,
            static_cast<int>(count),
            MPI_UINT16_T,
            half_recv_scratch_.data(),
            static_cast<int>(count),
            MPI_UINT16_T,
            domain_comm_,
            &request);
        if (result != MPI_SUCCESS ||
            !waitForCollectiveRequest(
                request, timeout_ms, "MPI_Iallgather(allreduce_half)",
                domain_rank_, domain_size_, count, last_error_))
        {
            if (result != MPI_SUCCESS)
            {
                last_error_ = "MPI_Iallgather (half-precision allreduce) failed with code " + std::to_string(result);
                LOG_ERROR("UPICollectiveBackend::allreduceHalfPrecision - " << last_error_);
            }
            return false;
        }
        std::vector<const uint16_t *> rank_ptrs(static_cast<size_t>(domain_size_));
        for (int r = 0; r < domain_size_; ++r)
            rank_ptrs[static_cast<size_t>(r)] = half_recv_scratch_.data() + static_cast<size_t>(r) * count;
        reduceHalfRanksToFloatOrdered(
            peer_recv_scratch_.data(), rank_ptrs.data(), domain_size_, count, dtype, op);
        convertFloatToHalfSIMD(peer_recv_scratch_.data(), local, count, dtype);
        return true;
    }

    float UPICollectiveBackend::estimateBandwidth(const NodeTopology *topology)
    {
        // If we have topology info with inter-socket links, use that
        if (topology != nullptr && topology->numSockets() > 1)
        {
            // Get link info from topology if available
            // Default to Intel UPI bandwidth for now
            // AMD Infinity Fabric is typically faster (~100 GB/s)

            // Try to detect CPU vendor from /proc/cpuinfo
            std::ifstream cpuinfo("/proc/cpuinfo");
            if (cpuinfo.is_open())
            {
                std::string line;
                while (std::getline(cpuinfo, line))
                {
                    if (line.find("vendor_id") != std::string::npos)
                    {
                        if (line.find("AuthenticAMD") != std::string::npos)
                        {
                            LOG_DEBUG("UPICollectiveBackend: Detected AMD CPU, "
                                      "estimating Infinity Fabric bandwidth ~100 GB/s");
                            return 100.0f; // AMD Infinity Fabric
                        }
                        else if (line.find("GenuineIntel") != std::string::npos)
                        {
                            LOG_DEBUG("UPICollectiveBackend: Detected Intel CPU, "
                                      "estimating UPI bandwidth ~50 GB/s");
                            return 50.0f; // Intel UPI
                        }
                        break;
                    }
                }
            }
        }

        // Default to conservative Intel UPI estimate
        return 50.0f;
    }

} // namespace llaminar2
