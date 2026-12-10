/**
 * @file Qwen4ExpSequenceParallelHCPolicy.h
 * @brief Contiguous row-sharding geometry and crossover admission for Sequence-Parallel HyperConnections (Track 10 H5).
 *
 * Replaces replicated HyperConnections + AllReduce(o) across TP participants
 * during multi-row prefill with:
 *   PeerPushReduceScatterRows(o) -> Persistent Row-Local HC(ceil(L/P) rows)
 *     -> PeerPushAllGatherRowsFP32(mixed) -> RetainedPrefill{GDN,QSA,HCFFN}(skip_hc_prefix=true)
 *
 * Strict 0-ULP bit-identity requires lossless FP32 AllGather of mixed activations
 * (4 B/elem) because GDN alpha/beta, QSA indexer/norms, and MoE FP32 router
 * consume FP32 mixed_out directly. The crossover policy models that exact wire
 * vs compute/HBM trade-off:
 *   - ROCm (gfx906/gfx1100, PCIe4 ~22.5 GB/s, DP4A HC ~628 us/site @ M=512):
 *     net win for M >= 256 (measured -4.8..-7.5 ms on 4xMI50 p595, -23.6..-37.8 ms
 *     on p2384 FP16 AR; avoids short M<=128 tail PeerPush barrier overhead where
 *     local rows <= 32). On P >= 3 FP32 AllReduce above rankOrderedPushMaxElements
 *     (256K elems), baseline falls through to non-rank-ordered RCCL tree/ring; Auto
 *     restricts to FP16 streaming PeerPush or commutative P == 2 FP32 to guarantee
 *     strict 0-ULP bit-identity vs baseline (explicit On still admits canonical
 *     rank-ordered FP32 SP-HC on P >= 3, measured -89.1 ms @ p2384).
 *   - CUDA (sm_86+, IMMA HC ~175 us/site @ M=512):
 *     admitted in Auto strictly on high-bandwidth P2P (NVLink >= 100 GB/s/link)
 *     for M >= 128 where PeerPush matches wire speed and preserves 0-ULP; gated
 *     OFF in Auto on consumer PCIe PXB (where shader BAR1 PeerPush cannot match
 *     NCCL pipelined P2P/SHM bandwidth), while explicit On remains 0-ULP exact.
 */
#pragma once

#include "backends/DeviceId.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define LLAMINAR_SP_HC_HD __host__ __device__
#elif defined(__HIP__)
#define LLAMINAR_SP_HC_HD __attribute__((host, device))
#else
#define LLAMINAR_SP_HC_HD
#endif

namespace llaminar2
{
    /** @brief User/diagnostic selection mode for QFN Sequence-Parallel HyperConnections. */
    enum class Qwen4ExpSequenceParallelHCMode : std::uint8_t
    {
        Auto = 0, ///< Apply the calibrated hardware/precision crossover policy.
        On,       ///< Force SP-HC whenever topology & row prerequisites hold (strict 0-ULP).
        Off       ///< Keep replicated HC prefix inside prefill megakernels.
    };

    /** @brief Exact contiguous row slice owned by one TP rank for a live row count L. */
    struct Qwen4ExpSPRowSlice
    {
        int chunk_rows = 0;  ///< ceil(L / P), identical across every participant.
        int row_start = 0;   ///< First global row owned by this rank in [0, L].
        int row_count = 0;   ///< Exact live rows owned by this rank in [0, chunk_rows].
    };

    /**
     * @brief Partition L live rows contiguously across P >= 1 ranks without gaps or padding.
     *
     * Every participant computes the identical `chunk_rows = ceil(L / P)`.
     * Rank `r` owns `[min(L, r * chunk_rows), min(L, (r + 1) * chunk_rows))`.
     * Across all `r in [0, P)`, slices tile `[0, L)` contiguously in ascending rank
     * order so AllGather writes directly into `[0, L)` with zero repack.
     */
    LLAMINAR_SP_HC_HD constexpr Qwen4ExpSPRowSlice computeQwen4ExpSPRowSlice(
        int live_rows, int rank, int participants) noexcept
    {
        if (live_rows <= 0 || participants <= 0 || rank < 0 || rank >= participants)
            return {};
        const int chunk = (live_rows + participants - 1) / participants;
        const int start_raw = rank * chunk;
        const int start = start_raw < live_rows ? start_raw : live_rows;
        const int end_raw = start_raw + chunk;
        const int end = end_raw < live_rows ? end_raw : live_rows;
        return {chunk, start, end - start};
    }

    /** @brief Maximum local rows any participant can own for a bucket of capacity M across P ranks. */
    LLAMINAR_SP_HC_HD constexpr int qwen4ExpSPLocalRowCapacity(int bucket_rows, int participants) noexcept
    {
        if (bucket_rows <= 0 || participants <= 0)
            return 0;
        return (bucket_rows + participants - 1) / participants;
    }

    /** @brief Owning rank and local row index for the final live row (L - 1) when L > 0. */
    struct Qwen4ExpSPLastRowOwner
    {
        int owner_rank = -1;
        int local_row = -1;
    };

    /** @brief Locate the unique rank and local row holding global row (L - 1). */
    LLAMINAR_SP_HC_HD constexpr Qwen4ExpSPLastRowOwner locateQwen4ExpSPLastRow(
        int live_rows, int participants) noexcept
    {
        if (live_rows <= 0 || participants <= 0)
            return {};
        const int chunk = (live_rows + participants - 1) / participants;
        const int last = live_rows - 1;
        const int owner = last / chunk;
        return {owner, last - owner * chunk};
    }

    /** @brief Calibrated minimum bucket rows M_min for Sequence-Parallel HC per backend/wire regime. */
    struct Qwen4ExpSPHCAdmissionInput
    {
        DeviceType device_type = DeviceType::CPU;
        int tp_degree = 1;
        int bucket_rows = 0;
        int batch_size = 0;
        bool is_prefill = false;
        bool peer_push_ready = false;
        bool allreduce_fp32 = false;     ///< True when AllReduce wire is FP32 (0 extra wire bytes vs SP-HC).
        bool high_bandwidth_p2p = false; ///< True for NVLink/xGMI fabrics (>= 100 GB/s/link).
        Qwen4ExpSequenceParallelHCMode mode = Qwen4ExpSequenceParallelHCMode::Auto;
    };

    /** @brief Minimum prefill bucket row threshold for Auto mode on ROCm (DP4A HC, PCIe4). */
    inline constexpr int kQwen4ExpSPHCMinRowsROCm = 256;
    /** @brief Minimum prefill bucket row threshold for Auto mode on CUDA (FP32 AR or NVLink). */
    inline constexpr int kQwen4ExpSPHCMinRowsCUDA = 128;

    /**
     * @brief Decide whether Sequence-Parallel HC is admitted for a prefill graph.
     *
     * Never silently falls back: returns false cleanly when prerequisites or
     * calibrated crossover thresholds are not met.
     */
    constexpr bool shouldUseQwen4ExpSequenceParallelHC(const Qwen4ExpSPHCAdmissionInput &in) noexcept
    {
        if (in.mode == Qwen4ExpSequenceParallelHCMode::Off)
            return false;
        if (!in.is_prefill || in.batch_size != 1 || in.tp_degree < 2 || !in.peer_push_ready)
            return false;
        if (in.device_type != DeviceType::ROCm && in.device_type != DeviceType::CUDA)
            return false;
        if (in.bucket_rows < in.tp_degree)
            return false;

        if (in.mode == Qwen4ExpSequenceParallelHCMode::On)
            return true;

        // Auto mode: calibrated crossover & strict 0-ULP parity gate.
        if (in.device_type == DeviceType::ROCm)
        {
            if (in.allreduce_fp32 && in.tp_degree > 2)
                return false;
            return in.bucket_rows >= kQwen4ExpSPHCMinRowsROCm;
        }

        // CUDA: require high-bandwidth P2P (NVLink) in Auto (PCIe PXB BAR1 PeerPush
        // cannot beat NCCL pipelined P2P/SHM); preserve strict 0-ULP (FP16 or P == 2 FP32).
        if (in.high_bandwidth_p2p && (!in.allreduce_fp32 || in.tp_degree == 2))
            return in.bucket_rows >= kQwen4ExpSPHCMinRowsCUDA;
        return false;
    }
} // namespace llaminar2

#undef LLAMINAR_SP_HC_HD
