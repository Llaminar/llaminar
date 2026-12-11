/**
 * @file WorkspaceDescriptor.h
 * @brief Describes device workspace buffer requirements for centralized allocation
 *
 * This header defines the structures used to declare workspace buffer
 * requirements. Kernels return WorkspaceRequirements from their
 * getWorkspaceRequirements() method.
 *
 * Works with any device type: CPU, CUDA, ROCm.
 * (Formerly GpuWorkspaceDescriptor.h)
 *
 * @author David Sanftenberg
 * @date January 2026
 * A complete transient CPU grouped-MoE declaration is carried beside named
 * slab regions. Its owned roots share this allocator lifetime and sole PMA
 * issuer; the serial-family envelope freezes before any consumer is bound.
 */

#pragma once
#include <algorithm>
#include <memory>
#include <limits>
#include <stdexcept>


#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct CPUGroupedMoEStorageLayout;
    struct CPURouterQ8StorageLayout;


    /**
     * @brief Execution regime in which a workspace buffer may be live.
     *
     * A captured prefill graph and its decode/grouped-verifier companions are
     * ordered serially by device events. Declaring regime ownership lets the
     * family planner overlay buffers that can never be used by the same graph
     * participant instead of conservatively summing their VRAM.
     */
    enum class WorkspaceExecutionRegime : uint8_t
    {
        /**
         * @brief Buffer may be consumed by more than one graph-family role.
         *
         * Common buffers retain one stable address and the family planner
         * publishes enough capacity for the largest participant that uses the
         * name.
         */
        Any,

        /**
         * @brief Buffer is live only during ordinary M>1 prefill execution.
         *
         * Decode and grouped verification run after prefill through explicit
         * device-event ordering. They may therefore overlay this storage while
         * retaining stable captured addresses for every graph participant.
         */
        PrefillOnly,

        /**
         * @brief Buffer is live only during canonical decode or grouped verification.
         *
         * This category includes bounded K-partition reduction arenas whose
         * demand is non-monotonic in M and which must not inflate the prefill
         * participant merely because one kernel object serves both regimes.
         */
        CompactDecodeOnly,
    };

    /**
     * @brief Lifetime of the bytes stored behind a stable workspace name.
     *
     * Every captured graph retains a stable pointer for each workspace name,
     * but pointer stability alone does not say whether another serial graph is
     * allowed to overwrite those bytes. Most scratch is participant-local and
     * may be overlaid after its completion event. Immutable lookup tables and
     * other initialize-once state remain live across the complete graph family
     * and therefore require an exclusive physical interval.
     */
    enum class WorkspaceContentLifetime : uint8_t
    {
        /** @brief Contents die when the active graph participant completes. */
        ParticipantExecution,

        /**
         * @brief Contents remain authoritative across serial graph participants.
         *
         * The family planner must prevent every differently named workspace
         * interval from overlapping this buffer, even when the two names never
         * occur in the same participant.
         */
        SerialGraphFamily,
    };

    /**
     * @brief Describes a single device workspace buffer requirement
     *
     * Each buffer has a unique name, size, alignment requirement, and
     * a flag indicating whether it's required or optional.
     *
     * (Formerly GpuWorkspaceDescriptor)
     */
    struct WorkspaceDescriptor
    {
        std::string name;       ///< Unique identifier (e.g., "gemm_quant_a")
        size_t size_bytes = 0;  ///< Required size in bytes
        size_t alignment = 256; ///< Alignment requirement (default 256 for device)
        bool required = true;   ///< If false, allocation failure is not fatal
        WorkspaceExecutionRegime regime =
            WorkspaceExecutionRegime::Any; ///< Participant lifetime classification
        WorkspaceContentLifetime content_lifetime =
            WorkspaceContentLifetime::ParticipantExecution; ///< Stored-byte lifetime
        /**
         * @brief Names this buffer may physically alias inside one participant.
         *
         * Declared on the side that proves the intervals disjoint: two names
         * may share bytes when either member lists the other here and they are
         * not mutual @ref simultaneous_with members. The planner treats such a
         * pair as non-co-resident inside every participant that contains both
         * names, exactly like names from two event-separated participants.
         * Names not connected through an alias edge remain co-resident and are
         * always summed (single physical authority, rule 15: only proven
         * non-concurrent regions may overlay).
         *
         * Accounting: within one participant the alias graph splits into
         * connected components and each component is priced once, at the
         * maximum weight of a clique in its @ref simultaneous_with subgraph
         * (exact up to the planner's component limit, hard error beyond).
         */
        std::vector<std::string> alias_with = {};
        /**
         * @brief Names in the same alias family that are live simultaneously.
         *
         * Must be symmetric in the final declaration audit of a participant:
         * if A lists B, B must list A, otherwise the plan fails. Simultaneous
         * members never share bytes; their clique weight sizes the component.
         */
        std::vector<std::string> simultaneous_with = {};

        /// @return Whether this buffer may alias the named buffer.
        [[nodiscard]] bool mayAlias(const std::string &other) const noexcept
        {
            return std::find(alias_with.begin(), alias_with.end(), other) != alias_with.end();
        }
        /// @return Whether this buffer declares itself live with the named buffer.
        [[nodiscard]] bool simultaneousWith(const std::string &other) const noexcept
        {
            return std::find(simultaneous_with.begin(), simultaneous_with.end(), other) != simultaneous_with.end();
        }

        // Default constructor
        WorkspaceDescriptor() = default;

        // Convenience constructor
        WorkspaceDescriptor(
            const std::string &name_,
            size_t size_,
            size_t align_ = 256,
            bool req_ = true,
            WorkspaceExecutionRegime regime_ =
                WorkspaceExecutionRegime::Any,
            WorkspaceContentLifetime content_lifetime_ =
                WorkspaceContentLifetime::ParticipantExecution)
            : name(name_),
              size_bytes(size_),
              alignment(align_),
              required(req_),
              regime(regime_),
              content_lifetime(content_lifetime_)
        {
        }

        // Convenience constructor with const char*
        WorkspaceDescriptor(
            const char *name_,
            size_t size_,
            size_t align_ = 256,
            bool req_ = true,
            WorkspaceExecutionRegime regime_ =
                WorkspaceExecutionRegime::Any,
            WorkspaceContentLifetime content_lifetime_ =
                WorkspaceContentLifetime::ParticipantExecution)
            : name(name_),
              size_bytes(size_),
              alignment(align_),
              required(req_),
              regime(regime_),
              content_lifetime(content_lifetime_)
        {
        }
    };

    /**
     * @brief Describes complete workspace requirements for a kernel
     *
     * A kernel's getWorkspaceRequirements() returns this structure containing
     * all buffers needed for execution at specific dimensions.
     *
     * (Formerly GpuWorkspaceRequirements)
     */
    struct WorkspaceRequirements
    {
        std::vector<WorkspaceDescriptor> buffers;
        std::shared_ptr<const CPUGroupedMoEStorageLayout> cpu_grouped_moe_storage; ///< Optional complete transient CPU root declaration.

        std::shared_ptr<const CPURouterQ8StorageLayout> cpu_router_q8_storage; ///< Optional independent router declaration; coalesces only with this manager's grouped root.

        /** @return Whether no named or typed storage is declared. */
        bool empty() const noexcept { return buffers.empty() && !cpu_grouped_moe_storage && !cpu_router_q8_storage; }

        /**
         * @brief Calculate total bytes needed for all buffers, honoring alias components.
         *
         * Names connected by a declared @ref WorkspaceDescriptor::alias_with edge
         * are priced once per connected component at the maximum weight of a
         * clique in that component's simultaneous subgraph; unaligned sizes.
         *
         * @return Sum of standalone buffers plus one capacity per alias component.
         */
        size_t named_bytes() const;

        /**
         * @brief Calculate total bytes including worst-case alignment padding
         *
         * Assumes each buffer needs up to (alignment-1) padding bytes.
         *
         * @return Upper bound on memory needed including alignment
         */
        /**
         * @brief Total bytes for all buffers, honoring alias components.
         *
         * Names connected by a declared @ref WorkspaceDescriptor::alias_with
         * edge are priced once per connected component at the maximum
         * weight of a clique in that component's simultaneous subgraph.
         * Alias targets absent from this set contribute no edge (a caller's
         * partial set may name an anchor declared by another consumer; the
         * participant-level merge restores the complete component).
         *
         * @return Sum of standalone aligned buffers plus one aligned capacity
         *         per alias component.
         * @throws std::invalid_argument An alias component exceeds the exact
         *         clique solver limit, names a foreign simultaneous member, or
         *         alignment is not a positive power of two.
         */
        size_t named_bytes_with_alignment() const;
        /** @return Complete CPU root contribution, coalescing a compatible grouped router once. */
        size_t cpu_grouped_bytes() const;
        /** @return Named logical bytes plus independently allocated typed roots. */
        size_t total_bytes() const {return addCPUGrouped(named_bytes());}
        /** @return Aligned named bytes plus exact independently rounded typed roots. */
        size_t total_bytes_with_alignment() const {return addCPUGrouped(named_bytes_with_alignment());}
        /**
         * @brief Add independently allocated typed roots to a named-region extent.
         * @param named Already checked named-region byte contribution.
         * @return Complete byte contribution, without creating a live claim.
         * @throws std::overflow_error If the complete contribution cannot be represented.
         */
        size_t addCPUGrouped(size_t named) const
        {
            const auto extra=cpu_grouped_bytes();
            if(extra>std::numeric_limits<size_t>::max()-named)throw std::overflow_error("Workspace root byte sum overflows");
            return named+extra;
        }

        /**
         * @brief Check if any buffers are required
         */
        bool has_required_buffers() const
        {
            if(cpu_grouped_moe_storage || cpu_router_q8_storage)return true;
            for (const auto &buf : buffers)
            {
                if (buf.required)
                    return true;
            }
            return false;
        }

        /**
         * @brief Get buffer descriptor by name
         *
         * @param name Buffer name to find
         * @return Pointer to descriptor, or nullptr if not found
         */
        const WorkspaceDescriptor *find(const std::string &name) const
        {
            for (const auto &buf : buffers)
            {
                if (buf.name == name)
                    return &buf;
            }
            return nullptr;
        }

        // =========================================================================
        // Factory methods for common requirement patterns
        // =========================================================================

        /**
         * @brief Create requirements for standard INT8 quantized GEMM
         *
         * Includes:
         * - quant_a: INT8 quantized activations [m × k]
         * - scales_a: FP32 per-row scales [m] (row-wise mode)
         * - scales_a_blockwise: FP32 per-block scales [m × ceil(k/32)] (blockwise mode)
         * - sums_a_blockwise: INT32 per-block activation sums [m × ceil(k/32)] (min-correction mode)
         * - acc_int32: INT32 accumulator [m × n]
         *
         * @param m Maximum sequence length
         * @param n Output features
         * @param k Input features
         * @return Requirements for INT8 GEMM
         */
        static WorkspaceRequirements forQuantizedGemm(int m, int n, int k)
        {
            WorkspaceRequirements req;
            req.buffers.push_back({"gemm_quant_a",
                                   static_cast<size_t>(m) * k * sizeof(int8_t), 256, true});
            req.buffers.push_back({"gemm_scales_a",
                                   static_cast<size_t>(m) * sizeof(float), 256, true});
            // Blockwise activation scales: [M × ceil(K/32)] for blockwise quantization mode
            const int blocks_per_row = (k + 31) / 32;
            req.buffers.push_back({"gemm_scales_a_blockwise",
                                   static_cast<size_t>(m) * blocks_per_row * sizeof(float), 256, true});
            req.buffers.push_back({"gemm_sums_a_blockwise",
                                   static_cast<size_t>(m) * blocks_per_row * sizeof(int32_t), 256, true});
            req.buffers.push_back({"gemm_acc_int32",
                                   static_cast<size_t>(m) * n * sizeof(int32_t), 256, true});
            return req;
        }

        /**
         * @brief Create requirements for FP16 GEMM with full-matrix buffers
         *
         * Includes A, B, C FP16 buffers for full-matrix conversion.
         * This is the legacy/simple path with high memory usage.
         *
         * @param m Maximum sequence length
         * @param n Output features
         * @param k Input features
         * @return Requirements for full-matrix FP16 GEMM
         */
        static WorkspaceRequirements forFP16Gemm(int m, int n, int k)
        {
            WorkspaceRequirements req;
            req.buffers.push_back({"gemm_full_a_fp16",
                                   static_cast<size_t>(m) * k * sizeof(uint16_t), 256, true});
            req.buffers.push_back({"gemm_full_b_fp16",
                                   static_cast<size_t>(k) * n * sizeof(uint16_t), 256, true});
            req.buffers.push_back({"gemm_full_c_fp16",
                                   static_cast<size_t>(m) * n * sizeof(uint16_t), 256, true});
            return req;
        }

        /**
         * @brief Create requirements for slab-based FP16 GEMM
         *
         * Uses fixed-size slab buffers instead of full matrices.
         * Much lower memory usage for large matrices.
         *
         * @param slab_m Slab rows
         * @param slab_n Slab columns
         * @param slab_k Slab inner dimension
         * @return Requirements for slab-based FP16 GEMM
         */
        static WorkspaceRequirements forSlabFP16Gemm(int slab_m, int slab_n, int slab_k)
        {
            WorkspaceRequirements req;
            req.buffers.push_back({"gemm_slab_a_fp16",
                                   static_cast<size_t>(slab_m) * slab_k * sizeof(uint16_t), 256, true});
            req.buffers.push_back({"gemm_slab_b_fp16",
                                   static_cast<size_t>(slab_k) * slab_n * sizeof(uint16_t), 256, true});
            req.buffers.push_back({"gemm_slab_c_fp16",
                                   static_cast<size_t>(slab_m) * slab_n * sizeof(uint16_t), 256, true});
            return req;
        }

        /**
         * @brief Merge requirements from another set
         *
         * Adds buffers from other that don't already exist in this.
         * If a buffer with the same name exists, keeps the larger size.
         *
         * @param other Requirements to merge
         */
        void merge(const WorkspaceRequirements &other);
    };

} // namespace llaminar2
