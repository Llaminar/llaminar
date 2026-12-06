/**
 * @file CUDAMoEGroupedParallelGateUpTileBody.inc
 * @brief Original disjoint-warp Gate/Up MMA and expert clamping/packing for one live tile.
 *
 * The standalone and resident owners supply the original tile geometry and
 * the CTA's shared-memory bank. Exact K partition arithmetic lives here,
 * independent of the original launch coordinates or enclosing grid.
 */
        /*
         * Gate/up table upload permits only equal or explicit IQ4 peers. Testing
         * the exact gate id gives every thread the same specialization
         * decision and makes the early exit safe before any CTA barrier.
         */
        if (!llaminar2::cuda_native_quantised::native_quantised_descriptor_codebook_matches<CodebookId>(gate_descriptors[expert].codebook_id))
        {
#if defined(LLAMINAR_IMMA_DEFER_PARALLEL_EPILOGUE)
            // Live resident dispatch selected this exact tile before calling.
            // Never hand the caller a previous tile's publication binding.
            failFastInvalidGroupedImmaState();
#endif
            return;
        }

        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const bool is_up_projection =
            warp >= Geometry::Projection::projection_warps;
        const int projection_warp = is_up_projection
                                        ? warp -
                                              Geometry::Projection::
                                                  projection_warps
                                        : warp;
        const auto descriptor = is_up_projection
                                    ? up_descriptors[expert]
                                    : gate_descriptors[expert];
        if (!pairedDescriptorMatches<CodebookId>(descriptor, N, K) || k_partitions <= 0)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

        const int active_rows = min(kRows, count - local_first_row);
        const int grouped_row_base = group_offset + local_first_row;
        // Decode once per CTA. Keep the tiny integer map explicitly shared:
        // holding several row roles in every lane's registers spills the wide
        // codebook specializations. Volatile keeps each lookup's lifetime local
        // to its load; it is not a coherence or synchronization substitute.
        LLAMINAR_IMMA_ORIGINAL_ROWS;
        if (int(threadIdx.x) < active_rows)
            original_rows[threadIdx.x] = source_rows.sourceRow(grouped_row_base + threadIdx.x);
        __syncthreads();
        const int column_base =
            (LLAMINAR_IMMA_COLUMN_TILE *
                 Geometry::Projection::projection_warps +
             projection_warp) *
            kColumnsPerWarp;

        static_assert(
            (Geometry::gate_up_shared_bytes % sizeof(uint32_t)) == 0);
        LLAMINAR_IMMA_PARALLEL_STORAGE;
        auto *shared_bytes = reinterpret_cast<int8_t *>(shared_storage);
        int8_t *shared_a = shared_bytes;
        int8_t *shared_b =
            shared_bytes + kRows * kQuantBlock +
            warp * kColumnsPerWarp * kQuantBlock;

        constexpr int kPayloadBytes =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::
                payload_bytes;
        const auto weight_meta = ::llaminar2::native_quantised_scale::metadataPlanes(descriptor);
        const int blocks_per_row = K / kQuantBlock;
        const int blocks_per_partition =
            (blocks_per_row + k_partitions - 1) / k_partitions;
        float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#ifdef LLAMINAR_IMMA_DEFER_PARALLEL_EPILOGUE
        constexpr bool directFragments = kDirectGroupedFragments<CodebookId>;
#else
        constexpr bool directFragments = false;
#endif
#ifdef LLAMINAR_IMMA_DEFER_PARALLEL_EPILOGUE
        if constexpr (directFragments)
        {
          const auto &gateDesc = gate_descriptors[expert];
          const auto &upDesc = up_descriptors[expert];
          if (directStreamable<CodebookId>(gateDesc, A_int8, N, K) && directStreamable<CodebookId>(upDesc, A_int8, N, K) &&
              gateDesc.codebook_id == upDesc.codebook_id)
          {
            // Streamed schedule; same per-cell arithmetic (see helper).
            const uint8_t *const payloads[2] = {gateDesc.payload, upDesc.payload};
            const uint8_t *const planes[2] = {
                reinterpret_cast<const uint8_t *>(::llaminar2::native_quantised_scale::metadataPlanes(gateDesc).primary),
                reinterpret_cast<const uint8_t *>(::llaminar2::native_quantised_scale::metadataPlanes(upDesc).primary)};
            float cells[4];
            int group = 0, local = 0;
            streamDirectTile<CodebookId, 2>(cells, group, local,
                reinterpret_cast<unsigned char *>(LLAMINAR_IMMA_DIRECT_STAGE), A_int8, scales_A, K, k_partitions,
                [&](int row) { return row < active_rows ? static_cast<int>(original_rows[row]) : -1; },
                payloads, planes, N, LLAMINAR_IMMA_COLUMN_TILE * ColumnsPerBlock);
            float *projections = reinterpret_cast<float *>(shared_storage);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                projections[(group * kRows + mmaFragmentRow(lane, e)) * ColumnsPerBlock + local +
                    mmaFragmentColumn(lane, e)] = cells[e];
          }
          else
          {
            // Partition-parallel schedule; same per-cell arithmetic (see helper).
            const int r = lane / 4;
            const int rows[2] = {r < active_rows ? original_rows[r] : -1,
                                 r + 8 < active_rows ? original_rows[r + 8] : -1};
            const int group = is_up_projection ? 1 : 0;
            float cells[4];
            directPartitionParallelGroup<CodebookId, 4, true>(cells, LLAMINAR_IMMA_DIRECT_STAGE + group * kDirectStageFloats<4>,
                A_int8, scales_A, K, k_partitions, rows, descriptor.payload, weight_meta, N,
                LLAMINAR_IMMA_COLUMN_TILE * ColumnsPerBlock, lane, projection_warp);
            // The helper's final join retired every operand read; publish the
            // complete 16x32 FP32 block in the original epilogue layout.
            float *projections = reinterpret_cast<float *>(shared_storage);
            const int groupThread = projection_warp * 32 + lane;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                projections[group * kRows * ColumnsPerBlock + groupThread * 4 + i] = cells[i];
          }
        }
#endif
        for (int partition = 0; partition < (directFragments ? 0 : k_partitions); ++partition)
        {
            float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int block_begin = partition * blocks_per_partition;
            const int block_end = min(
                blocks_per_row,
                block_begin + blocks_per_partition);

            for (int block = block_begin; block < block_end; ++block)
            {
                uint32_t a_fragment[4], b_fragment[2];
                if constexpr (directFragments)
                {
                    // The m16n8k32 fragment lane map is independent of CTA residency.
                    // No warp consumes another warp's activation/weight staging.
                    const int r = lane / 4;
                    loadDirectGroupedFragments<CodebookId>(a_fragment, b_fragment, A_int8, K, block,
                        r < active_rows ? original_rows[r] : -1,
                        r + 8 < active_rows ? original_rows[r + 8] : -1,
                        descriptor.payload, N, column_base + r, lane);
                }
                else
                {
                if (threadIdx.x < 32)
                {
                    const int local_row = static_cast<int>(threadIdx.x) >> 1;
                    const int half = static_cast<int>(threadIdx.x) & 1;
                    int4 activation = make_int4(0, 0, 0, 0);
                    if (local_row < active_rows)
                    {
                        activation = *reinterpret_cast<const int4 *>(
                            A_int8 + static_cast<size_t>(original_rows[local_row]) * K +
                            block * kQuantBlock + half * sizeof(int4));
                    }
                    *reinterpret_cast<int4 *>(
                        shared_a + local_row * kQuantBlock +
                        half * sizeof(int4)) = activation;
                }

                decodeMmaWeightFragment<CodebookId>(
                    descriptor,
                    shared_b,
                    block,
                    N,
                    column_base,
                    lane);
                __syncthreads();

                loadMmaA(
                    a_fragment,
                    reinterpret_cast<const int *>(shared_a),
                    lane);
                loadMmaB(
                    b_fragment,
                    reinterpret_cast<const int *>(shared_b),
                    lane);
                }

                int32_t dot_lo[4] = {0, 0, 0, 0};
                int32_t dot_hi[4] = {0, 0, 0, 0};
                if constexpr (llaminar2::cuda_native_quantised::
                                  CodebookTraits<CodebookId>::is_dual_scale)
                {
                    const uint32_t b_lo[2] = {b_fragment[0], 0u};
                    const uint32_t b_hi[2] = {0u, b_fragment[1]};
                    mmaM16N8K32(dot_lo, a_fragment, b_lo);
                    mmaM16N8K32(dot_hi, a_fragment, b_hi);
                }
                else
                {
                    mmaM16N8K32(dot_lo, a_fragment, b_fragment);
                }

#pragma unroll
                for (int element = 0; element < 4; ++element)
                {
                    const int local_row = mmaFragmentRow(lane, element);
                    const int column =
                        column_base + mmaFragmentColumn(lane, element);
                    if (local_row >= active_rows || column >= N)
                        continue;

                    const size_t linear =
                        static_cast<size_t>(block) * N + column;
                    const uint8_t *payload =
                        descriptor.payload + linear * kPayloadBytes;
                    const float activation_scale = scales_A[
                        static_cast<size_t>(original_rows[local_row]) * blocks_per_row +
                        block];
                    const float contribution = contributionFromMma<CodebookId>(
                        directFragments ? nullptr : shared_a + local_row * kQuantBlock,
                        dot_lo[element],
                        dot_hi[element],
                        payload,
                        weight_meta,
                                ::llaminar2::native_quantised_scale::blockMajorAddress(weight_meta, block, column, N),
                        activation_scale, descriptor.codebook_id);
                    partial[element] = __fadd_rn(
                        partial[element],
                        contribution);
                }
                if constexpr (!directFragments) __syncthreads();
            }

#pragma unroll
            for (int element = 0; element < 4; ++element)
            {
                total[element] = __fadd_rn(
                    total[element],
                    partial[element]);
            }
        }

        /*
         * The final loop barrier makes the operand lifetime end uniformly.
         * Reuse the same shared allocation for gate/up FP32 fragments so this
         * fusion does not trade global traffic for a larger residency burden.
         */
        float *shared_projections =
            reinterpret_cast<float *>(shared_storage);
        const int projection = is_up_projection ? 1 : 0;
#pragma unroll
        for (int element = 0; element < 4; ++element)
        {
            const int local_row = mmaFragmentRow(lane, element);
            const int local_column =
                projection_warp * kColumnsPerWarp +
                mmaFragmentColumn(lane, element);
            const int column =
                LLAMINAR_IMMA_COLUMN_TILE * ColumnsPerBlock + local_column;
            if (!directFragments && local_row < active_rows && column < N)
            {
                shared_projections[
                    (projection * kRows + local_row) * ColumnsPerBlock +
                    local_column] = total[element];
            }
        }
#if defined(LLAMINAR_IMMA_DEFER_PARALLEL_EPILOGUE)
        if (threadIdx.x == 0u)
            LLAMINAR_IMMA_BIND_PARALLEL_EPILOGUE;
        // The resident CTA executes a single common join after dispatch.
#else
        __syncthreads();
        llaminar2::cuda::moe::publishGroupedParallelGateUpActivation<ColumnsPerBlock, Geometry::gate_up_warps>(
            shared_projections, LLAMINAR_IMMA_COLUMN_TILE, grouped_row_base, active_rows, N, swiglu_limit,
            swiglu_int8, swiglu_scales);
#endif
