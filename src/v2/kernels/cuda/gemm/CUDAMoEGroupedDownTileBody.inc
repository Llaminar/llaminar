/**
 * @file CUDAMoEGroupedDownTileBody.inc
 * @brief Single-source original grouped IMMA Down arithmetic, independent of CTA placement.
 *
 * The enclosing standalone or resident owner validates its logical tile and
 * supplies the named shared-memory views. Keep the FP32 partition adds and
 * publication boundaries intact. Included inside a uniform whole-CTA body.
 */
        const auto descriptor = descriptors[expert];
        if (!llaminar2::cuda_native_quantised::native_quantised_descriptor_codebook_matches<CodebookId>(descriptor.codebook_id))
            return;
        if (!descriptorMatches<CodebookId>(descriptor, N, K) ||
            k_partitions <= 0)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

        constexpr int kRowGroups = kRows / 16;
        static_assert(kRows % 16 == 0 && kRowGroups >= 1);
        const int active_rows = min(kRows, count - local_first_row);
        const int grouped_row_base = group_offset + local_first_row;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int column_base =
            (LLAMINAR_IMMA_COLUMN_TILE * Geometry::projection_warps + warp) *
            kColumnsPerWarp;

        // Stream the narrow dominant formats through lane-owned shared slots.
        // The partition totals and integer MMA results must not stay live across
        // metadata decoding; the 128-lane plane stride keeps accesses bank-local.
        constexpr bool kStreamContributions =
            ColumnsPerBlock == 32 && (CodebookId == 4 || CodebookId == 13);
        constexpr int kStreamThreads = Geometry::projection_threads;
        // CB13 reuses the retired warp-private B tile for two high-dot planes;
        // only the remaining two high-dot planes need dedicated storage.
        constexpr int kStreamDotPlanes = CodebookId == 13 ? 6 : 4;
        LLAMINAR_IMMA_DOWN_SUMS;
        LLAMINAR_IMMA_DOWN_DOTS;
        const int stream_lane = static_cast<int>(threadIdx.x);
        constexpr bool kStageIQ4Metadata =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::is_iq4_lut && ColumnsPerBlock == 32;
        constexpr int kScaleColumns =
            Geometry::projection_warps * kColumnsPerWarp;
        constexpr int kOperandBytes =
            kRows * kQuantBlock +
            Geometry::projection_warps * kColumnsPerWarp * kQuantBlock;
        constexpr int kStagedMetadataWords =
            kStageIQ4Metadata ? kScaleColumns : 0;
        static_assert((kOperandBytes % sizeof(uint32_t)) == 0);
        LLAMINAR_IMMA_DOWN_STORAGE;
        auto *shared_bytes = reinterpret_cast<int8_t *>(shared_storage);
        int8_t *shared_a = shared_bytes;
        int8_t *shared_b =
            shared_bytes + kRows * kQuantBlock +
            warp * kColumnsPerWarp * kQuantBlock;
        uint32_t *shared_weight_scales =
            shared_storage + kOperandBytes / sizeof(uint32_t);

        constexpr int kPayloadBytes =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::
                payload_bytes;
        const auto weight_meta = ::llaminar2::native_quantised_scale::metadataPlanes(descriptor);
        const int blocks_per_row = K / kQuantBlock;
        const int blocks_per_partition =
            (blocks_per_row + k_partitions - 1) / k_partitions;
        if constexpr (kRowGroups == 1)
        {
        float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (kStreamContributions)
        {
#pragma unroll
            for (int element = 0; element < 4; ++element)
                streamed_sums[element * kStreamThreads + stream_lane] = 0.0f;
        }

#ifdef LLAMINAR_IMMA_RESIDENT_DOWN
        constexpr bool directFragments = kDirectGroupedFragments<CodebookId>;
#else
        constexpr bool directFragments = false;
#endif
#ifdef LLAMINAR_IMMA_DIRECT_STAGE
        if constexpr (directFragments && !kStreamContributions && ColumnsPerBlock == 64)
        {
          if (directStreamable<CodebookId>(descriptor, A_int8, N, K))
          {
            // Streamed schedule; same per-cell arithmetic (see helper).
            float cells[4];
            int group = 0, local = 0;
            const int tileBase = LLAMINAR_IMMA_COLUMN_TILE * ColumnsPerBlock;
            streamDirectTile<CodebookId, 1>(cells, group, local,
                reinterpret_cast<unsigned char *>(LLAMINAR_IMMA_DIRECT_STAGE), A_int8, scales_A, K, k_partitions,
                [&](int row) { return row < active_rows ? grouped_row_base + row : -1; }, descriptor.payload, descriptor.payload,
                reinterpret_cast<const uint8_t *>(::llaminar2::native_quantised_scale::metadataPlanes(descriptor).primary),
                reinterpret_cast<const uint8_t *>(::llaminar2::native_quantised_scale::metadataPlanes(descriptor).primary),
                N, tileBase);
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int local_row = mmaFragmentRow(lane, e), column = tileBase + local + mmaFragmentColumn(lane, e);
                if (local_row < active_rows && column < N)
                {
                    float value = cells[e];
                    if (route_weights)
                        value = __fmul_rn(route_weights[grouped_row_base + local_row], value);
                    output[static_cast<size_t>(grouped_row_base + local_row) * N + column] = value;
                }
            }
          }
          else
          {
            // Partition-parallel schedule over four 16-column groups (two
            // warps each); same per-cell arithmetic (see helper).
            constexpr int NG = 2, C = NG * 8;
            const int r = lane / 4;
            const int rows[2] = {r < active_rows ? grouped_row_base + r : -1,
                                 r + 8 < active_rows ? grouped_row_base + r + 8 : -1};
            const int group = warp / NG, sub = warp % NG;
            const int groupBase = LLAMINAR_IMMA_COLUMN_TILE * ColumnsPerBlock + group * C;
            float cells[4];
            directPartitionParallelGroup<CodebookId, NG, true>(cells,
                LLAMINAR_IMMA_DIRECT_STAGE + group * kDirectStageFloats<NG>,
                A_int8, scales_A, K, k_partitions, rows, descriptor.payload, weight_meta, N, groupBase, lane, sub);
            const int groupThread = sub * 32 + lane;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int cell = groupThread * 4 + i, local_row = cell / C, column = groupBase + cell % C;
                if (local_row < active_rows && column < N)
                {
                    float value = cells[i];
                    if (route_weights)
                        value = __fmul_rn(route_weights[grouped_row_base + local_row], value);
                    output[static_cast<size_t>(grouped_row_base + local_row) * N + column] = value;
                }
            }
          }
        }
#endif
        for (int partition = 0; partition < ((directFragments && !kStreamContributions) ? 0 : k_partitions); ++partition)
        {
            float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (kStreamContributions)
            {
#pragma unroll
                for (int element = 0; element < 4; ++element)
                    streamed_sums[(4 + element) * kStreamThreads + stream_lane] = 0.0f;
            }
            const int block_begin = partition * blocks_per_partition;
            const int block_end = min(
                blocks_per_row,
                block_begin + blocks_per_partition);

            for (int block = block_begin; block < block_end; ++block)
            {
                uint32_t a_fragment[4], b_fragment[2];
                if constexpr (directFragments)
                {
                    const int r = lane / 4;
                    loadDirectGroupedFragments<CodebookId>(a_fragment, b_fragment, A_int8, K, block,
                        r < active_rows ? grouped_row_base + r : -1,
                        r + 8 < active_rows ? grouped_row_base + r + 8 : -1,
                        descriptor.payload, N, column_base + r, lane);
                }
                else
                {
                /*
                 * Threads 0..31 issue exactly the 32 aligned vector loads that
                 * cover a 16x32 activation tile. Tail rows are explicit zeroes,
                 * so `ldmatrix` always observes a complete physical fragment.
                 */
                if (threadIdx.x < 32)
                {
                    const int local_row =
                        static_cast<int>(threadIdx.x) >> 1;
                    const int half = static_cast<int>(threadIdx.x) & 1;
                    int4 activation = make_int4(0, 0, 0, 0);
                    if (local_row < active_rows)
                    {
                        const int grouped_row = grouped_row_base + local_row;
                        activation = *reinterpret_cast<const int4 *>(
                            A_int8 + static_cast<size_t>(grouped_row) * K +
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
                if constexpr (kStageIQ4Metadata)
                {
                    if (lane < kColumnsPerWarp)
                    {
                        const int column = column_base + lane;
                        uint32_t scale_bits = 0;
                        if (column < N)
                        {
                            // The slot carries the normalized staged word (low 16 bits).
                            const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                                weight_meta, ::llaminar2::native_quantised_scale::blockMajorAddress(weight_meta, block, column, N));
                            scale_bits = words.primary;
                            if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::is_iq4_source_scale)
                                if (descriptor.codebook_id == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook)
                                    scale_bits |= uint32_t{words.secondary} << 16;
                        }
                        shared_weight_scales[
                            warp * kColumnsPerWarp + lane] = scale_bits;
                    }
                }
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

                if constexpr (kStreamContributions)
                {
                    if constexpr (CodebookId == 13)
                    {
                        // All lanes have loaded B into registers before any lane
                        // overwrites it. Each warp owns a disjoint aligned 256B
                        // tile: exactly two planes of 32 signed int32 dots. A is
                        // separate and remains live for the contribution helper.
                        __syncwarp();
                    }
#pragma unroll
                    for (int element = 0; element < 4; ++element)
                    {
                        streamed_dots[element * kStreamThreads + stream_lane] = dot_lo[element];
                        if constexpr (CodebookId == 13)
                        {
                            if (element < 2)
                                reinterpret_cast<int32_t *>(shared_b)[element * 32 + lane] = dot_hi[element];
                            else
                                streamed_dots[(2 + element) * kStreamThreads + stream_lane] = dot_hi[element];
                        }
                    }
                }

                // The four fragment elements read their metadata under one uniform
                // representation branch, so their loads overlap instead of each
                // element waiting behind its own branch (loadBlockMetadataAs()).
                const auto accumulate_elements = [&](auto metadata_form)
                {
    #pragma unroll (kStreamContributions ? 1 : 4)
                    for (int element = 0; element < 4; ++element)
                    {
                        const int local_row = mmaFragmentRow(lane, element);
                        const int column =
                            column_base + mmaFragmentColumn(lane, element);
                        if (local_row >= active_rows || column >= N)
                            continue;

                        const int grouped_row = grouped_row_base + local_row;
                        const float activation_scale = scales_A[
                            static_cast<size_t>(grouped_row) * blocks_per_row +
                            block];
                        const int32_t low_dot = kStreamContributions
                            ? streamed_dots[element * kStreamThreads + stream_lane]
                            : dot_lo[element];
                        [[maybe_unused]] int32_t high_dot = 0;
                        if constexpr (kStreamContributions && CodebookId == 13)
                            high_dot = element < 2
                                ? reinterpret_cast<const int32_t *>(shared_b)[element * 32 + lane]
                                : streamed_dots[(2 + element) * kStreamThreads + stream_lane];
                        else if constexpr (!kStreamContributions)
                            high_dot = dot_hi[element];
                        const float previous = kStreamContributions
                            ? streamed_sums[(4 + element) * kStreamThreads + stream_lane]
                            : partial[element];
                        float contribution;
                        if constexpr (kStageIQ4Metadata)
                        {
                            const int scale_index =
                                warp * kColumnsPerWarp +
                                mmaFragmentColumn(lane, element);
                            contribution = contributionFromStagedSymmetricMma<CodebookId>(
                                    low_dot,
                                    activation_scale,
                                    shared_weight_scales[scale_index], descriptor.codebook_id);
                        }
                        else
                        {
                            const size_t linear =
                                static_cast<size_t>(block) * N + column;
                            const uint8_t *payload =
                                descriptor.payload + linear * kPayloadBytes;
                            contribution = contributionFromMma<CodebookId, decltype(metadata_form)>(
                                    directFragments ? nullptr : shared_a + local_row * kQuantBlock,
                                    low_dot,
                                    high_dot,
                                    payload,
                                    weight_meta,
                                    ::llaminar2::native_quantised_scale::blockMajorAddress(weight_meta, block, column, N),
                                    activation_scale, descriptor.codebook_id);
                        }
                        const float next = __fadd_rn(previous, contribution);
                        if constexpr (kStreamContributions)
                            streamed_sums[(4 + element) * kStreamThreads + stream_lane] = next;
                        else
                            partial[element] = next;
                    }
                };
                if constexpr (kStageIQ4Metadata)
                    accumulate_elements(::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag<
                                        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>{});
                else
                    ::llaminar2::native_quantised_scale::withMetadataRepresentation<CodebookId>(weight_meta,
                                                                                               accumulate_elements);
                // Retire every contribution read (including CB13's aliased B
                // dots) before the next block decodes fresh operand bytes.
                if constexpr (!directFragments) __syncthreads();
            }

#pragma unroll
            for (int element = 0; element < 4; ++element)
            {
                if constexpr (kStreamContributions)
                    streamed_sums[element * kStreamThreads + stream_lane] = __fadd_rn(
                        streamed_sums[element * kStreamThreads + stream_lane],
                        streamed_sums[(4 + element) * kStreamThreads + stream_lane]);
                else
                    total[element] = __fadd_rn(total[element], partial[element]);
            }
        }

#pragma unroll
        for (int element = 0; element < 4; ++element)
        {
            const int local_row = mmaFragmentRow(lane, element);
            const int column =
                column_base + mmaFragmentColumn(lane, element);
            if (!(directFragments && !kStreamContributions) && local_row < active_rows && column < N)
            {
                float value = kStreamContributions
                    ? streamed_sums[element * kStreamThreads + stream_lane]
                    : total[element];
                if (route_weights)
                {
                    value = __fmul_rn(
                        route_weights[grouped_row_base + local_row], value);
                }
                output[
                    static_cast<size_t>(grouped_row_base + local_row) * N +
                    column] = value;
            }
        }
        }
        else
        {
            float total[kRowGroups][4] = {};

            if constexpr (kStreamContributions)
            {
#pragma unroll
                for (int g = 0; g < kRowGroups; ++g)
#pragma unroll
                    for (int element = 0; element < 4; ++element)
                        streamed_sums[(g * 8u + element) * kStreamThreads + stream_lane] = 0.0f;
            }

            for (int partition = 0; partition < k_partitions; ++partition)
            {
                float partial[kRowGroups][4] = {};
                if constexpr (kStreamContributions)
                {
#pragma unroll
                    for (int g = 0; g < kRowGroups; ++g)
#pragma unroll
                        for (int element = 0; element < 4; ++element)
                            streamed_sums[(g * 8u + 4u + element) * kStreamThreads + stream_lane] = 0.0f;
                }
                const int block_begin = partition * blocks_per_partition;
                const int block_end = min(
                    blocks_per_row,
                    block_begin + blocks_per_partition);

                for (int block = block_begin; block < block_end; ++block)
                {
                    uint32_t b_fragment[2];
                    /*
                     * Threads 0..(2*kRows-1) stage the complete kRows x 32
                     * activation tile. Tail rows are explicit zeroes, so
                     * `ldmatrix` always observes a complete physical 16x32
                     * fragment for every row group.
                     */
                    if (threadIdx.x < 2u * static_cast<unsigned>(kRows))
                    {
                        const int local_row =
                            static_cast<int>(threadIdx.x) >> 1;
                        const int half = static_cast<int>(threadIdx.x) & 1;
                        int4 activation = make_int4(0, 0, 0, 0);
                        if (local_row < active_rows)
                        {
                            const int grouped_row = grouped_row_base + local_row;
                            activation = *reinterpret_cast<const int4 *>(
                                A_int8 + static_cast<size_t>(grouped_row) * K +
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
                    if constexpr (kStageIQ4Metadata)
                    {
                        if (lane < kColumnsPerWarp)
                        {
                            const int column = column_base + lane;
                            uint32_t scale_bits = 0;
                            if (column < N)
                            {
                                // The slot carries the normalized staged word (low 16 bits).
                                const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                                    weight_meta, ::llaminar2::native_quantised_scale::blockMajorAddress(weight_meta, block, column, N));
                                scale_bits = words.primary;
                                if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::is_iq4_source_scale)
                                    if (descriptor.codebook_id == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook)
                                        scale_bits |= uint32_t{words.secondary} << 16;
                            }
                            shared_weight_scales[
                                warp * kColumnsPerWarp + lane] = scale_bits;
                        }
                    }
                    __syncthreads();

                    loadMmaB(
                        b_fragment,
                        reinterpret_cast<const int *>(shared_b),
                        lane);
#pragma unroll
                    for (int g = 0; g < kRowGroups; ++g)
                    {
                        uint32_t a_fragment[4];
                        const int group_active = min(16, count - local_first_row - g * 16);
                        const int group_row_base = grouped_row_base + g * 16;
                        loadMmaA(
                            a_fragment,
                            reinterpret_cast<const int *>(
                                shared_a + g * 16 * kQuantBlock),
                            lane);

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

                        if constexpr (kStreamContributions)
                        {
                            if constexpr (CodebookId == 13)
                            {
                                // All lanes have loaded B into registers before any
                                // lane overwrites it. Each warp owns a disjoint
                                // aligned 256B tile. A is separate and remains live.
                                __syncwarp();
                            }
#pragma unroll
                            for (int element = 0; element < 4; ++element)
                            {
                                streamed_dots[(g * kStreamDotPlanes + element) * kStreamThreads + stream_lane] = dot_lo[element];
                                if constexpr (CodebookId == 13)
                                {
                                    if (element < 2)
                                        reinterpret_cast<int32_t *>(shared_b)[element * 32 + lane] = dot_hi[element];
                                    else
                                        streamed_dots[(g * kStreamDotPlanes + 2 + element) * kStreamThreads + stream_lane] = dot_hi[element];
                                }
                            }
                        }

                        // The four fragment elements read their metadata under one
                        // uniform representation branch.
                        const auto accumulate_elements = [&](auto metadata_form)
                        {
    #pragma unroll (kStreamContributions ? 1 : 4)
                            for (int element = 0; element < 4; ++element)
                            {
                                const int local_row = mmaFragmentRow(lane, element);
                                const int column =
                                    column_base + mmaFragmentColumn(lane, element);
                                if (local_row >= group_active || column >= N)
                                    continue;

                                const int grouped_row = group_row_base + local_row;
                                const float activation_scale = scales_A[
                                    static_cast<size_t>(grouped_row) * blocks_per_row +
                                    block];
                                const int32_t low_dot = kStreamContributions
                                    ? streamed_dots[(g * kStreamDotPlanes + element) * kStreamThreads + stream_lane]
                                    : dot_lo[element];
                                int32_t high_dot = 0;
                                if constexpr (kStreamContributions && CodebookId == 13)
                                    high_dot = element < 2
                                        ? reinterpret_cast<const int32_t *>(shared_b)[element * 32 + lane]
                                        : streamed_dots[(g * kStreamDotPlanes + 2 + element) * kStreamThreads + stream_lane];
                                else if constexpr (!kStreamContributions)
                                    high_dot = dot_hi[element];
                                const float previous = kStreamContributions
                                    ? streamed_sums[(g * 8u + 4u + element) * kStreamThreads + stream_lane]
                                    : partial[g][element];
                                float contribution;
                                if constexpr (kStageIQ4Metadata)
                                {
                                    const int scale_index =
                                        warp * kColumnsPerWarp +
                                        mmaFragmentColumn(lane, element);
                                    contribution = contributionFromStagedSymmetricMma<CodebookId>(
                                            low_dot,
                                            activation_scale,
                                            shared_weight_scales[scale_index], descriptor.codebook_id);
                                }
                                else
                                {
                                    const size_t linear =
                                        static_cast<size_t>(block) * N + column;
                                    const uint8_t *payload =
                                        descriptor.payload + linear * kPayloadBytes;
                                    contribution = contributionFromMma<CodebookId, decltype(metadata_form)>(
                                            shared_a + (g * 16 + local_row) * kQuantBlock,
                                            low_dot,
                                            high_dot,
                                            payload,
                                            weight_meta,
                                            ::llaminar2::native_quantised_scale::blockMajorAddress(weight_meta, block, column, N),
                                            activation_scale, descriptor.codebook_id);
                                }
                                const float next = __fadd_rn(previous, contribution);
                                if constexpr (kStreamContributions)
                                    streamed_sums[(g * 8u + 4u + element) * kStreamThreads + stream_lane] = next;
                                else
                                    partial[g][element] = next;
                            }
                        };
                        if constexpr (kStageIQ4Metadata)
                            accumulate_elements(::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag<
                                                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>{});
                        else
                            ::llaminar2::native_quantised_scale::withMetadataRepresentation<CodebookId>(weight_meta,
                                                                                                       accumulate_elements);
                    }
                    // Retire every contribution read before the next block decodes
                    // fresh operand bytes.
                    __syncthreads();
                }

#pragma unroll
                for (int g = 0; g < kRowGroups; ++g)
#pragma unroll
                    for (int element = 0; element < 4; ++element)
                    {
                        if constexpr (kStreamContributions)
                            streamed_sums[(g * 8u + element) * kStreamThreads + stream_lane] = __fadd_rn(
                                streamed_sums[(g * 8u + element) * kStreamThreads + stream_lane],
                                streamed_sums[(g * 8u + 4u + element) * kStreamThreads + stream_lane]);
                        else
                            total[g][element] = __fadd_rn(total[g][element], partial[g][element]);
                    }
            }

#pragma unroll
            for (int g = 0; g < kRowGroups; ++g)
#pragma unroll
                for (int element = 0; element < 4; ++element)
                {
                    const int local_row = g * 16 + mmaFragmentRow(lane, element);
                    const int column =
                        column_base + mmaFragmentColumn(lane, element);
                    if (local_row < active_rows && column < N)
                    {
                        float value = kStreamContributions
                            ? streamed_sums[(g * 8u + element) * kStreamThreads + stream_lane]
                            : total[g][element];
                        if (route_weights)
                        {
                            value = __fmul_rn(
                                route_weights[grouped_row_base + local_row], value);
                        }
                        output[
                            static_cast<size_t>(grouped_row_base + local_row) * N +
                            column] = value;
                    }
                }
        }
