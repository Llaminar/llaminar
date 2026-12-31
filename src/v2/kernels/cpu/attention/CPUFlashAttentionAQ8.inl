/**
 * @file CPUFlashAttentionAQ8.inl
 * @brief Native anchored-key operand adapter for the canonical CPU FA2 scheduler.
 *
 * Included in CPUFlashAttentionKernelT. Checked original query/anchor programs
 * consume published AQ8 blocks directly through register-only decode/dot
 * fragments, never a reconstructed key head. Value accumulation reuses the
 * native Q8/TQ primitives and fixed-order summary reduction. Enclosing cache
 * owners retain all physical capacity, publication and request-lifetime authority.
 */

/**
 * @brief Execute attention on AQ8 keys and unchanged native compressed values.
 * @param Q FP32 query rows, grouped identically for serial and verifier calls.
 * @param K Immutable request-local keys, including their physical ring geometry.
 * @param V Matching physical value slots; TQ values carry their layer context.
 * @param output Caller-owned FP32 attention result.
 * @param seq_len Number of live query rows.
 * @param kv_len Visible logical key/value length.
 * @param n_heads Local query-head count.
 * @param n_kv_heads Local key/value-head count.
 * @param head_dim Complete codec head dimension.
 * @param causal Apply the usual causal mask.
 * @param window_size Optional sliding attention window.
 * @param position_offset Absolute position of the first query row in the view.
 * @param head_start Query-head sharding offset.
 * @param gqa_n_rep Explicit global query/KV grouping, or zero for local grouping.
 * @param execution_policy Existing typed attention schedule; arithmetic is fixed.
 * @param view Logical-to-physical ring mapping for this request.
 * @return False before execution if any typed operand contract is invalid.
 */
bool compute_aq8kv(
    const float *Q, const AttentionKeyQ8Tensor *K, const ITensor *V, float *output,
    int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
    bool causal, int window_size, int position_offset, int head_start, int gqa_n_rep,
    const attention::AttentionExecutionPolicy &execution_policy,
    const attention::AttentionKVLogicalView &view)
{
    if (!K || !V || K->heads() != static_cast<size_t>(n_kv_heads) ||
        K->head_dim() != head_dim || !view.validFor(kv_len) ||
        static_cast<size_t>(kv_len) > K->positions())
        return false;
    if (!view.isContiguous() && static_cast<size_t>(view.physical_row_capacity) != K->positions())
        return false;

    const auto with_values = [&]<TensorType Codec, typename ValueTensor>(const ValueTensor *values)
    {
        if (!values || values->shape() != K->shape()) return false;
        const TurboQuantContext *context = nullptr;
        size_t value_bytes = 0;
        if constexpr (Codec == TensorType::Q8_1)
            value_bytes = (head_dim / Q8_1Block::BLOCK_SIZE) * sizeof(Q8_1Block);
        else
        {
            context = values->turboquant_context();
            if (!context || values->head_dim() != head_dim) return false;
            value_bytes = values->block_bytes();
        }
        const auto rows_of = [&](const uint8_t *bank, size_t bytes) {
            return [&view, K, bank, bytes](int head) {
                return [&view, K, bank, bytes, head](int row) {
                    return reinterpret_cast<const std::byte *>(bank + K->block_index(view.physicalRow(row), head) * bytes);
                };
            };
        };
        return run_aq8kv<Codec>(Q, output, seq_len, kv_len, n_heads, n_kv_heads, head_dim, causal, window_size,
            position_offset, head_start, gqa_n_rep, execution_policy, K->anchor().data(), context,
            rows_of(K->blocks(), K->block_bytes()),
            rows_of(static_cast<const uint8_t *>(values->raw_data()), value_bytes));
    };
    switch (V->native_type())
    {
    case TensorType::Q8_1:
        return with_values.template operator()<TensorType::Q8_1>(dynamic_cast<const Q8_1Tensor *>(V));
    case TensorType::TQ4:
        return with_values.template operator()<TensorType::TQ4>(dynamic_cast<const TQ4Tensor *>(V));
    case TensorType::TQ8:
        return with_values.template operator()<TensorType::TQ8>(dynamic_cast<const TQ8Tensor *>(V));
    default: return false;
    }
}

/**
 * @brief The same attention over serving pages.
 * @param pages Retained pages of a q8_1, tq4 or tq layer; TQ pages name their value rotations.
 */
bool compute_paged_aq8(
    const float *Q, const CPUNativePagedKVView &pages, float *output, int seq_len, int n_heads,
    bool causal, int window_size, int position_offset, int head_start, int gqa_n_rep,
    const attention::AttentionExecutionPolicy &execution_policy)
{
    const auto run = [&]<TensorType Codec>()
    {
        if ((Codec == TensorType::Q8_1) != (pages.valueRotations() == nullptr)) return false;
        auto policy = execution_policy;
        if constexpr (Codec == TensorType::Q8_1)
            policy.q81_hadamard.v_basis = kv_hadamard::resolveKVHadamardValueBasis(pages.dimension());
        return run_aq8kv<Codec>(Q, output, seq_len, pages.rows(), n_heads, pages.heads(), pages.dimension(),
            causal, window_size, position_offset, head_start, gqa_n_rep, policy, pages.basis(0),
            pages.valueRotations(), [&](int head) { return pages.rowsOf(head, false); },
            [&](int head) { return pages.rowsOf(head, true); });
    };
    switch (pages.format())
    {
    case KVStorageFormat::Q8_1: return run.template operator()<TensorType::Q8_1>();
    case KVStorageFormat::TQ4: return run.template operator()<TensorType::TQ4>();
    case KVStorageFormat::TQ8: return run.template operator()<TensorType::TQ8>();
    default: return false;
    }
}

/**
 * @brief The arithmetic of compute_aq8kv() for any storage of the rows.
 * @tparam Codec Value codec: Q8_1, TQ4 or TQ8.
 * @param anchors Key basis of every KV head, one after the other.
 * @param context Value rotations of this layer; null for Q8_1.
 * @param key_rows Returns, for a KV head, the source of its key blocks by token.
 * @param value_rows The same for value blocks. Every thread takes its own sources.
 */
template <TensorType Codec, typename KeyRows, typename ValueRows>
bool run_aq8kv(
    const float *Q, float *output, int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
    bool causal, int window_size, int position_offset, int head_start, int gqa_n_rep,
    const attention::AttentionExecutionPolicy &execution_policy, const float *anchors,
    const TurboQuantContext *context, const KeyRows &key_rows, const ValueRows &value_rows)
{
    if (!Q || !output || seq_len <= 0 || kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        (gqa_n_rep <= 0 && n_heads % n_kv_heads != 0))
        return false;
    const auto launch = [&]<int D>()
    {
        KERNEL_PROFILE_SCOPE(KernelType::ATTENTION);
        constexpr bool q8_values = Codec == TensorType::Q8_1;
        using ValueBlock = std::conditional_t<Codec == TensorType::TQ4, TQ4Block<D>, TQ8Block<D>>;
        constexpr size_t value_bytes = q8_values ? (D / Q8_1Block::BLOCK_SIZE) * sizeof(Q8_1Block)
                                                 : sizeof(ValueBlock);
        const auto isa = cpu::attention_key_q8::resolveISA(cpu::attention_key_q8::ISA::Automatic);
        const int replicas = gqa_n_rep > 0 ? gqa_n_rep : n_heads / n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        constexpr auto pair = q8_values ? cpu::fa2_policy::CPUFA2KVStoragePair::AQ8_Q8_1
            : (Codec == TensorType::TQ4 ? cpu::fa2_policy::CPUFA2KVStoragePair::AQ8_TQ4
                                                   : cpu::fa2_policy::CPUFA2KVStoragePair::AQ8_TQ8);
        const int tile = detail::selectCPUFlashKVTile(pair, D, kv_len,
            sizeof(AttentionKeyQ8Block<D>), value_bytes, launch_policy_.explicit_kv_tile);
        const auto head_for_row = [&](int row)
        {
            return (gqa_n_rep > 0 ? head_start + row % n_heads : row % n_heads) / replicas;
        };
        // Validate the complete shard before workers dereference head-local data.
        if (head_for_row(0) < 0 || head_for_row(n_heads - 1) >= n_kv_heads) return false;

        struct NativeRow
        {
            const float *query = nullptr; ///< One immutable query; never rotated for AQ8 keys.
            const float *anchor = nullptr; ///< Request basis, shared read-only across partitions.
            int head = 0; ///< Explicit local KV head, independent of tensor layout.
        };
        const auto prepare = [&](int row, NativeRow &scratch)
        {
            scratch.query = Q + static_cast<size_t>(row) * D;
            scratch.head = head_for_row(row);
            scratch.anchor = anchors + static_cast<size_t>(scratch.head) * D;
        };
        const auto visible = [&](int row, int begin, int end)
        {
            const int position = position_offset + row / n_heads;
            return CPUFA2VisibleTile{
                .begin = std::clamp(window_size > 0 ? position - window_size + 1 : begin, begin, end),
                .end = std::clamp(causal ? position + 1 : end, begin, end)};
        };
        const auto score = [&](int, const NativeRow &scratch, int begin,
                               CPUFA2VisibleTile span, float *scores, float &maximum)
        {
            // Bind original query/basis geometry and exact ISA once before the
            // K loop. Each published block is consumed without a decoded head.
            const auto program = cpu::attention_key_q8::QueryDotTile<D, 1>::bind(
                {std::span<const float>(scratch.query, D)},
                std::span<const float>(scratch.anchor, D), isa);
            auto keys = key_rows(scratch.head);
            for (int row = span.begin; row < span.end; ++row)
            {
                const auto &block = *reinterpret_cast<const AttentionKeyQ8Block<D> *>(keys(row));
                const float value = program.dot(block)[0] * scale;
                scores[row - begin] = value;
                maximum = std::max(maximum, value);
            }
        };
        const auto accumulate = [&](int, const NativeRow &scratch, int begin,
                                    CPUFA2VisibleTile span, const float *scores,
                                    float maximum, float *partial, float &normalizer)
        {
            auto values = value_rows(scratch.head);
            for (int row = span.begin; row < span.end; ++row)
            {
                const float probability = std::exp(scores[row - begin] - maximum);
                normalizer += probability;
                const auto *value = reinterpret_cast<const uint8_t *>(values(row));
                if constexpr (q8_values)
                {
                    const auto *native = reinterpret_cast<const Q8_1Block *>(value);
                    for (int block = 0; block < D / Q8_1Block::BLOCK_SIZE; ++block)
                        accum_weighted_v_q8_1_block(partial + block * Q8_1Block::BLOCK_SIZE,
                                                   native + block, probability);
                }
                else if constexpr (Codec == TensorType::TQ4)
                    tq4_accum_weighted(partial, value, probability, D);
                else
                    tq8_accum_weighted(partial, value, probability, D);
            }
        };
        const auto finalize = [&](int row, float *merged, float normalizer)
        {
            if (normalizer > 0.0f)
                scale_vec(merged, (q8_values ? 1.0f : scale) / normalizer, D, false);
            else
                std::fill(merged, merged + D, 0.0f);
            float *destination = output + static_cast<size_t>(row) * D;
            if constexpr (q8_values)
            {
                if (execution_policy.q81_hadamard.v_basis != kv_hadamard::KVHadamardBasis::None)
                    kv_hadamard::applyInverseHadamardHost(merged, destination, D, execution_policy.q81_hadamard.v_basis, 0);
                else
                    std::memcpy(destination, merged, D * sizeof(float));
            }
            else
                apply_rotation_transpose(context->for_layer(head_for_row(row)).rotation(), merged, destination);
        };
        // Same query-to-KV head mapping as head_for_row(), so shared spans
        // are owned by exactly the rows that read them.
        return executePartitionedAttention<NativeRow>(
            planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                sizeof(AttentionKeyQ8Block<D>), value_bytes),
            seq_len, n_heads, kv_len, D, tile, causal, execution_policy, prepare, visible, score, accumulate, finalize);
    };
    switch (head_dim)
    {
    case 64: return launch.template operator()<64>();
    case 128: return launch.template operator()<128>();
    case 256: return launch.template operator()<256>();
    default: return false;
    }
}
