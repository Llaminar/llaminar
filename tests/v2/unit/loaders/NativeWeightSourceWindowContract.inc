/**
 * @file NativeWeightSourceWindowContract.inc
 * @brief Real common reader preserves native byte rectangles larger than its admitted arena.
 *
 * Included in the existing all-format original GGUF fixture. This tests source
 * I/O, allocation extent and byte ownership; it grants no prepared/native worker
 * readiness and does not substitute for model execution.
 */
TEST_P(ModelLoaderExpertSelectionTest, CommonNativeReaderStreamsBeyondCapWithExactOriginalBytes)
{
    rebuildProjectionSource(true,kTensorName,400);
    const auto* source_info=loader_->ggufDirectory()->findTensor(kTensorName);
    ASSERT_NE(source_info,nullptr);
    const auto source_mapping=loader_->getMmapRegion(source_info);ASSERT_TRUE(source_mapping);
    EXPECT_EQ(bufferedCPUJointMappedRSSKiB(*source_mapping),0u);
    const auto original=loader_->nativeWeightSourceGeometry(kTensorName);
    ASSERT_EQ(original.original_type,expectedTensorType(GetParam()));
    const auto placement=loader_->nativeWeightSourcePlacement();
    const size_t cap=placement.physicalBytes<uint8_t>(4u*original.native_group_bytes);
    ASSERT_GT(bytes_per_expert_,cap);
    const auto geometry=resolveNativeWeightLoadStaging(
        {original.native_group_bytes,0,0,columns_/original.native_group_elements},placement,cap);
    PhysicalMemoryPlanBuilder budget;
    budget.add({0,DeviceId::cpu(),cap,cap},PhysicalMemoryOwner::WeightLoadStaging,geometry.physical_bytes);
    const auto memory=std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(budget.build()),0);
    size_t windows=0,useful=0;
    {
        auto arena=CPUStorageRoot<uint8_t>(geometry.native_bytes,PhysicalMemoryOwner::WeightLoadStaging,
            DeviceId::cpu(),placement,CPUStorageInitialization::Uninitialized).allocate(memory);
        ASSERT_EQ(arena.allocationBytes(),geometry.physical_bytes);
        size_t ordinal=0;
        for(const size_t expert:{size_t{4},size_t{0},size_t{2}}) {
            const NativeWeightSourceWindow range{.original_expert=expert,.selected_expert_ordinal=ordinal++,
                .first_row=0,.rows=kRowsPerExpert,.first_column=0,.columns=columns_,
                .native_row_bytes=bytes_per_expert_/kRowsPerExpert};
            size_t source_cursor=0;
            forEachNativeWeightSourceWindow(original,range,geometry.native_bytes,[&](const auto& window) {
                const auto live=window.nativeBytes();
                ASSERT_LE(live,arena.size());
                std::fill(arena.begin(),arena.end(),uint8_t{0xcd});
                loader_->readNativeWeightSourceWindow(kTensorName,window,
                    {reinterpret_cast<std::byte*>(arena.data()),live});
                const size_t offset=window.first_row*range.native_row_bytes+
                    window.first_column/original.native_group_elements*original.native_group_bytes;
                EXPECT_EQ(offset,source_cursor);
                EXPECT_EQ(window.original_expert,expert);
                EXPECT_EQ(window.selected_expert_ordinal,range.selected_expert_ordinal);
                EXPECT_EQ(std::memcmp(arena.data(),source_bytes_.data()+expert*bytes_per_expert_+offset,live),0);
                for(size_t i=live;i<arena.size();++i)ASSERT_EQ(arena[i],0xcd);
                EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::WeightLoadStaging,
                    PhysicalMemoryMaterializationKind::NewAllocation),geometry.physical_bytes);
                source_cursor+=live;useful+=live;++windows;
            });
            EXPECT_EQ(source_cursor,bytes_per_expert_);
        }
        EXPECT_EQ(useful,3u*bytes_per_expert_);
        EXPECT_GT(windows,3u*kRowsPerExpert);
        auto invalid=NativeWeightSourceWindow{.original_expert=0,.first_row=0,.rows=1,
            .first_column=columns_,.columns=original.native_group_elements,.native_row_bytes=original.native_group_bytes};
        std::fill(arena.begin(),arena.end(),uint8_t{0xcd});
        EXPECT_THROW(loader_->readNativeWeightSourceWindow(kTensorName,invalid,
            {reinterpret_cast<std::byte*>(arena.data()),original.native_group_bytes}),std::invalid_argument);
        for(const auto byte:arena)EXPECT_EQ(byte,0xcd);
        invalid.first_column=0;invalid.rows=0;
        EXPECT_THROW(loader_->readNativeWeightSourceWindow(kTensorName,invalid,
            {reinterpret_cast<std::byte*>(arena.data()),original.native_group_bytes}),std::invalid_argument);
        for(const auto byte:arena)EXPECT_EQ(byte,0xcd);
        invalid.rows=1;invalid.original_expert=kExpertCount;
        EXPECT_THROW(loader_->readNativeWeightSourceWindow(kTensorName,invalid,
            {reinterpret_cast<std::byte*>(arena.data()),original.native_group_bytes}),std::invalid_argument);
        for(const auto byte:arena)EXPECT_EQ(byte,0xcd);
    }
    EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::WeightLoadStaging,
        PhysicalMemoryMaterializationKind::NewAllocation),0u);
    EXPECT_EQ(bufferedCPUJointMappedRSSKiB(*source_mapping),0u);
}

/** @test Rank2 parser normalization cannot replace original non-square K/N source coordinates. */
TEST_P(ModelLoaderExpertSelectionTest, CommonNativeReaderRestoresNonSquareOrdinaryAxes)
{
    constexpr const char* name="blk.7.ffn_gate.weight";
    rebuildProjectionSource(true,name,400,2);
    const auto original=loader_->nativeWeightSourceGeometry(name);
    EXPECT_EQ(original.original_shape,(std::vector<size_t>{columns_,kRowsPerExpert}));
    const auto normalized=loader_->getTensorShape(name);ASSERT_TRUE(normalized);
    EXPECT_EQ(*normalized,(std::vector<size_t>{kRowsPerExpert,columns_}));
    const auto* info=loader_->ggufDirectory()->findTensor(name);ASSERT_NE(info,nullptr);
    const auto mapping=loader_->getMmapRegion(info);ASSERT_TRUE(mapping);
    EXPECT_EQ(bufferedCPUJointMappedRSSKiB(*mapping),0u);
    const auto placement=loader_->nativeWeightSourcePlacement();
    const size_t row_bytes=bytes_per_expert_/kRowsPerExpert;
    for(const size_t useful_capacity:{4u*original.native_group_bytes,bytes_per_expert_}) {
        const size_t cap=placement.physicalBytes<uint8_t>(useful_capacity);
        const auto geometry=resolveNativeWeightLoadStaging({original.native_group_bytes,0,0,
            bytes_per_expert_/original.native_group_bytes},placement,cap);
        PhysicalMemoryPlanBuilder budget;
        budget.add({0,DeviceId::cpu(),cap,cap},PhysicalMemoryOwner::WeightLoadStaging,geometry.physical_bytes);
        const auto memory=std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(budget.build()),0);
        size_t cursor=0,windows=0;
        {
            auto arena=CPUStorageRoot<uint8_t>(geometry.native_bytes,PhysicalMemoryOwner::WeightLoadStaging,
                DeviceId::cpu(),placement,CPUStorageInitialization::Uninitialized).allocate(memory);
            const NativeWeightSourceWindow range{.first_row=0,.rows=kRowsPerExpert,
                .first_column=0,.columns=columns_,.native_row_bytes=row_bytes};
            forEachNativeWeightSourceWindow(original,range,geometry.native_bytes,[&](const auto& window) {
                const size_t live=window.nativeBytes();ASSERT_LE(live,arena.size());
                std::fill(arena.begin(),arena.end(),uint8_t{0xcd});
                loader_->readNativeWeightSourceWindow(name,window,{reinterpret_cast<std::byte*>(arena.data()),live});
                const size_t offset=window.first_row*row_bytes+
                    window.first_column/original.native_group_elements*original.native_group_bytes;
                EXPECT_EQ(offset,cursor);
                EXPECT_EQ(std::memcmp(arena.data(),source_bytes_.data()+offset,live),0);
                for(size_t i=live;i<arena.size();++i)ASSERT_EQ(arena[i],0xcd);
                cursor+=live;++windows;
            });
            EXPECT_EQ(cursor,bytes_per_expert_);
            if(useful_capacity<row_bytes)EXPECT_GT(windows,kRowsPerExpert);
            else EXPECT_EQ(windows,1u);
        }
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::WeightLoadStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),0u);
    }
    EXPECT_EQ(bufferedCPUJointMappedRSSKiB(*mapping),0u);
}

/**
 * @test Concurrent contiguous and multi-batch strided native source reads stay exact and fault zero mmap pages.
 */
TEST(ModelLoaderNativeWindowConcurrentPread,
     ConcurrentContiguousAndMultiBatchStridedReadsPreserveExactBytesWithoutMmapFaults)
{
    constexpr const char *kTensorName = "blk.0.ffn_down_exps.weight";
    constexpr GGUFTensorType kType = GGUFTensorType::Q4_K;
    constexpr size_t kColumns = 1024u; // 4 Q4_K super-blocks -> 576 B/row
    constexpr size_t kRows = 700u;     // 700 * 576 = 403,200 B (> 256 KiB batch scratch)
    constexpr size_t kExperts = 6u;
    constexpr size_t kBlockElements = 256u;
    constexpr size_t kBlockBytes = 144u;
    constexpr size_t kRowBytes = (kColumns / kBlockElements) * kBlockBytes;
    constexpr size_t kExpertBytes = kRows * kRowBytes;

    std::vector<uint8_t> source_bytes(kExperts * kExpertBytes);
    for (size_t e = 0; e < kExperts; ++e)
    {
        for (size_t r = 0; r < kRows; ++r)
        {
            for (size_t b = 0; b < kRowBytes; ++b)
            {
                source_bytes[e * kExpertBytes + r * kRowBytes + b] =
                    static_cast<uint8_t>(((e + 1u) * 37u + r * 13u + b * 7u) & 0xFFu);
            }
        }
    }

    const auto model_path = std::filesystem::temp_directory_path() /
                            ("llaminar_concurrent_pread_" +
                             std::to_string(reinterpret_cast<uintptr_t>(&source_bytes)) + ".gguf");
    {
        std::ofstream stream(model_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(stream.is_open());
        stream.write("GGUF", 4);
        const auto write_u32 = [&](uint32_t v) { stream.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        const auto write_u64 = [&](uint64_t v) { stream.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        write_u32(3u);
        write_u64(1u);
        write_u64(0u);
        const uint64_t name_len = std::strlen(kTensorName);
        write_u64(name_len);
        stream.write(kTensorName, static_cast<std::streamsize>(name_len));
        write_u32(3u);
        write_u64(kColumns);
        write_u64(kRows);
        write_u64(kExperts);
        write_u32(static_cast<uint32_t>(kType));
        write_u64(0u);
        const auto pos = static_cast<size_t>(stream.tellp());
        const size_t aligned = ((pos + 31u) / 32u) * 32u;
        for (size_t pad = pos; pad < aligned; ++pad)
            stream.put('\0');
        stream.write(reinterpret_cast<const char *>(source_bytes.data()),
                     static_cast<std::streamsize>(source_bytes.size()));
        ASSERT_TRUE(stream.good());
    }

    struct Cleanup
    {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{model_path};

    auto mpi_ctx = std::make_shared<MPIContext>(0, 1, MPI_COMM_NULL);
    TensorFactory factory(*mpi_ctx);
    ModelLoader loader(&factory);
    ASSERT_TRUE(loader.loadModel(model_path.string()));

    const auto *info = loader.ggufDirectory()->findTensor(kTensorName);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(loader.ggufDirectory()->findTensor("blk.999.nonexistent.weight"), nullptr);
    const auto mapping = loader.getMmapRegion(info);
    ASSERT_TRUE(mapping);
    EXPECT_EQ(bufferedCPUJointMappedRSSKiB(*mapping), 0u);

    std::atomic<size_t> mismatches{0};
    constexpr size_t kThreads = 8u;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (size_t t = 0; t < kThreads; ++t)
    {
        workers.emplace_back([&, t]()
        {
            for (size_t iter = 0; iter < 4u; ++iter)
            {
                const size_t expert = (t + iter) % kExperts;
                // 1) Multi-batch strided K-slice across all 700 rows (> 256 KiB span).
                const size_t k_shard = (t + iter) % 4u;
                const NativeWeightSourceWindow strided{
                    .original_expert = expert,
                    .selected_expert_ordinal = expert,
                    .first_row = 0u,
                    .rows = kRows,
                    .first_column = k_shard * kBlockElements,
                    .columns = kBlockElements,
                    .native_row_bytes = kBlockBytes};
                std::vector<std::byte> out(strided.nativeBytes(), std::byte{0xCC});
                loader.readNativeWeightSourceWindow(kTensorName, strided, out);
                for (size_t r = 0; r < kRows; ++r)
                {
                    const uint8_t *expected = source_bytes.data() + expert * kExpertBytes +
                                              r * kRowBytes + k_shard * kBlockBytes;
                    if (std::memcmp(out.data() + r * kBlockBytes, expected, kBlockBytes) != 0)
                    {
                        mismatches.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                }

                // 2) Partial row interval strided K-slice (2 blocks wide).
                const size_t two_shard = (t + iter) % 3u;
                const NativeWeightSourceWindow partial{
                    .original_expert = expert,
                    .selected_expert_ordinal = expert,
                    .first_row = 137u,
                    .rows = 513u,
                    .first_column = two_shard * kBlockElements,
                    .columns = 2u * kBlockElements,
                    .native_row_bytes = 2u * kBlockBytes};
                std::vector<std::byte> pout(partial.nativeBytes(), std::byte{0xDD});
                loader.readNativeWeightSourceWindow(kTensorName, partial, pout);
                for (size_t r = 0; r < partial.rows; ++r)
                {
                    const uint8_t *expected = source_bytes.data() + expert * kExpertBytes +
                                              (partial.first_row + r) * kRowBytes + two_shard * kBlockBytes;
                    if (std::memcmp(pout.data() + r * partial.native_row_bytes, expected, partial.native_row_bytes) != 0)
                    {
                        mismatches.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                }

                // 3) Single-row strided window + contiguous full-K window.
                const NativeWeightSourceWindow single_row{
                    .original_expert = expert,
                    .selected_expert_ordinal = expert,
                    .first_row = 699u,
                    .rows = 1u,
                    .first_column = k_shard * kBlockElements,
                    .columns = kBlockElements,
                    .native_row_bytes = kBlockBytes};
                std::vector<std::byte> sout(single_row.nativeBytes(), std::byte{0xEE});
                loader.readNativeWeightSourceWindow(kTensorName, single_row, sout);
                const uint8_t *sexp = source_bytes.data() + expert * kExpertBytes +
                                      699u * kRowBytes + k_shard * kBlockBytes;
                if (std::memcmp(sout.data(), sexp, kBlockBytes) != 0)
                    mismatches.fetch_add(1u, std::memory_order_relaxed);

                const NativeWeightSourceWindow full_k{
                    .original_expert = expert,
                    .selected_expert_ordinal = expert,
                    .first_row = 100u,
                    .rows = 64u,
                    .first_column = 0u,
                    .columns = kColumns,
                    .native_row_bytes = kRowBytes};
                std::vector<std::byte> fout(full_k.nativeBytes(), std::byte{0xAA});
                loader.readNativeWeightSourceWindow(kTensorName, full_k, fout);
                const uint8_t *fexp = source_bytes.data() + expert * kExpertBytes + 100u * kRowBytes;
                if (std::memcmp(fout.data(), fexp, fout.size()) != 0)
                    mismatches.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    for (auto &w : workers)
        w.join();
    EXPECT_EQ(mismatches.load(), 0u);
    EXPECT_EQ(bufferedCPUJointMappedRSSKiB(*mapping), 0u);
}
