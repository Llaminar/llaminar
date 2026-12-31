/**
 * @file Test__GpuWorkspaceAllocationPolicy.cpp
 * @brief Source-level guards for capture-sensitive GPU workspace allocation policy.
 *
 * These architecture checks forbid hidden allocation, transfer and lifetime
 * repair paths. Named capture boundaries must share the production lowering
 * authority; device integration tests separately prove their runtime behavior.
 * Local rollback guards require typed LocalCheckpoint purpose while preserving
 * asynchronous event handoffs and the original source/snapshot lifetimes.
 */

#include <gtest/gtest.h>
#include "../SourceShardReader.h"
#include "../execution/local_execution/orchestrators/PrefixArchiveSourceContract.h"

#include "execution/moe/MoEWorkspaceRequirements.h"
#include "kernels/rocm/gemm/ROCmMoEProductionPrefillOverlayGenerated.inc"
#include "kernels/GDNDeviceStateBinding.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>
#include "utils/Logger.h"

namespace
{
    std::string stripCommentsAndStringLiterals(const std::string &source);

    std::filesystem::path repoRoot()
    {
#ifdef LLAMINAR_REPO_ROOT
        return std::filesystem::path(LLAMINAR_REPO_ROOT);
#else
        std::filesystem::path path = std::filesystem::current_path();
        while (!path.empty())
        {
            if (std::filesystem::exists(path / "src/v2") &&
                std::filesystem::exists(path / "tests/v2"))
            {
                return path;
            }
            path = path.parent_path();
        }
        return std::filesystem::current_path();
#endif
    }

    std::string readFile(const std::filesystem::path &path)
    {
        const std::string text = llaminar2::test_support::readSourceFileOrFamily(path);
        EXPECT_FALSE(text.empty()) << "Could not open " << path;
        return text;
    }

    std::string sliceBetween(const std::string &source,
                             const std::string &begin_marker,
                             const std::string &end_marker)
    {
        const size_t begin = source.find(begin_marker);
        EXPECT_NE(begin, std::string::npos) << "Missing begin marker: " << begin_marker;
        if (begin == std::string::npos)
        {
            return {};
        }
        const size_t end = source.find(end_marker, begin);
        EXPECT_NE(end, std::string::npos) << "Missing end marker: " << end_marker;
        if (end == std::string::npos)
        {
            return source.substr(begin);
        }
        return source.substr(begin, end - begin);
    }

    void expectNeedleBefore(const std::string &source,
                            const std::string &before,
                            const std::string &after,
                            const std::string &message)
    {
        const size_t before_pos = source.find(before);
        const size_t after_pos = source.find(after);
        ASSERT_NE(before_pos, std::string::npos) << "Missing required source marker: " << before;
        ASSERT_NE(after_pos, std::string::npos) << "Missing required source marker: " << after;
        EXPECT_LT(before_pos, after_pos) << message;
    }

    void expectNoRawGpuAllocationCalls(const std::string &source, const std::string &label)
    {
        const std::vector<std::string> forbidden = {
            "cudaMalloc(",
            "cudaMallocAsync(",
            "cudaFree(",
            "cudaFreeAsync(",
            "hipMalloc(",
            "hipExtMallocWithFlags(",
            "hipMallocAsync(",
            "hipFree(",
            "hipFreeAsync(",
        };

        for (const auto &needle : forbidden)
        {
            EXPECT_EQ(source.find(needle), std::string::npos)
                << label << " must use workspace/backend-owned buffers, not " << needle;
        }
    }

    bool hasRawGpuAllocationCall(const std::string &source)
    {
        const auto executable_source = stripCommentsAndStringLiterals(source);
        const std::vector<std::string> needles = {
            "cudaMalloc(",
            "cudaMallocAsync(",
            "cudaFree(",
            "cudaFreeAsync(",
            "hipMalloc(",
            "hipExtMallocWithFlags(",
            "hipMallocAsync(",
            "hipFree(",
            "hipFreeAsync(",
        };
        for (const auto &needle : needles)
        {
            if (executable_source.find(needle) != std::string::npos)
                return true;
        }
        return false;
    }

    std::string removeAsciiWhitespace(std::string source)
    {
        source.erase(
            std::remove_if(
                source.begin(),
                source.end(),
                [](unsigned char c)
                {
                    return std::isspace(c) != 0;
                }),
            source.end());
        return source;
    }

    std::string stripCommentsAndStringLiterals(const std::string &source)
    {
        std::string stripped;
        stripped.reserve(source.size());

        enum class State
        {
            Normal,
            LineComment,
            BlockComment,
            StringLiteral,
            CharLiteral,
        };

        State state = State::Normal;
        bool escaped = false;
        for (size_t i = 0; i < source.size(); ++i)
        {
            const char c = source[i];
            const char next = (i + 1 < source.size()) ? source[i + 1] : '\0';

            switch (state)
            {
            case State::Normal:
                if (c == '/' && next == '/')
                {
                    stripped.push_back(' ');
                    stripped.push_back(' ');
                    ++i;
                    state = State::LineComment;
                }
                else if (c == '/' && next == '*')
                {
                    stripped.push_back(' ');
                    stripped.push_back(' ');
                    ++i;
                    state = State::BlockComment;
                }
                else if (c == '"')
                {
                    stripped.push_back(' ');
                    state = State::StringLiteral;
                    escaped = false;
                }
                else if (c == '\'')
                {
                    stripped.push_back(' ');
                    state = State::CharLiteral;
                    escaped = false;
                }
                else
                {
                    stripped.push_back(c);
                }
                break;

            case State::LineComment:
                stripped.push_back(c == '\n' ? '\n' : ' ');
                if (c == '\n')
                    state = State::Normal;
                break;

            case State::BlockComment:
                if (c == '*' && next == '/')
                {
                    stripped.push_back(' ');
                    stripped.push_back(' ');
                    ++i;
                    state = State::Normal;
                }
                else
                {
                    stripped.push_back(c == '\n' ? '\n' : ' ');
                }
                break;

            case State::StringLiteral:
                stripped.push_back(c == '\n' ? '\n' : ' ');
                if (escaped)
                {
                    escaped = false;
                }
                else if (c == '\\')
                {
                    escaped = true;
                }
                else if (c == '"')
                {
                    state = State::Normal;
                }
                break;

            case State::CharLiteral:
                stripped.push_back(c == '\n' ? '\n' : ' ');
                if (escaped)
                {
                    escaped = false;
                }
                else if (c == '\\')
                {
                    escaped = true;
                }
                else if (c == '\'')
                {
                    state = State::Normal;
                }
                break;
            }
        }

        return stripped;
    }

    /**
     * @brief Find legacy placement calls while excluding the bool API declaration.
     * @param source C++ source whose comments and literals are ignored.
     * @return Whether any direct, qualified or member call remains.
     * @details Exclude only the declared method name, never its body: a tensor
     * override must not conceal a nested legacy call. This is the existing bool
     * tensor API, so unrelated signatures remain rejected rather than guessed.
     */
    bool hasExecutableEnsureOnDeviceCall(const std::string &source)
    {
        if (source.find("ensureOnDevice") == std::string::npos)
            return false;
        const auto executable_source = stripCommentsAndStringLiterals(source);
        static const std::regex declaration(
            R"(\bbool\s+(?:[A-Za-z_][A-Za-z_0-9]*\s*::\s*)*ensureOnDevice\s*\()");
        static const std::regex invocation(R"(\bensureOnDevice\s*\()");
        std::unordered_set<size_t> declarations;
        for (auto match = std::sregex_iterator(executable_source.begin(), executable_source.end(), declaration);
             match != std::sregex_iterator(); ++match)
        {
            declarations.insert(static_cast<size_t>(match->position()) +
                match->str().find("ensureOnDevice"));
        }
        for (auto match = std::sregex_iterator(executable_source.begin(), executable_source.end(), invocation);
             match != std::sregex_iterator(); ++match)
        {
            if (!declarations.contains(static_cast<size_t>(match->position())))
                return true;
        }
        return false;
    }

    bool hasExecutableStageDeviceAllocationCall(const std::string &source)
    {
        const auto executable_source = stripCommentsAndStringLiterals(source);
        const std::array<const char *, 14> forbidden = {
            "allocateOnDevice(",
            "allocateOnDevice (",
            "prepareDeviceInput(",
            "prepareDeviceInput (",
            "prepareDeviceOutput(",
            "prepareDeviceOutput (",
            "allocateDeviceStorage(",
            "allocateDeviceStorage (",
            ".prepareInput(",
            ".prepareInput (",
            ".prepareOutput(",
            ".prepareOutput (",
            "TransferEngine::instance().upload(",
            "TransferEngine::instance().upload (",
        };
        return std::any_of(
            forbidden.begin(),
            forbidden.end(),
            [&](const char *needle)
            {
                return executable_source.find(needle) != std::string::npos;
            });
    }

    bool hasNullStreamCudaKernelProfileScope(const std::string &source)
    {
        const auto executable_source = stripCommentsAndStringLiterals(source);
        return executable_source.find("CUDA_KERNEL_PROFILE_SCOPE(") != std::string::npos ||
               executable_source.find("CUDA_KERNEL_PROFILE_SCOPE (") != std::string::npos;
    }

    bool hasUncheckedSynchronizeStreamCall(const std::string &source)
    {
        const auto executable_source = stripCommentsAndStringLiterals(source);
        return executable_source.find("->synchronizeStream(") != std::string::npos ||
               executable_source.find("->synchronizeStream (") != std::string::npos;
    }

    bool isSourceFile(const std::filesystem::path &path)
    {
        const auto extension = path.extension().string();
        return extension == ".c" || extension == ".cc" ||
               extension == ".cpp" || extension == ".cxx" ||
               extension == ".cu" || extension == ".cuh" ||
               extension == ".hip" ||
               extension == ".h" || extension == ".hpp" ||
               extension == ".hxx" ||
               extension == ".inc" || extension == ".inl" ||
               extension == ".ipp";
    }

    bool isPhase138HygieneScannedFile(const std::filesystem::path &path)
    {
        if (isSourceFile(path))
            return true;
        const auto extension = path.extension().string();
        const auto filename = path.filename().string();
        return extension == ".md" || extension == ".cmake" ||
               filename == "CMakeLists.txt";
    }

    size_t countOccurrences(const std::string &source, const std::string &needle)
    {
        size_t count = 0;
        size_t pos = 0;
        while ((pos = source.find(needle, pos)) != std::string::npos)
        {
            ++count;
            pos += needle.size();
        }
        return count;
    }
} // namespace

TEST(Test__GpuWorkspaceAllocationPolicy, RawGpuMallocCallsStayInSanctionedSourceOwners)
{
    const auto root = repoRoot();
    const std::unordered_set<std::string> sanctioned = {
        "src/v2/backends/ComputeBackend.cpp",
        "src/v2/backends/cuda/CUDABackend.cu",
        "src/v2/backends/cuda/CUDABackendSampling.cu",
        "src/v2/backends/cuda/CUDATensorValidation.cu",
        "src/v2/backends/rocm/ROCmBackend.cpp",
        "src/v2/backends/rocm/ROCmBackendSampling.cpp",
        "src/v2/backends/rocm/ROCmTensorValidation.cpp",
        "src/v2/collective/backends/NCCLBackendCUDA.cu",
        "src/v2/collective/backends/RCCLBackendHIP.cpp",
        "src/v2/collective/coordinators/RCCLCoordinator.cpp",
    };

    std::vector<std::string> failures;
    const auto source_root = root / "src/v2";
    for (const auto &entry : std::filesystem::recursive_directory_iterator(source_root))
    {
        if (!entry.is_regular_file() || !isSourceFile(entry.path()))
            continue;
        const auto relative = std::filesystem::relative(entry.path(), root).generic_string();
        const auto source = readFile(entry.path());
        if (!hasRawGpuAllocationCall(source))
            continue;
        if (relative == "src/v2/collective/backends/ROCmPeerPushResources.cpp")
        {
            // The original collective owns both admitted allocations until
            // its captured consumers retire. Reject any other raw operation.
            auto remaining = removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
            for (const std::string call : {
                     "hipExtMallocWithFlags(&owner->slab_,owner->slab_lease_.bytes(),hipDeviceMallocUncached)",
                     "hipMalloc(&owner->table_,owner->table_lease_.bytes())",
                     "hipFree(table_)", "hipFree(slab_)"})
            {
                const auto position = remaining.find(call);
                ASSERT_NE(position, std::string::npos) << call;
                remaining.erase(position, call.size());
            }
            EXPECT_FALSE(hasRawGpuAllocationCall(remaining));
            continue;
        }
        if (relative == "src/v2/collective/backends/CUDAPeerPushResources.cpp")
        {
            // The original collective owns both admitted allocations until
            // its captured consumers retire. Reject any other raw operation.
            auto remaining = removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
            for (const std::string call : {
                     "cudaMalloc(&owner->slab_,owner->slab_lease_.bytes())",
                     "cudaMalloc(&owner->table_,owner->table_lease_.bytes())",
                     "cudaFree(table_)", "cudaFree(slab_)"})
            {
                const auto position = remaining.find(call);
                ASSERT_NE(position, std::string::npos) << call;
                remaining.erase(position, call.size());
            }
            EXPECT_FALSE(hasRawGpuAllocationCall(remaining));
            continue;
        }
        if (sanctioned.find(relative) == sanctioned.end())
            failures.push_back(relative);
    }

    EXPECT_TRUE(failures.empty()) << [&]
    {
        std::ostringstream out;
        out << "Raw cudaMalloc/hipMalloc calls must stay in sanctioned low-level allocation owners. "
               "Use DeviceWorkspaceManager/IWorkspaceConsumer or backend allocation APIs instead.\n";
        for (const auto &failure : failures)
            out << failure << '\n';
        return out.str();
    }();
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDARowMajorPreparationCannotRunInsideDispatch)
{
    const auto source = stripCommentsAndStringLiterals(readFile(
        repoRoot() /
        "src/v2/kernels/cuda/gemm/CUDANativeQuantisedGemvShardImpl.cu.inc"));
    ASSERT_FALSE(source.empty());

    const auto dispatch_source = sliceBetween(
        source,
        "bool dispatchCodebook(",
        "CUDAGemvContext *cudaGemvContext_create");
    ASSERT_FALSE(dispatch_source.empty());

    EXPECT_EQ(
        dispatch_source.find("cudaRowMajorWeights_create("),
        std::string::npos)
        << "ROWPAR weights must be prepared before dispatch; launch selectors "
           "cannot allocate or transpose persistent weight storage";
}

TEST(Test__GpuWorkspaceAllocationPolicy, KVCacheBatchSlicesCarryExactDeviceAndStream)
{
    const auto root = repoRoot();
    const auto stage = stripCommentsAndStringLiterals(readFile(
        root /
        "src/v2/execution/compute_stages/stages/KVCacheAppendStage.cpp"));
    const auto prepared_view = stripCommentsAndStringLiterals(readFile(
        root / "src/v2/tensors/GpuTensorView.h"));
    const auto cuda_adapter = stripCommentsAndStringLiterals(readFile(
        root /
        "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTensorAdapter.cpp"));
    const auto rocm_adapter = stripCommentsAndStringLiterals(readFile(
        root /
        "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp"));

    EXPECT_EQ(
        countOccurrences(stage, "PreparedGpuTensorView"),
        2u)
        << "Batched K and V slices must use the stream-qualified prepared view";
    EXPECT_FALSE(
        std::regex_search(
            stage,
            std::regex(R"((^|[^[:alnum:]_])GpuTensorView[[:space:]]+k_view[[:space:]]*\()")))
        << "The ordinal-only generic view loses backend and producer ordering";
    EXPECT_NE(
        prepared_view.find("friend class KVCacheAppendStage"),
        std::string::npos)
        << "Only KVCacheAppendStage may mint prepared device-slice authority";
    EXPECT_NE(
        prepared_view.find(
            "GpuTensorView(void *, size_t, size_t, TensorType, int) = delete"),
        std::string::npos)
        << "GpuTensorView must reject backend-ambiguous integer ordinals; "
           "every view must carry an explicit CUDA or ROCm DeviceId";
    for (const auto &[backend, source] : {
             std::pair{"CUDA", &cuda_adapter},
             std::pair{"ROCm", &rocm_adapter}})
    {
        EXPECT_NE(
            source->find("dynamic_cast<const PreparedGpuTensorView *>"),
            std::string::npos)
            << backend;
        EXPECT_NE(
            source->find("isPreparedFor(target, gpu_stream)"),
            std::string::npos)
            << backend;
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, LocalTPCollectiveExecutionCannotAllocateScratch)
{
    const std::string source =
        readFile(repoRoot() / "src/v2/collective/LocalTPContext.cpp");
    ASSERT_FALSE(source.empty());

    const auto methodBody = [&](const std::string &begin_marker,
                                const std::string &end_marker)
    {
        const size_t begin = source.find(begin_marker);
        EXPECT_NE(begin, std::string::npos)
            << "Missing LocalTP allocation-policy marker: " << begin_marker;
        if (begin == std::string::npos)
            return std::string{};
        const size_t end = source.find(end_marker, begin + begin_marker.size());
        EXPECT_NE(end, std::string::npos)
            << "Missing LocalTP allocation-policy end marker: " << end_marker;
        return stripCommentsAndStringLiterals(
            end == std::string::npos
                ? source.substr(begin)
                : source.substr(begin, end - begin));
    };

    const std::string plain_allreduce = methodBody(
        "bool LocalTPContext::allreduceOnStream(",
        "bool LocalTPContext::allreduce(const TensorBase *input");
    const std::string bundled_allreduce = methodBody(
        "bool LocalTPContext::allreduceWithSidebandsOnStream(",
        "bool LocalTPContext::collectiveSidebandOnStream(");
    const std::string scratch_requirement = methodBody(
        "void *LocalTPContext::requireReservedFp16Scratch(",
        "bool LocalTPContext::reserveCollectiveResources(");

    for (const auto &[label, body] : std::array{
             std::pair{"allreduceOnStream", plain_allreduce},
             std::pair{"allreduceWithSidebandsOnStream", bundled_allreduce},
             std::pair{"requireReservedFp16Scratch", scratch_requirement}})
    {
        EXPECT_EQ(body.find("->allocate("), std::string::npos)
            << label << " must never allocate device storage";
        EXPECT_EQ(body.find("->free("), std::string::npos)
            << label << " must never release device storage";
        EXPECT_EQ(body.find("reserveCollectiveResources("), std::string::npos)
            << label << " must not repair an incomplete setup reservation";
    }

    EXPECT_EQ(source.find("cudaFP16ScratchAlloc"), std::string::npos);
    EXPECT_EQ(source.find("rocmFP16ScratchAlloc"), std::string::npos);
    EXPECT_EQ(source.find("cudaCollectiveControlAlloc"), std::string::npos);
    EXPECT_EQ(source.find("rocmCollectiveControlAlloc"), std::string::npos);
    EXPECT_NE(plain_allreduce.find("requireReservedFp16Scratch("), std::string::npos);
    EXPECT_NE(bundled_allreduce.find("requireReservedFp16Scratch("), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, ComputeStagesCannotAllocateOrUploadGpuStorage)
{
    const auto root = repoRoot();
    const auto stages_root =
        root / "src/v2/execution/compute_stages/stages";
    const std::string heterogeneous_transport_boundary =
        "src/v2/execution/compute_stages/stages/MoELocalExpertStage.cpp";
    std::vector<std::string> failures;

    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(stages_root))
    {
        if (!entry.is_regular_file() || !isSourceFile(entry.path()))
            continue;
        const auto source = readFile(entry.path());
        const auto relative =
            std::filesystem::relative(entry.path(), root).generic_string();
        if (hasExecutableStageDeviceAllocationCall(source))
        {
            /*
             * This is the one graph-stage-shaped transport boundary: sparse
             * rows cross a heterogeneous CPU/GPU participant domain through
             * host packets, and the stage is explicitly non-capturable. Keep
             * the exception exact and visible; homogeneous CUDA/ROCm stages
             * are never permitted to inherit it.
             */
            if (relative != heterogeneous_transport_boundary)
                failures.push_back(relative);
        }
    }

    EXPECT_TRUE(failures.empty()) << [&]
    {
        std::ostringstream out;
        out << "Compute stages may launch work and publish writes, but they may "
               "not allocate GPU storage or upload host data. Declare arena "
               "buffers in StageBufferContract or bind DeviceWorkspaceManager "
               "storage before execution. This guard applies equally to CUDA "
               "and ROCm.\n";
        for (const auto &failure : failures)
            out << failure << '\n';
        return out.str();
    }();
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    GraphExecutionCannotRepairMissingWeightResidency)
{
    const auto root = repoRoot();
    const std::array<std::string, 2> executor_sources = {
        "src/v2/execution/local_execution/graph/DeviceGraphExecutor.cpp",
        "src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp",
    };

    for (const auto &relative : executor_sources)
    {
        const auto executable = stripCommentsAndStringLiterals(
            readFile(root / relative));
        EXPECT_EQ(
            executable.find("TransferEngine::prepareDeviceInput("),
            std::string::npos)
            << relative
            << " must fail on missing GPU weight residency instead of "
               "allocating or uploading during execution";
        EXPECT_NE(
            executable.find("TransferEngine::requireDeviceInput("),
            std::string::npos)
            << relative
            << " must validate exact residency and join producer ordering";
    }
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    PreparedKernelStateCannotMasqueradeAsRawTransferResidency)
{
    const auto source = stripCommentsAndStringLiterals(
        readFile(repoRoot() / "src/v2/transfer/TransferEngine.cpp"));
    const auto upload_body = sliceBetween(
        source,
        "TransferResult TransferEngine::uploadFull(",
        "TransferResult TransferEngine::downloadFull(");

    EXPECT_EQ(
        upload_body.find("hasPreparedDeviceState("),
        std::string::npos)
        << "A backend-owned packed representation is not a raw TensorBase "
           "allocation. TransferEngine must perform the requested raw upload "
           "or fail; it may not advertise success from unrelated prepared state.";
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    HeterogeneousSparseTransportIsTheOnlyStageOwnedDeviceTransferBoundary)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/MoELocalExpertStage.cpp");
    const auto header = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/MoELocalExpertStage.h");
    const auto executable = stripCommentsAndStringLiterals(source);
    const auto setup_boundary = sliceBetween(
        executable,
        "bool MoELocalExpertStage::preparePersistentBuffers()",
        "bool MoELocalExpertStage::prepareExpertGemmEngines(");
    const auto execution_boundary = sliceBetween(
        executable,
        "bool MoELocalExpertStage::execute(",
        "bool MoELocalExpertStage::validatePreparedWeights(");

    EXPECT_EQ(countOccurrences(setup_boundary, ".prepareInput("), 3u)
        << "setup must preallocate the three immutable sparse-packet inputs";
    EXPECT_EQ(countOccurrences(setup_boundary, ".prepareOutput("), 1u)
        << "setup must preallocate the immutable sparse-packet output";
    EXPECT_EQ(countOccurrences(execution_boundary, ".prepareInput("), 3u)
        << "the explicit heterogeneous boundary owns exactly three H2D inputs";
    EXPECT_EQ(countOccurrences(execution_boundary, ".prepareOutput("), 1u)
        << "the explicit heterogeneous boundary owns exactly one GPU output";
    EXPECT_EQ(countOccurrences(executable, ".prepareInput("), 6u)
        << "no other MoE local-expert path may own device input preparation";
    EXPECT_EQ(countOccurrences(executable, ".prepareOutput("), 2u)
        << "no other MoE local-expert path may own device output preparation";
    EXPECT_NE(
        setup_boundary.find("bindPinnedHostBuffer("),
        std::string::npos)
        << "model setup must bind the immutable backend-pinned bidirectional transfer family";
    EXPECT_EQ(execution_boundary.find("allocatePinned("), std::string::npos)
        << "local expert inference must never allocate pinned host memory";
    EXPECT_EQ(
        executable.find("backend->deviceToHostOnStream("),
        std::string::npos)
        << "stages must submit captured transfers through TransferEngine";
    EXPECT_EQ(
        countOccurrences(executable, "enqueuePinnedHostToDevice("), 3u)
        << "the retained participant graph must capture exactly three H2D inputs";
    EXPECT_EQ(
        countOccurrences(executable, "enqueueDeviceToPinnedHost("), 1u)
        << "the retained participant graph must capture exactly one D2H output";
    EXPECT_EQ(execution_boundary.find("orderCaptureStreamAfter("),
              std::string::npos)
        << "captured H2D nodes on the exact participant stream require no external replay handoff";
    EXPECT_NE(
        header.find("bool isGraphCapturable() const override { return false; }"),
        std::string::npos)
        << "The heterogeneous host-packet bridge must remain visibly excluded "
           "from native graph capture.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEKernelsDoNotOwnRawGpuAllocations)
{
    const auto root = repoRoot();
    expectNoRawGpuAllocationCalls(
        readFile(root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp"),
        "CUDA MoE kernel");
    expectNoRawGpuAllocationCalls(
        readFile(root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp"),
        "ROCm MoE kernel");
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    GDNKernelsConsumeOnlyCacheOwnedPersistentState)
{
    const auto root = repoRoot();
    const std::array<std::string, 6> kernel_sources = {
        "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNet.h",
        "src/v2/kernels/cuda/gdn/CUDAShortConvolution.h",
        "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu",
        "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNet.h",
        "src/v2/kernels/rocm/gdn/ROCmShortConvolution.h",
        "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip",
    };
    const std::array<const char *, 8> forbidden = {
        "allocateGPUState(",
        "allocateGPUScratch(",
        "cudaGDN_gpu_malloc(",
        "cudaGDN_gpu_free(",
        "rocmGDN_gpu_malloc(",
        "rocmGDN_gpu_free(",
        "backend->allocate(",
        "backend->free(",
    };

    for (const auto &relative : kernel_sources)
    {
        const auto executable = stripCommentsAndStringLiterals(
            readFile(root / relative));
        for (const char *needle : forbidden)
        {
            EXPECT_EQ(executable.find(needle), std::string::npos)
                << relative
                << " must consume cache-owned persistent state and stage-owned "
                   "scratch; hidden capacity repair is forbidden: "
                << needle;
        }
    }

    const auto tensor_api = stripCommentsAndStringLiterals(
        readFile(root / "src/v2/tensors/TensorKernels.h"));
    EXPECT_EQ(tensor_api.find("allocateGPUState("), std::string::npos);
    EXPECT_EQ(tensor_api.find("allocateGPUScratch("), std::string::npos);
    EXPECT_EQ(countOccurrences(tensor_api, "bindDeviceState("), 2u)
        << "Short-conv and recurrence expose one typed persistent-state "
           "binding contract each";
}

/**
 * @brief Prevent host-side request-bank validity from re-entering GPU GDN state.
 *
 * CUDA/HIP graph replay executes the recorded device operations without
 * re-running the C++ wrapper that originally submitted them. A host field that
 * claims a request-state bank is current therefore cannot describe graph-replay
 * state. Likewise, swapping a kernel's primary state pointer while constructing
 * local/full LocalTP graphs makes graph build order alter later bindings.
 *
 * Request-bank publication must remain an explicit device copy on the producer
 * stream, and LocalTP handoff stages must name the state geometry they consume.
 */
TEST(
    Test__GpuWorkspaceAllocationPolicy,
    GDNRequestBanksHaveImmutableBindingsAndDevicePublishedValidity)
{
    const auto root = repoRoot();
    const std::array<std::string, 4> kernel_headers = {
        "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNet.h",
        "src/v2/kernels/cuda/gdn/CUDAShortConvolution.h",
        "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNet.h",
        "src/v2/kernels/rocm/gdn/ROCmShortConvolution.h",
    };
    const std::array<const char *, 5> forbidden = {
        "request_state_bank_state_size_",
        "selectState(",
        "ensureActiveState(",
        "effective_state == gpu_state_",
        "active_state_size_",
    };

    for (const auto &relative : kernel_headers)
    {
        const auto executable = stripCommentsAndStringLiterals(
            readFile(root / relative));
        for (const char *needle : forbidden)
        {
            EXPECT_EQ(executable.find(needle), std::string::npos)
                << relative
                << " must not mirror device-state validity or mutate primary "
                   "state bindings on the host: "
                << needle;
        }
        EXPECT_NE(
            executable.find("publishLiveStateToRequestZero("),
            std::string::npos)
            << relative
            << " must publish the authoritative live row into request slot "
               "zero through an explicit stream-ordered device operation";
        EXPECT_NE(executable.find("stateForSize("), std::string::npos)
            << relative
            << " must resolve local/full state geometry without mutating the "
               "kernel's stable primary and secondary bindings";
    }

    const std::array<std::string, 1> handoff_sources = {
        "src/v2/execution/compute_stages/stages/GDNLiveStateAllGatherStage.cpp",
    };
    for (const auto &relative : handoff_sources)
    {
        const auto executable = stripCommentsAndStringLiterals(
            readFile(root / relative));
        EXPECT_EQ(executable.find("exportState("), std::string::npos)
            << relative
            << " must export the declared local/full geometry explicitly";
        EXPECT_EQ(executable.find("importState("), std::string::npos)
            << relative
            << " must import the declared local/full geometry explicitly";
        EXPECT_NE(executable.find("exportStateForSize("), std::string::npos)
            << relative
            << " must use the size-explicit state export contract";
        EXPECT_NE(executable.find("importStateForSize("), std::string::npos)
            << relative
            << " must use the size-explicit state import contract";
    }
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    HybridCachePlansGDNStateBeforeKernelConstruction)
{
    const auto root = repoRoot();
    const auto arena = stripCommentsAndStringLiterals(readFile(
        root / "src/v2/kernels/HybridGDNDeviceStateArena.h"));
    const auto factory = stripCommentsAndStringLiterals(readFile(
        root / "src/v2/kernels/KernelFactory.cpp"));
    const auto handoff = stripCommentsAndStringLiterals(readFile(
        root /
        "src/v2/execution/compute_stages/stages/GDNLiveStateAllGatherStage.cpp"));

    EXPECT_NE(arena.find("DeviceWorkspaceManager"), std::string::npos);
    EXPECT_NE(arena.find("zeroAll(initialization_stream)"), std::string::npos);
    EXPECT_EQ(arena.find("synchronize"), std::string::npos)
        << "Persistent state initialization is stream ordered, never host blocked";

    EXPECT_EQ(countOccurrences(factory, "bindDeviceState("), 2u)
        << "KernelFactory must bind both short-conv and recurrence state";
    EXPECT_EQ(factory.find("allocateGPUState("), std::string::npos);

    const auto compact_handoff = removeAsciiWhitespace(handoff);
    EXPECT_EQ(countOccurrences(handoff, "importStateForSize("), 1u)
        << "The typed handoff must have one generic exact-size import authority";
    EXPECT_EQ(countOccurrences(compact_handoff, "gather_state("), 2u)
        << "The generic handoff must run exactly once for each state owner";
    EXPECT_NE(
        compact_handoff.find("gather_state(params_.conv_kernel,*conv_shape,"),
        std::string::npos)
        << "The short-conv owner must receive its resolved linked-state geometry";
    EXPECT_NE(
        compact_handoff.find(
            "gather_state(params_.recurrence_kernel,*recurrence_shape,"),
        std::string::npos)
        << "The recurrence owner must receive its resolved linked-state geometry";
    EXPECT_EQ(handoff.find("allocateGPUState("), std::string::npos);
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    SingleGeometryGDNBindingRequiresCanonicalRequestZeroAlias)
{
    std::array<float, 16> request_states{};
    std::array<float, 8> duplicate_scalar_state{};

    llaminar2::GDNDeviceStateBinding canonical{
        .primary_state = request_states.data(),
        .primary_state_floats = 8,
        .request_state_bank = request_states.data(),
        .request_state_bank_floats = request_states.size(),
        .request_capacity = 2,
    };
    EXPECT_TRUE(canonical.valid());

    auto duplicate_owner = canonical;
    duplicate_owner.primary_state = duplicate_scalar_state.data();
    EXPECT_FALSE(duplicate_owner.valid())
        << "Single-geometry GPU GDN state must not create a second request-zero owner";
}

TEST(
    Test__GpuWorkspaceAllocationPolicy,
    DistinctGeometryGDNBindingKeepsScalarBanksOutsidePackedRequests)
{
    std::array<float, 8> local_state{};
    std::array<float, 16> full_state{};
    std::array<float, 32> request_states{};

    llaminar2::GDNDeviceStateBinding distinct{
        .primary_state = local_state.data(),
        .primary_state_floats = static_cast<int>(local_state.size()),
        .secondary_state = full_state.data(),
        .secondary_state_floats = static_cast<int>(full_state.size()),
        .request_state_bank = request_states.data(),
        .request_state_bank_floats = request_states.size(),
        .request_capacity = 2,
    };
    EXPECT_TRUE(distinct.valid());

    auto overlapping = distinct;
    overlapping.secondary_state = request_states.data();
    EXPECT_FALSE(overlapping.valid())
        << "Mixed-stride LocalTP geometry must not overlap a scalar owner with the packed bank";
}

/**
 * @test Only an FP32-gate router owns the CUDA Q8 gate cache.
 *
 * BF16/FP16 gates never bind it, yet it was reserved for every
 * MoE graph: 128 slots x 256 experts x 4096 = 144 MiB of dead device memory.
 * Expert stages never own it either.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, RouterQ8GateCacheIsDeclaredOnlyForFP32Gates)
{
    using llaminar2::MoEWorkspaceBuffers::CUDARouterGateCache;
    namespace moe = llaminar2::MoEWorkspaceBuffers;
    const auto q8 = moe::cudaRouting(512, 4096, 256, CUDARouterGateCache::Q8);
    const auto none = moe::cudaRouting(512, 4096, 256, CUDARouterGateCache::None);
    ASSERT_NE(q8.find(moe::CUDA_ROUTER_Q8_GATE_WEIGHTS), nullptr);
    ASSERT_NE(q8.find(moe::CUDA_ROUTER_Q8_GATE_SCALES), nullptr);
    EXPECT_EQ(none.find(moe::CUDA_ROUTER_Q8_GATE_WEIGHTS), nullptr);
    EXPECT_EQ(none.find(moe::CUDA_ROUTER_Q8_GATE_SCALES), nullptr);
    EXPECT_GE(q8.total_bytes_with_alignment() - none.total_bytes_with_alignment(), 144ull << 20);
    // The hidden-row Q8 scratch still exists for both: grouped decode uses it.
    EXPECT_NE(none.find(moe::DECODE_HIDDEN_INT8), nullptr);
    // At 512 rows / 1M context a default-Q8 projection declaration pushed the
    // TP2 serial family over its admitted BF16-router budget. Check both real
    // stage declarations, not just the factory with a hand-picked cache mode.
    const auto stages = repoRoot() / "src/v2/execution/compute_stages/stages";
    for (const auto *file : {"MoEIntermediateShardPipeline.cpp", "MoEProjectionPipeline.cpp"})
    {
        SCOPED_TRACE(file);
        const auto stage = stripCommentsAndStringLiterals(readFile(stages / file));
        const auto declaration = sliceBetween(stage, "MoEWorkspaceBuffers::cudaMoE(", "MoEWorkspaceBuffers::rocmMoE(");
        EXPECT_NE(declaration.find("MoEWorkspaceBuffers::CUDARouterGateCache::None"), std::string::npos);
    }
    for (const int rows : {512, 16384})
    {
        auto expert = moe::cudaMoE(rows, 4096, 1024, 256, 6, CUDARouterGateCache::None);
        expert.merge(moe::cudaRouting(rows, 4096, 256, CUDARouterGateCache::None));
        EXPECT_EQ(expert.find(moe::CUDA_ROUTER_Q8_GATE_WEIGHTS), nullptr);
        EXPECT_EQ(expert.find(moe::CUDA_ROUTER_Q8_GATE_SCALES), nullptr);
        EXPECT_NE(expert.find(moe::CUDA_GROUPED_DOWN_DESC_TABLES), nullptr);
        EXPECT_NE(expert.find(moe::DECODE_HIDDEN_INT8), nullptr);
        const auto nativeBytes = expert.total_bytes_with_alignment();
        expert.merge(moe::cudaRouting(rows, 4096, 256, CUDARouterGateCache::Q8));
        EXPECT_EQ(expert.total_bytes_with_alignment() - nativeBytes, 144ull << 20);
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEWorkspaceActiveExpertIdsCoversAllExperts)
{
    const int max_seq_len = 9;
    const int d_model = 2048;
    const int intermediate = 512;
    const int num_experts = 256;
    const int top_k = 8;

    const auto reqs = llaminar2::MoEWorkspaceBuffers::cudaMoE(
        max_seq_len, d_model, intermediate, num_experts, top_k);
    const auto *active_ids = reqs.find(llaminar2::MoEWorkspaceBuffers::GROUP_ACTIVE_EXPERT_IDS);
    ASSERT_NE(active_ids, nullptr);
    EXPECT_GE(active_ids->size_bytes, static_cast<size_t>(num_experts) * sizeof(int));
    const auto *expert_mask = reqs.find(llaminar2::MoEWorkspaceBuffers::GROUP_EXPERT_MASK);
    ASSERT_NE(expert_mask, nullptr);
    EXPECT_GE(
        expert_mask->size_bytes,
        static_cast<size_t>(llaminar2::MoEWorkspaceBuffers::kGroupedDescriptorTableSlots) *
            static_cast<size_t>(num_experts) * sizeof(uint8_t))
        << "Each graph-lifetime MoE owner needs an exclusive immutable mask slot";
    EXPECT_GT(static_cast<size_t>(num_experts), static_cast<size_t>(max_seq_len) * top_k)
        << "fixture must cover the small-token, many-expert regression";
}

/**
 * @brief Keep adaptive ROCm prefill planning in dedicated persistent storage.
 *
 * The captured planner publishes two live span lengths followed by independent
 * TM12 and TM16 work directories.  Reusing active-expert or routing metadata
 * for this mutable projection plan creates an ownership race between stages;
 * under-allocation instead permits a long-prefill replay to overwrite its
 * neighboring arena allocation.  Exercise tiny, representative, and large M
 * values so the sizing contract remains total rather than fitted to M=512.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ROCmAdaptivePrefillDirectoryHasDedicatedMTotalCapacity)
{
    using namespace llaminar2::MoEWorkspaceBuffers;
    constexpr int kModel = 2048;
    constexpr int kIntermediate = 512;
    constexpr int kTopK = 8;

    for (const int kExperts : {8, 32, 256})
    for (const int rows : {1, 2, 15, 16, 17, 512, 4096, 16384})
    {
        const std::size_t slots =
            static_cast<std::size_t>(rows) * kTopK;
        const std::size_t active = std::min<std::size_t>(slots, kExperts);
        const auto span_capacity = [=](std::size_t tile_rows)
        {
            return std::min(
                slots,
                active + (slots + tile_rows - 1) / tile_rows);
        };
        const std::size_t expected_words =
            std::max(2u + span_capacity(12u) + span_capacity(16u), span_capacity(4u));

        EXPECT_EQ(
            rocmAdaptivePrefillDirectoryWords(slots, kExperts),
            expected_words)
            << "rows=" << rows;

        const auto requirements = rocmMoE(
            rows, kModel, kIntermediate, kExperts, kTopK);
        const auto *directory = requirements.find(
            ROCM_PREFILL_WORK_DIRECTORY);
        ASSERT_NE(directory, nullptr) << "rows=" << rows;
        EXPECT_EQ(
            directory->size_bytes,
            expected_words * sizeof(uint32_t))
            << "rows=" << rows;
        EXPECT_STRNE(
            ROCM_PREFILL_WORK_DIRECTORY,
            GROUP_ACTIVE_EXPERT_IDS);
    }
}

/**
 * @brief Lock the installed Qwen 3.6 35B route-robust exact overlay.
 *
 * The generated table is intentionally model-name independent: prepared
 * codebooks, geometry, expert topology, and M form the complete capture-time
 * key.  This regression ensures the authenticated adaptive policy is selected
 * for that exact key while adjacent unswept M values continue to the total
 * generic policy instead of accidentally inheriting an exact winner.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ROCmQwen36_35B_M512SelectsEveryCertifiedProductionPrefillOverlay)
{
    using llaminar2::rocm::generated::ROCmMoEProductionPrefillOverlayConfig;
    using llaminar2::rocm::generated::selectROCmMoEProductionPrefillOverlay;

    struct ExpectedPolicy
    {
        uint8_t gateup_codebook;
        uint8_t down_codebook;
        uint8_t gateup_tile_m;
        uint16_t gateup_tile_n;
        uint8_t down_tile_m;
        uint16_t down_tile_n;
    };
    constexpr std::array expected{
        ExpectedPolicy{11, 8, 16, 128, 16, 256},
        ExpectedPolicy{13, 4, 20, 128, 16, 128},
        ExpectedPolicy{13, 8, 20, 128, 20, 128},
        ExpectedPolicy{13, 11, 20, 128, 20, 128},
    };

    for (const auto &policy : expected)
    {
        ROCmMoEProductionPrefillOverlayConfig config{};
        ASSERT_TRUE(selectROCmMoEProductionPrefillOverlay(
            policy.gateup_codebook,
            policy.down_codebook,
            /*hidden_size=*/2048,
            /*expert_width=*/512,
            /*expert_count=*/256,
            /*top_k=*/8,
            /*m=*/512,
            config));
        EXPECT_EQ(config.gateup_tile_m, policy.gateup_tile_m);
        EXPECT_EQ(config.gateup_tile_n, policy.gateup_tile_n);
        EXPECT_EQ(config.down_tile_m, policy.down_tile_m);
        EXPECT_EQ(config.down_tile_n, policy.down_tile_n);
    }

    ROCmMoEProductionPrefillOverlayConfig config{};
    EXPECT_FALSE(selectROCmMoEProductionPrefillOverlay(
        13, 11, 2048, 512, 256, 8,
        /*m=*/511,
        config));
    EXPECT_FALSE(selectROCmMoEProductionPrefillOverlay(
        13, 11, 2048, 512, 256, 8,
        /*m=*/513,
        config));
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEPersistentMetadataCapacityCoversEveryLayerAndGraphOwner)
{
    using namespace llaminar2::MoEWorkspaceBuffers;
    constexpr int kExperts = 256;

    EXPECT_EQ(
        kGroupedDescriptorTableSlots,
        kMaximumMoELayersPerDevice *
            kMaximumGroupedDescriptorOwnersPerMoELayer)
        << "Persistent descriptor capacity must be derived from both model "
           "depth and simultaneously retained graph-role ownership";
    EXPECT_GE(kMaximumGroupedDescriptorOwnersPerMoELayer, 8)
        << "A layer can retain ordinary, grouped-verifier, MTP-sidecar, and "
           "graph-topology descriptor identities at the same time";
    EXPECT_GE(kRuntimePointerTableSlots, kGroupedDescriptorTableSlots)
        << "Every persistent descriptor identity must have a matching runtime "
           "pointer-array identity";
    EXPECT_EQ(kRouterGateCacheSlots, kMaximumMoELayersPerDevice)
        << "Router weights are one immutable cache owner per model layer, not "
           "one copy per graph role";

    const std::size_t expected_descriptor_bytes =
        static_cast<std::size_t>(kGroupedDescriptorTableSlots) *
        static_cast<std::size_t>(kExperts) *
        sizeof(llaminar2::DeviceNativeQuantisedMatrixDesc);
    const auto cuda_requirements = cudaMoE(
        /*max_seq_len=*/16,
        /*d_model=*/2048,
        /*intermediate=*/512,
        kExperts,
        /*top_k=*/8);
    const auto rocm_requirements = rocmMoE(
        /*max_seq_len=*/16,
        /*d_model=*/2048,
        /*intermediate=*/512,
        kExperts,
        /*top_k=*/8);
    for (const auto *buffer_name : {
             CUDA_GROUPED_GATE_DESC_TABLES,
             CUDA_GROUPED_UP_DESC_TABLES,
             CUDA_GROUPED_DOWN_DESC_TABLES})
    {
        const auto *buffer = cuda_requirements.find(buffer_name);
        ASSERT_NE(buffer, nullptr) << buffer_name;
        EXPECT_EQ(buffer->size_bytes, expected_descriptor_bytes) << buffer_name;
    }
    for (const auto *buffer_name : {
             ROCM_GROUPED_GATE_DESC_TABLES,
             ROCM_GROUPED_UP_DESC_TABLES,
             ROCM_GROUPED_DOWN_DESC_TABLES})
    {
        const auto *buffer = rocm_requirements.find(buffer_name);
        ASSERT_NE(buffer, nullptr) << buffer_name;
        EXPECT_EQ(buffer->size_bytes, expected_descriptor_bytes) << buffer_name;
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, RuntimePrefillDescriptorsUseRetainedGraphOwnerSlots)
{
    using namespace llaminar2::MoEWorkspaceBuffers;
    constexpr int kExperts = 256;
    const std::size_t expected_descriptor_bytes =
        static_cast<std::size_t>(kGroupedDescriptorTableSlots) *
        static_cast<std::size_t>(kExperts) *
        sizeof(llaminar2::DeviceNativeQuantisedMatrixDesc);

    /*
     * Runtime descriptors are rewritten on device for each placement epoch.
     * They nevertheless remain captured-graph state because every graph records
     * the destination address.  The workspace must therefore provide the same
     * owner count and fixed stride as the immutable descriptor tables.
     */
    const auto cuda_requirements = cudaMoE(
        /*max_seq_len=*/16,
        /*d_model=*/2048,
        /*intermediate=*/512,
        kExperts,
        /*top_k=*/8);
    const auto rocm_requirements = rocmMoE(
        /*max_seq_len=*/16,
        /*d_model=*/2048,
        /*intermediate=*/512,
        kExperts,
        /*top_k=*/8);
    for (const auto *buffer_name : {
             CUDA_RUNTIME_PREFILL_GATE_DESC_TABLE,
             CUDA_RUNTIME_PREFILL_UP_DESC_TABLE,
             CUDA_RUNTIME_PREFILL_DOWN_DESC_TABLE})
    {
        const auto *buffer = cuda_requirements.find(buffer_name);
        ASSERT_NE(buffer, nullptr) << buffer_name;
        EXPECT_EQ(buffer->size_bytes, expected_descriptor_bytes) << buffer_name;
    }
    for (const auto *buffer_name : {
             ROCM_RUNTIME_PREFILL_GATE_DESC_TABLE,
             ROCM_RUNTIME_PREFILL_UP_DESC_TABLE,
             ROCM_RUNTIME_PREFILL_DOWN_DESC_TABLE})
    {
        const auto *buffer = rocm_requirements.find(buffer_name);
        ASSERT_NE(buffer, nullptr) << buffer_name;
        EXPECT_EQ(buffer->size_bytes, expected_descriptor_bytes) << buffer_name;
    }

    const auto root = repoRoot();
    const auto cuda_source = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto cuda_header = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.h");
    const auto rocm_source = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");
    const auto rocm_header = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.h");

    const auto cuda_runtime_execution = sliceBetween(
        cuda_source,
        "bool CUDAMoEKernel::executeGroupedPrefillProjectionFromPublishedRuntimePlan(",
        "bool CUDAMoEKernel::groupedExpertGateUpDecodeFromTable(");
    const auto rocm_runtime_execution = sliceBetween(
        rocm_source,
        "bool ROCmMoEKernel::executeGroupedPrefillProjectionFromPublishedRuntimePlan(",
        "bool ROCmMoEKernel::reduceCanonicalRouteContributions(");

    for (const auto &[backend, execution] : {
             std::pair{"CUDA", &cuda_runtime_execution},
             std::pair{"ROCm", &rocm_runtime_execution}})
    {
        SCOPED_TRACE(backend);
        EXPECT_NE(execution->find("gateup_table.workspace_slot"), std::string::npos)
            << backend << " runtime gate/up descriptors must inherit the "
                          "immutable gate/up table's retained lease identity";
        EXPECT_NE(execution->find("down_table.workspace_slot"), std::string::npos)
            << backend << " runtime down descriptors must inherit the immutable "
                          "down table's independently retained lease identity";
        EXPECT_NE(execution->find("bindGroupedDescriptorTableSlot("), std::string::npos)
            << backend << " runtime descriptor addresses must use validated "
                          "fixed-stride slot resolution";
        EXPECT_EQ(execution->find("acquirePersistentSlot("), std::string::npos)
            << backend << " graph execution must not acquire leases or enter "
                          "the host lease-registry mutex";
    }

    for (const auto &[backend, source, header] : {
             std::tuple{"CUDA", &cuda_source, &cuda_header},
             std::tuple{"ROCm", &rocm_source, &rocm_header}})
    {
        SCOPED_TRACE(backend);
        EXPECT_EQ(source->find("d_runtime_prefill_"), std::string::npos)
            << backend << " must not retain a device-wide mutable runtime "
                          "descriptor singleton";
        EXPECT_EQ(header->find("d_runtime_prefill_"), std::string::npos)
            << backend << " runtime descriptor ownership belongs to graph-local "
                          "execution pointers, not kernel-object members";
        EXPECT_EQ(source->find("ensureRuntimePrefillDescriptorCapacity"), std::string::npos);
        EXPECT_EQ(header->find("ensureRuntimePrefillDescriptorCapacity"), std::string::npos);
    }
}

/**
 * @brief Guard graph-captured MoE route scratch against pointer replacement.
 *
 * Runtime grouped kernels capture direct scratch addresses. A later prefill
 * bucket used to grow the runtime table, free those addresses, and leave older
 * verifier graphs reading recycled memory. Production graph construction must
 * now allocate one largest-participant arena per device, share it only among
 * stream/event-ordered graph roles, and treat every later capacity request as
 * validation rather than resize.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MoERouteScratchIsSharedPlannedAndImmutableBeforeCapture)
{
    const auto root = repoRoot();
    const auto graph_source =
        readFile(root / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto graph_header =
        readFile(root / "src/v2/models/qwen35moe/Qwen35MoEGraph.h");
    const auto runtime_source =
        readFile(root / "src/v2/execution/moe/MoERuntimeTable.cpp");
    const auto runtime_header =
        readFile(root / "src/v2/execution/moe/MoERuntimeTable.h");

    const auto factory = sliceBetween(
        graph_source,
        "IMoERuntimeTable *MoERoutedFFNService::moeRuntimeTableForDevice(",
        "void MoERoutedFFNService::registerRuntimeTableHistogramSyncIfNeeded(");
    const auto ensure = sliceBetween(
        runtime_source,
        "void DeviceMoERuntimeTable::ensurePrefillRouteScratchCapacity(",
        "bool DeviceMoERuntimeTable::prepareInactiveBank(");

    const auto compact_factory = removeAsciiWhitespace(factory);
    const auto compact_graph_source = removeAsciiWhitespace(graph_source);
    EXPECT_NE(
        compact_factory.find(
            "overlaySparseProtocolRowCapacity(core_.config(),device)"),
        std::string::npos)
        << "ordinary prefill and grouped verification must share the complete "
           "immutable sparse-protocol row envelope";
    EXPECT_NE(
        compact_graph_source.find(
            "resolveActivationBufferSeqLen(config.max_seq_len,device)"),
        std::string::npos)
        << "direct graph builders must retain the conservative largest-bucket fallback";
    EXPECT_NE(
        factory.find("resolveMTPRetainedTargetQueryRows(core_.config().mtp)"),
        std::string::npos)
        << "grouped verifier and request-batched MTP rows must contribute the "
           "complete retained setup capacity even while execution is disabled";
    EXPECT_EQ(
        factory.find("resolveMTPMaxTargetQueryRows(config_.mtp)"),
        std::string::npos)
        << "immutable route scratch must not regress from setup capacity to the active execution-policy width";
    EXPECT_NE(
        factory.find("moe_serial_route_scratch_arenas_"),
        std::string::npos)
        << "main and MTP graph roles need one device-scoped serial scratch owner";
    EXPECT_NE(
        factory.find("table_config.serial_route_scratch_arena = scratch_it->second"),
        std::string::npos)
        << "every production runtime table must bind the shared immutable arena";
    EXPECT_NE(
        graph_header.find("std::shared_ptr<DeviceMoESerialRouteScratchArena>"),
        std::string::npos);

    EXPECT_NE(
        ensure.find("if (serial_route_scratch_arena_)"),
        std::string::npos);
    EXPECT_NE(
        ensure.find("captured device addresses are immutable"),
        std::string::npos)
        << "capacity overflow must fail with an explicit graph-lifetime error";
    const size_t immutable_branch =
        ensure.find("if (serial_route_scratch_arena_)");
    const size_t mutable_resize =
        ensure.find("prefill_route_scratch_.resize");
    ASSERT_NE(immutable_branch, std::string::npos);
    ASSERT_NE(mutable_resize, std::string::npos);
    EXPECT_LT(immutable_branch, mutable_resize)
        << "the immutable production branch must return or throw before any "
           "legacy setup-only resize path";
    EXPECT_NE(
        runtime_header.find("usesImmutableSerialRouteScratch"),
        std::string::npos)
        << "integration tests need a semantic ownership query, not pointer guesses";
    EXPECT_NE(
        runtime_source.find(
            "\"moe_serial_route_scratch_arena_allocations\""),
        std::string::npos)
        << "The VRAM BOM must expose the single per-device route allocation.";
    EXPECT_NE(
        runtime_source.find(
            "\"moe_serial_route_scratch_runtime_table_bindings\""),
        std::string::npos)
        << "PerfStats must prove multiple graph roles reuse the allocation.";
    EXPECT_NE(
        runtime_source.find(
            "{\"ownership\", \"per_device_serial_graph_domain\"}"),
        std::string::npos)
        << "Sharing is legal only for the explicit serial graph domain.";
}

/**
 * @brief Keep model-lifetime MTP workspace accounting independent of execution.
 *
 * A process campaign can deliberately execute an MTP-off control while
 * retaining the same depth-capable graph envelope as later MTP cells. Memory
 * admission already uses `retainsMTPGraphCapacity`; graph-family workspace
 * construction must use that same authority or the first runner seals a block
 * that is smaller than the capacity charged by preflight.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     RetainedMTPWorkspaceUsesTheCanonicalCapacityAuthority)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto allocation = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "WorkspaceGraphParticipantRole primary_role,",
            "uint64_t DeviceGraphOrchestrator::workspaceGeneration(")));

    EXPECT_NE(
        allocation.find(
            "constboolretains_mtp_graph_capacity=retainsMTPGraphCapacity(config.mtp);"),
        std::string::npos)
        << "Workspace materialization and memory admission need one typed MTP-capacity authority.";
    EXPECT_NE(
        allocation.find(
            "retains_mtp_graph_capacity){hints.serial_family_max_compact_rows="),
        std::string::npos)
        << "The retained verifier-row envelope must contribute while MTP execution is off.";
    EXPECT_NE(
        allocation.find(
            "state_.device_id.is_gpu()&&retains_mtp_graph_capacity){"),
        std::string::npos)
        << "Fixed-shape verifier metadata belongs to retained setup capacity, not request execution.";
    EXPECT_EQ(allocation.find("config.mtp.enabled"), std::string::npos)
        << "Workspace capacity must not be inferred from the active execution switch.";

    const auto sidecar_manifest = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::buildMTPWorkspaceFamilyManifest(",
            "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(")));
    EXPECT_NE(
        sidecar_manifest.find(
            "!retainsMTPGraphCapacity(graph_builder_->config().mtp)"),
        std::string::npos)
        << "Capacity-only runners must contribute the exact MTP sidecar participants.";
    EXPECT_EQ(sidecar_manifest.find("mtp.enabled"), std::string::npos)
        << "The sidecar workspace manifest is setup capacity, never an execution decision.";

    const auto family_manifest = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
            "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(")));
    const std::string retained_manifest_guard =
        "retainsMTPGraphCapacity(graph_builder_->config().mtp)";
    const size_t first_guard = family_manifest.find(retained_manifest_guard);
    ASSERT_NE(first_guard, std::string::npos)
        << "The grouped verifier must be present in a retained MTP family.";
    EXPECT_NE(
        family_manifest.find(retained_manifest_guard,
                             first_guard + retained_manifest_guard.size()),
        std::string::npos)
        << "The live MTP condition must be present in the same retained family.";

    const auto shifted_prefill_binding = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::bindShiftedMTPPrefillTransaction(",
            "bool DeviceGraphOrchestrator::bindMTPMainTerminalHiddenTransaction(")));
    EXPECT_NE(
        shifted_prefill_binding.find(
            "constbooldeclaration_only=purpose==ShiftedMTPPrefillGraphBinding::Purpose::WorkspaceFamilyDeclaration;"),
        std::string::npos)
        << "Shifted-KV topology needs an explicit declaration-only lifecycle.";
    // The shifted-KV declaration is wired through the typed transaction-binding
    // gate: declaration_only selects a WorkspaceDeclaration submission, and
    // requiresMTPGraphTransactionBinding admits it only when the runner retains
    // MTP graph capacity. A retained-capacity MTPOff runner therefore still
    // declares the same shifted-KV workspace participant as an enabled runner.
    EXPECT_NE(
        shifted_prefill_binding.find(
            "declaration_only?ForwardGraphSubmissionIntent::WorkspaceDeclaration"),
        std::string::npos)
        << "A declaration-only shifted-KV binding must route through WorkspaceDeclaration.";
    EXPECT_NE(
        shifted_prefill_binding.find(
            "requiresMTPGraphTransactionBinding(graph_builder_->config().mtp.enabled,retainsMTPGraphCapacity(graph_builder_->config().mtp),transaction_submission)"),
        std::string::npos)
        << "The shifted-KV binding must consult the typed MTP transaction-binding gate.";
}

/**
 * @brief Guard graph stream handoffs against transient allocation and ignored errors.
 *
 * CUDA and ROCm graphs cross from capture streams to explicit collective and
 * sidecar streams. Losing one ordering edge can let one participant consume
 * stale device state while its peer consumes newly published state. The
 * handoff primitive is therefore a checked correctness operation.
 *
 * This source regression verifies both halves of the contract: contexts
 * preallocate a reusable event pool during initialization, and owners of real
 * cross-stream boundaries branch on publication failure. Ordinary executor
 * stages retain their scheduler-bound stream and therefore must not manufacture
 * an unnecessary handoff edge. Reintroducing per-replay event allocation,
 * fire-and-forget handoffs, or executor-side stream adoption fails this
 * unit-only gate before a timing-sensitive multi-GPU E2E can regress.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, StreamDependenciesArePersistentAndFailClosed)
{
    const auto root = repoRoot();
    const auto interface_source =
        readFile(root / "src/v2/backends/IWorkerGPUContext.h");
    const auto cuda_header =
        readFile(root / "src/v2/backends/cuda/NvidiaDeviceContext.h");
    const auto rocm_header =
        readFile(root / "src/v2/backends/rocm/AMDDeviceContext.h");
    const auto cuda_source =
        readFile(root / "src/v2/backends/cuda/NvidiaDeviceContext.cu");
    const auto rocm_source =
        readFile(root / "src/v2/backends/rocm/AMDDeviceContext.cpp");
    const auto capture_source = readFile(
        root /
        "src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp");
    const auto executor_source = readFile(
        root /
        "src/v2/execution/local_execution/graph/DeviceGraphExecutor.cpp");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto cuda_handoff = stripCommentsAndStringLiterals(sliceBetween(
        cuda_source,
        "bool NvidiaDeviceContext::insertStreamDependency(",
        "std::unique_ptr<IGPUGraphCapture> NvidiaDeviceContext::createGraphCapture("));
    const auto rocm_handoff = stripCommentsAndStringLiterals(sliceBetween(
        rocm_source,
        "bool AMDDeviceContext::insertStreamDependency(",
        "std::unique_ptr<IGPUGraphCapture> AMDDeviceContext::createGraphCapture("));

    EXPECT_NE(interface_source.find("virtual bool insertStreamDependency("),
              std::string::npos)
        << "A stream-ordering failure must be observable by every caller.";
    EXPECT_NE(cuda_header.find("stream_dependency_events_"),
              std::string::npos);
    EXPECT_NE(rocm_header.find("stream_dependency_events_"),
              std::string::npos);
    EXPECT_NE(cuda_source.find(
                  "cudaEventCreateWithFlags(&event, cudaEventDisableTiming)"),
              std::string::npos);
    EXPECT_NE(rocm_source.find(
                  "hipEventCreateWithFlags(&event, hipEventDisableTiming)"),
              std::string::npos);

    EXPECT_EQ(cuda_handoff.find("cudaEventCreate"), std::string::npos)
        << "CUDA graph replay must lease a persistent event, not allocate one.";
    EXPECT_EQ(cuda_handoff.find("cudaEventDestroy"), std::string::npos)
        << "CUDA graph replay must not destroy event resources.";
    EXPECT_EQ(rocm_handoff.find("hipEventCreate"), std::string::npos)
        << "ROCm graph replay must lease a persistent event, not allocate one.";
    EXPECT_EQ(rocm_handoff.find("hipEventDestroy"), std::string::npos)
        << "ROCm graph replay must not destroy event resources.";

    const auto compact_capture = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(capture_source));
    const auto compact_executor = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(executor_source));
    const auto compact_orchestrator = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(orchestrator_source));
    EXPECT_NE(compact_capture.find("if(!gpu_ctx->insertStreamDependency("),
              std::string::npos)
        << "Capture/collective handoffs must stop replay on publication failure.";
    EXPECT_EQ(compact_executor.find("insertStreamDependency("),
              std::string::npos)
        << "Executor stages retain their explicit scheduler binding; they must "
           "not invent a second producer/consumer handoff.";
    EXPECT_NE(compact_executor.find("hasGPUStream()"),
              std::string::npos)
        << "Executor binding decisions must use the nonthrowing typed query.";
    EXPECT_NE(
        compact_orchestrator.find(
            "if(!GPUDeviceContextPool::instance().getContext(state_.device_id).insertStreamDependency("),
        std::string::npos)
        << "MTP sidecar handoffs must stop on publication failure.";
}

/**
 * @brief Forbid using a stream handle as a nullable execution-policy signal.
 *
 * A GPU stage has exactly two legal questions:
 * - planning code asks hasGPUStream() whether the scheduler has bound it;
 * - execution code calls requireGPUStream() and fails fatally if it has not.
 *
 * Treating gpuStream() as a Boolean used to turn missing producer identity into
 * a recoverable false return and invited default-stream fallbacks. The API now
 * throws for unbound GPU stages; this scan keeps call sites aligned with that
 * contract and makes the ordering mistake visible in the unit gate.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, GPUStreamPresenceUsesTypedStageContract)
{
    const auto source_root = repoRoot() / "src/v2";
    const std::vector<std::string> forbidden = {
        "!gpuStream()",
        "gpuStream()!=nullptr",
        "gpuStream()==nullptr",
        "if(gpuStream())",
        "while(gpuStream())",
        "gpuStream()?",
        "gpuStream()&&",
        "&&gpuStream()",
        "gpuStream()||",
        "||gpuStream()",
    };

    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(source_root))
    {
        if (!entry.is_regular_file())
            continue;
        const auto extension = entry.path().extension().string();
        // Physical-shard bodies (*.cu.inc) are CUDA translation-unit code.
        if (extension != ".cpp" && extension != ".h" &&
            extension != ".cu" && extension != ".hip" &&
            !entry.path().filename().string().ends_with(".cu.inc"))
        {
            continue;
        }

        const auto compact = removeAsciiWhitespace(
            stripCommentsAndStringLiterals(readFile(entry.path())));
        for (const auto &pattern : forbidden)
        {
            EXPECT_EQ(compact.find(pattern), std::string::npos)
                << entry.path().lexically_relative(repoRoot())
                << " uses gpuStream() as a nullable probe; use hasGPUStream() "
                   "during planning or requireGPUStream() during execution";
        }
    }
}

/**
 * @brief Guard explicit forward-role ownership of mirrored MTP diagnostics.
 *
 * A request-batched MTP condition graph and a grouped verifier can have the
 * same total row count. Shape-based labels therefore cannot identify which
 * graph produced the terminal hidden state consumed by the MTP head. This
 * source regression keeps the role typed at every forwardImpl call and ensures
 * grouped verifier graphs retain and publish their own diagnostic provenance:
 * accepted-state publication can promote one of their hidden rows into the
 * terminal mailbox.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, MirroredMTPDiagnosticsUseTypedForwardRoles)
{
    const auto root = repoRoot();
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto orchestrator = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto graph = readFile(
        root / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto graph_types = readFile(
        root / "src/v2/models/GraphTypes.h");
    const auto graph_interface = readFile(
        root /
        "src/v2/execution/local_execution/graph/IGraphBuilder.h");
    const auto runner_interface = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto forward_engine = readFile(
        root /
        "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto qwen_base = readFile(
        root / "src/v2/models/qwen/QwenGraphBase.h");
    const auto qwen_base_source = readFile(
        root / "src/v2/models/qwen/QwenGraphBase.cpp");

    EXPECT_NE(graph_interface.find("enum class ForwardExecutionRole"),
              std::string::npos);
    EXPECT_NE(graph_interface.find("GroupedMTPVerifier"),
              std::string::npos);
    EXPECT_NE(graph_interface.find("MTPCondition"),
              std::string::npos);
    EXPECT_NE(graph_interface.find("ForwardExecutionRole execution_role"),
              std::string::npos)
        << "The typed role must travel through both forward input and execution provenance.";
    const auto compact_runner_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(runner_interface));
    EXPECT_EQ(
        compact_runner_interface.find(
            "enumclassDeviceTokenForwardPurpose:uint8_t"),
        std::string::npos)
        << "A runtime purpose selector would reopen the token-only main-condition path.";
    EXPECT_NE(
        compact_runner_interface.find(
            "forwardGroupedMTPVerifierWithDeviceTokenIds("
            "constint*token_shadow,constvoid*token_ids_device,intseq_len)"),
        std::string::npos)
        << "Device-token-only forwarding must be verifier-specific at compile time.";
    EXPECT_EQ(
        compact_runner_interface.find(
            "forwardWithDeviceTokenIds("
            "constint*token_shadow,constvoid*token_ids_device,intseq_len)"),
        std::string::npos)
        << "The ambiguous device-token API must stay retired.";
    EXPECT_NE(
        compact_runner_interface.find(
            "advanceMTPMainConditionFromDeviceResidentLogicalState("
            "int32_ttoken_shadow,"
            "constDeviceResidentLogicalSequenceStateHandle&logical_state,"
            "MTPConditionForwardPurposepurpose,"
            "intrequest_index=0)"),
        std::string::npos)
        << "GPU MTP condition replay must carry token and position ownership in "
           "one typed logical-state handle.";
    EXPECT_NE(
        compact_runner_interface.find(
            "advanceMTPMainConditionFromDeviceTargetSample("
            "int32_ttoken_shadow,inttarget_sample_slot,MTPConditionForwardPurposepurpose)"),
        std::string::npos)
        << "A device target token must be composed with its live position before "
           "main-graph replay.";
    const auto executable_forward_engine =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(forward_engine));
    EXPECT_EQ(
        countOccurrences(
            executable_forward_engine,
            "host.prepareDeviceTokenInputsForForwardGraphExecution("),
        2u)
        << "Both cached replay and cache-miss execution must publish staged "
           "device-token rows on the exact graph stream.";
    EXPECT_NE(graph_types.find("bool grouped_mtp_verifier = false;"),
              std::string::npos);
    EXPECT_NE(graph_interface.find(
                  "virtual bool setGroupedMTPVerifier(bool enabled)"),
              std::string::npos);
    EXPECT_NE(qwen_base.find(
                  "bool setGroupedMTPVerifier(bool enabled) override"),
              std::string::npos);

    const auto forward_impl = sliceBetween(
        orchestrator,
        "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(",
        "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(");
    const auto compact_forward_impl =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(forward_impl));
    EXPECT_NE(
        forward_impl.find(
            "? \"grouped_verifier\""),
        std::string::npos)
        << "Grouped verifiers must select their own checkpoint bank after a successful forward.";
    EXPECT_NE(
        forward_impl.find("\"request_batch_decode\""),
        std::string::npos)
        << "Device-resident request-batch condition graphs require their own bank.";
    EXPECT_NE(
        forward_impl.find(
            "builder->setGroupedMTPVerifier(true)"),
        std::string::npos)
        << "Verifier ownership must be published to declarative graph builders.";
    EXPECT_NE(
        forward_impl.find(
            "builder->setGroupedMTPVerifier(false)"),
        std::string::npos)
        << "Verifier graph policy must be scoped to one execution.";
    EXPECT_NE(
        forward_impl.find("input.execution_role = execution_role"),
        std::string::npos)
        << "The orchestrator must publish its typed role into execution provenance.";
    EXPECT_NE(
        compact_forward_impl.find(
            "constboolmain_prefill="
            "new_phase==InferencePhase::PREFILL&&"
            "execution_role==ForwardExecutionRole::MainInference"),
        std::string::npos)
        << "The named prefill policy must retain both the phase and typed-role "
           "requirements.";
    EXPECT_NE(
        compact_forward_impl.find(
            "elseif(main_prefill&&!populateCPUMTPShiftedCacheFromPrefill("),
        std::string::npos)
        << "Only a real main-inference prefill may populate shifted MTP state; "
           "a grouped verifier can share its shape and all-position output policy.";

    const auto single_verifier_forward = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::forwardGroupedMTPVerifierWithDeviceTokenIds(",
        "advanceMTPMainConditionFromDeviceResidentLogicalState(");
    EXPECT_EQ(
        single_verifier_forward.find(
            "MTPCondition"),
        std::string::npos)
        << "A token-only verifier API must have no main-condition branch.";
    EXPECT_NE(
        single_verifier_forward.find(
            "ForwardExecutionRole::GroupedMTPVerifier"),
        std::string::npos)
        << "The device-token entry point must map grouped verifier rows explicitly.";

    const auto batched_verifier_forward = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::forwardBatchWithDeviceTokenIds(",
        "const void *DeviceGraphOrchestrator::prepareMTPVerifierInputTokensOnDevice(");
    EXPECT_NE(
        batched_verifier_forward.find(
            "ForwardExecutionRole::GroupedMTPVerifier"),
        std::string::npos)
        << "Request-batched device-token verifier forwards must declare their role.";
    EXPECT_NE(
        batched_verifier_forward.find(
            "actual_lengths"),
        std::string::npos)
        << "A ragged verifier batch must carry immutable logical row geometry "
           "instead of borrowing mutable runner progress.";

    const auto request_batch_forward = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::advanceMTPRequestBatchConditionOnDevice(",
        "bool DeviceGraphOrchestrator::forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots(");
    EXPECT_NE(
        request_batch_forward.find(
            "ForwardExecutionRole::MTPCondition"),
        std::string::npos)
        << "The request-batch condition call site must explicitly declare ownership.";

    EXPECT_NE(
        graph.find(
            "? \"grouped_verifier\""),
        std::string::npos)
        << "Qwen MoE graphs must retain a distinct grouped-verifier checkpoint bank.";
    EXPECT_NE(
        graph.find("? \"request_batch_decode\""),
        std::string::npos)
        << "Checkpoint names must distinguish request-batch decode from prefill.";
    EXPECT_NE(
        qwen_base_source.find(
            "\"final_norm_input\""),
        std::string::npos)
        << "Final-norm input must be an explicit diagnostic boundary.";
    EXPECT_NE(
        qwen_base_source.find(
            "\"final_norm_output\""),
        std::string::npos)
        << "Final-norm output must be an explicit diagnostic boundary.";
    EXPECT_NE(
        graph.find(
            "MoERoutedFFNService::maybeAddFinalNormDiagnosticCheckpoint("),
        std::string::npos)
        << "Qwen MoE must retain final-norm checkpoints in graph-owned storage.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CachedGraphReplayFailureCannotRetryThroughEagerDecode)
{
    const auto root = repoRoot();
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp");
    const auto policy_body = sliceBetween(
        source,
        "bool DeviceGraphExecutor::executeDecodeWithCapturePolicy(",
        "// =========================================================================\n"
        "    // Cached GPU Graph Replay");
    const auto mandatory_replay_body = sliceBetween(
        policy_body,
        "if (policy.allow_cached_graph_replay)",
        "if (!bindGraphStagesForEagerExecution");
    const auto cached_replay_body = sliceBetween(
        source,
        "bool DeviceGraphExecutor::executeWithCachedGraphReplay(",
        "\n} // namespace llaminar2");

    EXPECT_NE(
        mandatory_replay_body.find(
            "failed under mandatory cached graph replay policy"),
        std::string::npos)
        << "Selecting cached replay must establish a fail-closed execution contract";
    EXPECT_EQ(
        stripCommentsAndStringLiterals(mandatory_replay_body)
            .find("executeFastDecode("),
        std::string::npos)
        << "A selected replay policy must never retry the request eagerly";
    EXPECT_EQ(
        stripCommentsAndStringLiterals(cached_replay_body)
            .find("executeFastDecode("),
        std::string::npos)
        << "Capture and replay failures must propagate to the request boundary";
    EXPECT_EQ(
        source.find("bindGraphStagesForEagerFallback"),
        std::string::npos)
        << "Eager execution is an explicit policy, not an error fallback";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ROCmMoEWorkspaceOwnsLiveRoutingStateAndMetadataCaches)
{
    const int max_seq_len = 9;
    const int d_model = 2048;
    const int intermediate = 512;
    const int num_experts = 256;
    const int top_k = 8;

    const auto reqs = llaminar2::MoEWorkspaceBuffers::rocmMoE(
        max_seq_len, d_model, intermediate, num_experts, top_k);
    EXPECT_NE(reqs.find(llaminar2::MoEWorkspaceBuffers::ROCM_GROUPED_GATE_DESC_TABLES), nullptr);
    EXPECT_NE(reqs.find(llaminar2::MoEWorkspaceBuffers::ROCM_GROUPED_UP_DESC_TABLES), nullptr);
    EXPECT_NE(reqs.find(llaminar2::MoEWorkspaceBuffers::ROCM_GROUPED_DOWN_DESC_TABLES), nullptr);
    EXPECT_NE(reqs.find(llaminar2::MoEWorkspaceBuffers::ROCM_ROUTER_Q8_GATE_WEIGHTS), nullptr);
    EXPECT_NE(reqs.find(llaminar2::MoEWorkspaceBuffers::ROCM_ROUTER_Q8_GATE_SCALES), nullptr);
    // FP16 router weights are immutable prepared model weights, never a second
    // workspace cache with an independent allocation/eviction lifetime.
    EXPECT_EQ(reqs.find("rocm_moe_router_fp16_gate_weights"), nullptr);
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDAKernelProfilingScopesUseExplicitStreams)
{
    const auto root = repoRoot();
    std::vector<std::string> failures;
    const std::vector<std::filesystem::path> scan_roots = {
        root / "src/v2/kernels/cuda",
        root / "src/v2/backends/cuda",
    };

    for (const auto &scan_root : scan_roots)
    {
        for (const auto &entry : std::filesystem::recursive_directory_iterator(scan_root))
        {
            if (!entry.is_regular_file() || !isSourceFile(entry.path()))
                continue;
            const auto source = readFile(entry.path());
            if (!hasNullStreamCudaKernelProfileScope(source))
                continue;
            failures.push_back(std::filesystem::relative(entry.path(), root).generic_string());
        }
    }

    EXPECT_TRUE(failures.empty()) << [&]
    {
        std::ostringstream out;
        out << "CUDA kernel profiling scopes must use CUDA_KERNEL_PROFILE_SCOPE_STREAM(..., stream). "
               "The null-stream macro records events on CUDA's legacy default stream and can race "
               "graph-captured stage streams.\n";
        for (const auto &failure : failures)
            out << failure << '\n';
        return out.str();
    }();
}

TEST(Test__GpuWorkspaceAllocationPolicy, PerfStatsExportDoesNotEnableKernelTimingGate)
{
    const auto source = readFile(repoRoot() / "src/v2/utils/KernelProfiler.h");
    const auto kernel_profiler = sliceBetween(source, "class KernelProfiler", "static void setCurrentDevice");

    EXPECT_NE(kernel_profiler.find("PerfStatsCollector::gpuStageEventTimingEnabled()"), std::string::npos)
        << "KernelProfiler::isEnabled() must use the explicit GPU timing gate.";
    EXPECT_EQ(kernel_profiler.find("PerfStatsCollector::isEnabled()"), std::string::npos)
        << "Generic perf JSON/CSV export must stay passive and must not enable kernel/forward timing.";
}

/**
 * @brief Prevent diagnostics from selecting a different decode execution engine.
 *
 * GPU profiling used to disable cached graph replay so the eager stage timeline
 * could surround every stage. That made measurements unrepresentative and also
 * violated graph-owned MTP publication contracts. Whole-graph GPU events now
 * provide trustworthy production-path timing, so capture admission must remain
 * entirely independent of both unified and executor profiling switches.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, DecodeCapturePolicyCannotDependOnProfilingFlags)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto policy_source = sliceBetween(
        source,
        "DeviceGraphExecutor::DecodeCapturePolicy DeviceGraphOrchestrator::buildDecodeCapturePolicy(",
        "bool DeviceGraphOrchestrator::hasHeterogeneousCollectiveExecutionDomain()");
    const auto executable_policy = stripCommentsAndStringLiterals(policy_source);

    EXPECT_EQ(executable_policy.find("executor_profiling"), std::string::npos)
        << "Executor diagnostics must never disable or weaken production graph capture.";
    EXPECT_EQ(executable_policy.find("LLAMINAR_PROFILING"), std::string::npos)
        << "The deprecated unified profiling alias belongs in PerfStats, not capture policy.";
    EXPECT_NE(executable_policy.find("allow_cached_graph_replay"), std::string::npos)
        << "The guard must continue to inspect the production replay admission policy.";
}

/**
 * @brief Initial and hosted sidecar replay must compose one graph-owned policy.
 *
 * The heterogeneous rank topology generally admits segmentation, while a
 * mapped ExpertOverlay sidecar declares an indivisible device timeline. A
 * prior split implementation applied the declaration only during capture, so
 * the first hosted replay tried to mutate the initialized cache policy.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MTPSidecarCaptureAndHostedReplayShareNativeEnvelopePolicy)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto executable_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    const std::string policy_call = "buildDecodeCapturePolicyForGraph(";
    size_t call_count = 0;
    size_t cursor = 0;
    while ((cursor = executable_source.find(policy_call, cursor)) !=
           std::string::npos)
    {
        ++call_count;
        cursor += policy_call.size();
    }
    EXPECT_EQ(call_count, 4u)
        << "The graph-aware policy must have one definition plus exact calls "
           "from initial execution, cold chained materialization and hosted replay.";

    const auto sidecar = sliceBetween(source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto cold = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        sidecar, "        if (materialize_only)\n        {",
        "        if (mtpGraphReuseDiagnosticsEnabledForContext(sidecar_context))")));
    EXPECT_NE(cold.find("buildDecodeCapturePolicyForGraph(*sidecar_cache.graph,"), std::string::npos)
        << "Cold siblings must use the same graph-owned native envelope as live execution.";
    EXPECT_NE(cold.find("*policy,&replay,submission)"), std::string::npos)
        << "The native executor must receive the authenticated no-launch policy.";
    EXPECT_NE(cold.find("returnsidecar_cache.segment_cache.initialized&&"), std::string::npos)
        << "Cold preparation must return before execution diagnostics, leases and state publication.";
    for (const char *operation : {"acquireReadLease", "recordShiftedMTPKVReady",
             "recordDeviceResidentMTPTransactionMutation", "stageStochasticTargetToken"})
        EXPECT_EQ(cold.find(operation), std::string::npos) << operation;

    const auto helper = sliceBetween(
        source,
        "DeviceGraphOrchestrator::buildDecodeCapturePolicyForGraph(",
        "bool DeviceGraphOrchestrator::hasHeterogeneousCollectiveExecutionDomain()");
    const auto compact_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(helper));
    EXPECT_NE(
        compact_helper.find(
            "DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope("),
        std::string::npos)
        << "One typed controller must constrain both indivisible and "
           "heterogeneous-ticket graph envelopes.";
    EXPECT_NE(compact_helper.find("graph.nativeCaptureEnvelope()"),
              std::string::npos);
    EXPECT_NE(compact_helper.find("returnstd::nullopt;"),
              std::string::npos)
        << "An unavailable graph-owned lifecycle must fail instead of weakening policy.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GraphCaptureControllerLimitsStreamSyncToDiagnostics)
{
    const auto source = readFile(repoRoot() / "src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp");
    const auto replay_phase = sliceBetween(
        source,
        "DeviceGraphCaptureController::ReplayPhaseResult DeviceGraphCaptureController::executeReplayPhase(",
        "bool DeviceGraphCaptureController::cohereReplaySegmentInputs(");
    const auto compact_replay_phase =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(replay_phase));

    EXPECT_EQ(hasUncheckedSynchronizeStreamCall(source), false)
        << "Reviewed graph diagnostics must use the checked synchronization API "
           "so asynchronous GPU failures are attributed to the operation that "
           "surfaced them.";
    EXPECT_NE(source.find("synchronizeStreamChecked("), std::string::npos);
    EXPECT_NE(source.find("const bool needs_segment_sync = verify_mode;"), std::string::npos)
        << "Intermediate replay waits are permitted only for explicit graph verification.";
    EXPECT_NE(source.find("Stream-only replay sync failed"), std::string::npos)
        << "The opt-in stream-only diagnostic may retain its terminal observation wait.";
    EXPECT_EQ(source.find("Initial captured launch stream sync failed"), std::string::npos)
        << "Initial graph capture must publish ordering without a blocking stream drain.";
    EXPECT_EQ(source.find("Re-capture stream sync failed"), std::string::npos)
        << "Graph recapture must flow into the final exact event fence instead of "
           "blocking after each rebuilt segment.";
    EXPECT_EQ(source.find("synchronizeEvent("), std::string::npos)
        << "GPU replay timing must never turn an event into a per-launch host fence.";
    EXPECT_EQ(compact_replay_phase.find("createEvent("), std::string::npos)
        << "Every replay timing event must be preallocated during capture setup.";
    EXPECT_EQ(compact_replay_phase.find("destroyEvent("), std::string::npos)
        << "Replay must retain its fixed event ring instead of churning backend resources.";
    EXPECT_NE(source.find("queryEventChecked("), std::string::npos)
        << "Completed replay timing intervals must be reclaimed with nonblocking event queries.";
}

/**
 * @test The structural validator binding retains exact owner checks before dtype dispatch.
 *
 * The native observed-extent fixtures exercise foreign payload/count owners,
 * integer dtype early returns, empty live rows and subviews. This source guard
 * additionally prevents restoring an ambient-device validator lookup.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, StageVerifierUsesTensorDeviceOrdinalForGpuValidators)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/StageVerifier.cpp");
    const auto executable_source = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(source));

    const auto owner = executable_source.find(
        "constautodevice=gpu?tensor->current_device():std::optional<DeviceId>{};");
    const auto owner_check = executable_source.find(
        "if(gpu&&(!device||!device->is_gpu()||*device!=stage.device()))");
    const auto dtype_dispatch = executable_source.find(
        "constautodata_type=gpuValidationDataType(buffer.dtype);");
    ASSERT_NE(owner, std::string::npos)
        << "GPU validation must derive ownership from the exact tensor view";
    ASSERT_NE(owner_check, std::string::npos)
        << "A backend-qualified tensor/stage mismatch must fail before launch";
    ASSERT_NE(dtype_dispatch, std::string::npos);
    EXPECT_LT(owner, owner_check);
    EXPECT_LT(owner_check, dtype_dispatch)
        << "Integer/quantized dtype early returns must retain native owner checks";
    EXPECT_NE(executable_source.find("getTensorValidator(device->type,device->ordinal)"),
              std::string::npos)
        << "Multi-GPU validation must fetch the validator for the tensor's actual "
           "device ordinal, not the ambient CUDA/HIP current device.";
    EXPECT_EQ(executable_source.find("getTensorValidator(device->type);"),
              std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy,
     BackendEventWaitsCannotDependOnAmbientGpuOrdinal)
{
    const auto cuda_source =
        readFile(repoRoot() / "src/v2/backends/cuda/CUDABackend.cu");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/backends/rocm/ROCmBackend.cpp");
    const auto cuda_wait = sliceBetween(
        cuda_source,
        "bool CUDABackend::streamWaitEvent(",
        "// ====================================================================\n    // Async H2D Without Sync");
    const auto rocm_wait = sliceBetween(
        rocm_source,
        "bool ROCmBackend::streamWaitEvent(",
        "// ====================================================================\n    // Async H2D Without Sync");

    EXPECT_NE(cuda_wait.find("cudaSetDevice(device_id)"), std::string::npos)
        << "CUDA event waits must select the stream/event owner's explicit ordinal.";
    EXPECT_NE(rocm_wait.find("hipSetDevice(device_id)"), std::string::npos)
        << "ROCm event waits must select the stream/event owner's explicit ordinal.";
    EXPECT_EQ(cuda_wait.find("(void)device_id"), std::string::npos);
    EXPECT_EQ(rocm_wait.find("(void)device_id"), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoERebalanceMaintenanceAlwaysPublishesDeviceEvent)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto fn = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::maybeRunDeviceMoERebalanceMaintenanceGraph(",
        "// =====================================================================\n    // IForwardExecutionHost interface implementations");
    const auto executable_fn = stripCommentsAndStringLiterals(fn);
    const auto wait_fn = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingDeviceMoERebalanceMaintenance(",
        "bool DeviceGraphOrchestrator::maybeRunDeviceMoERebalanceMaintenanceGraph(");
    const auto executable_wait_fn = stripCommentsAndStringLiterals(wait_fn);
    const auto materialize_fn = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::\n"
        "        materializeDeviceMoERebalanceMaintenanceGraphForFamily()",
        "DeviceMoERebalanceGraphControllerState *\n"
        "    DeviceGraphOrchestrator::deviceMoERebalanceControllerStateDevice(");
    const auto executable_materialize_fn =
        stripCommentsAndStringLiterals(materialize_fn);

    EXPECT_NE(fn.find("Publish every maintenance wave through its recorded device event"),
              std::string::npos)
        << "Maintenance publication must document the common device-event contract.";
    EXPECT_NE(fn.find("collective_lane_policy"), std::string::npos)
        << "PerfStats must publish the fixed shared-domain collective policy.";
    EXPECT_NE(fn.find("shared_domain_event_ordered"), std::string::npos);
    EXPECT_EQ(fn.find("dedicated_collective_lane"), std::string::npos)
        << "A dedicated maintenance communicator is no longer a production policy.";
    EXPECT_NE(fn.find("completion_handoff"), std::string::npos)
        << "PerfStats must identify the device-event publication contract.";
    EXPECT_EQ(executable_fn.find("gpu_ctx->synchronizeStreamChecked(maintenance_stream)"),
              std::string::npos)
        << "No maintenance lane may block the host after graph replay.";
    EXPECT_EQ(fn.find("device_maintenance_graph_same_communicator_sync"), std::string::npos)
        << "The obsolete host-side shared-communicator timer must not return.";
    EXPECT_NE(
        executable_materialize_fn.find(
            "stage->getParams().tp_ctx != domain_collective_ctx"),
        std::string::npos)
        << "Graph-family construction must reject maintenance collectives on a different communicator.";
    EXPECT_NE(
        materialize_fn.find("construction failure before capture or GPU submission"),
        std::string::npos)
        << "The single-communicator invariant must be checked before device work is submitted.";
    EXPECT_NE(executable_fn.find("active_cache.completion_event_in_flight = true;"),
              std::string::npos)
        << "Every launched maintenance wave must remain visible to the next graph consumer.";
    EXPECT_EQ(header.find("completion_event_consumer_wait_pending"),
              std::string::npos)
        << "A shared consumable flag cannot encode multi-stream publication fan-out.";
    EXPECT_NE(
        executable_wait_fn.find(
            "DeviceTimelinePoint::MoERebalanceMaintenanceReady"),
        std::string::npos)
        << "The consumer obligation must use the centralized typed timeline point.";
    EXPECT_NE(
        executable_wait_fn.find(".to(consumer_role)"),
        std::string::npos)
        << "Each independent graph consumer must declare its semantic role.";
    EXPECT_NE(
        executable_wait_fn.find(".enqueuePublishedWait("),
        std::string::npos)
        << "The durable publication must lower to a device-side event wait.";
    EXPECT_EQ(
        executable_wait_fn.find("synchronizeStreamChecked("),
        std::string::npos)
        << "The production event handoff must never block the host.";
    expectNeedleBefore(
        executable_fn,
        "gpu_ctx->recordEventChecked(active_cache.completion_event.get(), maintenance_stream)",
        "active_cache.completion_event_in_flight = true;",
        "The completion event must be recorded before it is published to graph consumers.");
}

/** @brief A maintenance observer must never secretly acquire an epoch reader. */
TEST(Test__GpuWorkspaceAllocationPolicy, MoEMaintenanceWaitHasNoResidencySideEffect)
{
    const auto source = readFile(repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto wait = stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingDeviceMoERebalanceMaintenance(",
        "bool DeviceGraphOrchestrator::\n"
        "        materializeDeviceMoERebalanceMaintenanceGraphForFamily()"));
    ASSERT_FALSE(wait.empty());
    EXPECT_EQ(wait.find("acquireMoEOverlayEpoch"), std::string::npos);
    EXPECT_EQ(wait.find("moe_overlay_epoch_lease_lifecycle_"), std::string::npos);
}

/**
 * @brief First grouped-MTP maintenance may not be inferred from diagnostic state.
 *
 * A prefill maintenance event can remain pending for diagnostic export when
 * the first grouped verifier commits. That event is not a receipt for the
 * verifier's boundary: the latter must submit its own device-owned cadence
 * transaction before the retained parent admits a second verifier.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     FirstGroupedMTPBoundaryAlwaysSubmitsOwnMaintenance)
{
    const auto source = readFile(repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto first_boundary = stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeDeviceResidentGeneration(",
        "bool DeviceGraphOrchestrator::\n"
        "        enqueueDeviceGenerationDispatchTicketObservation()"));
    ASSERT_FALSE(first_boundary.empty());
    EXPECT_EQ(first_boundary.find("completion_event_in_flight"), std::string::npos)
        << "Diagnostic event-export state cannot certify a committed transaction.";
    EXPECT_NE(first_boundary.find(
        "owns_dynamic_device_maintenance &&\n"
        "            !maybeRunDeviceMoERebalanceMaintenanceGraph()"),
        std::string::npos)
        << "The first committed MTP transaction must submit its own cadence edge.";
    expectNeedleBefore(first_boundary,
        "!maybeRunDeviceMoERebalanceMaintenanceGraph()",
        "!waitForPendingDeviceMoERebalanceMaintenance(",
        "The parent must consume the first transaction's maintenance event before capture.");
}

/**
 * @brief Keep Static ExpertOverlay independent from Dynamic maintenance state.
 *
 * The device generation controller is authoritative in both policies, while
 * the MoE maintenance controller exists only when Dynamic movement is active.
 * Requiring a retained maintenance graph in Static mode both breaks MTP and
 * fabricates movement machinery that its no-movement contract forbids.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     StaticExpertOverlayMTPDoesNotRequireMaintenanceController)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const std::array<std::string, 3> controller_consumers = {
        sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::materializeMTPStochasticOutcomeGraph(",
            "bool DeviceGraphOrchestrator::executeMTPStochasticOutcomeCaptured("),
        sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
            "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution("),
        sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(",
            "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
    };

    for (const auto &consumer : controller_consumers)
    {
        const auto compact = removeAsciiWhitespace(
            stripCommentsAndStringLiterals(consumer));
        const size_t dynamic_policy = compact.find(
            "usesParticipantLocalDeviceMoERebalanceController()");
        const size_t controller_resolution = compact.find(
            "?deviceMoERebalanceControllerStateDevice(");
        ASSERT_NE(dynamic_policy, std::string::npos);
        ASSERT_NE(controller_resolution, std::string::npos);
        EXPECT_LT(dynamic_policy, controller_resolution)
            << "Each MTP consumer must prove Dynamic maintenance is active "
               "before resolving its optional controller.";
        EXPECT_NE(
            compact.find(
                "if(requires_rebalance_controller&&!rebalance_controller)"),
            std::string::npos)
            << "A missing controller is fatal only for a policy that requires movement.";
    }
}

/**
 * @brief Publish every retained runtime layer before local maintenance begins.
 *
 * A homogeneous single-domain Dynamic topology deliberately has no external
 * topology-wide controller service. Its retained maintenance stream is the
 * sole controller and must therefore perform the same typed initial-runtime
 * handoff after the complete main/MTP graph family has been declared. Without
 * this edge, a dormant physical NextN layer can remain the epoch-zero template
 * and make the first maintenance scan reject an otherwise valid plan.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ParticipantLocalMaintenancePublishesCompleteRuntimeFamily)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto family = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(");
    const auto compact = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(family));

    const size_t mtp_family = compact.find(
        "buildMTPWorkspaceFamilyManifest(");
    const size_t maintenance_family = compact.find(
        "materializeDeviceMoERebalanceMaintenanceGraphForFamily()");
    const size_t maintenance_stream = compact.find(
        "void*constmaintenance_stream=");
    const size_t initial_publication = compact.find(
        "publishMoEOverlayDeviceInitialRuntime(maintenance_stream)");
    const size_t transaction_initialization = compact.find(
        "resetRequestOwnedDeviceTransaction(",
        initial_publication);

    ASSERT_NE(mtp_family, std::string::npos);
    ASSERT_NE(maintenance_family, std::string::npos);
    ASSERT_NE(maintenance_stream, std::string::npos);
    ASSERT_NE(initial_publication, std::string::npos);
    ASSERT_NE(transaction_initialization, std::string::npos);
    EXPECT_LT(mtp_family, initial_publication)
        << "The immutable initial template must include every retained MTP/NextN layer.";
    EXPECT_LT(maintenance_family, initial_publication)
        << "The controller graph declaration may contribute runtime bindings.";
    EXPECT_LT(maintenance_stream, initial_publication)
        << "Initial publication must use the exact retained controller stream.";
    EXPECT_LT(initial_publication, transaction_initialization)
        << "No request-owned maintenance state may observe the partial runtime family.";

    const auto publication_region = compact.substr(
        maintenance_stream,
        transaction_initialization - maintenance_stream);
    EXPECT_EQ(
        publication_region.find("synchronizeStream"),
        std::string::npos)
        << "The setup handoff must remain an event-ordered device operation.";
    EXPECT_EQ(
        publication_region.find("synchronizeDevice"),
        std::string::npos)
        << "Publishing the runtime family must never drain the GPU.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPPendingLogitsStreamsUseOwnershipHelpers)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");

    /*
     * Pending logits streams are not general-purpose scratch pointers. They
     * encode ownership of an asynchronous graph replay stream from a logits
     * producer to exactly the next consumer. Remove the helper implementation
     * itself, then require every remaining production use to go through the
     * explicit publish/consume/peek/clear verbs.
     */
    std::string guarded_source = source;
    const size_t helper_begin = guarded_source.find(
        "const char *DeviceGraphOrchestrator::pendingLogitsStreamRoleName(");
    ASSERT_NE(helper_begin, std::string::npos);
    const size_t helper_end = guarded_source.find(
        "void DeviceGraphOrchestrator::setMTPAllPositionVerifierSyncDeferralEnabled",
        helper_begin);
    ASSERT_NE(helper_end, std::string::npos);
    guarded_source.erase(helper_begin, helper_end - helper_begin);

    const auto executable_source = stripCommentsAndStringLiterals(guarded_source);
    const std::vector<std::string> legacy_raw_fields = {
        "pending_mtp_logits_stream_",
        "pending_main_decode_logits_stream_",
        "pending_all_position_logits_stream_",
    };
    for (const auto &field : legacy_raw_fields)
    {
        EXPECT_EQ(executable_source.find(field), std::string::npos)
            << field << " must not come back as a role-specific raw stream field.";
        EXPECT_EQ(stripCommentsAndStringLiterals(header).find(field), std::string::npos)
            << field << " must not come back as a role-specific raw stream field.";
    }

    const auto executable_header = stripCommentsAndStringLiterals(header);
    const auto compact_executable_header = removeAsciiWhitespace(executable_header);
    EXPECT_NE(executable_header.find("struct PendingLogitsStreamHandoff"), std::string::npos)
        << "Pending stream storage should remain structurally wrapped.";
    EXPECT_NE(compact_executable_header.find("std::array<PendingLogitsStreamHandoff,3>pending_logits_streams_"),
              std::string::npos)
        << "Pending stream storage should stay role-indexed instead of scattered into raw fields.";
    EXPECT_NE(compact_executable_header.find("void*stream_=nullptr"), std::string::npos)
        << "The raw stream pointer must stay private to the handoff object.";
    EXPECT_NE(executable_header.find("bool canPublish(void *candidate) const"), std::string::npos)
        << "The one-shot overwrite rule should live on the handoff object.";
    EXPECT_EQ(executable_header.find("void *&pendingLogitsStreamSlot"), std::string::npos)
        << "Do not expose mutable raw stream references from the orchestrator.";
    EXPECT_EQ(executable_source.find("pending_logits_streams_"), std::string::npos)
        << "Production code outside the helper implementation must not touch the slot table directly.";
    EXPECT_EQ(executable_source.find("pendingLogitsStreamSlot("), std::string::npos)
        << "Production code must use the handoff object API, not a raw slot helper.";

    EXPECT_NE(source.find("publishPendingLogitsStream("), std::string::npos);
    EXPECT_NE(source.find("consumePendingLogitsStream("), std::string::npos);
    EXPECT_NE(source.find("peekPendingLogitsStream("), std::string::npos);
    EXPECT_NE(source.find("clearPendingLogitsStream("), std::string::npos);
    EXPECT_NE(source.find("Cannot replace unconsumed pending logits stream"), std::string::npos)
        << "Publishing a different stream over an unconsumed logits handoff must hard-fail.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MainLogitsDeviceConsumersJoinDurableForwardEvent)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto helper = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "void *DeviceGraphOrchestrator::prepareMainLogitsDeviceConsumer(",
        "bool DeviceGraphOrchestrator::waitForPendingLogitsStream(")));
    const auto greedy = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "int DeviceGraphOrchestrator::sampleGreedyOnDevice()",
        "int DeviceGraphOrchestrator::sampleOnDevice(")));
    const auto stochastic = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "int DeviceGraphOrchestrator::sampleOnDeviceAtLogicalPosition(",
        "bool DeviceGraphOrchestrator::requiresMPICoordinatedDecodeSampling(")));
    const auto device_target = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::sampleGreedyFromMainLogitsToDeviceTargetSlot(",
        "int DeviceGraphOrchestrator::sampleGreedyFromAllPositionLogitsOnDevice(")));
    const auto batched = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishMainLogitsBatchSamplesToDeviceResidentState(",
        "bool DeviceGraphOrchestrator::applyPenaltiesOnDevice(")));

    EXPECT_NE(
        helper.find(
            "waitForForwardGraphOutputReady(stream,DeviceTimelineRole::TargetSampler,require_main_forward?ForwardGraphOutputKind::MainForward:ForwardGraphOutputKind::Any,consumer_name)"),
        std::string::npos)
        << "The common main-logits consumer boundary must join the durable "
           "forward event on its exact sampler stream.";
    EXPECT_EQ(helper.find("synchronizeStream"), std::string::npos);
    EXPECT_EQ(helper.find("synchronizeDevice"), std::string::npos);

    for (const auto *body : {&greedy, &stochastic, &device_target})
    {
        EXPECT_NE(
            body->find("prepareMainLogitsDeviceConsumer("),
            std::string::npos)
            << "Every terminal main-logits sampler must use the typed durable rendezvous.";
        EXPECT_EQ(
            body->find(
                "consumePendingLogitsStream(PendingLogitsStreamRole::MainDecode"),
            std::string::npos)
            << "A sampler must not bypass the durable rendezvous by consuming "
               "the optional raw-stream handoff directly.";
    }

    EXPECT_NE(
        batched.find(
            "waitForForwardGraphOutputReady(stream,DeviceTimelineRole::TargetSampler,ForwardGraphOutputKind::Any,"),
        std::string::npos)
        << "Request-batched main logits may occupy either graph-declared "
           "surface, but still require the durable producer event.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPSidecarGraphCaptureInstallsLocalTPBoundaryHook)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto collective_scan = sliceBetween(
        sidecar_body,
        "sidecar_cache.collective_nodes.clear();",
        "sidecar_cache.valid = true;");
    EXPECT_NE(
        collective_scan.find("node->stage->isCollectiveStage()"),
        std::string::npos)
        << "MTP sidecar discovery must consume the canonical stage-level "
           "collective contract so TP KV/GDN handoffs cannot be omitted.";
    EXPECT_EQ(
        collective_scan.find("ComputeStageType::ALLREDUCE"),
        std::string::npos)
        << "A sidecar-local enum list can silently force specialized "
           "collectives out of whole-graph capture.";

    const size_t policy_build = sidecar_body.find(
        "auto capture_policy_result = buildDecodeCapturePolicyForGraph(");
    ASSERT_NE(policy_build, std::string::npos)
        << "MTP sidecar execution must continue to build a decode capture policy.";
    const size_t boundary_hook =
        sidecar_body.find("capture_policy.capture_boundary", policy_build);
    ASSERT_NE(boundary_hook, std::string::npos)
        << "MTP sidecar graph capture must join the same LocalTP capture lifecycle as main decode.";
    const size_t boundary_call =
        sidecar_body.find("waitAtDecodeGraphCaptureBoundary(", boundary_hook);
    ASSERT_NE(boundary_call, std::string::npos)
        << "The sidecar boundary hook must route through DeviceGraphOrchestrator so participant indices are validated.";
    const size_t execute_call =
        sidecar_body.find("executor_.executeDecodeWithCapturePolicy(", policy_build);
    ASSERT_NE(execute_call, std::string::npos)
        << "MTP sidecar execution must still use the centralized capture policy path.";

    EXPECT_LT(policy_build, boundary_hook)
        << "The sidecar capture policy should be built before installing the lifecycle hook.";
    EXPECT_LT(boundary_hook, execute_call)
        << "LocalTP participants must install capture entry/exit rendezvous before sidecar execution.";
    EXPECT_LT(boundary_call, execute_call)
        << "The sidecar hook must be installed before entering the executor capture path.";
}

/**
 * @brief MTP sidecars must use the same retained-parent authority as forward.
 *
 * The sidecar bypasses ForwardExecutionEngine during the hosted HIP generation
 * loop. If its centralized graph-policy helper only applies the native envelope,
 * the authority endpoint silently reverts to captured/manual/captured host
 * replay even though the shared ExpertOverlay composer can submit one retained
 * parent and service the CPU ticket concurrently.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MTPSidecarPolicyInstallsAndReplaysSharedRetainedParent)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    const auto policy = sliceBetween(
        compact,
        "DeviceGraphOrchestrator::buildDecodeCapturePolicyForGraph(",
        "boolDeviceGraphOrchestrator::hasHeterogeneousCollectiveExecutionDomain(");
    ASSERT_FALSE(policy.empty());
    EXPECT_NE(
        policy.find("makeMoEOverlayRetainedParentPlan(graph)"),
        std::string::npos)
        << "Every direct graph caller must resolve the shared ExpertOverlay "
           "parent after applying its native envelope.";
    EXPECT_NE(
        policy.find(
            "policy.graph_replay_plan_policy=retained_parent->replay_policy"),
        std::string::npos);
    EXPECT_NE(
        policy.find(
            "policy.retained_parent_composer=std::move(retained_parent->composer)"),
        std::string::npos);

    const auto hosted = sliceBetween(
        compact,
        "boolDeviceGraphOrchestrator::replayHostedMTPSidecar(",
        "boolDeviceGraphOrchestrator::replayHostedMTPGroupedVerifier(");
    ASSERT_FALSE(hosted.empty());
    EXPECT_NE(
        hosted.find(
            "cache->segment_cache.graph_replay_plan_policy!="
            "capture_policy.graph_replay_plan_policy"),
        std::string::npos)
        << "Hosted replay must reject a policy that differs from setup.";
    EXPECT_NE(
        hosted.find("capture_policy.retained_parent_composer"),
        std::string::npos)
        << "Hosted replay must pass the shared composer back to the sealed "
           "cache instead of walking its child units.";
    EXPECT_EQ(hosted.find("constboolsegmented="), std::string::npos)
        << "A child-unit count is not a replay authority.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPFirstUseCaptureAndParentPublicationAreAtomic)
{
    const auto root = repoRoot();
    const auto executor_source = readFile(
        root / "src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp");
    const auto orchestrator_source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto first_use = sliceBetween(
        executor_source,
        "// ===== First use: prepare, capture, instantiate, and launch =====",
        "// Replay is handled by the fast path above;");
    EXPECT_EQ(first_use.find("runStages("), std::string::npos)
        << "Transaction zero must never execute through an eager stage loop.";
    EXPECT_EQ(first_use.find("MaterializeOnly"), std::string::npos)
        << "Capture must launch transaction zero; metadata-only capture is a retired fallback.";
    expectNeedleBefore(
        first_use,
        "DeviceGraphCaptureController::buildCapturePlan(",
        "DeviceGraphCaptureController::executeCapturePhase(",
        "Launch topology must be planned before transaction-zero capture begins.");
    expectNeedleBefore(
        first_use,
        "DeviceGraphCaptureController::executeCapturePhase(",
        "segment_cache.initialized = true;",
        "The cache becomes initialized only after transaction zero launches successfully.");
    expectNeedleBefore(
        first_use,
        "segment_cache.initialized = true;",
        "segment_cache.needs_capture = false;",
        "Executable ownership and replay readiness must publish atomically.");
    EXPECT_EQ(executor_source.find("CapturePublicationPolicy"), std::string::npos);

    const auto sidecar = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    EXPECT_EQ(
        sidecar.find("try_gpu_graph_capture && !rebuilt_graph"),
        std::string::npos)
        << "A freshly built GPU sidecar must capture during its first invocation.";
    EXPECT_EQ(sidecar.find("plain_after_build"), std::string::npos);
    EXPECT_NE(
        sidecar.find("eager execution is forbidden"),
        std::string::npos)
        << "GPU sidecars must fail closed when graph capture is unavailable.";
    EXPECT_NE(
        sidecar.find("sidecar_dynamic_stream,"),
        std::string::npos)
        << "Sidecar execution must use the exact capture-owned producer stream.";

    const auto publication = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(");
    EXPECT_NE(
        publication.find("finalizeMTPSpeculativeStatePublicationLaunch("),
        std::string::npos);
    EXPECT_EQ(
        publication.find("materializeMTPDeviceGenerationLoopGraph("),
        std::string::npos)
        << "The exclusive logical-state writer must not also own fallible parent-graph composition.";
}

/**
 * @brief Keep collectives embedded in composite stages visible to graph policy.
 *
 * Most collectives have a dedicated stage type. Prefix-cache payload
 * rehydration and MoE maintenance still compose local work with a collective,
 * so their instance predicates remain explicit. Ordinary current-batch LLEP
 * is different: its local plan/apply phases report non-collective and the
 * intervening TP allreduce owns the payload allgather as a typed sideband.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, CompositeMoEStagesPublishConditionalCollectiveContracts)
{
    const auto root = repoRoot();
    const auto expert_header = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.h");
    const auto expert_source = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");
    const auto current_batch_header = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEGPUCurrentBatchLLEPStage.h");
    const auto qwen_graph = readFile(
        root / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto rebalance_header = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEDeviceRebalanceStage.h");
    const auto rebalance_source = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEDeviceRebalanceStage.cpp");

    EXPECT_NE(
        expert_header.find("bool isCollectiveStage() const override;"),
        std::string::npos);
    const auto expert_contract = sliceBetween(
        expert_source,
        "bool MoEExpertComputeStage::isCollectiveStage() const",
        "bool MoEExpertComputeStage::isGraphCapturable() const");
    EXPECT_NE(
        expert_contract.find("params_.prefix_runtime_device_rehydration"),
        std::string::npos)
        << "Only typed prefix-runtime rehydration remains a composite collective.";
    EXPECT_EQ(
        expert_contract.find("GraphPhasedCurrentBatch"),
        std::string::npos)
        << "Current-batch LLEP is lowered through an explicit TP sideband.";
    EXPECT_NE(
        current_batch_header.find(
            "bool isCollectiveStage() const override { return false; }"),
        std::string::npos)
        << "Local plan/apply phases must not hide collective ownership.";
    EXPECT_NE(
        qwen_graph.find("moe_current_batch_llep_payload"),
        std::string::npos)
        << "The production graph must attach current-batch payload bytes to a TP collective.";

    EXPECT_NE(
        rebalance_header.find("bool isCollectiveStage() const override;"),
        std::string::npos);
    const auto rebalance_contract = sliceBetween(
        rebalance_source,
        "bool MoEDeviceRebalanceStage::isCollectiveStage() const",
        "bool MoEDeviceRebalanceStage::isGraphCapturable() const");
    EXPECT_NE(
        rebalance_contract.find("gathersStateInline()"),
        std::string::npos);
    EXPECT_NE(
        rebalance_contract.find("runsController() && usesTransferSlotApply()"),
        std::string::npos);
    EXPECT_EQ(
        rebalance_contract.find("TransferPreparedPayload"),
        std::string::npos)
        << "The retired host-selected transport graph must not remain a collective owner.";
}

/**
 * @brief Prevent auxiliary maintenance capture from hiding its collectives.
 *
 * The ordinary forward engine and the MoE maintenance scheduler used to build
 * independent collective classifications. The maintenance scheduler then
 * hardcoded `has_collective_nodes=false`, which disabled graph capture for two
 * otherwise capture-ready phase-split rebalance stages. Keep graph discovery,
 * cached ownership, capture policy, and executor classification tied to the
 * same instance-level node set.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, MoEMaintenanceCaptureUsesGraphOwnedCollectiveDiscovery)
{
    const auto root = repoRoot();
    const auto graph_header = readFile(
        root / "src/v2/execution/local_execution/graph/ComputeGraph.h");
    const auto graph_source = readFile(
        root / "src/v2/execution/local_execution/graph/ComputeGraph.cpp");
    const auto engine_source = readFile(
        root / "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto orchestrator_header = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto orchestrator_source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    EXPECT_NE(
        graph_header.find(
            "std::unordered_set<std::string> collectiveNodeNames() const;"),
        std::string::npos);
    EXPECT_NE(
        graph_source.find(
            "ComputeGraph::collectiveNodeNames() const"),
        std::string::npos);
    EXPECT_NE(
        graph_source.find(
            "node->stage->isCollectiveStage()"),
        std::string::npos);
    EXPECT_NE(
        engine_source.find(
            "auto collective_nodes = graph.collectiveNodeNames();"),
        std::string::npos);
    EXPECT_EQ(
        engine_source.find("collectCollectiveNodeNames"),
        std::string::npos)
        << "Forward execution must not grow a second collective classifier.";

    EXPECT_NE(
        orchestrator_header.find(
            "std::unordered_set<std::string> collective_nodes;"),
        std::string::npos);
    const auto maintenance_materialization = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::\n"
        "        materializeDeviceMoERebalanceMaintenanceGraphForFamily()",
        "bool DeviceGraphOrchestrator::maybeRunDeviceMoERebalanceMaintenanceGraph(");
    EXPECT_NE(
        maintenance_materialization.find(
            "cache.graph->collectiveNodeNames()"),
        std::string::npos)
        << "Collective ownership must be discovered once from the eagerly "
           "materialized graph family, before any maintenance launch.";

    const auto maintenance_launch = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::maybeRunDeviceMoERebalanceMaintenanceGraph(",
        "// =====================================================================\n"
        "    // IForwardExecutionHost interface implementations");
    EXPECT_EQ(
        maintenance_launch.find("collectiveNodeNames()"),
        std::string::npos)
        << "The hot launch path must consume the graph-family declaration, "
           "not rediscover collective ownership.";
    EXPECT_NE(
        maintenance_launch.find(
            "!active_cache.collective_nodes.empty()"),
        std::string::npos);
    EXPECT_NE(
        maintenance_launch.find(
            "&active_cache.collective_nodes"),
        std::string::npos);
    EXPECT_EQ(
        maintenance_launch.find("/*has_collective_nodes=*/false"),
        std::string::npos)
        << "A phase-split maintenance graph must never suppress its embedded "
           "NCCL/RCCL stages when selecting capture policy.";
}

/**
 * @brief Locks MTP metadata planning to complete verifier-row capacity.
 *
 * The maximum MTP draft depth does not include the target verifier's bonus row.
 * Dynamic depth fifteen therefore materializes a sixteen-row graph. Declaring
 * only the draft depth leaves the strict serial-family preflight four bytes
 * short when that graph first publishes accepted-state indices.
 */
TEST(
    Test__GpuWorkspaceAllocationPolicy,
    MTPMetadataFamilyDeclarationIncludesBonusVerifierRow)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    EXPECT_NE(
        source.find(
            "metadata_shape.max_draft_tokens,\n"
            "                std::max(1, mtp_max_verifier_rows_)"),
        std::string::npos)
        << "The eager metadata participant must own every configured verifier "
           "row, including the all-drafts-accepted bonus row.";
    EXPECT_EQ(
        source.find(
            "metadata_shape.max_draft_tokens,\n"
            "                std::max(1, mtp_max_draft_depth_)"),
        std::string::npos)
        << "Draft-only capacity recreates the dynamic-depth-15 64-byte versus "
           "68-byte state-index mismatch.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPShiftedKVAsyncHandoffUsesEventBeforeConsumers)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto runner_interface =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto publication_stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp");
    const auto transaction_record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordDeviceResidentMTPTransactionMutation(",
        "bool DeviceGraphOrchestrator::recordRestoredDeviceResidentMTPTransaction(");
    const auto metadata_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
        "std::vector<ForwardExecutionEngine::ReplayCacheObservation>");
    const auto publication_lifecycle_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");

    EXPECT_NE(header.find("struct PendingShiftedMTPKVReadyState"), std::string::npos)
        << "Deferred shifted MTP KV writes must be represented by an explicit owned state object.";
    EXPECT_NE(header.find("recordShiftedMTPKVReady"), std::string::npos);
    EXPECT_NE(header.find("waitForPendingShiftedMTPKVReady"), std::string::npos);
    EXPECT_NE(source.find("shifted_mtp_kv_ready_events"), std::string::npos);
    EXPECT_NE(source.find("shifted_mtp_kv_ready_waits"), std::string::npos);

    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    EXPECT_NE(sidecar_body.find("waitForPendingShiftedMTPKVReady"), std::string::npos)
        << "A new MTP sidecar run must wait before reading/appending shifted MTP KV.";
    EXPECT_NE(sidecar_body.find("recordShiftedMTPKVReady"), std::string::npos)
        << "KV-only sidecar replay must publish an event if it skips CPU stream sync.";
    EXPECT_NE(sidecar_body.find("shifted_mtp_kv_stream_syncs_deferred"), std::string::npos);
    EXPECT_NE(sidecar_body.find("recordDeviceResidentMTPTransactionMutation("),
              std::string::npos)
        << "Every successful GPU sidecar must advance the request transaction fence.";
    EXPECT_NE(transaction_record_body.find(
                  "cache->deviceSequenceCachedTokenCountPtr(0)"),
              std::string::npos)
        << "The request transaction must name each shifted cache's canonical "
           "device count, not a copied metadata row.";
    EXPECT_EQ(sidecar_body.find(
                  "static_cast<const int32_t *>(effective_position_ids_device)"),
              std::string::npos)
        << "Device position ids describe append geometry but do not own the "
           "post-append shifted-cache count.";
    const size_t kv_only_guard = sidecar_body.find("if (!kv_cache_only)");
    const size_t logits_defer = sidecar_body.find("deferredSamplingStream");
    ASSERT_NE(kv_only_guard, std::string::npos);
    ASSERT_NE(logits_defer, std::string::npos);
    EXPECT_LT(kv_only_guard, logits_defer)
        << "KV-only sidecar replay must not use the pending-logits stream handoff; it owns shifted KV.";

    const auto retired_host_publish_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatch(");
    EXPECT_NE(retired_host_publish_body.find(
                  "GPU MTP spec-state publication from host step plans is retired"),
              std::string::npos)
        << "GPU publication must stay on the compact device-resident path; "
           "the host step-plan publisher is CPU compatibility only.";

    const auto publish_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(");
    const size_t publish_wait = publish_body.find("waitForPendingShiftedMTPKVReady");
    const size_t publication_launch =
        publish_body.find("executeMTPStatePublicationGraph");
    ASSERT_NE(publish_wait, std::string::npos);
    ASSERT_NE(publication_launch, std::string::npos);
    EXPECT_LT(publish_wait, publication_launch)
        << "Accepted-state publication truncates MTP KV and must wait for deferred shifted appends first.";
    EXPECT_NE(
        publication_stage_source.find(
            "publishSequenceStateFromDeviceMetadata("),
        std::string::npos)
        << "The captured publication stage must own primary and shifted KV mutation.";
    const size_t terminal_hidden_publish =
        publish_body.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState");
    const size_t lifecycle_finalize =
        publish_body.find("finalizeMTPSpeculativeStatePublicationLaunch");
    const size_t ready_event =
        publication_lifecycle_body.find("recordAcceptedSpecPublicationReady");
    const size_t live_epoch_advance =
        publication_lifecycle_body.find("handleLivePrefixReplayStateAfterMutation");
    const size_t logical_mailbox_publish =
        publication_lifecycle_body.find("recordDeviceResidentLogicalSequenceStateMailbox");
    ASSERT_NE(terminal_hidden_publish, std::string::npos);
    ASSERT_NE(lifecycle_finalize, std::string::npos);
    ASSERT_NE(ready_event, std::string::npos);
    ASSERT_NE(live_epoch_advance, std::string::npos);
    ASSERT_NE(logical_mailbox_publish, std::string::npos);
    EXPECT_LT(terminal_hidden_publish, lifecycle_finalize)
        << "Publication readiness must cover the accepted verifier terminal hidden rows.";
    EXPECT_LT(live_epoch_advance, logical_mailbox_publish)
        << "Device-outcome publication must first advance the live-state epoch, "
           "then create a fresh arena-backed logical-state mailbox for that "
           "epoch. Retargeting a pre-publication mailbox would preserve stale "
           "ownership and add an unnecessary readiness event.";
    EXPECT_NE(publish_body.find("spec_state_terminal_hidden_publications"), std::string::npos)
        << "Terminal-hidden publication should be visible in perf stats.";
    EXPECT_NE(publication_lifecycle_body.find("recordDeviceResidentMTPTransactionMutation("),
              std::string::npos)
        << "Direct publication must advance the same request transaction after "
           "mutating canonical shifted-cache counts.";
    EXPECT_EQ(
        publish_body.find("prepareLivePrefixMutationReadyEvent("),
        std::string::npos)
        << "Accepted-state publication owns AcceptedSpecPublicationReady; it "
           "must not reserve the independent live-prefix mutation channel.";
    EXPECT_EQ(
        publish_body.find("recordLivePrefixMutationReady("),
        std::string::npos)
        << "Accepted-state publication must publish exactly one typed lifecycle "
           "edge instead of impersonating a prefix restore.";
    EXPECT_NE(metadata_body.find("request.outcome.mtp_transaction"),
              std::string::npos)
        << "Publication preflight must consume the child-local outcome lease.";
    expectNeedleBefore(
        metadata_body,
        "waitForDeviceResidentMTPTransaction(",
        "materializeMTPSpeculativeStatePublicationGraph(",
        "Publication metadata must wait for the transaction's latest mutation "
        "fence before freezing the captured publication bindings.");

    const auto shifted_mutation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordShiftedMTPKVReady(",
        "bool DeviceGraphOrchestrator::waitForPendingShiftedMTPKVReady(");
    const auto executable_shifted_mutation_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shifted_mutation_body));
    EXPECT_EQ(executable_shifted_mutation_body.find("clearPendingAllPositionVerifierStateReady()"),
              std::string::npos)
        << "Shifted-MTP KV epoch updates must not discard the verifier-state "
           "event that accepted-state publication still needs for row-snapshot "
           "restore ordering.";
    EXPECT_EQ(shifted_mutation_body.find(
                  "retargetDeviceResidentShiftedMTPKVStateMailboxAfterMutation"),
              std::string::npos)
        << "Request transactions keep stable identity; live-state epoch retargeting is obsolete.";
    EXPECT_EQ(executable_shifted_mutation_body.find(
                  "handleLivePrefixReplayStateAfterMutation("),
              std::string::npos)
        << "Shifted MTP KV owns a narrow event-ordered mutation on every GPU "
           "model. MoE must not destroy main/verifier/sidecar graph captures.";
    EXPECT_EQ(executable_shifted_mutation_body.find(
                  "recordLivePrefixMutation("),
              std::string::npos)
        << "Auxiliary shifted KV must never advance the main live-state epoch.";
    EXPECT_EQ(executable_shifted_mutation_body.find(
                  "++live_replay_state_epoch_"),
              std::string::npos)
        << "The main logical-state mailbox remains current across shifted-KV appends.";
    EXPECT_NE(executable_shifted_mutation_body.find(
                  "++shifted_mtp_kv_mutation_generation_"),
              std::string::npos)
        << "Shifted KV needs an independent, event-backed mutation generation.";
    expectNeedleBefore(
        executable_shifted_mutation_body,
        "backend->recordEvent(",
        "++shifted_mtp_kv_mutation_generation_",
        "The shifted-KV event and generation must be published atomically at the producer boundary.");
    EXPECT_NE(shifted_mutation_body.find("mutation_domain"),
              std::string::npos)
        << "PerfStats must identify the independent shifted-cache mutation domain.";

    const auto main_mutation_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "DeviceGraphOrchestrator::recordLivePrefixMutation(",
            "void DeviceGraphOrchestrator::recordLivePrefixSessionReset(")));
    EXPECT_NE(main_mutation_body.find(
                  "device_resident_logical_sequence_state_mailbox_.valid()"),
              std::string::npos)
        << "A main-state epoch transition must reject a still-live logical-state mailbox.";
    expectNeedleBefore(
        main_mutation_body,
        "device_resident_logical_sequence_state_mailbox_.valid()",
        "++live_replay_state_epoch_",
        "Mailbox retirement is a precondition of every main live-state epoch transition.");

    const auto row_select_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPHiddenRowSelect(",
        "bool DeviceGraphOrchestrator::executeMTPTerminalHiddenRowSelect(");
    EXPECT_NE(row_select_body.find("cache.stage->setGPUStream(stream)"), std::string::npos)
        << "Publication must be able to bind terminal-hidden row-select to the publication stream.";

    const auto boundary_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareShiftedMTPKVCommitBoundary(",
        "DeviceResidentLogicalSequenceStateHandle");
    const auto compact_boundary =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(boundary_body));
    expectNeedleBefore(
        compact_boundary,
        "if(state_.device_id.is_gpu())",
        "cache.get_cached_tokens",
        "GPU transaction validation must be selected before the CPU-only count path.");
    EXPECT_NE(compact_boundary.find("transaction->state->cachedTokensForDepth(depth)"),
              std::string::npos)
        << "The boundary must validate the exact canonical count named by the lease.";
    EXPECT_NE(compact_boundary.find("waitForDeviceResidentMTPTransaction("),
              std::string::npos)
        << "Device-owned cache counts require an event-ordered transaction wait.";
    EXPECT_NE(boundary_body.find(
                  "device_resident_shifted_mtp_kv_commit_boundaries"),
              std::string::npos)
        << "Perfstats must prove that production commits consumed the resident boundary.";
    EXPECT_EQ(boundary_body.find("host_mirror_lag"), std::string::npos)
        << "A stale host count must never be accepted as a compatibility policy.";
    EXPECT_EQ(runner_interface.find("DeviceResidentShiftedMTPKVStateMailbox"),
              std::string::npos)
        << "The duplicate shifted-cache mailbox type must stay retired.";

    const auto sequential_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromCurrentTerminalHidden(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceTargetSample(");
    const auto device_target_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceTargetSample(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceResidentLogicalState(");
    const auto initial_device_outcome_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPInitialShiftedRowFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceTargetSample(");
    const auto resident_logical_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceResidentLogicalState(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromDeviceOutcome(");
    const auto device_outcome_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromPartialForward(");
    const auto partial_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromPartialForward(",
        "const float *DeviceGraphOrchestrator::mtpLogits() const");
    const auto sequential_executable = stripCommentsAndStringLiterals(sequential_body);
    const auto device_target_executable = stripCommentsAndStringLiterals(device_target_body);
    const auto initial_device_outcome_executable =
        stripCommentsAndStringLiterals(initial_device_outcome_body);
    const auto resident_logical_executable = stripCommentsAndStringLiterals(resident_logical_body);
    const auto device_outcome_executable = stripCommentsAndStringLiterals(device_outcome_body);
    const auto partial_executable = stripCommentsAndStringLiterals(partial_body);
    const auto sidecar_executable = stripCommentsAndStringLiterals(sidecar_body);

    // Metadata checks borrow on a setup stream; only the actual sidecar or
    // mailbox writer may retire the publication on its execution stream. The
    // matching CUDA/HIP held-reader proof tests the resulting event DAG.
    const auto batch_condition_executable = stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::advanceMTPRequestBatchConditionOnDevice(",
        "bool DeviceGraphOrchestrator::forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots("));
    for (const auto *body : {&batch_condition_executable,
                             &sequential_executable,
                             &initial_device_outcome_executable,
                             &device_target_executable,
                             &resident_logical_executable,
                             &device_outcome_executable,
                             &partial_executable})
    {
        EXPECT_NE(body->find("waitForPendingShiftedMTPKVReadyForObservation("),
                  std::string::npos)
            << "Shifted-cache metadata must preserve the writer's publication.";
        EXPECT_EQ(body->find("waitForPendingShiftedMTPKVReady("), std::string::npos)
            << "Metadata cannot consume an edge on an unrelated stream.";
    }

    expectNeedleBefore(
        sequential_executable,
        "waitForPendingShiftedMTPKVReady",
        "prepareShiftedMTPKVCommitBoundary",
        "Sequential shifted-row commits must order deferred graph appends before selecting the cache-state owner.");
    expectNeedleBefore(
        device_target_executable,
        "waitForPendingShiftedMTPKVReady",
        "prepareShiftedMTPKVCommitBoundary",
        "Device-target shifted-row commits must order deferred graph appends before selecting the cache-state owner.");
    expectNeedleBefore(
        resident_logical_executable,
        "DeviceResidentLogicalStateReadScope",
        "waitForPendingShiftedMTPKVReady",
        "Resident correction shifted commits must first open a scoped publication reader.");
    expectNeedleBefore(
        resident_logical_executable,
        "waitForPendingShiftedMTPKVReady",
        "prepareShiftedMTPKVCommitBoundary",
        "Resident correction shifted commits must order deferred graph appends before consuming the device boundary.");
    expectNeedleBefore(
        device_outcome_executable,
        "waitForPendingShiftedMTPKVReady",
        "prepareShiftedMTPKVCommitBoundary",
        "Device-outcome suffix commits must order deferred graph appends before consuming the device boundary.");
    expectNeedleBefore(
        partial_executable,
        "waitForPendingShiftedMTPKVReady",
        "prepareShiftedMTPKVCommitBoundary",
        "Partial-forward shifted-row commits must order deferred graph appends before selecting the cache-state owner.");

    for (const auto *body : {&sequential_executable,
                             &device_target_executable,
                             &resident_logical_executable,
                             &device_outcome_executable,
                             &partial_executable})
    {
        EXPECT_EQ(body->find("get_cached_tokens"), std::string::npos)
            << "Shifted-row commit entry points must not inspect host cache counters directly.";
        EXPECT_NE(body->find("prepareShiftedMTPKVCommitBoundary"),
                  std::string::npos)
            << "Every shifted-row commit entry point must use the centralized ownership contract.";
    }

    EXPECT_NE(resident_logical_body.find("DeviceResidentLogicalStateReadScope"),
              std::string::npos)
        << "Resident correction shifted commits must retain mailbox ownership until all shifted-KV reads are enqueued.";
    EXPECT_NE(resident_logical_body.find("nextConditionTokenDeviceForRequest"),
              std::string::npos)
        << "Resident correction shifted commits must consume the device-derived next condition token.";
    EXPECT_NE(resident_logical_body.find("targetPositionDeviceForRequest"),
              std::string::npos)
        << "Resident correction shifted commits must consume the mailbox's "
           "request-local target position directly on device.";
    EXPECT_EQ(resident_logical_body.find("position_offset_override"),
              std::string::npos)
        << "A host scalar position override is not part of a fully resident "
           "logical-state handoff.";
    EXPECT_NE(resident_logical_body.find(
                  "/*device_position_offset=*/already_appended_tokens"),
              std::string::npos)
        << "Any already-appended suffix offset must be composed by the backend "
           "with the resident position row.";
    EXPECT_EQ(resident_logical_executable.find("state_.positions"),
              std::string::npos)
        << "Resident correction shifted commits must not derive positions from "
           "non-authoritative host mirrors.";
    EXPECT_EQ(resident_logical_executable.find("get_position()"),
              std::string::npos)
        << "Resident correction shifted commits must not call host logical getters.";
    EXPECT_NE(resident_logical_body.find("/*draft_condition_tokens=*/nullptr"),
              std::string::npos)
        << "Resident correction shifted commits must use the external device-token sidecar path.";
    EXPECT_EQ(device_target_executable.find("position_offset_override"),
              std::string::npos)
        << "The device-target API must not admit a host-owned position override.";
    EXPECT_EQ(device_target_executable.find("state_.positions"),
              std::string::npos)
        << "Device-target shifted commits must not inspect the host position mirror.";
    EXPECT_NE(device_target_body.find(
                  "transaction.state->cachedTokensForDepth(/*depth=*/0)"),
              std::string::npos)
        << "Device-target shifted commits must source positions from the canonical transaction count.";
    EXPECT_NE(device_target_body.find("mtpShiftedPrefixOffset(graph_builder_->config().mtpShiftedCacheOrigin())"),
              std::string::npos);
    EXPECT_NE(device_target_body.find("/*device_position_offset=*/shifted_position_offset"),
              std::string::npos)
        << "The device position must use the exact model's shifted-cache origin.";
    const auto host_resolved_target_publication_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::stageStochasticTargetTokenForDeviceSampling(",
        "bool DeviceGraphOrchestrator::publishDeviceResidentConditionTokenToTargetSampleSlot(");
    EXPECT_NE(
        host_resolved_target_publication_body.find(
            "enqueuePublishInt32ControlScalarDevice("),
        std::string::npos)
        << "Host-resolved request-policy tokens must acquire a persistent device "
           "owner through the explicit scalar publication kernel.";
    EXPECT_EQ(
        stripCommentsAndStringLiterals(
            host_resolved_target_publication_body)
            .find("hostToDevice"),
        std::string::npos)
        << "A stack-backed asynchronous H2D copy is not a valid token ownership boundary.";
    EXPECT_NE(
        host_resolved_target_publication_body.find(
            "recordStochasticTargetSampleReady("),
        std::string::npos)
        << "The target slot must publish the exact scalar-kernel producer stream.";
    // Cold capture records but does not execute model reads. Its explicit
    // early return is guarded above; the live submission retains the original
    // publication lease and producer/consumer event ordering.
    const auto cold_begin = sidecar_executable.find("if (materialize_only)");
    ASSERT_NE(cold_begin, std::string::npos);
    const auto live_begin = sidecar_executable.find(
        "if (mtpGraphReuseDiagnosticsEnabledForContext(sidecar_context))", cold_begin);
    ASSERT_NE(live_begin, std::string::npos);
    const auto live_sidecar_submission = sidecar_executable.substr(live_begin);
    expectNeedleBefore(
        live_sidecar_submission,
        "acquireReadLease",
        "sidecar_cache.graph->reset()",
        "Every executing terminal-hidden sidecar must acquire the exact publication lease immediately before graph submission.");
    expectNeedleBefore(
        live_sidecar_submission,
        "sidecar_cache.graph->reset()",
        "stillOwns",
        "The common sidecar boundary must verify terminal-hidden ownership after submitting the graph read.");
    EXPECT_NE(sidecar_body.find("sidecar_terminal_hidden_read_leases"),
              std::string::npos)
        << "Common sidecar terminal-hidden consumption must remain visible in perf counters.";
    EXPECT_EQ(resident_logical_executable.find("acquireReadLease"),
              std::string::npos)
        << "Caller-specific terminal-hidden leases must not duplicate the common sidecar ownership boundary.";
    EXPECT_EQ(
        resident_logical_executable.find(
            "selectMTPTerminalHiddenRowsFromDeviceAcceptedState"),
        std::string::npos)
        << "A read-only sidecar must not reconstruct durable terminal hidden from transient verifier geometry.";
    EXPECT_EQ(resident_logical_executable.find("last_forward_seq_len"),
              std::string::npos)
        << "Resident correction must not infer terminal-hidden provenance from the latest host-visible forward shape.";
    EXPECT_EQ(resident_logical_executable.find("last_forward_batch_size"),
              std::string::npos)
        << "Resident correction must not infer terminal-hidden provenance from the latest host-visible forward shape.";
    expectNeedleBefore(
        resident_logical_executable,
        "logical_state_read.complete",
        "clearDeviceResidentLogicalSequenceStateMailbox",
        "Resident correction shifted commits must publish reader completion before consuming the mailbox.");
    EXPECT_NE(resident_logical_body.find(
                  "device_resident_logical_state_mailbox_consumptions"),
              std::string::npos)
        << "Resident correction mailbox consumption must remain visible in perfstats.";

    /*
     * The mandatory LocalTP publication route has two shifted-cache entry
     * points: an initial row when the chained sidecar could not retain row zero,
     * and a bounded suffix for the remaining accepted verifier rows. Both must
     * consume the same pre-verifier base-position snapshot on device. Keeping
     * these checks beside the shifted-cache mailbox contract makes it difficult
     * to accidentally split one transaction back across host and device owners.
     */
    for (const auto *body : {&initial_device_outcome_body,
                             &device_outcome_body})
    {
        EXPECT_NE(body->find("mtp_publication_base_cache_snapshot_ready_"),
                  std::string::npos)
            << "Device-outcome shifted commits require the resident pre-verifier base snapshot.";
        EXPECT_NE(body->find("metadata.base_cached_tokens"), std::string::npos)
            << "Device-outcome shifted commits must derive absolute positions from the resident base row.";
        EXPECT_NE(body->find("/*expected_cached_tokens=*/-1"),
                  std::string::npos)
            << "Device-outcome shifted commits must select the canonical device cache-count mailbox.";
        EXPECT_EQ(body->find("position_offset_override"), std::string::npos)
            << "The active device-outcome route must not accept or inspect a host position scalar.";
        EXPECT_EQ(body->find("already_appended_shifted_kv_tokens"),
                  std::string::npos)
            << "The active device-outcome route must not accept a host shadow of shifted-cache residency.";
    }
    EXPECT_NE(initial_device_outcome_body.find(
                  "/*device_position_offset=*/0"),
              std::string::npos)
        << "The initial row must use the resident verifier base without a host-computed offset.";
    EXPECT_NE(device_outcome_body.find(
                  "/*device_position_offset=*/already_appended_tokens"),
              std::string::npos)
        << "The suffix offset must be composed by the fused GPU preparation primitive.";
    EXPECT_EQ(initial_device_outcome_executable.find("checkpoint.cached_tokens"),
              std::string::npos)
        << "The checkpoint supplies terminal hidden state, not the authoritative GPU position.";
    EXPECT_EQ(device_outcome_executable.find("state_.positions"), std::string::npos)
        << "The suffix must not derive positions from a host-owned sequence mirror.";
    const auto initial_interface = sliceBetween(
        runner_interface,
        "virtual bool commitMTPInitialShiftedRowFromDeviceOutcome(",
        "virtual bool commitMTPShiftedRowFromDeviceTargetSample(");
    const auto suffix_interface = sliceBetween(
        runner_interface,
        "virtual bool commitMTPShiftedRowsFromDeviceOutcome(",
        "virtual const float *mtpLogits() const");
    for (const auto *interface_body : {&initial_interface, &suffix_interface})
    {
        const auto executable_interface =
            stripCommentsAndStringLiterals(*interface_body);
        EXPECT_EQ(executable_interface.find("position_offset_override"),
                  std::string::npos)
            << "Host position overrides are not part of the device-outcome API contract.";
        EXPECT_EQ(executable_interface.find("already_appended_shifted_kv_tokens"),
                  std::string::npos)
            << "Host shifted-cache count shadows are not part of the device-outcome API contract.";
    }
    EXPECT_NE(partial_body.find("waitForPendingShiftedMTPKVReady"), std::string::npos);
}

/**
 * @brief Device-outcome catch-up retires scratch, never consults prefill rows.
 *
 * A warm prefix restore need not admit any ordinary prefill lengths. Verifier
 * acceptance owns the final row independently; keep the API and both catch-up
 * implementations free of the redundant prefill refresh that broke this path.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, MTPOutcomeCatchupHasOneFinalTerminalProducer)
{
    const auto source = readFile(repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto initial = sliceBetween(source,
        "bool DeviceGraphOrchestrator::commitMTPInitialShiftedRowFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceTargetSample(");
    const auto suffix = sliceBetween(source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromPartialForward(");
    for (const auto *body : {&initial, &suffix})
    {
        const auto executable = stripCommentsAndStringLiterals(*body);
        EXPECT_EQ(executable.find("refreshMTPTerminalHiddenState"), std::string::npos);
        EXPECT_EQ(executable.find("request_sequence_lengths"), std::string::npos);
        expectNeedleBefore(executable,
            "executeMTPDepth0Batched(",
            "state_.mtp_terminal_hidden_publication.invalidate()",
            "Scratch must remain leased until the sidecar read has been submitted.");
    }
    EXPECT_EQ(stripCommentsAndStringLiterals(initial).find("main_forward_token_count"),
              std::string::npos);
    const auto accepted = sliceBetween(source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromCurrentTerminalHidden(");
    EXPECT_NE(accepted.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState("),
              std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPTerminalHiddenMailboxUsesExplicitDeviceOwnership)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto engine_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto engine_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/engine/ForwardExecutionEngine.h");
    const auto graph_builder_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/IGraphBuilder.h");
    const auto qwen_graph_source =
        readFile(repoRoot() / "src/v2/models/qwen/QwenGraphBase.cpp");

    const auto archive_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(",
        "const float *DeviceGraphOrchestrator::logits() const");
    const auto main_forward_body = sliceBetween(
        source,
        "const float *DeviceGraphOrchestrator::forward(",
        "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(");
    const auto initialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::initializeMTPPrefillTerminalArchiveReadyEvent()",
        "bool DeviceGraphOrchestrator::beginMTPTerminalHiddenMailboxWrite(");
    const auto mailbox_begin_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::beginMTPTerminalHiddenMailboxWrite(",
        "bool DeviceGraphOrchestrator::publishMTPTerminalHiddenMailboxReady(");
    const auto mailbox_publish_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishMTPTerminalHiddenMailboxReady(",
        "bool DeviceGraphOrchestrator::waitForPendingMTPPrefillTerminalArchiveReady(");
    const auto consuming_wait_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingMTPPrefillTerminalArchiveReady(",
        "bool DeviceGraphOrchestrator::\n        waitForPendingMTPPrefillTerminalArchiveReadyForObservation(");
    const auto observation_wait_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::\n        waitForPendingMTPPrefillTerminalArchiveReadyForObservation(",
        "void DeviceGraphOrchestrator::clearPendingMTPPrefillTerminalArchiveReady()");
    const auto mutation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLiveGraphProducersBeforePrefixMutation(",
        "bool DeviceGraphOrchestrator::waitForPendingLiveGraphProducersForObservation(");
    const auto graph_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLiveGraphProducersForObservation(",
        "void DeviceGraphOrchestrator::clearMTPVerifierTransactionStateForBoundary(");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
        "const float *DeviceGraphOrchestrator::getAllPositionLogits() const");
    const auto refresh_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::refreshMTPTerminalHiddenState(",
        "bool DeviceGraphOrchestrator::ensureMTPCheckpointTerminalHidden()");
    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto row_selectors_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRows(",
        "void DeviceGraphOrchestrator::noteMainForwardHiddenProducedForMTP(");
    const auto single_row_selector_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRow(",
        "bool DeviceGraphOrchestrator::executeMTPDepth0(");
    const auto checkpoint_import_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::restoreLiveCheckpointTerminalHidden(",
        "bool DeviceGraphOrchestrator::importMTPCheckpointTerminalHidden(");
    const auto checkpoint_import_entry_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::importMTPCheckpointTerminalHidden(",
        "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRow(");
    const auto device_outcome_suffix_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromPartialForward(");
    const auto partial_forward_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromPartialForward(",
        "const float *DeviceGraphOrchestrator::mtpLogits() const");
    const auto shifted_event_initialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::initializeShiftedMTPKVReadyEvent()",
        "bool DeviceGraphOrchestrator::recordShiftedMTPKVReady(");
    const auto shifted_event_record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordShiftedMTPKVReady(",
        "bool DeviceGraphOrchestrator::waitForPendingShiftedMTPKVReady(");
    const auto integrated_shifted_prefill_body = sliceBetween(
        qwen_graph_source,
        "std::string ParticipantGraphCore::maybeAddShiftedMTPPrefillTransaction(",
        "ComputeGraph ParticipantGraphCore::buildFullForwardGraph(");

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_engine_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(engine_source));
    const auto compact_engine_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(engine_header));
    const auto compact_graph_builder_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_builder_header));
    const auto compact_archive =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(archive_body));
    const auto compact_main_forward =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(main_forward_body));
    const auto compact_initialization =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(initialization_body));
    const auto compact_mailbox_begin =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mailbox_begin_body));
    const auto compact_mailbox_publish =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mailbox_publish_body));
    const auto compact_consuming_wait =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(consuming_wait_body));
    const auto compact_observation_wait =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(observation_wait_body));
    const auto compact_mutation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mutation_body));
    const auto compact_graph_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_observation_body));
    const auto compact_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_refresh =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(refresh_body));
    const auto compact_sidecar =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sidecar_body));
    const auto compact_row_selectors =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(row_selectors_body));
    const auto compact_single_row_selector =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(single_row_selector_body));
    const auto compact_checkpoint_import =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(checkpoint_import_body));
    const auto compact_checkpoint_import_entry =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            checkpoint_import_entry_body));
    const auto compact_device_outcome_suffix =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(device_outcome_suffix_body));
    const auto compact_partial_forward =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(partial_forward_body));
    const auto compact_shifted_event_initialization =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            shifted_event_initialization_body));
    const auto compact_shifted_event_record =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            shifted_event_record_body));
    const auto compact_integrated_shifted_prefill =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            integrated_shifted_prefill_body));

    EXPECT_NE(
        compact_header.find(
            "PendingMTPPrefillTerminalArchiveReadyState"
            "mtp_prefill_terminal_archive_ready_;"),
        std::string::npos)
        << "The asynchronous terminal-row copy needs an owned event handoff.";
    EXPECT_EQ(
        compact_engine_header.find("LastForwardExecution"),
        std::string::npos)
        << "Engine-global producer streams can outlive graph-cache ownership and are forbidden.";
    EXPECT_NE(
        compact_graph_builder_header.find(
            "structForwardExecutionProvenance"),
        std::string::npos)
        << "Each forward result must carry its own typed execution provenance.";
    EXPECT_NE(
        compact_graph_builder_header.find(
            "ForwardExecutionProvenanceexecution;"),
        std::string::npos)
        << "The producer stream belongs to the concrete ForwardOutput, not only engine-global state.";
    EXPECT_EQ(
        compact_engine_source.find("recordLastForwardExecution("),
        std::string::npos)
        << "Long-lived producer ordering belongs to a durable event, not a retained raw stream.";
    EXPECT_NE(
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source)).find(
            "publishForwardGraphOutputReady(output)"),
        std::string::npos)
        << "Every successful forward must publish its invocation-scoped stream before it can be invalidated.";
    EXPECT_NE(compact_archive.find("if(!state_.device_id.is_cpu())"),
              std::string::npos)
        << "The host-owned helper must structurally reject GPU shifted prefill.";
    EXPECT_EQ(compact_archive.find("producer.stream"), std::string::npos)
        << "The CPU helper must not retain obsolete GPU producer provenance.";
    EXPECT_EQ(
        compact_archive.find("lastMainForwardHiddenProducerStream("),
        std::string::npos)
        << "Immediate shifted-prefill handoff must not rediscover its producer through mutable engine-global state.";
    EXPECT_NE(
        compact_main_forward.find(
            "bindShiftedMTPPrefillTransaction(input,batch_size)"),
        std::string::npos)
        << "Main GPU prefill must install its shifted transaction before graph construction.";
    EXPECT_NE(
        compact_integrated_shifted_prefill.find(
            "graph.addDependency(prepare_node,dependency_node)"),
        std::string::npos)
        << "Shifted preparation and terminal archival must be downstream of the exact main-forward producer node.";
    EXPECT_NE(
        compact_integrated_shifted_prefill.find(
            "graph.merge(std::move(mtp_kv_graph),prepare_node)"),
        std::string::npos)
        << "The KV-only MTP graph must remain in the same captured dependency chain.";
    EXPECT_EQ(
        compact_integrated_shifted_prefill.find("synchronizeStream("),
        std::string::npos)
        << "The integrated graph dependency must not become a host wait.";
    EXPECT_EQ(
        compact_archive.find("synchronizeOwnedGPUHelperStream("),
        std::string::npos)
        << "Terminal-row archival must not turn its stream dependency into a host wait.";

    EXPECT_NE(compact_initialization.find("backend->createEvent("), std::string::npos)
        << "The reusable event must be allocated during runner initialization.";
    EXPECT_NE(
        compact_mailbox_begin.find(
            "waitForPendingMTPPrefillTerminalArchiveReady("
            "writer_stream,"),
        std::string::npos)
        << "A writer must adopt any older terminal-hidden publication before replacing it.";
    EXPECT_NE(
        compact_mailbox_begin.find(
            "waitForPendingShiftedMTPKVReady("
            "writer_stream,"),
        std::string::npos)
        << "A writer must wait until the prior KV-only sidecar stops reading the mailbox.";
    EXPECT_EQ(compact_mailbox_publish.find("backend->createEvent("), std::string::npos)
        << "Hidden-row publication is a hot path and must not allocate events.";
    EXPECT_NE(compact_mailbox_publish.find("backend->recordEvent("), std::string::npos);
    EXPECT_NE(compact_consuming_wait.find("backend->streamWaitEvent("), std::string::npos);
    EXPECT_NE(compact_consuming_wait.find("ready.valid=false;"), std::string::npos)
        << "A forward or mutation consumer adopts terminal-buffer ownership.";
    EXPECT_NE(compact_observation_wait.find("backend->streamWaitEvent("), std::string::npos);
    EXPECT_EQ(compact_observation_wait.find("ready.valid=false;"), std::string::npos)
        << "Prefix harvest observes the terminal row without stealing the next forward's handoff.";

    EXPECT_NE(
        compact_prepare.find(
            "waitForPendingMTPPrefillTerminalArchiveReadyForObservation("
            "execution_stream,"),
        std::string::npos)
        << "The next graph protects the archive source without stealing the sidecar payload handoff.";
    EXPECT_NE(
        compact_sidecar.find(
            "waitForPendingMTPPrefillTerminalArchiveReady("
            "sidecar_dynamic_stream,"),
        std::string::npos)
        << "The sidecar must consume terminal-hidden readiness before reading the selected row.";
    EXPECT_NE(
        compact_refresh.find(
            "waitForForwardGraphOutputReady("
            "producer_stream,DeviceTimelineRole::MTPSidecarGraph,"
            "ForwardGraphOutputKind::Any,"),
        std::string::npos)
        << "Terminal refresh must wait on the exact latest main-model graph. "
           "Prefill and grouped verification can both own its hidden rows.";
    EXPECT_EQ(
        compact_refresh.find("synchronizeOwnedGPUHelperStream("),
        std::string::npos)
        << "Terminal refresh must remain device ordered instead of synchronizing the host.";
    EXPECT_GE(
        countOccurrences(
            compact_row_selectors,
            "beginMTPTerminalHiddenMailboxWrite("),
        3u)
        << "Every multi-row and device-metadata selector must acquire the mailbox itself.";
    EXPECT_GE(
        countOccurrences(
            compact_row_selectors,
            "publishMTPTerminalHiddenMailboxReady("),
        3u)
        << "Every multi-row and device-metadata selector must publish its own completion.";
    EXPECT_NE(
        compact_single_row_selector.find(
            "beginMTPTerminalHiddenMailboxWrite("),
        std::string::npos);
    EXPECT_NE(
        compact_single_row_selector.find(
            "publishMTPTerminalHiddenMailboxReady("),
        std::string::npos);
    EXPECT_NE(
        compact_checkpoint_import.find(
            "beginMTPTerminalHiddenMailboxWrite("),
        std::string::npos)
        << "Checkpoint D2D import is a mailbox writer and must acquire ownership.";
    EXPECT_NE(
        compact_checkpoint_import.find(
            "publishMTPTerminalHiddenMailboxReady("),
        std::string::npos)
        << "Checkpoint D2D import must publish completion for the sidecar.";
    EXPECT_NE(
        compact_checkpoint_import_entry.find(
            "restoreLiveCheckpointTerminalHidden("),
        std::string::npos)
        << "The public import entry point must use the domain-checked restore primitive.";
    EXPECT_NE(
        compact_device_outcome_suffix.find(
            "main_forward_token_count,outcome.stream)"),
        std::string::npos)
        << "Device-outcome suffix selection must execute on its verifier producer stream.";
    EXPECT_NE(
        compact_partial_forward.find(
            "waitForForwardGraphOutputReady("
            "hidden_producer_stream,"
            "DeviceTimelineRole::AcceptedStatePublication,"
            "ForwardGraphOutputKind::GroupedVerifier,"),
        std::string::npos)
        << "Grouped publication must consume the durable all-position verifier event.";
    EXPECT_NE(
        compact_partial_forward.find(
            "main_forward_token_count,hidden_producer_stream)"),
        std::string::npos);
    EXPECT_NE(
        compact_shifted_event_initialization.find("backend->createEvent("),
        std::string::npos)
        << "Deferred KV-only sidecars need a preallocated completion event.";
    EXPECT_EQ(
        compact_shifted_event_record.find("backend->createEvent("),
        std::string::npos)
        << "Shifted-KV publication must never allocate in the hot path.";
    EXPECT_NE(
        compact_sidecar.find(
            "if(kv_cache_only&&defer_final_sync)"
            "{if(!recordShiftedMTPKVReady("),
        std::string::npos)
        << "Deferred first-use and captured KV-only sidecars must publish an event instead of synchronizing.";
    EXPECT_NE(
        compact_mutation.find(
            "waitForPendingMTPPrefillTerminalArchiveReady("
            "mutation_stream,"),
        std::string::npos)
        << "Prefix restore/truncate must order itself after the archived row.";
    EXPECT_NE(
        compact_graph_observation.find(
            "waitForPendingMTPPrefillTerminalArchiveReadyForObservation("
            "observation_stream,"),
        std::string::npos)
        << "Prefix harvest must see the archived row without synchronizing the host.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPTerminalHiddenRowSelectCachesRetainImmutableArenaOwner)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto executable_header = stripCommentsAndStringLiterals(header);
    const auto compact_header = removeAsciiWhitespace(executable_header);
    const auto executable_source = stripCommentsAndStringLiterals(source);
    const auto compact_source = removeAsciiWhitespace(executable_source);

    EXPECT_GE(countOccurrences(compact_header, "uint64_tworkspace_generation=0;"), 2u)
        << "Both single-row and multi-row MTP terminal-hidden helper caches must remember "
           "the allocator generation they last ran under.";
    EXPECT_GE(countOccurrences(executable_source, "workspace_generation_changed"), 2u)
        << "Legacy scalar/arbitrary-row helpers must still detect allocator-generation changes.";
    EXPECT_NE(executable_source.find("materializeMTPTerminalHiddenPublicationGraphs"),
              std::string::npos)
        << "GPU publication helpers must be materialized after graph-family workspace binding.";
    EXPECT_NE(compact_source.find("if(!selected_cache->valid||!selected_cache->graph||"),
              std::string::npos)
        << "Decode catchup must fail closed instead of rebuilding a stale publication graph.";
    EXPECT_NE(compact_source.find("if(!accepted_cache.valid||!accepted_cache.graph||"),
              std::string::npos)
        << "Accepted-state publication must fail closed instead of rebuilding a stale graph.";
    EXPECT_NE(compact_source.find("if(!request_cache.valid||!request_cache.graph||"),
              std::string::npos)
        << "Request-terminal publication must fail closed instead of rebuilding a stale graph.";

    const auto reset_body = sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override");
    const auto reset_executable =
        stripCommentsAndStringLiterals(reset_body);
    const auto compact_reset = removeAsciiWhitespace(reset_executable);
    EXPECT_NE(reset_executable.find("mtp_terminal_hidden_row_select_cache_.resetSessionState()"),
              std::string::npos);
    EXPECT_NE(reset_executable.find("mtp_terminal_hidden_rows_select_cache_.resetSessionState()"),
              std::string::npos);
    EXPECT_NE(reset_executable.find("mtp_terminal_hidden_contiguous_rows_select_caches_"),
              std::string::npos);
    EXPECT_NE(compact_reset.find("mtp_terminal_hidden_device_accepted_rows_select_caches_"),
              std::string::npos)
        << "Content-only request reset must preserve every exact-count GPU publication graph.";
    EXPECT_NE(
        compact_reset.find(
            "for(auto&cache:mtp_terminal_hidden_request_rows_select_caches_)"
            "{if(cache)cache->resetSessionState();}"),
        std::string::npos)
        << "Content-only request reset must preserve every request-count publication graph.";
    EXPECT_EQ(reset_executable.find("mtp_terminal_hidden_row_select_cache_.invalidate()"),
              std::string::npos);
    EXPECT_EQ(reset_executable.find("mtp_terminal_hidden_rows_select_cache_.invalidate()"),
              std::string::npos)
        << "Request reset must not destroy graph objects whose binding identities remain stable.";

    const auto buffer_validation = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::ensureMTPTerminalHiddenBuffer(",
        "bool DeviceGraphOrchestrator::executeMTPHiddenRowSelect(");
    const auto compact_buffer_validation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(buffer_validation));
    EXPECT_NE(compact_buffer_validation.find(
                  "arena_->isRegistered(BufferId::PREFIX_TERMINAL_HIDDEN)"),
              std::string::npos)
        << "Runtime validation must prove the mailbox remains arena-owned.";
    EXPECT_NE(compact_buffer_validation.find(
                  "arena_->getSharedTensor(BufferId::PREFIX_TERMINAL_HIDDEN)"),
              std::string::npos)
        << "Runtime validation must compare against the exact immutable owner.";
    EXPECT_NE(compact_buffer_validation.find(
                  "state_.prefix_terminal_hidden!=arena_owner"),
              std::string::npos)
        << "A changed mailbox binding must fail closed.";
    EXPECT_EQ(compact_buffer_validation.find("createFP32("),
              std::string::npos);
    EXPECT_EQ(compact_buffer_validation.find("registerBuffer("),
              std::string::npos);
    EXPECT_EQ(compact_buffer_validation.find("registerExternalBuffer("),
              std::string::npos);
    EXPECT_EQ(compact_buffer_validation.find("rebind"),
              std::string::npos);
    EXPECT_EQ(compact_buffer_validation.find(".invalidate()"),
              std::string::npos)
        << "A runtime mailbox check cannot mutate graph-cache identity.";

}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPTerminalHiddenGpuPublicationHasTypedHostFreeCaches)
{
    const auto root = repoRoot();
    const auto source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto stage = readFile(
        root / "src/v2/execution/compute_stages/stages/HiddenStateRowsSelectStage.cpp");

    const auto materialize = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::materializeMTPTerminalHiddenRowsSelectGraph(",
            "bool DeviceGraphOrchestrator::materializeMTPTerminalHiddenPublicationGraphs(")));
    EXPECT_NE(materialize.find("DeviceRowIndexSource::FixedContiguousRange"),
              std::string::npos);
    EXPECT_NE(materialize.find("DeviceRowIndexSource::ExternalDeviceIndices"),
              std::string::npos);
    EXPECT_NE(materialize.find("DeviceRowIndexSource::RequestTerminalLengths"),
              std::string::npos);
    EXPECT_NE(materialize.find("DeviceRowIndexSource::ShiftedPrefillKVProgress"),
              std::string::npos)
        << "Shifted-prefill publication must derive its row range from canonical device KV progress.";
    EXPECT_NE(
        materialize.find(
            "deviceSequenceCachedTokenCountPtr(request_index)"),
        std::string::npos)
        << "Graph setup must bind the cache-owned device progress counters; a host cursor must not become graph state.";
    EXPECT_NE(
        materialize.find(
            "RequestRowStrideSource::ExternalDeviceScalar"),
        std::string::npos)
        << "Request-terminal graphs must read their current padded stride from device geometry.";
    EXPECT_NE(
        materialize.find(
            "params.request_row_stride_device=request_row_stride_device"),
        std::string::npos)
        << "Graph construction must bind the exact device-owned stride scalar.";
    EXPECT_EQ(
        materialize.find(
            "seq_capacity=request_input_row_capacity_"),
        std::string::npos)
        << "Request-input staging capacity must not define captured activation geometry.";
    EXPECT_NE(
        materialize.find(
            "constintseq_capacity=static_cast<int>(hidden_rows)"),
        std::string::npos)
        << "Each selector graph must be total over its stable hidden-state activation capacity.";
    EXPECT_EQ(materialize.find("DeviceRowIndexSource::StageOwnedIndices"),
              std::string::npos)
        << "Production GPU terminal-hidden publication graphs must never own a host row plan.";
    EXPECT_EQ(materialize.find("setSelectedRowsForReplay("), std::string::npos);

    const auto accepted = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromDeviceAcceptedState(",
            "void DeviceGraphOrchestrator::noteMainForwardHiddenProducedForMTP(")));
    EXPECT_NE(accepted.find("mtp_terminal_hidden_device_accepted_rows_select_caches_"),
              std::string::npos)
        << "Device-accepted rows need an exact-count cache family that cannot alias host-described catchup rows.";
    EXPECT_EQ(accepted.find("mtp_terminal_hidden_rows_select_cache_"),
              std::string::npos)
        << "The former shared cache allowed alternating producers to destroy pinned state in decode.";
    EXPECT_NE(accepted.find("static_cast<size_t>(row_count-1)"),
              std::string::npos)
        << "Accepted publication must select the graph whose captured geometry equals the live request count.";
    EXPECT_NE(accepted.find("ensureMTPTerminalHiddenBuffer(row_count)"),
              std::string::npos)
        << "Accepted publication must not size execution from inactive maximum-capacity rows.";
    EXPECT_NE(accepted.find("accepted_cache.selected_row_count!=row_count"),
              std::string::npos)
        << "Exact-count graph identity must be validated before publication.";
    EXPECT_EQ(accepted.find("publication_row_capacity,seq_len,stream"),
              std::string::npos)
        << "A smaller live batch must never replay the maximum-capacity selector.";

    const auto stage_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            stage,
            "bool HiddenStateRowsSelectStage::executeGPU(",
            "void HiddenStateRowsSelectStage::releaseGpuParamState(")));
    EXPECT_NE(stage_execute.find("launchFixedRowsSelectFP32("),
              std::string::npos);
    EXPECT_NE(
        stage_execute.find(
            "!request_terminal_rows&&!fixed_contiguous_rows&&!shifted_prefill_progress&&!shifted_prefill_transaction&&!uploadGpuSelectedRows()"),
        std::string::npos)
        << "Every device-owned row source must bypass pinned host metadata upload.";
    EXPECT_NE(stage_execute.find("launchDeviceKVProgressRowsSelectFP32("),
              std::string::npos)
        << "Shifted-prefill progress must be resolved by the captured backend kernel.";

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    EXPECT_NE(compact_header.find(
                  "mtp_terminal_hidden_contiguous_rows_select_caches_"),
              std::string::npos);
    EXPECT_NE(compact_header.find(
                  "mtp_terminal_hidden_device_accepted_rows_select_caches_"),
              std::string::npos);
    EXPECT_NE(compact_header.find(
                  "mtp_terminal_hidden_request_rows_select_caches_"),
              std::string::npos);
    EXPECT_NE(compact_header.find(
                  "mtp_shifted_prefill_hidden_rows_select_caches_"),
              std::string::npos)
        << "Shifted-prefill publication needs one stable graph owner for each request/row geometry.";

    const auto shifted_prefill_materialization = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "const size_t expected_shifted_prefill_graphs =",
            "return true;\n    }\n\n    bool DeviceGraphOrchestrator::executeMTPHiddenRowsSelect(")));
    EXPECT_NE(
        shifted_prefill_materialization.find(
            "for(intrequest_index=0;request_index<stochastic_batch_output_request_capacity_;++request_index)"),
        std::string::npos)
        << "Graph setup must cover every configured request index.";
    EXPECT_NE(
        shifted_prefill_materialization.find(
            "for(introw_count=1;row_count<=mtp_sidecar_condition_token_slot_width_;++row_count)"),
        std::string::npos)
        << "Graph setup must cover every legal grouped publication width.";

    const auto shifted_prefill_replay = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromShiftedPrefillProgress(",
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromDeviceAcceptedState(")));
    const size_t wait_position = shifted_prefill_replay.find(
        "waitForPendingShiftedMTPKVReady(");
    const size_t execute_position = shifted_prefill_replay.find(
        "executeMTPTerminalHiddenRowsCaptured(");
    const size_t publish_position = shifted_prefill_replay.find(
        "publishMTPTerminalHiddenMailboxReady(");
    ASSERT_NE(wait_position, std::string::npos);
    ASSERT_NE(execute_position, std::string::npos);
    ASSERT_NE(publish_position, std::string::npos);
    EXPECT_LT(wait_position, execute_position)
        << "The selector must consume the exact shifted-KV producer event before graph replay.";
    EXPECT_LT(execute_position, publish_position)
        << "The selector graph must complete on its stream before publishing the mailbox handoff.";
    EXPECT_EQ(
        shifted_prefill_replay.find(
            "materializeMTPTerminalHiddenRowsSelectGraph("),
        std::string::npos)
        << "Execution must never manufacture a replacement graph for live KV progress.";

    const auto shifted_prefill_population = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(",
            "const float *DeviceGraphOrchestrator::logits() const")));
    const auto shifted_prefill_binding = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::bindShiftedMTPPrefillTransaction(",
            "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(")));
    EXPECT_NE(
        shifted_prefill_binding.find(
            "MTPShiftedPrefillHiddenPublicationPolicy::GraphIntegratedKVTransaction"),
        std::string::npos)
        << "GPU shifted prefill must require the declarative graph-integrated transaction policy.";
    EXPECT_NE(
        shifted_prefill_binding.find(
            "deviceSequenceCachedTokenCountPtr(request)"),
        std::string::npos)
        << "The captured transaction must derive progress from canonical device KV counters.";
    EXPECT_NE(
        shifted_prefill_binding.find(
            "input.shifted_mtp_prefill=std::move(binding)"),
        std::string::npos)
        << "GPU shifted prefill must publish one typed binding into main graph construction.";
    EXPECT_NE(
        shifted_prefill_population.find("if(!state_.device_id.is_cpu())"),
        std::string::npos)
        << "The remaining host-owned shifted-prefill helper must reject GPU execution.";
    EXPECT_EQ(shifted_prefill_population.find(".is_gpu()"), std::string::npos);
    EXPECT_EQ(shifted_prefill_population.find("tokens_device"), std::string::npos);
    EXPECT_EQ(
        source.find("populateMTPShiftedCacheFromPrefill"),
        std::string::npos)
        << "The retired mixed CPU/GPU sidecar entrypoint must not return.";
    EXPECT_EQ(
        shifted_prefill_population.find(
            "selectMTPTerminalHiddenRowsFromShiftedPrefillProgress("),
        std::string::npos)
        << "CPU publication must not retain a dead GPU progress-selection arm.";

    const auto manifest = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::buildMTPWorkspaceFamilyManifest(",
            "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(")));
    EXPECT_EQ(manifest.find("DeviceRowIndexSource::StageOwnedIndices"),
              std::string::npos)
        << "GPU workspace manifests must not keep retired host-owned terminal-row plans alive.";

    const auto fixed_rows_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::executeMTPHiddenRowsSelect(\n"
            "        TensorBase *input,\n"
            "        BufferId input_buffer_id,\n"
            "        TensorBase *output,\n"
            "        BufferId output_buffer_id,\n"
            "        MTPTerminalHiddenRowsSelectGraphCache &cache,\n"
            "        const char *node_name,\n"
            "        int row_start,",
            "bool DeviceGraphOrchestrator::executeMTPHiddenRowsSelect(\n"
            "        TensorBase *input,\n"
            "        BufferId input_buffer_id,\n"
            "        TensorBase *output,\n"
            "        BufferId output_buffer_id,\n"
            "        MTPTerminalHiddenRowsSelectGraphCache &cache,\n"
            "        const char *node_name,\n"
            "        const std::vector<int> &selected_rows,")));
    EXPECT_NE(fixed_rows_execute.find("if(!prepared)"), std::string::npos)
        << "Runtime publication must validate the prebuilt graph binding.";
    EXPECT_EQ(
        fixed_rows_execute.find(
            "materializeMTPTerminalHiddenRowsSelectGraph("),
        std::string::npos)
        << "Runtime publication must never construct a replacement graph.";

    const auto scalar_selector = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRow(",
            "bool DeviceGraphOrchestrator::executeMTPDepth0(")));
    EXPECT_NE(
        scalar_selector.find(
            "if(state_.device_id.is_gpu())"
            "{returnselectMTPTerminalHiddenRows(row_idx,1,seq_len,stream);}"),
        std::string::npos)
        << "Every one-row GPU publication must use the host-free fixed-range graph.";

    const auto scalar_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::executeMTPHiddenRowSelect(",
            "bool DeviceGraphOrchestrator::executeMTPTerminalHiddenRowSelect(")));
    EXPECT_NE(
        scalar_execute.find(
            "if(state_.device_id.is_gpu()){LOG_ERROR();returnfalse;}"),
        std::string::npos)
        << "The host-authored scalar replay implementation must be CPU-only.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPVerifierGDNStateSnapshotsUseDecodeEquivalentRows)
{
    const auto root = repoRoot();
    const auto cuda_source =
        readFile(root / "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu");
    const auto rocm_source =
        readFile(root / "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip");

    /*
     * All-position MTP state publication restores a captured GDN state row and
     * continues normal decode from it.  The current verifier path is deliberately
     * grouped, not a hidden host loop over one-row launches: it advances rows in
     * serial recurrence order inside one graph-capturable kernel route and
     * publishes post-row state snapshots from device memory.
     */
    const auto cuda_route = stripCommentsAndStringLiterals(sliceBetween(
        cuda_source,
        "bool cudaGDN_chunk_forward_kernel_route(",
        "bool cudaGDN_chunk_forward("));
    const auto cuda_batched_route = stripCommentsAndStringLiterals(sliceBetween(
        cuda_source,
        "static bool cuda_gdn_chunk_forward_batched_route(",
        "bool cudaGDN_chunk_forward_kernel_route("));
    EXPECT_NE(cuda_route.find("state_snapshots"), std::string::npos)
        << "CUDA grouped verifier GDN must publish post-row state snapshots.";
    EXPECT_NE(cuda_route.find("snapshot_stride_floats"), std::string::npos);
    EXPECT_NE(cuda_route.find("device_effective_seq_len"), std::string::npos)
        << "CUDA grouped verifier GDN must support padded verifier graphs.";
    EXPECT_NE(cuda_batched_route.find("!stream"), std::string::npos)
        << "CUDA grouped verifier GDN must reject the device-default stream.";
    EXPECT_TRUE(
        cuda_batched_route.find("static_cast<cudaStream_t>(stream)") != std::string::npos ||
        cuda_batched_route.find("(cudaStream_t)stream") != std::string::npos)
        << "CUDA grouped verifier GDN must launch on the explicit capture stream.";
    EXPECT_EQ(cuda_route.find("cudaDeviceSynchronize"), std::string::npos)
        << "CUDA grouped verifier GDN must stay graph-capturable.";

    // The typed production bridge owns stream/layout admission. Its grouped
    // route must preserve complete snapshot publication for every verifier M,
    // rather than entering the long-prefill preprocessing arithmetic schedule.
    const auto cuda_batched_compact = removeAsciiWhitespace(cuda_batched_route);
    EXPECT_NE(cuda_batched_compact.find(
                  "state_snapshots!=nullptr&&"
                  "snapshot_stride_floats>=required_snapshot_stride&&"
                  "max_snapshot_rows>=seq_len"),
              std::string::npos);
    EXPECT_NE(cuda_batched_compact.find(
                  "constboolscalar_recurrence=request_seq_len<=8||complete_verifier_capture;"),
              std::string::npos);
    expectNeedleBefore(cuda_batched_compact, "if(scalar_recurrence){", "returnlaunch_cuda_gdn_recurrent_step(",
                       "The scalar recurrence must be the one that this condition selects.");
    EXPECT_NE(cuda_batched_compact.find(
                  "device_effective_seq_len,0,state_snapshots,"
                  "snapshot_stride_floats,max_snapshot_rows,"
                  "static_cast<cudaStream_t>(stream),state_layout)"),
              std::string::npos)
        << "Grouped verifier launch must retain device row lengths, the complete "
           "snapshot envelope, exact stream and immutable recurrence layout.";
    expectNeedleBefore(cuda_batched_compact,
                       "returnlaunch_cuda_gdn_recurrent_step(",
                       "cuda_gdn_prefill_preprocess_kernel<<<",
                       "Complete verifier snapshots must select the scalar-order grouped "
                       "kernel before long-prefill preprocessing.");
    EXPECT_EQ(cuda_batched_compact.find("for("), std::string::npos)
        << "Grouped verifier submission must not become a host serial-row replay.";
    EXPECT_EQ(cuda_batched_compact.find("while("), std::string::npos);
    EXPECT_EQ(cuda_batched_route.find("cudaDeviceSynchronize"), std::string::npos);
    EXPECT_EQ(cuda_batched_route.find("cudaStreamSynchronize"), std::string::npos);

    const auto typed_begin = cuda_source.find("bool launchCUDAPlanarRecurrence(");
    ASSERT_NE(typed_begin, std::string::npos);
    const auto cuda_planar = removeAsciiWhitespace(stripCommentsAndStringLiterals(
        cuda_source.substr(typed_begin)));
    EXPECT_NE(cuda_planar.find(
                  "if(reinterpret_cast<std::uintptr_t>(stream)<=2||"
                  "!validPlanarRecurrenceStorage(p)||"
                  "!validCUDAPlanarPreprocessStorage(p))returnfalse;"),
              std::string::npos)
        << "The typed CUDA bridge must reject null, legacy and per-thread default "
           "streams and invalid immutable input/layout/storage before enqueue.";
    EXPECT_NE(cuda_planar.find("returncuda_gdn_chunk_forward_batched_route("),
              std::string::npos);
    EXPECT_NE(cuda_planar.find(
                  "p.snapshots,p.snapshot_stride_floats,p.max_snapshot_rows,"
                  "p.rows.lengthOwner(),stream,p.recurrence_layout)"),
              std::string::npos)
        << "The actual typed production route must forward the source-owned live "
           "rows and snapshot/layout authority without a host shadow.";
    EXPECT_EQ(cuda_planar.find("cudaDeviceSynchronize"), std::string::npos);
    EXPECT_EQ(cuda_planar.find("cudaStreamSynchronize"), std::string::npos);

    const auto cuda_body = stripCommentsAndStringLiterals(sliceBetween(
        cuda_source,
        "bool cudaGDN_chunk_forward(",
        "bool cudaGDN_chunk_forward_effective("));
    EXPECT_NE(cuda_body.find("cudaGDN_chunk_forward_kernel_route("), std::string::npos);
    EXPECT_NE(cuda_body.find("state_snapshots"), std::string::npos);
    EXPECT_NE(cuda_body.find("nullptr"), std::string::npos)
        << "Non-padded CUDA verifier chunks should use the same grouped route "
           "without an effective-length guard.";
    const auto cuda_effective_body = stripCommentsAndStringLiterals(sliceBetween(
        cuda_source,
        "bool cudaGDN_chunk_forward_effective(",
        "bool cudaGDN_short_conv1d("));
    EXPECT_NE(cuda_effective_body.find("cudaGDN_chunk_forward_kernel_route("), std::string::npos);
    EXPECT_NE(cuda_effective_body.find("device_effective_seq_len"), std::string::npos)
        << "CUDA padded verifier snapshots must be guarded by the device effective length.";

    const auto rocm_route = stripCommentsAndStringLiterals(sliceBetween(
        rocm_source,
        "bool rocmGDN_chunk_forward_kernel_route(",
        "bool rocmGDN_chunk_forward("));
    const auto rocm_batched_route = stripCommentsAndStringLiterals(sliceBetween(
        rocm_source,
        "bool rocmGDN_chunk_forward_batched_kernel_route(",
        "bool rocmGDN_chunk_forward_kernel_route("));
    EXPECT_NE(rocm_route.find("state_snapshots"), std::string::npos)
        << "ROCm grouped verifier GDN must publish post-row state snapshots.";
    EXPECT_NE(rocm_route.find("snapshot_stride_floats"), std::string::npos);
    EXPECT_NE(rocm_route.find("device_effective_seq_len"), std::string::npos)
        << "ROCm grouped verifier GDN must support padded verifier graphs.";
    EXPECT_NE(rocm_batched_route.find("!stream"), std::string::npos)
        << "ROCm grouped verifier GDN must reject the device-default stream.";
    EXPECT_TRUE(
        rocm_batched_route.find("static_cast<hipStream_t>(stream)") != std::string::npos ||
        rocm_batched_route.find("(hipStream_t)stream") != std::string::npos)
        << "ROCm grouped verifier GDN must launch on the explicit capture stream.";
    EXPECT_EQ(rocm_route.find("hipDeviceSynchronize"), std::string::npos)
        << "ROCm grouped verifier GDN must stay graph-capturable.";

    const auto rocm_body = stripCommentsAndStringLiterals(sliceBetween(
        rocm_source,
        "bool rocmGDN_chunk_forward(",
        "bool rocmGDN_chunk_forward_effective("));
    EXPECT_NE(rocm_body.find("rocmGDN_chunk_forward_kernel_route("), std::string::npos);
    EXPECT_NE(rocm_body.find("state_snapshots"), std::string::npos);
    EXPECT_NE(rocm_body.find("nullptr"), std::string::npos)
        << "Non-padded ROCm verifier chunks should use the same grouped route "
           "without an effective-length guard.";
    const auto rocm_effective_body = stripCommentsAndStringLiterals(sliceBetween(
        rocm_source,
        "bool rocmGDN_chunk_forward_effective(",
        "bool rocmGDN_short_conv1d("));
    EXPECT_NE(rocm_effective_body.find("rocmGDN_chunk_forward_kernel_route("), std::string::npos);
    EXPECT_NE(rocm_effective_body.find("device_effective_seq_len"), std::string::npos)
        << "ROCm padded verifier snapshots must be guarded by the device effective length.";
}

/**
 * @brief Prevent scalar padded prefill from mutating only the request-state bank.
 *
 * The persistent device request-length allocation is shared metadata, not a
 * declaration that a one-request graph owns batched recurrent state.  Scalar
 * graph buckets must call the device-effective-length APIs, which advance the
 * primary short-conv and recurrence banks consumed by subsequent decode.
 * Genuine multi-request graphs use the request-batched APIs instead.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ScalarPaddedGDNUsesPrimaryDeviceStateWhileBatchesUseRequestBanks)
{
    const auto root = repoRoot();
    const auto conv_source = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(readFile(
            root / "src/v2/execution/compute_stages/stages/ShortConv1dStage.cpp")));
    const auto recurrence_source = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(readFile(
            root / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.cpp")));

    EXPECT_NE(
        conv_source.find(
            "if(request_batched){"),
        std::string::npos);
    EXPECT_NE(
        conv_source.find(
            "forwardBatchedRequestsWithDeviceSeqLens("),
        std::string::npos);
    EXPECT_NE(
        conv_source.find(
            "elseif(use_scalar_real_length_contract){"),
        std::string::npos);
    EXPECT_NE(
        conv_source.find(
            "forwardWithEffectiveSeqLen("),
        std::string::npos);
    EXPECT_EQ(
        conv_source.find(
            "request_batched||use_scalar_real_length_contract"),
        std::string::npos)
        << "Scalar graph buckets must not be folded into request-bank execution.";

    EXPECT_NE(
        recurrence_source.find(
            "if(request_batched){"),
        std::string::npos);
    EXPECT_NE(
        recurrence_source.find(
            "chunkForwardBatchedRequestsWithDeviceSeqLens("),
        std::string::npos);
    EXPECT_NE(
        recurrence_source.find(
            "elseif(use_scalar_real_length_contract){"),
        std::string::npos);
    EXPECT_NE(
        recurrence_source.find(
            "chunkForwardWithEffectiveSeqLen("),
        std::string::npos);
    EXPECT_EQ(
        recurrence_source.find(
            "request_batched||use_scalar_real_length_contract"),
        std::string::npos)
        << "Scalar graph buckets must commit the primary recurrence bank.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDANativeQuantisedDispatchSweepUsesExplicitStream)
{
    const auto source =
        readFile(repoRoot() / "tests/v2/performance/kernels/cuda/gemm/Perf__CUDABlockwiseTensorCoreGemmSweep.cpp");

    EXPECT_NE(source.find("cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)"), std::string::npos)
        << "The CUDA NativeQuantised dispatch trainer must create an explicit non-blocking stream.";
    EXPECT_NE(source.find("kernel->setGPUStream(static_cast<void *>(stream))"), std::string::npos)
        << "The CUDA NativeQuantised dispatch trainer must bind its GEMM kernel to the explicit stream.";
    EXPECT_NE(source.find("kernel->clearGPUStreamBinding()"), std::string::npos)
        << "The CUDA NativeQuantised dispatch trainer must unbind the stream before leaving the run.";
    EXPECT_NE(source.find("cudaEventRecord(start, stream)"), std::string::npos)
        << "Benchmark timing must record the start event on the same explicit stream as GEMV.";
    EXPECT_NE(source.find("cudaEventRecord(stop, stream)"), std::string::npos)
        << "Benchmark timing must record the stop event on the same explicit stream as GEMV.";
    EXPECT_EQ(source.find("cudaEventRecord(start);"), std::string::npos)
        << "A missing stream argument records on the default stream and invalidates capture-sensitive timing.";
    EXPECT_EQ(source.find("cudaEventRecord(stop);"), std::string::npos)
        << "A missing stream argument records on the default stream and invalidates capture-sensitive timing.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDANativeQuantisedSmallMDispatchSweepUsesRealCandidates)
{
    const auto tuned_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/gemm/CUDANativeQuantisedGemvShardImpl.cu.inc");
    const auto kernel_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel.cpp");
    const auto sweep_source =
        readFile(repoRoot() / "tests/v2/performance/kernels/cuda/gemm/Perf__CUDABlockwiseTensorCoreGemmSweep.cpp");

    const auto small_m_body = sliceBetween(
        tuned_source,
        "bool dispatchCodebookSmallMRowPar(",
        "bool dispatchSmallMByCodebook(");

    EXPECT_NE(small_m_body.find("if (g_sweep.active)"), std::string::npos)
        << "CUDA runtime-M NativeQuantised trainer rows must time the requested candidate, not the generated runtime route.";
    EXPECT_NE(small_m_body.find("tuning = GeneratedDispatchTuning{"), std::string::npos)
        << "The small-M sweep override must forward tile/family parameters into the real launch.";

    EXPECT_NE(kernel_source.find("if (cudaNativeQuantisedGemvSweep_isActive())"), std::string::npos)
        << "Small-M training sweeps must fail closed instead of falling through to generic M>1 GEMM.";

    EXPECT_NE(sweep_source.find("candidateSupportedByGpuPreparedSweepPath"), std::string::npos)
        << "The CUDA NativeQuantised trainer must filter candidate families unsupported by the GPU-prepared harness.";
    EXPECT_NE(sweep_source.find("if (m > 1)\n            return candidate.family == SweepFamily::KPar;"),
              std::string::npos)
        << "Grouped trainer cases must not label WIDE/DIRECT/ROWPAR rows as specialized KPAR timings.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDANativeQuantisedFusedVerifierRowsPinCapturedStream)
{
    const auto kernel_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel.cpp");
    const auto header_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel.h");

    const auto fused_raw = sliceBetween(
        kernel_source,
        "bool CUDAQuantisedGemmKernel::multiply_fused_tensor_impl(",
        "bool CUDAQuantisedGemmKernel::multiply_q8_to_fp32(");
    const auto fused_body = stripCommentsAndStringLiterals(fused_raw);
    const auto fused_compact = removeAsciiWhitespace(fused_body);

    EXPECT_NE(fused_body.find("void *execution_stream = gpu_stream_;"), std::string::npos)
        << "Fused CUDA projection launches must snapshot the stage stream once.";
    EXPECT_NE(fused_raw.find("Fused CUDA projection launch requires an explicit CUDA stream"),
              std::string::npos)
        << "The fused path must fail hard instead of falling onto the CUDA default stream.";
    EXPECT_EQ(fused_compact.find("cuda_device_id_,gpu_stream_"), std::string::npos)
        << "Fused projection work must pass the captured stream, not reread gpu_stream_.";
    EXPECT_NE(fused_compact.find("multiply_quantized_m1_decode_gemv("
                                 "d_A_int8,d_scales_A_blockwise,d_output,d_bias,n,k,1.0f,0.0f,execution_stream)"),
              std::string::npos)
        << "Canonical M=1 verifier replay must receive the fused transaction stream.";
    EXPECT_NE(fused_compact.find("autolaunch_projection=[&](intpi,void*projection_stream)"),
              std::string::npos)
        << "Grouped verifier projections must name their exact selected stream.";
    EXPECT_NE(fused_compact.find("binding.kernel->multiply_quantized_small_m_gemv("
                                 "d_A_int8,d_scales_A_blockwise,binding.output,binding.bias,"
                                 "m,binding.n,k,1.0f,0.0f,true,projection_stream)"),
              std::string::npos)
        << "Grouped verifier fused projections must pass the explicit root or persistent side stream selected by the captured schedule.";
    EXPECT_NE(fused_compact.find(
                  "launch_projection(pi,verifier_pool->streams[plan.stream_index])"),
              std::string::npos)
        << "The concurrent verifier branch must bind each projection to its declared persistent stream.";
    EXPECT_NE(fused_compact.find("launch_projection(pi,execution_stream)"),
              std::string::npos)
        << "An explicit debug-policy opt-out must remain pinned to the captured root stream.";

    const auto small_m_raw = sliceBetween(
        kernel_source,
        "bool CUDAQuantisedGemmKernel::multiply_quantized_small_m_gemv(",
        "bool CUDAQuantisedGemmKernel::multiply_quantized_m1_decode_gemv(");
    const auto small_m_body = stripCommentsAndStringLiterals(small_m_raw);
    const auto small_m_compact = removeAsciiWhitespace(small_m_body);
    EXPECT_NE(small_m_body.find("void *stream_handle = execution_stream ? execution_stream : gpu_stream_;"),
              std::string::npos);
    EXPECT_NE(small_m_raw.find("NativeQuantised small-M GEMV requires an explicit CUDA stream"),
              std::string::npos)
        << "Small-M GEMV helpers must reject null streams instead of using stream 0.";
    EXPECT_NE(small_m_body.find("impl_->native_source_identity.codebook_id"),
              std::string::npos)
        << "A normalized ExpertOverlay projection must retain its source-format "
           "arithmetic policy for grouped verifier rows.";
    EXPECT_NE(small_m_compact.find(
                  "cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy("),
              std::string::npos)
        << "Grouped decode must route physical bytes and source arithmetic policy "
           "through the policy-aware CUDA entry point.";

    const auto m1_raw = sliceBetween(
        kernel_source,
        "bool CUDAQuantisedGemmKernel::multiply_quantized_m1_decode_gemv(",
        "bool CUDAQuantisedGemmKernel::multiply_fp32_to_fp32(");
    const auto m1_body = stripCommentsAndStringLiterals(m1_raw);
    const auto m1_compact = removeAsciiWhitespace(m1_body);
    EXPECT_NE(m1_body.find("void *stream_handle = execution_stream ? execution_stream : gpu_stream_;"),
              std::string::npos);
    EXPECT_NE(m1_raw.find("Canonical M=1 decode GEMV requires an explicit CUDA stream"),
              std::string::npos);
    EXPECT_NE(m1_body.find("impl_->native_source_identity.codebook_id"),
              std::string::npos)
        << "Canonical decode must derive its reduction schedule from the source "
           "codebook, not the normalized physical decoder.";
    // The default oracle still hides optional ROWPAR state. Only an explicit
    // trainer sweep may consume an already prepared view; neither route may
    // materialize that view during a launch or captured replay.
    EXPECT_NE(m1_compact.find(
                  "CUDARowMajorWeights**rowmajor_slot="
                  "cudaNativeQuantisedGemvSweep_isActive()?&impl_->rowmajor:nullptr;"),
              std::string::npos);
    EXPECT_NE(small_m_compact.find(
                  "CUDARowMajorWeights**rowmajor_slot="
                  "explicitSmallMVerifierScopeActive()&&!cudaNativeQuantisedGemvSweep_isActive()"
                  "?nullptr:(impl_?&impl_->rowmajor:nullptr);"),
              std::string::npos);
    for (const auto &body : {m1_compact, small_m_compact})
    {
        EXPECT_EQ(body.find("cudaRowMajorWeights_create"), std::string::npos);
        EXPECT_EQ(body.find("prepareRowMajorWeightsOutsideCapture("), std::string::npos);
    }
    EXPECT_NE(m1_compact.find("cudaNativeQuantisedGemvTuned_fp32_withPolicy("
                              "d_A_int8,impl_->d_weights_native_quantised,impl_->nativeMetadataPlanes(),d_C,"
                              "d_scales_A_blockwise,n,k,alpha,beta,nullptr,d_bias,"
                              "impl_->native_codebook_id,arithmetic_policy_codebook_id,"
                              "cuda_device_id_,stream_handle,impl_->gemv_ctx,rowmajor_slot)"),
              std::string::npos)
        << "The M=1 canonical path must launch the source-policy serial decode "
           "GEMV on the captured stream with only an explicitly selected, "
           "setup-prepared ROWPAR diagnostic view.";
    EXPECT_EQ(m1_compact.find("cudaMemsetAsync("), std::string::npos)
        << "Canonical M=1 decode must not pad into a synthetic small-M transaction.";
    EXPECT_EQ(m1_compact.find("cudaMemcpyAsync("), std::string::npos)
        << "Canonical M=1 decode must write directly to the caller's output row.";

    EXPECT_NE(header_source.find("LocalTP workers may reset request-scoped kernel dynamic"),
              std::string::npos)
        << "The private helper contract should document why the explicit stream "
           "parameter exists.";
}

/**
 * @test ROCm device code never calls printf.
 * @details A HIP device printf binds a hostcall buffer to every kernel that
 * inlines it, even when the branch never runs, and such launches fail with
 * hipErrorIllegalState on hosts without native PCIe atomics (gfx906 CI). Fatal
 * device branches use __builtin_verbose_trap instead. Scans every __device__ and
 * __global__ body in the ROCm kernel sources; host launch code may log.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, ROCmDeviceCodeHasNoHostcallPrintf)
{
    const auto root = repoRoot() / "src/v2/kernels/rocm";
    const std::regex function_head(R"((__device__|__global__)[^;{]*\{)");
    const std::regex device_printf(R"((^|[^A-Za-z_])printf\s*\()");
    std::size_t scanned = 0;
    std::vector<std::string> offenders;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(root))
    {
        const auto name = entry.path().filename().string();
        const bool device_source = name.ends_with(".hip") || name.ends_with(".hip.inc") ||
            name.ends_with(".inc") || name.ends_with(".h");
        if (!entry.is_regular_file() || !device_source)
            continue;
        const auto source = readFile(entry.path());
        ++scanned;
        for (auto head = std::sregex_iterator(source.begin(), source.end(), function_head);
             head != std::sregex_iterator(); ++head)
        {
            std::size_t end = static_cast<std::size_t>(head->position() + head->length());
            for (int depth = 1; depth > 0 && end < source.size(); ++end)
                depth += source[end] == '{' ? 1 : source[end] == '}' ? -1 : 0;
            const auto begin = static_cast<std::size_t>(head->position() + head->length());
            const auto body = source.substr(begin, end - begin);
            std::smatch found;
            if (std::regex_search(body, found, device_printf))
            {
                const auto line = 1 + std::count(source.begin(),
                    source.begin() + static_cast<std::ptrdiff_t>(begin + found.position()), '\n');
                offenders.push_back(entry.path().lexically_relative(repoRoot()).string() + ":" +
                    std::to_string(line));
            }
        }
    }
    EXPECT_GT(scanned, 100u);
    EXPECT_TRUE(offenders.empty()) << "ROCm device printf (use __builtin_verbose_trap): "
        << ::testing::PrintToString(offenders);
}

/**
 * @test Both CUDA NativeQuantised trainers build MXFP4 weights deterministically.
 * @details MXFP4 leads with an E8M0 exponent, so the generic half-scale
 * builders cannot serve it; each trainer has a dedicated O(weight_bytes)
 * builder with an admitted exponent and never falls back to the random
 * quantizer in its format table.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, CUDANativeQuantisedTrainersBuildDeterministicMXFP4Weights)
{
    struct Trainer { const char *path; const char *builder; const char *table_end; };
    const std::array<Trainer, 2> trainers{{
        {"tests/v2/performance/kernels/cuda/gemm/Perf__CUDABlockwiseTensorCoreGemmSweep.cpp",
         "createFastSweepMXFP4Tensor", "const NativeQuantisedFormatInfo &requireNativeQuantisedInfo"},
        {"tests/v2/performance/kernels/cuda/gemm/Perf__CUDANativeQuantisedDecodeTrainer.cpp",
         "createTrainerMXFP4Tensor", "using Shape = native_quantised_dispatch::NativeQuantisedShapeSpec;"},
    }};
    for (const auto &trainer : trainers)
    {
        SCOPED_TRACE(trainer.path);
        const auto source = readFile(repoRoot() / trainer.path);
        const auto builder = sliceBetween(source,
            std::string("std::unique_ptr<TensorBase> ") + trainer.builder + "(", "const std::vector<FormatSpec> kFormats");
        EXPECT_NE(builder.find("dst[0] = 127;"), std::string::npos)
            << "MXFP4 trainer weights must carry an admitted E8M0 exponent (127, scale 1.0).";
        EXPECT_EQ(builder.find("TestTensorFactory"), std::string::npos);
        const auto table = sliceBetween(source, "const std::vector<FormatSpec> kFormats", trainer.table_end);
        EXPECT_NE(table.find(std::string("{ return ") + trainer.builder + "(n, k); }"), std::string::npos)
            << "The MXFP4 entry must use the deterministic builder.";
        EXPECT_EQ(table.find("TestTensorFactory::create"), std::string::npos)
            << "Trainer format tables must not use random quantizers.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDANativeQuantisedDispatchSweepUsesFastDeterministicWeights)
{
    const auto source =
        readFile(repoRoot() / "tests/v2/performance/kernels/cuda/gemm/Perf__CUDABlockwiseTensorCoreGemmSweep.cpp");
    const auto format_table = sliceBetween(
        source,
        "const std::vector<FormatSpec> kFormats",
        "const NativeQuantisedFormatInfo &requireNativeQuantisedInfo");

    EXPECT_NE(source.find("createFastSweepTensor"), std::string::npos)
        << "CUDA NativeQuantised dispatch sweeps should use deterministic packed payloads.";
    EXPECT_EQ(format_table.find("TestTensorFactory::create"), std::string::npos)
        << "Format weights in the dispatch trainer must not use random quantizers; "
           "giant LM-head refreshes need O(weight_bytes) deterministic construction.";

    const auto run_body = sliceBetween(
        source,
        "RunResult runTunedGemv(",
        "DeviceId device_ = DeviceId::cpu();");
    EXPECT_EQ(run_body.find("makeGpuPreparedGemm("), std::string::npos)
        << "Candidate measurements must not rebuild/repack the GPU weight payload.";
    EXPECT_NE(source.find("workspaceBudgetFor(reqs)"), std::string::npos)
        << "The dispatch trainer workspace budget must come from declared kernel requirements.";
    EXPECT_EQ(source.find("512ull * 1024ull * 1024ull"), std::string::npos)
        << "A fixed 512 MiB trainer workspace cap breaks giant LM-head small-M sweeps.";
    EXPECT_NE(source.find("Prepare/upload/repack once per format+shape"), std::string::npos)
        << "The dispatch sweep should document why preparation sits outside the candidate loop.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPGpuSidecarsRequireDeviceOwnedConditionTokens)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto executable_sidecar_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sidecar_body));
    const auto compact_source = removeAsciiWhitespace(source);

    /*
     * GPU graph capture records the embedding kernel's token pointer. Every
     * GPU sidecar therefore requires a device-owned source and copies it into
     * the role-specific MTP_CONDITION_TOKEN slot. Host scalars are a CPU-only
     * contract and may never be uploaded from the sidecar execution path.
     */
    EXPECT_NE(header.find("mtp_sidecar_condition_token_capacity_"), std::string::npos)
        << "The condition-token buffer must expose its row capacity to runtime validation.";
    EXPECT_NE(header.find("MTPSidecarCaptureLayout"), std::string::npos)
        << "One typed layout must own sidecar cache indices and condition-token slots.";
    EXPECT_EQ(source.find("kMTPSidecarConditionTokenSlotCount"), std::string::npos)
        << "A fixed sidecar slot count cannot cover runtime-configured MTP depths.";
    EXPECT_NE(compact_source.find(
                  "BufferId::MTP_CONDITION_TOKEN,1,"
                  "static_cast<size_t>(mtp_sidecar_condition_token_slot_width_)*"
                  "static_cast<size_t>(mtp_sidecar_capture_layout_.conditionTokenSlotCount())"),
              std::string::npos)
        << "MTP_CONDITION_TOKEN must hold the configured runtime row capacity for every sidecar slot.";
    EXPECT_NE(sidecar_body.find("mtp_sidecar_capture_layout_.conditionTokenSlot"), std::string::npos)
        << "MTP sidecar caches and token slots must resolve from the same typed role.";
    EXPECT_EQ(sidecar_body.find("&cache =="), std::string::npos)
        << "Token-slot ownership must not be reverse-engineered from cache addresses.";
    EXPECT_NE(executable_sidecar_body.find(
                  "condition_token_slot*mtp_sidecar_condition_token_slot_width_"),
              std::string::npos)
        << "Device-token staging must use the cache-owned slot offset, not the buffer base.";
    EXPECT_NE(sidecar_body.find("condition_token_device"), std::string::npos)
        << "Graph construction and token staging must share the same slot pointer.";
    EXPECT_NE(sidecar_body.find(
                  "GPU MTP sidecars require a device-owned condition-token source"),
              std::string::npos)
        << "A missing GPU device token source must fail closed.";
    EXPECT_EQ(sidecar_body.find("backend->hostToDeviceOnStream"), std::string::npos)
        << "GPU sidecars must never reconstruct device state from a host scalar.";
    EXPECT_NE(executable_sidecar_body.find(
                  "external_device_condition_tokens||prepare_device_condition_tokens_from_speculative_outcome"),
              std::string::npos)
        << "Resident speculative-outcome catch-up rows must not copy from nullable host draft tokens.";
    EXPECT_NE(executable_sidecar_body.find(
                  "std::fill(sidecar_cache.token_ids.begin(),sidecar_cache.token_ids.end(),0);"),
              std::string::npos)
        << "The host shadow remains inert graph metadata for device-owned sidecars.";
    EXPECT_EQ(executable_sidecar_body.find(
                  "external_device_condition_tokens&&!prepare_device_condition_tokens_from_speculative_outcome&&total_rows!=1"),
              std::string::npos)
        << "Request-major device proposal columns must no longer be restricted to one row.";
    EXPECT_NE(executable_sidecar_body.find("compose_batched_device_inputs"),
              std::string::npos);
    EXPECT_NE(executable_sidecar_body.find(
                  "backend->enqueuePrepareMTPBatchedSidecarInputs("),
              std::string::npos)
        << "Multi-request device columns must be gathered into contiguous arena rows.";
    EXPECT_NE(sidecar_body.find("enqueuePrepareSpeculativeShiftedKVTokens"),
              std::string::npos)
        << "Multi-row shifted catch-up tokens must come from resident compact outcome metadata.";
    EXPECT_EQ(sidecar_body.find("deviceToHostFast("), std::string::npos)
        << "GPU sidecar staging must not inspect device-owned condition tokens through a validation-only D2H seam.";
    EXPECT_EQ(executable_sidecar_body.find("use_device_condition_tokens&&token_count!=1"),
              std::string::npos)
        << "Batched GPU catch-up sidecars must be allowed to use the device-token staging path.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPTargetDistributionBuildPreservesDeferredFirstTokenReadyEvent)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto build_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::buildStochasticDistributionOnDevice(",
        "bool DeviceGraphOrchestrator::sampleStochasticDistributionOnDeviceImpl(");
    const auto executable_build_body = stripCommentsAndStringLiterals(build_body);

    /*
     * The penalty-free vLLM-style stochastic path samples the first generated
     * token into STOCHASTIC_TARGET_SAMPLE_TOKENS[0], then reuses target
     * distribution slot 0 for all-position verifier row 0.  Distribution-slot
     * reuse must not clear the sampled-token ready event; otherwise the batch
     * summary can read that first token from another stream without waiting for
     * the sampler kernel.
     */
    EXPECT_EQ(
        executable_build_body.find("clearStochasticTargetSampleReadySlot"),
        std::string::npos)
        << "Building a target distribution must preserve deferred first-token readiness.";
    EXPECT_NE(
        executable_build_body.find("clearStochasticDraftSampleReadySlot("),
        std::string::npos)
        << "Draft distribution builds still clear draft sample readiness because "
           "draft distribution slots and draft sampled-token slots share one "
           "step-local producer/consumer pair.";
    EXPECT_NE(
        executable_build_body.find("StochasticSampleReadyClearMode::Force"),
        std::string::npos)
        << "Draft distribution builds overwrite the sampled-token slot, so the clear must not preserve verifier-owned state.";
}

/** @test Sidecar event restamping preserves the original target's one history right. */
TEST(Test__GpuWorkspaceAllocationPolicy, MTPSidecarRestampsDeferredTargetTokenForVerifierConsumer)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::forwardMTP(");
    const auto compact_sidecar =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sidecar_body));

    /*
     * The first generated token is intentionally kept device-resident in the
     * vLLM-style greedy path. It is consumed once by the first sidecar and once
     * by the verifier token-row materializer, so sidecar staging must publish a
     * new ready event instead of treating the target sample slot as
     * single-consumer scratch.
     */
    EXPECT_NE(compact_sidecar.find("draft_condition_ready_is_target"),
              std::string::npos);
    const auto producer_wait = compact_sidecar.find(
        "waitForRequiredStochasticTargetSampleReady(draft_condition_ready_slot,sidecar_dynamic_stream,");
    const auto preserved_ready = compact_sidecar.find(
        "recordStochasticTargetSampleReady(draft_condition_ready_slot,sidecar_dynamic_stream,false,StochasticTargetPublication::PreserveHistoryRight)");
    ASSERT_NE(producer_wait, std::string::npos);
    ASSERT_NE(preserved_ready, std::string::npos)
        << "Sidecar restamping must retain the exact stream and existing history-consumer right.";
    EXPECT_LT(producer_wait, preserved_ready)
        << "Restamping follows the wait for the original sampler publication.";
    EXPECT_EQ(compact_sidecar.find(
        "recordStochasticTargetSampleReady(draft_condition_ready_slot,sidecar_dynamic_stream,false,StochasticTargetPublication::NewValue)"),
        std::string::npos)
        << "Event-only sidecar staging cannot grant a second history write right.";
    EXPECT_EQ(
        compact_sidecar.find(
            "recordStochasticDraftSampleReady(draft_condition_ready_slot,sidecar_dynamic_stream)"),
        std::string::npos)
        << "Draft sample slots are still single-consumer for chained sidecars.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUDecodeSamplingCannotFallbackToFullLogitsDownload)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto sampler_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "GreedyLogitCandidate sampleGreedyCandidateFromTensor(",
        "int coordinateGreedyCandidate(")));

    const size_t gpu_guard = sampler_body.find("if(gpu_resident_logits)");
    const size_t host_download =
        sampler_body.find("TransferEngine::instance().download(tensor)");

    ASSERT_NE(gpu_guard, std::string::npos)
        << "GPU-resident logits must be guarded before host fallback sampling.";
    ASSERT_NE(host_download, std::string::npos)
        << "CPU sampling fallback may still download CPU/host-only tensors.";
    EXPECT_LT(gpu_guard, host_download)
        << "GPU logits sampling failures must return before full logits D2H fallback.";
    EXPECT_NE(sampler_body.find("gpu_ptr_for_guard!=nullptr"),
              std::string::npos)
              << "The guard must trigger for tensors with a GPU pointer even if the "
           "coherence device metadata is stale.";
}

TEST(Test__GpuWorkspaceAllocationPolicy,
     ReplicatedCPUGreedyLogitsNeverEnterASecondGlobalTPCollective)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto sampler_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "int DeviceGraphOrchestrator::sampleGreedyOnDevice()",
            "int DeviceGraphOrchestrator::sampleOnDevice(")));

    ASSERT_NE(sampler_body.find("if(column_parallel)"), std::string::npos);
    EXPECT_EQ(
        countOccurrences(sampler_body, "coordinateGreedyCandidate("),
        1u)
        << "Only shard-local logits may coordinate candidates. A complete CPU "
           "GlobalTP row was already gathered by the graph; a second collective "
           "deadlocks against worker ranks waiting at the sampling fence.";
    EXPECT_NE(
        sampler_body.find(
            "returnreplicated_candidate.valid?replicated_candidate.token:-1;"),
        std::string::npos)
        << "Replicated full-vocabulary logits must be sampled locally by the "
           "coordinated root.";
}

/** @test Exact target events grant new-value rights once while preserving verifier borrows. */
TEST(Test__GpuWorkspaceAllocationPolicy, DeferredSampleReadinessPreservesVerifierOwnedSlots)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
    const auto clear_target_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearStochasticTargetSampleReadySlot(",
        "void DeviceGraphOrchestrator::clearStochasticTargetSampleReadySlots(")));
    const auto clear_draft_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearStochasticDraftSampleReadySlot(",
        "void DeviceGraphOrchestrator::clearStochasticDraftSampleReadySlots(")));
    const auto sync_deferral_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "void DeviceGraphOrchestrator::setMTPAllPositionVerifierSyncDeferralEnabled(bool enabled)",
        "void DeviceGraphOrchestrator::setMTPMainDecodeSyncDeferralEnabled(bool enabled)")));
    const auto target_ready_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordStochasticTargetSampleReady(",
        "bool DeviceGraphOrchestrator::beginPendingGpuTimingMeasurement(")));
    const auto greedy_first_token_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::sampleGreedyFromMainLogitsToDeviceTargetSlot(",
        "int DeviceGraphOrchestrator::sampleGreedyFromAllPositionLogitsOnDevice(")));
    const auto greedy_outcome_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDeviceResident(",
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDevice(")));
    const auto set_verifier_plan_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::setMTPSpecVerifierInputPlan(",
        "void DeviceGraphOrchestrator::clearMTPSpecVerifierInputPlan(")));
    const auto clear_verifier_plan_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearMTPSpecVerifierInputPlan(",
        "bool DeviceGraphOrchestrator::materializePendingMTPVerifierInputTokensOnDevice(")));
    const auto device_first_plan_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "const void *DeviceGraphOrchestrator::prepareMTPVerifierInputTokensOnDeviceFromDeviceFirstToken(",
        "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(")));

    EXPECT_NE(compact_header.find("boolverifier_consumer_pending=false"),
              std::string::npos)
        << "Deferred sample readiness must encode verifier transaction ownership.";
    EXPECT_NE(clear_target_body.find(
                  "mode==StochasticSampleReadyClearMode::PreserveVerifierConsumer&&ready.verifier_consumer_pending"),
              std::string::npos)
        << "Generic target-slot cleanup must preserve verifier-owned first-token samples.";
    EXPECT_NE(clear_draft_body.find(
                  "mode==StochasticSampleReadyClearMode::PreserveVerifierConsumer&&ready.verifier_consumer_pending"),
              std::string::npos)
        << "Generic draft-slot cleanup must preserve verifier-owned draft samples.";
    EXPECT_NE(sync_deferral_body.find("clearStochasticTargetSampleReadySlots()"),
              std::string::npos)
        << "All-position sync deferral cleanup should use preserving target-slot cleanup.";
    EXPECT_NE(sync_deferral_body.find("clearStochasticDraftSampleReadySlots()"),
              std::string::npos)
        << "All-position sync deferral cleanup should use preserving draft-slot cleanup.";
    EXPECT_NE(greedy_first_token_body.find(
                  "recordStochasticTargetSampleReady(target_sample_slot,stream,out_token==nullptr,StochasticTargetPublication::NewValue)"),
              std::string::npos)
        << "Deferred greedy first-token sampling must mark the target slot as verifier-owned.";
    EXPECT_NE(target_ready_body.find(
        "publication==StochasticTargetPublication::NewValue?StochasticTargetHistoryRight::Available:ready.history_right"),
        std::string::npos)
        << "Only a real value producer grants a new right; event restamps retain Available or Consumed.";
    EXPECT_NE(target_ready_body.find(
        "publication==StochasticTargetPublication::PreserveHistoryRight&&(!ready.valid||ready.history_right==StochasticTargetHistoryRight::Absent)"),
        std::string::npos)
        << "Restamping must reject absent event/history authority.";
    const auto exact_event = target_ready_body.find(
        "backend->recordEvent(ready.event.get(),state_.device_id.gpu_ordinal(),producer_stream)");
    const auto arena_publication = target_ready_body.find(
        "publishPreparedArenaGraphInput(BufferId::STOCHASTIC_TARGET_SAMPLE_TOKENS,stochastic_target_sample_tokens_dev_,producer_stream,state_.device_id,");
    const auto right_commit = target_ready_body.find("ready.history_right=history_right;");
    ASSERT_NE(exact_event, std::string::npos);
    ASSERT_NE(arena_publication, std::string::npos);
    ASSERT_NE(right_commit, std::string::npos);
    EXPECT_LT(exact_event, arena_publication);
    EXPECT_LT(arena_publication, right_commit)
        << "History rights become visible only after exact event and arena publication succeed.";
    EXPECT_NE(target_ready_body.find(
        "ready.producer_stream=producer_stream;ready.verifier_consumer_pending=ready.verifier_consumer_pending||verifier_consumer_pending;"),
        std::string::npos)
        << "The target event keeps its original stream and independent verifier borrow.";
    EXPECT_NE(set_verifier_plan_body.find("pending_mtp_verifier_device_token_plan_.reset()"),
              std::string::npos)
        << "Installing a verifier row plan must drop any stale token-row copy plan.";
    EXPECT_NE(device_first_plan_body.find("!first_token_ready.valid"),
              std::string::npos)
        << "A device-first verifier row must fail before graph replay if its target token slot is not ready.";
    EXPECT_EQ(clear_verifier_plan_body.find("materialized_mtp_verifier_device_token_row_={}"),
              std::string::npos)
        << "Verifier metadata RAII cleanup runs before the compact outcome reducer, so it must not erase the materialized token row.";
    EXPECT_NE(greedy_outcome_body.find(
                  "clearStochasticTargetSampleReadySlot(materialized_first_target_sample_slot,StochasticSampleReadyClearMode::Force)"),
              std::string::npos)
        << "Device-resident greedy outcome consumption must force-clear the verifier-owned target slot.";
    EXPECT_NE(greedy_outcome_body.find("materialized_mtp_verifier_device_token_row_={}"),
              std::string::npos)
        << "The greedy reducer owns the materialized token row lifetime after verifier graph replay.";
    EXPECT_NE(compact_source.find(
                  "ready.verifier_consumer_pending=ready.verifier_consumer_pending||verifier_consumer_pending"),
              std::string::npos)
        << "Restamping a ready event must preserve an existing verifier-owner bit.";
    EXPECT_NE(compact_source.find("pending_mtp_verifier_device_token_plan_.reset()"),
              std::string::npos)
        << "Request-boundary clear_cache() must drop verifier token-row plans.";
    EXPECT_NE(compact_source.find("materialized_mtp_verifier_device_token_row_={}"),
              std::string::npos)
        << "Request-boundary clear_cache() must drop materialized verifier token rows.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ClearCacheDropsStochasticDistributionSlotMetadata)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto reset_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override")));

    /*
     * Regression guard for seeded stochastic MTP reproducibility after
     * clearCache(): target/draft distribution slots are request-local metadata,
     * not persistent graph topology.  Leaving top-k values alive lets a later
     * request observe stale stochastic slots even after streams and row formats
     * were cleared.
     */
    const std::string clear_target_top_k =
        "std::fill(stochastic_target_top_k_.begin(),stochastic_target_top_k_.end(),0);";
    const std::string clear_draft_top_k =
        "std::fill(stochastic_draft_top_k_.begin(),stochastic_draft_top_k_.end(),0);";
    const std::string clear_ready =
        "clearStochasticTargetSampleReadySlots(StochasticSampleReadyClearMode::Force);";

    EXPECT_NE(reset_body.find(clear_target_top_k), std::string::npos)
        << "clear_cache() must reset request-local target stochastic top-k metadata.";
    EXPECT_NE(reset_body.find(clear_draft_top_k), std::string::npos)
        << "clear_cache() must reset request-local draft stochastic top-k metadata.";
    expectNeedleBefore(
        reset_body,
        clear_target_top_k,
        clear_ready,
        "clear_cache() must fully empty stochastic distribution slots before ready-event cleanup.");
    expectNeedleBefore(
        reset_body,
        clear_draft_top_k,
        clear_ready,
        "clear_cache() must fully empty stochastic distribution slots before ready-event cleanup.");
}

TEST(Test__GpuWorkspaceAllocationPolicy, ClearCachePreservesReplaySafeMTPGraphCaptures)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto reset_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override")));
    const auto clear_cache_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        header,
        "void clear_cache() override",
        "/**\n         * @brief Get current position")));
    const auto clear_cache_body_with_strings = removeAsciiWhitespace(sliceBetween(
        header,
        "void clear_cache() override",
        "/**\n         * @brief Get current position"));

    /*
     * Request boundaries should clear live KV/GDN/session state without forcing
     * every production request to pay GPU graph warmup/capture again.  Forward
     * engine policy still resets prefill and live-state-versioned multi-row
     * decode captures; this guard makes sure clear_cache() opts into preserving
     * the replay-safe single-token decode and all-position verifier classes.
     */
    EXPECT_NE(clear_cache_body_with_strings.find(
                  "resetInferenceState(InferenceStateResetRequest::requestBoundary(\"clear_cache\"));"),
              std::string::npos)
        << "clear_cache() must enter the typed request-boundary reset path.";
    EXPECT_NE(reset_body.find(
                  "!request.reset_model_runtime||!request.preserve_replay_safe_graphs"),
              std::string::npos)
        << "The request boundary must require replay-safe graph preservation.";
    EXPECT_NE(reset_body.find(
                  "forward_engine_->resetSessionReplayState(preserve_replay_safe_graphs);"),
              std::string::npos)
        << "clear_cache() must preserve replay-safe cached forward graph captures.";
    EXPECT_NE(reset_body.find(
                  "mtp_sidecar_depth0_cache_.resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "The ordinary MTP sidecar cache should stay replay-hot across requests.";
    EXPECT_NE(reset_body.find(
                  "mtp_sidecar_depth0_device_token_cache_.resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "Device-token sidecar replay is the served stochastic path and must not recapture every request.";
    EXPECT_NE(reset_body.find(
                  "cache->resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "Batched KV-only sidecar caches must use the same replay-preserving request reset.";
    EXPECT_NE(reset_body.find(
                  "recordKernelDynamicStatePreservedForCapturedReplay(reset_reason);"),
              std::string::npos)
        << "Request-boundary kernel-state preservation must remain visible in perf counters.";
    const auto reset_body_with_strings = removeAsciiWhitespace(sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override"));
    EXPECT_NE(reset_body_with_strings.find(
                  "recordLivePrefixSessionReset(reset_reason,preserve_replay_safe_graphs);"),
              std::string::npos)
        << "Live-prefix request-boundary telemetry must report replay/kernel "
           "state as preserved, not as a hard session reset.";

    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto record_reset_body = removeAsciiWhitespace(sliceBetween(
        source,
        "void DeviceGraphOrchestrator::recordLivePrefixSessionReset(",
        "void DeviceGraphOrchestrator::resetMTPSidecarDepth0ReplayState()"));
    EXPECT_NE(record_reset_body.find("if(preserve_gpu_replay_state)"),
              std::string::npos);
    EXPECT_NE(record_reset_body.find("request_boundary_preserve"),
              std::string::npos)
        << "Request-boundary reset perf counters should explain why replay stayed hot.";
    EXPECT_NE(record_reset_body.find("tags[\"kernel_dynamic_state\"]=\"preserved\";"),
              std::string::npos);
    EXPECT_NE(record_reset_body.find("tags[\"kernel_dynamic_state\"]=\"reset\";"),
              std::string::npos)
        << "Typed non-preserving reset boundaries still need reset telemetry.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, PrefixRestorePreservesStableMTPSidecarGraphs)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto reset_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override")));
    const auto compact_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    /*
     * Regression guard for prefix-cache + MTP + MoE LocalTP: a restored prefix
     * block may contain live KV/GDN/MTP payloads but no graph-owned
     * model-runtime placement snapshot. The no-payload path restores the
     * immutable initial MoE state behind model-lifetime device addresses. Since
     * neither captured pointers nor graph topology change, sidecar executables
     * must survive the boundary and consume the reset-ready event.
     */
    EXPECT_EQ(compact_header.find("invalidateMTPSidecarDepth0GraphState"),
              std::string::npos)
        << "Stable-address prefix restore must not retain a graph-invalidation escape hatch.";
    EXPECT_EQ(compact_source.find("invalidateMTPSidecarDepth0GraphState"),
              std::string::npos)
        << "The obsolete prefix graph-invalidation implementation must stay retired.";
    EXPECT_NE(reset_body.find(
                  "if(!request.preserve_replay_safe_graphs){throwstd::invalid_argument("),
              std::string::npos)
        << "Prefix restore must reject requests that attempt to discard replay-safe captures.";
    EXPECT_NE(reset_body.find(
                  "if(preserve_replay_safe_graphs){mtp_sidecar_depth0_cache_.resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "Prefix restore must retain the ordinary MTP sidecar executable.";
    EXPECT_NE(reset_body.find(
                  "mtp_sidecar_depth0_device_token_cache_.resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "The production stochastic sidecar executable must remain replay-hot.";
    EXPECT_NE(reset_body.find(
                  "mtp_sidecar_depth0_kv_only_device_token_cache_.resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "KV-only device-token sidecars share the stable-address lifetime.";
    EXPECT_NE(reset_body.find(
                  "if(preserve_replay_safe_graphs)cache->resetSessionStatePreservingGraphReplay();"),
              std::string::npos)
        << "Batched KV-only sidecars must preserve their graph executables too.";
    EXPECT_EQ(source.find("sidecar_graph_invalidations"), std::string::npos)
        << "Prefix restore must not report graph invalidation after stable-address restoration.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GraphBuildPublicationStreamHasNoAmbientBuilderState)
{
    const auto interface_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/IGraphBuilder.h");
    const auto qwen_header =
        readFile(repoRoot() / "src/v2/models/qwen/QwenGraphBase.h");
    const auto qwen_source =
        readFile(repoRoot() / "src/v2/models/qwen/QwenGraphBase.cpp");
    const auto moe_source =
        readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto orchestrator_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");

    const auto compact_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(interface_source));
    const auto compact_qwen_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(qwen_header));
    const auto compact_qwen_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(qwen_source));
    const auto compact_moe_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(moe_source));
    const auto compact_orchestrator_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(orchestrator_header));

    EXPECT_NE(
        compact_interface.find(
            "void*device_state_publication_stream=nullptr;constint*position_ids"),
        std::string::npos)
        << "LayerContext must carry graph-build publication ownership as an explicit value.";
    EXPECT_NE(
        compact_interface.find(
            "DeviceIddevice,void*device_state_publication_stream,constint32_t*sequence_lengths_device=nullptr"),
        std::string::npos)
        << "Every direct FFN graph build must name its publication stream.";
    EXPECT_EQ(
        compact_qwen_header.find("device_state_publication_stream_"),
        std::string::npos)
        << "The Qwen builder must not cache a producer stream as ambient mutable state.";
    EXPECT_EQ(
        compact_qwen_source.find("device_state_publication_stream_"),
        std::string::npos);
    EXPECT_EQ(
        compact_moe_source.find("device_state_publication_stream_"),
        std::string::npos);
    EXPECT_NE(
        compact_orchestrator_header.find(
            "FFNGraphSession&withDeviceStatePublicationStream(void*stream);"),
        std::string::npos)
        << "The fluent orchestrator API must expose the publication dependency at the call site.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, DeviceResidentHostAdoptionApiIsRetired)
{
    const auto runner_interface =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto dgo_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto dgo_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto rank_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/RankOrchestrator.h");
    const auto rank_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    const std::string production =
        runner_interface + dgo_header + dgo_source + rank_header + rank_source;
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(production));

    EXPECT_EQ(compact.find("DeviceResidentHostStateAdoptionRequest"),
              std::string::npos)
        << "Resident MTP must not expose a host-adoption request object.";
    EXPECT_EQ(compact.find("adoptDeviceResidentMTPSpecPublishedHostState("),
              std::string::npos)
        << "Resident MTP publication must not expose a host-adoption method.";
    EXPECT_EQ(compact.find("device_resident_host_state_adoptions"),
              std::string::npos)
        << "Perf counters should not describe a retired adoption path.";
    EXPECT_EQ(compact.find("device_resident_logical_sequence_host_mirror_epoch_"),
              std::string::npos)
        << "A resident mailbox is the authority; DGO must not retain a second host-mirror epoch.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPStochasticTopKPartialScratchIsSplitByStreamDomain)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto buffer_ids =
        readFile(repoRoot() / "src/v2/memory/BufferId.h");
    const auto processed_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::buildStochasticProcessedLogitRowsOnDevice(",
        "bool DeviceGraphOrchestrator::buildStochasticDistributionOnDevice(");
    const auto distribution_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::buildStochasticDistributionOnDevice(",
        "bool DeviceGraphOrchestrator::buildStochasticDistributionsOnDevice(");
    const auto compact_processed =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(processed_body));
    const auto compact_distribution =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(distribution_body));

    /*
     * MTP draft distributions and target/verifier distributions can be
     * produced on different graph-capture streams.  Sharing the same top-k
     * partial workspace makes the stochastic verifier timing-sensitive: a GPU
     * event or debug synchronization can accidentally serialize two producers
     * and hide the race.  Keep these arena buffers structurally separate.
     */
    EXPECT_NE(buffer_ids.find("STOCHASTIC_TOPK_PARTIAL_VALS"), std::string::npos);
    EXPECT_NE(buffer_ids.find("STOCHASTIC_DRAFT_TOPK_PARTIAL_VALS"), std::string::npos);
    EXPECT_NE(buffer_ids.find("STOCHASTIC_DRAFT_TOPK_PARTIAL_IDXS"), std::string::npos);
    EXPECT_NE(header.find("stochastic_draft_topk_partial_vals_dev_"), std::string::npos);
    EXPECT_NE(header.find("stochastic_draft_topk_partial_idxs_dev_"), std::string::npos);
    EXPECT_NE(source.find("BufferId::STOCHASTIC_DRAFT_TOPK_PARTIAL_VALS"), std::string::npos);
    EXPECT_NE(source.find("BufferId::STOCHASTIC_DRAFT_TOPK_PARTIAL_IDXS"), std::string::npos);

    const std::string selector =
        "buffer==DeviceDistributionBuffer::Target?stochastic_topk_partial_vals_dev_:stochastic_draft_topk_partial_vals_dev_";
    EXPECT_NE(compact_processed.find(selector), std::string::npos)
        << "Processed-logit builds must choose target or draft partial scratch by destination buffer.";
    EXPECT_NE(compact_distribution.find(selector), std::string::npos)
        << "Compact distribution builds must choose target or draft partial scratch by destination buffer.";
    EXPECT_NE(compact_processed.find("partial_vals,partial_idxs,partial_capacity"),
              std::string::npos)
        << "Processed-logit builds must pass the selected scratch to the backend.";
    EXPECT_NE(compact_distribution.find("partial_vals,partial_idxs,partial_capacity"),
              std::string::npos)
        << "Compact distribution builds must pass the selected scratch to the backend.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPStochasticVerifierDoesNotAllocateLegacyFullProbabilityRows)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto buffer_ids =
        readFile(repoRoot() / "src/v2/memory/BufferId.h");
    const auto build_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::buildStochasticDistributionOnDevice(",
        "bool DeviceGraphOrchestrator::sampleStochasticDistributionOnDeviceImpl(");
    const auto executable_build_body = stripCommentsAndStringLiterals(build_body);

    /*
     * The vLLM-style stochastic path keeps draft proposals as sampled tokens plus
     * q(token), and verifies target rows through processed logits. Reintroducing
     * full-vocab target/draft probability rows would allocate several extra
     * vocab-sized buffers per GPU runner and revive the removed scalar verifier.
     */
    EXPECT_EQ(buffer_ids.find("STOCHASTIC_TARGET_FULL_PROBS"), std::string::npos);
    EXPECT_EQ(buffer_ids.find("STOCHASTIC_DRAFT_FULL_PROBS"), std::string::npos);
    EXPECT_EQ(header.find("stochastic_target_full_probs_dev_"), std::string::npos);
    EXPECT_EQ(header.find("stochastic_draft_full_probs_dev_"), std::string::npos);
    EXPECT_EQ(source.find("BufferId::STOCHASTIC_TARGET_FULL_PROBS"), std::string::npos);
    EXPECT_EQ(source.find("BufferId::STOCHASTIC_DRAFT_FULL_PROBS"), std::string::npos);
    EXPECT_EQ(executable_build_body.find("buildStochasticProbabilityRowsOnDevice"),
              std::string::npos)
        << "Compact stochastic distribution builds must not materialize full "
           "softmax rows as a hidden side effect.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPStochasticBatchOutcomeCopiesOnlySemanticRowsByDefault)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::verifyStochasticDistributionsBatchOutcomeOnDeviceCommon(",
        "    // =========================================================================\n"
        "    // Batch Interface Implementation");
    const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(body));

    /*
     * The compact stochastic outcome has exactly one required host-visible
     * boundary: output tokens plus summary metadata. Per-row probabilities,
     * thresholds, and draft-token details are debug aids only.  Keeping those
     * copies behind copy_summary_to_host and capture_row_debug prevents
     * request-batched decode from adding per-request stream synchronizations on
     * ROCm/CUDA production runs.
     */
    EXPECT_NE(compact.find("constboolcapture_row_debug="), std::string::npos);
    const size_t debug_gate =
        compact.find("if(copy_summary_to_host&&copied_summary&&capture_row_debug){");
    ASSERT_NE(debug_gate, std::string::npos)
        << "Debug-only stochastic batch outcome copies must be gated.";

    const std::vector<std::string> debug_copies = {
        "deviceToHostFast(debug_accept_probs.data()",
        "deviceToHostFast(debug_accept_thresholds.data()",
        "deviceToHostFast(debug_draft_tokens.data()",
        "deviceToHostFast(debug_draft_probs.data()",
    };
    for (const auto &needle : debug_copies)
    {
        const size_t copy = compact.find(needle);
        ASSERT_NE(copy, std::string::npos) << needle;
        EXPECT_GT(copy, debug_gate)
            << needle << " must stay behind capture_row_debug.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPResidentOutcomeHostBridgeQueuesD2HBeforeOneSync)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics(",
        "    bool DeviceGraphOrchestrator::verifyStochasticDistributionsBatchOutcomeOnDeviceCommon(");
    const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(body));

    /*
     * The resident stochastic outcome bridge is still a host-visible boundary,
     * but it should enqueue the token and metadata copies on a response bridge
     * stream and then synchronize once.  Multiple deviceToHostFast() calls, or
     * synchronizing the verifier producer stream, would serialize the boundary
     * and make ROCm/CUDA wait more than needed.
     */
    EXPECT_EQ(compact.find("deviceToHostFast("), std::string::npos);
    EXPECT_NE(compact.find("ScopedTimertotal_timer("), std::string::npos);
    EXPECT_NE(compact.find("ScopedTimerenqueue_timer("), std::string::npos);
    EXPECT_NE(compact.find("ScopedTimerwait_timer("), std::string::npos);
    EXPECT_NE(compact.find("stochastic_batch_output_host_scratch_"),
              std::string::npos);
    EXPECT_NE(compact.find("deviceToHostOnStream(output_tokens,"),
              std::string::npos);
    EXPECT_NE(compact.find("deviceToHostOnStream(meta,"),
              std::string::npos);
    const size_t total_timer =
        compact.find("ScopedTimertotal_timer(");
    const size_t enqueue_timer =
        compact.find("ScopedTimerenqueue_timer(");
    const size_t wait_timer =
        compact.find("ScopedTimerwait_timer(");
    const size_t first_copy =
        compact.find("deviceToHostOnStream(output_tokens,");
    const size_t second_copy =
        compact.find("deviceToHostOnStream(meta,");
    const size_t sync = compact.find("synchronizeStream(copy_stream");
    ASSERT_NE(total_timer, std::string::npos);
    ASSERT_NE(enqueue_timer, std::string::npos);
    ASSERT_NE(wait_timer, std::string::npos);
    ASSERT_NE(first_copy, std::string::npos);
    ASSERT_NE(second_copy, std::string::npos);
    ASSERT_NE(sync, std::string::npos);
    EXPECT_EQ(compact.find("synchronizeStream(handle.stream"),
              std::string::npos);
    EXPECT_LT(total_timer, enqueue_timer);
    EXPECT_LT(enqueue_timer, first_copy);
    EXPECT_LT(first_copy, sync);
    EXPECT_LT(second_copy, sync);
    EXPECT_LT(wait_timer, sync);
    EXPECT_LT(first_copy, wait_timer);
    EXPECT_LT(second_copy, wait_timer);
}

TEST(Test__GpuWorkspaceAllocationPolicy, PrefixSnapshotsObserveAcceptedSpecPublicationWithoutConsumingIt)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto probe_body = sliceBetween(
        source,
        "PrefixRuntimeStateSnapshot DeviceGraphOrchestrator::prefixStateProbe(",
        "void DeviceGraphOrchestrator::disablePrefixCacheForRunner");
    const auto payload_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixState(int seq_idx) const",
        "bool DeviceGraphOrchestrator::ensureLiveCheckpointStorage");
    const auto checkpoint_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixCheckpoint(",
        "bool DeviceGraphOrchestrator::restoreLivePrefixState");
    const auto live_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForLiveInferenceStateReadyForObservation(",
        "bool DeviceGraphOrchestrator::prepareDeviceTokenInputsForForwardGraphExecution(");
    const auto published_join_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::joinPublishedLiveStateHandoffs(",
        "void DeviceGraphOrchestrator::clearPendingLivePrefixMutationReady()");

    const auto compact_probe =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(probe_body));
    const auto compact_payload =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(payload_body));
    const auto compact_checkpoint =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(checkpoint_body));
    const auto compact_live_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(live_observation_body));
    const auto compact_published_join =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(published_join_body));
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));

    EXPECT_NE(compact_header.find(
                  "waitForLiveInferenceStateReadyForObservation("
                  "void*observation_stream,constchar*observation_name,"
                  "DeviceTimelineRoleobservation_role,"
                  "boollogical_state_mailbox_already_joined=false)const"),
              std::string::npos)
        << "Host-visible live-state exports must use the shared observation boundary.";
    EXPECT_NE(compact_header.find(
                  "joinPublishedLiveStateHandoffs("
                  "void*consumer_stream,DeviceTimelineRoleconsumer_role,"
                  "constchar*consumer_name)const"),
              std::string::npos)
        << "Published state may only be joined through the typed role API.";
    EXPECT_EQ(compact_header.find(
                  "waitForPendingAcceptedSpecPublicationReady("),
              std::string::npos);
    EXPECT_EQ(compact_header.find(
                  "waitForPendingAcceptedSpecPublicationReadyForObservation("),
              std::string::npos);
    EXPECT_NE(compact_published_join.find("accepted_spec_publication_ready_"),
              std::string::npos);
    EXPECT_NE(compact_published_join.find("live_prefix_mutation_ready_"),
              std::string::npos);
    EXPECT_NE(compact_published_join.find("enqueuePublishedWait("),
              std::string::npos)
        << "Cross-lifetime publications must always lower to durable event waits.";
    EXPECT_NE(compact_published_join.find(
                  "caseDeviceTimelineRole::MTPSidecarGraph:"),
              std::string::npos);
    EXPECT_NE(compact_published_join.find(
                  "caseDeviceTimelineRole::PrefixCheckpointArchive:"),
              std::string::npos);
    EXPECT_NE(compact_published_join.find(
                  "caseDeviceTimelineRole::Diagnostics:"),
              std::string::npos);
    EXPECT_NE(compact_published_join.find(
                  "if(consumes_publications){"),
              std::string::npos)
        << "Observation roles must not clear ownership publications.";

    EXPECT_NE(compact_live_observation.find(
                  "joinPublishedLiveStateHandoffs("
                  "observation_stream,observation_role,consumer)"),
              std::string::npos);
    EXPECT_NE(compact_live_observation.find(
                  "waitForPendingLiveGraphProducersForObservation("),
              std::string::npos);
    EXPECT_NE(compact_live_observation.find(
                  "waitForDeviceResidentLogicalSequenceStateMailboxForObservation("),
              std::string::npos);

    EXPECT_NE(compact_probe.find(
                  "waitForLiveInferenceStateReadyForObservation("),
              std::string::npos);
    EXPECT_NE(probe_body.find("\"prefix_state_probe\""),
              std::string::npos);
    EXPECT_NE(compact_payload.find(
                  "waitForLiveInferenceStateReadyForObservation("),
              std::string::npos);
    EXPECT_NE(payload_body.find("\"capture_live_prefix_state\""),
              std::string::npos);
    EXPECT_NE(compact_checkpoint.find(
                  "waitForLiveInferenceStateReadyForObservation("),
              std::string::npos);
    EXPECT_NE(checkpoint_body.find("\"capture_live_prefix_checkpoint\""),
              std::string::npos);

    expectNeedleBefore(
        compact_probe,
        "waitForLiveInferenceStateReadyForObservation(",
        "PrefixRuntimeStateSnapshotsnapshot;",
        "prefixStateProbe must order after all live inference-state producers before reading probes.");
    expectNeedleBefore(
        compact_payload,
        "waitForLiveInferenceStateReadyForObservation(",
        "snapshot.valid=true;",
        "captureLivePrefixState must order after all live inference-state producers before exporting payloads.");
    expectNeedleBefore(
        compact_checkpoint,
        "waitForLiveInferenceStateReadyForObservation(",
        "constintcached_tokens=request.logical_cached_tokens;",
        "captureLivePrefixCheckpoint must order after all live inference-state producers before reading live metadata.");
}

TEST(Test__GpuWorkspaceAllocationPolicy, LiveStateObservationsWaitForGraphProducersWithoutConsumingThem)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");

    const auto logits_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLogitsStreamForObservation(",
        "void *DeviceGraphOrchestrator::peekPendingLogitsStream(");
    const auto graph_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLiveGraphProducersForObservation(",
        "void DeviceGraphOrchestrator::clearMTPVerifierTransactionStateForBoundary(");
    const auto live_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForLiveInferenceStateReadyForObservation(",
        "bool DeviceGraphOrchestrator::prepareDeviceTokenInputsForForwardGraphExecution(");
    const auto shifted_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingShiftedMTPKVReadyForObservation(",
        "bool DeviceGraphOrchestrator::recordAllPositionVerifierStateReady(");
    const auto verifier_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingAllPositionVerifierStateReadyForObservation(",
        "void DeviceGraphOrchestrator::clearPendingAllPositionVerifierStateReady()");
    const auto checkpoint_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::\n"
        "        waitForPendingLivePrefixCheckpointReadyForObservation(",
        "bool DeviceGraphOrchestrator::waitForPendingLivePrefixCheckpointReady(");
    const auto mailbox_observation_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateMailboxForObservation(",
        "bool DeviceGraphOrchestrator::supportsDeviceResidentMTPSpecStatePublication() const");
    const auto harvest_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::harvestPrefix(",
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixState(int seq_idx) const");

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_logits_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(logits_observation_body));
    const auto compact_graph_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_observation_body));
    const auto compact_live_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            live_observation_body));
    const auto compact_shifted_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shifted_observation_body));
    const auto compact_verifier_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(verifier_observation_body));
    const auto compact_checkpoint_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            checkpoint_observation_body));
    const auto compact_mailbox_observation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mailbox_observation_body));
    const auto compact_harvest =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(harvest_body));

    EXPECT_NE(compact_header.find("waitForPendingLogitsStreamForObservation("),
              std::string::npos);
    EXPECT_NE(compact_header.find("waitForPendingLiveGraphProducersForObservation("),
              std::string::npos);
    EXPECT_NE(compact_header.find("waitForPendingShiftedMTPKVReadyForObservation("),
              std::string::npos);
    EXPECT_NE(compact_header.find("waitForPendingAllPositionVerifierStateReadyForObservation("),
              std::string::npos);
    EXPECT_NE(compact_header.find("waitForPendingLivePrefixCheckpointReadyForObservation("),
              std::string::npos);
    EXPECT_NE(compact_header.find("waitForDeviceResidentLogicalSequenceStateMailboxForObservation("),
              std::string::npos);

    EXPECT_NE(compact_logits_observation.find("peekPendingLogitsStream(role)"),
              std::string::npos)
        << "Observation must inspect the logits handoff without taking ownership.";
    EXPECT_EQ(compact_logits_observation.find("consumePendingLogitsStream("),
              std::string::npos)
        << "Observation must not steal sampler/reducer stream ownership.";
    EXPECT_NE(compact_logits_observation.find("insertStreamDependency("),
              std::string::npos);

    EXPECT_NE(compact_graph_observation.find("PendingLogitsStreamRole::MTPSidecar"),
              std::string::npos);
    EXPECT_NE(compact_graph_observation.find("PendingLogitsStreamRole::MainDecode"),
              std::string::npos);
    EXPECT_NE(compact_graph_observation.find("PendingLogitsStreamRole::AllPositionVerifier"),
              std::string::npos);
    EXPECT_NE(compact_graph_observation.find("waitForPendingShiftedMTPKVReadyForObservation("),
              std::string::npos);
    EXPECT_NE(compact_graph_observation.find("waitForPendingAllPositionVerifierStateReadyForObservation("),
              std::string::npos);
    EXPECT_NE(compact_graph_observation.find(
                  "waitForForwardGraphOutputReady("
                  "observation_stream,observation_role,"
                  "ForwardGraphOutputKind::Any,consumer)"),
              std::string::npos)
        << "Ordinary prefill/decode graphs mutate live KV/GDN state even when "
           "they publish no role-specific MTP logits handoff.";
    EXPECT_EQ(compact_graph_observation.find("lastForwardExecution("),
              std::string::npos)
        << "Observation must never retain or consult a cache-owned producer stream.";
    EXPECT_EQ(compact_graph_observation.find("insertStreamDependency("),
              std::string::npos)
        << "Observation consumes the event recorded while the producer stream was valid.";
    EXPECT_EQ(compact_graph_observation.find("synchronizeStream"),
              std::string::npos);
    EXPECT_EQ(compact_graph_observation.find("synchronizeDevice"),
              std::string::npos);
    EXPECT_NE(compact_live_observation.find(
                  "waitForPendingLivePrefixCheckpointReadyForObservation("),
              std::string::npos)
        << "A new pooled checkpoint writer must observe the previous copy before slot reuse.";
    EXPECT_EQ(compact_graph_observation.find("waitForPendingLogitsStream("),
              std::string::npos)
        << "Observation helper must use the non-consuming logits wait.";
    EXPECT_EQ(compact_graph_observation.find("waitForPendingShiftedMTPKVReady("),
              std::string::npos)
        << "Observation helper must not consume shifted-MTP-KV ownership.";
    EXPECT_EQ(compact_graph_observation.find("waitForPendingAllPositionVerifierStateReady("),
              std::string::npos)
        << "Observation helper must not consume verifier row-state ownership.";

    EXPECT_NE(compact_shifted_observation.find("streamWaitEvent("),
              std::string::npos);
    EXPECT_EQ(compact_shifted_observation.find("ready.valid=false"),
              std::string::npos);
    EXPECT_NE(compact_verifier_observation.find("streamWaitEvent("),
              std::string::npos);
    EXPECT_EQ(compact_verifier_observation.find("clearPendingAllPositionVerifierStateReady()"),
              std::string::npos);
    EXPECT_NE(compact_checkpoint_observation.find("streamWaitEvent("),
              std::string::npos);
    EXPECT_EQ(compact_checkpoint_observation.find(
                  "clearPendingLivePrefixCheckpointReady()"),
              std::string::npos)
        << "Checkpoint observation must preserve the event for the next live-state mutation.";
    EXPECT_NE(compact_mailbox_observation.find("streamWaitEvent("),
              std::string::npos);
    EXPECT_EQ(compact_mailbox_observation.find("mailbox.clear()"),
              std::string::npos)
        << "Diagnostic observation must not adopt or clear device-resident logical state.";

    EXPECT_NE(compact_harvest.find("waitForLiveInferenceStateReadyForObservation("),
              std::string::npos)
        << "Prefix-cache harvest is a host-visible export and must use the shared observation boundary.";
    EXPECT_EQ(compact_harvest.find("waitForPendingLiveGraphProducersBeforePrefixMutation("),
              std::string::npos)
        << "Harvest must not consume graph-producer handoffs just to export payloads.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, LiveLogicalCheckpointsUseEventBackedSourceAndSnapshotHandoffs)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto snapshot_header =
        readFile(repoRoot() / "src/v2/execution/prefix_cache/PrefixStateSnapshot.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_header = removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_snapshot = removeAsciiWhitespace(stripCommentsAndStringLiterals(snapshot_header));
    const auto capture_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixCheckpoint(",
        "bool DeviceGraphOrchestrator::restoreLivePrefixState(");
    const auto restore_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::restoreLivePrefixState(",
        "bool DeviceGraphOrchestrator::truncateLivePrefixState(");
    const auto truncate_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::truncateLivePrefixState(",
        "bool DeviceGraphOrchestrator::mtpSpecStatePublicationRequiresCapturedStage(");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
        "const float *DeviceGraphOrchestrator::getAllPositionLogits()");
    const auto record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordLivePrefixCheckpointReady(",
        "bool DeviceGraphOrchestrator::waitForSnapshotReady(");
    const auto snapshot_wait_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForSnapshotReady(",
        "bool DeviceGraphOrchestrator::waitForPendingLivePrefixCheckpointReady(");
    const auto source_wait_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLivePrefixCheckpointReady(",
        "void DeviceGraphOrchestrator::clearPendingLivePrefixCheckpointReady()");
    const auto terminal_restore_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::restoreLiveCheckpointTerminalHidden(",
        "bool DeviceGraphOrchestrator::importMTPCheckpointTerminalHidden(");

    const auto compact_capture = removeAsciiWhitespace(stripCommentsAndStringLiterals(capture_body));
    const auto compact_restore = removeAsciiWhitespace(stripCommentsAndStringLiterals(restore_body));
    const auto compact_truncate = removeAsciiWhitespace(stripCommentsAndStringLiterals(truncate_body));
    const auto compact_prepare = removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_record = removeAsciiWhitespace(stripCommentsAndStringLiterals(record_body));
    const auto compact_snapshot_wait = removeAsciiWhitespace(stripCommentsAndStringLiterals(snapshot_wait_body));
    const auto compact_source_wait = removeAsciiWhitespace(stripCommentsAndStringLiterals(source_wait_body));
    const auto compact_terminal_restore =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(terminal_restore_body));

    EXPECT_NE(compact_snapshot.find("std::shared_ptr<void>ready_event;"), std::string::npos);
    EXPECT_NE(compact_snapshot.find("structDeviceKVSequenceStateCheckpoint"), std::string::npos);
    EXPECT_NE(compact_snapshot.find(
                  "std::vector<DeviceKVSequenceStateCheckpoint>device_sequence_state_checkpoints;"),
              std::string::npos)
        << "A logical GPU checkpoint must own every opaque device metadata bank.";
    EXPECT_NE(compact_snapshot.find("void*ready_producer_stream=nullptr;"), std::string::npos);
    EXPECT_NE(compact_snapshot.find("DeviceIdready_device=DeviceId::invalid();"), std::string::npos);
    EXPECT_NE(compact_snapshot.find("boolready_event_valid=false;"), std::string::npos);
    EXPECT_NE(compact_snapshot.find("ready_event.swap(other.ready_event);"), std::string::npos)
        << "PrefixStateSnapshot move/swap must preserve event ownership.";

    EXPECT_NE(compact_header.find("PendingLivePrefixCheckpointReadyState"), std::string::npos);
    EXPECT_NE(compact_header.find("mutablePendingLivePrefixCheckpointReadyStatelive_prefix_checkpoint_ready_;"),
              std::string::npos);
    EXPECT_NE(compact_header.find("recordLivePrefixCheckpointReady(PrefixStateSnapshot*snapshot,void*producer_stream,constchar*producer_name)const"),
              std::string::npos);
    EXPECT_NE(compact_header.find("waitForSnapshotReady(constPrefixStateSnapshot&snapshot,void*consumer_stream,constchar*consumer_name)const"),
              std::string::npos);

    EXPECT_EQ(compact_record.find("backend->createEvent("), std::string::npos)
        << "Live checkpoint event creation belongs to setup, never decode.";
    EXPECT_NE(compact_record.find("handle.live_checkpoint_ready_event"),
              std::string::npos)
        << "Capture must record the event paired with its retained storage slot.";
    EXPECT_NE(compact_record.find("snapshot->mtp_blocks"),
              std::string::npos)
        << "A shifted-cache-only checkpoint still needs a preallocated completion event.";
    EXPECT_NE(compact_record.find("backend->recordEvent("), std::string::npos);
    EXPECT_NE(compact_record.find("snapshot->ready_event=event;"), std::string::npos);
    EXPECT_NE(compact_record.find("live_prefix_checkpoint_ready_.event=std::move(event);"),
              std::string::npos);
    EXPECT_NE(compact_snapshot_wait.find("streamWaitEvent("), std::string::npos);
    EXPECT_NE(compact_source_wait.find("streamWaitEvent("), std::string::npos);
    EXPECT_NE(compact_source_wait.find("clearPendingLivePrefixCheckpointReady();"), std::string::npos);

    EXPECT_NE(compact_capture.find(
                  "exportHybridPrefixPayload(*state_.kv_cache,seq_idx,cached_tokens,"
                  "&handle,false,stream,HybridPrefixStatePurpose::LocalCheckpoint)"),
              std::string::npos)
        << "Main logical checkpoints require explicit local images and event-ordered async export.";
    EXPECT_NE(compact_capture.find(
                  "exportHybridPrefixPayload(*cache,seq_idx,plan.cached_tokens,"
                  "&handle,false,stream,HybridPrefixStatePurpose::LocalCheckpoint)"),
              std::string::npos)
        << "Shifted logical checkpoints require the same explicit local async export contract.";
    EXPECT_EQ(compact_capture.find("payload_fallback_mtp_hybrid_state_failed"),
              std::string::npos)
        << "Shifted recurrent state is a normal logical-checkpoint payload, not a reason to replay KV through host RAM.";
    EXPECT_NE(compact_capture.find(
                  "snapshot.mtp_blocks.push_back(std::move(handle));"),
              std::string::npos)
        << "Every shifted hybrid bank must retain its own device checkpoint handle.";
    EXPECT_NE(compact_capture.find("captureDeviceSequenceStateCheckpoint("),
              std::string::npos)
        << "Live GPU rollback must capture canonical ring metadata on device.";
    EXPECT_NE(compact_restore.find("restoreDeviceSequenceStateCheckpoint("),
              std::string::npos)
        << "Live GPU rollback must restore canonical ring metadata on device.";
    EXPECT_EQ(compact_capture.find(
                  "deviceResidentLogicalTokenCountForObservation("),
              std::string::npos)
        << "Production rollback may not observe a device count through the host.";
    EXPECT_EQ(compact_capture.find(
                  "deviceResidentShiftedMTPKVTokenCountForObservation("),
              std::string::npos)
        << "Production rollback may not observe shifted-cache counts through the host.";
    EXPECT_EQ(compact_capture.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(compact_capture.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(compact_capture.find("synchronizeDevice("), std::string::npos);
    EXPECT_EQ(compact_capture.find("captureLivePrefixState("), std::string::npos)
        << "The device checkpoint cannot fall back to host payload replay.";
    EXPECT_NE(compact_restore.find(
                  "importHybridPrefixPayload(*state_.kv_cache,*hybrid_handle,"
                  "seq_idx,false,false,stream,HybridPrefixStatePurpose::LocalCheckpoint)"),
              std::string::npos)
        << "Main logical restore requires explicit local images with async event handoff.";
    EXPECT_NE(compact_restore.find(
                  "importHybridPrefixPayload(*cache,*shifted_hybrid_handle,"
                  "seq_idx,false,false,stream,HybridPrefixStatePurpose::LocalCheckpoint)"),
              std::string::npos)
        << "Logical restore must import every shifted local recurrent bank asynchronously after truncation.";
    EXPECT_TRUE(llaminar2::test::hasPrefixCheckpointRestoreSourceRetention(restore_body))
        << "The completion callback must retain main, shifted and opaque device checkpoint sources until the import stream completes.";
    EXPECT_NE(compact_capture.find("queued_async_device_checkpoint_payload"), std::string::npos);
    EXPECT_NE(compact_capture.find(
                  "constbooldevice_only_checkpoint=state_.device_id.is_gpu();"),
              std::string::npos)
        << "GPU hybrid checkpoints must serialize only canonical device-owned recurrent state.";
    EXPECT_EQ(compact_capture.find("constbooldevice_only_checkpoint=false;"),
              std::string::npos)
        << "A hard-coded host-mirror checkpoint policy would revive the retired GPU state seam.";
    EXPECT_NE(capture_body.find(
                  "live_prefix_checkpoint_hybrid_device_only_captures"),
              std::string::npos)
        << "Perfstats must prove that live GPU rollback checkpoints stayed device-only.";
    EXPECT_NE(compact_capture.find("recordLivePrefixCheckpointReady(&snapshot,stream,"), std::string::npos);
    EXPECT_NE(compact_capture.find("backend->deviceCopyAsync("), std::string::npos)
        << "GPU terminal-hidden rollback capture must remain an asynchronous "
           "device-to-device copy on the checkpoint stream.";
    EXPECT_EQ(compact_capture.find("TransferEngine::instance().downloadFull("),
              std::string::npos)
        << "A live GPU checkpoint must never materialize terminal hidden on the host.";
    EXPECT_NE(terminal_restore_body.find(
                  "gpu_live_checkpoint_requires_device_terminal_hidden"),
              std::string::npos)
        << "GPU live-checkpoint restore must reject a host-only terminal row.";
    EXPECT_NE(compact_terminal_restore.find("backend->deviceCopyAsync("),
              std::string::npos);
    EXPECT_EQ(compact_terminal_restore.find("TransferEngine::instance().uploadFull("),
              std::string::npos)
        << "A live GPU checkpoint must never upload a stale host mirror.";
    EXPECT_NE(compact_terminal_restore.find(
                  "TransferEngine::publishDeviceWrite("),
              std::string::npos)
        << "The D2D destination must publish device ownership and its exact "
           "producer-stream event through TransferEngine.";
    expectNeedleBefore(
        compact_capture,
        "snapshot.blocks.push_back(std::move(handle));",
        "recordLivePrefixCheckpointReady(&snapshot,stream,",
        "The event must be recorded after the payload handle is owned by the snapshot.");

    EXPECT_NE(compact_prepare.find("live_prefix_checkpoint_ready_.valid"), std::string::npos);
    EXPECT_NE(compact_prepare.find("waitForPendingLivePrefixCheckpointReady("), std::string::npos);
    expectNeedleBefore(
        compact_prepare,
        "waitForPendingLivePrefixCheckpointReady(",
        "joinPublishedLiveStateHandoffs(",
        "Forward replay must wait for async checkpoint source copies before later live-state handoffs.");

    expectNeedleBefore(
        compact_restore,
        "waitForPendingLivePrefixCheckpointReady(",
        "state_.kv_cache->truncateSequence(",
        "Restore must not truncate live state while an async checkpoint export is still reading it.");
    expectNeedleBefore(
        compact_restore,
        "waitForSnapshotReady(",
        "state_.kv_cache->truncateSequence(",
        "Restore must wait for snapshot payload readiness before importing device-resident checkpoint bytes.");
    expectNeedleBefore(
        compact_truncate,
        "waitForPendingLivePrefixCheckpointReady(",
        "state_.kv_cache->truncateSequence(",
        "Truncate is a live-state mutation and must wait for pending async checkpoint exports.");
}

TEST(Test__GpuWorkspaceAllocationPolicy, LivePrefixRestoreAndTruncatePublishEventBackedMutationHandoffs)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_header = removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto restore_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::restoreLivePrefixState(",
        "bool DeviceGraphOrchestrator::truncateLivePrefixState(");
    const auto truncate_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::truncateLivePrefixState(",
        "bool DeviceGraphOrchestrator::mtpSpecStatePublicationRequiresCapturedStage(");
    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
        "const float *DeviceGraphOrchestrator::getAllPositionLogits()");
    const auto probe_body = sliceBetween(
        source,
        "PrefixRuntimeStateSnapshot DeviceGraphOrchestrator::prefixStateProbe(",
        "void DeviceGraphOrchestrator::disablePrefixCacheForRunner");
    const auto payload_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixState(int seq_idx) const",
        "bool DeviceGraphOrchestrator::ensureLiveCheckpointStorage");
    const auto checkpoint_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixCheckpoint(",
        "bool DeviceGraphOrchestrator::restoreLivePrefixState");
    const auto device_publication_lifecycle_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");
    const auto record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordLivePrefixMutationReady(",
        "bool DeviceGraphOrchestrator::joinPublishedLiveStateHandoffs(");
    const auto event_preflight_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareLivePrefixMutationReadyEvent(",
        "bool DeviceGraphOrchestrator::recordLivePrefixMutationReady(");
    const auto published_join_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::joinPublishedLiveStateHandoffs(",
        "void DeviceGraphOrchestrator::clearPendingLivePrefixMutationReady()");
    const auto clear_prefix_mutation_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearPendingLivePrefixMutationReady()",
        "bool DeviceGraphOrchestrator::orderCheckpointMetadataPoolReuse(");
    const auto restored_transaction_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordRestoredDeviceResidentMTPTransaction(",
        "bool DeviceGraphOrchestrator::waitForDeviceResidentMTPTransaction(");
    const auto transaction_record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordDeviceResidentMTPTransactionMutation(",
        "bool DeviceGraphOrchestrator::recordRestoredDeviceResidentMTPTransaction(");
    const auto retire_transaction_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::retireDeviceResidentMTPTransaction()",
        "DeviceResidentMTPTransactionLease");
    const auto clear_logical_mailbox_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearDeviceResidentLogicalSequenceStateMailbox()",
        "void DeviceGraphOrchestrator::retireDeviceResidentMTPTransaction()");
    const auto prepare_publication_metadata_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
        "DeviceGraphOrchestrator::forwardReplayCacheObservations() const");
    const auto logical_state_writer_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateRowReuse(",
        "bool DeviceGraphOrchestrator::\n"
        "        recordDeviceResidentLogicalSequenceStateReadCompletion(");
    const auto reset_inference_body = sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override");

    const auto compact_restore = removeAsciiWhitespace(stripCommentsAndStringLiterals(restore_body));
    const auto compact_truncate = removeAsciiWhitespace(stripCommentsAndStringLiterals(truncate_body));
    const auto compact_sidecar = removeAsciiWhitespace(stripCommentsAndStringLiterals(sidecar_body));
    const auto compact_prepare = removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_probe = removeAsciiWhitespace(stripCommentsAndStringLiterals(probe_body));
    const auto compact_payload = removeAsciiWhitespace(stripCommentsAndStringLiterals(payload_body));
    const auto compact_checkpoint = removeAsciiWhitespace(stripCommentsAndStringLiterals(checkpoint_body));
    const auto compact_device_publication_lifecycle =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(
                device_publication_lifecycle_body));
    const auto compact_event_preflight =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(event_preflight_body));
    const auto compact_record = removeAsciiWhitespace(stripCommentsAndStringLiterals(record_body));
    const auto compact_published_join =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(published_join_body));
    const auto compact_clear_prefix_mutation =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(clear_prefix_mutation_body));
    const auto compact_restored_transaction =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(restored_transaction_body));
    const auto compact_transaction_record =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(transaction_record_body));
    const auto compact_retire_transaction =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(retire_transaction_body));
    const auto compact_clear_logical_mailbox =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(clear_logical_mailbox_body));
    const auto compact_prepare_publication_metadata =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(prepare_publication_metadata_body));
    const auto compact_logical_state_writer =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(logical_state_writer_body));
    const auto compact_reset_inference =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(reset_inference_body));

    EXPECT_NE(compact_header.find("PendingLivePrefixMutationReadyState"), std::string::npos);
    EXPECT_NE(compact_header.find("mutablePendingLivePrefixMutationReadyStatelive_prefix_mutation_ready_;"),
              std::string::npos);
    EXPECT_NE(
        compact_header.find(
            "recordLivePrefixMutationReady(void*producer_stream,constchar*producer_name,std::vector<PrefixPayloadReadLease>retained_payload_sources={},std::vector<std::shared_ptr<void>>retained_device_sources={})"),
              std::string::npos);
    EXPECT_NE(
        compact_header.find(
            "joinPublishedLiveStateHandoffs(void*consumer_stream,DeviceTimelineRoleconsumer_role,constchar*consumer_name)const"),
        std::string::npos);
    EXPECT_EQ(
        compact_header.find("waitForPendingLivePrefixMutationReady("),
        std::string::npos);
    EXPECT_EQ(
        compact_header.find(
            "waitForPendingLivePrefixMutationReadyForObservation("),
        std::string::npos);
    EXPECT_NE(compact_header.find("waitForPendingLiveGraphProducersBeforePrefixMutation(void*mutation_stream,constchar*mutation_name)"),
              std::string::npos);
    EXPECT_NE(compact_header.find(
                  "recordRestoredDeviceResidentMTPTransaction(void*producer_stream,constchar*producer_name)"),
              std::string::npos)
        << "GPU restore must advance the persistent shifted-cache transaction fence.";

    EXPECT_NE(compact_event_preflight.find("backend->createEvent("), std::string::npos)
        << "The completion event must exist before asynchronous restore payload reads begin.";
    EXPECT_NE(
        compact_record.find(
            "DeviceTimelinePoint::LivePrefixMutationReady"),
        std::string::npos);
    EXPECT_NE(compact_record.find(".publish("), std::string::npos);
    EXPECT_NE(compact_record.find("live_prefix_mutation_ready_"), std::string::npos);
    EXPECT_NE(compact_record.find("std::terminate()"), std::string::npos)
        << "A submitted restore payload may not outlive its owner when event publication fails.";
    EXPECT_NE(
        compact_published_join.find("enqueuePublishedWait("),
        std::string::npos);
    EXPECT_NE(
        compact_published_join.find(
            "if(consumes_publications){"),
        std::string::npos);
    EXPECT_NE(
        compact_published_join.find(
            "caseDeviceTimelineRole::DeviceGenerationController:"),
        std::string::npos)
        << "The captured generation parent takes authority from the externally "
           "scheduled transaction and must retire its one-shot publications.";
    EXPECT_NE(
        compact_published_join.find(
            "caseDeviceTimelineRole::TargetSampler:"),
        std::string::npos)
        << "The target sampler must observe restore/publication events without "
           "consuming the ownership needed by the following graph.";
    EXPECT_NE(
        compact_published_join.find(
            "clearPendingLivePrefixMutationReady();"),
        std::string::npos);
    EXPECT_NE(
        compact_clear_prefix_mutation.find(
            "ready.valid||!ready.retained_payload_sources.empty()||!ready.retained_device_sources.empty()"),
        std::string::npos)
        << "A valid prefix-mutation event must survive consumption even when "
           "the mutation owns no auxiliary payload aliases; otherwise the next "
           "prefix archive can observe live GPU state before its producer.";
    EXPECT_EQ(
        compact_published_join.find("producer_stream==consumer_stream"),
        std::string::npos)
        << "Durable publication joins must never depend on raw stream identity.";

    EXPECT_NE(compact_prepare.find("live_prefix_mutation_ready_.valid"), std::string::npos);
    EXPECT_NE(
        compact_sidecar.find(
            "joinPublishedLiveStateHandoffs("
            "sidecar_dynamic_stream,"
            "DeviceTimelineRole::MTPSidecarGraph,"),
        std::string::npos)
        << "The MTP sidecar must identify its role to the shared join API.";
    EXPECT_NE(
        compact_prepare.find(
            "joinPublishedLiveStateHandoffs("
            "execution_stream,"
            "DeviceTimelineRole::MainForwardGraph,"),
        std::string::npos)
        << "The main graph must identify its consuming role to the shared join API.";
    EXPECT_NE(
        compact_restore.find(
            "joinPublishedLiveStateHandoffs("
            "stream,DeviceTimelineRole::PrefixRestoreMutation,"),
        std::string::npos)
        << "Prefix restore must consume the old live-state timeline through the typed API.";
    EXPECT_NE(
        compact_truncate.find(
            "joinPublishedLiveStateHandoffs("
            "stream,DeviceTimelineRole::PrefixRestoreMutation,"),
        std::string::npos)
        << "Prefix truncate must consume the old live-state timeline through the typed API.";
    EXPECT_NE(compact_probe.find("waitForLiveInferenceStateReadyForObservation("), std::string::npos);
    EXPECT_NE(compact_payload.find("waitForLiveInferenceStateReadyForObservation("), std::string::npos);
    EXPECT_NE(compact_checkpoint.find("waitForLiveInferenceStateReadyForObservation("), std::string::npos);

    EXPECT_NE(compact_transaction_record.find(
                  "cache->deviceSequenceCachedTokenCountPtr(0)"),
              std::string::npos)
        << "The persistent transaction must point at each cache's canonical device counter.";
    EXPECT_NE(compact_restored_transaction.find(
                  "recordDeviceResidentMTPTransactionMutation("),
              std::string::npos)
        << "Restore ownership must be event-backed, not an untracked raw pointer.";
    EXPECT_EQ(compact_restored_transaction.find("get_cached_tokens"),
              std::string::npos)
        << "GPU restore must never reconstruct its shifted-cache boundary from a host mirror.";
    EXPECT_NE(compact_clear_logical_mailbox.find(
                  "device_resident_logical_sequence_state_mailbox_.clear()"),
              std::string::npos);
    EXPECT_EQ(compact_clear_logical_mailbox.find(
                  "retireDeviceResidentMTPTransaction"),
              std::string::npos)
        << "Retiring an old logical outcome must not destroy the request transaction.";
    const auto compact_submission = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(")));
    EXPECT_EQ(compact_prepare_publication_metadata.find(
                  "waitForDeviceResidentLogicalSequenceStateRowReuse("), std::string::npos);
    EXPECT_NE(compact_prepare_publication_metadata.find(
                  "GraphInitialSubmissionPolicy::MaterializeWithoutLaunch"), std::string::npos);
    const auto publication_writer = compact_submission.find("waitForDeviceResidentLogicalSequenceStateRowReuse(");
    ASSERT_NE(publication_writer, std::string::npos);
    EXPECT_LT(compact_submission.find("prepareDeviceResidentMTPSpecPublicationMetadata("), publication_writer);
    EXPECT_LT(compact_submission.find("waitForPendingAllPositionVerifierStateReady("), publication_writer);
    EXPECT_LT(compact_submission.find("consumeMTPRequestPenaltyPolicyOnDevice("), publication_writer);
    EXPECT_LT(publication_writer, compact_submission.find("executeMTPStatePublicationGraph("))
        << "Only the real submission opens the exclusive writer, after all fallible prelaunch prerequisites.";
    EXPECT_EQ(compact_prepare_publication_metadata.find(
                  "clearDeviceResidentLogicalSequenceStateMailbox()"),
              std::string::npos)
        << "Metadata preparation must not bypass the typed replacement transaction.";
    EXPECT_NE(compact_logical_state_writer.find(
                  "device_resident_logical_sequence_state_mailbox_.clear()"),
              std::string::npos)
        << "The exclusive writer transaction must retire the old mailbox after reader fan-in.";
    EXPECT_EQ(compact_prepare_publication_metadata.find(
                  "retireDeviceResidentMTPTransaction"),
              std::string::npos)
        << "Metadata preparation must preserve shifted-cache ownership through initial/suffix commits.";
    EXPECT_NE(compact_reset_inference.find(
                  "clearDeviceResidentLogicalSequenceStateMailbox()"),
              std::string::npos);
    EXPECT_NE(compact_reset_inference.find(
                  "retireDeviceResidentMTPTransaction()"),
              std::string::npos)
        << "Session teardown must retire the request-scoped transaction.";
    EXPECT_NE(compact_retire_transaction.find(
                  "device_resident_mtp_transaction_.reset()"),
              std::string::npos);
    EXPECT_EQ(countOccurrences(
                  compact_restore,
                  "recordRestoredDeviceResidentMTPTransaction("),
              3u)
        << "Logical, zero-token payload, and non-empty payload restores must all advance the transaction fence.";

    expectNeedleBefore(
        compact_restore,
        "joinPublishedLiveStateHandoffs(",
        "state_.kv_cache->truncateSequence(",
        "A restore must wait for any older async prefix mutation before overwriting live state.");
    expectNeedleBefore(
        compact_restore,
        "waitForPendingLiveGraphProducersBeforePrefixMutation(",
        "state_.kv_cache->truncateSequence(",
        "A restore must order after pending forward/verifier graph producers before overwriting KV/GDN state.");
    expectNeedleBefore(
        compact_restore,
        "prepareLivePrefixMutationReadyEvent(",
        "state_.kv_cache->truncateSequence(",
        "A restore must preflight its completion event before submitting asynchronous payload reads.");
    EXPECT_TRUE(llaminar2::test::hasOrderedPrefixCheckpointRestorePublication(restore_body))
        << "Every logical, zero-token and payload restore must mutate its live epoch, commit the typed completion callback, then publish its shifted-cache transaction.";
    expectNeedleBefore(
        compact_truncate,
        "joinPublishedLiveStateHandoffs(",
        "state_.kv_cache->truncateSequence(",
        "Truncate must wait for any older async prefix mutation before mutating live state.");
    expectNeedleBefore(
        compact_truncate,
        "waitForPendingLiveGraphProducersBeforePrefixMutation(",
        "state_.kv_cache->truncateSequence(",
        "Truncate must order after pending forward/verifier graph producers before mutating KV/GDN state.");
    expectNeedleBefore(
        compact_truncate,
        "handleLivePrefixReplayStateAfterMutation(",
        "recordLivePrefixMutationReady(",
        "Truncate readiness must be recorded after the live-state epoch changes.");
    EXPECT_NE(
        compact_device_publication_lifecycle.find(
            "recordAcceptedSpecPublicationReady("),
        std::string::npos);
    EXPECT_EQ(
        compact_device_publication_lifecycle.find(
            "recordLivePrefixMutationReady("),
        std::string::npos)
        << "Accepted-state publication and prefix mutation are distinct timeline producers.";
    expectNeedleBefore(
        compact_device_publication_lifecycle,
        "recordDeviceResidentLogicalSequenceStateMailbox(",
        "recordAcceptedSpecPublicationReady(",
        "Accepted-state readiness must be recorded after the logical mailbox publication.");
    expectNeedleBefore(
        compact_published_join,
        "DeviceTimelinePoint::AcceptedSpecPublicationReady",
        "DeviceTimelinePoint::LivePrefixMutationReady",
        "The shared typed join must queue accepted publication before prefix mutation.");
}

TEST(Test__GpuWorkspaceAllocationPolicy, PrefixRestoreClearsDiscardedTimelineTransientHandoffs)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto reset_body = sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override");
    const auto helper_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearLivePrefixRestoreTransientHandoffs(",
        "void DeviceGraphOrchestrator::setMTPAllPositionVerifierSyncDeferralEnabled(");
    const auto mtp_transaction_helper_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearMTPVerifierTransactionStateForBoundary(",
        "void DeviceGraphOrchestrator::clearLivePrefixRestoreTransientHandoffs(");
    const auto wait_helper_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLiveGraphProducersBeforePrefixMutation(",
        "void DeviceGraphOrchestrator::clearLivePrefixRestoreTransientHandoffs(");
    const auto mutation_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::handleLivePrefixReplayStateAfterMutation(",
        "PrefixCacheFingerprintResult DeviceGraphOrchestrator::buildCurrentPrefixFingerprint(");
    const auto compact_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(helper_body));
    const auto compact_mtp_transaction_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mtp_transaction_helper_body));
    const auto compact_reset =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(reset_body));
    const auto compact_wait_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(wait_helper_body));
    const auto compact_mutation =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mutation_body));

    EXPECT_NE(compact_wait_helper.find("PendingLogitsStreamRole::MainDecode"),
              std::string::npos);
    EXPECT_NE(compact_wait_helper.find("PendingLogitsStreamRole::MTPSidecar"),
              std::string::npos);
    EXPECT_NE(compact_wait_helper.find("PendingLogitsStreamRole::AllPositionVerifier"),
              std::string::npos);
    EXPECT_NE(compact_wait_helper.find("waitForPendingShiftedMTPKVReady("),
              std::string::npos);
    EXPECT_NE(compact_wait_helper.find("waitForPendingAllPositionVerifierStateReady("),
              std::string::npos);
    EXPECT_NE(compact_header.find("clearLivePrefixRestoreTransientHandoffs(constchar*reason)"),
              std::string::npos);
    EXPECT_NE(compact_header.find("clearMTPVerifierTransactionStateForBoundary(constchar*reason)"),
              std::string::npos);
    EXPECT_NE(compact_reset.find("clearMTPVerifierTransactionStateForBoundary(reset_reason)"),
              std::string::npos)
        << "Request reset must clear the same MTP verifier transaction owner as prefix restore.";
    EXPECT_NE(compact_helper.find("clearAllPendingLogitsStreams(clear_reason)"),
              std::string::npos)
        << "A restored snapshot must not inherit logits stream ownership from the abandoned timeline.";
    EXPECT_NE(compact_helper.find("clearPendingAllPositionVerifierStateReady()"),
              std::string::npos);
    EXPECT_NE(compact_helper.find("clearPendingAcceptedSpecPublicationReady()"),
              std::string::npos);
    EXPECT_NE(compact_helper.find("clearPendingLivePrefixCheckpointReady()"),
              std::string::npos);
    EXPECT_NE(compact_helper.find("shifted_mtp_kv_ready_.valid=false"),
              std::string::npos);
    EXPECT_NE(compact_helper.find("shifted_mtp_kv_ready_.producer_stream=nullptr"),
              std::string::npos);
    EXPECT_EQ(compact_helper.find("shifted_mtp_kv_ready_.event.reset()"),
              std::string::npos)
        << "Boundary cleanup invalidates timeline ownership but preserves the preallocated event.";
    EXPECT_NE(compact_helper.find("clearMTPVerifierTransactionStateForBoundary(clear_reason)"),
              std::string::npos)
        << "Prefix restore should clear MTP verifier transaction state through its first-class owner.";
    EXPECT_NE(compact_mtp_transaction_helper.find("pending_mtp_spec_verifier_input_plan_.reset()"),
              std::string::npos)
        << "Prefix restore must drop abandoned spec verifier input plans.";
    EXPECT_NE(compact_mtp_transaction_helper.find("pending_mtp_verifier_device_token_plan_.reset()"),
              std::string::npos);
    EXPECT_NE(compact_mtp_transaction_helper.find("materialized_mtp_verifier_device_token_row_={}"),
              std::string::npos);
    EXPECT_NE(compact_mtp_transaction_helper.find("mtp_publication_base_cache_snapshot_ready_=false"),
              std::string::npos)
        << "Prefix restore must not retain verifier publication base snapshots from the abandoned timeline.";
    EXPECT_NE(compact_mtp_transaction_helper.find("mtp_publication_base_cache_snapshot_request_count_=0"),
              std::string::npos);
    EXPECT_NE(compact_mtp_transaction_helper.find("request_batched_prefill_logits_row_count_=0"),
              std::string::npos);
    EXPECT_NE(compact_mtp_transaction_helper.find("setRowIndexedAllPositionLogitRows({})"),
              std::string::npos)
        << "Prefix restore must drop compact verifier row ownership from the abandoned timeline.";
    EXPECT_NE(compact_mtp_transaction_helper.find("setComputeRowIndexedAllPositionLogits(false,0)"),
              std::string::npos)
        << "A restored prefix checkpoint must not inherit row-indexed verifier logits mode.";
    EXPECT_NE(compact_mtp_transaction_helper.find("setComputeAllPositionLogits(false)"),
              std::string::npos)
        << "A restored prefix checkpoint resumes as ordinary decode, not an all-position verifier.";
    EXPECT_EQ(compact_helper.find("&& !compute_all_position_logits_"), std::string::npos)
        << "Restore cleanup must clear verifier mode even when restore happens while all-position mode is active.";
    EXPECT_NE(compact_helper.find(
                  "clearStochasticTargetSampleReadySlots(StochasticSampleReadyClearMode::PreserveVerifierConsumer)"),
              std::string::npos);
    EXPECT_NE(compact_helper.find(
                  "clearStochasticDraftSampleReadySlots(StochasticSampleReadyClearMode::PreserveVerifierConsumer)"),
              std::string::npos);
    EXPECT_NE(compact_helper.find("clearDeviceResidentLogicalSequenceStateMailbox()"),
              std::string::npos);

    expectNeedleBefore(
        compact_mutation,
        "clearLivePrefixRestoreTransientHandoffs(operation)",
        "recordLivePrefixMutation(reason,operation)",
        "Prefix restore must drop stale timeline handoffs before publishing the new live-state epoch.");
    EXPECT_NE(compact_mutation.find("reason==LivePrefixMutationReason::PrefixRestore"),
              std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, ROCmGDNVerifierRowsUseSerialDecodeEquivalentSnapshots)
{
    const auto source =
        readFile(repoRoot() / "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip");
    const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
    const auto grouped_helper = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool rocmGDN_chunk_forward_kernel_route(",
        "bool rocmGDN_chunk_forward(")));
    const auto grouped_batched_helper = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool rocmGDN_chunk_forward_batched_kernel_route(",
        "bool rocmGDN_chunk_forward_kernel_route(")));
    const auto public_route = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool rocmGDN_chunk_forward(",
        "bool rocmGDN_chunk_forward_effective(")));
    const auto effective_route = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        source,
        "bool rocmGDN_chunk_forward_effective(",
        "bool rocmGDN_short_conv1d(")));

    EXPECT_NE(compact.find("boolrocmGDN_chunk_forward_kernel_route("), std::string::npos)
        << "ROCm GDN should share one launch helper between normal and verifier-specific routes.";
    EXPECT_NE(public_route.find("rocmGDN_chunk_forward_kernel_route("), std::string::npos)
        << "MTP verifier chunks must use the grouped route instead of a hidden "
           "loop over single-row launches.";
    EXPECT_NE(effective_route.find("rocmGDN_chunk_forward_kernel_route("), std::string::npos)
        << "The effective-length route used by graph replay must share the grouped verifier path.";
    EXPECT_NE(grouped_helper.find("state_snapshots"), std::string::npos)
        << "Grouped verifier state snapshots must be produced inside the GPU route.";
    EXPECT_NE(grouped_helper.find("snapshot_stride_floats"), std::string::npos);
    EXPECT_NE(grouped_helper.find("device_effective_seq_len"), std::string::npos)
        << "Snapshot publication must be guarded by device-resident row metadata.";
    EXPECT_NE(grouped_batched_helper.find("!stream"), std::string::npos)
        << "Grouped verifier GDN must reject the device-default stream.";
    EXPECT_TRUE(
        grouped_batched_helper.find("static_cast<hipStream_t>(stream)") != std::string::npos ||
        grouped_batched_helper.find("(hipStream_t)stream") != std::string::npos)
        << "Grouped verifier GDN must run on the caller's explicit capture stream.";
    EXPECT_EQ(grouped_batched_helper.find("hipMemcpyAsync("), std::string::npos)
        << "Grouped verifier GDN snapshots must be written by kernels, not by "
           "ad hoc copy calls in the hot path.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GDNVerifierCaptureWorkspacesAreGraphRoleScoped)
{
    const auto gdn_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.h");
    const auto gdn_stage =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.cpp");
    const auto conv_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.h");
    const auto conv_stage =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.cpp");
    const auto qwen35 =
        readFile(repoRoot() / "src/v2/models/qwen35/Qwen35Graph.cpp");

    /*
     * Verifier-row snapshots are short-lived graph outputs.  Main all-position
     * verifier graphs and MTP sidecar graphs can have the same logical layer id,
     * so layer-only workspace keys let one graph overwrite another graph's
     * captured recurrent/conv state before publication consumes it.
     */
    for (const auto &header : {gdn_header, conv_header})
    {
        EXPECT_NE(header.find("std::string workspace_namespace"),
                  std::string::npos);
    }
    for (const auto &stage : {gdn_stage, conv_stage})
    {
        const auto stable_id = removeAsciiWhitespace(stripCommentsAndStringLiterals(
            sliceBetween(stage,
                         "std::string " +
                             std::string(stage.find("GDNRecurrenceStage") != std::string::npos
                                             ? "GDNRecurrenceStage"
                                             : "ShortConv1dStage") +
                             "::workspaceStableId() const",
                         "std::string " +
                             std::string(stage.find("GDNRecurrenceStage") != std::string::npos
                                             ? "GDNRecurrenceStage"
                                             : "ShortConv1dStage") +
                             "::speculativeStateSlotsBufferName() const")));
        EXPECT_NE(stable_id.find("params_.workspace_namespace"), std::string::npos);
        EXPECT_NE(stable_id.find("role_prefix+"), std::string::npos)
            << "Capture workspace ids must include the graph-role namespace.";
    }

    for (const auto &stage : {gdn_stage, conv_stage})
    {
        EXPECT_EQ(stage.find("device_value_uploaded"), std::string::npos);
        EXPECT_EQ(stage.find("host_effective_seq_len"), std::string::npos);
        EXPECT_EQ(stage.find("effective_seq_len_scalar"), std::string::npos)
            << "Padded GPU GDN replay must read request lengths from the "
               "persistent device request metadata allocation";
        EXPECT_NE(
            stage.find("request_seq_lens_device"),
            std::string::npos);
    }

    EXPECT_NE(qwen35.find("conv_params.workspace_namespace = workspace_namespace"),
              std::string::npos);
    EXPECT_NE(qwen35.find("rec_params.workspace_namespace = workspace_namespace"),
              std::string::npos);
}

/**
 * @brief Keep CPU and GPU GDN verifier snapshots under one workspace owner.
 *
 * Short-convolution and recurrence stages used to allocate private host vectors
 * whenever a CPU verifier graph had not been included in centralized workspace
 * discovery. That concealed an incomplete graph-family plan and gave the direct
 * merged-QKV path a different owner from the kernel binding. Every backend now
 * declares the slots through @c WorkspaceRequirements; an unbound speculative
 * stage is invalid and may not manufacture replacement storage.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GDNVerifierCaptureSlotsAreExclusivelyWorkspaceManaged)
{
    const auto root = repoRoot();
    const std::array<std::pair<std::string, std::filesystem::path>, 2> stages = {{
        {"GDNRecurrenceStage",
         root / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.cpp"},
        {"ShortConv1dStage",
         root / "src/v2/execution/compute_stages/stages/ShortConv1dStage.cpp"},
    }};

    for (const auto &[class_name, source_path] : stages)
    {
        const auto source = stripCommentsAndStringLiterals(readFile(source_path));
        const auto requirements = removeAsciiWhitespace(sliceBetween(
            source,
            "WorkspaceRequirements " + class_name + "::getWorkspaceRequirements(",
            "void " + class_name + "::bindWorkspace("));
        const auto binding = removeAsciiWhitespace(sliceBetween(
            source,
            "void " + class_name + "::bindKernelWorkspace()",
            "void " + class_name + "::clearKernelVerifierStateWorkspace()"));

        const size_t slot_declaration =
            requirements.find("speculativeStateSlotsBufferName()");
        const size_t cpu_return =
            requirements.find("if(!params_.device_id.is_gpu())returnreqs;");
        ASSERT_NE(slot_declaration, std::string::npos) << source_path;
        ASSERT_NE(cpu_return, std::string::npos) << source_path;
        EXPECT_LT(slot_declaration, cpu_return)
            << class_name << " must declare CPU verifier slots through the same "
                          << "workspace contract as GPU verifier slots";

        EXPECT_NE(
            binding.find(
                "bound_workspace_&&bound_workspace_->hasBuffer(speculativeStateSlotsBufferName())"),
            std::string::npos)
            << class_name << " must consume the exact manager-owned slot address";

        for (const char *forbidden : {
                 "newfloat[",
                 "std::make_unique",
                 "std::vector<",
                 ".resize(",
                 "malloc("})
        {
            EXPECT_EQ(binding.find(forbidden), std::string::npos)
                << class_name << " may not create private verifier storage via "
                << forbidden;
        }
    }

    const std::array<std::filesystem::path, 2> headers = {
        root / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.h",
        root / "src/v2/execution/compute_stages/stages/ShortConv1dStage.h",
    };
    for (const auto &header_path : headers)
    {
        const auto header = stripCommentsAndStringLiterals(readFile(header_path));
        EXPECT_EQ(header.find("host_verifier_state_slots"), std::string::npos)
            << header_path << " may not own a hidden verifier-slot container";
        EXPECT_EQ(header.find("host_verifier_state_slot_capacity"), std::string::npos)
            << header_path << " may not track capacity outside the workspace plan";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, ResidentGroupedOutcomeControlIsDeviceAuthoritative)
{
    const auto runner_api = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto orchestrator = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto descriptor = sliceBetween(
        runner_api,
        "struct DeviceStochasticBatchOutcomeRequest",
        "struct DeviceMTPVerifierInputBatchRequest");
    const auto reducer = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::verifyStochasticDistributionsBatchOutcomeOnDeviceCommon(",
        "bool DeviceGraphOrchestrator::forward_batch(");
    const auto greedy_outcome = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDeviceResident(",
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionRequestBatchOutcomesOnDeviceResident(");

    EXPECT_EQ(
        descriptor.find("leading_committed_output_count"),
        std::string::npos)
        << "Resident stochastic descriptors must not expose a host mirror of "
           "transaction carry; DeviceGenerationControlIndex is authoritative.";
    EXPECT_EQ(
        reducer.find("max_state_commit_rows_device"),
        std::string::npos)
        << "The resident reducer must read its commit budget from the complete "
           "device generation controller, not a separately threaded pointer.";
    EXPECT_EQ(
        reducer.find("leading_committed_output_count"),
        std::string::npos)
        << "The resident reducer must not accept, validate, or log a host carry scalar.";
    EXPECT_NE(
        reducer.find(
            "enqueueSummarizeSpeculativeVerifyBatchDeviceGenerationControls("),
        std::string::npos)
        << "Every resident summary mode must consume the device generation controller.";
    EXPECT_EQ(
        reducer.find("enqueueSummarizeGreedySpeculativeVerifyBatch("),
        std::string::npos)
        << "The host-control summary API is not a valid resident production route.";
    EXPECT_EQ(
        reducer.find("consumeDeviceGenerationStateReady("),
        std::string::npos)
        << "Verifier preparation, not a sampling-specific reducer, must own "
           "the controller handoff.";
    EXPECT_EQ(
        reducer.find("enqueuePrepareDeviceGenerationTransactionBudget("),
        std::string::npos)
        << "The transaction budget must be prepared before the common reducer.";

    EXPECT_NE(
        greedy_outcome.find(
            "out_handle->device_generation_controller_owned = true"),
        std::string::npos)
        << "Greedy and stochastic grouped outcomes must return the same "
           "controller-owned publication contract.";
    EXPECT_EQ(
        greedy_outcome.find("deviceToHost"),
        std::string::npos);
    EXPECT_EQ(
        greedy_outcome.find("synchronize"),
        std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, TerminalDeviceGenerationBridgeIsSingleAndPreallocated)
{
    const auto orchestrator = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto rank_orchestrator = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    const auto terminal_bridge = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::finishDeviceResidentGeneration(",
        "bool DeviceGraphOrchestrator::joinPriorDeviceWorkForRequestStateReset(");
    const auto rank_bridge = sliceBetween(
        rank_orchestrator,
        "bool RankOrchestrator::finishDeviceResidentGeneration(",
        "bool RankOrchestrator::verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(");

    EXPECT_NE(
        terminal_bridge.find("consumeDeviceGenerationStateReady("),
        std::string::npos)
        << "Terminal D2H must consume the exact final controller publication.";
    EXPECT_NE(
        terminal_bridge.find("DeviceTimelineRole::HostResultBridge"),
        std::string::npos);
    EXPECT_EQ(
        countOccurrences(terminal_bridge, "deviceToHostOnStream("),
        2u)
        << "Response tokens and controller words must be queued together.";
    EXPECT_EQ(
        countOccurrences(terminal_bridge, "synchronizeStream("),
        0u)
        << "Terminal materialization must not drain an execution stream.";
    EXPECT_EQ(
        countOccurrences(terminal_bridge, "recordEvent("),
        1u)
        << "The terminal copies must publish one exact completion event.";
    EXPECT_EQ(
        countOccurrences(terminal_bridge, "waitForEvent("),
        1u)
        << "The sole terminal host boundary waits only for its own result event.";
    const auto production_terminal_bridge = sliceBetween(
        terminal_bridge,
        "bool DeviceGraphOrchestrator::finishDeviceResidentGeneration(",
        "const bool terminal_transaction_diagnostic_requested");
    EXPECT_EQ(
        production_terminal_bridge.find("deviceToHostFast("),
        std::string::npos)
        << "The mandatory terminal result bridge may queue only its two "
           "preallocated copies and one event wait; opt-in post-terminal "
           "diagnostics are outside this production boundary.";
    EXPECT_NE(
        terminal_bridge.find(
            "DebugEnv::isTruthyEnv(\n"
            "                \"LLAMINAR_MTP_TERMINAL_TRANSACTION_DIAGNOSTICS\")"),
        std::string::npos)
        << "Any additional terminal readback must remain explicitly diagnostic.";
    EXPECT_EQ(
        terminal_bridge.find("createStream("),
        std::string::npos)
        << "The terminal path must reuse its initialization-owned result stream.";
    EXPECT_EQ(
        terminal_bridge.find("allocatePinned("),
        std::string::npos)
        << "Pinned result storage must be allocated before inference.";
    EXPECT_NE(
        terminal_bridge.find(
            "device_generation_storage_.active_request_count = 0"),
        std::string::npos)
        << "Only successful terminal validation may release request admission.";
    EXPECT_EQ(
        terminal_bridge.find("handleLivePrefixReplayStateAfterMutation("),
        std::string::npos)
        << "The terminal bridge is a result observer. The captured parent graph "
           "already committed live state, so host terminal parsing must not "
           "invent a second mutation or retire the final device mailbox.";

    EXPECT_NE(
        rank_bridge.find("finishDeviceResidentGeneration("),
        std::string::npos);
    EXPECT_NE(
        rank_bridge.find("participant_results[participant_index].requests !="),
        std::string::npos)
        << "Mirrored participants must prove identical terminal ledgers.";
    EXPECT_NE(
        rank_bridge.find("describeTerminalLedgerMismatch("),
        std::string::npos)
        << "A mirrored-ledger failure must identify its first token or control "
           "difference rather than emitting an opaque struct mismatch.";
    EXPECT_EQ(
        rank_bridge.find("collective"),
        std::string::npos)
        << "Terminal validation must not add a tiny rank collective.";
}

namespace
{
    /**
     * @brief Isolate one complete definition without borrowing following methods.
     * @param source Complete production or adversarial source with preserved lexical context.
     * @param signature Exact function prefix ending at its opening parameter parenthesis.
     * @return The complete definition, or empty for a missing/declaration/malformed match.
     * @details Strip the whole source before finding the executable signature so
     * comments and quoted signatures cannot masquerade as definitions. Require
     * matching parameter parentheses followed by the actual opening body brace;
     * a forward declaration cannot borrow a later method's body. The target has
     * no trailing qualifier, so any intervening executable token is rejected.
     */
    std::string generationPublicationDefinition(const std::string &source,
                                               const std::string &signature)
    {
        if (signature.empty() || signature.back() != '(') return {};
        const auto executable = stripCommentsAndStringLiterals(source);
        if (executable.size() != source.size()) return {};
        const auto begin = executable.find(signature);
        if (begin == std::string::npos) return {};
        const auto parameters = begin + signature.size() - 1;
        size_t parameter_depth = 0;
        size_t parameter_end = std::string::npos;
        for (size_t pos = parameters; pos < executable.size(); ++pos)
        {
            const char token = executable[pos];
            if (token == '(') ++parameter_depth;
            else if (token == ')' && --parameter_depth == 0)
            {
                parameter_end = pos;
                break;
            }
            else if (token == ';' || token == '{' || token == '}') return {};
        }
        if (parameter_end == std::string::npos) return {};
        auto open = parameter_end + 1;
        while (open < executable.size() &&
               std::isspace(static_cast<unsigned char>(executable[open]))) ++open;
        if (open == executable.size() || executable[open] != '{') return {};
        size_t depth = 0;
        for (size_t pos = open; pos < executable.size(); ++pos)
        {
            if (executable[pos] == '{') ++depth;
            else if (executable[pos] == '}' && --depth == 0)
                return source.substr(begin, pos - begin + 1);
        }
        return {};
    }

    /**
     * @brief Authenticate the three exact setup writes and their arena publication.
     * @param definition Only initializeAndPublishDeviceGenerationStorageOnStream.
     * @return False for missing/foreign/duplicate writes or missing producer publication.
     */
    bool hasGenerationSetupArenaPublication(const std::string &definition)
    {
        const auto body = removeAsciiWhitespace(stripCommentsAndStringLiterals(definition));
        if (countOccurrences(body, "backend->memset(") != 3 ||
            countOccurrences(body, "publishDeviceGenerationArenaState(") != 1 ||
            body.find("hostToDevice") != std::string::npos ||
            body.find("synchronize") != std::string::npos)
            return false;
        for (const auto *write : {
            "backend->memset(device_generation_storage_.response_tokens_device,0xFF,response_bytes,state_.device_id.gpu_ordinal(),producer_stream)",
            "backend->memset(device_generation_storage_.control_device,0,control_bytes,state_.device_id.gpu_ordinal(),producer_stream)",
            "backend->memset(device_generation_storage_.dispatch_tickets_device,0,dispatch_ticket_bytes,state_.device_id.gpu_ordinal(),producer_stream)"})
            if (countOccurrences(body, write) != 1) return false;
        const auto publication = body.find("publishDeviceGenerationArenaState(producer_stream,");
        return publication != std::string::npos &&
            body.rfind("backend->memset(") < publication;
    }
}

/**
 * @brief Keep the generation ledger and graph frontier on one producer edge.
 *
 * DeviceGenerationStateReady is both an exclusive lifecycle token and an
 * ordering edge. The captured publication graph independently validates its
 * arena inputs, so publishing only the private token would leave the graph
 * frontier observing stale host authority. Setup also initializes the full
 * persistent storage on device to allocate completion events before admission.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DeviceGenerationPublicationIncludesArenaAuthority)
{
    const auto orchestrator = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto setup = generationPublicationDefinition(
        orchestrator,
        "bool DeviceGraphOrchestrator::initializeAndPublishDeviceGenerationStorageOnStream(");
    const auto arena_publication = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::publishDeviceGenerationArenaState(",
        "bool DeviceGraphOrchestrator::materializePendingMTPVerifierInputTokensOnDevice(");
    const auto lifecycle_publication = sliceBetween(
        orchestrator,
        "bool DeviceGraphOrchestrator::publishDeviceGenerationStateReady(",
        "bool DeviceGraphOrchestrator::consumeDeviceGenerationStateReady(");

    ASSERT_FALSE(setup.empty());
    EXPECT_TRUE(hasGenerationSetupArenaPublication(setup))
        << "Setup must initialize the response ledger, controller, and dispatch ticket directly on device.";
    EXPECT_NE(
        setup.find("publishDeviceGenerationArenaState("),
        std::string::npos);
    EXPECT_EQ(setup.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(setup.find("synchronize"), std::string::npos);

    EXPECT_EQ(
        countOccurrences(
            arena_publication,
            "publishPreparedArenaGraphInput("),
        4u)
        << "The three generation owners and the explicitly enabled diagnostic bank share the producer event.";
    const auto compact_publication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(arena_publication));
    EXPECT_NE(compact_publication.find(
        "if(mtp_depth_transaction_trace_dev_&&!publishPreparedArenaGraphInput("
        "BufferId::MTP_FIRST_TRANSACTION_DIAGNOSTIC,mtp_depth_transaction_trace_dev_,"
        "producer_stream,state_.device_id,producer))returnfalse;"), std::string::npos)
        << "The fourth publication is only the typed diagnostic bank on its exact producer stream.";
    EXPECT_NE(
        arena_publication.find("BufferId::MTP_GENERATION_RESPONSE_TOKENS"),
        std::string::npos);
    EXPECT_NE(
        arena_publication.find("BufferId::MTP_GENERATION_CONTROL"),
        std::string::npos);
    EXPECT_NE(
        arena_publication.find(
            "BufferId::MTP_GENERATION_DISPATCH_TICKETS"),
        std::string::npos);

    const size_t arena_edge = lifecycle_publication.find(
        "publishDeviceGenerationArenaState(");
    const size_t lifecycle_edge = lifecycle_publication.find(
        "DeviceTimelinePoint::DeviceGenerationStateReady");
    ASSERT_NE(arena_edge, std::string::npos);
    ASSERT_NE(lifecycle_edge, std::string::npos);
    EXPECT_LT(arena_edge, lifecycle_edge)
        << "The private readiness token cannot outrun arena authority.";
}

/**
 * @brief Prove definition isolation does not excuse missing or foreign authority.
 * Adjacent reset helpers are legal; their writes/publications must neither count
 * as setup work nor repair an omitted setup producer.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DeviceGenerationPublicationDefinitionRejectsMissingAuthority)
{
    const auto source = readFile(repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const std::string signature =
        "bool DeviceGraphOrchestrator::initializeAndPublishDeviceGenerationStorageOnStream(";
    const auto setup = generationPublicationDefinition(source, signature);
    ASSERT_TRUE(hasGenerationSetupArenaPublication(setup));
    const auto replace = [](std::string text, const std::string &before,
                            const std::string &after) {
        const auto pos = text.find(before);
        EXPECT_NE(pos, std::string::npos);
        if (pos != std::string::npos) text.replace(pos, before.size(), after);
        return text;
    };
    const auto missing = replace(setup, "publishDeviceGenerationArenaState(",
                                 "publishUnrelatedState(");
    EXPECT_FALSE(hasGenerationSetupArenaPublication(missing));
    EXPECT_FALSE(hasGenerationSetupArenaPublication(generationPublicationDefinition(
        missing + "\nbool adjacent() { publishDeviceGenerationArenaState(producer_stream, 0); }",
        signature)));
    EXPECT_FALSE(hasGenerationSetupArenaPublication(replace(setup,
        "device_generation_storage_.control_device,",
        "device_generation_storage_.response_tokens_device,")));
    EXPECT_FALSE(hasGenerationSetupArenaPublication(replace(setup,
        "dispatch_ticket_bytes,", "control_bytes,")));
    EXPECT_FALSE(hasGenerationSetupArenaPublication(replace(setup,
        "state_.device_id.gpu_ordinal(),", "foreign_device.gpu_ordinal(),")));
    EXPECT_FALSE(hasGenerationSetupArenaPublication(replace(setup,
        "producer_stream) ||", "foreign_stream) ||")));
    EXPECT_EQ(generationPublicationDefinition(setup, signature), setup);
    EXPECT_EQ(generationPublicationDefinition(setup +
        "\nbool adjacent() { backend->memset(other, 0, bytes, device, stream); }", signature), setup);
    const auto quoted_braces = replace(setup, "{",
        "{ /* } */ const char *diagnostic_brace = \"}\";");
    EXPECT_TRUE(hasGenerationSetupArenaPublication(
        generationPublicationDefinition(quoted_braces, signature)));
    EXPECT_TRUE(generationPublicationDefinition("bool other() {}", signature).empty());
    EXPECT_TRUE(generationPublicationDefinition(setup.substr(0, setup.size() - 1), signature).empty());
    const auto commented = "/* " + stripCommentsAndStringLiterals(setup) + " */\n";
    EXPECT_TRUE(generationPublicationDefinition(commented + "bool adjacent() {}", signature).empty());
    EXPECT_EQ(generationPublicationDefinition(commented + setup, signature), setup);
    const auto quoted_signature = "const char *example = \"" + signature + "\";\n";
    EXPECT_TRUE(generationPublicationDefinition(quoted_signature + "bool adjacent() {}", signature).empty());
    EXPECT_EQ(generationPublicationDefinition(quoted_signature + setup, signature), setup);
    const auto declaration = signature + "void *producer_stream, const char *reason);\n";
    EXPECT_TRUE(generationPublicationDefinition(declaration + "bool adjacent() {}", signature).empty());
    EXPECT_TRUE(generationPublicationDefinition(declaration + setup, signature).empty());
    EXPECT_TRUE(generationPublicationDefinition(signature +
        "void *producer_stream) unrelated_token { return true; }", signature).empty());
    EXPECT_TRUE(generationPublicationDefinition(signature +
        "void *producer_stream; bool adjacent() {}", signature).empty());
}

/**
 * @brief Bound diagnostic readback to one authenticated terminal caller.
 *
 * The ordinary result retains its two copies and one wait. An explicitly
 * enabled finite trace needs a subsequent copy because the authenticated
 * terminal transaction count determines its live extent. The diagnostic bank
 * never becomes a host execution-state mirror or an inference synchronization.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, MTPDepthTraceTerminalReadbackHasSingleOwner)
{
    const auto source = readFile(repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const std::string name = "observeMTPDepthTransactionTraceTerminal(";
    const auto helper = generationPublicationDefinition(source,
        "bool DeviceGraphOrchestrator::" + name);
    const auto terminal = generationPublicationDefinition(source,
        "bool DeviceGraphOrchestrator::finishDeviceResidentGenerationImpl(");
    ASSERT_FALSE(helper.empty());
    ASSERT_FALSE(terminal.empty());
    const auto wrapper = generationPublicationDefinition(source,
        "bool DeviceGraphOrchestrator::finishDeviceResidentGeneration(");
    ASSERT_FALSE(wrapper.empty());
    EXPECT_EQ(countOccurrences(wrapper, "finishDeviceResidentGenerationImpl("), 1u);
    EXPECT_EQ(countOccurrences(wrapper, "waitForEvent("), 0u);
    EXPECT_EQ(countOccurrences(wrapper, "deviceToHostOnStream("), 0u);
    EXPECT_EQ(countOccurrences(wrapper, name), 0u);
    EXPECT_EQ(countOccurrences(terminal, "waitForEvent("), 1u)
        << "Only the original terminal result event may block in this owner.";

    EXPECT_EQ(countOccurrences(source, name), 2u)
        << "Only the definition and one terminal call may reference the diagnostic bridge.";
    EXPECT_EQ(countOccurrences(terminal, name), 1u);
    const auto authentication = terminal.find("validateDeviceGenerationTerminal(");
    const auto observation = terminal.find(name);
    ASSERT_NE(authentication, std::string::npos);
    ASSERT_NE(observation, std::string::npos);
    EXPECT_LT(authentication, observation);
    const auto body = removeAsciiWhitespace(stripCommentsAndStringLiterals(helper));
    EXPECT_NE(body.find("if(!mtp_depth_transaction_trace_dev_)returntrue;"), std::string::npos);
    EXPECT_NE(body.find("!result_stream"), std::string::npos);
    EXPECT_NE(body.find("validMTPDepthTransactionTraceAdmission("), std::string::npos);
    EXPECT_NE(body.find("mtpDepthTransactionTraceBytes(records)"), std::string::npos);
    EXPECT_NE(body.find("mtp_depth_transaction_trace_dev_,bytes,state_.device_id.gpu_ordinal(),result_stream)"),
        std::string::npos);
    EXPECT_NE(body.find("sizeof(sampling_math::MTP2CalibrationTail),state_.device_id.gpu_ordinal(),result_stream)"),
        std::string::npos);
    EXPECT_EQ(countOccurrences(body, "deviceToHostOnStream("), 2u);
    EXPECT_EQ(countOccurrences(body, "recordEvent("), 1u);
    EXPECT_EQ(countOccurrences(body, "waitForEvent("), 1u);
    for (const auto *forbidden : {"hostToDevice", "createStream(", "synchronizeStream(", "backend->allocate("})
        EXPECT_EQ(body.find(forbidden), std::string::npos) << forbidden;
}

/**
 * @brief Keep controller reset legal after a verifier borrows then fails.
 *
 * Published and borrowed are distinct lifecycle phases. Reset must join either
 * exact frontier with events; treating both as `valid == false` recreates the
 * teardown abort that hid the original heterogeneous verifier-pairing defect.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DeviceGenerationResetRetiresTypedPublishedOrBorrowedFrontier)
{
    const auto root = repoRoot();
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto state = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            header,
            "struct PendingDeviceGenerationStateReadyState",
            "struct PendingRequestInputReuseReadyState")));
    const auto consume = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::consumeDeviceGenerationStateReady(",
            "retireDeviceGenerationStateForRequestReset(")));
    const auto retirement = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "retireDeviceGenerationStateForRequestReset(",
            "DeviceGraphOrchestrator::deviceGenerationExecutionPolicy(")));
    const auto terminal = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::finishDeviceResidentGeneration(",
            "bool DeviceGraphOrchestrator::joinPriorDeviceWorkForRequestStateReset(")));

    EXPECT_NE(state.find("DeviceGenerationStateHandoffhandoff"),
              std::string::npos);
    EXPECT_EQ(state.find("boolvalid"), std::string::npos)
        << "A boolean cannot distinguish published from borrowed ownership.";
    EXPECT_NE(consume.find("ready.handoff.borrow("), std::string::npos);
    EXPECT_NE(retirement.find("ready.handoff.retireForReset("),
              std::string::npos);
    EXPECT_NE(
        retirement.find(
            "phase==DeviceGenerationStateHandoffPhase::Borrowed"),
        std::string::npos)
        << "A failed borrower must publish its exact stream frontier before reset.";
    EXPECT_NE(terminal.find("handoff.retireAfterHostCompletion("),
              std::string::npos)
        << "The terminal D2H observer must close its borrow after the event wait.";
    EXPECT_EQ(retirement.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(retirement.find("synchronizeDevice("), std::string::npos);
}

/**
 * @brief Prove HIP scheduling observes decisions without importing state.
 *
 * HIP cannot encode the outer dynamic-depth loop as conditional graph nodes.
 * Its host scheduler may therefore observe one immutable dispatch ticket, but
 * the ticket copy must remain the only intermediate D2H operation. The device
 * publishes the ticket, the host authenticates lifecycle and rank agreement,
 * and every retained graph fragment is submitted on the exact scheduler stream
 * before another ticket is observed. No compact outcome, cache state, response
 * row, or controller row may cross this boundary.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     HostedGenerationSchedulerObservesOnlyAuthenticatedTickets)
{
    const auto root = repoRoot();
    const auto device_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto rank_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");

    const auto ticket_submission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            device_source,
            "enqueueDeviceGenerationDispatchTicketObservation()",
            "bool DeviceGraphOrchestrator::observeDeviceGenerationDispatchTicket(")));
    const auto ticket_observation = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            device_source,
            "bool DeviceGraphOrchestrator::observeDeviceGenerationDispatchTicket(",
            "submitHostScheduledDeviceGenerationAdvance(")));
    const auto branch_submission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            device_source,
            "bool DeviceGraphOrchestrator::beginHostScheduledDeviceGenerationAdvance(",
            "bool DeviceGraphOrchestrator::launchDeviceResidentGeneration(")));
    const auto rank_observation = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            rank_source,
            "bool RankOrchestrator::observeDeviceGenerationDispatchTicket(",
            "bool RankOrchestrator::submitHostScheduledDeviceGenerationAdvance(")));
    const auto raw_rank_submission = sliceBetween(
        rank_source,
        "bool RankOrchestrator::submitHostScheduledDeviceGenerationAdvance(",
        "bool RankOrchestrator::launchDeviceResidentGeneration(");
    const auto rank_submission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(raw_rank_submission));

    const size_t graph_launch = ticket_submission.find("launchOnStream(");
    const size_t ticket_copy =
        ticket_submission.find("deviceToHostOnStream(");
    const size_t event_publish = ticket_submission.find("recordEvent(");
    ASSERT_NE(graph_launch, std::string::npos);
    ASSERT_NE(ticket_copy, std::string::npos);
    ASSERT_NE(event_publish, std::string::npos);
    EXPECT_LT(graph_launch, ticket_copy);
    EXPECT_LT(ticket_copy, event_publish);
    EXPECT_EQ(
        countOccurrences(ticket_submission, "deviceToHostOnStream("),
        1u)
        << "One immutable dispatch ticket is the only hosted-loop D2H payload.";
    EXPECT_NE(
        ticket_submission.find(
            "sizeof(sampling_math::DeviceGenerationDispatchTicket)"),
        std::string::npos);

    EXPECT_EQ(countOccurrences(ticket_observation, "waitForEvent("), 1u);
    // Authentication belongs to the typed cursor. Verify the observer delegates
    // before accepting a ticket, then inspect that canonical method rather than
    // requiring a second handwritten expression in the GPU orchestration layer.
    const auto hosted_cursor_source = readFile(root /
        "src/v2/execution/mtp/HostedDeviceGenerationLifecycle.h");
    const auto typed_ticket_authentication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(hosted_cursor_source,
            "        [[nodiscard]] bool acceptsTicket(",
            "        /** @return Whether a new ticket observation may be submitted. */")));
    const auto typed_ticket_ordinal = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(hosted_cursor_source,
            "        [[nodiscard]] bool acceptsTicketOrdinal(",
            "        [[nodiscard]] bool acceptsTicket(")));
    const auto typed_continuation_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(hosted_cursor_source,
            "        [[nodiscard]] bool armContinuationAdmission(",
            "        /** @return Whether the next observation must read the native admission ticket directly. */")));
    EXPECT_NE(ticket_observation.find("hosted_device_generation_cursor_.acceptsTicket(ticket,"),
        std::string::npos);
    EXPECT_NE(typed_ticket_authentication.find("ticket.matchesLifecycle(session_epoch,workspace_generation)"),
        std::string::npos);
    EXPECT_NE(typed_ticket_authentication.find("acceptsTicketOrdinal(ticket.transaction_count)"),
        std::string::npos);
    EXPECT_NE(typed_ticket_ordinal.find("admission_ticket_pending_?ordinal==0:"), std::string::npos);
    EXPECT_NE(typed_ticket_ordinal.find("ordinal==last_transaction_count_+1"), std::string::npos);
    EXPECT_NE(typed_continuation_admission.find("kind!=sampling_math::DeviceGenerationAdmissionKind::ContinueResponse"),
        std::string::npos);
    EXPECT_NE(typed_ticket_authentication.find("ticket.complete==0&&ticket.maintenance_due==0&&ticket.committed_output_tokens==0"),
        std::string::npos);
    EXPECT_NE(
        branch_submission.find("ticket.hasSameDispatchDecision("),
        std::string::npos);
    EXPECT_NE(
        branch_submission.find(
            "static_cast<size_t>(ticket.next_draft_depth)"),
        std::string::npos)
        << "The device-owned dynamic controller must select the retained branch.";
    EXPECT_NE(branch_submission.find("launchOnStream("), std::string::npos);
    EXPECT_EQ(branch_submission.find("waitForEvent("), std::string::npos)
        << "Submitting a captured transaction is asynchronous.";

    EXPECT_NE(
        rank_observation.find("authoritative.hasSameDispatchDecision("),
        std::string::npos)
        << "Every participant must publish the same scheduling decision.";
    EXPECT_NE(
        rank_submission.find(
            "submitHostScheduledDeviceGenerationAdvance(rank_hosted_device_generation_tickets_[participant_index])"),
        std::string::npos)
        << "Every participant must submit its complete authenticated branch before the next ticket wait.";
    EXPECT_EQ(
        rank_submission.find(
            "submitHostScheduledDeviceGenerationFragment("),
        std::string::npos)
        << "The rank layer must not fan out and join once per semantic fragment.";
    EXPECT_EQ(
        rank_submission.find(
            "beginHostScheduledDeviceGenerationAdvance("),
        std::string::npos)
        << "Branch admission belongs to the participant-local transaction bundle.";
    EXPECT_EQ(
        rank_submission.find(
            "finishHostScheduledDeviceGenerationAdvance("),
        std::string::npos)
        << "Branch completion belongs to the participant-local transaction bundle.";
    EXPECT_NE(
        raw_rank_submission.find(
            "rank_hosted_transaction_bundle_submissions"),
        std::string::npos)
        << "PerfStats must prove that one rank fan-out submitted the complete transaction.";

    const std::array<const char *, 8> forbidden = {
        "hostToDevice",
        "materializeDeviceSpeculativeOutcomesForHostResponse(",
        "copyDeviceSpeculativeOutcomesToHostForDiagnostics(",
        "synchronizeStream(",
        "synchronizeDevice(",
        "cudaStreamSynchronize(",
        "hipStreamSynchronize(",
        "GraphReplayPlanPolicy::AllowSegmented"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(ticket_submission.find(needle), std::string::npos);
        EXPECT_EQ(ticket_observation.find(needle), std::string::npos);
        EXPECT_EQ(branch_submission.find(needle), std::string::npos);
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, ScalarStochasticMTPRemainsDeviceResidentUntilTerminalResult)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto body = sliceBetween(
        source,
        "if (stochastic_verify && grouped_outcome_device_resident_publication)",
        "if (!stochastic_verify && grouped_outcome_device_resident_publication)");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(body));

    const size_t resident_verify = compact.find(
        "verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(");
    const size_t direct_publish = compact.find(
        "publishAcceptedMTPSpecStateBatchFromDeviceOutcome(", resident_verify);
    const size_t terminal_generation = compact.find(
        "completeDeviceResidentGeneration(publication_request,"
        "DeviceGenerationSamplingMode::Stochastic",
        direct_publish);
    ASSERT_NE(resident_verify, std::string::npos);
    ASSERT_NE(direct_publish, std::string::npos);
    ASSERT_NE(terminal_generation, std::string::npos);
    EXPECT_LT(resident_verify, direct_publish);
    EXPECT_LT(direct_publish, terminal_generation);
    EXPECT_NE(
        compact.find("device_generation_controller_owned", direct_publish),
        std::string::npos)
        << "The terminal graph may run only while the device controller owns the transaction.";

    const std::array<const char *, 6> forbidden = {
        "materializeDeviceSpeculativeOutcomesForHostResponse(",
        "copyDeviceSpeculativeOutcomesToHostForDiagnostics(",
        "deviceToHost",
        "synchronizeStream(",
        "synchronizeDevice(",
        "GraphReplayPlanPolicy::AllowSegmented"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(compact.find(needle), std::string::npos)
            << "Scalar stochastic MTP contains a forbidden intermediate host boundary: "
            << needle;
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPStochasticAllPositionPathKeepsCompactBonusUntilProcessedBonusGate)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto body = sliceBetween(
        source,
        "if (stochastic_verify && grouped_outcome_device_resident_publication)",
        "if (!stochastic_verify && grouped_outcome_device_resident_publication)");
    const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(body));

    /*
     * The served stochastic stream must build every target row plus the bonus
     * row in one captured target-preparation graph.  The final row count is
     * therefore compare_rows + 1, while bonus_row names the last compact slot
     * consumed by the outcome graph.  Neither the retired eager row builder nor
     * the non-equivalent processed-logit bonus sampler may re-enter this path.
     */
    EXPECT_NE(compact.find("constintbonus_row=compare_rows;"),
              std::string::npos);
    EXPECT_NE(compact.find(
                  "buildCapturedStochasticVerifierTargetDistributions(compare_rows+1,"),
              std::string::npos)
        << "Production stochastic MTP must capture the compact target+bonus "
           "row transaction as one strict device graph.";
    EXPECT_NE(compact.find("request.bonus_target_slot=bonus_row;"),
              std::string::npos)
        << "The compact bonus slot must remain part of the device verifier request.";
    EXPECT_EQ(compact.find("buildStochasticProcessedLogitRowsOnDevice("),
              std::string::npos)
        << "Processed-logit bonus rows are not a production replacement for "
           "compact target+bonus distributions yet.";
    EXPECT_EQ(compact.find("SampleProcessedLogitsF32DeviceIfSpeculativeBatchNeedsBonus"),
              std::string::npos)
        << "Lazy processed bonus sampling must stay out of the served path "
           "until sampler-trajectory parity proves it is equivalent.";
    EXPECT_EQ(compact.find("buildStochasticDistributionsOnDevice("),
              std::string::npos)
        << "The served verifier transaction must not escape the captured "
           "target-preparation graph through the retired eager row builder.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, RequestBatchStochasticOutcomeDiagnosticProbeWaitsOnResponseReadyEvent)
{
    const auto interface_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto dgo_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto handle_body = sliceBetween(
        interface_source,
        "struct DeviceSpeculativeOutcomeHandle",
        "struct DeviceSpeculativePublicationRequest");
    const auto resident_verify_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(",
        "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics(");
    const auto host_bridge_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics(",
        "bool DeviceGraphOrchestrator::verifyStochasticDistributionsBatchOutcomeOnDeviceCommon(");
    const auto compact_handle =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(handle_body));
    const auto compact_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(interface_source));
    const auto compact_verify =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(resident_verify_body));
    const auto compact_bridge =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(host_bridge_body));

    EXPECT_NE(compact_handle.find("std::shared_ptr<void>response_ready_event"),
              std::string::npos)
        << "Resident stochastic outcome handles must carry a response-ready event.";
    EXPECT_NE(compact_handle.find(
                  "boollocal_tp_participant_complete=false"),
              std::string::npos)
        << "The compact outcome handle must prove that this participant ran "
           "the complete mirrored verifier outcome transaction locally.";
    EXPECT_NE(compact_handle.find("response_ready_event!=nullptr"),
              std::string::npos)
        << "A handle without a response-ready event must not be considered valid.";
    EXPECT_EQ(compact_interface.find("materializeDeviceSpeculativeOutcomesForHostPlan("),
              std::string::npos)
        << "Resident MTP outcomes should have one host materialization surface: "
           "the response-only bridge. A host-plan bridge invites state "
           "publication to depend on D2H metadata again.";
    EXPECT_NE(compact_interface.find(
                  "copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
              std::string::npos)
        << "Parity probes need one explicitly diagnostic compact D2H surface.";
    EXPECT_EQ(compact_interface.find(
                  "materializeDeviceSpeculativeOutcomesForHostResponse("),
              std::string::npos)
        << "The obsolete production-sounding response materializer must not remain as an alias.";
    EXPECT_NE(compact_verify.find(
                  "acquirePersistentMTPOutcomeReadyEvent("),
              std::string::npos)
        << "The verifier must borrow a setup-owned response event instead of "
           "allocating backend resources during decode.";
    EXPECT_EQ(compact_verify.find("backend->createEvent("),
              std::string::npos);
    EXPECT_EQ(compact_verify.find("backend->createTimingEvent("),
              std::string::npos);
    EXPECT_EQ(compact_verify.find("backend->destroyEvent("),
              std::string::npos);
    EXPECT_NE(compact_verify.find(
                  "DeviceEventEdge::at(DeviceTimelinePoint::CompactSpeculativeResponseReady).from(DeviceTimelineRole::VerifierSummary).publish(*backend,state_.device_id,response_ready_event.get(),stream)"),
              std::string::npos)
        << "The verifier must publish response readiness through the typed "
           "cross-graph execution timeline.";
    EXPECT_NE(compact_verify.find(
                  "out_handle->response_ready_event=std::move(response_ready_event)"),
              std::string::npos);

    EXPECT_EQ(compact_bridge.find("backend->createStream("),
              std::string::npos)
        << "The compact D2H bridge must not allocate its explicit stream in "
           "the response hot path.";
    EXPECT_NE(compact_bridge.find("stochastic_outcome_response_bridge_stream_"),
              std::string::npos)
        << "The compact D2H bridge must reuse a persistent explicit stream; "
           "per-step HIP stream create/destroy is visible in fixed-depth MTP.";
    EXPECT_EQ(compact_bridge.find("std::shared_ptr<void>owned_copy_stream"),
              std::string::npos)
        << "The compact D2H bridge must not allocate a throwaway stream owner "
           "inside the decode hot path.";
    EXPECT_EQ(compact_bridge.find(
                  "backend->waitForEvent(handle.response_ready_event.get(),state_.device_id.gpu_ordinal())"),
              std::string::npos)
        << "The response bridge must not block the host before submitting its "
           "compact D2H copy.";
    EXPECT_NE(dgo_source.find(
                  "\"stochastic_request_batch_summary_response_dependency_enqueue\""),
              std::string::npos)
        << "Bridge accounting must identify the nonblocking event dependency "
           "separately from final host result materialization.";
    EXPECT_NE(compact_bridge.find(
                  "DeviceEventEdge::at(DeviceTimelinePoint::CompactSpeculativeResponseReady).from(DeviceTimelineRole::VerifierSummary).to(DeviceTimelineRole::HostResultBridge).enqueueWait(*backend,state_.device_id,handle.response_ready_event.get(),handle.stream,copy_stream)"),
              std::string::npos)
        << "The explicit D2H bridge stream must consume the participant-local "
           "verifier-summary edge directly; rank-owned response publication no "
           "longer exists for a mirrored head.";
    EXPECT_NE(compact_bridge.find(
                  "backend->synchronizeStream(copy_stream,state_.device_id.gpu_ordinal())"),
              std::string::npos);
    EXPECT_EQ(compact_bridge.find("backend->synchronizeStream(handle.stream"),
              std::string::npos)
        << "Synchronizing the producer stream reintroduces a publication D2H barrier.";
}

/**
 * @brief Forbids backend event allocation from resident-generation hot paths.
 *
 * Events are durable execution-graph edges, not per-token scratch objects.
 * Setup preallocates fixed readiness events and bounded response/timing pools;
 * decode may only record or wait on those owners. Keeping the complete method
 * list here makes a newly introduced event allocation fail the source policy
 * gate before it can become an intermittent graph-capture or latency defect.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, ResidentGenerationHotPathsUseOnlyPreallocatedEvents)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto initialization_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::initializePersistentDeviceGenerationEvents()",
            "DeviceGraphOrchestrator::acquirePersistentMTPOutcomeReadyEvent(")));

    EXPECT_NE(initialization_body.find("allocatePersistentDeviceEvent("),
              std::string::npos)
        << "Persistent MTP readiness and response events must be allocated at setup.";
    EXPECT_NE(initialization_body.find("allocatePersistentDeviceTimingEvent("),
              std::string::npos)
        << "Persistent MTP PerfStats events must be allocated at setup.";

    const auto ordinary_boundary = initialization_body.find("if(!graph_builder_->config().mtp.enabled)");
    ASSERT_NE(ordinary_boundary, std::string::npos);
    EXPECT_LT(initialization_body.find("device_resident_logical_sequence_state_ready_event_"),
              ordinary_boundary);
    EXPECT_LT(initialization_body.find("device_resident_logical_state_reader_completion_events_[lane]"),
              ordinary_boundary)
        << "Logical-state readers and writers exist without speculative execution.";

    const std::array<std::tuple<const char *, const char *, const char *>, 11>
        hot_paths = {{
            {
                "bool DeviceGraphOrchestrator::beginDeviceResidentGeneration(",
                "bool DeviceGraphOrchestrator::materializeDeviceResidentGeneration(",
                "ordinary and speculative admission",
            },
            {
                "bool DeviceGraphOrchestrator::recordDeviceResidentMTPTransactionMutation(",
                "bool DeviceGraphOrchestrator::recordRestoredDeviceResidentMTPTransaction(",
                "resident MTP transaction publication",
            },
            {
                "bool DeviceGraphOrchestrator::recordDeviceResidentLogicalSequenceStateMailbox(",
                "bool DeviceGraphOrchestrator::admitDeviceResidentLogicalSequenceStateRead(",
                "resident logical-state publication",
            },
            {
                "bool DeviceGraphOrchestrator::recordStochasticDraftSampleReady(",
                "bool DeviceGraphOrchestrator::recordStochasticTargetSampleReady(",
                "draft sample publication",
            },
            {
                "bool DeviceGraphOrchestrator::recordStochasticTargetSampleReady(",
                "bool DeviceGraphOrchestrator::beginPendingGpuTimingMeasurement(",
                "target sample publication",
            },
            {
                "bool DeviceGraphOrchestrator::beginPendingGpuTimingMeasurement(",
                "void DeviceGraphOrchestrator::finishPendingGpuTimingMeasurement(",
                "deferred GPU timing publication",
            },
            {
                "bool DeviceGraphOrchestrator::recordAllPositionVerifierStateReady(",
                "bool DeviceGraphOrchestrator::waitForPendingAllPositionVerifierStateReady(",
                "all-position verifier publication",
            },
            {
                "bool DeviceGraphOrchestrator::recordAcceptedSpecPublicationReady(",
                "void DeviceGraphOrchestrator::clearPendingAcceptedSpecPublicationReady()",
                "accepted-state publication",
            },
            {
                "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDeviceResident(",
                "bool DeviceGraphOrchestrator::verifyGreedyAllPositionRequestBatchOutcomesOnDeviceResident(",
                "single-request greedy compact outcome",
            },
            {
                "bool DeviceGraphOrchestrator::verifyGreedyAllPositionRequestBatchOutcomesOnDeviceResident(",
                "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDevice(",
                "request-batch greedy compact outcome",
            },
            {
                "bool DeviceGraphOrchestrator::verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(",
                "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics(",
                "request-batch stochastic compact outcome",
            },
        }};

    for (const auto &[begin_marker, end_marker, label] : hot_paths)
    {
        const auto body = removeAsciiWhitespace(
            stripCommentsAndStringLiterals(
                sliceBetween(source, begin_marker, end_marker)));
        EXPECT_EQ(body.find("createEvent("), std::string::npos)
            << label << " must not allocate an event";
        EXPECT_EQ(body.find("createTimingEvent("), std::string::npos)
            << label << " must not allocate a timing event";
        EXPECT_EQ(body.find("destroyEvent("), std::string::npos)
            << label << " must not retire backend event resources";
    }
}

/**
 * @brief Require sample readiness to publish both range and arena authority.
 *
 * Target and draft slots carry independent preallocated readiness events, but
 * verifier graph frontier validation observes their arena-owned backing
 * tensors. Every producer must therefore publish both views on the same exact
 * stream. Setup initializes the banks once so those tensor-level completion
 * events can only be re-recorded, never allocated, in decode.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ResidentMTPSampleReadinessPublishesArenaAuthority)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto initialize_state = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::initializeInferenceStateFromArena(",
            "bool DeviceGraphOrchestrator::initializeKVCaches(")));
    const auto initialize_banks = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::initializeAndPublishMTPSampleBanksOnStream(",
            "bool DeviceGraphOrchestrator::materializePendingMTPVerifierInputTokensOnDevice(")));
    const auto draft_ready = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::recordStochasticDraftSampleReady(",
            "bool DeviceGraphOrchestrator::recordStochasticTargetSampleReady(")));
    const auto target_ready = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::recordStochasticTargetSampleReady(",
            "bool DeviceGraphOrchestrator::beginPendingGpuTimingMeasurement(")));

    EXPECT_NE(
        initialize_state.find(
            "initializeAndPublishMTPSampleBanksOnStream(initialization_stream,"),
        std::string::npos)
        << "Persistent sample-bank completion events must be established before decode.";
    EXPECT_NE(
        initialize_banks.find(
            "publishPreparedArenaGraphInput(BufferId::STOCHASTIC_TARGET_SAMPLE_TOKENS,stochastic_target_sample_tokens_dev_,producer_stream,state_.device_id"),
        std::string::npos);
    EXPECT_NE(
        initialize_banks.find(
            "publishPreparedArenaGraphInput(BufferId::STOCHASTIC_DRAFT_SAMPLE_TOKENS,stochastic_draft_sample_tokens_dev_,producer_stream,state_.device_id"),
        std::string::npos);
    EXPECT_NE(
        draft_ready.find(
            "publishPreparedArenaGraphInput(BufferId::STOCHASTIC_DRAFT_SAMPLE_TOKENS,stochastic_draft_sample_tokens_dev_,producer_stream,state_.device_id"),
        std::string::npos)
        << "Draft readiness must publish the arena tensor on the exact sampler stream.";
    EXPECT_NE(
        target_ready.find(
            "publishPreparedArenaGraphInput(BufferId::STOCHASTIC_TARGET_SAMPLE_TOKENS,stochastic_target_sample_tokens_dev_,producer_stream,state_.device_id"),
        std::string::npos)
        << "Target readiness must publish the arena tensor on the exact sampler stream.";
}

/**
 * @brief Keep rooted collective execution free of workspace lookup and allocation.
 *
 * Rooted activation reduction and its rebalance sidebands are captured as one
 * fixed-stream transaction. Symbolic workspace names therefore have to become
 * stable device pointers during graph binding, before execute() can launch the
 * first collective. Resolving names or constructing descriptor vectors after
 * that launch would both allocate in a capture-sensitive path and permit a bad
 * sideband binding to split collective order across participants.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     RootedCollectivePrebindsSidebandsOutsideExecution)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/TPAllreduceStage.cpp");
    const auto header = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/TPAllreduceStage.h");

    const auto execute_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool TPLocalRootedCollectiveStage::execute(IDeviceContext *ctx)",
            "bool TPLocalRootedCollectiveStage::supportsBackend(")));
    const auto bind_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "void TPLocalRootedCollectiveStage::bindWorkspace(",
            "void TPLocalRootedCollectiveStage::unbindWorkspace()")));
    const auto compact_header = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(header));

    EXPECT_NE(
        compact_header.find(
            "std::vector<LocalTPCollectiveSidebandBuffer>bound_sidebands_;"),
        std::string::npos)
        << "The stage needs persistent prebound descriptors with graph-stable addresses.";
    EXPECT_NE(bind_body.find("bound_workspace_->getBuffer(buffer_name)"),
              std::string::npos)
        << "Workspace names must be resolved during binding.";
    EXPECT_NE(bind_body.find("bound_sidebands_.push_back("),
              std::string::npos)
        << "Binding must materialize the complete fixed sideband table.";

    EXPECT_NE(execute_body.find(
                  "collectiveSidebandSpanOnStream(bound_sidebands_,"),
              std::string::npos)
        << "Execution must submit the already-bound descriptor span.";
    EXPECT_EQ(execute_body.find("getBuffer("), std::string::npos);
    EXPECT_EQ(execute_body.find("std::vector<"), std::string::npos);
    EXPECT_EQ(execute_body.find(".reserve("), std::string::npos);
    EXPECT_EQ(execute_body.find(".push_back("), std::string::npos);
    EXPECT_EQ(execute_body.find("malloc("), std::string::npos);
    EXPECT_EQ(execute_body.find("cudaMalloc("), std::string::npos);
    EXPECT_EQ(execute_body.find("hipMalloc("), std::string::npos);
    EXPECT_EQ(execute_body.find("synchronize"), std::string::npos);
}

/**
 * @brief Locks in bounded profiler-event reuse and local MTP ownership.
 *
 * Every mirrored LocalTP participant owns a complete compact outcome. Per-kernel
 * timing events are queried and reclaimed without a stream/device synchronization
 * before the fixed pool can be reused. Rank orchestration validates those local
 * ownership contracts but may not move, compare, or republish compact results.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, MirroredMTPTimingEventsAndOutcomesRemainParticipantLocal)
{
    const auto dgo_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto rank_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    const auto reclaim_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            dgo_source,
            "DeviceGraphOrchestrator::reclaimCompletedGpuTimingMeasurementsNonblocking(",
            "bool DeviceGraphOrchestrator::waitForStochasticDraftSampleReadyRange(")));
    const auto acquire_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            dgo_source,
            "bool DeviceGraphOrchestrator::acquirePersistentMTPGpuTimingEvents(",
            "bool DeviceGraphOrchestrator::recordShiftedMTPKVReady(")));
    const auto validation_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            rank_source,
            "bool RankOrchestrator::validateMirroredLocalTPChildOutcomesComplete(",
            "bool RankOrchestrator::buildRankStochasticDistributionFromLocalTP(")));

    EXPECT_NE(reclaim_body.find("queryEventChecked("), std::string::npos)
        << "Timing reuse must be gated by a nonblocking completion query.";
    EXPECT_NE(reclaim_body.find("eventElapsedTimeMs("), std::string::npos)
        << "Completed kernel timings must still become training/perf evidence.";
    EXPECT_EQ(reclaim_body.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(reclaim_body.find("synchronizeDevice("), std::string::npos);
    EXPECT_EQ(reclaim_body.find("waitForEvent("), std::string::npos);
    EXPECT_NE(acquire_body.find(
                  "reclaimCompletedGpuTimingMeasurementsNonblocking(backend)"),
              std::string::npos)
        << "Every fixed-pool borrow must first retire completed measurements.";

    EXPECT_NE(validation_body.find(
                  "child.local_tp_participant_complete"),
              std::string::npos)
        << "Rank orchestration must fail closed unless every child proves local completion.";
    EXPECT_NE(validation_body.find("!child.stream||!child.response_ready_event"),
              std::string::npos)
        << "Every local outcome must retain its exact producer stream and event.";
    EXPECT_EQ(validation_body.find("collectiveSidebands"), std::string::npos);
    EXPECT_EQ(validation_body.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(validation_body.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(validation_body.find("publishRank"), std::string::npos);
    EXPECT_EQ(validation_body.find("getBackendFor("), std::string::npos)
        << "Rank orchestration must not manipulate child-owned event resources.";
    EXPECT_EQ(validation_body.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(validation_body.find("synchronizeDevice("), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, GreedyMTPDeviceDraftSlotPathDoesNotQuietlyFallback)
{
    const auto runner_source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto dgo_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto cuda_sampling =
        readFile(repoRoot() / "src/v2/kernels/cuda/ops/CUDASamplingKernels.cu");
    const auto rocm_sampling =
        readFile(repoRoot() / "src/v2/kernels/rocm/ops/ROCmSamplingKernels.hip");
    const auto first_token_body = sliceBetween(
        runner_source,
        "if (can_defer_greedy_first_host_read)",
        "if (first_token < 0 &&");
    const auto sample_body = sliceBetween(
        runner_source,
        "auto sample_mtp_token = [&](int draft_idx, bool defer_host_read) -> int32_t",
        "const bool use_sidecar_sample_fusion");
    const auto sidecar_body = sliceBetween(
        runner_source,
        "if (draft_idx == 0)",
        "else\n                {");
    const auto greedy_consumer_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDeviceResident(",
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionRequestBatchOutcomesOnDeviceResident(");
    const auto graph_outcome_stage = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/MTPVerifierOutcomeStage.cpp");
    const auto outcome_binding_body = sliceBetween(
        dgo_source,
        "MTPVerifierOutcomeGraphBinding outcome_binding;",
        "if (!outcome_binding.validForGreedy()");
    const auto verifier_metadata_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(");
    const auto device_token_input_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::prepareDeviceTokenInputsForForwardGraphExecution(",
        "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(");
    const auto greedy_runner_body = sliceBetween(
        runner_source,
        "if (!stochastic_verify && grouped_outcome_device_resident_publication)",
        "return fail_after_checkpoint(\n"
        "            std::string(\"MTP verifier policy selected unsupported path:");
    const auto cuda_greedy_summary_kernel = sliceBetween(
        cuda_sampling,
        "cuda_summarize_greedy_speculative_verify_batch_device_controls_kernel(",
        "__global__ void cuda_advance_speculative_commit_boundary_kernel(");
    const auto rocm_greedy_summary_kernel = sliceBetween(
        rocm_sampling,
        "rocm_summarize_greedy_speculative_verify_batch_device_controls_kernel(",
        "__global__ void rocm_advance_speculative_commit_boundary_kernel(");

    const size_t first_token_device_sample =
        first_token_body.find("sampleGreedyFromMainLogitsToDeviceTargetSlot(");
    const size_t first_token_device_failure =
        first_token_body.find("device target-slot deferred sampling failed");
    const size_t first_token_legacy_sample =
        first_token_body.find("sampleGreedyOnDevice()");
    ASSERT_NE(first_token_device_sample, std::string::npos);
    ASSERT_NE(first_token_device_failure, std::string::npos);
    ASSERT_NE(first_token_legacy_sample, std::string::npos);
    EXPECT_LT(first_token_device_sample, first_token_device_failure);
    EXPECT_LT(first_token_device_failure, first_token_legacy_sample)
        << "Once the greedy first-token device-slot lane is selected, failure "
           "must abort instead of quietly using the old synchronized sampler.";

    const size_t slot_sample =
        sample_body.find("sampleGreedyFromMTPLogitsToDeviceDraftSlot(");
    const size_t slot_failure =
        sample_body.find("\"mtp_token_greedy_device_slot_failures\"");
    const size_t legacy_sample =
        sample_body.find("sampleGreedyFromMTPLogitsOnDevice()");
    ASSERT_NE(slot_sample, std::string::npos);
    ASSERT_NE(slot_failure, std::string::npos);
    ASSERT_NE(legacy_sample, std::string::npos);
    EXPECT_LT(slot_sample, slot_failure);
    EXPECT_LT(slot_failure, legacy_sample)
        << "If a backend opted into greedy device draft slots and sampling "
           "fails, the decode step must abort before the legacy sampler can "
           "hide the coherence bug.";

    const auto compact_greedy_consumer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(greedy_consumer_body));
    const auto compact_graph_outcome_stage = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(graph_outcome_stage));
    const auto compact_outcome_binding = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(outcome_binding_body));
    const auto compact_verifier_metadata = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(verifier_metadata_body));
    const auto compact_device_token_input = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(device_token_input_body));
    EXPECT_NE(
        compact_greedy_consumer.find(
            "GreedyVerifierOutcomeGraphState::Produced"),
        std::string::npos);
    EXPECT_NE(
        compact_greedy_consumer.find(
            "consumePendingLogitsStream("
            "PendingLogitsStreamRole::AllPositionVerifier"),
        std::string::npos);
    EXPECT_NE(
        compact_greedy_consumer.find(
            "selectForwardGraphOutputPublication("
            "ForwardGraphOutputKind::GroupedVerifier)"),
        std::string::npos);
    EXPECT_NE(
        compact_greedy_consumer.find(
            "out_handle->response_ready_event=grouped_ready->event"),
        std::string::npos);
    EXPECT_EQ(
        compact_greedy_consumer.find(
            "enqueueArgmaxF32BatchedRowsDevice("),
        std::string::npos)
        << "The resident consumer must not launch a post-graph argmax.";
    EXPECT_EQ(
        compact_greedy_consumer.find(
            "enqueueSummarizeGreedySpeculativeVerifyBatch"),
        std::string::npos)
        << "The resident consumer must not launch a post-graph summary.";
    EXPECT_EQ(
        compact_greedy_consumer.find("explicitGPUStreamForOperation("),
        std::string::npos)
        << "A missing graph stream is fatal, not a fresh-stream fallback.";
    EXPECT_EQ(
        compact_greedy_consumer.find("hostToDeviceOnStream("),
        std::string::npos);
    EXPECT_NE(
        compact_graph_outcome_stage.find(
            "enqueueArgmaxF32RowsWithHistoryDevice("),
        std::string::npos);
    EXPECT_NE(
        compact_graph_outcome_stage.find(
            "enqueueSummarizeGreedySpeculativeVerifyBatchDeviceControls("),
        std::string::npos);
    EXPECT_NE(
        compact_graph_outcome_stage.find(
            "params_.binding.next_leading_committed_output_count_device"),
        std::string::npos)
        << "The reducer must consume the device controller's exact response-ledger carry.";
    EXPECT_NE(
        compact_outcome_binding.find(
            "outcome_binding.next_leading_committed_output_count_device="
            "device_generation_storage_.control_device+sampling_math::"
            "kDeviceGenerationControlNextLeadingCommittedOutputCount"),
        std::string::npos)
        << "The captured outcome graph must bind carry state directly to the authoritative controller field.";
    EXPECT_NE(
        compact_graph_outcome_stage.find(
            "MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal"),
        std::string::npos)
        << "The stage must lower an explicit graph ownership policy.";
    EXPECT_NE(
        compact_graph_outcome_stage.find("params_.logits->gpu_data_ptr()"),
        std::string::npos)
        << "Every graph participant must consume its own mirrored logits.";
    EXPECT_EQ(compact_graph_outcome_stage.find("isRootParticipant("),
              std::string::npos);
    EXPECT_EQ(compact_graph_outcome_stage.find("collectiveSideband"),
              std::string::npos);
    EXPECT_EQ(compact_graph_outcome_stage.find("publish_mirrored_local_tp"),
              std::string::npos)
        << "The terminal stage is a pure lowering of declarative ownership; it "
           "must not rediscover topology or conditionally add a collective.";

    const size_t stop_control_write =
        compact_verifier_metadata.find(
            "backend->hostToDeviceOnStream("
            "mtp_verifier_stop_tokens_dev_");
    const size_t stop_control_publication =
        compact_verifier_metadata.find(
            "publishPreparedArenaGraphInput("
            "BufferId::MTP_VERIFIER_STOP_TOKENS",
            stop_control_write);
    const size_t verifier_token_materialization =
        compact_device_token_input.find(
            "materializePendingMTPVerifierInputTokensOnDevice(");
    const size_t verifier_token_publication =
        compact_device_token_input.find(
            "publishPreparedArenaGraphInput("
            "BufferId::MTP_VERIFIER_INPUT_TOKENS",
            verifier_token_materialization);
    EXPECT_EQ(stop_control_write, std::string::npos)
        << "Request-constant stop controls must not be uploaded beside verifier "
           "replay.";
    EXPECT_EQ(stop_control_publication, std::string::npos)
        << "Verifier replay must consume the request-admitted stop-control row "
           "without republishing its ownership.";
    ASSERT_NE(verifier_token_materialization, std::string::npos);
    ASSERT_NE(verifier_token_publication, std::string::npos);
    EXPECT_LT(
        verifier_token_materialization,
        verifier_token_publication)
        << "Every staged device-token row must publish its exact arena binding "
           "and producer stream before any condition or verifier graph reads it.";
    EXPECT_EQ(
        compact_verifier_metadata.find(
            "materializePendingMTPVerifierInputTokensOnDevice("),
        std::string::npos)
        << "Token-row ownership belongs to the common graph-input hook, not the "
           "all-position verifier metadata path.";

    const auto compact_greedy_runner =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(greedy_runner_body));
    const size_t resident_verify =
        compact_greedy_runner.find(
            "verifyGreedyAllPositionBatchOutcomeOnDeviceResident(");
    const size_t legacy_verify =
        compact_greedy_runner.find(
            "verifyGreedyAllPositionBatchOutcomeOnDevice(");
    const size_t direct_publish =
        compact_greedy_runner.find(
            "publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
            resident_verify);
    const size_t terminal_generation =
        compact_greedy_runner.find(
            "completeDeviceResidentGeneration(publication_request,"
            "DeviceGenerationSamplingMode::Greedy",
            direct_publish);
    ASSERT_NE(resident_verify, std::string::npos);
    ASSERT_NE(direct_publish, std::string::npos);
    ASSERT_NE(terminal_generation, std::string::npos);
    EXPECT_EQ(legacy_verify, std::string::npos)
        << "The greedy GPU all-position runner path must consume the resident "
           "compact outcome handle directly, not hide D2H inside the legacy "
           "host-returning verifier.";
    EXPECT_LT(resident_verify, direct_publish);
    EXPECT_LT(direct_publish, terminal_generation)
        << "Device-resident greedy publication must flow directly into the "
           "terminal device-generation ledger.";
    EXPECT_NE(
        compact_greedy_runner.find(
            "device_generation_controller_owned",
            direct_publish),
        std::string::npos)
        << "The terminal graph may run only while the device controller owns the transaction.";

    const std::array<const char *, 6> forbidden_greedy_boundaries = {
        "materializeDeviceSpeculativeOutcomesForHostResponse(",
        "copyDeviceSpeculativeOutcomesToHostForDiagnostics(",
        "deviceToHost",
        "synchronizeStream(",
        "synchronizeDevice(",
        "GraphReplayPlanPolicy::AllowSegmented"};
    for (const char *needle : forbidden_greedy_boundaries)
    {
        EXPECT_EQ(compact_greedy_runner.find(needle), std::string::npos)
            << "Scalar greedy MTP contains a forbidden intermediate host boundary: "
            << needle;
    }

    ASSERT_NE(sidecar_body.find(
                  "forwardMTPFromDeviceTargetAtLivePositionAndSampleGreedyToDeviceDraftSlot("),
              std::string::npos)
        << "A deferred first token must feed the first greedy sidecar from "
           "the target device slot while preserving sidecar/sample fusion.";
    ASSERT_NE(cuda_greedy_summary_kernel.find("draft_tokens[0]"),
              std::string::npos);
    ASSERT_NE(rocm_greedy_summary_kernel.find("draft_tokens[0]"),
              std::string::npos);
    ASSERT_NE(
        cuda_greedy_summary_kernel.find(
            "sampling_math::kSpeculativeBatchMaxStopTokens"),
        std::string::npos);
    ASSERT_NE(
        rocm_greedy_summary_kernel.find(
            "sampling_math::kSpeculativeBatchMaxStopTokens"),
        std::string::npos);
    ASSERT_NE(
        cuda_greedy_summary_kernel.find(
            "next_leading_committed_output_count"),
        std::string::npos);
    ASSERT_NE(
        rocm_greedy_summary_kernel.find(
            "next_leading_committed_output_count"),
        std::string::npos);
    EXPECT_EQ(
        cuda_greedy_summary_kernel.find("first_token_already_in_history"),
        std::string::npos)
        << "Penalty history cannot stand in for response-ledger carry state.";
    EXPECT_EQ(
        rocm_greedy_summary_kernel.find("first_token_already_in_history"),
        std::string::npos)
        << "Penalty history cannot stand in for response-ledger carry state.";
}

/**
 * @brief Keep commit-replay diagnostics on the GPU condition-token lifecycle.
 *
 * The replay checker knows the oracle token on the host, but a GPU shifted-row
 * commit still has to stage it into a persistent device sample slot, publish
 * readiness on the producer stream, and consume that slot through the normal
 * device-target commit API. Calling the scalar terminal-hidden helper would
 * reintroduce a host condition-token source that production GPU sidecars reject.
 */
TEST(
    Test__GpuWorkspaceAllocationPolicy,
    MTPCommitReplayDiagnosticPublishesGpuConditionTokensThroughDeviceSlots)
{
    const auto runner_source = readFile(
        repoRoot() /
        "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_source.empty());

    const auto replay_commit = sliceBetween(
        runner_source,
        "auto commit_shifted_replay_row = [&](",
        "auto forward_replay_token = [&](");
    const auto compact = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(replay_commit));

    const size_t gpu_branch =
        compact.find("if(runner_->primaryDeviceId().is_gpu())");
    const size_t device_stage =
        compact.find(
            "stageStochasticTargetTokenForDeviceSampling(",
            gpu_branch);
    const size_t device_commit =
        compact.find(
            "commitMTPShiftedRowFromDeviceTargetSample(",
            device_stage);
    const size_t cpu_branch = compact.find("else{", device_commit);
    const size_t scalar_commit =
        compact.find(
            "commitMTPShiftedRowFromCurrentTerminalHidden(",
            cpu_branch);

    ASSERT_NE(gpu_branch, std::string::npos);
    ASSERT_NE(device_stage, std::string::npos);
    ASSERT_NE(device_commit, std::string::npos);
    ASSERT_NE(cpu_branch, std::string::npos);
    ASSERT_NE(scalar_commit, std::string::npos);
    EXPECT_LT(gpu_branch, device_stage);
    EXPECT_LT(device_stage, device_commit);
    EXPECT_LT(device_commit, cpu_branch);
    EXPECT_LT(cpu_branch, scalar_commit)
        << "The scalar replay oracle is CPU-only; GPU replay must consume the "
           "event-published device target slot.";
}

/**
 * @brief Keep sidecar-preservation verifier probes on device-owned input rows.
 *
 * GPU verifier graphs consume token IDs and logical positions as one published
 * arena row. The diagnostic must use the same preparation API and pass the
 * resulting pointer into executeMTPSpecVerifierForward(); invoking the host-token
 * overload would make a stale diagnostic fail before it can inspect main state.
 */
TEST(
    Test__GpuWorkspaceAllocationPolicy,
    MTPSidecarPreservationProbeUsesProductionDeviceVerifierInput)
{
    const auto runner_source = readFile(
        repoRoot() /
        "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_source.empty());

    const auto preservation_probe = sliceBetween(
        runner_source,
        "auto verifier_rows_from_current_state = [&]()",
        "std::optional<std::vector<int32_t>> sidecar_rows");
    const auto compact = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(preservation_probe));

    const size_t gpu_branch =
        compact.find("if(runner_->primaryDeviceId().is_gpu())");
    const size_t typed_device_composer =
        compact.find(
            "prepare_grouped_gpu_verifier_input_tokens(",
            gpu_branch);
    const size_t bind_forward_options =
        compact.find(
            "forward_options.device_token_ids=verifier_input_tokens_device",
            typed_device_composer);
    const size_t verifier_forward =
        compact.find(
            "executeMTPSpecVerifierForward(*runner_,"
            "verifier_input_plan,forward_options)",
            bind_forward_options);

    ASSERT_NE(gpu_branch, std::string::npos);
    ASSERT_NE(typed_device_composer, std::string::npos);
    ASSERT_NE(bind_forward_options, std::string::npos);
    ASSERT_NE(verifier_forward, std::string::npos);
    EXPECT_LT(gpu_branch, typed_device_composer);
    EXPECT_LT(typed_device_composer, bind_forward_options);
    EXPECT_LT(bind_forward_options, verifier_forward);
    EXPECT_EQ(
        compact.find("prepareMTPVerifierInputTokensOnDevice("),
        std::string::npos);
    EXPECT_EQ(
        compact.find(
            "prepareMTPVerifierInputTokensOnDeviceFromDeviceFirstToken("),
        std::string::npos);
    EXPECT_EQ(
        compact.find(
            "prepareMTPVerifierInputTokensOnDeviceFromHostRow("),
        std::string::npos);
}

/**
 * @brief Make host-authored GPU grouped-verifier rows structurally unreachable.
 *
 * Every production verifier path in OrchestrationRunner shares one typed RB=1
 * composer. It names either target sample slot zero or the current logical-state
 * mailbox and then enters the request-batch API. The three legacy scalar APIs
 * remain available to isolated diagnostic harnesses, but production runner
 * source may not call any of them.
 */
TEST(
    Test__GpuWorkspaceAllocationPolicy,
    ProductionGpuGroupedVerifierUsesOnlyTypedDeviceTokenSources)
{
    const auto runner_source = readFile(
        repoRoot() /
        "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto orchestrator_source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    ASSERT_FALSE(runner_source.empty());
    ASSERT_FALSE(orchestrator_source.empty());

    const auto compact_runner = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(runner_source));
    const auto composer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_source,
            "auto prepare_grouped_gpu_verifier_input_tokens =",
            "bool draft_count_budget_limited =")));
    const auto device_batch_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "const void *DeviceGraphOrchestrator::prepareMTPVerifierInputTokenBatchOnDevice(",
            "const void *DeviceGraphOrchestrator::prepareMTPVerifierInputTokensOnDeviceFromHostRow(")));

    EXPECT_NE(
        composer.find("DeviceMTPVerifierInputBatchRequestrequest{"),
        std::string::npos);
    EXPECT_NE(
        composer.find("first_token_from_device=true"),
        std::string::npos);
    EXPECT_NE(
        composer.find("first_token_device_target_slot_available"),
        std::string::npos);
    EXPECT_NE(
        composer.find("first_token_resident_state.has_value()"),
        std::string::npos);
    EXPECT_NE(
        composer.find("prepareMTPVerifierInputTokenBatchOnDevice("),
        std::string::npos);
    EXPECT_NE(
        device_batch_admission.find("!row.first_token_from_device"),
        std::string::npos)
        << "The backend API itself must reject host-owned grouped verifier rows.";
    EXPECT_EQ(
        compact_runner.find("prepareMTPVerifierInputTokensOnDevice("),
        std::string::npos)
        << "Production GPU verification may not compose row zero from a host scalar.";
    EXPECT_EQ(
        compact_runner.find(
            "prepareMTPVerifierInputTokensOnDeviceFromDeviceFirstToken("),
        std::string::npos)
        << "Target slots must use the same typed request descriptor as resident mailboxes.";
    EXPECT_EQ(
        compact_runner.find(
            "prepareMTPVerifierInputTokensOnDeviceFromHostRow("),
        std::string::npos)
        << "Complete host verifier rows are diagnostic-only and cannot enter production wiring.";
    EXPECT_EQ(
        countOccurrences(
            compact_runner,
            "prepare_grouped_gpu_verifier_input_tokens"),
        4u)
        << "One definition plus the sidecar probe, stochastic verifier, and greedy verifier must share the same ownership policy.";
    EXPECT_NE(runner_source.find("\"sidecar_preservation_probe\""), std::string::npos);
    EXPECT_NE(runner_source.find("\"grouped_stochastic_verifier\""), std::string::npos);
    EXPECT_NE(runner_source.find("\"grouped_greedy_verifier\""), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, RequestBatchResidentOutcomePublishesThenLaunchesCompleteDeviceGeneration)
{
    const auto runner_source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto producer_body = sliceBetween(
        runner_source,
        "auto produce_stochastic_outcomes =",
        "MTPOwnedDeviceOutcomeBatchTransactionResult tx;");
    const auto resident_branch = sliceBetween(
        runner_source,
        "MTPOwnedDeviceOutcomeBatchTransactionResult tx;\n            if (use_device_resident_request_batch_publication)",
        "else\n            {\n                tx =");
    const auto compact_producer =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(producer_body));
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(resident_branch));

    EXPECT_NE(compact_producer.find("verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident("),
              std::string::npos)
        << "Request-batched GPU stochastic verification must keep the compact "
           "outcome in a typed device-resident handle.";
    EXPECT_NE(compact_producer.find("outcomes->clear()"),
              std::string::npos)
        << "The resident producer must not fabricate a host plan before "
           "device-state publication consumes the handle.";
    EXPECT_NE(compact.find("produce_stochastic_outcomes("),
              std::string::npos)
        << "The resident branch should enter through the shared producer so "
           "request admission and resident verification stay coupled.";
    EXPECT_NE(compact.find("publishAcceptedMTPSpecStateBatchFromDeviceOutcome("),
              std::string::npos)
        << "Resident request batches must publish live state from the device "
           "outcome before host response bookkeeping.";
    EXPECT_NE(compact.find("logical_state=runner_->deviceResidentLogicalSequenceState()"),
              std::string::npos)
        << "After resident publication, request batches must validate the "
           "resident logical-state mailbox without adopting backend host mirrors.";
    EXPECT_NE(compact.find("!logical_state.valid()"),
              std::string::npos)
        << "Request-batched resident publication must fail closed if the "
           "logical-state mailbox is missing.";
    EXPECT_EQ(compact.find("adoptDeviceResidentMTPSpecPublishedHostStateFromDeviceMetadata("),
              std::string::npos)
        << "Request-batched resident publication must not require backend "
           "host-state metadata adoption.";
    EXPECT_EQ(compact.find("materializeDeviceSpeculativeOutcomesForHostResponse("),
              std::string::npos)
        << "GPU request batches must not materialize an intermediate response outcome.";
    EXPECT_EQ(compact.find("materializeDeviceSpeculativeOutcomesForHostPlan("),
              std::string::npos)
        << "Request-batched resident publication must not use the legacy "
           "host-plan bridge.";
    EXPECT_EQ(compact.find("copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
              std::string::npos)
        << "Production orchestration must not call the diagnostic D2H probe.";

    const size_t produce =
        compact.find("produce_stochastic_outcomes(");
    const size_t publish =
        compact.find("publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");
    const size_t resident_plan =
        compact.find("logical_state=runner_->deviceResidentLogicalSequenceState()");
    const size_t terminal_generation =
        compact.find("completeDeviceResidentBatchGeneration(");
    ASSERT_NE(produce, std::string::npos);
    ASSERT_NE(publish, std::string::npos);
    ASSERT_NE(resident_plan, std::string::npos);
    ASSERT_NE(terminal_generation, std::string::npos);
    EXPECT_LT(produce, publish)
        << "The producer handle must exist before resident state publication.";
    EXPECT_LT(publish, resident_plan)
        << "Resident mailbox validation must run only after resident state publication.";
    EXPECT_LT(resident_plan, terminal_generation)
        << "The complete captured generation parent must consume the published resident state.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPSpecDeviceIndexedPublicationNeverFallsBackToHostRow)
{
    const auto publisher =
        readFile(repoRoot() / "src/v2/execution/mtp/MTPSpecStatePublisher.cpp");
    const auto device_publish_body = sliceBetween(
        publisher,
        "MTPSpecStatePublicationResult publishAcceptedMTPSpecStateFromDeviceVerifierRow(\n"
        "        const MTPSpecStepPlan &plan,\n"
        "        std::span<const int> device_verifier_restore_row,\n"
        "        const std::vector<IComputeStage *> &state_stages,",
        "MTPSpecStatePublicationResult publishAcceptedMTPSpecState(");
    const auto compact_device_publish =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(device_publish_body));

    /*
     * Phase 10's direct-publication path receives the accepted verifier row as
     * compact GPU metadata.  The publisher must forward that device pointer to
     * graph stages on an explicit stream; if it ever restores by host integer
     * row first, stochastic MTP pays the D2H sync that this phase is removing.
     */
    EXPECT_NE(compact_device_publish.find("!device.is_gpu()"), std::string::npos);
    EXPECT_NE(compact_device_publish.find("stream==nullptr"), std::string::npos);
    EXPECT_NE(compact_device_publish.find(
                  "!deviceVerifierStateMetadataCovers(device_verifier_restore_row,1,1)"),
              std::string::npos);
    EXPECT_NE(compact_device_publish.find(
                  "stage->restoreVerifierStateCaptureRowFromDeviceIndex("),
              std::string::npos);
    EXPECT_EQ(compact_device_publish.find("stage->restoreVerifierStateCaptureRow("),
              std::string::npos)
        << "Device-indexed publication must not force a host-visible row index.";

    const auto gdn_stage =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.cpp");
    const auto conv_stage =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.cpp");
    const auto gdn_restore = sliceBetween(
        gdn_stage,
        "bool GDNRecurrenceStage::restoreVerifierStateCaptureRowFromDeviceIndex(",
        "size_t GDNRecurrenceStage::deinterleaveScratchFloats(");
    const auto conv_restore = sliceBetween(
        conv_stage,
        "bool ShortConv1dStage::restoreVerifierStateCaptureRowFromDeviceIndex(",
        "bool ShortConv1dStage::execute(");

    for (const auto &body : {gdn_restore, conv_restore})
    {
        const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(body));
        EXPECT_NE(compact.find("!device_row_index||!stream"), std::string::npos)
            << "Device-indexed stage restore must reject null row pointers and default streams.";
        EXPECT_NE(compact.find("restoreVerifierStateCaptureRowFromDeviceIndex("),
                  std::string::npos);
        EXPECT_NE(compact.find("bindKernelWorkspace()"), std::string::npos)
            << "Every publication entry point must establish its own verifier "
               "workspace binding; graph replay has no host callback.";
        EXPECT_NE(compact.find("nullptr,device_row_index,stream"),
                  std::string::npos)
            << "Device-indexed restore must not pass a host state mirror into the backend.";
        EXPECT_EQ(compact.find("stream?stream:gpuStream()"), std::string::npos)
            << "The device-indexed path must never silently fall back to a cached stream.";
    }

    const auto gdn_header = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.h");
    const auto conv_header = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/ShortConv1dStage.h");
    EXPECT_EQ(gdn_header.find("onGraphReplayed"), std::string::npos);
    EXPECT_EQ(gdn_header.find("needsOnGraphReplayed"), std::string::npos);
    EXPECT_EQ(conv_header.find("onGraphReplayed"), std::string::npos);
    EXPECT_EQ(conv_header.find("needsOnGraphReplayed"), std::string::npos);

    const std::vector<std::filesystem::path> gpu_state_files = {
        "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNet.h",
        "src/v2/kernels/cuda/gdn/CUDAShortConvolution.h",
        "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNet.h",
        "src/v2/kernels/rocm/gdn/ROCmShortConvolution.h",
    };
    for (const auto &relative : gpu_state_files)
    {
        const auto source = readFile(repoRoot() / relative);
        const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
        EXPECT_NE(compact.find("restoreVerifierStateCaptureRowFromDeviceIndex("),
                  std::string::npos)
            << relative;
        EXPECT_NE(compact.find("!stream||"), std::string::npos)
            << relative << " must reject default/null stream publication.";
        EXPECT_TRUE(compact.find("cudaGDN_gpu_copy_capture_row_from_device_index(") != std::string::npos ||
                    compact.find("rocmGDN_gpu_publish_capture_row_from_device_index(") != std::string::npos)
            << relative << " must use the graph-capturable row-index copy kernel.";
        EXPECT_EQ(compact.find("debugLogDeviceIndexedRestoreSamples"),
                  std::string::npos)
            << relative << " must not hide a D2H state sampler behind an opt-in diagnostic hook.";
        EXPECT_EQ(compact.find("LLAMINAR_MTP_PUBLICATION_DIAGNOSTICS"),
                  std::string::npos)
            << relative << " device-state publication diagnostics must remain device-resident.";

        const auto device_restore = sliceBetween(
            source,
            "bool restoreVerifierStateCaptureRowFromDeviceIndex(",
            "bool supportsPaddedPrefillRealLength() const");
        const auto compact_device_restore =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(device_restore));
        EXPECT_EQ(compact_device_restore.find("gpu_memcpy_d2h"),
                  std::string::npos)
            << relative << " device-indexed restore must not refresh host state.";
        EXPECT_EQ(compact_device_restore.find("stream_synchronize"),
                  std::string::npos)
            << relative << " device-indexed restore must not synchronize for host visibility.";
    }

    const auto cuda_kernel =
        readFile(repoRoot() / "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu");
    const auto rocm_kernel =
        readFile(repoRoot() / "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip");
    const auto cuda_helper = sliceBetween(
        cuda_kernel,
        "bool cudaGDN_gpu_copy_capture_row_from_device_index(",
        "} // extern \"C\"");
    const auto rocm_helper = sliceBetween(
        rocm_kernel,
        "bool rocmGDN_gpu_publish_capture_row_from_device_index(",
        "} // extern \"C\"");
    for (const auto &helper : {cuda_helper, rocm_helper})
    {
        const auto compact = removeAsciiWhitespace(stripCommentsAndStringLiterals(helper));
        EXPECT_NE(compact.find("!stream"), std::string::npos)
            << "GPU row-index copy helpers must require an explicit stream.";
        EXPECT_EQ(compact.find("deviceToHost"), std::string::npos);
        EXPECT_EQ(compact.find("DtoH"), std::string::npos);
        EXPECT_TRUE(compact.find("cudaStream_t") != std::string::npos ||
                    compact.find("hipStream_t") != std::string::npos)
            << "Row-index copy helpers must launch on the caller's stream.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPTerminalHiddenDeviceAcceptedRowsUseExactProducerPointer)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto external_rows_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPHiddenRowsSelectFromDeviceMetadata(",
        "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRows(");
    const auto compact_external_rows =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(external_rows_body));

    EXPECT_NE(compact_external_rows.find(
                  "cache.external_device_row_indices!=row_indices_device"),
              std::string::npos)
        << "Execution must prove that the cached graph still names the exact metadata producer address.";
    EXPECT_EQ(compact_external_rows.find("createHiddenStateRowsSelect("),
              std::string::npos)
        << "A missing or stale external binding is fatal; the hot path must not rebuild a replacement graph.";
    EXPECT_EQ(compact_external_rows.find("make_unique<ComputeGraph>"),
              std::string::npos)
        << "Device-metadata execution must consume only the pre-materialized graph family.";
    EXPECT_NE(compact_external_rows.find("executeMTPTerminalHiddenRowsCaptured("),
              std::string::npos)
        << "External row metadata selection must use the reusable captured graph lifecycle.";
    EXPECT_NE(compact_external_rows.find("orderCaptureStreamAfter("),
              std::string::npos)
        << "The selector capture stream must wait for its exact metadata producer.";
    EXPECT_NE(compact_external_rows.find("orderStreamAfterCapture("),
              std::string::npos)
        << "Downstream publication must consume the exact selector capture stream.";
    EXPECT_NE(compact_external_rows.find("capture_policy.defer_final_sync=true"),
              std::string::npos)
        << "Terminal-hidden selection must never synchronize its capture stream in the hot path.";
    EXPECT_NE(
        compact_external_rows.find(
            "capture_policy.graph_replay_plan_policy=DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph"),
        std::string::npos)
        << "A segmented terminal-hidden selector cannot enter production.";
    EXPECT_EQ(compact_external_rows.find("synchronizeStream("),
              std::string::npos);
    EXPECT_EQ(compact_external_rows.find("setSelectedRowsForReplay("),
              std::string::npos)
        << "The device-metadata helper must not mutate row indices through host replay setters.";

    const auto materialize_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeMTPTerminalHiddenRowsSelectGraph(",
        "bool DeviceGraphOrchestrator::materializeMTPTerminalHiddenPublicationGraphs(");
    const auto compact_materialize =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(materialize_body));
    EXPECT_NE(
        compact_materialize.find(
            "params.external_device_row_indices=external_device_row_indices"),
        std::string::npos)
        << "Graph setup must record the producer-owned row pointer directly in the captured stage.";
    EXPECT_EQ(
        compact_materialize.find(
            "params.workspace_buffer_name=stable_row_buffer"),
        std::string::npos)
        << "External producer ownership must not be inferred through a same-named graph workspace buffer.";

    const auto accepted_rows_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromDeviceAcceptedState(",
        "void DeviceGraphOrchestrator::noteMainForwardHiddenProducedForMTP(");
    const auto compact_accepted_rows =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(accepted_rows_body));
    EXPECT_NE(compact_accepted_rows.find("MTPSpecDecodeWorkspaceBuffers::ACCEPTED_STATE_SLOT_INDICES"),
              std::string::npos)
        << "Accepted terminal-hidden publication must consume the row indices derived from compact device metadata.";
    EXPECT_NE(compact_accepted_rows.find("mtp_spec_decode_metadata_binding_.hasWorkspace()"),
              std::string::npos)
        << "The helper must fail clearly when the persistent MTP metadata workspace is not bound.";
    EXPECT_NE(
        compact_accepted_rows.find(
            "mtp_spec_decode_metadata_binding_.devicePointers().accepted_state_slot_indices"),
        std::string::npos)
        << "Accepted-state publication must pass the metadata producer's exact device address.";

    const auto export_body = sliceBetween(
        source,
        "DeviceGraphOrchestrator::mtpAcceptedTerminalHiddenDeviceLoopGraphTemplate(",
        "bool DeviceGraphOrchestrator::executeMTPDepth0(");
    const auto compact_export =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(export_body));
    EXPECT_NE(
        compact_export.find(
            "cache.workspace_generation!=workspaceGeneration(state_.device_id)"),
        std::string::npos)
        << "Parent-loop composition must reject stale selector bindings.";
    EXPECT_NE(
        compact_export.find(
            "DeviceRowIndexSource::ExternalDeviceIndices"),
        std::string::npos);
    EXPECT_NE(
        compact_export.find(
            "MTPSpecDecodeWorkspaceBuffers::ACCEPTED_STATE_SLOT_INDICES"),
        std::string::npos)
        << "Only compact device-outcome row indices may enter the parent loop.";
    EXPECT_NE(compact_export.find("deviceLoopGraphTemplate("),
              std::string::npos)
        << "The exported selector must pass the common strict monolithic graph contract.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, RequestBatchedPrefillTerminalRowsStayDeviceOwned)
{
    const auto graph_source =
        readFile(repoRoot() / "src/v2/models/qwen/QwenGraphBase.cpp");
    const auto orchestrator_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/HiddenStateRowsSelectStage.cpp");

    const auto graph_row_select = sliceBetween(
        graph_source,
        "TensorBase *ParticipantGraphCore::maybeAddLMHeadRowSelect(",
        "std::string ParticipantGraphCore::addFinalNormToGraph(");
    const auto compact_graph_row_select =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_row_select));
    EXPECT_NE(
        compact_graph_row_select.find(
            "DeviceRowIndexSource::RequestTerminalLengths"),
        std::string::npos)
        << "Request-batched prefill must select terminal rows from resident request lengths.";
    EXPECT_NE(
        compact_graph_row_select.find(
            "row_params.request_sequence_lengths_device=request_sequence_lengths_device"),
        std::string::npos);
    EXPECT_NE(
        compact_graph_row_select.find(
            "row_params.request_row_stride=request_row_stride"),
        std::string::npos);
    EXPECT_NE(
        compact_graph_row_select.find(
            "row_params.selection_policy="
            "HiddenStateRowSelectStage::SelectionPolicy::"
            "DeviceResidentRequestLength"),
        std::string::npos)
        << "Single-request bucketed GPU LM-head selection must read the same resident length owner.";
    EXPECT_EQ(
        compact_graph_row_select.find(
            "WS_SELECTED_ROW_SCALAR"),
        std::string::npos)
        << "GPU LM-head graphs must not retain a pinned-scalar workspace seam.";

    const auto graph_kv_append = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            graph_source,
            "std::string QwenGraphBase::addKVCacheAppend(",
            "std::string QwenGraphBase::addKVCacheAndAttention(")));
    EXPECT_NE(
        graph_kv_append.find(
            "config_.grouped_mtp_verifier?"
            "KVCacheAppendSemantics::DecodeEquivalentVerifier:"
            "KVCacheAppendSemantics::Standard"),
        std::string::npos)
        << "Only the explicit grouped-verifier role may select speculative KV append semantics.";
    EXPECT_EQ(
        graph_kv_append.find(
            "config_.compute_all_position_logits&&seq_len"),
        std::string::npos)
        << "All-position logits are also used by compact ragged prefill and must "
           "never classify cache mutation semantics.";

    const auto metadata_prepare = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(");
    const auto compact_metadata_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(metadata_prepare));
    EXPECT_NE(
        metadata_prepare.find(
            "\"request_batched_prefill_resident_lengths\""),
        std::string::npos)
        << "Production perf telemetry must identify the resident-length row path.";
    EXPECT_EQ(
        compact_metadata_prepare.find(
            "uploadMTPSpecDecodeVerifierLogitRows(request_batched"),
        std::string::npos)
        << "Request prefill must never upload host terminal rows into verifier metadata.";
    EXPECT_EQ(
        orchestrator_source.find("request_batched_prefill_logit_rows_"),
        std::string::npos)
        << "The retired host terminal-row shadow must not return.";

    const auto refresh = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::refreshMTPTerminalHiddenState(",
            "bool DeviceGraphOrchestrator::ensureMTPCheckpointTerminalHidden()")));
    EXPECT_NE(
        refresh.find(
            "if(state_.device_id.is_gpu())"
            "{returnselectMTPTerminalHiddenRowsFromDeviceRequestLengths("
            "batch_size,seq_len,total_rows,producer_stream);}"),
        std::string::npos)
        << "Batched GPU terminal-hidden refresh must consume arena-resident request lengths directly.";

    const auto request_selector = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromDeviceRequestLengths(",
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromDeviceAcceptedState(")));
    EXPECT_NE(
        request_selector.find(
            "mtp_terminal_hidden_request_rows_select_caches_"),
        std::string::npos);
    EXPECT_NE(
        request_selector.find("static_cast<size_t>(request_count-1)"),
        std::string::npos)
        << "Request count, rather than prompt width, must select the captured graph identity.";
    EXPECT_NE(
        request_selector.find(
            "DeviceRowIndexSource::RequestTerminalLengths"),
        std::string::npos);
    EXPECT_NE(
        request_selector.find(
            "request_cache.request_sequence_lengths_device!="
            "static_cast<constint32_t*>(request_sequence_lengths_dev_)"),
        std::string::npos)
        << "Captured request-terminal graphs must authenticate the exact resident length binding.";
    EXPECT_NE(
        request_selector.find(
            "request_cache.request_row_stride_source!="
            "HiddenStateRowsSelectStage::RequestRowStrideSource::"
            "ExternalDeviceScalar"),
        std::string::npos)
        << "Captured request-terminal graphs must require device-owned dynamic geometry.";
    EXPECT_NE(
        request_selector.find(
            "request_cache.request_row_stride_device!="
            "request_row_stride_dev_"),
        std::string::npos)
        << "Captured request-terminal graphs must authenticate the exact resident stride binding.";
    EXPECT_EQ(request_selector.find("last_forward_request_lengths"),
              std::string::npos);
    EXPECT_EQ(request_selector.find("std::vector"), std::string::npos);

    const auto explicit_rows = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRows(\n"
            "        const std::vector<int> &row_indices,",
            "bool DeviceGraphOrchestrator::selectMTPTerminalHiddenRowsFromDeviceRequestLengths(")));
    EXPECT_NE(
        explicit_rows.find(
            "if(state_.device_id.is_gpu()){LOG_ERROR();returnfalse;}"),
        std::string::npos)
        << "Host-authored row vectors must be structurally unavailable to GPU publication.";

    const auto compact_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_source));
    EXPECT_NE(
        compact_stage.find(
            "launchDeviceGeometryRequestTerminalRowsSelectFP32("),
        std::string::npos)
        << "The stage must dispatch the prompt-width-total device-geometry row-packing kernel.";
}

/** @test Fused outcome writes publish new target rights before the logical mailbox is consumable. */
TEST(Test__GpuWorkspaceAllocationPolicy, MTPDeviceResidentPublicationMetadataStaysOnVerifierStream)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto publication_source = readFile(repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPPublication.cpp");
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp");
    const auto runner_interface =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto cuda_sampling =
        readFile(repoRoot() / "src/v2/kernels/cuda/ops/CUDASamplingKernels.cu");
    const auto rocm_sampling =
        readFile(repoRoot() / "src/v2/kernels/rocm/ops/ROCmSamplingKernels.hip");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
        "std::vector<ForwardExecutionEngine::ReplayCacheObservation>");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_source));
    const auto materialize_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            publication_source,
            "bool DeviceGraphOrchestrator::materializeMTPSpeculativeStatePublicationGraph(",
            "bool DeviceGraphOrchestrator::installMTPStatePublicationGraph(")));
    const auto lifecycle_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(",
            "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(")));
    const auto compact_cuda_sampling =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_sampling));
    const auto compact_rocm_sampling =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_sampling));

    EXPECT_NE(compact.find("!request.outcome.stream"), std::string::npos)
        << "Device-resident publication metadata must reject implicit/default GPU streams.";
    EXPECT_NE(compact.find("request.outcome.mtp_transaction"),
              std::string::npos)
        << "GPU resident publication must require the child-local transaction lease.";
    EXPECT_NE(compact.find("waitForDeviceResidentMTPTransaction("),
              std::string::npos)
        << "Publication must wait on the transaction's latest device fence.";
    EXPECT_NE(compact.find("forward_engine_->lastAllPositionVerifierForwardGraph()"),
              std::string::npos)
        << "The metadata helper must validate against the retained all-position "
           "verifier graph that produced the compact outcome.";
    EXPECT_NE(compact.find("mtp_spec_decode_metadata_binding_.hasWorkspace()"),
              std::string::npos)
        << "Publication must consume the persistent workspace family declared during graph setup.";
    EXPECT_EQ(compact.find("ensureDeviceWorkspaceAllocated("),
              std::string::npos)
        << "The decode hot path must never allocate or rebind publication workspace.";
    EXPECT_EQ(compact.find("hostToDeviceOnStream(ptrs.base_cached_tokens"),
              std::string::npos)
        << "Resident MTP publication must consume the pre-verifier device "
           "base-cache snapshot instead of uploading host base counts.";
    EXPECT_EQ(runner_interface.find("base_cached_tokens_device"),
              std::string::npos)
        << "Publication requests must not expose an alternate cache-count pointer.";
    EXPECT_NE(compact.find("mtp_publication_base_cache_snapshot_ready_"),
              std::string::npos)
        << "Publication must fail closed when the pre-verifier base-cache "
           "snapshot was not staged.";
    EXPECT_NE(compact.find("materializeMTPSpeculativeStatePublicationGraph("),
              std::string::npos)
        << "Preflight must freeze a typed capture identity rather than enqueue ad hoc kernels.";
    EXPECT_NE(compact_stage.find("enqueueDeriveSpeculativePublicationMetadata("),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.accepted_restore_rows_device"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.target_cached_tokens_device"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.accepted_state_counts_device"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.publication_ok_flags_device"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.next_condition_tokens_device"),
              std::string::npos)
        << "The same derivation pass should stage the next decode/sidecar condition token.";
    EXPECT_NE(
        materialize_body.find(
            "params.next_verifier_condition_tokens_device=static_cast<int32_t*>(stochastic_target_sample_tokens_dev_);"),
        std::string::npos)
        << "Accepted-state publication must refresh the fixed target-token bank "
           "consumed by the next verifier graph.";
    EXPECT_GE(
        countOccurrences(
            compact_stage,
            "params_.next_verifier_condition_tokens_device"),
        3u)
        << "Validation and both controller/non-controller publication routes "
           "must retain the canonical verifier-condition destination.";
    for (const auto *backend_source :
         {&compact_cuda_sampling, &compact_rocm_sampling})
    {
        EXPECT_NE(
            backend_source->find(
                "out_next_verifier_condition_tokens[request_index]=out_next_condition_tokens[request_index];"),
            std::string::npos)
            << "Each GPU backend must mirror the exact derived condition token "
               "inside its existing fused publication kernel.";
    }
    EXPECT_NE(compact_stage.find("params_.all_drafts_accepted_flags_device"),
              std::string::npos)
        << "The derivation pass must keep the all-drafts-accepted predicate device-resident.";
    EXPECT_NE(compact_stage.find("params_.stopped_flags_device"),
              std::string::npos)
        << "The derivation pass must keep stop-token state device-resident.";
    EXPECT_NE(compact_stage.find("params_.outcome_tokens_device"),
              std::string::npos)
        << "Next-token staging must consume the resident compact output-token buffer, not the host bridge.";
    EXPECT_EQ(compact.find("recordDeviceResidentLogicalSequenceStateMailbox("),
              std::string::npos)
        << "The logical-state mailbox readiness event must be recorded by the "
           "publication endpoint after KV and shifted-MTP KV publication are enqueued.";
    EXPECT_EQ(compact.find("copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
              std::string::npos)
        << "This preflight is the replacement for the host bridge dependency, not another caller of it.";
    EXPECT_EQ(compact.find("synchronizeStream("), std::string::npos)
        << "Metadata preflight must not synchronize.";
    EXPECT_EQ(compact_stage.find("synchronize"), std::string::npos)
        << "The captured publication body must contain no host or device synchronization.";
    EXPECT_EQ(compact_stage.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(compact_stage.find("hostToDevice"), std::string::npos);

    const auto canonical_ready = lifecycle_body.find(
        "recordStochasticTargetSampleReady(request_index,request.outcome.stream,true,StochasticTargetPublication::NewValue)");
    const auto old_target_retired = lifecycle_body.find(
        "clearStochasticTargetSampleReadySlot(request_index,StochasticSampleReadyClearMode::Force)");
    const auto logical_mailbox = lifecycle_body.find(
        "recordDeviceResidentLogicalSequenceStateMailbox(");
    ASSERT_NE(canonical_ready, std::string::npos)
        << "Finalization must publish the exact producer event for every refreshed target slot.";
    ASSERT_NE(old_target_retired, std::string::npos);
    ASSERT_NE(logical_mailbox, std::string::npos);
    EXPECT_LT(old_target_retired, canonical_ready)
        << "A fused new target value retires its prior slot right before granting a new one.";
    EXPECT_LT(canonical_ready, logical_mailbox)
        << "The canonical verifier condition must be visible before the accepted "
           "logical-state mailbox becomes consumable.";
    EXPECT_EQ(runner_interface.find("first_token_logical_state"), std::string::npos);
    EXPECT_EQ(runner_interface.find("first_token_request_index"), std::string::npos)
        << "Verifier input descriptors must not reintroduce transaction-varying "
           "logical-mailbox addresses as token sources.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPDeviceResidentPublicationRequiresAtomicKVAndLogicalState)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp");
    const auto support_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::supportsDeviceResidentMTPSpecStatePublication() const",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");
    const auto publish_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
        "std::vector<ForwardExecutionEngine::ReplayCacheObservation>");
    const auto lifecycle_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");
    const auto compact_support =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(support_body));
    const auto compact_publish =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(publish_body));
    const auto compact_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_source));
    const auto compact_lifecycle =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(lifecycle_body));

    EXPECT_EQ(compact_support.find("supportsMTPSpecStatePublication()"),
              std::string::npos)
        << "Device-resident grouped-outcome publication is a resident handoff "
           "capability, not permission to promote the older direct all-position "
           "verifier policy.";
    EXPECT_NE(compact_support.find("supportsDeviceResidentLogicalSequenceStatePublication()"),
              std::string::npos)
        << "DGO must advertise resident publication only when the logical-state "
           "mailbox can expose the same device-owned sequence state as KV.";
    EXPECT_NE(compact_publish.find("prepareDeviceResidentMTPSpecPublicationMetadata("),
              std::string::npos)
        << "The endpoint must complete the resident publication preflight before replay.";
    EXPECT_EQ(compact_publish.find("request.requestCount()!=1&&mtpSpecStatePublicationRequiresCapturedStage()"),
              std::string::npos)
        << "CUDA/ROCm GDN and short-conv now own per-request verifier live-state "
           "banks; resident request batches must use the batch restore hook "
           "instead of failing at the old scalar ownership guard.";
    EXPECT_EQ(publish_body.find("per-request GDN/short-conv live-state storage"),
              std::string::npos)
        << "The stale scalar-only ownership error must not remain in the "
           "promoted resident publication path.";
    EXPECT_NE(compact_publish.find("waitForPendingShiftedMTPKVReady("),
              std::string::npos)
        << "Publication must join every deferred shifted sidecar before graph replay.";
    EXPECT_NE(compact_prepare.find("supportsDeviceResidentSequenceStatePublication()"),
              std::string::npos)
        << "Preflight must ask the primary cache whether it can consume device-derived state.";
    EXPECT_NE(compact_prepare.find("supportsDeviceResidentLogicalSequenceStatePublication()"),
              std::string::npos)
        << "Preflight must separately gate the resident logical-state mailbox.";
    EXPECT_LT(compact_prepare.find("supportsDeviceResidentSequenceStatePublication()"),
              compact_prepare.find("materializeMTPSpeculativeStatePublicationGraph("));
    EXPECT_LT(compact_prepare.find("supportsDeviceResidentLogicalSequenceStatePublication()"),
              compact_prepare.find("materializeMTPSpeculativeStatePublicationGraph("))
        << "Both ownership contracts must be proven before the publication graph is built.";
    const size_t graph_preflight = compact_prepare.find(
        "materializeMTPSpeculativeStatePublicationGraph(");
    const size_t transaction_wait = compact_prepare.find(
        "waitForDeviceResidentMTPTransaction(");
    const size_t logical_row_writer = compact_publish.find(
        "waitForDeviceResidentLogicalSequenceStateRowReuse(");
    ASSERT_NE(graph_preflight, std::string::npos);
    ASSERT_NE(transaction_wait, std::string::npos);
    ASSERT_NE(logical_row_writer, std::string::npos);
    EXPECT_LT(transaction_wait, graph_preflight)
        << "The producer lease must be validated and its latest mutation event "
           "joined before a publication stage freezes shifted-cache bindings.";
    EXPECT_EQ(compact_prepare.find("waitForDeviceResidentLogicalSequenceStateRowReuse("), std::string::npos);
    EXPECT_NE(compact_prepare.find("GraphInitialSubmissionPolicy::MaterializeWithoutLaunch"), std::string::npos);
    EXPECT_LT(compact_publish.find("waitForPendingAllPositionVerifierStateReady("), logical_row_writer);
    EXPECT_LT(compact_publish.find("consumeMTPRequestPenaltyPolicyOnDevice("), logical_row_writer);
    EXPECT_LT(logical_row_writer, compact_publish.find("executeMTPStatePublicationGraph("))
        << "Only submission may acquire the writer, after all fallible prelaunch prerequisites.";

    EXPECT_NE(compact_stage.find("DeviceSequenceStatePublicationRequestrequest{"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("target_cached_tokens_device=params_.target_cached_tokens_device+request_index"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("accepted_state_counts_device=params_.accepted_state_counts_device+request_index"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("publication_ok_flags_device=params_.publication_ok_flags_device+request_index"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("publishSequenceStateFromDeviceMetadata("),
              std::string::npos)
        << "The captured stage must own primary and shifted KV mutation.";
    EXPECT_NE(compact_stage.find("enqueueDeriveShiftedSpeculativePublicationMetadataFromPrimary("),
              std::string::npos)
        << "The stage must derive each shifted-depth target and delta count on device.";
    EXPECT_NE(compact_stage.find("params_.shifted_target_cached_tokens_device"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.shifted_accepted_state_counts_device"),
              std::string::npos);
    EXPECT_NE(compact_stage.find("params_.shifted_kv_caches"),
              std::string::npos)
        << "Shifted MTP caches must be part of the same captured transaction.";
    EXPECT_NE(compact_stage.find("MTPDeviceVerifierStatePublicationShapeshape{"),
              std::string::npos)
        << "Resident GPU publication should describe request shape without "
           "building synthetic host step plans.";
    EXPECT_EQ(compact_stage.find("MTPSpecStepPlan"),
              std::string::npos)
        << "Resident GPU publication must not synthesize host scalar plans for recurrent state.";
    EXPECT_EQ(compact_stage.find("MTPSpecStepPlanBatch"),
              std::string::npos)
        << "Resident GPU publication must not synthesize host batch plans for recurrent state.";
    EXPECT_NE(compact_stage.find("publishAcceptedMTPSpecStateFromDeviceVerifierRow("),
              std::string::npos)
        << "Scalar captured publication keeps the single-request device-indexed helper.";
    EXPECT_NE(compact_stage.find("publishAcceptedMTPSpecStateFromDeviceVerifierRows("),
              std::string::npos)
        << "Request-batched resident publication must restore GDN/short-conv "
           "state through the batch hook once, not by looping the scalar helper.";
    EXPECT_NE(compact_stage.find("params_.accepted_restore_rows_device"),
              std::string::npos)
        << "Captured recurrent-state publication must consume compact GPU row metadata.";

    EXPECT_NE(compact_publish.find("executeMTPStatePublicationGraph("),
              std::string::npos)
        << "The endpoint must replay the strict captured publication graph.";
    EXPECT_NE(compact_publish.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState("),
              std::string::npos)
        << "Terminal hidden must be selected from the accepted device row.";
    EXPECT_NE(compact_publish.find("finalizeMTPSpeculativeStatePublicationLaunch("),
              std::string::npos);
    EXPECT_LT(compact_publish.find("executeMTPStatePublicationGraph("),
              compact_publish.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState("));
    EXPECT_LT(compact_publish.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState("),
              compact_publish.find("finalizeMTPSpeculativeStatePublicationLaunch("))
        << "Lifecycle readiness cannot be published until KV, recurrent state, and terminal hidden are enqueued.";

    EXPECT_NE(compact_lifecycle.find("handleLivePrefixReplayStateAfterMutation("),
              std::string::npos)
        << "Finalization must advance the live epoch before publishing consumer readiness.";
    EXPECT_NE(compact_lifecycle.find("recordDeviceResidentLogicalSequenceStateMailbox("),
              std::string::npos)
        << "The lifecycle boundary must record the resident logical-state mailbox.";
    EXPECT_NE(compact_lifecycle.find("recordAcceptedSpecPublicationReady("),
              std::string::npos);
    EXPECT_LT(compact_lifecycle.find("handleLivePrefixReplayStateAfterMutation("),
              compact_lifecycle.find("recordDeviceResidentLogicalSequenceStateMailbox("))
        << "Mailbox epoch must match the live state produced by direct publication.";
    EXPECT_NE(lifecycle_body.find("device_resident_kv_sequence_state_publications"),
              std::string::npos)
        << "Successful captured publication should be visible in perf counters.";
    EXPECT_NE(compact_publish.find("returntrue;"),
              std::string::npos)
        << "The endpoint must complete without a host adoption phase.";
    EXPECT_EQ(compact_publish.find("copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
              std::string::npos)
        << "Captured publication must not quietly fall back to a compatibility host bridge.";
    EXPECT_EQ(compact_publish.find("materializeDeviceSpeculativeOutcomesForHostPlan("),
              std::string::npos)
        << "Captured publication must not depend on host-plan materialization.";
    EXPECT_EQ(compact_publish.find("materializeDeviceSpeculativeOutcomesForHostResponse("),
              std::string::npos)
        << "Captured publication must not depend on host-response materialization.";
    EXPECT_EQ(compact_stage.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(compact_stage.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(compact_stage.find("synchronize"), std::string::npos)
        << "The captured transaction body must remain allocation-free and stream ordered.";
}

/**
 * @brief Keep logical verifier width and captured storage stride producer-owned.
 *
 * Dynamic scalar MTP reuses a bounded physical graph bucket for several logical
 * depths. The compact outcome producer is the only component that can prove
 * which graph actually ran, so later publication callers must not be able to
 * redeclare either cardinality. This source contract catches the exact class of
 * stale geometry handoff that previously opened a mailbox writer transaction
 * before publication discovered a row mismatch.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MTPCompactOutcomeIsTheSolePublicationGeometryAuthority)
{
    const auto root = repoRoot();
    const auto metadata_header = readFile(
        root / "src/v2/execution/mtp/MTPSpecDecodeMetadata.h");
    const auto runner_interface = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto outcome = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_interface,
            "struct DeviceSpeculativeOutcomeHandle",
            "struct DeviceGenerationTerminalRequestResult")));
    const auto publication_request = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_interface,
            "struct DeviceSpeculativePublicationRequest",
            "struct DeviceResidentLogicalSequenceStateHandle")));
    const auto seal = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::sealDeviceSpeculativeOutcomeVerifierGeometry(",
            "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(")));
    const auto prepare = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
            "std::vector<ForwardExecutionEngine::ReplayCacheObservation>")));
    const auto set_plan = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::setMTPSpecVerifierInputPlan(",
            "void DeviceGraphOrchestrator::clearMTPSpecVerifierInputPlan(")));

    EXPECT_NE(outcome.find("intlogical_verifier_rows_per_request=0;"),
              std::string::npos);
    EXPECT_NE(outcome.find("intphysical_verifier_rows_per_request=0;"),
              std::string::npos);
    EXPECT_EQ(publication_request.find("intrequest_count="), std::string::npos);
    EXPECT_EQ(publication_request.find("intmax_draft_tokens="),
              std::string::npos);
    EXPECT_NE(publication_request.find("returnoutcome.request_count;"),
              std::string::npos);
    EXPECT_NE(
        publication_request.find(
            "returnoutcome.logical_verifier_rows_per_request;"),
        std::string::npos);
    EXPECT_NE(
        publication_request.find(
            "returnoutcome.physical_verifier_rows_per_request;"),
        std::string::npos);

    EXPECT_NE(seal.find("lastAllPositionVerifierForwardGraph()"),
              std::string::npos);
    EXPECT_NE(
        seal.find("mtpVerifierPhysicalWidthPolicyForRequest("),
        std::string::npos)
        << "Outcome sealing must resolve graph width through the same typed "
           "controller-ownership policy as verifier capture.";
    EXPECT_NE(seal.find("mtpVerifierPhysicalPaddedSeqLen("),
              std::string::npos);
    EXPECT_NE(
        seal.find(
            "handle->logical_verifier_rows_per_request=logical_rows_per_request;"),
        std::string::npos);
    EXPECT_NE(
        seal.find(
            "handle->physical_verifier_rows_per_request=graph_physical_rows;"),
        std::string::npos);
    EXPECT_GE(
        countOccurrences(
            orchestrator_source,
            "sealDeviceSpeculativeOutcomeVerifierGeometry("),
        4U)
        << "Every GPU compact outcome family must seal retained graph geometry.";

    EXPECT_NE(
        prepare.find("mtpVerifierPhysicalWidthPolicyForRequest("),
        std::string::npos)
        << "Publication must not reconstruct dynamic graph geometry from a "
           "logical row count.";
    EXPECT_NE(prepare.find("mtpVerifierPhysicalPaddedSeqLen("),
              std::string::npos);
    EXPECT_NE(
        prepare.find(
            "verifier_graph->signature.seq_len!=request.physicalVerifierRowsPerRequest()"),
        std::string::npos)
        << "Publication must address the retained graph by its physical stride.";
    EXPECT_EQ(metadata_header.find("setShape("), std::string::npos)
        << "Request code must not have an API capable of replacing workspace capacity.";
    EXPECT_NE(metadata_header.find("ensureCapacity("), std::string::npos)
        << "Graph-family setup must reserve metadata through a monotonic API.";
    EXPECT_EQ(
        set_plan.find("mtp_spec_decode_metadata_binding_.ensureCapacity("),
        std::string::npos)
        << "Installing active request geometry must never resize metadata storage.";
    EXPECT_NE(
        set_plan.find(
            "metadata_capacity.max_draft_tokens<physical_row_count"),
        std::string::npos)
        << "A bounded verifier request must prove its physical bucket fits the setup-owned capacity.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, DGODeviceLogicalStateMailboxOwnsArenaRowsAcrossWorkspaceRebind)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto publication_stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp");
    const auto orchestration_source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto orchestration_header =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.h");
    const auto runner_interface =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto stage_interface =
        readFile(repoRoot() / "src/v2/execution/compute_stages/IComputeStage.h");
    const auto attention_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/AttentionComputeStage.h");
    const auto attention_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/AttentionComputeStage.cpp");
    const auto embedding_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/EmbeddingStage.h");
    const auto kv_append_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/KVCacheAppendStage.h");
    const auto gdn_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.h");
    const auto shortconv_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.h");
    const auto rope_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/RoPEStage.h");
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_orchestration_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(orchestration_header));
    const auto compact_runner_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(runner_interface));
    const auto compact_stage_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_interface));
    const auto compact_attention_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(attention_header));
    const auto compact_attention_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(attention_source));
    const auto compact_embedding_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(embedding_header));
    const auto compact_kv_append_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(kv_append_header));
    const auto compact_gdn_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(gdn_header));
    const auto compact_shortconv_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shortconv_header));
    const auto compact_rope_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rope_header));
    const auto view_body = sliceBetween(
        source,
        "DeviceGraphOrchestrator::deviceResidentLogicalSequenceState() const",
        "bool DeviceGraphOrchestrator::recordDeviceResidentLogicalSequenceStateMailbox(");
    const auto record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordDeviceResidentLogicalSequenceStateMailbox(",
        "bool DeviceGraphOrchestrator::admitDeviceResidentLogicalSequenceStateRead(");
    const auto wait_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::admitDeviceResidentLogicalSequenceStateRead(",
        "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateRowReuse(");
    const auto writer_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateRowReuse(",
        "bool DeviceGraphOrchestrator::\n"
        "        recordDeviceResidentLogicalSequenceStateReadCompletion(");
    const auto resident_shifted_commit_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowFromDeviceResidentLogicalState(",
        "bool DeviceGraphOrchestrator::commitMTPShiftedRowsFromDeviceOutcome(");
    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto resident_sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(",
        "bool DeviceGraphOrchestrator::forwardMTPAndSampleGreedy(");
    const auto resident_target_publication_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishDeviceResidentConditionTokenToTargetSampleSlot(",
        "int DeviceGraphOrchestrator::sampleStochasticDistributionOnDevice(");
    const auto live_prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
        "const float *DeviceGraphOrchestrator::getAllPositionLogits() const");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
        "std::vector<ForwardExecutionEngine::ReplayCacheObservation>");
    const auto direct_publish_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(");
    const auto publication_lifecycle_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");
    const auto workspace_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::ensureDeviceWorkspaceAllocated(",
        "uint64_t DeviceGraphOrchestrator::workspaceGeneration(");
    const auto compact_view =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(view_body));
    const auto compact_record =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(record_body));
    const auto compact_wait =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(wait_body));
    const auto compact_writer =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(writer_body));
    const auto compact_resident_shifted_commit =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(resident_shifted_commit_body));
    const auto compact_sidecar =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sidecar_body));
    const auto compact_resident_sidecar =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(resident_sidecar_body));
    const auto compact_resident_target_publication =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(resident_target_publication_body));
    const auto compact_live_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(live_prepare_body));
    const auto compact_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_direct_publish =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(direct_publish_body));
    const auto compact_publication_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(publication_stage_source));
    const auto compact_publication_lifecycle =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(publication_lifecycle_body));
    const auto compact_workspace =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(workspace_body));
    const auto clear_mailbox_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::clearDeviceResidentLogicalSequenceStateMailbox()",
        "bool DeviceGraphOrchestrator::retireConsumedMTPConditionInputMailbox(");
    const auto condition_mailbox_retirement_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::retireConsumedMTPConditionInputMailbox(",
        "void DeviceGraphOrchestrator::retireDeviceResidentMTPTransaction()");
    const auto compact_clear_mailbox =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(clear_mailbox_body));
    const auto compact_condition_mailbox_retirement =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(condition_mailbox_retirement_body));
    const auto retire_transaction_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::retireDeviceResidentMTPTransaction()",
        "DeviceResidentMTPTransactionLease");
    const auto compact_retire_transaction =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(retire_transaction_body));
    const auto planner_helper_body = sliceBetween(
        orchestration_source,
        "std::optional<int> OrchestrationRunner::currentDecodeTransactionPositionForPlanning(",
        "void OrchestrationRunner::recordMTPDepthZeroBypass()");
    const auto compact_planner_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(planner_helper_body));
    const auto prefill_planning_initializer_body = sliceBetween(
        orchestration_source,
        "bool OrchestrationRunner::initializeDecodeTransactionPlanningPositionAfterPrefill(",
        "bool OrchestrationRunner::advanceDecodeTransactionPlanningPositionAfterForward(");
    const auto compact_prefill_planning_initializer =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(prefill_planning_initializer_body));
    const auto decode_position_advance_body = sliceBetween(
        orchestration_source,
        "bool OrchestrationRunner::advanceDecodeTransactionPlanningPositionAfterForward(",
        "bool OrchestrationRunner::publishDecodeTransactionPlanningPositionAfterMTPCommit(");
    const auto compact_decode_position_advance =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(decode_position_advance_body));
    const auto mtp_commit_position_publish_body = sliceBetween(
        orchestration_source,
        "bool OrchestrationRunner::publishDecodeTransactionPlanningPositionAfterMTPCommit(",
        "std::optional<int> OrchestrationRunner::currentDecodeTransactionPositionForPlanning(");
    const auto compact_mtp_commit_position_publish =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(mtp_commit_position_publish_body));
    const auto prefill_body = sliceBetween(
        orchestration_source,
        "bool OrchestrationRunner::prefill(const std::vector<int32_t> &prompt_tokens)",
        "bool OrchestrationRunner::supportsPrefillBatch(int request_batch) const");
    const auto compact_prefill =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prefill_body));
    const auto decode_mtp_body =
        sliceBetween(
            orchestration_source,
            "std::optional<std::string> OrchestrationRunner::verifyCommittedPrefixReplay(",
            "GenerationResult OrchestrationRunner::decodeOrdinaryDeviceResidentGeneration()") +
        "\n" +
        sliceBetween(
            orchestration_source,
            "GenerationResult OrchestrationRunner::decodeStepMTP()",
            "bool OrchestrationRunner::freezeMoEExpertOverlayPlanForLoadedModel()");
    const auto compact_decode_mtp =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(decode_mtp_body));
    const auto decode_step_body = sliceBetween(
        orchestration_source,
        "GenerationResult OrchestrationRunner::decodeStep()",
        "void OrchestrationRunner::setDecodeStepTokenBudget(");
    const auto compact_decode_step =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(decode_step_body));
    EXPECT_NE(compact_runner_interface.find("structDeviceResidentLogicalSequenceStateHandle"),
              std::string::npos);
    EXPECT_NE(compact_runner_interface.find("virtualDeviceResidentLogicalSequenceStateHandledeviceResidentLogicalSequenceState()const"),
              std::string::npos)
        << "The resident logical state handoff must be a typed runner contract.";
    EXPECT_EQ(
        compact_runner_interface.find(
            "virtualboolrebindDeviceResidentLogicalStateAfterDiagnosticRestore(intrequest_count)"),
        std::string::npos)
        << "CPU-only row-replay diagnostics must not leave a dead GPU mailbox rebind surface.";
    EXPECT_EQ(
        compact_decode_mtp.find(
            "refresh_resident_condition_handles_after_replay_diagnostic"),
        std::string::npos);
    EXPECT_NE(
        decode_mtp_body.find(
            "commit_replay_check_serial_output_token_mismatches"),
        std::string::npos)
        << "The oracle must compare every grouped output transition with serial replay, not only the final continuation.";
    EXPECT_NE(
        compact_decode_mtp.find(
            "i+1<tokens_to_replay.size()?tokens_to_replay[i+1]:expected_next_token"),
        std::string::npos)
        << "Every replayed row must name its exact next grouped token or final ready token.";
    EXPECT_NE(compact_runner_interface.find("virtualboolforwardMTPFromDeviceResidentLogicalStateForDeviceSampling("),
              std::string::npos)
        << "The next sidecar row must have a typed resident-state entry point.";
    EXPECT_EQ(compact_runner_interface.find("virtualbooladoptDeviceResidentMTPSpecPublishedHostState("),
              std::string::npos)
        << "Direct device publication must not expose a backend host-adoption hook.";
    EXPECT_EQ(compact_runner_interface.find("hostLogicalStateMirrorsDeviceResidentState"),
              std::string::npos)
        << "Resident state ownership must not be weakened by a host-mirror freshness API.";
    EXPECT_NE(compact_runner_interface.find("stream!=nullptr"),
              std::string::npos)
        << "Consumers must not be able to treat the default/null stream as valid.";
    EXPECT_NE(compact_runner_interface.find("ready_event!=nullptr"),
              std::string::npos)
        << "The resident logical-state handle must expose an event for stream-ordered waits.";
    EXPECT_NE(compact_runner_interface.find("boolcoversRequest(intrequest_index)const"),
              std::string::npos)
        << "Resident logical-state handles should centralize validity and bounds checks.";
    EXPECT_NE(compact_runner_interface.find("nextConditionTokenDeviceForRequest(intrequest_index)const"),
              std::string::npos);
    EXPECT_NE(compact_runner_interface.find("targetPositionDeviceForRequest(intrequest_index)const"),
              std::string::npos);

    EXPECT_NE(compact_header.find("structDeviceResidentLogicalSequenceStateMailbox"),
              std::string::npos);
    EXPECT_NE(compact_header.find("structDeviceResidentLogicalSequenceStateStorage"),
              std::string::npos)
        << "Published logical state needs an owner whose lifetime is independent of graph workspace.";
    EXPECT_NE(compact_header.find("staticconstexprsize_tkFieldCount=7"),
              std::string::npos)
        << "Every request-lifetime logical field and the independent initialization scratch must have a dedicated persistent row.";
    EXPECT_NE(compact_header.find("boolbindPublicationOutputs(MTPSpecDecodeMetadataDevicePointers*pointers,intrequest_count)const"),
              std::string::npos)
        << "Publication kernels must be redirected structurally to the persistent arena owner.";
    EXPECT_NE(compact_header.find("boolmarkPublished(intrequest_count,uint64_tlive_state_epoch)"),
              std::string::npos)
        << "The durable arena owner must track publication independently of the mailbox view.";
    EXPECT_NE(compact_header.find("boolhasLivePublication(uint64_tlive_state_epoch)const"),
              std::string::npos);
    EXPECT_NE(compact_header.find("boolaliasesSameRowsAs(constDeviceResidentLogicalSequenceStateStorage&other)const"),
              std::string::npos)
        << "Workspace growth needs a complete stable-row identity check.";
    EXPECT_EQ(compact_header.find("device_resident_logical_sequence_host_mirror_epoch_"),
              std::string::npos)
        << "DGO must keep one logical-state owner, not a resident mailbox plus a host freshness epoch.";
    EXPECT_NE(compact_header.find("boolownsHandle(constDeviceResidentLogicalSequenceStateHandle&handle,uint64_tcurrent_live_state_epoch)const"),
              std::string::npos)
        << "Mailbox ownership must be checked structurally, not open-coded by each consumer.";
    EXPECT_EQ(compact_header.find(
                  "retargetDeviceResidentLogicalSequenceStateMailboxAfterShiftedKVMutation("),
              std::string::npos)
        << "Resident shifted-KV commits consume one-shot mailboxes instead of "
           "laundering old values into a fresh live-state epoch.";
    EXPECT_NE(compact_header.find("DeviceResidentLogicalSequenceStateHandledeviceResidentLogicalSequenceState()constoverride"),
              std::string::npos);
    EXPECT_NE(compact_header.find("forwardMTPFromDeviceResidentLogicalStateForDeviceSampling("),
              std::string::npos);
    EXPECT_NE(compact_header.find("target_positions_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("target_sequence_lengths_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("accepted_state_counts_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("next_condition_tokens_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("all_drafts_accepted_flags_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("stopped_flags_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("publication_ok_flags_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("producer_stream=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_header.find("std::shared_ptr<void>ready_event"),
              std::string::npos);
    EXPECT_NE(compact_header.find("live_state_epoch=0"),
              std::string::npos);
    EXPECT_NE(
        compact_header.find(
            "enumclassDeviceResidentLogicalStatePublicationKind:uint8_t"),
        std::string::npos)
        << "Every resident logical-state writer must select typed publication provenance.";
    EXPECT_NE(compact_header.find("publication_generation=0"),
              std::string::npos)
        << "Stable arena addresses require a monotonic generation to disambiguate publications.";
    EXPECT_NE(compact_header.find(
                  "DeviceResidentLogicalStatePublicationKindpublication_kind"),
              std::string::npos);
    EXPECT_NE(compact_header.find("handle.target_sequence_lengths_device==target_sequence_lengths_device"),
              std::string::npos)
        << "Ownership checks must include the sequence-length pointer, not just positions.";
    EXPECT_NE(compact_header.find("handle.accepted_state_counts_device==accepted_state_counts_device"),
              std::string::npos)
        << "Ownership checks must include the accepted-state count pointer.";
    EXPECT_NE(compact_header.find("handle.all_drafts_accepted_flags_device==all_drafts_accepted_flags_device"),
              std::string::npos)
        << "Ownership checks must include the all-drafts-accepted predicate pointer.";
    EXPECT_NE(compact_header.find("handle.stopped_flags_device==stopped_flags_device"),
              std::string::npos)
        << "Ownership checks must include the stop-token predicate pointer.";
    EXPECT_NE(compact_header.find("handle.ready_event==ready_event.get()"),
              std::string::npos);

    EXPECT_NE(compact_view.find("mailbox.live_state_epoch!=live_replay_state_epoch_"),
              std::string::npos)
        << "Stale workspace mailbox pointers must not be exposed after live-state mutation.";
    EXPECT_NE(compact_view.find("handle.target_positions_device=mailbox.target_positions_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.target_sequence_lengths_device=mailbox.target_sequence_lengths_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.accepted_state_counts_device=mailbox.accepted_state_counts_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.next_condition_tokens_device=mailbox.next_condition_tokens_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.all_drafts_accepted_flags_device=mailbox.all_drafts_accepted_flags_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.stopped_flags_device=mailbox.stopped_flags_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.publication_ok_flags_device=mailbox.publication_ok_flags_device"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.device=state_.device_id"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.stream=mailbox.producer_stream"),
              std::string::npos);
    EXPECT_NE(compact_view.find("handle.ready_event=mailbox.ready_event.get()"),
              std::string::npos);
    EXPECT_EQ(compact_view.find("hostLogicalStateMirrorsDeviceResidentState"),
              std::string::npos);
    EXPECT_EQ(compact_view.find("device_resident_logical_sequence_host_mirror_epoch_"),
              std::string::npos)
        << "Exposing a resident handle must not consult an obsolete host-mirror epoch.";

    EXPECT_NE(compact_record.find("!producer_stream"), std::string::npos)
        << "The mailbox must preserve explicit stream ownership.";
    EXPECT_EQ(compact_record.find("backend->createEvent("),
              std::string::npos)
        << "Logical-state publication is a decode hot path and must use its "
           "setup-owned readiness event.";
    EXPECT_NE(compact_record.find(
                  "device_resident_logical_sequence_state_ready_event_"),
              std::string::npos);
    EXPECT_NE(compact_record.find("backend->recordEvent("),
              std::string::npos)
        << "Mailbox readiness must be a stream-ordered event, not a host sync.";
    EXPECT_EQ(compact_record.find("synchronizeStream("),
              std::string::npos)
        << "Recording a resident logical-state mailbox must not synchronize.";
    EXPECT_NE(compact_record.find("device_resident_logical_sequence_state_storage_.validFor(request_count)"),
              std::string::npos);
    EXPECT_NE(compact_record.find("mailbox.target_positions_device=device_resident_logical_sequence_state_storage_.target_cached_tokens_device"),
              std::string::npos)
        << "The mailbox must publish the arena row, never transient verifier workspace.";
    EXPECT_NE(compact_record.find("mailbox.target_sequence_lengths_device=device_resident_logical_sequence_state_storage_.target_cached_tokens_device"),
              std::string::npos)
        << "Target cached tokens are both next position and sequence length.";
    EXPECT_NE(compact_record.find("mailbox.accepted_state_counts_device=device_resident_logical_sequence_state_storage_.accepted_state_counts_device"),
              std::string::npos)
        << "The mailbox must expose the accepted-state count that defines the correction replay boundary.";
    EXPECT_NE(compact_record.find("mailbox.next_condition_tokens_device=device_resident_logical_sequence_state_storage_.next_condition_tokens_device"),
              std::string::npos);
    EXPECT_NE(compact_record.find("mailbox.all_drafts_accepted_flags_device=device_resident_logical_sequence_state_storage_.all_drafts_accepted_flags_device"),
              std::string::npos);
    EXPECT_NE(compact_record.find("mailbox.stopped_flags_device=device_resident_logical_sequence_state_storage_.stopped_flags_device"),
              std::string::npos);
    EXPECT_NE(compact_record.find("mailbox.publication_ok_flags_device=device_resident_logical_sequence_state_storage_.publication_ok_flags_device"),
              std::string::npos);
    EXPECT_EQ(compact_record.find("ptrs."), std::string::npos)
        << "Mailbox publication must be incapable of retaining a reallocatable workspace pointer.";
    EXPECT_NE(compact_record.find(
                  "mailbox.ready_event=device_resident_logical_sequence_state_ready_event_"),
              std::string::npos);
    EXPECT_NE(compact_record.find("mailbox.live_state_epoch=live_replay_state_epoch_"),
              std::string::npos);
    EXPECT_NE(compact_record.find(
                  "mailbox.publication_generation=++device_resident_logical_state_publication_generation_"),
              std::string::npos)
        << "Each overwrite of the durable mailbox row must receive a distinct generation.";
    EXPECT_NE(compact_record.find("mailbox.publication_kind=publication_kind"),
              std::string::npos)
        << "Publication provenance must be recorded beside the producer event.";
    EXPECT_NE(compact_record.find("device_resident_logical_sequence_state_storage_.markPublished(request_count,live_replay_state_epoch_)"),
              std::string::npos)
        << "Publication liveness belongs to the arena owner, not only its clearable mailbox view.";
    EXPECT_NE(compact_record.find("device_resident_logical_sequence_state_mailbox_=mailbox"),
              std::string::npos);
    EXPECT_EQ(compact_record.find("device_resident_logical_sequence_host_mirror_epoch_"),
              std::string::npos)
        << "Recording a resident mailbox must establish ownership directly.";
    EXPECT_EQ(compact_clear_mailbox.find("device_resident_logical_sequence_host_mirror_epoch_"),
              std::string::npos)
        << "Mailbox cleanup must not maintain a retired host freshness owner.";
    EXPECT_EQ(compact_clear_mailbox.find("retirePublication("),
              std::string::npos)
        << "Metadata preparation may clear a view while issued arena handles remain live.";
    EXPECT_NE(
        compact_condition_mailbox_retirement.find(
            "mailbox.publication_generation!=publication_generation"),
        std::string::npos)
        << "Condition retirement must name the exact admitted mailbox generation.";
    EXPECT_NE(
        compact_condition_mailbox_retirement.find(
            "completion.stream==completed_stream&&completion.validFor("
            "publication_generation)"),
        std::string::npos)
        << "A condition input cannot retire before its exact graph reader has "
           "published completion.";
    EXPECT_NE(
        compact_condition_mailbox_retirement.find(
            "device_resident_logical_sequence_state_mailbox_.clear()"),
        std::string::npos);
    EXPECT_NE(
        compact_condition_mailbox_retirement.find(
            "device_resident_logical_sequence_state_storage_.retirePublication()"),
        std::string::npos)
        << "A consumed condition input must stop masquerading as post-graph "
           "logical cursor; canonical device KV owns that count.";
    EXPECT_EQ(
        compact_condition_mailbox_retirement.find("synchronize"),
        std::string::npos)
        << "Typed condition retirement is metadata-only and must not block the host.";
    EXPECT_NE(
        condition_mailbox_retirement_body.find(
            "device_resident_mtp_condition_input_mailbox_retirements"),
        std::string::npos)
        << "The condition-consumption transition must remain observable.";
    EXPECT_NE(
        compact_live_prepare.find(
            "input.execution_role==ForwardExecutionRole::MTPCondition&&!retireConsumedMTPConditionInputMailbox("),
        std::string::npos)
        << "Every MTP-condition graph must retire its consumed input from the "
           "shared forward-completion lifecycle.";
    EXPECT_NE(compact_retire_transaction.find(
                  "device_resident_logical_sequence_state_storage_.retirePublication()"),
              std::string::npos)
        << "The ordinary request-scoped boundary must continue to retire durable logical values.";
    EXPECT_NE(record_body.find("device_resident_logical_state_mailboxes"),
              std::string::npos)
        << "Mailbox creation should be visible in perf counters.";
    EXPECT_NE(record_body.find("device_resident_logical_state_arena_publications"),
              std::string::npos)
        << "The real persistent-storage path should have a dedicated integration counter.";

    EXPECT_NE(compact_wait.find("mailbox.live_state_epoch!=live_replay_state_epoch_"),
              std::string::npos);
    EXPECT_NE(compact_wait.find("backend->streamWaitEvent("),
              std::string::npos)
        << "Mailbox consumers must wait on the producer event from their own explicit stream.";
    EXPECT_EQ(compact_wait.find("synchronizeStream("),
              std::string::npos)
        << "Mailbox consumption must not synchronize the host.";
    EXPECT_NE(wait_body.find("device_resident_logical_state_mailbox_waits"),
              std::string::npos)
        << "Mailbox waits should be visible in perf counters.";

    EXPECT_EQ(source.find(
                  "retargetDeviceResidentLogicalSequenceStateMailboxAfterShiftedKVMutation"),
              std::string::npos)
        << "A shifted-KV mutation must not launder a consumed logical mailbox "
           "into the next live-state epoch.";
    EXPECT_NE(compact_resident_shifted_commit.find(
                  "clearDeviceResidentLogicalSequenceStateMailbox()"),
              std::string::npos)
        << "The resident shifted-row committer must consume its one-shot mailbox.";
    EXPECT_NE(resident_shifted_commit_body.find(
                  "device_resident_logical_state_mailbox_consumptions"),
              std::string::npos)
        << "Mailbox consumption must remain visible to integration perfstats.";

    EXPECT_NE(compact_sidecar.find("constvoid*position_ids_device_override"),
              std::string::npos)
        << "Sidecar replay must be able to consume device-resident position rows.";
    EXPECT_NE(compact_sidecar.find("input.position_ids_device=effective_position_ids_device"),
              std::string::npos);
    EXPECT_NE(compact_sidecar.find("cached_input.position_ids_device=effective_position_ids_device"),
              std::string::npos);
    EXPECT_NE(compact_sidecar.find("DeviceResidentLogicalStateReadScope"),
              std::string::npos)
        << "Sidecar replay must own a scoped reader until resident next-token/position work is enqueued.";
    EXPECT_NE(compact_sidecar.find("stage->updateDynamicDevicePositionIds("),
              std::string::npos)
        << "Device position rows must reach dynamic graph-replay stages.";
    EXPECT_NE(compact_sidecar.find("!stage->supportsDeviceResidentDynamicPositionReplay()"),
              std::string::npos)
        << "Resident position replay must hard-fail before dynamic stages that still need host scalar positions.";
    EXPECT_LT(compact_sidecar.find("!stage->supportsDeviceResidentDynamicPositionReplay()"),
              compact_sidecar.find("stage->updateDynamicDevicePositionIds("))
        << "The sidecar must validate device-position support before binding resident rows.";
    EXPECT_NE(compact_sidecar.find("stage->type()==ComputeStageType::ROPE"),
              std::string::npos)
        << "Device positions replace only RoPE host row uploads; other dynamic stages still refresh normally.";
    EXPECT_NE(compact_sidecar.find("scalar_position_for_dynamic_params=use_device_position_ids?0:position_id"),
              std::string::npos)
        << "Device-resident replay must not feed host-shadow positions into scalar dynamic params.";

    EXPECT_NE(compact_stage_interface.find("virtualboolsupportsDeviceResidentDynamicPositionReplay()const"),
              std::string::npos)
        << "Device-resident position replay needs an explicit stage contract.";
    EXPECT_NE(compact_stage_interface.find("returnfalse;"),
              std::string::npos)
        << "The default stage contract must be a hard-fail, not an optimistic fallback.";
    EXPECT_NE(compact_attention_header.find("boolsupportsDeviceResidentDynamicPositionReplay()constoverride"),
              std::string::npos)
        << "Attention must explicitly opt in only when it can derive metadata from device cache state.";
    EXPECT_NE(compact_attention_source.find("deviceCachedTokenCountPtr(params_.layer_idx,0)!=nullptr"),
              std::string::npos)
        << "Attention device-position replay must be backed by device-resident KV counters.";
    EXPECT_EQ(compact_attention_source.find("!tq_cache&&"),
              std::string::npos)
        << "TQ now shares the canonical device count path and must not be excluded by cache type.";
    EXPECT_NE(compact_embedding_header.find("boolsupportsDeviceResidentDynamicPositionReplay()constoverride"),
              std::string::npos);
    EXPECT_NE(compact_kv_append_header.find("boolsupportsDeviceResidentDynamicPositionReplay()constoverride"),
              std::string::npos);
    EXPECT_NE(compact_gdn_header.find("boolsupportsDeviceResidentDynamicPositionReplay()constoverride"),
              std::string::npos);
    EXPECT_NE(compact_shortconv_header.find("boolsupportsDeviceResidentDynamicPositionReplay()constoverride"),
              std::string::npos);
    EXPECT_NE(compact_rope_header.find("boolsupportsDeviceResidentDynamicPositionReplay()constoverride"),
              std::string::npos);

    EXPECT_NE(compact_resident_sidecar.find("logical_state.coversRequest(request_index)"),
              std::string::npos)
        << "The sidecar consumer must bounds-check through the resident handle.";
    EXPECT_NE(compact_resident_sidecar.find("mailbox.ownsHandle(logical_state,live_replay_state_epoch_)"),
              std::string::npos)
        << "The sidecar consumer must only accept the current runner-owned mailbox.";
    EXPECT_NE(compact_resident_sidecar.find("logical_state.nextConditionTokenDeviceForRequest(request_index)"),
              std::string::npos);
    EXPECT_NE(compact_resident_sidecar.find("logical_state.targetPositionDeviceForRequest(request_index)"),
              std::string::npos);
    EXPECT_EQ(compact_resident_sidecar.find("next_condition_tokens_device+request_index"),
              std::string::npos)
        << "Resident-state consumers should not open-code request-row pointer arithmetic.";
    EXPECT_EQ(compact_resident_sidecar.find("target_positions_device+request_index"),
              std::string::npos)
        << "Resident-state consumers should not open-code request-row pointer arithmetic.";
    EXPECT_EQ(compact_resident_sidecar.find("state_.positions"),
              std::string::npos)
        << "Resident-state sidecar replay must consume device position rows instead of host-shadow positions.";
    EXPECT_NE(compact_resident_sidecar.find("executeMTPDepth0Batched("),
              std::string::npos)
        << "The resident-state handoff should feed the normal sidecar graph path.";

    EXPECT_NE(
        compact_runner_interface.find(
            "virtualboolpublishDeviceResidentConditionTokenToTargetSampleSlot("),
        std::string::npos)
        << "Resident-token preservation needs a typed ownership transition.";
    EXPECT_NE(
        compact_resident_target_publication.find(
            "logical_state.nextConditionTokenDeviceForRequest(request_index)"),
        std::string::npos);
    EXPECT_NE(
        compact_resident_target_publication.find(
            "DeviceResidentLogicalStateReadScope"),
        std::string::npos)
        << "The D2D snapshot must retain a resident reader through its copy.";
    EXPECT_NE(compact_resident_target_publication.find("backend->deviceCopyAsync("),
              std::string::npos);
    EXPECT_NE(
        compact_resident_target_publication.find(
            "recordStochasticTargetSampleReady("),
        std::string::npos)
        << "The persistent target slot must publish an event for later consumers.";
    EXPECT_EQ(compact_resident_target_publication.find("hostToDevice"),
              std::string::npos)
        << "Resident condition tokens must never round-trip through a host shadow.";
    EXPECT_EQ(compact_resident_target_publication.find("deviceToHost"),
              std::string::npos);
    EXPECT_EQ(compact_resident_target_publication.find("synchronize"),
              std::string::npos)
        << "Resident-to-target publication is stream ordered, never host synchronized.";
    EXPECT_NE(
        compact_decode_mtp.find(
            "publishDeviceResidentConditionTokenToTargetSampleSlot("),
        std::string::npos)
        << "Budget-limited direct emit must use the resident D2D handoff.";

    EXPECT_NE(compact_live_prepare.find("accepted_spec_publication_ready_.valid"),
              std::string::npos);
    EXPECT_NE(compact_live_prepare.find("device_resident_logical_sequence_state_mailbox_.valid()"),
              std::string::npos)
        << "Forward graph live-state preparation must not ignore mailbox-only handoffs.";
    EXPECT_NE(compact_live_prepare.find("admitDeviceResidentLogicalSequenceStateRead("),
              std::string::npos);

    EXPECT_EQ(compact_prepare.find("waitForDeviceResidentLogicalSequenceStateRowReuse("), std::string::npos);
    EXPECT_NE(compact_prepare.find("GraphInitialSubmissionPolicy::MaterializeWithoutLaunch"), std::string::npos);
    const auto publication_writer = compact_direct_publish.find(
        "waitForDeviceResidentLogicalSequenceStateRowReuse(request.outcome.stream,)");
    ASSERT_NE(publication_writer, std::string::npos);
    EXPECT_LT(compact_direct_publish.find("prepareDeviceResidentMTPSpecPublicationMetadata("), publication_writer);
    EXPECT_LT(compact_direct_publish.find("waitForPendingAllPositionVerifierStateReady("), publication_writer);
    EXPECT_LT(compact_direct_publish.find("consumeMTPRequestPenaltyPolicyOnDevice("), publication_writer);
    EXPECT_LT(publication_writer, compact_direct_publish.find("executeMTPStatePublicationGraph("))
        << "The original submission writer must join prior readers only after prelaunch work succeeds.";
    EXPECT_EQ(compact_prepare.find(
                  "clearDeviceResidentLogicalSequenceStateMailbox();"),
              std::string::npos)
        << "Publication preparation must not retire the mailbox outside the exclusive writer transaction.";
    const size_t writer_begin = compact_writer.find(
        "pending_device_resident_logical_state_writer_.begin(");
    const size_t writer_clear = compact_writer.find(
        "device_resident_logical_sequence_state_mailbox_.clear()",
        writer_begin);
    ASSERT_NE(writer_begin, std::string::npos);
    ASSERT_NE(writer_clear, std::string::npos);
    EXPECT_LT(writer_begin, writer_clear)
        << "The replacement transaction must close reader admission before retiring the old mailbox view.";
    EXPECT_NE(compact_prepare.find("bindPublicationOutputs(&publication_ptrs,request.requestCount())"),
              std::string::npos)
        << "The derive kernel must write request-lifetime outputs directly into arena storage.";
    EXPECT_NE(compact_header.find("pointers->target_cached_tokens=target_cached_tokens_device"),
              std::string::npos);
    EXPECT_NE(compact_header.find("pointers->next_condition_tokens=next_condition_tokens_device"),
              std::string::npos);
    EXPECT_NE(
        compact_prepare.find(
            "materializeMTPSpeculativeStatePublicationGraph(request,publication_ptrs,"),
        std::string::npos)
        << "Graph construction must consume the arena-rebound pointer bundle as one typed contract.";
    EXPECT_EQ(compact_prepare.find("recordDeviceResidentLogicalSequenceStateMailbox("),
              std::string::npos)
        << "Prepare must not record readiness before KV and shifted-MTP KV publication are enqueued.";
    EXPECT_NE(compact_publication_stage.find("publishSequenceStateFromDeviceMetadata("),
              std::string::npos)
        << "The captured stage must own every device-resident KV mutation.";
    EXPECT_NE(compact_publication_lifecycle.find("recordDeviceResidentLogicalSequenceStateMailbox("),
              std::string::npos);
    EXPECT_LT(compact_direct_publish.find("executeMTPStatePublicationGraph("),
              compact_direct_publish.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState("));
    EXPECT_LT(compact_direct_publish.find("selectMTPTerminalHiddenRowsFromDeviceAcceptedState("),
              compact_direct_publish.find("finalizeMTPSpeculativeStatePublicationLaunch("))
        << "The mailbox finalizer must run only after the captured KV transaction and terminal-hidden selector.";
    EXPECT_EQ(compact_header.find("adoptDeviceResidentMTPSpecPublishedHostState("),
              std::string::npos);
    EXPECT_EQ(compact_header.find("adoptDeviceResidentMTPSpecPublishedHostStateFromDeviceMetadata("),
              std::string::npos);
    EXPECT_EQ(compact_publication_stage.find("adoptSequenceStateFromHostMetadata("),
              std::string::npos)
        << "Direct resident publication must not repair host KV mirrors after device publication.";
    EXPECT_EQ(source.find("device_resident_host_state_metadata_d2h_wait"),
              std::string::npos)
        << "Resident logical-state freshness must not require a host metadata D2H wait.";

    const auto reset_body = sliceBetween(
        header,
        "void resetInferenceState(const InferenceStateResetRequest &request) override",
        "void clear_cache() override");
    const auto verifier_boundary_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "void DeviceGraphOrchestrator::clearMTPVerifierTransactionStateForBoundary(",
            "void DeviceGraphOrchestrator::clearLivePrefixRestoreTransientHandoffs(")));
    EXPECT_NE(removeAsciiWhitespace(stripCommentsAndStringLiterals(reset_body))
                  .find("clearDeviceResidentLogicalSequenceStateMailbox();"),
              std::string::npos)
        << "Session resets must retire the event-fenced mailbox view.";
    EXPECT_NE(
        verifier_boundary_body.find(
            "greedy_verifier_outcome_graph_transaction_={};"
            "mtp_verifier_outcome_graph_mode_="
            "MTPVerifierOutcomeGraphMode::Disabled;"),
        std::string::npos)
        << "The centralized verifier boundary must retire any armed graph-owned outcome transaction.";

    EXPECT_NE(source.find("device_resident_logical_state_workspace_rebind_survivals"),
              std::string::npos)
        << "Integration tests need proof that a live arena publication survived an actual workspace generation change.";
    EXPECT_NE(compact_workspace.find("logical_state_storage_before.hasLivePublication(live_replay_state_epoch_)"),
              std::string::npos)
        << "Workspace replacement must observe durable publication even after its mailbox view was cleared.";
    EXPECT_NE(compact_workspace.find("device_resident_logical_sequence_state_storage_.aliasesSameRowsAs(logical_state_storage_before)"),
              std::string::npos)
        << "Workspace replacement must prove every durable arena row retained its address.";
    EXPECT_EQ(compact_workspace.find("logical_mailbox_before"),
              std::string::npos)
        << "A clearable mailbox view cannot be the publication-lifetime oracle.";

    EXPECT_NE(compact_orchestration_header.find("currentDecodeTransactionPositionForPlanning("),
              std::string::npos)
        << "MTP planning reads of get_position() should be centralized.";
    EXPECT_NE(compact_orchestration_header.find(
                  "initializeDecodeTransactionPlanningPositionAfterPrefill("),
              std::string::npos);
    EXPECT_NE(compact_orchestration_header.find(
                  "std::optional<int>decode_transaction_planning_position_"),
              std::string::npos)
        << "GPU MTP graph planning needs one scheduler-owned transaction position.";
    EXPECT_EQ(compact_orchestration_header.find(
                  "device_resident_mtp_planning_position_"),
              std::string::npos)
        << "The planning scalar must not be described as a backend device-state mirror.";

    EXPECT_NE(compact_prefill_planning_initializer.find(
                  "runner_->primaryDeviceId().is_gpu()"),
              std::string::npos);
    EXPECT_NE(compact_prefill_planning_initializer.find(
                  "decode_transaction_planning_position_=committed_tokens"),
              std::string::npos)
        << "Successful GPU prefill must initialize planning from the scheduler-known prompt length.";
    EXPECT_NE(prefill_planning_initializer_body.find(
                  "gpu_decode_transaction_position_initializations"),
              std::string::npos);
    EXPECT_EQ(compact_prefill_planning_initializer.find("mtp.enabled"),
              std::string::npos)
        << "Ordinary seeded GPU decode and MTP share the same logical-position contract.";
    EXPECT_NE(compact_decode_position_advance.find(
                  "++(*decode_transaction_planning_position_)"),
              std::string::npos)
        << "Every committed one-token GPU forward must advance the scheduler position.";
    EXPECT_EQ(compact_decode_position_advance.find("runner_->get_position()"),
              std::string::npos)
        << "Advancing GPU decode planning must never observe a backend host mirror.";
    EXPECT_NE(decode_position_advance_body.find(
                  "gpu_decode_transaction_position_forward_advances"),
              std::string::npos);
    EXPECT_NE(compact_mtp_commit_position_publish.find(
                  "*decode_transaction_planning_position_!=transaction_base_tokens"),
              std::string::npos)
        << "An MTP commit must prove that its validated base still matches the "
           "scheduler transaction before publishing the next position.";
    EXPECT_NE(compact_mtp_commit_position_publish.find(
                  "decode_transaction_planning_position_="
                  "transaction_base_tokens+committed_rows"),
              std::string::npos)
        << "Validated MTP rows must advance the scheduler-owned transaction coordinate.";
    EXPECT_EQ(compact_mtp_commit_position_publish.find(
                  "deviceResidentLogicalSequenceState()"),
              std::string::npos)
        << "Scheduler position publication must not depend on a transient "
           "device-outcome mailbox.";
    EXPECT_EQ(compact_mtp_commit_position_publish.find("runner_->get_position()"),
              std::string::npos)
        << "GPU MTP commits must never recover position from a backend host mirror.";
    EXPECT_NE(compact_decode_mtp.find(
                  "publishDecodeTransactionPlanningPositionAfterMTPCommit("),
              std::string::npos)
        << "Every successful MTP state commit must publish its scheduler position.";
    EXPECT_NE(compact_prefill.find(
                  "initializeDecodeTransactionPlanningPositionAfterPrefill("),
              std::string::npos)
        << "Every successful scalar prefill path, including prefix restore, must publish its planning position.";

    EXPECT_EQ(compact_planner_helper.find("hostLogicalStateMirrorsDeviceResidentState"),
              std::string::npos)
        << "Planning must not consult a retired backend host-mirror freshness contract.";
    EXPECT_EQ(compact_planner_helper.find("deviceResidentLogicalSequenceState()"),
              std::string::npos)
        << "The transaction position is scheduler-owned and must not depend on mailbox visibility.";
    const size_t gpu_planning_guard = compact_planner_helper.find(
        "runner_->primaryDeviceId().is_gpu()");
    const size_t cpu_position_read = compact_planner_helper.find(
        "runner_->get_position()");
    ASSERT_NE(gpu_planning_guard, std::string::npos);
    ASSERT_NE(cpu_position_read, std::string::npos);
    EXPECT_LT(gpu_planning_guard, cpu_position_read)
        << "GPU planning must return or fail closed before the CPU-only backend position read.";
    EXPECT_NE(compact_planner_helper.find(
                  "decode_transaction_planning_position_.has_value()"),
              std::string::npos);
    EXPECT_NE(compact_planner_helper.find("runner_->get_position()"),
              std::string::npos)
        << "CPU planning still reads the CPU runner's canonical scalar position.";
    EXPECT_NE(planner_helper_body.find("gpu_decode_transaction_position_reads"),
              std::string::npos);
    EXPECT_NE(planner_helper_body.find("cpu_decode_position_planning_reads"),
              std::string::npos);
    EXPECT_NE(compact_decode_mtp.find("currentDecodeTransactionPositionForPlanning("),
              std::string::npos);
    EXPECT_EQ(compact_decode_mtp.find("runner_->get_position()"),
              std::string::npos)
        << "decodeStepMTP must not bypass the host-mirror freshness guard.";
    EXPECT_NE(compact_decode_step.find("currentDecodeTransactionPositionForPlanning("),
              std::string::npos)
        << "Dynamic depth-zero shifted-cache maintenance must use the same planning guard.";
    EXPECT_NE(compact_decode_step.find(
                  "advanceDecodeTransactionPlanningPositionAfterForward("),
              std::string::npos)
        << "Ordinary GPU decode must advance scheduler-owned position after forwarding the prior token.";
    EXPECT_EQ(compact_decode_step.find("runner_->get_position()"),
              std::string::npos)
        << "decodeStep must not bypass the host-mirror freshness guard for MTP planning.";
}

/**
 * @brief Enforce fan-out/fan-in ownership for reusable logical-state rows.
 *
 * The resident logical-state mailbox is a single persistent row bank. Readers
 * must fan out from the immutable publication-ready event so independent GPU
 * streams can overlap. Each stream publishes completion to its own preallocated
 * lane, and a replacement writer waits every occupied lane before its first
 * store.
 *
 * This source contract also proves that ForwardExecutionEngine pairs every
 * admitted forward-graph read with a post-launch completion hook on cache hits
 * and cache misses. The check bans synchronization, transfers, and allocation
 * from the ownership protocol so a future correctness repair cannot quietly
 * turn the device-resident path into a serial or host-mediated one.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     LogicalStateMailboxReadersFanOutAndReplacementWritersFanIn)
{
    const auto root = repoRoot();
    const auto host_interface = readFile(
        root /
        "src/v2/execution/local_execution/engine/ForwardExecutionEngine.h");
    const auto orchestrator_header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto engine_source = readFile(
        root /
        "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(host_interface));
    const auto compact_orchestrator_header =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(orchestrator_header));
    const auto compact_reader_wait =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::admitDeviceResidentLogicalSequenceStateRead(",
            "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateRowReuse(")));
    const auto compact_reader_completion =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::\n"
            "        recordDeviceResidentLogicalSequenceStateReadCompletion(",
            "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateMailboxForObservation(")));
    const auto compact_writer_wait =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::waitForDeviceResidentLogicalSequenceStateRowReuse(",
            "bool DeviceGraphOrchestrator::\n"
            "        recordDeviceResidentLogicalSequenceStateReadCompletion(")));
    const auto compact_forward_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
            "bool DeviceGraphOrchestrator::completeLiveStateForForwardGraphExecution(")));
    const auto compact_forward_complete =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::completeLiveStateForForwardGraphExecution(",
            "const float *DeviceGraphOrchestrator::getAllPositionLogits() const")));
    const auto compact_forward_read_scope =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            engine_source,
            "class ScopedForwardLiveStateRead final",
            "WorkspaceGraphParticipantRole workspaceParticipantRole(")));
    const auto compact_cache_hit =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            engine_source,
            "bool ForwardExecutionEngine::executeCacheHit(",
            "bool ForwardExecutionEngine::executePrefillWithGraphCache(")));
    const auto compact_cache_miss =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            engine_source,
            "bool ForwardExecutionEngine::executeCacheMiss(",
            "std::optional<ForwardExecutionEngine::PrefillGraphCacheSnapshot>")));
    const auto compact_prefill_execution =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            engine_source,
            "bool ForwardExecutionEngine::executePrefillWithGraphCache(",
            "bool ForwardExecutionEngine::executeCacheMiss(")));
    const auto compact_batch_advance =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::advanceMTPRequestBatchConditionOnDevice(",
            "bool DeviceGraphOrchestrator::forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots(")));

    EXPECT_NE(
        compact_interface.find(
            "virtualboolcompleteLiveStateForForwardGraphExecution("),
        std::string::npos)
        << "Forward launch ownership needs a mandatory matching completion hook.";
    EXPECT_NE(
        compact_orchestrator_header.find(
            "structPendingDeviceResidentLogicalStateWriter"),
        std::string::npos)
        << "Reader exclusion must be represented by an explicit writer transaction.";
    EXPECT_NE(
        compact_orchestrator_header.find(
            "std::shared_lock<std::shared_mutex>admission_lock"),
        std::string::npos)
        << "Every asynchronous reader must carry its admission lease until completion publication.";

    EXPECT_NE(compact_reader_wait.find("mailbox.ready_event.get()"),
              std::string::npos)
        << "Readers must fan out from the immutable publication-ready event.";
    EXPECT_NE(
        compact_reader_wait.find(
            "std::shared_lock<std::shared_mutex>read_admission("),
        std::string::npos)
        << "Reader admission must atomically exclude replacement-writer admission.";
    EXPECT_NE(
        compact_reader_wait.find(
            "pending_device_resident_logical_state_writer_.valid()"),
        std::string::npos)
        << "No reader may enter while replacement publication is incomplete.";
    EXPECT_NE(
        compact_reader_wait.find(
            "*admission_lock=std::move(read_admission)"),
        std::string::npos)
        << "The shared admission lease must outlive the host admission method.";
    EXPECT_EQ(compact_reader_wait.find("access_fence.event.get()"),
              std::string::npos)
        << "Waiting any mutable access edge at admission serializes readers.";
    EXPECT_NE(
        compact_reader_wait.find(
            "mailbox.live_state_epoch!=live_replay_state_epoch_"),
        std::string::npos)
        << "Reader admission must reject a stale publication epoch.";
    EXPECT_EQ(compact_reader_wait.find("mailbox.clear()"),
              std::string::npos)
        << "A stale reader must fail immediately; silently clearing the "
           "mailbox hides a broken lifecycle edge.";
    EXPECT_NE(compact_reader_wait.find("returnfalse;"),
              std::string::npos)
        << "A stale reader must stop inference instead of tolerating the "
           "invalid publication.";

    EXPECT_EQ(compact_reader_completion.find("streamWaitEvent("),
              std::string::npos)
        << "Reader completion must not serialize behind another reader.";
    EXPECT_NE(
        compact_reader_completion.find(
            "device_resident_logical_state_reader_completion_events_[lane]"),
        std::string::npos)
        << "Every reader stream needs a fixed independent completion lane.";
    EXPECT_NE(compact_reader_completion.find(
                  "backend->recordEvent(completion_event.get(),"),
              std::string::npos)
        << "Reader completion must publish its own lane after enqueuing work.";

    EXPECT_NE(compact_writer_wait.find(
                  "access_epoch.publication_ready_event.get()"),
              std::string::npos)
        << "The writer must wait the publication root even when there are no readers.";
    EXPECT_NE(
        compact_writer_wait.find(
            "std::unique_lock<std::shared_mutex>write_admission("),
        std::string::npos)
        << "A replacement writer must close reader admission before inspecting completion lanes.";
    EXPECT_NE(compact_writer_wait.find(
                  "lane<access_epoch.reader_stream_count"),
              std::string::npos)
        << "The replacement writer must fan in every occupied reader lane.";
    EXPECT_NE(
        compact_writer_wait.find(
            "device_resident_logical_state_reader_completion_events_[lane]"),
        std::string::npos);

    const size_t forward_admit = compact_forward_prepare.find(
        "admitDeviceResidentLogicalSequenceStateRead("
        "execution_stream,");
    const size_t forward_arm = compact_forward_prepare.find(
        "pending_device_resident_logical_state_forward_read_.stream="
        "execution_stream;");
    ASSERT_NE(forward_admit, std::string::npos);
    ASSERT_NE(forward_arm, std::string::npos);
    EXPECT_LT(forward_admit, forward_arm);
    EXPECT_NE(
        compact_forward_complete.find(
            "execution_stream!=pending.stream"),
        std::string::npos)
        << "Completion must reject a guessed or substituted stream.";
    EXPECT_NE(
        compact_forward_complete.find(
            "recordDeviceResidentLogicalSequenceStateReadCompletion("
            "execution_stream,"),
        std::string::npos);

    EXPECT_NE(
        compact_forward_read_scope.find(
            "~ScopedForwardLiveStateRead()noexcept"),
        std::string::npos)
        << "Forward admission needs lexical cleanup on every early return.";
    EXPECT_NE(
        compact_forward_read_scope.find(
            "completeOrTerminate(admission_stream_,"),
        std::string::npos)
        << "Before-launch failure cleanup must publish on the admitted stream.";
    EXPECT_NE(
        compact_forward_read_scope.find(
            "producer_stream!=admission_stream_"),
        std::string::npos)
        << "Post-launch completion must reject a substituted stream.";
    EXPECT_NE(
        compact_forward_read_scope.find(
            "host_.completeLiveStateForForwardGraphExecution("),
        std::string::npos);
    EXPECT_NE(compact_forward_read_scope.find("std::terminate()"),
              std::string::npos)
        << "A completion failure must be fatal instead of abandoning the shared lease.";

    const size_t cached_prepare = compact_cache_hit.find(
        "host.prepareLiveStateForForwardGraphExecution(");
    const size_t cached_scope = compact_cache_hit.find(
        "ScopedForwardLiveStateReadlive_state_read(", cached_prepare);
    const size_t cached_launch = compact_cache_hit.find(
        "executor_.executeDecodeWithCapturePolicy(");
    const size_t cached_complete = compact_cache_hit.find(
        "live_state_read.complete(live_state_completion_stream)",
        cached_launch);
    ASSERT_NE(cached_prepare, std::string::npos);
    ASSERT_NE(cached_scope, std::string::npos);
    ASSERT_NE(cached_launch, std::string::npos);
    ASSERT_NE(cached_complete, std::string::npos);
    EXPECT_LT(cached_prepare, cached_scope);
    EXPECT_LT(cached_scope, cached_launch);
    EXPECT_LT(cached_launch, cached_complete);
    EXPECT_NE(
        compact_cache_hit.find(
            "void*prefill_producer_stream=nullptr;"),
        std::string::npos)
        << "Prefill must carry concrete producer provenance out of its launch state machine.";
    EXPECT_NE(
        compact_cache_hit.find("&prefill_producer_stream"),
        std::string::npos);
    EXPECT_NE(
        compact_cache_hit.find(":prefill_producer_stream)"),
        std::string::npos)
        << "Live-state completion must consume the actual prefill launch stream, not reconstruct one from a cache kind.";
    EXPECT_NE(
        compact_prefill_execution.find("*out_producer_stream=stream;"),
        std::string::npos)
        << "Captured monolithic and heterogeneous prefill must return their exact launch stream.";
    EXPECT_NE(
        compact_prefill_execution.find(
            "*out_producer_stream=forward_cache.prefill_capture_stream.stream;"),
        std::string::npos)
        << "Direct warmup must return the explicit stream installed before eager launch.";

    const size_t miss_prepare = compact_cache_miss.find(
        "host.prepareLiveStateForForwardGraphExecution(");
    const size_t miss_scope = compact_cache_miss.find(
        "ScopedForwardLiveStateReadlive_state_read(", miss_prepare);
    const size_t miss_launch = compact_cache_miss.find(
        "executor_.executeWithSnapshotManifest(");
    const size_t miss_complete = compact_cache_miss.find(
        "live_state_read.complete(execution_stream)", miss_launch);
    ASSERT_NE(miss_prepare, std::string::npos);
    ASSERT_NE(miss_scope, std::string::npos);
    ASSERT_NE(miss_launch, std::string::npos);
    ASSERT_NE(miss_complete, std::string::npos);
    EXPECT_LT(miss_prepare, miss_scope);
    EXPECT_LT(miss_scope, miss_launch);
    EXPECT_LT(miss_launch, miss_complete);

    EXPECT_EQ(
        compact_batch_advance.find(
            "admitDeviceResidentLogicalSequenceStateRead("),
        std::string::npos)
        << "Request-batched advancement must use scoped readers, not an unpaired broad wait.";
    const size_t compose_read = compact_batch_advance.find(
        "DeviceResidentLogicalStateReadScopelogical_state_read(");
    const size_t compose_launch = compact_batch_advance.find(
        "backend->enqueuePrepareMTPBatchedSidecarInputs(",
        compose_read);
    const size_t compose_complete = compact_batch_advance.find(
        "logical_state_read.complete()",
        compose_launch);
    const size_t writer_wait = compact_batch_advance.find(
        "waitForDeviceResidentLogicalSequenceStateRowReuse(",
        compose_complete);
    const size_t replacement_write = compact_batch_advance.find(
        "backend->enqueueInitializeGenerationLogicalState(",
        writer_wait);
    ASSERT_NE(compose_read, std::string::npos);
    ASSERT_NE(compose_launch, std::string::npos);
    ASSERT_NE(compose_complete, std::string::npos);
    ASSERT_NE(writer_wait, std::string::npos);
    ASSERT_NE(replacement_write, std::string::npos);
    EXPECT_LT(compose_read, compose_launch);
    EXPECT_LT(compose_launch, compose_complete);
    EXPECT_LT(compose_complete, writer_wait);
    EXPECT_LT(writer_wait, replacement_write);

    const std::string ownership_protocol =
        compact_reader_wait + compact_reader_completion + compact_writer_wait +
        compact_forward_prepare + compact_forward_complete +
        compact_forward_read_scope;
    EXPECT_EQ(ownership_protocol.find("synchronize"), std::string::npos);
    EXPECT_EQ(ownership_protocol.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(ownership_protocol.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(ownership_protocol.find("malloc"), std::string::npos);
    EXPECT_EQ(ownership_protocol.find("free("), std::string::npos);
}

/**
 * @brief Keep topology-wide ExpertOverlay reader ownership scoped to one forward.
 *
 * A reader held across an entire request prevents an asynchronously published
 * placement epoch from retiring its old bank while decode continues. A main
 * forward must therefore own Acquire as a captured root and Release as its sole
 * terminal after every auxiliary lane. The host records only an immutable
 * terminal event receipt on the graph's exact stream; launching a separate
 * release graph can race captured MoE lane work and is forbidden.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     TopologyWideOverlayReaderLeaseIsOneExactForwardSubmission)
{
    const auto root = repoRoot();
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto lifecycle_header = readFile(
        root /
        "src/v2/execution/moe/MoEOverlayEpochLeaseLifecycle.h");
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_lifecycle = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(lifecycle_header));
    const auto compact_builder =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::\n"
            "        appendCapturedMainForwardMoEOverlayEpochTransaction(",
            "DeviceMoERebalanceGraphControllerState *")));
    const auto raw_builder = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::\n"
        "        appendCapturedMainForwardMoEOverlayEpochTransaction(",
        "DeviceMoERebalanceGraphControllerState *");
    const auto compact_build_forward =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "GraphBuildResult DeviceGraphOrchestrator::buildForwardGraph(",
            "void DeviceGraphOrchestrator::applyCurrentExpertPlacementToGraph(")));
    const auto compact_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
            "bool DeviceGraphOrchestrator::prepareGraphBuildStateForMaterialization(")));
    const auto compact_complete =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::completeLiveStateForForwardGraphExecution(",
            "const float *DeviceGraphOrchestrator::getAllPositionLogits() const")));
    const auto compact_maintenance_boundary =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "MoEOverlayInferenceBoundaryStatus DeviceGraphOrchestrator::\n"
            "        enqueueMoEOverlayDeviceInferenceBoundary(",
            "bool DeviceGraphOrchestrator::\n"
            "        submitHostScheduledDeviceMoERebalanceKnownNonDueBoundary()")));

    EXPECT_NE(
        compact_lifecycle.find(
            "enumclassMoEOverlayEpochLeaseState:std::uint8_t"),
        std::string::npos)
        << "Every reader, forward, and release phase must share one typed lifecycle.";
    EXPECT_NE(
        compact_lifecycle.find(
            "std::atomic<MoEOverlayEpochLeaseState>state_"),
        std::string::npos)
        << "Inference and background maintenance must observe one atomic phase.";
    EXPECT_NE(
        compact_lifecycle.find("classSubmissionfinal"),
        std::string::npos)
        << "Host enqueue and event publication must be one RAII submission recipe.";
    EXPECT_NE(
        compact_lifecycle.find("std::unique_lock<std::mutex>lock_"),
        std::string::npos)
        << "Concurrent inference and maintenance submissions must not expose partial event edges.";
    EXPECT_NE(
        compact_lifecycle.find("void*release_producer_stream_=nullptr;"),
        std::string::npos)
        << "The release ordering payload must be owned by the typed lifecycle.";
    EXPECT_NE(
        compact_lifecycle.find("publishRelease(void*producer_stream)"),
        std::string::npos)
        << "Release state and its exact producer stream must publish atomically.";
    EXPECT_EQ(
        compact_header.find("moe_overlay_epoch_release_producer_stream_"),
        std::string::npos)
        << "Device orchestration may not shadow the typed release receipt.";
    EXPECT_EQ(
        compact_lifecycle.find("AcquirePending"),
        std::string::npos)
        << "Half-submitted host operations are not semantic lease states.";
    EXPECT_EQ(
        compact_lifecycle.find("ReleaseSubmitting"),
        std::string::npos)
        << "A release becomes visible only after its immutable event is recorded.";
    EXPECT_NE(
        compact_header.find(
            "void*moe_overlay_epoch_forward_submission_stream_=nullptr;"),
        std::string::npos)
        << "The active forward receipt must retain the exact admitted stream.";

    ASSERT_FALSE(compact_builder.empty());
    EXPECT_NE(
        raw_builder.find("moe_overlay_main_forward_epoch_acquire"),
        std::string::npos);
    EXPECT_NE(
        raw_builder.find("moe_overlay_main_forward_epoch_release"),
        std::string::npos);
    EXPECT_NE(
        compact_builder.find(
            "input.execution_role==ForwardExecutionRole::MainInference"),
        std::string::npos)
        << "Only an ordinary main forward receives these boundaries; MTP owns its parent transaction.";
    EXPECT_NE(
        compact_builder.find(
            "graph.addDependency(root,kAcquireNode);"),
        std::string::npos);
    EXPECT_NE(
        compact_builder.find(
            "graph.addDependency(kReleaseNode,leaf);"),
        std::string::npos);
    EXPECT_NE(
        compact_builder.find("graph.advanceTerminal(prior_terminal,kReleaseNode);"),
        std::string::npos)
        << "Release must replace exactly the original terminal, after every original leaf.";
    EXPECT_NE(
        compact_build_forward.find(
            "appendCapturedMainForwardMoEOverlayEpochTransaction("),
        std::string::npos)
        << "The production forward builder must install the transaction.";

    const size_t maintenance_join = compact_prepare.find(
        "waitForPendingDeviceMoERebalanceMaintenance(");
    const size_t admission_call = compact_prepare.find(
        "admit_forward_epoch();", maintenance_join);
    ASSERT_NE(maintenance_join, std::string::npos);
    ASSERT_NE(admission_call, std::string::npos);
    EXPECT_LT(maintenance_join, admission_call)
        << "Admission must join prior maintenance before launching the captured acquire.";

    const auto compact_captured_prepare =
        sliceBetween(
            compact_prepare,
            "if(epoch_submission_policy==Policy::CapturedMainTransaction)",
            "elseif");
    ASSERT_FALSE(compact_captured_prepare.empty());
    EXPECT_NE(
        compact_captured_prepare.find(
            "MoEOverlayEpochLeaseState::CapturedMainForward"),
        std::string::npos);
    EXPECT_NE(
        compact_captured_prepare.find("backend->streamWaitEvent("),
        std::string::npos)
        << "A later graph must consume the prior immutable terminal receipt.";
    EXPECT_EQ(
        compact_captured_prepare.find(
            "acquireMoEOverlayEpochForExternalTransaction("),
        std::string::npos)
        << "The host may not launch an acquire graph beside a captured main transaction.";

    const size_t exact_stream_check = compact_complete.find(
        "execution_stream!=moe_overlay_epoch_forward_submission_stream_");
    ASSERT_NE(exact_stream_check, std::string::npos);
    const auto compact_captured_complete =
        sliceBetween(compact_complete, "if(captured_main)", "else");
    ASSERT_FALSE(compact_captured_complete.empty());
    EXPECT_NE(
        compact_captured_complete.find("backend->recordEvent("),
        std::string::npos)
        << "Completion must publish one terminal receipt on the graph stream.";
    EXPECT_NE(
        compact_captured_complete.find(
            "moe_overlay_epoch_released_event_.get()"),
        std::string::npos);
    EXPECT_EQ(
        compact_captured_complete.find(
            "releaseMoEOverlayEpochForExternalTransaction("),
        std::string::npos)
        << "Completion may not launch a separate release graph.";

    EXPECT_NE(
        compact_maintenance_boundary.find(
            "moe_overlay_epoch_released_event_.get()"),
        std::string::npos)
        << "Maintenance must consume the immutable completed-forward receipt.";
    EXPECT_NE(
        compact_maintenance_boundary.find("backend->streamWaitEvent("),
        std::string::npos);
    EXPECT_NE(
        compact_maintenance_boundary.find(
            "joined_submission.publishedReleaseProducerStream()"),
        std::string::npos)
        << "Maintenance must pin release state and payload under one submission authority.";
    EXPECT_EQ(
        compact_maintenance_boundary.find("orderStreamAfterCapture("),
        std::string::npos)
        << "Maintenance may not record a late fence on the mutable inference stream.";

    const std::string protocol = compact_builder + compact_prepare +
                                 compact_complete +
                                 compact_maintenance_boundary;
    EXPECT_EQ(protocol.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(protocol.find("synchronizeDevice("), std::string::npos);
    EXPECT_EQ(protocol.find("waitForEvent("), std::string::npos)
        << "The per-forward inference/maintenance protocol is event-enqueued, "
           "never host-blocking.";
    EXPECT_EQ(protocol.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(protocol.find("hostToDevice"), std::string::npos);
}

/**
 * @brief Defer a topology-wide maintenance epoch before any participant graph.
 *
 * A hosted MTP parent or device-resident publication may still own the reader
 * when background maintenance arrives. These intervals are ordinary overlap:
 * the maintenance worker must retry a typed boundary preflight without
 * synchronizing inference, and a deferred participant must prevent every
 * sibling CUDA/ROCm controller graph from launching a partial epoch.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     TopologyWideMaintenanceDefersWholeEpochBehindInferenceWriter)
{
    const auto root = repoRoot();
    const auto binding_header = readFile(
        root /
        "src/v2/execution/moe/MoEOverlayDeviceControllerRuntimeBinding.h");
    const auto dgo_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto service_source = readFile(
        root /
        "src/v2/execution/moe/MoEOverlayDeviceControllerGraphService.cpp");

    const auto compact_binding =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(binding_header));
    const auto compact_boundary =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            dgo_source,
            "MoEOverlayInferenceBoundaryStatus DeviceGraphOrchestrator::\n"
            "        enqueueMoEOverlayDeviceInferenceBoundary(",
            "bool DeviceGraphOrchestrator::\n"
            "        submitHostScheduledDeviceMoERebalanceKnownNonDueBoundary()")));
    const auto compact_epoch =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            service_source,
            "bool MoEOverlayDeviceControllerGraphService::launchDynamicEpoch(",
            "bool MoEOverlayDeviceControllerGraphService::dynamicTerminalsReady(")));

    EXPECT_NE(
        compact_binding.find(
            "enumclassMoEOverlayInferenceBoundaryStatus:std::uint8_t"
            "{Submitted=0,Deferred=1,Failed=2,};"),
        std::string::npos)
        << "Ordinary producer overlap must be distinct from a malformed edge.";

    const size_t atomic_lease_preflight = compact_boundary.find(
        "constautoinitial_lease_state="
        "moe_overlay_epoch_lease_lifecycle_->load();");
    const size_t lease_deferral = compact_boundary.find(
        "returndefer_for_lease(initial_lease_state);",
        atomic_lease_preflight);
    const size_t mailbox_preflight = compact_boundary.find(
        "waitForDeviceResidentLogicalSequenceStateMailboxForObservation(");
    const size_t typed_deferral = compact_boundary.find(
        "returnMoEOverlayInferenceBoundaryStatus::Deferred;",
        mailbox_preflight);
    const size_t remaining_live_state_joins = compact_boundary.find(
        "waitForLiveInferenceStateReadyForObservation(", typed_deferral);
    ASSERT_NE(atomic_lease_preflight, std::string::npos);
    ASSERT_NE(lease_deferral, std::string::npos);
    ASSERT_NE(mailbox_preflight, std::string::npos);
    ASSERT_NE(typed_deferral, std::string::npos);
    ASSERT_NE(remaining_live_state_joins, std::string::npos);
    EXPECT_LT(atomic_lease_preflight, lease_deferral);
    EXPECT_LT(lease_deferral, mailbox_preflight)
        << "Every in-flight lease phase must defer maintenance before any stale live-state join is enqueued.";
    EXPECT_LT(mailbox_preflight, typed_deferral);
    EXPECT_LT(typed_deferral, remaining_live_state_joins)
        << "A pending writer must defer before maintenance observes any later live-state owner.";

    const size_t preflight_loop = compact_epoch.find(
        "while(!boundaries_submitted&&");
    const size_t boundary_submit = compact_epoch.find(
        "enqueueMoEOverlayDeviceInferenceBoundary(", preflight_loop);
    const size_t all_preflights_joined = compact_epoch.find(
        "for(auto&submission:boundary_submissions)submission.get();",
        boundary_submit);
    const size_t participant_graph_launch = compact_epoch.find(
        "graph->launchOnStream(endpoint.stream)", all_preflights_joined);
    ASSERT_NE(preflight_loop, std::string::npos);
    ASSERT_NE(boundary_submit, std::string::npos);
    ASSERT_NE(all_preflights_joined, std::string::npos);
    ASSERT_NE(participant_graph_launch, std::string::npos);
    EXPECT_LT(preflight_loop, boundary_submit);
    EXPECT_LT(boundary_submit, all_preflights_joined);
    EXPECT_LT(all_preflights_joined, participant_graph_launch)
        << "Every participant boundary must be accepted before the first retained controller graph launches.";
    EXPECT_NE(
        compact_epoch.find(
            "status==MoEOverlayInferenceBoundaryStatus::Submitted"),
        std::string::npos)
        << "A Deferred participant must force a complete fan-in retry.";

    const std::string protocol = compact_boundary + compact_epoch;
    EXPECT_EQ(protocol.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(protocol.find("synchronizeDevice("), std::string::npos);
    EXPECT_EQ(protocol.find("waitForEvent("), std::string::npos)
        << "Deferral is maintenance-thread retry, never an inference wait.";
}

/**
 * @brief Keep Dynamic snapshot fan-in as four finite receipt-selected epochs.
 *
 * A group root must never wait on-device for a sibling snapshot: that sibling
 * may be queued behind sparse inference which itself needs progress from the
 * root. The maintenance scheduler first proves every participant receipt,
 * then admits the phase-agnostic group reduction, and only then admits the
 * authority policy graph.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DynamicSnapshotGroupFanInCannotOccupyADeviceWaitingForInference)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/moe/MoEOverlayDeviceControllerGraphService.cpp");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    const auto capture_family = sliceBetween(
        compact,
        "constautocapture_decision_family=",
        "capture(endpoint.dynamic_histogram_rebase_graph,");
    ASSERT_FALSE(capture_family.empty());
    EXPECT_NE(
        capture_family.find("PublishParticipantSnapshot"),
        std::string::npos);
    EXPECT_EQ(capture_family.find("PublishGroupSnapshot"), std::string::npos)
        << "A participant snapshot graph may not contain a peer wait.";

    const auto materialize = sliceBetween(
        compact,
        "voidMoEOverlayDeviceControllerGraphService::materializeEndpoint(",
        "boolMoEOverlayDeviceControllerGraphService::launchAll(");
    ASSERT_FALSE(materialize.empty());
    EXPECT_NE(
        materialize.find(
            "capture(endpoint.dynamic_group_snapshot_graph,"),
        std::string::npos);
    EXPECT_NE(
        materialize.find("PublishGroupSnapshot"),
        std::string::npos);
    EXPECT_NE(
        materialize.find(
            "action==MoEOverlayDeviceControllerAction::"
            "AuthorPreparedContextRestore"),
        std::string::npos)
        << "The retained restoration author must receive the same persistent "
           "policy-result storage as every other device policy author.";

    const auto run_one = sliceBetween(
        compact,
        "boolMoEOverlayDeviceControllerGraphService::DynamicWorker::runOne(",
        "std::size_tMoEOverlayDeviceControllerGraphService::localGraphCount(");
    ASSERT_FALSE(run_one.empty());
    const size_t participant_launch = run_one.find(
        "owner->launchDynamicEpoch(snapshot_epoch,error)");
    const size_t participant_receipts = run_one.find(
        "protocol->localSnapshotsReady(decision_transaction)",
        participant_launch);
    const size_t group_launch = run_one.find(
        "owner->launchDynamicEpoch(DynamicGraphEpoch::PublishGroupSnapshot,error)",
        participant_receipts);
    const size_t group_receipts = run_one.find(
        "protocol->allGroupsSnapshotted(decision_transaction)",
        group_launch);
    const size_t author_launch = run_one.find(
        "owner->launchDynamicEpoch(author_epoch,error)",
        group_receipts);
    ASSERT_NE(participant_launch, std::string::npos);
    ASSERT_NE(participant_receipts, std::string::npos);
    ASSERT_NE(group_launch, std::string::npos);
    ASSERT_NE(group_receipts, std::string::npos);
    ASSERT_NE(author_launch, std::string::npos);
    EXPECT_LT(participant_launch, participant_receipts);
    EXPECT_LT(participant_receipts, group_launch);
    EXPECT_LT(group_launch, group_receipts);
    EXPECT_LT(group_receipts, author_launch);
}

/**
 * @brief Keep Dynamic RCU publication free of device-resident peer waits.
 *
 * A monolithic publication graph can begin on one participant while another
 * participant's copy is still queued behind live sparse inference.  Any peer
 * wait in that first graph then forms an indirect scheduler cycle with the
 * inference transaction.  Publication must instead cross every participant,
 * group, and topology fan-in only after the corresponding mapped receipt is
 * acquire-visible to the maintenance scheduler.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DynamicPublicationSplitsEveryPeerFanInIntoFiniteEpochs)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/moe/MoEOverlayDeviceControllerGraphService.cpp");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    const auto materialize = sliceBetween(
        compact,
        "voidMoEOverlayDeviceControllerGraphService::materializeEndpoint(",
        "boolMoEOverlayDeviceControllerGraphService::launchAll(");
    ASSERT_FALSE(materialize.empty());
    constexpr std::array<const char *, 7> publication_graphs{
        "dynamic_prepare_candidate_graph",
        "dynamic_acknowledge_prepared_graph",
        "dynamic_begin_commit_graph",
        "dynamic_publish_candidate_graph",
        "dynamic_acknowledge_published_graph",
        "dynamic_publish_admission_graph",
        "dynamic_retirement_readiness_graph",
    };
    for (const char *graph : publication_graphs)
    {
        EXPECT_NE(materialize.find(graph), std::string::npos) << graph;
    }
    EXPECT_EQ(materialize.find("dynamic_publish_graph"), std::string::npos)
        << "RCU publication must not collapse back into one peer-wait chain.";

    const auto run_one = sliceBetween(
        compact,
        "boolMoEOverlayDeviceControllerGraphService::DynamicWorker::runOne(",
        "std::size_tMoEOverlayDeviceControllerGraphService::localGraphCount(");
    ASSERT_FALSE(run_one.empty());
    const size_t prepare = run_one.find(
        "run_epoch(DynamicGraphEpoch::PrepareRuntimeCandidate,");
    const size_t participants_prepared = run_one.find(
        "protocol->preparationReady(command)", prepare);
    const size_t acknowledge_prepared = run_one.find(
        "run_epoch(DynamicGraphEpoch::AcknowledgePrepared,",
        participants_prepared);
    const size_t groups_prepared = run_one.find(
        "protocol->allGroupsPrepared(command)", acknowledge_prepared);
    const size_t commit = run_one.find(
        "run_epoch(DynamicGraphEpoch::BeginCommit,", groups_prepared);
    const size_t commit_visible = run_one.find(
        "protocol->commitRequested(command)", commit);
    const size_t publish = run_one.find(
        "run_epoch(DynamicGraphEpoch::PublishRuntimeCandidate,",
        commit_visible);
    const size_t participants_published = run_one.find(
        "protocol->publicationReady(command)", publish);
    const size_t acknowledge_published = run_one.find(
        "run_epoch(DynamicGraphEpoch::AcknowledgePublished,",
        participants_published);
    const size_t groups_published = run_one.find(
        "protocol->allGroupsPublished(command)", acknowledge_published);
    const size_t admission = run_one.find(
        "run_epoch(DynamicGraphEpoch::PublishAdmission,", groups_published);
    const size_t retirement_open = run_one.find(
        "protocol->retirementOpen(command)", admission);
    const size_t readiness = run_one.find(
        "run_epoch(DynamicGraphEpoch::PublishRetirementReadiness,",
        retirement_open);
    const size_t readers_ready = run_one.find(
        "protocol->runtimeReadersReady(command)", readiness);

    constexpr size_t missing = std::string::npos;
    ASSERT_NE(prepare, missing);
    ASSERT_NE(participants_prepared, missing);
    ASSERT_NE(acknowledge_prepared, missing);
    ASSERT_NE(groups_prepared, missing);
    ASSERT_NE(commit, missing);
    ASSERT_NE(commit_visible, missing);
    ASSERT_NE(publish, missing);
    ASSERT_NE(participants_published, missing);
    ASSERT_NE(acknowledge_published, missing);
    ASSERT_NE(groups_published, missing);
    ASSERT_NE(admission, missing);
    ASSERT_NE(retirement_open, missing);
    ASSERT_NE(readiness, missing);
    ASSERT_NE(readers_ready, missing);
    EXPECT_LT(prepare, participants_prepared);
    EXPECT_LT(participants_prepared, acknowledge_prepared);
    EXPECT_LT(acknowledge_prepared, groups_prepared);
    EXPECT_LT(groups_prepared, commit);
    EXPECT_LT(commit, commit_visible);
    EXPECT_LT(commit_visible, publish);
    EXPECT_LT(publish, participants_published);
    EXPECT_LT(participants_published, acknowledge_published);
    EXPECT_LT(acknowledge_published, groups_published);
    EXPECT_LT(groups_published, admission);
    EXPECT_LT(admission, retirement_open);
    EXPECT_LT(retirement_open, readiness);
    EXPECT_LT(readiness, readers_ready);
}

/**
 * @brief Keep mixed-vendor retirement receipts off resident cross-rank waits.
 *
 * A fast follower tier may retire its old physical sources while a CUDA
 * continuation is still finishing sparse inference. Its group root must
 * acknowledge local retirement in a finite graph, then wait for the other
 * group on the host phase scheduler. A captured AwaitTransactionComplete
 * would occupy a ROCm graph until the CUDA rank catches up and can deadlock
 * the very sparse inference needed to release CUDA's old bank.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DynamicRetirementSplitsGroupReceiptFromLeaderCompletion)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/moe/MoEOverlayDeviceControllerGraphService.cpp");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
    const auto dynamic_capture = sliceBetween(
        compact,
        "capture(endpoint.dynamic_retire_graph,",
        "boolMoEOverlayDeviceControllerGraphService::launchAll(");
    ASSERT_FALSE(dynamic_capture.empty());
    EXPECT_NE(
        dynamic_capture.find("endpoint.dynamic_acknowledge_retired_graph"),
        std::string::npos);
    EXPECT_NE(
        dynamic_capture.find("MoEOverlayDeviceControllerAction::AcknowledgeRetired"),
        std::string::npos);
    EXPECT_NE(
        dynamic_capture.find("MoEOverlayDeviceControllerAction::CompleteDynamicRetirement"),
        std::string::npos);
    EXPECT_EQ(
        dynamic_capture.find("MoEOverlayDeviceControllerAction::AwaitTransactionComplete"),
        std::string::npos);

    const auto run_one = sliceBetween(
        compact,
        "boolMoEOverlayDeviceControllerGraphService::DynamicWorker::runOne(",
        "std::size_tMoEOverlayDeviceControllerGraphService::localGraphCount(");
    ASSERT_FALSE(run_one.empty());
    const auto physical_retired = run_one.find(
        "protocol->groupRetirementReady(command)");
    const auto acknowledge = run_one.find(
        "run_epoch(DynamicGraphEpoch::AcknowledgeRetired,",
        physical_retired);
    const auto groups_retired = run_one.find(
        "protocol->allGroupsRetired(command)", acknowledge);
    const auto complete = run_one.find(
        "run_epoch(DynamicGraphEpoch::Complete,", groups_retired);
    const auto transaction_complete = run_one.find(
        "protocol->transactionComplete(command)", complete);
    constexpr std::size_t missing = std::string::npos;
    ASSERT_NE(physical_retired, missing);
    ASSERT_NE(acknowledge, missing);
    ASSERT_NE(groups_retired, missing);
    ASSERT_NE(complete, missing);
    ASSERT_NE(transaction_complete, missing);
    EXPECT_LT(physical_retired, acknowledge);
    EXPECT_LT(acknowledge, groups_retired);
    EXPECT_LT(groups_retired, complete);
    EXPECT_LT(complete, transaction_complete);
}

/**
 * @brief Require every directly replayed hosted child to join parent acquire.
 *
 * Hosted MTP children bypass ForwardExecutionEngine's ordinary live-state
 * prelude. Their exact executable launch edge must therefore consume the
 * parent acquire event explicitly, before the ticket authority can publish a
 * remote transaction. This is an event wait, never a host synchronization.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     HostedMTPChildrenConsumeParentAcquireAtExecutableLaunch)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto engine = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_engine =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(engine));

    const auto consume = sliceBetween(
        compact,
        "boolDeviceGraphOrchestrator::consumeMoEOverlayEpochForHostedChild(",
        "boolDeviceGraphOrchestrator::prepareMoEOverlayEpochForInternalParent(");
    ASSERT_FALSE(consume.empty());
    EXPECT_NE(consume.find("backend->streamWaitEvent("), std::string::npos);
    EXPECT_EQ(consume.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(consume.find("synchronizeDevice("), std::string::npos);
    EXPECT_EQ(consume.find("waitForEvent("), std::string::npos);

    const auto sidecar = sliceBetween(
        compact,
        "boolDeviceGraphOrchestrator::replayHostedMTPSidecar(",
        "boolDeviceGraphOrchestrator::replayHostedMTPGroupedVerifier(");
    const auto verifier = sliceBetween(
        compact,
        "boolDeviceGraphOrchestrator::replayHostedMTPGroupedVerifier(",
        "std::optional<DeviceGraphExecutor::GraphSegmentCache::DeviceLoopGraphTemplateView>");
    ASSERT_FALSE(sidecar.empty());
    ASSERT_FALSE(verifier.empty());
    EXPECT_NE(
        sidecar.find(
            "consumeMoEOverlayEpochForHostedChild(execution_stream,"),
        std::string::npos);
    EXPECT_NE(
        verifier.find(
            "consumeMoEOverlayEpochForHostedChild(execution_stream,"),
        std::string::npos);

    const size_t sidecar_consume = sidecar.find(
        "consumeMoEOverlayEpochForHostedChild(execution_stream,");
    const size_t sidecar_arm = sidecar.find(
        "graph_scope.armForExecutableLaunch(execution_stream", sidecar_consume);
    ASSERT_NE(sidecar_consume, std::string::npos);
    ASSERT_NE(sidecar_arm, std::string::npos);
    EXPECT_LT(sidecar_consume, sidecar_arm)
        << "The remote ticket must not precede the local placement reader.";

    EXPECT_NE(
        sidecar.find(
            "cache->segment_cache.orderCaptureStreamAfter("
            "replay_context,loop.stream.get())"),
        std::string::npos)
        << "The sidecar must consume scheduler ownership through its own "
           "retained-cache event.";
    EXPECT_NE(
        sidecar.find(
            "cache->segment_cache.orderStreamAfterCapture("
            "replay_context,loop.stream.get())"),
        std::string::npos)
        << "The scheduler must resume only after the exact sidecar executable.";

    const auto retained_replay = sliceBetween(
        compact_engine,
        "boolForwardExecutionEngine::replayRetainedDecodeGraph(",
        "std::optional<ForwardExecutionEngine::DeviceLoopGraphTemplateView>");
    ASSERT_FALSE(retained_replay.empty());
    EXPECT_NE(
        retained_replay.find(
            "cache.segment_cache.orderCaptureStreamAfter("
            "cache.gpu_ctx,transaction_stream)"),
        std::string::npos);
    EXPECT_NE(
        retained_replay.find(
            "cache.segment_cache.orderStreamAfterCapture("
            "cache.gpu_ctx,transaction_stream)"),
        std::string::npos);

    for (const std::string_view obsolete : {
             "handoff_to_fragment_event",
             "handoff_from_fragment_event",
             "beginHostedSemanticFragmentHandoff",
             "finishHostedSemanticFragmentHandoff"})
    {
        EXPECT_EQ(compact.find(obsolete), std::string::npos);
        EXPECT_EQ(compact_header.find(obsolete), std::string::npos);
        EXPECT_EQ(compact_engine.find(obsolete), std::string::npos);
    }
}

/**
 * @brief Keep the scalar target-to-sidecar transition fully device authoritative.
 *
 * The condition graph advances canonical main KV state before the first target
 * token is sampled. The first sidecar historically consumed the new token and
 * KV count directly while leaving the durable resident mailbox at the prior
 * position. That split ownership was timing-safe for the sidecar itself but
 * made later checkpoint and publication consumers observe stale logical state.
 *
 * This regression proves that the public target-slot transition performs one
 * explicit publication transaction before sidecar replay. It also bans every
 * tempting reconstruction path: host position mirrors, request-admission
 * lengths, guessed streams, host/device copies, synchronization, and hot-path
 * allocation.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ScalarDeviceTargetSidecarRepublishesCanonicalLogicalState)
{
    const auto root = repoRoot();
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_transition =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::forwardMTPFromDeviceTargetAtLivePositionForDeviceSampling(",
            "bool DeviceGraphOrchestrator::forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(")));
    const auto compact_publication =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::\n"
            "        publishDeviceResidentLogicalSequenceStateFromTargetSample(",
            "const char *DeviceGraphOrchestrator::deviceResidentLogicalStatePublicationKindName(")));

    EXPECT_NE(
        compact_header.find(
            "boolpublishDeviceResidentLogicalSequenceStateFromTargetSample("
            "inttarget_sample_slot,constint32_t*live_position_device);"),
        std::string::npos)
        << "The target-slot ownership boundary needs one named typed helper.";

    const size_t canonical_count = compact_transition.find(
        "state_.kv_cache->deviceSequenceCachedTokenCountPtr(");
    const size_t publication = compact_transition.find(
        "publishDeviceResidentLogicalSequenceStateFromTargetSample("
        "target_sample_slot,live_position_device)");
    const size_t sidecar = compact_transition.find("executeMTPDepth0Batched(");
    ASSERT_NE(canonical_count, std::string::npos);
    ASSERT_NE(publication, std::string::npos);
    ASSERT_NE(sidecar, std::string::npos);
    EXPECT_LT(canonical_count, publication);
    EXPECT_LT(publication, sidecar)
        << "The resident token/position pair must be published before sidecar replay.";

    EXPECT_NE(
        compact_publication.find(
            "target_ready.producer_stream"),
        std::string::npos)
        << "Publication must append to the exact target sampler stream.";
    EXPECT_EQ(
        compact_publication.find("explicitGPUStreamForOperation("),
        std::string::npos)
        << "A guessed ambient stream would sever the target producer edge.";
    const size_t prior_mailbox_reuse = compact_publication.find(
        "waitForDeviceResidentLogicalSequenceStateRowReuse("
        "producer_stream,");
    const size_t target_wait = compact_publication.find(
        "waitForRequiredStochasticTargetSampleReady("
        "target_sample_slot,producer_stream,");
    const size_t initialize = compact_publication.find(
        "backend->enqueueInitializeGenerationLogicalState({"
        ".source=GenerationInitialFrontier::SampledCondition,"
        ".positions=live_position_device,"
        ".sampled_tokens=condition_token_device,");
    const size_t mailbox_event = compact_publication.find(
        "recordDeviceResidentLogicalSequenceStateMailbox(");
    ASSERT_NE(prior_mailbox_reuse, std::string::npos);
    ASSERT_NE(target_wait, std::string::npos);
    ASSERT_NE(initialize, std::string::npos);
    ASSERT_NE(mailbox_event, std::string::npos);
    EXPECT_LT(prior_mailbox_reuse, initialize)
        << "Single-buffered durable rows cannot be overwritten until every prior reader completes.";
    EXPECT_LT(target_wait, initialize)
        << "The publication kernel must consume a proven-ready target sample.";
    EXPECT_LT(initialize, mailbox_event)
        << "Mailbox readiness must cover the scratch write and all six durable row writes.";
    EXPECT_NE(
        compact_publication.find(
            "storage.initialization_base_cached_tokens_scratch_device"),
        std::string::npos)
        << "First-sidecar publication cannot borrow verifier workspace that does not exist yet.";

    EXPECT_EQ(compact_publication.find("state_.positions"), std::string::npos);
    EXPECT_EQ(compact_publication.find("request_sequence_lengths_dev_"),
              std::string::npos);
    EXPECT_EQ(compact_publication.find("get_position("), std::string::npos);
    EXPECT_EQ(compact_publication.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(compact_publication.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(compact_publication.find("synchronize"), std::string::npos);
    EXPECT_EQ(compact_publication.find("malloc"), std::string::npos);
    EXPECT_EQ(compact_publication.find("free("), std::string::npos);
}

/**
 * @brief Make post-restore GPU observations read canonical cache metadata.
 *
 * Restoring a checkpoint invalidates the prior speculative-outcome mailbox,
 * but the restored KV sequence count remains device authoritative. This guard
 * proves that host-visible cache snapshots and diagnostics share one observer:
 * use the event-fenced mailbox while it is current, otherwise read the
 * cache-owned count on the already ordered observation stream. GPU callers
 * must fail closed if neither device source is available; state_.positions is
 * never a coherence fallback.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GPUCheckpointObservationUsesCanonicalKVCountWithoutMailbox)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto compact_observer =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            source,
            "std::optional<int> DeviceGraphOrchestrator::deviceResidentLogicalTokenCountForObservation(",
            "std::optional<int> DeviceGraphOrchestrator::deviceResidentShiftedMTPKVTokenCountForObservation(")));
    const auto capture_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixState(",
        "bool DeviceGraphOrchestrator::restoreLivePrefixState(");
    const auto compact_capture =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(capture_body));
    const auto probe_body = sliceBetween(
        source,
        "PrefixRuntimeStateSnapshot DeviceGraphOrchestrator::prefixStateProbe(",
        "void DeviceGraphOrchestrator::disablePrefixCacheForRunner(");
    const auto compact_probe_fallback =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            probe_body,
            "else if (state_.device_id.is_gpu() &&",
            "const int sequence_count = state_.batch_size > 0 ? state_.batch_size : 1;")));

    EXPECT_NE(
        compact_observer.find(
            "mailbox.live_state_epoch==live_replay_state_epoch_"),
        std::string::npos);
    EXPECT_NE(
        compact_observer.find(
            "state_.kv_cache->supportsDeviceResidentSequenceStatePublication()"),
        std::string::npos);
    EXPECT_NE(
        compact_observer.find(
            "state_.kv_cache->deviceSequenceCachedTokenCountPtr(request_index)"),
        std::string::npos);
    EXPECT_NE(compact_observer.find("backend->deviceToHostFast("),
              std::string::npos)
        << "The scalar transfer belongs only to this explicit host-visible "
           "observation boundary.";
    EXPECT_EQ(compact_observer.find("state_.positions"), std::string::npos);
    EXPECT_EQ(compact_observer.find("get_position("), std::string::npos);
    EXPECT_EQ(compact_observer.find("synchronize"), std::string::npos);

    EXPECT_NE(
        compact_capture.find(
            "if(state_.device_id.is_gpu()){conststd::optional<int>"
            "resident_tokens=deviceResidentLogicalTokenCountForObservation("),
        std::string::npos);
    EXPECT_NE(
        capture_body.find(
            "canonical_device_cached_token_observation_failed"),
        std::string::npos);
    EXPECT_EQ(
        compact_capture.find(
            "intcached_tokens=restorablePrefixCachedTokens("),
        std::string::npos)
        << "GPU prefix payload capture must not initialize from a host mirror.";

    EXPECT_NE(
        compact_probe_fallback.find(
            "deviceResidentLogicalTokenCountForObservation("),
        std::string::npos);
    EXPECT_NE(compact_probe_fallback.find("throwstd::runtime_error("),
              std::string::npos)
        << "A missing canonical GPU observer must be fatal.";
    EXPECT_EQ(compact_probe_fallback.find("state_.positions"),
              std::string::npos);
    EXPECT_EQ(compact_probe_fallback.find("state_.sequence_lengths"),
              std::string::npos);
}

/**
 * @brief Keep ordinary GPU state summaries free of logical-metadata D2H.
 *
 * GPU sequence position is an execution-owned device publication. Benchmark,
 * server logging, and PerfStats summaries must not materialize it merely to
 * populate convenience vectors. A focused deep diagnostic is an explicit
 * exception: it first stages the complete packed publication D2D and exports
 * only the diagnostic owner at the host-visible result boundary.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GPUStateProbeSummaryKeepsLogicalMetadataDeviceOwned)
{
    const auto root = repoRoot();
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto policy_header = readFile(
        root / "src/v2/execution/prefix_cache/PrefixCacheStateProbe.h");
    const auto policy_source = readFile(
        root / "src/v2/execution/prefix_cache/PrefixCacheStateProbe.cpp");

    const auto probe_body = sliceBetween(
        source,
        "PrefixRuntimeStateSnapshot DeviceGraphOrchestrator::prefixStateProbe(",
        "void DeviceGraphOrchestrator::disablePrefixCacheForRunner(");
    const auto compact_probe =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(probe_body));
    const auto compact_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_policy_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(policy_header));
    const auto compact_policy_source = removeAsciiWhitespace(policy_source);

    EXPECT_NE(
        compact_policy_header.find("boolcapture_device_logical_state=false;"),
        std::string::npos)
        << "Logical-state export must be opt-in, never the runtime-summary default.";
    EXPECT_NE(
        compact_policy_source.find(
            "LLAMINAR_PREFIX_PROBE_CAPTURE_DEVICE_LOGICAL_STATE"),
        std::string::npos);
    EXPECT_NE(
        compact_source.find(
            "PrefixProbeCapturePolicy::fromEnvironment()."
            "capture_device_logical_state"),
        std::string::npos)
        << "Arena planning must know about the deep-probe policy before allocation.";

    const size_t summary_gate = compact_probe.find(
        "if(state_.device_id.is_gpu()&&!capture_policy.capture_device_logical_state)");
    ASSERT_NE(summary_gate, std::string::npos);
    EXPECT_NE(compact_probe.find("snapshot.positions.clear();", summary_gate),
              std::string::npos);
    EXPECT_NE(
        compact_probe.find("snapshot.sequence_lengths.clear();", summary_gate),
        std::string::npos);

    const auto compact_live_mailbox_probe =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            probe_body,
            "if (logical_state.valid() &&",
            "else if (state_.device_id.is_gpu() &&")));
    EXPECT_NE(
        compact_live_mailbox_probe.find(
            "capture_policy.capture_device_logical_state"),
        std::string::npos)
        << "The live mailbox export must remain behind the explicit deep-probe gate.";
    EXPECT_NE(
        compact_live_mailbox_probe.find(
            "diagnostic_storage.probeStagingBase()"),
        std::string::npos);
    const size_t stage_copy = compact_live_mailbox_probe.find(
        "backend->deviceCopyAsync(staging_device,storage."
        "initialization_base_cached_tokens_scratch_device,");
    const size_t staged_export = compact_live_mailbox_probe.find(
        "backend->deviceToHostFast(diagnostic_host_values.data(),"
        "diagnostic_storage.base_device,");
    ASSERT_NE(stage_copy, std::string::npos);
    ASSERT_NE(staged_export, std::string::npos);
    EXPECT_LT(stage_copy, staged_export)
        << "Deep diagnostics must snapshot D2D before exporting their isolated owner.";
    EXPECT_EQ(
        compact_live_mailbox_probe.find(
            "deviceToHostFast(packed_state.data(),storage."
            "initialization_base_cached_tokens_scratch_device"),
        std::string::npos)
        << "Direct host DMA from the live logical-state owner is forbidden.";

    EXPECT_NE(compact_header.find("kProbeStagingRowCount"), std::string::npos);
    EXPECT_NE(compact_header.find("probeStagingBase()const"), std::string::npos);
}

/**
 * @brief Prevent rollback capture from rediscovering a GPU logical cursor.
 *
 * The request scheduler owns the exact transaction position. The checkpoint
 * API carries that cursor explicitly through Rank/Global orchestrators into
 * every device participant, while the participant archives canonical KV
 * metadata D2D. A host mirror, scalar D2H observation, or stream sync in this
 * production path would recreate the stale-state failure this contract removes.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GPURollbackCheckpointRequiresSchedulerOwnedCursor)
{
    const auto root = repoRoot();
    const auto snapshot_header = readFile(
        root / "src/v2/execution/prefix_cache/PrefixStateSnapshot.h");
    const auto runner_interface = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto runner_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunner.cpp");

    const auto compact_snapshot =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(snapshot_header));
    const auto compact_interface =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(runner_interface));
    const auto compact_checkpoint =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(sliceBetween(
                orchestrator_source,
                "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixCheckpoint(",
                "bool DeviceGraphOrchestrator::restoreLivePrefixState(")));
    const auto compact_decode =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(sliceBetween(
                runner_source,
                "GenerationResult OrchestrationRunner::decodeStepMTP(",
                "bool OrchestrationRunner::freezeMoEExpertOverlayPlanForLoadedModel(")));

    EXPECT_NE(
        compact_snapshot.find(
            "structPrefixCheckpointCaptureRequest{intsequence_index=-1;"
            "intlogical_cached_tokens=-1;"),
        std::string::npos)
        << "A default-constructed checkpoint cursor must remain invalid.";
    EXPECT_NE(
        compact_interface.find(
            "captureLivePrefixCheckpoint("
            "constPrefixCheckpointCaptureRequest&request)const"),
        std::string::npos);
    EXPECT_EQ(
        compact_interface.find(
            "captureLivePrefixCheckpoint(intseq_idx"),
        std::string::npos)
        << "The ambiguous host-position checkpoint API must stay retired.";

    EXPECT_NE(compact_checkpoint.find("if(!request.valid())"),
              std::string::npos);
    EXPECT_NE(
        compact_checkpoint.find(
            "constintcached_tokens=request.logical_cached_tokens;"),
        std::string::npos);
    EXPECT_EQ(compact_checkpoint.find("state_.positions"),
              std::string::npos);
    EXPECT_EQ(
        compact_checkpoint.find(
            "deviceResidentLogicalTokenCountForObservation("),
        std::string::npos);
    EXPECT_EQ(compact_checkpoint.find("deviceToHost"),
              std::string::npos);
    EXPECT_EQ(compact_checkpoint.find("synchronizeStream("),
              std::string::npos);
    EXPECT_EQ(compact_checkpoint.find("synchronizeDevice("),
              std::string::npos);

    EXPECT_NE(
        compact_decode.find(
            "currentDecodeTransactionPositionForPlanning(context,error)"),
        std::string::npos);
    EXPECT_NE(
        compact_decode.find(
            "captureLivePrefixCheckpoint(*capture_request)"),
        std::string::npos);
    EXPECT_EQ(
        compact_decode.find("captureLivePrefixCheckpoint()"),
        std::string::npos)
        << "Every scalar MTP checkpoint must name its scheduler cursor.";
}

TEST(Test__GpuWorkspaceAllocationPolicy,
     RequestBatchedGPUMTPSidecarsRemainDeviceOwnedAcrossEveryDepth)
{
    const auto root = repoRoot();
    const auto runner_interface = readFile(
        root / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto orchestrator_source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto runner_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto backend_interface = readFile(root / "src/v2/backends/IBackend.h");

    const auto compact_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(runner_interface));
    EXPECT_NE(compact_interface.find(
                  "advanceMTPRequestBatchConditionOnDevice("),
              std::string::npos)
        << "GPU request batches must consume the prior response token in one "
           "resident grouped main decode before drafting.";
    EXPECT_NE(compact_interface.find(
                  "forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots("),
              std::string::npos);
    EXPECT_NE(compact_interface.find(
                  "forwardMTPBatchFromDeviceDraftSlotsAndSampleGreedyToDeviceDraftSlots("),
              std::string::npos);
    EXPECT_EQ(compact_interface.find(
                  "forwardMTPBatchAndSampleGreedyToDeviceDraftSlots("),
              std::string::npos)
        << "The host-token/device-output transitional API must stay retired.";
    EXPECT_EQ(compact_interface.find(
                  "forwardMTPBatchFromLastDraftAndSampleGreedyToDeviceDraftSlots("),
              std::string::npos)
        << "Chained GPU sidecars must not accept host token or position rows.";

    const auto condition_advance = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::advanceMTPRequestBatchConditionOnDevice(",
            "bool DeviceGraphOrchestrator::forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots(")));
    EXPECT_NE(condition_advance.find(
                  "logical_state.next_condition_tokens_device"),
              std::string::npos);
    EXPECT_NE(condition_advance.find(
                  "logical_state.target_positions_device"),
              std::string::npos);
    EXPECT_NE(condition_advance.find(
                  "request_batch,ForwardExecutionRole::MTPCondition,"
                  "ForwardInvocationKind::ExplicitDecode,"
                  "logical_state.target_positions_device,"
                  "logical_state.target_sequence_lengths_device"),
              std::string::npos)
        << "RB>1 condition rows must execute decode semantics with mailbox-owned "
           "positions and recurrent-state lengths, not padded prefill metadata.";
    EXPECT_NE(condition_advance.find(
                  "backend->enqueueInitializeGenerationLogicalState("),
              std::string::npos)
        << "The sampled first target rows must republish the resident mailbox.";
    EXPECT_EQ(condition_advance.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(condition_advance.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(condition_advance.find("runner_->get_position("),
              std::string::npos);

    const auto first_sidecar = removeAsciiWhitespace(stripCommentsAndStringLiterals(
        sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots(",
            "bool DeviceGraphOrchestrator::forwardMTPBatchFromLastDraftAndSampleGreedy(")));
    EXPECT_NE(first_sidecar.find("logical_state.next_condition_tokens_device"),
              std::string::npos);
    EXPECT_NE(first_sidecar.find("logical_state.target_positions_device"),
              std::string::npos);
    EXPECT_EQ(first_sidecar.find("out_tokens"), std::string::npos)
        << "The resident first-depth contract has no host token output.";
    EXPECT_EQ(first_sidecar.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(first_sidecar.find("state_.positions"), std::string::npos);

    const auto chained_sidecar = removeAsciiWhitespace(stripCommentsAndStringLiterals(
        sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::forwardMTPBatchFromDeviceDraftSlotsAndSampleGreedyToDeviceDraftSlots(",
            "bool DeviceGraphOrchestrator::forwardMTPFromLastDraftAndSampleGreedy(")));
    EXPECT_NE(chained_sidecar.find("stochastic_draft_sample_tokens_dev_"),
              std::string::npos);
    EXPECT_NE(chained_sidecar.find("condition_slot_stride"), std::string::npos);
    EXPECT_NE(chained_sidecar.find("position_offset"), std::string::npos);
    EXPECT_EQ(chained_sidecar.find("out_tokens"), std::string::npos)
        << "The device-slot chained contract has no host token output.";
    EXPECT_EQ(chained_sidecar.find("deviceToHost"), std::string::npos);

    const auto initial_publication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::initializeDeviceResidentLogicalSequenceStateFromMainBatchSamples(",
            "bool DeviceGraphOrchestrator::publishMainLogitsBatchSamplesToDeviceResidentState(")));
    EXPECT_NE(initial_publication.find(
                  "backend->enqueueInitializeGenerationLogicalState("),
              std::string::npos);
    EXPECT_NE(initial_publication.find(
                  "recordDeviceResidentLogicalSequenceStateMailbox("),
              std::string::npos);
    EXPECT_EQ(initial_publication.find("hostToDevice"), std::string::npos);
    EXPECT_EQ(initial_publication.find("synchronizeStream"), std::string::npos);

    const auto request_batch_sidecars = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_source,
            "std::vector<int32_t> condition_tokens;",
            "MTPSpecRequestBatchOwner owner;")));
    EXPECT_NE(request_batch_sidecars.find(
                  "forwardMTPBatchFromDeviceResidentLogicalStateAndSampleGreedyToDeviceDraftSlots("),
              std::string::npos);
    EXPECT_NE(request_batch_sidecars.find(
                  "forwardMTPBatchFromDeviceDraftSlotsAndSampleGreedyToDeviceDraftSlots("),
              std::string::npos);
    EXPECT_NE(request_batch_sidecars.find(
                  "if(!use_request_batch_device_draft_slots&&!runner_->flushPendingMTPWork())"),
              std::string::npos)
        << "Only the CPU grouped lane may retain the explicit sidecar flush.";

    const auto request_batch_condition = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_source,
            "bool request_batch_condition_advanced = false;",
            "std::vector<int32_t> condition_tokens;")));
    EXPECT_NE(request_batch_condition.find(
                  "runner_->advanceMTPRequestBatchConditionOnDevice("),
              std::string::npos);
    EXPECT_NE(request_batch_condition.find(
                  "runner_->deviceResidentLogicalSequenceState()"),
              std::string::npos)
        << "The sidecar must consume the mailbox republished after the main condition forward.";
    EXPECT_EQ(request_batch_condition.find("runner_->forward("),
              std::string::npos)
        << "The request-batched GPU lane must not replay scalar condition forwards.";

    const auto compact_backend =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(backend_interface));
    EXPECT_NE(compact_backend.find("enqueuePrepareMTPBatchedSidecarInputs("),
              std::string::npos);
    EXPECT_NE(compact_backend.find("enqueueInitializeGenerationLogicalState("),
              std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy,
     RequestBatchedStochasticThresholdPositionsRemainDeviceOwned)
{
    const auto root = repoRoot();
    const auto runner_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto orchestrator_source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto backend_interface = readFile(root / "src/v2/backends/IBackend.h");
    const auto cuda_sampling = readFile(
        root / "src/v2/kernels/cuda/ops/CUDASamplingKernels.cu");
    const auto rocm_sampling = readFile(
        root / "src/v2/kernels/rocm/ops/ROCmSamplingKernels.hip");

    const auto descriptor_body = sliceBetween(
        runner_source,
        "DeviceStochasticBatchOutcomeRequest descriptor;",
        "descriptor.stop_token_count =");
    const auto threshold_descriptor = sliceBetween(
        descriptor_body,
        "const int base_cached_tokens =",
        "descriptor.draft_tokens[static_cast<size_t>(row)] =");
    const auto resident_descriptor = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            threshold_descriptor,
            "if (use_device_resident_request_batch_publication)",
            "else\n                    {")));
    EXPECT_NE(resident_descriptor.find(
                  "descriptor.inverse_sample_first_logical_position=-1;"),
              std::string::npos)
        << "A resident GPU descriptor must not carry a host logical-position scalar.";
    EXPECT_NE(resident_descriptor.find(
                  "descriptor.derive_thresholds_from_seed=true;"),
              std::string::npos);
    EXPECT_NE(resident_descriptor.find(
                  "descriptor.draw_position_source=DeviceStochasticDrawPositionSource::ResidentLogicalState;"),
              std::string::npos);
    EXPECT_EQ(resident_descriptor.find("descriptor.accept_thresholds["),
              std::string::npos)
        << "GPU request batches must not populate host accept-threshold rows.";
    EXPECT_EQ(resident_descriptor.find("descriptor.residual_thresholds["),
              std::string::npos)
        << "GPU request batches must not populate host residual-threshold rows.";
    EXPECT_EQ(resident_descriptor.find("mtpSpecStochasticThresholdForPosition("),
              std::string::npos)
        << "Resident continuation draws belong to GPU kernels, not the host sampler.";

    const auto request_batch_verifier = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(",
            "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics(")));
    EXPECT_NE(request_batch_verifier.find(
                  "DeviceResidentLogicalStateReadScope"),
              std::string::npos);
    EXPECT_NE(request_batch_verifier.find(
                  "threshold_position_read->ready()"),
              std::string::npos)
        << "Resident stochastic positions must be admitted through the scoped ready-event contract.";
    EXPECT_NE(request_batch_verifier.find(
                  "targetPositionDeviceForRequest(request.request_id)"),
              std::string::npos);
    EXPECT_NE(request_batch_verifier.find(
                  "threshold_base_position_device"),
              std::string::npos);

    const auto common_verifier = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::verifyStochasticDistributionsBatchOutcomeOnDeviceCommon(",
        "bool DeviceGraphOrchestrator::forward_batch(");
    EXPECT_NE(common_verifier.find(
                  "stochastic_request_batch_resident_position_threshold_rows"),
              std::string::npos)
        << "Perfstats must prove that served request batches exercised resident-position draws.";

    const auto decode_step_batch = sliceBetween(
        runner_source,
        "GenerationBatchResult OrchestrationRunner::decodeStepBatch(",
        "bool OrchestrationRunner::shouldUseMTPDecode() const");
    const auto prefill_runner = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            decode_step_batch,
            "if (has_ready_prefill_logits && gpu_request_batch)",
            "if (has_ready_prefill_logits)")));
    EXPECT_NE(prefill_runner.find("std::vector<uint64_t>position_seeds"),
              std::string::npos);
    EXPECT_NE(
        prefill_runner.find(
            "publishMainLogitsBatchSamplesToDeviceResidentState("),
        std::string::npos)
        << "Transaction-zero sampling must publish directly into resident state.";
    EXPECT_EQ(prefill_runner.find("device_prefill_tokens"),
              std::string::npos)
        << "GPU request-batch prefill must not create a host token response shadow.";
    EXPECT_EQ(
        prefill_runner.find(
            "copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
        std::string::npos)
        << "The production request-batch path may not invoke the diagnostic D2H bridge.";
    EXPECT_EQ(prefill_runner.find("device_prefill_thresholds"),
              std::string::npos);
    EXPECT_EQ(prefill_runner.find("mtp_spec_threshold_from_seed("),
              std::string::npos)
        << "First-token thresholds must be derived from resident positions in GPU kernels.";

    const auto prefill_admission_source = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::admitRequestInputsOnDevice(",
        "bool DeviceGraphOrchestrator::initializeDeviceResidentLogicalSequenceStateFromMainBatchSamples(");
    const auto prefill_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(prefill_admission_source));
    EXPECT_NE(prefill_admission.find("request_token_ids_dev_"),
              std::string::npos);
    EXPECT_NE(prefill_admission.find("request_position_ids_dev_"),
              std::string::npos);
    EXPECT_NE(prefill_admission.find("request_sequence_lengths_dev_"),
              std::string::npos);
    EXPECT_NE(prefill_admission.find("request_real_lengths"),
              std::string::npos)
        << "Admission must receive logical request geometry as an explicit transaction input.";
    EXPECT_NE(prefill_admission.find("request_batch_geometry_host_"),
              std::string::npos)
        << "Asynchronous length-and-stride admission requires one stable source record.";
    EXPECT_NE(
        prefill_admission.find(
            "request_batch_geometry_layout_.rowStrideIndex()"),
        std::string::npos)
        << "Admission must publish the padded stride in the same geometry epoch as every request length.";
    EXPECT_NE(
        prefill_admission.find(
            "enqueue_admission_member("
            ",request_batch_geometry_dev_,"
            "request_batch_geometry_host_.data(),geometry_bytes"),
        std::string::npos)
        << "The complete request geometry must cross H2D as one ordered transfer.";
    EXPECT_NE(prefill_admission_source.find("\"batch_geometry\""),
              std::string::npos)
        << "The single geometry transfer must retain a diagnostic identity.";
    EXPECT_EQ(prefill_admission.find("request_sequence_lengths_host_"),
              std::string::npos)
        << "The retired lengths-only host staging vector must not return.";
    EXPECT_EQ(prefill_admission.find("state_.sequence_lengths"),
              std::string::npos)
        << "Mutable request progress must never serve as an asynchronous H2D source.";
    EXPECT_NE(prefill_admission.find("hostToDeviceOnStream("),
              std::string::npos)
        << "External prompt inputs must cross H2D once at request admission.";
    EXPECT_NE(
        prefill_admission.find(
            "request_padding_token_ids_host_.data()"),
        std::string::npos)
        << "Admission must deterministically materialize every token row that a "
           "larger captured prefill bucket can expose to embedding";
    EXPECT_NE(
        prefill_admission.find(
            "request_input_row_capacity_-total_tokens"),
        std::string::npos)
        << "The padding proof must cover the complete stable request-input bank, "
           "not merely one currently selected bucket";
    EXPECT_NE(
        prefill_admission.find(
            "DeviceTimelinePoint::RequestInputAdmission"),
              std::string::npos)
        << "Request admission must publish its writer-to-reader edge through the declarative timeline.";
    EXPECT_NE(
        prefill_admission.find(
            "DeviceTimelinePoint::RequestInputReuseReady"),
        std::string::npos)
        << "The next admission must wait for the prior reader-to-writer release edge.";
    EXPECT_NE(
        prefill_admission.find(
            "waitForPendingShiftedMTPKVReadyForObservation("),
        std::string::npos)
        << "Input-bank release must join any shifted-MTP reader without stealing its live-state handoff.";
    EXPECT_NE(
        prefill_admission_source.find("device_input_reuse_publications"),
        std::string::npos)
        << "Perfstats must prove that the complete reader chain released the reusable input bank.";
    EXPECT_NE(
        prefill_admission_source.find("device_input_reader_admissions"),
        std::string::npos)
        << "Every host or device writer must enter one shared, countable reader transaction before release.";
    EXPECT_EQ(
        countOccurrences(
            removeAsciiWhitespace(
                stripCommentsAndStringLiterals(orchestrator_source)),
            "reuse.consumers_started=true;"),
        1u)
        << "Only beginRequestInputReaderTransaction may transfer the reusable bank to graph readers.";
    EXPECT_EQ(prefill_admission.find("createEvent("),
              std::string::npos)
        << "Request-input event ownership must be preallocated with the arena, never in the hot path.";
    EXPECT_EQ(prefill_admission.find("synchronizeStream("),
              std::string::npos)
        << "Request admission must never block the host before graph capture.";
    EXPECT_EQ(prefill_admission.find("synchronizeDevice("),
              std::string::npos);
    EXPECT_EQ(prefill_admission.find("deviceToHost"),
              std::string::npos)
        << "The request-input lifecycle is fully device ordered and has no host observation.";
    EXPECT_EQ(prefill_admission.find("publishPendingLogitsStream("),
              std::string::npos)
        << "Request-length admission is a pre-capture ownership boundary, not a logits-stream handoff.";

    const auto device_verifier_forward = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::forwardBatchWithDeviceTokenIds(",
            "const void *DeviceGraphOrchestrator::prepareMTPVerifierInputTokensOnDevice(")));
    EXPECT_EQ(device_verifier_forward.find(
                  "admitRequestInputsOnDevice("),
              std::string::npos)
        << "Grouped verifier geometry must not overwrite prefill-admitted logical positions or add a second H2D boundary.";

    const auto main_forward = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(",
            "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(")));
    EXPECT_NE(main_forward.find(
                  "admitRequestInputsOnDevice(tokens,admitted_decode_position?nullptr:position_ids.data(),request_real_lengths,total_tokens,batch_size,seq_len,admitted_decode_position)"),
              std::string::npos)
        << "Ordinary GPU prefill must admit tokens, positions, and lengths as one transaction.";
    EXPECT_NE(main_forward.find(
                  "input.token_ids_device=effective_token_ids_device"),
              std::string::npos);
    EXPECT_NE(main_forward.find(
                  "input.position_ids_device=effective_position_ids_device"),
              std::string::npos);
    EXPECT_NE(
        main_forward.find(
            "effective_position_ids_device=request_position_ids_dev_"),
        std::string::npos)
        << "GPU serial decode must capture a stable arena position row.";
    EXPECT_NE(
        main_forward.find(
            "input.device_decode_position=DeviceDecodePositionBinding{"),
        std::string::npos)
        << "Decode must bind the exact cache and arena rows into its captured position root.";
    EXPECT_NE(main_forward.find(
                  "publishRequestInputReuseReady(output.execution.stream,"),
              std::string::npos)
        << "Monolithic prefill must release the request-input bank from its exact final consumer stream.";

    const auto forward_live_state_prelude = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(",
            "const float *DeviceGraphOrchestrator::getAllPositionLogits() const")));
    EXPECT_NE(
        forward_live_state_prelude.find(
            "deviceSequenceCachedTokenCountPtr("),
        std::string::npos)
        << "Serial decode positions must derive from authoritative device KV state.";
    EXPECT_EQ(
        forward_live_state_prelude.find(
            "enqueuePrepareMTPVerifierPositionIds(live_position_device,"),
        std::string::npos)
        << "The host prelude must not materialize position outside the captured graph.";
    EXPECT_NE(
        forward_live_state_prelude.find(
            "DeviceTimelinePoint::RequestInputReuseReady"),
        std::string::npos)
        << "Position-row reuse must be ordered by the declarative event timeline.";
    EXPECT_EQ(forward_live_state_prelude.find("hostToDevice"),
              std::string::npos);
    EXPECT_EQ(forward_live_state_prelude.find("deviceToHost"),
              std::string::npos);
    EXPECT_EQ(forward_live_state_prelude.find("synchronizeStream("),
              std::string::npos);
    EXPECT_EQ(forward_live_state_prelude.find("synchronizeDevice("),
              std::string::npos)
        << "Serial decode position publication must remain fully device ordered.";

    const auto chunked_prefill = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::forwardPrefillChunkSchedule(",
            "bool DeviceGraphOrchestrator::ensureMTPTerminalHiddenBuffer(")));
    EXPECT_NE(chunked_prefill.find(
                  "publishRequestInputReuseReady(output.execution.stream,"),
              std::string::npos)
        << "Chunk-scheduled prefill must release the same reusable input bank.";
    EXPECT_EQ(chunked_prefill.find("synchronizeStream("),
              std::string::npos)
        << "Input-bank lifetime closure must stay fully event ordered.";

    const auto initial_publication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::initializeDeviceResidentLogicalSequenceStateFromMainBatchSamples(",
            "bool DeviceGraphOrchestrator::publishMainLogitsBatchSamplesToDeviceResidentState(")));
    EXPECT_NE(initial_publication.find(
                  ".source=GenerationInitialFrontier::SampledCondition,"
                  ".positions=static_cast<constint32_t*>(request_sequence_lengths_dev_),"
                  ".sampled_tokens=static_cast<constint32_t*>(stochastic_target_sample_tokens_dev_),"
                  ".request_count=request_count"),
              std::string::npos);
    EXPECT_NE(initial_publication.find("ptrs.target_cached_tokens"),
              std::string::npos)
        << "Initial publication must derive the device-owned target position mailbox.";
    EXPECT_EQ(initial_publication.find("state_.sequence_lengths"),
              std::string::npos)
        << "Mailbox publication must not re-adopt a host logical-position mirror.";

    const auto prefill_sampler_source = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::publishMainLogitsBatchSamplesToDeviceResidentState(",
        "bool DeviceGraphOrchestrator::applyPenaltiesOnDevice(");
    const auto prefill_sampler = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(prefill_sampler_source));
    EXPECT_NE(prefill_sampler.find("stochastic_position_seeds[row]"),
              std::string::npos);
    EXPECT_NE(prefill_sampler.find(
                  "static_cast<constint32_t*>(request_sequence_lengths_dev_)+row"),
              std::string::npos);
    EXPECT_NE(prefill_sampler_source.find(
                  "request_batch_prefill_resident_position_threshold_rows"),
              std::string::npos);
    EXPECT_EQ(prefill_sampler.find("stochastic_thresholds"),
              std::string::npos);

    const auto compact_backend =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(backend_interface));
    EXPECT_NE(compact_backend.find("threshold_base_position_device"),
              std::string::npos);
    EXPECT_NE(compact_backend.find("threshold_position_device"),
              std::string::npos);
    EXPECT_NE(compact_backend.find("constGenerationLogicalStateInitialization&initialization"),
              std::string::npos);
    EXPECT_EQ(compact_backend.find("target_positions_host"),
              std::string::npos);

    for (const auto &source : {cuda_sampling, rocm_sampling})
    {
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
        EXPECT_NE(compact.find(
                      "*threshold_base_position+threshold_position_offset+row"),
                  std::string::npos)
            << "Every GPU verifier must consume the resident base position in-kernel.";
        EXPECT_NE(compact.find(
                      "*threshold_position+threshold_position_offset"),
                  std::string::npos)
            << "Every GPU bonus sampler must consume the resident position in-kernel.";
        EXPECT_NE(compact.find("mtp_spec_threshold_from_seed("),
                  std::string::npos);
        EXPECT_NE(compact.find("initialization.initializeRequest(static_cast<int>(request))"),
                  std::string::npos)
            << "Both backends must use the shared device-owned frontier initializer.";
        EXPECT_EQ(compact.find("intposition_0"), std::string::npos)
            << "Host-derived position launch scalars are obsolete.";
    }
    const auto logical_initialization = removeAsciiWhitespace(stripCommentsAndStringLiterals(
        readFile(root / "src/v2/kernels/common/GenerationLogicalState.h")));
    EXPECT_NE(logical_initialization.find("constint32_tposition=positions[request];"),
              std::string::npos)
        << "Initial publication must load logical positions from device memory.";
}

TEST(Test__GpuWorkspaceAllocationPolicy,
     SeededSerialGroupedVerifierDrawsUseDeviceBaseSnapshot)
{
    const auto root = repoRoot();
    const auto runner_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto orchestrator_source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto strict_descriptor = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_source,
            "// Both verification laws construct the same complete",
            "std::string verifier_cleanup_error;")));
    EXPECT_NE(strict_descriptor.find(
                  "request.inverse_sample_seed=inverse_sample_seed;"),
              std::string::npos);
    EXPECT_NE(strict_descriptor.find(
                  "request.inverse_sample_first_logical_position=-1;"),
              std::string::npos)
        << "The GPU descriptor must not capture a host logical position.";
    EXPECT_NE(strict_descriptor.find(
                  "request.derive_thresholds_from_seed=true;"),
              std::string::npos);
    EXPECT_NE(strict_descriptor.find(
                  "request.draw_position_source=DeviceStochasticDrawPositionSource::VerifierBaseSnapshot;"),
              std::string::npos);
    EXPECT_EQ(strict_descriptor.find("request.sample_thresholds["),
              std::string::npos)
        << "Seeded serial-equivalent GPU rows must not carry host draw arrays.";

    const auto request_batch_reducer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(",
            "bool DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics(")));
    EXPECT_NE(request_batch_reducer.find(
                  "publication_metadata.base_cached_tokens+request.request_id"),
              std::string::npos)
        << "The reducer must bind the D2D pre-verifier KV base snapshot.";
    const auto common_reducer_source = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::verifyStochasticDistributionsBatchOutcomeOnDeviceCommon(",
        "bool DeviceGraphOrchestrator::forward_batch(");
    const auto common_reducer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(common_reducer_source));
    EXPECT_NE(common_reducer.find(
                  "derive_sample_thresholds_from_device_position"),
              std::string::npos);
    EXPECT_NE(common_reducer.find(
                  "threshold_position_offset+row"),
              std::string::npos);
    EXPECT_NE(common_reducer.find(
                  "threshold_position_offset+row_count"),
              std::string::npos)
        << "The bonus row must use the same resident position sequence.";
    EXPECT_NE(common_reducer_source.find(
                  "stochastic_serial_equivalent_resident_position_sample_rows"),
              std::string::npos)
        << "Perfstats must prove that verifier and bonus draws remained resident.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPBudgetLimitedDirectEmitUsesCheckpointShiftedSidecarAnchor)
{
    const auto orchestration_source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto decode_mtp_body =
        sliceBetween(
            orchestration_source,
            "std::optional<std::string> OrchestrationRunner::verifyCommittedPrefixReplay(",
            "GenerationResult OrchestrationRunner::decodeOrdinaryDeviceResidentGeneration()") +
        "\n" +
        sliceBetween(
            orchestration_source,
            "GenerationResult OrchestrationRunner::decodeStepMTP()",
            "bool OrchestrationRunner::freezeMoEExpertOverlayPlanForLoadedModel()");
    const auto direct_emit_body = sliceBetween(
        decode_mtp_body,
        "if (speculative_draft_count == 0)",
        "std::optional<PrefixStateSnapshot> verifier_replay_base_checkpoint;");
    const auto compact_direct_emit =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(direct_emit_body));

    // CPU coordinate arithmetic is behaviorally covered by MTPShiftedCacheOrigin
    // and the actual DGO cache-boundary regression. This source policy only
    // forbids host state from replacing the resident GPU token transaction.
    EXPECT_NE(compact_direct_emit.find(
                  "commitMTPShiftedRowFromDeviceTargetSample(0,0,true)"),
              std::string::npos)
        << "GPU direct emit must publish shifted MTP state from its persistent "
           "target-sample slot without passing a host position.";
    EXPECT_NE(compact_direct_emit.find(
                  "commitMTPShiftedRowFromCurrentTerminalHidden(first_token,0,true,base_sidecar_position)"),
              std::string::npos)
        << "CPU direct emit must retain the checkpoint-derived scalar anchor.";
    EXPECT_NE(compact_direct_emit.find(
                  "advanceMTPMainConditionFromDeviceTargetSample(first_token,0,MTPConditionForwardPurpose::CommittedSerialToken)"),
              std::string::npos)
        << "GPU direct emit must publish and consume an inseparable resident "
           "token/position row.";
    EXPECT_EQ(
        compact_direct_emit.find(
            "forwardWithDeviceTokenIds(&first_token"),
        std::string::npos)
        << "Token-only main condition replay must stay retired.";
    EXPECT_EQ(compact_direct_emit.find("currentDecodeTransactionPositionForPlanning("),
              std::string::npos)
        << "This direct-emit block must not read host position for the shifted "
           "sidecar precondition; it already has the authoritative checkpoint.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPConditionForwardPublishesShiftedSidecarBeforeMainForward)
{
    const auto orchestration_source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto decode_mtp_body =
        sliceBetween(
            orchestration_source,
            "std::optional<std::string> OrchestrationRunner::verifyCommittedPrefixReplay(",
            "GenerationResult OrchestrationRunner::decodeOrdinaryDeviceResidentGeneration()") +
        "\n" +
        sliceBetween(
            orchestration_source,
            "GenerationResult OrchestrationRunner::decodeStepMTP()",
            "bool OrchestrationRunner::freezeMoEExpertOverlayPlanForLoadedModel()");
    const auto condition_forward_body = sliceBetween(
        decode_mtp_body,
        "else if (!use_ready_logits)",
        "else if (use_ready_logits)");
    const auto compact_condition_forward =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(condition_forward_body));

    const size_t resident_state_pos = compact_condition_forward.find(
        "condition_state=runner_->deviceResidentLogicalSequenceState()");
    const size_t target_publication_pos = compact_condition_forward.find(
        "publishDeviceResidentConditionTokenToTargetSampleSlot("
        "condition_state,0,kConditionTargetSampleSlot)");
    const size_t resident_commit_pos = compact_condition_forward.find(
        "commitMTPShiftedRowFromDeviceResidentLogicalState("
        "condition_state,0,0,true)");
    const size_t target_advance_pos = compact_condition_forward.find(
        "advanceMTPMainConditionFromDeviceTargetSample("
        "condition_token,kConditionTargetSampleSlot,MTPConditionForwardPurpose::SpeculativeContinuation)");
    const size_t cpu_commit_pos = compact_condition_forward.find(
        "commitMTPShiftedRowFromCurrentTerminalHidden("
        "condition_token,0,true,*cpu_condition_sidecar_position)");
    const size_t cpu_forward_pos = compact_condition_forward.find(
        "runner_->forward(&condition_token,1)");

    ASSERT_NE(resident_state_pos, std::string::npos);
    ASSERT_NE(target_publication_pos, std::string::npos)
        << "GPU condition-forward must preserve the mailbox token D2D before "
           "the shifted-cache mutation consumes the mailbox.";
    ASSERT_NE(resident_commit_pos, std::string::npos)
        << "GPU shifted-cache publication must consume the resident token and "
           "position as one transaction.";
    ASSERT_NE(target_advance_pos, std::string::npos)
        << "GPU main condition replay must consume the durable target slot.";
    EXPECT_LT(resident_state_pos, target_publication_pos);
    EXPECT_LT(target_publication_pos, resident_commit_pos);
    EXPECT_LT(resident_commit_pos, target_advance_pos);

    ASSERT_NE(cpu_commit_pos, std::string::npos)
        << "CPU condition-forward retains its host-owned serial contract.";
    ASSERT_NE(cpu_forward_pos, std::string::npos);
    EXPECT_LT(cpu_commit_pos, cpu_forward_pos)
        << "The CPU shifted sidecar row must be committed before its main forward.";
    EXPECT_EQ(
        compact_condition_forward.find(
            "advanceMTPMainConditionFromDeviceResidentLogicalState("),
        std::string::npos)
        << "The original mailbox is consumed by shifted-KV publication and "
           "must never be replayed afterward.";
    EXPECT_NE(condition_forward_body.find("condition_forward_shifted_commits"),
              std::string::npos)
        << "The maintenance path should remain visible in perfstats.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ResidentRequestBatchConditionHasNoHostRowShadow)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto condition_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::advanceMTPRequestBatchConditionOnDevice(",
            "bool DeviceGraphOrchestrator::stageStochasticTargetTokenForDeviceSampling(")));
    const auto forward_body = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(",
            "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(")));

    EXPECT_EQ(condition_body.find("condition_shadows"), std::string::npos)
        << "A resident condition graph must not allocate a host token mirror.";
    EXPECT_NE(
        condition_body.find(
            "forwardImpl(nullptr,logical_state.next_condition_tokens_device,1,request_batch,ForwardExecutionRole::MTPCondition"),
        std::string::npos)
        << "The grouped condition forward must bind only its device token row.";
    EXPECT_NE(
        forward_body.find(
            "input.position_ids=effective_position_ids_device?nullptr:position_ids.data()"),
        std::string::npos)
        << "A device position owner must suppress the host position pointer.";
    EXPECT_NE(
        forward_body.find("if(!live_request_batch_condition)"),
        std::string::npos)
        << "Resident condition progress must not advance a competing host cursor.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUScalarMTPConditionRequiresPairedResidentTokenAndPosition)
{
    const auto orchestrator_source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto resident_advance = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "advanceMTPMainConditionFromDeviceResidentLogicalState(",
            "advanceMTPMainConditionFromDeviceTargetSample(")));
    const auto target_advance = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "advanceMTPMainConditionFromDeviceTargetSample(",
            "bool DeviceGraphOrchestrator::forwardBatchWithDeviceTokenIds(")));

    EXPECT_NE(
        resident_advance.find(
            "logical_state.nextConditionTokenDeviceForRequest(request_index)"),
        std::string::npos);
    EXPECT_NE(
        resident_advance.find(
            "logical_state.targetPositionDeviceForRequest(request_index)"),
        std::string::npos);
    EXPECT_NE(
        resident_advance.find(
            "logical_state.targetSequenceLengthDeviceForRequest(request_index)"),
        std::string::npos);
    EXPECT_NE(
        resident_advance.find(
            "forwardImpl(&token_shadow,condition_token_device,1,1,"
            "ForwardExecutionRole::MTPCondition,"
            "mtpConditionForwardInvocation(purpose),"
            "condition_position_device,condition_sequence_length_device)"),
        std::string::npos)
        << "The captured condition graph must bind the paired mailbox token, "
           "position, and sequence length.";

    EXPECT_NE(
        target_advance.find(
            "publishDeviceResidentLogicalSequenceStateFromTargetSample("
            "target_sample_slot,live_position_device)"),
        std::string::npos);
    EXPECT_NE(
        target_advance.find(
            "advanceMTPMainConditionFromDeviceResidentLogicalState("
            "token_shadow,logical_state,purpose,0)"),
        std::string::npos)
        << "Target slots must enter the same typed mailbox path rather than a "
           "token-only replay API.";
}

/**
 * @brief Ordinary forced decode binds only the mailbox token and canonical KV geometry.
 *
 * A device-resident mailbox's target sequence-length row describes the logical
 * length already present in KV.  It is therefore valid geometry for an MTP
 * condition transaction, whose grouped append machinery consumes that row, but
 * it is not an append-row count for an ordinary one-token main decode.  The
 * latter must retain the mailbox token/event edge while taking its scalar
 * position snapshot from canonical device KV and using the graph's captured
 * one-row append width.  This structural regression protects CUDA and ROCm
 * together because both backends consume the same ForwardInput contract.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     OrdinaryForcedResidentContinuationUsesCanonicalScalarKVGeometry)
{
    const auto orchestrator_source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto ordinary_advance = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "advanceOrdinaryMainConditionFromDeviceResidentLogicalState(",
            "advanceMTPMainConditionFromDeviceResidentLogicalState(")));
    const auto forward_impl = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(",
            "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(")));

    EXPECT_NE(
        ordinary_advance.find(
            "logical_state.nextConditionTokenDeviceForRequest(request_index)"),
        std::string::npos)
        << "The forced continuation token must remain device-resident.";
    EXPECT_EQ(
        ordinary_advance.find(
            "logical_state.targetPositionDeviceForRequest(request_index)"),
        std::string::npos)
        << "Ordinary scalar decode position comes from canonical device KV, not "
           "the mailbox's already-resident logical length.";
    EXPECT_EQ(
        ordinary_advance.find(
            "logical_state.targetSequenceLengthDeviceForRequest(request_index)"),
        std::string::npos)
        << "A mailbox logical length is not a scalar KV append-row count.";
    EXPECT_NE(
        ordinary_advance.find(
            "forwardImpl(&token_shadow,condition_token_device,1,1,"
            "ForwardExecutionRole::MainInference,"
            "ForwardInvocationKind::ExplicitDecode,nullptr,nullptr)"),
        std::string::npos)
        << "Forced scalar decode must select the same no-geometry-override "
           "contract as ordinary production decode.";

    EXPECT_NE(
        forward_impl.find(
            "materialize_serial_decode_position_from_device_kv=true"),
        std::string::npos)
        << "The normal scalar graph path must snapshot the canonical device KV "
           "count before it appends the captured row.";
    EXPECT_NE(
        forward_impl.find(
            "input.device_decode_position=DeviceDecodePositionBinding{"),
        std::string::npos);
    EXPECT_NE(
        forward_impl.find(
            ".cached_tokens=state_.kv_cache->deviceSequenceCachedTokenCountPtr(0)"),
        std::string::npos)
        << "The graph-native scalar position binding must name the canonical "
           "device KV count rather than a mutable mailbox length.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, DGOResidentPublicationDoesNotMutateKVBeforeLogicalStateIsResident)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp");
    const auto support_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::supportsDeviceResidentLogicalSequenceStatePublication() const",
        "bool DeviceGraphOrchestrator::materializeMTPDraftTokenPublicationGraph(");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareDeviceResidentMTPSpecPublicationMetadata(",
        "std::vector<ForwardExecutionEngine::ReplayCacheObservation>");
    const auto compact_support =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(support_body));
    const auto compact_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_source));

    EXPECT_NE(header.find("supportsDeviceResidentLogicalSequenceStatePublication"),
              std::string::npos)
        << "DGO logical-state publication needs a named gate separate from IKVCache support.";
    EXPECT_NE(compact_support.find("state_.device_id.is_gpu()"),
              std::string::npos);
    EXPECT_NE(compact_support.find("state_.kv_cache!=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_support.find("state_.kv_cache->supportsDeviceResidentSequenceStatePublication()"),
              std::string::npos)
        << "DGO logical-state publication must stay tied to a cache that can "
           "publish device head/count mirrors.";

    const size_t kv_support = compact_prepare.find("supportsDeviceResidentSequenceStatePublication()");
    const size_t dgo_support = compact_prepare.find("supportsDeviceResidentLogicalSequenceStatePublication()");
    const size_t graph_materialize = compact_prepare.find("materializeMTPSpeculativeStatePublicationGraph(");
    ASSERT_NE(kv_support, std::string::npos);
    ASSERT_NE(dgo_support, std::string::npos);
    ASSERT_NE(graph_materialize, std::string::npos);
    EXPECT_LT(kv_support, dgo_support);
    EXPECT_LT(dgo_support, graph_materialize)
        << "The strict publication graph cannot be materialized before both ownership gates pass.";
    EXPECT_NE(compact_stage.find("publishSequenceStateFromDeviceMetadata("),
              std::string::npos)
        << "KV mutation belongs to the captured stage proven by the preflight gates.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, KVCacheDeviceResidentPublicationContractRequiresDeviceCounts)
{
    const auto source =
        readFile(repoRoot() / "src/v2/kernels/IKVCache.h");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    EXPECT_NE(compact.find("structDeviceSequenceStatePublicationRequest"),
              std::string::npos);
    EXPECT_EQ(compact.find("structHostSequenceStatePublicationRequest"),
              std::string::npos)
        << "GPU publication must not expose a host state-adoption request.";
    EXPECT_NE(compact.find("target_cached_tokens_device"),
              std::string::npos);
    EXPECT_NE(compact.find("accepted_state_counts_device"),
              std::string::npos);
    EXPECT_NE(compact.find("publication_ok_flags_device"),
              std::string::npos);
    EXPECT_NE(compact.find("enumclassDeviceSequenceStatePublicationBasis"),
              std::string::npos)
        << "GPU publication must name the immutable state basis instead of "
           "inferring ring ownership from a target count.";
    EXPECT_NE(compact.find("CapturedBase"),
              std::string::npos);
    EXPECT_NE(compact.find("CurrentVisibleWindow"),
              std::string::npos);
    EXPECT_NE(compact.find("base_sequence_state_checkpoint_device"),
              std::string::npos);
    EXPECT_NE(compact.find("base_sequence_state_checkpoint_bytes"),
              std::string::npos)
        << "Captured-base publication must carry the opaque pre-verifier "
           "head/count checkpoint needed to reconstruct wrapped ring state.";
    EXPECT_NE(compact.find("stream!=nullptr"),
              std::string::npos)
        << "GPU sequence-state publication must not be expressible on the "
           "default/null stream.";
    EXPECT_NE(compact.find("supportsDeviceResidentSequenceStatePublication()const"),
              std::string::npos);
    EXPECT_EQ(compact.find("adoptSequenceStateFromHostMetadata("),
              std::string::npos)
        << "Direct device publication is authoritative and must not have a host adoption twin.";
    EXPECT_NE(compact.find("returnfalse;"),
              std::string::npos)
        << "The default IKVCache implementation must hard-fail until a cache "
           "owns device-readable count/head state.";
    EXPECT_NE(
        source.find(
            "cannot reconstruct the pre-verifier"),
        std::string::npos)
        << "The contract must document why target count alone cannot recover "
           "a wrapped ring's immutable pre-verifier state.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUKVLogicalBlockAccessRequiresExplicitStreams)
{
    const auto interface_source =
        readFile(repoRoot() / "src/v2/kernels/IKVCache.h");
    const auto cuda_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp");
    const auto cuda_tq_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.cu");
    const auto rocm_tq_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip");

    const auto cuda_export = sliceBetween(
        cuda_source,
        "bool CUDARingKVCache<Precision>::exportLogicalBlock(",
        "bool CUDARingKVCache<Precision>::importLogicalBlock(");
    const auto cuda_import = sliceBetween(
        cuda_source,
        "bool CUDARingKVCache<Precision>::importLogicalBlock(",
        "bool CUDARingKVCache<Precision>::truncateSequence(");
    const auto rocm_export = sliceBetween(
        rocm_source,
        "bool ROCmRingKVCache<Precision>::exportLogicalBlock(",
        "bool ROCmRingKVCache<Precision>::importLogicalBlock(");
    const auto rocm_import = sliceBetween(
        rocm_source,
        "bool ROCmRingKVCache<Precision>::importLogicalBlock(",
        "bool ROCmRingKVCache<Precision>::truncateSequence(");
    const auto cuda_tq_export = sliceBetween(
        cuda_tq_source,
        "bool CUDARingKVCacheTQ::exportLogicalBlock(",
        "bool CUDARingKVCacheTQ::importLogicalBlock(");
    const auto cuda_tq_import = sliceBetween(
        cuda_tq_source,
        "bool CUDARingKVCacheTQ::importLogicalBlock(",
        "bool CUDARingKVCacheTQ::get_kv(");
    const auto rocm_tq_export = sliceBetween(
        rocm_tq_source,
        "bool ROCmRingKVCacheTQ::exportLogicalBlock(",
        "bool ROCmRingKVCacheTQ::importLogicalBlock(");
    const auto rocm_tq_import = sliceBetween(
        rocm_tq_source,
        "bool ROCmRingKVCacheTQ::importLogicalBlock(",
        "bool ROCmRingKVCacheTQ::get_kv(");

    const auto compact_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(interface_source));
    const std::vector<std::string> bodies = {
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_export)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_import)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_export)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_import)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_tq_export)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_tq_import)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_tq_export)),
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_tq_import)),
    };

    EXPECT_NE(interface_source.find("GPU implementations require @ref stream"),
              std::string::npos)
        << "The API contract must tell callers that GPU logical KV access is stream-owned.";
    EXPECT_NE(compact_interface.find("void*stream=nullptr"),
              std::string::npos)
        << "CPU callers may still omit streams; GPU implementations enforce when streams are required.";

    for (const auto &body : bodies)
    {
        EXPECT_NE(
            body.find("requireGPUExecutionStream(desc.stream,"),
            std::string::npos)
            << "Every ordinary and TurboQuant GPU logical KV operation must "
               "throw at its API boundary when no exact stream is supplied.";
        EXPECT_EQ(body.find("getEffectiveStream(nullptr)"), std::string::npos)
            << "GPU logical KV import/export must not quietly fall back to a default stream.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUKVSequenceStateIsCanonicalAndHasNoHostMirror)
{
    const auto cuda_cache_header =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.h");
    const auto cuda_tq_header =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.h");
    const auto rocm_cache_header =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.h");
    const auto rocm_tq_header =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.h");
    const auto cuda_base =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheBase.h") +
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheBase.cpp") +
        cuda_cache_header +
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu") +
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTensorAdapter.cpp") +
        cuda_tq_header +
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.cu");
    const auto rocm_base =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheBase.h") +
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheBase.cpp") +
        rocm_cache_header +
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp") +
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheKernels.hip") +
        rocm_tq_header +
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip");
    const auto cuda_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_base));
    const auto rocm_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_base));

    for (const auto *compact : {&cuda_compact, &rocm_compact})
    {
        EXPECT_NE(compact->find("d_count_params_"), std::string::npos);
        EXPECT_EQ(compact->find("h_count_params_"), std::string::npos);
        EXPECT_EQ(compact->find("h_head_params_"), std::string::npos);
        EXPECT_EQ(compact->find("h_append_count_params_"), std::string::npos);
        EXPECT_EQ(compact->find("d_append_count_params_"), std::string::npos);
        EXPECT_NE(compact->find("deviceCachedTokenCountPtr("), std::string::npos);
        EXPECT_NE(compact->find("deviceRingHeadPtr("), std::string::npos);
        EXPECT_NE(compact->find("supportsDeviceResidentSequenceStatePublication()constoverride"),
                  std::string::npos);
        EXPECT_NE(compact->find("d_head_params_!=nullptr&&d_count_params_!=nullptr"),
                  std::string::npos)
            << "Caches may publish sequence state only when both canonical device rows exist.";
        EXPECT_EQ(compact->find("refreshHostDeviceParamMirror("), std::string::npos);
        EXPECT_EQ(compact->find("uploadHostDeviceParamMirror("), std::string::npos);
        EXPECT_EQ(compact->find("synchronizeHostSequenceStateFromDevice("),
                  std::string::npos)
            << "Production GPU state must never be adopted into a parallel host authority.";
        EXPECT_EQ(compact->find("entryHead("), std::string::npos);
        EXPECT_EQ(compact->find("entryCount("), std::string::npos);
        EXPECT_EQ(compact->find("setEntryHead("), std::string::npos);
        EXPECT_EQ(compact->find("setEntryCount("), std::string::npos);
        EXPECT_EQ(compact->find("resetEntry("), std::string::npos)
            << "Derived cache entries must not expose a second mutable ring ledger.";
        EXPECT_EQ(compact->find("entry.head"), std::string::npos);
        EXPECT_EQ(compact->find("entry.count"), std::string::npos);
        EXPECT_EQ(compact->find("read_past_host_count"), std::string::npos);
        EXPECT_EQ(compact->find("scratch_valid"), std::string::npos);
        EXPECT_EQ(compact->find("converted_count"), std::string::npos)
            << "GPU conversion validity must be decided from canonical device state.";
        EXPECT_NE(compact->find("append_count_sources_"), std::string::npos)
            << "Padded graphs must bind the persistent arena-owned length row directly.";
        EXPECT_NE(compact->find("kv_sequence_state_advance_kernel"),
                  std::string::npos)
            << "Every append must advance canonical device count/head in graph order.";
        EXPECT_NE(compact->find("kv_sequence_state_advance("),
                  std::string::npos);
        EXPECT_EQ(compact->find("voidring_append_kernel("), std::string::npos)
            << "GPU append must not retain a host-selected static-head kernel.";
        EXPECT_EQ(compact->find("voidring_append_verifier_rows_kernel("),
                  std::string::npos)
            << "Grouped verifier publication must read the canonical device head.";
        EXPECT_EQ(compact->find("voidring_gather_batched_kernel("),
                  std::string::npos)
            << "Grouped reads must not retain host tail/count gather kernels.";
    }

    for (const auto &name : {
             "cuda_ring_append_fp32(",
             "cuda_ring_append_fp16(",
             "cuda_ring_append_bf16(",
             "cuda_ring_append_q8_1("})
    {
        EXPECT_EQ(cuda_compact.find(name), std::string::npos)
            << "CUDA static-head append wrapper must remain retired: " << name;
    }
    for (const auto &name : {
             "hip_ring_append_fp32(",
             "hip_ring_append_fp16(",
             "hip_ring_append_bf16(",
             "hip_ring_append_q8_1(",
             "hip_ring_gather_batched_fp32(",
             "hip_ring_gather_batched_fp16(",
             "hip_ring_gather_batched_bf16(",
             "hip_ring_gather_batched_q8_1("})
    {
        EXPECT_EQ(rocm_compact.find(name), std::string::npos)
            << "ROCm static host-metadata wrapper must remain retired: " << name;
    }
    EXPECT_EQ(rocm_compact.find("allocate_entry("), std::string::npos);
    EXPECT_EQ(rocm_compact.find("free_entry("), std::string::npos)
        << "ROCm pooled KV allocation must fail closed rather than fall back per entry.";

    const auto assert_payload_entry_has_no_ring_ledger = [](const std::string &header,
                                                             const std::string &entry_begin,
                                                             const std::string &entry_end)
    {
        const auto entry = removeAsciiWhitespace(stripCommentsAndStringLiterals(
            sliceBetween(header, entry_begin, entry_end)));
        EXPECT_EQ(entry.find("inthead"), std::string::npos);
        EXPECT_EQ(entry.find("intcount"), std::string::npos);
        EXPECT_EQ(entry.find("tail("), std::string::npos);
        EXPECT_EQ(entry.find("is_wrapped("), std::string::npos);
    };
    assert_payload_entry_has_no_ring_ledger(
        cuda_cache_header, "struct CUDARingKVEntry", "class CUDARingKVCache");
    assert_payload_entry_has_no_ring_ledger(
        rocm_cache_header, "struct ROCmRingKVEntry", "class ROCmRingKVCache");
    assert_payload_entry_has_no_ring_ledger(
        cuda_tq_header, "struct TQEntry", "std::vector<std::vector<TQEntry>> entries_");
    assert_payload_entry_has_no_ring_ledger(
        rocm_tq_header, "struct TQEntry", "struct ScratchBuffer");

    const auto stage =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/KVCacheAppendStage.h") +
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/KVCacheAppendStage.cpp");
    const auto capture_guard =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/GraphCaptureGuard.h");
    EXPECT_EQ(stage.find("isGraphCaptureHostBookkeepingActive"), std::string::npos);
    EXPECT_EQ(stage.find("hostBookkeepingAppendTokensForRequest"), std::string::npos);
    EXPECT_EQ(stage.find("request_sequence_lengths ="), std::string::npos);
    EXPECT_EQ(capture_guard.find("tls_graph_capture_host_bookkeeping"),
              std::string::npos)
        << "Graph capture must not expose a switch that revives host-state mutation.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUKVCheckpointAndTruncateStayDeviceResidentAcrossBackends)
{
    const auto interface_source =
        readFile(repoRoot() / "src/v2/kernels/IKVCache.h");
    const auto cuda_base_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheBase.cpp");
    const auto rocm_base_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheBase.cpp");
    const auto cuda_cache_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto rocm_cache_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp");
    const auto cuda_tq_header =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.h");
    const auto rocm_tq_header =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.h");

    const auto compact_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(interface_source));
    EXPECT_NE(compact_interface.find("deviceSequenceStateCheckpointBytes()const"),
              std::string::npos);
    EXPECT_NE(compact_interface.find("captureDeviceSequenceStateCheckpoint("),
              std::string::npos);
    EXPECT_NE(compact_interface.find("restoreDeviceSequenceStateCheckpoint("),
              std::string::npos);

    const std::array<std::pair<std::string, std::string>, 2> backend_sources = {{
        {"CUDA", cuda_base_source},
        {"ROCm", rocm_base_source},
    }};
    for (const auto &[backend_name, source] : backend_sources)
    {
        const std::string class_name =
            backend_name == "CUDA" ? "CUDARingKVCacheBase" : "ROCmRingKVCacheBase";
        const auto truncate = removeAsciiWhitespace(stripCommentsAndStringLiterals(
            sliceBetween(
                source,
                "bool " + class_name + "::truncateSequence(",
                "bool " + class_name + "::observeDeviceSequenceState(")));
        const auto checkpoint = removeAsciiWhitespace(stripCommentsAndStringLiterals(
            sliceBetween(
                source,
                "size_t " + class_name + "::deviceSequenceStateCheckpointBytes() const",
                "const int *" + class_name + "::deviceDynamicAppendCountPtr(")));

        EXPECT_NE(truncate.find("kv_sequence_state_truncate("), std::string::npos)
            << backend_name << " truncate must be one device kernel over every layer.";
        EXPECT_EQ(truncate.find("observeDeviceSequenceState("), std::string::npos);
        EXPECT_EQ(truncate.find("DeviceSynchronize("), std::string::npos);
        EXPECT_EQ(truncate.find("StreamSynchronize("), std::string::npos);
        EXPECT_EQ(truncate.find("Memcpy"), std::string::npos);
        EXPECT_EQ(truncate.find("std::vector"), std::string::npos);

        EXPECT_NE(checkpoint.find("kv_sequence_state_checkpoint_capture("),
                  std::string::npos);
        EXPECT_NE(checkpoint.find("kv_sequence_state_checkpoint_restore("),
                  std::string::npos);
        EXPECT_EQ(checkpoint.find("observeDeviceSequenceState("), std::string::npos);
        EXPECT_EQ(checkpoint.find("DeviceSynchronize("), std::string::npos);
        EXPECT_EQ(checkpoint.find("StreamSynchronize("), std::string::npos);
        EXPECT_EQ(checkpoint.find("Memcpy"), std::string::npos);
        EXPECT_EQ(checkpoint.find("std::vector"), std::string::npos);
    }

    const auto cuda_derived_truncate =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            cuda_cache_source,
            "bool CUDARingKVCache<Precision>::truncateSequence(",
            "template <ActivationPrecision Precision>")));
    const auto rocm_derived_truncate =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            rocm_cache_source,
            "bool ROCmRingKVCache<Precision>::truncateSequence(",
            "template <ActivationPrecision Precision>")));
    EXPECT_NE(cuda_derived_truncate.find("CUDARingKVCacheBase::truncateSequence("),
              std::string::npos);
    EXPECT_NE(rocm_derived_truncate.find("ROCmRingKVCacheBase::truncateSequence("),
              std::string::npos);

    EXPECT_EQ(cuda_tq_header.find("truncateSequence("), std::string::npos)
        << "CUDA TurboQuant must inherit the one canonical device truncate path.";
    EXPECT_EQ(rocm_tq_header.find("truncateSequence("), std::string::npos)
        << "ROCm TurboQuant must inherit the one canonical device truncate path.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, AttentionSnapshotDescriptorsNeverObserveGPUSequenceState)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/AttentionComputeStage.cpp");
    const auto dump_body = removeAsciiWhitespace(stripCommentsAndStringLiterals(
        sliceBetween(
            source,
            "StageDumpInfo AttentionComputeStage::buildDumpInfoImpl() const",
            "StageBufferRequirements AttentionComputeStage::getBufferRequirements() const")));

    EXPECT_NE(
        dump_body.find("if(debug_effective_k_tensor_&&debug_effective_v_tensor_)"),
        std::string::npos)
        << "captured snapshot metadata must use the cache view published by execute()";
    EXPECT_NE(
        dump_body.find("if(params_.kv_cache&&params_.layer_idx>=0&&params_.device_id.is_cpu())"),
        std::string::npos)
        << "host sequence-state inspection must be confined to host-owned CPU caches";

    const auto gpu_branch_end = dump_body.find(
        "if(params_.Q)",
        dump_body.find("debug_effective_k_tensor_"));
    ASSERT_NE(gpu_branch_end, std::string::npos);
    const auto descriptor_selection = dump_body.substr(0, gpu_branch_end);
    const auto cpu_branch = descriptor_selection.find("params_.device_id.is_cpu()");
    ASSERT_NE(cpu_branch, std::string::npos);
    EXPECT_EQ(
        descriptor_selection.substr(0, cpu_branch).find("get_cached_tokens("),
        std::string::npos)
        << "a GPU snapshot manifest must not download the canonical cache count";
    EXPECT_EQ(
        descriptor_selection.substr(0, cpu_branch).find("get_kv("),
        std::string::npos)
        << "a GPU snapshot manifest must not enter the scalar cache retrieval path";
}

TEST(Test__GpuWorkspaceAllocationPolicy, KVCacheDevicePublicationPrimitiveIsWrappedRingSafe)
{
    const auto cuda_base_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheBase.cpp");
    const auto rocm_base_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheBase.cpp");
    const auto cuda_base =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheBase.h") +
        cuda_base_source +
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto rocm_base =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheBase.h") +
        rocm_base_source +
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheKernels.hip");
    const auto cuda_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_base));
    const auto rocm_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_base));
    const auto cuda_publish =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            cuda_base_source,
            "bool CUDARingKVCacheBase::publishSequenceStateFromDeviceMetadata(",
            "\n\n} // namespace llaminar2")));
    const auto rocm_publish =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            rocm_base_source,
            "bool ROCmRingKVCacheBase::publishSequenceStateFromDeviceMetadata(",
            "\n\n} // namespace llaminar2")));

    for (const auto *compact : {&cuda_compact, &rocm_compact})
    {
        EXPECT_NE(compact->find("publishSequenceStateFromDeviceMetadata("),
                  std::string::npos);
        EXPECT_NE(compact->find("kv_sequence_state_publish_kernel"),
                  std::string::npos);
        EXPECT_NE(compact->find("!stream"),
                  std::string::npos)
            << "Device publication must reject implicit/default streams.";
        EXPECT_NE(compact->find("first_seq_idx+request_count>batch_size"),
                  std::string::npos)
            << "Batch-range validation must happen before enqueueing a publication kernel.";
        EXPECT_NE(compact->find("publication_ok_flags[request_idx]"),
                  std::string::npos)
            << "Invalid verifier outcomes must not mutate KV sequence metadata.";
        EXPECT_NE(compact->find("accepted_state_counts[request_idx]"),
                  std::string::npos)
            << "Accepted-row counts must remain visible for validation/accounting.";
        EXPECT_NE(compact->find("target_cached_tokens[request_idx]"),
                  std::string::npos)
            << "The target cached-token count must drive the published valid window.";
        EXPECT_NE(compact->find("tail=old_head-old_count"),
                  std::string::npos)
            << "A wrapped-ring publication must preserve the current ring tail.";
        EXPECT_NE(compact->find("(tail+target_count)%max_seq_len"),
                  std::string::npos)
            << "A wrapped-ring publication must clamp the head to the accepted target length.";
        EXPECT_NE(compact->find("d_counts[entry_idx]=target_count"),
                  std::string::npos)
            << "Device publication must update the canonical count row for subsequent attention.";
        EXPECT_EQ(compact->find("adoptSequenceStateFromHostMetadata("),
                  std::string::npos)
            << "GPU cache state publication must have one device owner.";
        EXPECT_EQ(compact->find("HostSequenceStatePublicationRequest"),
                  std::string::npos)
            << "Backend implementations must not retain the retired host request type.";
    }

    for (const auto *publish : {&cuda_publish, &rocm_publish})
    {
        EXPECT_EQ(publish->find("deviceToHost"), std::string::npos);
        EXPECT_EQ(publish->find("hostToDevice"), std::string::npos);
        EXPECT_EQ(publish->find("Memcpy"), std::string::npos)
            << "Captured KV publication must enqueue only its device metadata kernel.";
        EXPECT_EQ(publish->find("synchronize"), std::string::npos)
            << "Diagnostic modes must not turn a graph-capturable publication primitive into a host barrier.";
        EXPECT_EQ(publish->find("malloc"), std::string::npos);
        EXPECT_EQ(publish->find("free("), std::string::npos)
            << "Publication storage belongs to setup-owned KV and graph workspaces.";
    }

    const auto dgo_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto support_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::supportsDeviceResidentMTPSpecStatePublication() const",
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(");
    const auto compact_support =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(support_body));
    EXPECT_NE(compact_support.find("supportsDeviceResidentLogicalSequenceStatePublication()"),
              std::string::npos);
    EXPECT_NE(compact_support.find("supportsDeviceResidentSequenceStatePublication()"),
              std::string::npos)
        << "DGO resident publication must stay tied to cache-side device publication support.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, AttentionDeviceParamsCanDeriveFromDeviceKVState)
{
    const auto interface_source =
        readFile(repoRoot() / "src/v2/tensors/TensorKernels.h");
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/AttentionComputeStage.cpp");
    const auto cuda_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/attention/CUDAFlashAttentionKernelT.h") +
        readFile(repoRoot() / "src/v2/kernels/cuda/attention/CUDAFlashAttentionKernelT.cpp") +
        readFile(repoRoot() / "src/v2/kernels/cuda/attention/CUDAFlashAttentionShardImpl.cu.inc");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/attention/ROCmFlashAttentionKernelT.h") +
        readFile(repoRoot() / "src/v2/kernels/rocm/attention/ROCmFlashAttentionKernelT.cpp") +
        readFile(repoRoot() / "src/v2/kernels/rocm/attention/ROCmFlashAttentionKernels.hip");

    const auto interface_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(interface_source));
    const auto stage_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_source));
    const auto update_dynamic_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            stage_source,
            "void AttentionComputeStage::updateDynamicParams(",
            "bool AttentionComputeStage::supportsDeviceResidentDynamicPositionReplay(")));
    const auto execute_device_params_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            stage_source,
            "if (gpu_stage && params_.kv_cache && params_.layer_idx >= 0)",
            "// Get device index using proper ordinal for GPU devices")));
    const auto cuda_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cuda_source));
    const auto rocm_compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_source));

    EXPECT_NE(interface_compact.find("prepareDynamicAttnParamsFromDeviceSequenceState("),
              std::string::npos);
    EXPECT_NE(interface_compact.find("returnfalse;"), std::string::npos)
        << "Unsupported attention kernels must hard-fail device-owned sequence-state prep.";

    EXPECT_NE(stage_compact.find("deviceCachedTokenCountPtr(params_.layer_idx,0)"),
              std::string::npos);
    EXPECT_NE(stage_compact.find("prepareDynamicAttnParamsFromDeviceSequenceState("),
              std::string::npos);
    EXPECT_NE(stage_compact.find("dynamic_pre_append_cached_tokens_"),
              std::string::npos)
        << "Attention must make the pre-append KV history a request-local stage boundary.";
    EXPECT_NE(update_dynamic_body.find("dynamic_post_append_kv_len_=std::clamp(pre_append_cached_tokens+logical_seq_len,1,cache_capacity)"),
              std::string::npos);
    EXPECT_EQ(update_dynamic_body.find("kv_len>logical_seq_len"),
              std::string::npos)
        << "Reusable prefill graphs must record device-count derivation even when captured with no prefix history.";
    EXPECT_NE(execute_device_params_body.find("has_current_dynamic_sequence_state||effective_kv_len>logical_seq_len||isGraphCaptureActive()"),
              std::string::npos)
        << "Every captured prefill must record the canonical device-count "
           "parameter producer, including setup materialization with no host "
           "dynamic-sequence mirror; eager execution may still require an "
           "established dynamic boundary.";
    EXPECT_EQ(stage_compact.find("!tq_cache"), std::string::npos)
        << "TQ attention must derive dynamic parameters from the same canonical device count as standard caches.";

    for (const auto *compact : {&cuda_compact, &rocm_compact})
    {
        EXPECT_NE(compact->find("prepare_device_params_from_count"),
                  std::string::npos);
        EXPECT_NE(compact->find("derive_attention_params_from_cached_tokens"),
                  std::string::npos);
        EXPECT_NE(compact->find("dynamic_attn_device_derived_"),
                  std::string::npos)
            << "Backend compute paths must not overwrite device-derived params "
               "with host scalar uploads.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPSpecStatePublicationSeparatesSidecarReplaySafety)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto publish_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(",
        "std::vector<ForwardExecutionEngine::ReplayCacheObservation>");
    const auto mutation_body = sliceBetween(
        source,
        "void DeviceGraphOrchestrator::handleLivePrefixReplayStateAfterMutation(",
        "PrefixCacheFingerprintResult DeviceGraphOrchestrator::buildCurrentPrefixFingerprint(");
    /*
     * MTP spec-state publication replaces live main/MTP KV and recurrent state
     * with verifier-captured rows. GPU sidecar replay is mandatory because
     * graph construction gives dense and MoE sidecars persistent, non-aliasing
     * dynamic storage. GPU main graph replay uses a typed lifetime policy:
     * byte-proven single-token decode and all-position verifier captures remain
     * warm, while genuinely live-state-versioned multi-row ordinary decode is
     * invalidated.
     */
    EXPECT_EQ(header.find("preservesMTPSidecarReplayAfterSpecPublication"),
              std::string::npos)
        << "GPU sidecar replay is a hard ownership contract, not an optional "
           "capability advertisement.";
    const auto executable_publish_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(publish_body));
    EXPECT_NE(executable_publish_body.find("plan.requiresCorrectionReplay()?"),
              std::string::npos)
        << "Spec-state publication diagnostics must distinguish accepted "
           "publication from rejected correction.";
    EXPECT_NE(executable_publish_body.find(
                  "handleLivePrefixReplayStateAfterMutation(mutation_reason,)"),
              std::string::npos)
        << "MTP accepted-state publication must keep a main/verifier replay-state "
           "mutation boundary.";
    EXPECT_EQ(mutation_body.find("preserve_gpu_replay_state"),
              std::string::npos)
        << "Callers must not bypass the typed graph-lifetime policy with a raw boolean.";

    const auto executable_mutation_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mutation_body));
    EXPECT_NE(executable_mutation_body.find(
                  "constboolpreserve_sidecar_replay=state_.device_id.is_gpu()&&(correction_replay_boundary||reason==LivePrefixMutationReason::PrefixRestore);"),
              std::string::npos)
        << "Accepted/rejected publication and prefix restore must preserve GPU "
           "sidecar captures through the persistent-buffer contract.";
    EXPECT_EQ(executable_mutation_body.find(
                  "if(state_.device_id.is_gpu()){forward_engine_->resetCapturedReplayState();"),
              std::string::npos)
        << "A GPU publication boundary must not blanket-reset byte-proven graph captures.";
    EXPECT_NE(executable_mutation_body.find(
                  "constboolpreserve_single_token_decode_replay=state_.device_id.is_gpu();"),
              std::string::npos)
        << "Only GPU domains with byte-proven stable device state may retain ordinary single-token replay.";
    EXPECT_NE(executable_mutation_body.find(
                  "resetCapturedReplayStateForCorrectionReplay(live_replay_state_epoch_,preserve_single_token_decode_replay)"),
              std::string::npos)
        << "Accepted publication must use the typed replay-lifetime policy on every backend.";
    EXPECT_NE(mutation_body.find("correction_replay_typed_live_state"),
              std::string::npos);
    EXPECT_NE(mutation_body.find("preserved_byte_proven_device_state"),
              std::string::npos)
        << "Perfstats must identify preservation backed by the persistent graph replay regressions.";
    EXPECT_EQ(mutation_body.find("correction_replay_all_gpu_segments"),
              std::string::npos)
        << "The obsolete blanket GPU reset policy must not return.";
    EXPECT_EQ(mutation_body.find("reset_until_device_state_indirection_proven"),
              std::string::npos)
        << "The device-state indirection debt was retired by byte-exact CUDA/ROCm lifetime tests.";
    EXPECT_EQ(mutation_body.find("prefix_restore_discard_cached_graphs"),
              std::string::npos)
        << "Prefix restore must not destroy graph executables and recapture the "
           "first continuation token.";
    EXPECT_NE(executable_mutation_body.find(
                  "rebindCapturedReplayStateAfterPrefixRestore(live_replay_state_epoch_)"),
              std::string::npos)
        << "Prefix restore must use the typed replay policy and explicit stream "
           "rebind contract.";
    EXPECT_NE(mutation_body.find("prefix_restore_typed_live_state"),
              std::string::npos)
        << "Perf stats must identify typed graph reuse at prefix restore.";
    EXPECT_NE(executable_mutation_body.find("resetMTPSidecarDepth0ReplayState()"),
              std::string::npos)
        << "Replay-unsafe sidecars must recapture instead of reusing stale "
           "captured metadata.";
    EXPECT_NE(mutation_body.find("reset_after_spec_publication"),
              std::string::npos)
        << "Perf stats must identify sidecar recapture caused by a spec "
           "publication boundary.";
    EXPECT_NE(mutation_body.find("sidecar_replay_reset"),
              std::string::npos)
        << "Replay-unsafe sidecar resets synchronize capture streams; Phase 10 "
           "tuning must keep that wall-clock cost visible.";
    EXPECT_NE(mutation_body.find("preserved_for_spec_publication"),
              std::string::npos)
        << "Perf stats must make the sidecar replay preservation explicit.";
    EXPECT_NE(mutation_body.find("preserved_for_prefix_restore"),
              std::string::npos)
        << "Perf stats must make prefix-restore sidecar reuse explicit.";
    EXPECT_NE(executable_mutation_body.find(
                  "if(preserves_live_graph_replay)"),
              std::string::npos)
        << "A typed live-state boundary must not globally reset kernel dynamic "
           "state while graph executables are preserved.";
    EXPECT_NE(mutation_body.find("preserved_for_live_state_graph_replay"),
              std::string::npos)
        << "Perf stats must make kernel dynamic-state preservation explicit.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEMTPSidecarUsesPersistentDepthScopedMetadata)
{
    const auto graph_source =
        readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto dgo_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto ffn_body = sliceBetween(
        graph_source,
        "ComputeGraph MoERoutedFFNService::buildFFNGraphForLayer(",
        "// =====================================================================\n"
        "        // Stage 1: Pre-FFN RMSNorm");
    const auto shifted_replay_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::recordShiftedMTPKVReady(",
        "bool DeviceGraphOrchestrator::waitForPendingShiftedMTPKVReady(");
    const auto spec_publication_support_body = sliceBetween(
        dgo_source,
        "bool DeviceGraphOrchestrator::supportsMTPSpecStatePublication() const",
        "MTPVerifierRowCapability DeviceGraphOrchestrator::mtpVerifierRowCapability() const");

    const auto compact_ffn =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(ffn_body));
    const auto compact_graph = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(graph_source));
    const auto compact_raw_graph = removeAsciiWhitespace(graph_source);
    const auto compact_replay =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shifted_replay_body));
    const auto compact_spec_publication_support =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(spec_publication_support_body));

    EXPECT_NE(compact_ffn.find("constbooluse_mtp_runtime_table=mtp_sidecar_context;"),
              std::string::npos)
        << "Every MTP sidecar MoE fragment needs its own runtime table, even "
           "when the logical layer index aliases a main-model layer.";
    EXPECT_NE(compact_ffn.find("constMoERuntimeTableIdentityruntime_table_identity{"),
              std::string::npos)
        << "Runtime metadata ownership must be selected through a typed identity";
    EXPECT_NE(compact_ffn.find(".role=use_mtp_runtime_table?MoERuntimeTableRole::MTPDepth:"),
              std::string::npos)
        << "MTP sidecars must select the depth-scoped runtime-table role";
    EXPECT_NE(compact_ffn.find(".mtp_depth=use_mtp_runtime_table?mtp_depth_idx:-1"),
              std::string::npos);
    EXPECT_NE(compact_raw_graph.find("conststd::stringstage_key=device.to_string()+\"#layers_\"+std::to_string(core_.config().pp_layer_offset)+\"_\"+std::to_string(core_.config().n_layers);"),
              std::string::npos)
        << "Runtime metadata identity must retain the stage's exact global layer interval.";
    EXPECT_NE(compact_raw_graph.find("returnstage_key+\"#mtp_depth\"+std::to_string(identity.mtp_depth);"),
              std::string::npos)
        << "Sidecar metadata must retain both its stage and MTP depth so captured "
           "graphs cannot share another stage's or main-decode runtime slots.";
    EXPECT_NE(compact_ffn.find("device,runtime_table_identity,total_tokens"),
              std::string::npos)
        << "Every runtime-table lookup must consume the typed identity";
    EXPECT_NE(compact_ffn.find("collect_runtime_histogram=!use_mtp_runtime_table"),
              std::string::npos)
        << "Sidecar routing metadata is transient runtime state and must not "
           "feed request-level decode histograms.";
    EXPECT_NE(compact_ffn.find("register_runtime_histogram=collect_runtime_histogram"),
              std::string::npos)
        << "Runtime-table histogram registration must consume the same typed "
           "collection decision as the routing stage.";
    EXPECT_NE(graph_source.find("moe_mtp_sidecar_runtime_table_creations"),
              std::string::npos)
        << "Real-model Phase 9.6 integration tests need a perf counter proving "
           "MTP sidecars use persistent MoE runtime tables.";
    EXPECT_NE(graph_source.find("moe_mtp_sidecar_runtime_table_reuses"),
              std::string::npos)
        << "Runtime-table reuse should remain observable when graph fragments "
           "stay warm across MTP sidecar calls.";
    EXPECT_EQ(compact_replay.find("handleLivePrefixReplayStateAfterMutation("),
              std::string::npos)
        << "A shifted-KV update must never invoke the broad replay reset path.";
    EXPECT_NE(compact_spec_publication_support.find("supportsMoEDirectAllPositionRows("),
              std::string::npos)
        << "MoE spec-state publication support must remain gated by the "
           "separate direct-row capability, not by the decode-equivalent fallback.";
    EXPECT_EQ(compact_spec_publication_support.find("state_.device_id.is_gpu()"),
              std::string::npos)
        << "Backend identity alone must not promote MoE direct all-position "
           "publication.";
    EXPECT_EQ(compact_spec_publication_support.find("supportsDeviceResidentLogicalSequenceStatePublication"),
              std::string::npos)
        << "The direct publication support query should not quietly compose a "
           "device-resident shortcut; the capability producer must earn and "
           "advertise that state explicitly.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoERuntimeRefreshPublishesInitializedFlag)
{
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");
    const auto header_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.h");

    const auto refresh_body = sliceBetween(
        stage_source,
        "bool MoEExpertComputeStage::refreshRuntimeGroupedDecodePlacement(bool preserve_capture_ready)",
        "bool MoEExpertComputeStage::refreshFixedTopologyGroupedPrefillPlacement()");
    const std::string compact_refresh =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(refresh_body));

    EXPECT_NE(compact_refresh.find("moe_runtime_table_initialized_=false;"),
              std::string::npos)
        << "Failed graph-stable refreshes must clear the stage-local readiness "
           "flag before the next capture/replay observes stale placement state.";
    EXPECT_NE(compact_refresh.find("moe_runtime_table_initialized_=runtimeTableHasActiveGroupedDecodeBank();"),
              std::string::npos)
        << "A successful graph-stable placement refresh must publish the active "
           "runtime-bank check into the stage-local initialized flag.";
    EXPECT_NE(compact_refresh.find("&&moe_runtime_table_initialized_;"),
              std::string::npos)
        << "Capture-ready preservation must depend on the same initialized flag "
           "that decode execution will later read.";
    EXPECT_NE(compact_refresh.find("returnmoe_runtime_table_initialized_;"),
              std::string::npos)
        << "Explicit-owner LocalTP runtime tables must fail closed if the active "
           "bank disappears between graph build and replay.";
    expectNeedleBefore(
        compact_refresh,
        "moe_runtime_table_initialized_=runtimeTableHasActiveGroupedDecodeBank();",
        "runtime_grouped_decode_launch_state_prepared_=preserve_capture_ready",
        "The initialized flag must be refreshed before capture-ready bookkeeping.");

    EXPECT_NE(header_source.find("@brief Revalidates the graph-owned one-token MoE runtime placement."),
              std::string::npos)
        << "This private refresh method owns a subtle graph/runtime coherence "
           "contract and needs durable Doxygen guidance.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEVerifierRoutingTensorDecodeDoesNotRequireAllEnabledMask)
{
    const auto stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");
    const auto imoe_source =
        readFile(repoRoot() / "src/v2/kernels/IMoEKernel.h");
    const auto cuda_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");

    const auto verifier_replay_body = sliceBetween(
        stage_source,
        "struct ScopedSingleVerifierRow",
        "return executeSingleToken(ctx, MoEOverlayServicePhaseHint::GroupedVerifier);");
    const auto routing_tensor_predicate = sliceBetween(
        stage_source,
        "const bool require_device_routing_tensor_decode =",
        "if (can_try_device_routing_tensor_decode)");
    const auto routing_tensor_body = sliceBetween(
        stage_source,
        "if (can_try_device_routing_tensor_decode)",
        "if (is_gpu)");
    const auto compact_verifier_replay =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(verifier_replay_body));
    const auto compact_predicate =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(routing_tensor_predicate));
    const auto compact_body =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(routing_tensor_body));

    EXPECT_NE(compact_verifier_replay.find("params_.require_device_routing_tensor_decode=is_gpu;"),
              std::string::npos)
        << "GPU decode-equivalent verifier replay must use the explicit routing-tensor path.";
    EXPECT_EQ(compact_predicate.find("hasFullLocalExpertOwnership()"),
              std::string::npos)
        << "The mask-aware routing-tensor path must admit static apportioned "
           "LocalTP participants that own only their assigned complete experts.";
    EXPECT_EQ(compact_predicate.find("&&expertMaskAllEnabled()"),
              std::string::npos)
        << "Dynamic/LLEP masks can be participant scoped; all-enabled masks must "
           "not gate the decode-equivalent routing tensor path.";
    EXPECT_NE(compact_predicate.find("device_routing_expert_mask"),
              std::string::npos)
        << "Participant masks must be converted to byte masks before the device "
           "routing tensor path is considered usable.";
    EXPECT_NE(compact_body.find("required_expert_ids=device_routing_expert_mask_ptr?device_routing_required_expert_ids:all_expert_ids_;"),
              std::string::npos)
        << "Masked verifier routing must prepare only mask-active local experts "
           "instead of demanding a full replicated descriptor table.";
    EXPECT_NE(compact_body.find("ensureGemmEnginesForExperts(required_expert_ids)"),
              std::string::npos);
    EXPECT_NE(routing_tensor_body.find("device_routing_expert_mask_ptr"),
              std::string::npos)
        << "The device route calls must receive the participant mask so masked-off "
           "top-k slots become inactive on device.";
    EXPECT_NE(compact_body.find("kernel->groupedExpertDecodeFromRouting("),
              std::string::npos)
        << "Explicit routing must use one fused workspace-native backend contract.";
    EXPECT_EQ(compact_body.find("groupedExpertGateUpDecodeFromRouting("),
              std::string::npos)
        << "The production stage must not recreate per-slot gate/up tensors.";
    EXPECT_EQ(compact_body.find("groupedExpertDownDecodeFromRouting("),
              std::string::npos)
        << "The production stage must not retain the split explicit-routing down path.";
    EXPECT_NE(routing_tensor_predicate.find(
                  "masked-off top-k slots to -1"),
              std::string::npos)
        << "The non-obvious mask/ownership split needs inline guidance.";
    EXPECT_NE(routing_tensor_predicate.find(
                  "Do not require full local ownership here"),
              std::string::npos)
        << "The apportioned ownership invariant must remain explicit beside "
           "the production-path predicate.";
    EXPECT_NE(imoe_source.find("const uint8_t *expert_mask = nullptr"),
              std::string::npos)
        << "The backend interface must expose an explicit optional local-compute "
           "mask for routing-tensor decode.";
    EXPECT_NE(cuda_source.find("cudaMoE_float_to_masked_int("),
              std::string::npos)
        << "CUDA routing-tensor decode must keep masked slots on device instead "
           "of round-tripping routing ids through the host.";
    EXPECT_NE(rocm_source.find("hipMoE_float_to_masked_int("),
              std::string::npos)
        << "ROCm routing-tensor decode must use the same masked device conversion.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, TypedMTPLogitsReuseOnlyPreplannedDeviceOutputStorage)
{
    const auto orchestrator_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto helper_body = sliceBetween(
        orchestrator_source,
        "DeviceGraphOrchestrator::preplannedMTPLogitsBuffer(",
        "bool DeviceGraphOrchestrator::bindAllPositionLogitsOutputs(");
    const auto binding_body = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::bindAllPositionLogitsOutputs(",
        "void DeviceGraphOrchestrator::releaseBuffers()");
    const auto initialization_body = sliceBetween(
        orchestrator_source,
        "bool DeviceGraphOrchestrator::initializeBuffers(",
        "bool DeviceGraphOrchestrator::initializeMTPKVCaches(");
    const auto forward_body = sliceBetween(
        orchestrator_source,
        "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(",
        "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(");
    const auto compact_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(helper_body));
    const auto compact_binding =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(binding_body));
    const auto compact_initialization =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(initialization_body));
    const auto compact_forward =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(forward_body));

    EXPECT_NE(compact_helper.find(
                  "ForwardExecutionRole::GroupedMTPVerifier"),
              std::string::npos)
        << "Grouped verifier graphs must use the preplanned MTP output owner.";
    EXPECT_NE(compact_helper.find(
                  "ForwardExecutionRole::MTPCondition"),
              std::string::npos)
        << "Live MTP condition graphs must use the same capacity-owned output.";
    EXPECT_NE(compact_helper.find(
                  "shape.size()!=2||shape[0]<rows||shape[1]!=columns"),
              std::string::npos)
        << "Captured MTP outputs may use any runtime M within the preplanned "
           "row capacity.";
    EXPECT_NE(compact_helper.find("*device!=state_.device_id"),
              std::string::npos)
        << "Preplanned logits reuse must preserve exact device ownership.";
    EXPECT_NE(compact_helper.find("candidate->isMapped()"),
              std::string::npos)
        << "GPU MTP graph outputs must never adopt host-visible mapped storage.";
    EXPECT_NE(compact_helper.find("candidate->gpu_data_ptr()==nullptr"),
              std::string::npos);
    EXPECT_EQ(compact_helper.find("candidate->deviceValid()"),
              std::string::npos)
        << "Unwritten output storage is not required to contain valid input bytes.";
    EXPECT_NE(compact_initialization.find("BufferId::MTP_LOGITS,"),
              std::string::npos)
        << "The stable MTP logits owner must belong to the complete preplanned "
           "graph tensor family.";
    EXPECT_NE(compact_initialization.find(
                  "arena_->allocateDeviceStorage(id,state_.device_id)"),
              std::string::npos)
        << "Every registered member of the MTP graph tensor family must receive "
           "device-local storage before graph construction.";
    EXPECT_NE(compact_binding.find("preplannedMTPLogitsBuffer("),
              std::string::npos);
    EXPECT_NE(compact_binding.find("BufferId::MTP_LOGITS_GATHERED"),
              std::string::npos)
        << "Full-vocabulary grouped outputs should reuse a preplanned gathered "
           "sidecar allocation where that policy owns one.";
    EXPECT_NE(compact_forward.find("bindAllPositionLogitsOutputs("),
              std::string::npos)
        << "Live execution and setup-only graph materialization must share one "
           "typed logits binding authority.";
    EXPECT_EQ(compact_forward.find("tensor_factory_->createFP32("),
              std::string::npos)
        << "forwardImpl must not bypass the typed logits binding authority.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GpuMoERebalanceProjectionRequiresPhysicalSourceResidency)
{
    const auto shared_policy_source =
        readFile(repoRoot() / "src/v2/execution/moe/DeviceMoERebalancePolicyShared.h");
    const auto domain_policy = sliceBetween(
        shared_policy_source,
        "LLAMINAR_MOE_REBALANCE_HD bool candidateCanAffectDomainCompute(",
        "} // namespace llaminar2::moe_rebalance_policy");
    const auto compact_domain_policy =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(domain_policy));

    EXPECT_EQ(compact_domain_policy.find("resident_mask|=participantBit"),
              std::string::npos)
        << "Domain-root planning must not promote descriptor ownership into "
           "physical source residency.";
    EXPECT_NE(compact_domain_policy.find(
                  "firstResidentParticipant(resident_mask,config.participant_count,desc.owner_participant,-1)"),
              std::string::npos)
        << "The owner may remain a source preference, but firstResidentParticipant "
           "must still require the bit in the physical resident mask.";

    const std::vector<std::pair<std::string, std::filesystem::path>> kernels = {
        {"CUDA", "src/v2/kernels/cuda/moe/CUDAMoEKernels.cu"},
        {"ROCm", "src/v2/kernels/rocm/moe/ROCmMoEKernels.hip"},
    };

    for (const auto &[backend, relative_path] : kernels)
    {
        const auto source = readFile(repoRoot() / relative_path);
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
        const auto root_projection = sliceBetween(
            source,
            "void project_rebalance_domain_commands_kernel(",
            "void project_prefill_llep_domain_commands_kernel(");
        const auto compact_root_projection =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(root_projection));
        const auto prefill_projection = sliceBetween(
            source,
            "void project_prefill_llep_domain_commands_kernel(",
            "void materialize_prefill_llep_transfer_commands_kernel(");
        const auto compact_prefill_projection =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(prefill_projection));
        const auto materialize_transfers = sliceBetween(
            source,
            "void materialize_prefill_llep_transfer_commands_kernel(",
            "void pack_rebalance_source_descriptors_kernel(");
        const auto compact_materialize =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(materialize_transfers));
        const auto source_entry_ready = sliceBetween(
            source,
            "__device__ __forceinline__ bool rebalance_source_entry_ready(",
            "__device__ __forceinline__ bool rebalance_transfer_slot_ready(");
        const auto compact_source_entry_ready =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(source_entry_ready));
        const auto apply_transaction_gate = sliceBetween(
            source,
            "__device__ __forceinline__ bool rebalance_apply_transaction_blocked(",
            "__device__ __forceinline__ bool rebalance_config_ok(");
        const auto compact_apply_transaction_gate =
            removeAsciiWhitespace(
                stripCommentsAndStringLiterals(apply_transaction_gate));

        EXPECT_EQ(compact.find("runtime_participant_bit(candidate_desc.owner_participant)"),
                  std::string::npos)
            << backend << " dynamic planning must not treat ownership as physical source residency.";
        EXPECT_EQ(compact.find("candidate_resident_mask|="),
                  std::string::npos)
            << backend << " dynamic planning must not inflate candidate residency masks.";
        EXPECT_EQ(compact.find("projected.source_resident_mask|="),
                  std::string::npos)
            << backend << " domain projection must not launder invalid root-plan source masks.";
        EXPECT_EQ(compact.find("shared_post_policy_resident_mask[transfer.expert]|source_bit"),
                  std::string::npos)
            << backend << " LLEP decode planning must not manufacture transfer-source residency.";
        EXPECT_NE(compact.find("shared_physical_source_resident_mask"),
                  std::string::npos)
            << backend << " must keep wave-start physical source residency separate "
               "from optimistic post-policy residency.";
        EXPECT_NE(compact.find("candidate_physical_source_mask"),
                  std::string::npos)
            << backend << " dynamic missing-resident scoring must pick copy sources "
               "from the wave-start physical mask.";
        EXPECT_NE(compact.find("heavy_physical_source_mask"),
                  std::string::npos)
            << backend << " ownership swaps must validate the heavy source against "
               "wave-start physical residency.";
        EXPECT_NE(compact.find("light_physical_source_mask"),
                  std::string::npos)
            << backend << " ownership swaps must validate the light source against "
               "wave-start physical residency.";
        EXPECT_EQ(compact.find("static_cast<int>(destination_choice.source_participant)"),
                  std::string::npos)
            << backend << " must not copy from a source participant chosen from "
               "the optimistic post-policy resident mask.";
        EXPECT_NE(compact.find("source_delta.meets_floor"),
                  std::string::npos)
            << backend << " dynamic candidate scoring must recompute economics for "
               "the physical source participant it will actually copy from.";
        EXPECT_GE(countOccurrences(compact, "source_is_physically_resident"),
                  2u)
            << backend << " dynamic root planning must check the selected copy source "
               "during both candidate selection and final command publication.";
        EXPECT_GE(countOccurrences(compact, "heavy_physical_source_mask"),
                  2u)
            << backend << " dynamic ownership swaps must validate the heavy expert's "
               "physical source residency in both controller paths.";
        EXPECT_GE(countOccurrences(compact, "light_physical_source_mask"),
                  2u)
            << backend << " dynamic ownership swaps must validate the light expert's "
               "physical source residency in both controller paths.";
        EXPECT_EQ(compact.find("source_resident_mask=runtime_participant_bit(static_cast<int>(heavy_source))"),
                  std::string::npos)
            << backend << " ownership-transfer commands must publish the actual "
               "resident mask, not a manufactured source bit.";
        EXPECT_EQ(compact.find("source_resident_mask=runtime_participant_bit(static_cast<int>(light_source))"),
                  std::string::npos)
            << backend << " ownership-transfer commands must publish the actual "
               "resident mask, not a manufactured source bit.";

        EXPECT_NE(compact_root_projection.find("(plan.source_resident_mask&source_participant_bit)!=0u"),
                  std::string::npos)
            << backend << " root-domain projection must reject source participants "
               "that are absent from the resident mask.";
        EXPECT_NE(root_projection.find("Compact root-domain transfer commands after checking physical source residency"),
                  std::string::npos)
            << backend << " needs an inline note for the source-residency projection contract.";
        EXPECT_NE(compact_root_projection.find("local_plan_entries[local_plan_index]=projected_plan;"),
                  std::string::npos)
            << backend << " should publish the validated command plus its "
                          "participant-local destination-slot lease.";
        EXPECT_EQ(compact_root_projection.find("entry=gathered_plan_entries"),
                  std::string::npos)
            << backend << " must not copy root commands verbatim before source-residency validation.";

        EXPECT_NE(compact_prefill_projection.find("(plan.source_resident_mask&source_participant_bit)!=0u"),
                  std::string::npos)
            << backend << " prefill-LLEP domain projection must reject non-resident sources.";
        EXPECT_NE(compact_materialize.find("(resident_mask&transfer_source_bit)!=0u"),
                  std::string::npos)
            << backend << " materialized prefill-LLEP transfers must require the "
               "selected source to be physically resident.";
        EXPECT_NE(compact_source_entry_ready.find("entry.slot_index!=kDeviceMoEInvalidSlot"),
                  std::string::npos)
            << backend << " source descriptors must require a participant-local "
               "slot before any payload bytes can be copied.";
        EXPECT_NE(compact_source_entry_ready.find("entry.descriptor.local_slot>=0"),
                  std::string::npos)
            << backend << " source descriptors must reject resident masks backed "
               "only by non-local descriptor metadata.";
        EXPECT_EQ(compact_materialize.find("resident_mask|=llaminar2::moe_rebalance_policy::participantBit(transfer_source)"),
                  std::string::npos)
            << backend << " materialization must not manufacture source residency.";
        EXPECT_NE(
            compact_apply_transaction_gate.find(
                "status->missing_source_descriptors!=0u"),
                  std::string::npos)
            << backend << " transaction preflight must block all bank mutation "
                          "after a source-side pack failure.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, Qwen35MoEDeviceRoutedDecodeTableGuardsOwnershipShape)
{
    const auto graph_source =
        readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto ffn_body = sliceBetween(
        graph_source,
        "ComputeGraph MoERoutedFFNService::buildFFNGraphForLayer(",
        "// =====================================================================\n"
        "        // Stage 1: Pre-FFN RMSNorm");
    const std::string compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(ffn_body));

    EXPECT_NE(compact.find("has_static_full_local_expert_ownership"),
              std::string::npos)
        << "The one-token device-routed MoE runtime table is a full local "
           "expert ownership contract. LocalTP sharded experts must not receive "
           "that table until a sharded runtime table/reducer is implemented.";
    EXPECT_NE(compact.find("core_.config().moe.owner_participant_count>1"),
              std::string::npos)
        << "Multi-participant expert ownership must use the shared owner-map mask + allreduce "
           "path instead of the single-device full-owner runtime table.";
    EXPECT_NE(compact.find("debugEnv().moe_rebalance.gpu_cache_experts_per_layer>0"),
              std::string::npos)
        << "GPU expert-cache bootstrap masks also break full-owner runtime-table "
           "semantics and must keep decode capture disabled.";
    EXPECT_NE(compact.find("if(use_expert_overlay)returnfalse"),
              std::string::npos)
        << "Graph-native tiered overlays use per-participant expert masks even "
           "when the tier domain says expert_compute=apportioned; they must not "
           "receive the full-owner decode runtime table.";
    EXPECT_NE(compact.find("constboolruntime_table_eligible="),
              std::string::npos)
        << "Runtime-table creation must use one explicit eligibility predicate "
           "before MoERoutingStage and MoEExpertComputeStage are built.";
    EXPECT_NE(compact.find("&&runtime_table_eligible)"),
              std::string::npos)
        << "Runtime-table creation must be gated before MoERoutingStage and "
           "MoEExpertComputeStage are built; failing later in the expert stage "
           "turns E2E requests into parse errors instead of policy counters.";
    EXPECT_NE(compact.find("masked_local_tp_overlay_decode_runtime_table"),
              std::string::npos)
        << "Masked LocalTP overlays may use their own runtime table, but the "
           "masked path must stay separate from the full-owner table contract.";
    const std::string compact_graph =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_source));
    EXPECT_NE(compact_graph.find("initializeMaskedLocalDecodeRuntimeTable("),
              std::string::npos)
        << "Masked LocalTP runtime tables must be initialized through the "
           "mask-aware helper, not the full local decode helper.";
    EXPECT_NE(
        compact_graph.find(
            "(local_decode_layer||grouped_main_verifier_layer||"
            "(mtp_sidecar_context&&total_tokens==1))&&"
            "device.is_gpu()&&!use_expert_overlay"),
        std::string::npos)
        << "Static apportioned MTP sidecars must receive the same mask-aware "
           "device runtime-table contract as main decode.";
    EXPECT_EQ(
        compact_graph.find(
            "allow_eager_gpu_single_row_route_for_partial_expert_owner"),
        std::string::npos)
        << "Partial-owner GPU decode must never retain an eager route escape hatch.";

    const auto routing_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoERoutingStage.cpp");
    const std::string compact_routing =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(routing_source));
    EXPECT_EQ(
        compact_routing.find(
            "allow_eager_gpu_single_row_route_for_partial_expert_owner"),
        std::string::npos)
        << "The routing stage must require a device runtime table for every "
           "single-row GPU topology.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ProductionGpuMoERoutingRejectsHostTopKFallback)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoERoutingStage.cpp");
    const auto executable_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    EXPECT_NE(source.find("GPU single-row MoE routing requires"),
              std::string::npos)
        << "Production GPU decode must fail closed if runtime-table routing is "
           "unavailable, instead of silently materializing top-k rows on host.";
    EXPECT_NE(source.find("#ifdef ENABLE_PIPELINE_SNAPSHOTS"),
              std::string::npos)
        << "Host routing mirrors must remain snapshot-only diagnostics.";
    EXPECT_NE(executable_source.find(
                  "params_.device_id.is_gpu()&&params_.seq_len==1&&!isDeviceRoutedDecodeGraphCapturable()"),
              std::string::npos)
        << "The guard must cover every non-snapshot GPU single-row MoE route.";
}

/**
 * @brief Keep variable-row MoE graph execution owned by one device scalar.
 *
 * Request admission and grouped-verifier preparation already publish stable
 * device geometry. Routing, resident expert assignment, and shared gating must
 * consume that exact address;
 * recreating the value in pinned host memory introduces a second authority and
 * makes the captured launch depend on whichever request happened to run first.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MoEVariableRowStagesConsumeDeviceGeometryWithoutHostMirrors)
{
    const auto root = repoRoot();
    const auto routing_header = readFile(
        root / "src/v2/execution/compute_stages/stages/MoERoutingStage.h");
    const auto routing_source = readFile(
        root / "src/v2/execution/compute_stages/stages/MoERoutingStage.cpp");
    const auto expert_header = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.h");
    const auto expert_source = readFile(
        root / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");
    const auto workspace_source = readFile(
        root / "src/v2/execution/moe/MoEWorkspaceRequirements.h");
    const auto graph_source = readFile(
        root / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto shared_gate_source = sliceBetween(
        expert_source,
        "SharedExpertGateStage::SharedExpertGateStage(",
        "StageBufferRequirements SharedExpertGateStage::getBufferRequirements() const");
    const auto shared_gate_execute = sliceBetween(
        expert_source,
        "bool SharedExpertGateStage::execute(",
        "IMoEKernel *SharedExpertGateStage::ensureMoEKernel() const");
    const auto resident_assignment = sliceBetween(
        expert_source,
        "kernel->assignPrefillRoutesLeastLoadedResident(",
        "if (groups_prepared)");
    const auto combined_gate_input = sliceBetween(
        expert_source,
        "TensorBase *MoEExpertComputeStage::effectiveSafeCompositeSharedGateInput() const",
        "bool MoEExpertComputeStage::executeSafeCombinedSharedVerifierComposite(");

    EXPECT_NE(routing_header.find("active_row_count_device"), std::string::npos);
    EXPECT_NE(expert_header.find("active_row_count_device"), std::string::npos);
    EXPECT_NE(routing_source.find("params_.active_row_count_device"), std::string::npos);
    EXPECT_NE(routing_source.find("routeWithTensorsEffectiveSeqLen"), std::string::npos);
    EXPECT_NE(shared_gate_source.find("params_.active_row_count_device"), std::string::npos);
    EXPECT_NE(shared_gate_source.find("sharedExpertGateFromTensorsEffectiveSeqLen"), std::string::npos);
    EXPECT_NE(shared_gate_source.find("sharedExpertGateAddFromTensorsEffectiveSeqLen"), std::string::npos);
    EXPECT_NE(
        resident_assignment.find("params_.active_row_count_device"),
        std::string::npos)
        << "Resident route assignment must consume the same device geometry "
           "as its routing producer.";
    EXPECT_GE(countOccurrences(graph_source, "active_row_count_device ="), 3u)
        << "The declarative graph must wire one device row-count owner into "
           "routing, resident assignment, and shared gating.";

    for (const auto &[name, source] :
         std::vector<std::pair<std::string, std::string>>{
             {"MoERoutingStage", routing_source},
             {"SharedExpertGateStage", shared_gate_source}})
    {
        EXPECT_EQ(source.find("GpuEffectiveSeqLenState"), std::string::npos) << name;
        EXPECT_EQ(source.find("allocateRowSelectHostParam"), std::string::npos) << name;
        EXPECT_EQ(source.find("uploadRowSelectParam"), std::string::npos) << name;
        EXPECT_EQ(source.find("freeRowSelectHostParam"), std::string::npos) << name;
        EXPECT_EQ(source.find("host_effective_seq_len"), std::string::npos) << name;
        EXPECT_EQ(source.find("PREFILL_EFFECTIVE_SEQ_LEN"), std::string::npos) << name;
    }
    EXPECT_EQ(workspace_source.find("PREFILL_EFFECTIVE_SEQ_LEN"), std::string::npos)
        << "A removed host-mirror protocol must not retain a dead arena allocation.";
    for (const auto &[name, source] :
         std::vector<std::pair<std::string, std::string>>{
             {"SharedExpertGateStage::execute", shared_gate_execute},
             {"MoEExpertComputeStage::effectiveSafeCompositeSharedGateInput",
              combined_gate_input}})
    {
        EXPECT_EQ(source.find("make_shared<FP32Tensor>"), std::string::npos) << name;
        EXPECT_EQ(source.find("to_fp32("), std::string::npos) << name;
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDARingKVCacheGroupedGatherHasNoRawAllocationFallback)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto gather_body = sliceBetween(
        source,
        "int CUDARingKVCache<Precision>::gather_kv_batched(",
        "bool CUDARingKVCache<Precision>::get_kv_batched_device_view(");

    expectNoRawGpuAllocationCalls(gather_body, "CUDARingKVCache::gather_kv_batched");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(gather_body));
    EXPECT_NE(
        compact.find(
            "requireGPUExecutionStream(static_cast<void*>(stream),"),
        std::string::npos)
        << "Grouped gather must throw before a device-default stream can be used.";
    EXPECT_NE(compact.find("d_head_params_"), std::string::npos);
    EXPECT_NE(compact.find("d_count_params_"), std::string::npos)
        << "Grouped gather must consume canonical device ring state.";
    EXPECT_EQ(compact.find("DeviceToHost"), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPURequestBatchedKVViewsRemainDeviceOwned)
{
    const auto root = repoRoot();
    const auto cuda_source = readFile(
        root / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto rocm_source = readFile(
        root / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp");
    const auto rocm_kernels = readFile(
        root / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheKernels.hip");
    const auto cuda_hybrid = readFile(
        root / "src/v2/kernels/cuda/kvcache/CUDAHybridRingKVCache.h");
    const auto rocm_hybrid = readFile(
        root / "src/v2/kernels/rocm/kvcache/ROCmHybridRingKVCache.h");

    const auto cuda_view = sliceBetween(
        cuda_source,
        "bool CUDARingKVCache<Precision>::get_kv_batched_device_view(",
        "bool CUDARingKVCache<Precision>::get_kv_batched_converted_device_view(");
    const auto rocm_view = sliceBetween(
        rocm_source,
        "bool ROCmRingKVCache<Precision>::get_kv_batched_device_view(",
        "bool ROCmRingKVCache<Precision>::get_kv_batched_converted_device_view(");

    expectNoRawGpuAllocationCalls(cuda_view, "CUDA native request-batched KV view");
    expectNoRawGpuAllocationCalls(rocm_view, "ROCm native request-batched KV view");
    for (const auto &view : {cuda_view, rocm_view})
    {
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(view));
        EXPECT_NE(
            compact.find("requireGPUExecutionStream(gpu_stream,"),
            std::string::npos)
            << "Native grouped KV reads must throw before a device-default "
               "stream can be used.";
        EXPECT_NE(compact.find("d_head_params_"), std::string::npos);
        EXPECT_NE(compact.find("d_count_params_"), std::string::npos)
            << "Grouped attention must read graph-ordered cache counts on device.";
        EXPECT_NE(compact.find("ensureConvScratch(required_bytes)"),
                  std::string::npos)
            << "The contiguous grouped view must use planner-owned cache scratch.";
        EXPECT_EQ(compact.find("synchronize"), std::string::npos);
        EXPECT_EQ(compact.find("DeviceToHost"), std::string::npos);
    }

    const auto compact_rocm_kernels =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rocm_kernels));
    EXPECT_NE(compact_rocm_kernels.find(
                  "ring_gather_batched_device_state_kernel"),
              std::string::npos);
    EXPECT_NE(compact_rocm_kernels.find("d_heads[entry]"),
              std::string::npos);
    EXPECT_NE(compact_rocm_kernels.find("d_counts[entry]"),
              std::string::npos);

    for (const auto &hybrid : {cuda_hybrid, rocm_hybrid})
    {
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(hybrid));
        EXPECT_NE(compact.find("get_kv_batched_device_view("),
                  std::string::npos);
        EXPECT_NE(compact.find("layer_map_.toKVIndex(normalizeLayerIndex(layer))"),
                  std::string::npos)
            << "Hybrid model-layer reads must remap to the compressed FA table.";
        EXPECT_NE(compact.find("Base::get_kv_batched_device_view("),
                  std::string::npos);
    }
}

/**
 * @brief Prevent GPU hybrid recurrent-state host mirrors from returning.
 *
 * CUDA and ROCm cache resources may retain logical shape metadata and kernel
 * objects, but only CPU caches allocate the FP32 recurrence/conv vectors. MTP
 * publication must likewise restore kernel-owned banks without a D2H sidecar.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, GPUHybridRecurrentStateHasNoHostMirror)
{
    const auto root = repoRoot();
    const std::vector<std::filesystem::path> hybrid_headers = {
        root / "src/v2/kernels/cuda/kvcache/CUDAHybridRingKVCache.h",
        root / "src/v2/kernels/rocm/kvcache/ROCmHybridRingKVCache.h",
    };
    for (const auto &path : hybrid_headers)
    {
        const auto source = readFile(path);
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
        EXPECT_NE(
            compact.find(
                "state.initializeShape(geometry.local_qkv_dim)"),
            std::string::npos)
            << path;
        EXPECT_EQ(
            compact.find(
                "state.initializeCPUState(geometry.local_qkv_dim)"),
            std::string::npos)
            << path;
        EXPECT_EQ(compact.find("metadata.host_bytes=gdnMemoryBytes()"), std::string::npos)
            << path;
        EXPECT_EQ(compact.find("state.reset();"), std::string::npos)
            << path;
    }

    const std::vector<std::filesystem::path> kernel_headers = {
        root / "src/v2/kernels/cuda/gdn/CUDAShortConvolution.h",
        root / "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNet.h",
        root / "src/v2/kernels/rocm/gdn/ROCmShortConvolution.h",
        root / "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNet.h",
    };
    for (const auto &path : kernel_headers)
    {
        const auto source = readFile(path);
        const auto restore = sliceBetween(
            source,
            "bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream) override",
            "bool restoreVerifierStateCaptureRowFromDeviceIndex(");
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(restore));
        EXPECT_NE(compact.find("(void)dst_state"), std::string::npos) << path;
        EXPECT_EQ(compact.find("memcpy_d2h"), std::string::npos) << path;
        EXPECT_EQ(compact.find("stream_synchronize"), std::string::npos) << path;
    }

    const auto orchestrator = readFile(
        root / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    EXPECT_EQ(orchestrator.find("denseLocalTPHybridStateRequiresHostOnlyPayload"),
              std::string::npos);
    EXPECT_EQ(orchestrator.find("applyDenseLocalTPHostOnlyHybridPayloadLayout"),
              std::string::npos);
    EXPECT_EQ(orchestrator.find("import_host_state_into_device_state"),
              std::string::npos);
    EXPECT_EQ(orchestrator.find("import_device_state_from_host_state"),
              std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDANativeQuantisedWorkspaceCriticalFilesHaveNoRawAllocations)
{
    const std::vector<std::filesystem::path> files = {
        "src/v2/kernels/cuda/gemm/CUDANativeQuantisedPrefillShardImpl.cu.inc",
        "src/v2/kernels/cuda/gemm/CUDANativeQuantisedPrefillDispatch.cu",
        "src/v2/kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh",
    };

    for (const auto &relative : files)
    {
        const auto source = readFile(repoRoot() / relative);
        expectNoRawGpuAllocationCalls(source, relative.string());
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDAMoEExecutionScratchUsesWorkspace)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto route_scratch = sliceBetween(
        source,
        "bool CUDAMoEKernel::ensureStagingCapacity(",
        "bool CUDAMoEKernel::ensureGroupingBufferCapacity(");
    const auto grouped_scratch = sliceBetween(
        source,
        "bool CUDAMoEKernel::ensureGroupingBufferCapacity(",
        "bool CUDAMoEKernel::ensureRuntimeGateUpPointerArrays(");

    expectNoRawGpuAllocationCalls(route_scratch, "CUDAMoEKernel route/staging scratch");
    expectNoRawGpuAllocationCalls(grouped_scratch, "CUDAMoEKernel grouped execution scratch");
    EXPECT_NE(route_scratch.find("bindWorkspaceBuffer"), std::string::npos);
    EXPECT_NE(grouped_scratch.find("bindWorkspaceBuffer"), std::string::npos);
    EXPECT_NE(source.find("requires graph-owned MoE workspace"), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDAMoERuntimePointerArraysUseWorkspace)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto runtime_pointer_arrays = sliceBetween(
        source,
        "bool CUDAMoEKernel::ensureRuntimeGateUpPointerArrays(",
        "bool CUDAMoEKernel::routeCore(");

    expectNoRawGpuAllocationCalls(
        runtime_pointer_arrays,
        "CUDAMoEKernel grouped decode runtime pointer arrays");
    EXPECT_NE(runtime_pointer_arrays.find("CUDA_DECODE_GATEUP_GATE_PTRS"), std::string::npos);
    EXPECT_NE(runtime_pointer_arrays.find("CUDA_DECODE_GATEUP_UP_PTRS"), std::string::npos);
    EXPECT_NE(runtime_pointer_arrays.find("CUDA_DECODE_DOWN_GATE_PTRS"), std::string::npos);
    EXPECT_NE(runtime_pointer_arrays.find("CUDA_DECODE_DOWN_UP_PTRS"), std::string::npos);
    EXPECT_NE(runtime_pointer_arrays.find("runtimePointerWorkspaceSlot("),
              std::string::npos);
    EXPECT_NE(runtime_pointer_arrays.find("isCudaMoEDecodeCaptureActive(stream)"),
              std::string::npos);
    EXPECT_NE(runtime_pointer_arrays.find("was not staged before graph capture"),
              std::string::npos)
        << "Runtime pointer arrays must be uploaded before capture; direct "
           "stream capture must never record H2D copies from stack pointer arrays.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDAMoEWorkspaceRebindPreservesCaptureMetadata)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto header = readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.h");
    const auto bind_workspace = sliceBetween(
        source,
        "void CUDAMoEKernel::bindWorkspace(DeviceWorkspaceManager *workspace)",
        "bool CUDAMoEKernel::bindWorkspaceBuffer(");

    EXPECT_NE(header.find("uint64_t bound_workspace_id_"), std::string::npos)
        << "The CUDA MoE singleton must remember durable workspace identity, "
           "not just the manager host pointer.";
    EXPECT_NE(bind_workspace.find("workspace->id()"), std::string::npos)
        << "Same-pointer workspace reuse can be an ABA reallocation. "
           "Use DeviceWorkspaceManager::id() to distinguish real same-manager "
           "rebinds from new managers at the same host address.";
    EXPECT_NE(bind_workspace.find("workspace_ == workspace"), std::string::npos)
        << "Same-workspace rebinds happen as sibling MoE stages touch the singleton kernel. "
           "They must not clear runtime pointer arrays populated by launch preparation.";
    EXPECT_NE(bind_workspace.find("bound_workspace_id_ == next_workspace_id"), std::string::npos)
        << "The same-workspace no-op must also compare the manager's durable id.";
    EXPECT_NE(bind_workspace.find("bound_workspace_id_ = next_workspace_id"), std::string::npos)
        << "CUDA MoE workspace binding must record the durable manager id.";
    EXPECT_LT(bind_workspace.find("workspace_ == workspace"),
              bind_workspace.find("clearWorkspaceScratchBindings()"))
        << "The idempotent rebind guard must run before clearing graph-capture metadata.";
    EXPECT_LT(bind_workspace.find("bound_workspace_id_ = next_workspace_id"),
              bind_workspace.find("clearWorkspaceScratchBindings()"))
        << "The durable id must be updated before clearing stale scratch bindings.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEGraphMetadataUsesExplicitWorkspaceOwnership)
{
    const auto root = repoRoot();
    const auto workspace_header = readFile(
        root / "src/v2/execution/local_execution/device/DeviceWorkspaceManager.h");
    const auto cuda_source = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto cuda_header = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.h");
    const auto rocm_source = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");
    const auto rocm_header = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.h");

    EXPECT_NE(
        workspace_header.find("acquirePersistentSlot("),
        std::string::npos)
        << "The device-wide workspace must arbitrate graph-lifetime metadata "
           "ownership instead of letting each kernel independently choose slot zero";
    EXPECT_NE(
        workspace_header.find("getPersistentSlotBuffer("),
        std::string::npos)
        << "Persistent payload addresses must use the workspace table's fixed "
           "stride instead of a request-specific payload stride";
    EXPECT_NE(
        workspace_header.find("getOrCreatePersistentPublication("),
        std::string::npos)
        << "Immutable weights shared by separately captured graph-local kernels "
           "need identity-keyed workspace ownership";

    for (const auto &[backend, source, header] :
         std::array<std::tuple<const char *, const std::string *, const std::string *>, 2>{
             std::tuple{"CUDA", &cuda_source, &cuda_header},
             std::tuple{"ROCm", &rocm_source, &rocm_header}})
    {
        SCOPED_TRACE(backend);
        EXPECT_NE(source->find("acquirePersistentSlot("), std::string::npos)
            << backend << " mutable fixed-topology masks must obtain exclusive "
                          "workspace slots from the shared manager";
        EXPECT_NE(
            source->find("GroupedExpertMaskLeaseDomain"),
            std::string::npos)
            << backend << " fixed-topology masks are immutable captured inputs "
                          "and need the same ownership discipline as descriptors";
        EXPECT_NE(
            source->find("RouterQ8GatePublicationDomain"),
            std::string::npos)
            << backend << " router weight conversions need a shared immutable "
                          "publication domain, not exclusive per-kernel leases";
        EXPECT_NE(
            source->find("getPersistentSlotBuffer("),
            std::string::npos)
            << backend << " router cache slots must use domain-wide fixed-stride addressing";
        EXPECT_EQ(header->find("source_tensor"), std::string::npos)
            << backend << " persistent router identity must not depend on ephemeral tensor wrappers";
        EXPECT_EQ(header->find("source_host_ptr"), std::string::npos)
            << backend << " device router identity must not adopt a host mirror pointer";
        EXPECT_NE(
            header->find(
                "std::shared_ptr<GroupedDescriptorWorkspacePublication>"),
            std::string::npos)
            << backend << " descriptor tables must retain their exact shared "
                          "publication for the entire graph lifetime";
        EXPECT_EQ(
            source->find("next_grouped_down_desc_workspace_slot_"),
            std::string::npos);
        EXPECT_EQ(
            source->find("next_grouped_gateup_desc_workspace_slot_"),
            std::string::npos);
        EXPECT_EQ(
            header->find("next_grouped_down_desc_workspace_slot_"),
            std::string::npos);
        EXPECT_EQ(
            header->find("next_grouped_gateup_desc_workspace_slot_"),
            std::string::npos);
        EXPECT_EQ(
            source->find("next_router_q8_gate_workspace_slot_"),
            std::string::npos);
        EXPECT_EQ(
            header->find("next_router_q8_gate_workspace_slot_"),
            std::string::npos);

        const auto router_publication = sliceBetween(
            *source,
            backend == std::string("CUDA")
                ? "const CUDAMoEKernel::RouterQ8GateCacheEntry *CUDAMoEKernel::getOrCreateQ8RouterGateCache("
                : "const ROCmMoEKernel::RouterQ8GateCacheEntry *ROCmMoEKernel::getOrCreateQ8RouterGateCache(",
            backend == std::string("CUDA")
                ? "bool CUDAMoEKernel::tryRouteDecodeLogitsQ8("
                : "bool ROCmMoEKernel::routeCore(");
        const auto executable_router_publication =
            stripCommentsAndStringLiterals(router_publication);
        EXPECT_NE(
            executable_router_publication.find(
                "getOrCreatePersistentPublication("),
            std::string::npos)
            << backend << " graph-local router kernels must converge on one "
                          "workspace-owned immutable conversion";
        EXPECT_EQ(
            executable_router_publication.find("acquirePersistentSlot("),
            std::string::npos)
            << backend << " immutable router weights must not consume one "
                          "exclusive slot per graph-local kernel";
        EXPECT_NE(
            executable_router_publication.find(
                backend == std::string("CUDA")
                    ? "cudaStreamWaitEvent("
                    : "hipStreamWaitEvent("),
            std::string::npos)
            << backend << " first adoption must use an explicit device event edge";
        EXPECT_EQ(
            executable_router_publication.find("synchronize"),
            std::string::npos)
            << backend << " immutable publication must never introduce a host "
                          "or full-device synchronization";
        EXPECT_NE(
            executable_router_publication.find("std::terminate();"),
            std::string::npos)
            << backend << " event-record failure occurs after device submission "
                          "and must be process-fatal";

        const auto down_publication = sliceBetween(
            *source,
            backend == std::string("CUDA")
                ? "bool CUDAMoEKernel::publishGroupedDownDescriptorTable("
                : "bool ROCmMoEKernel::publishGroupedDownDescriptorTable(",
            backend == std::string("CUDA")
                ? "bool CUDAMoEKernel::publishGroupedGateUpDescriptorTable("
                : "bool ROCmMoEKernel::publishGroupedGateUpDescriptorTable(");
        const auto gateup_publication = sliceBetween(
            *source,
            backend == std::string("CUDA")
                ? "bool CUDAMoEKernel::publishGroupedGateUpDescriptorTable("
                : "bool ROCmMoEKernel::publishGroupedGateUpDescriptorTable(",
            backend == std::string("CUDA")
                ? "bool CUDAMoEKernel::rebindGroupedDescriptorTablesToWorkspace("
                : "bool ROCmMoEKernel::rebindGroupedDescriptorTablesToWorkspace(");
        for (const auto *publication :
             {&down_publication, &gateup_publication})
        {
            const auto executable =
                stripCommentsAndStringLiterals(*publication);
            EXPECT_NE(
                executable.find("getOrCreatePersistentPublication("),
                std::string::npos)
                << backend << " graph variants must converge on one exact "
                              "prepared-weight descriptor publication";
            EXPECT_EQ(
                executable.find("acquirePersistentSlot("),
                std::string::npos)
                << backend << " descriptor ownership must not scale with "
                              "prefill buckets or MTP depths";
            EXPECT_NE(
                executable.find(
                    backend == std::string("CUDA")
                        ? "cudaStreamWaitEvent("
                        : "hipStreamWaitEvent("),
                std::string::npos)
                << backend << " descriptor adoption requires a device event edge";
            EXPECT_EQ(
                executable.find("synchronize"),
                std::string::npos);
            EXPECT_NE(
                executable.find("std::terminate();"),
                std::string::npos)
                << backend << " a submitted descriptor write without a "
                              "publishable event must be process-fatal";
        }
    }
    EXPECT_EQ(
        rocm_source.find("next_router_fp16_gate_workspace_slot_"),
        std::string::npos);
    EXPECT_EQ(
        rocm_header.find("next_router_fp16_gate_workspace_slot_"),
        std::string::npos);

    // FP16 router storage is now a model-prepared weight, not a second
    // backend conversion cache. Keep the ownership check at its real authority
    // and forbid restoring the retired graph-local half-cache machinery.
    for (const auto *file : {&rocm_source, &rocm_header, &cuda_source, &cuda_header})
        for (const char *retired : {"getOrCreateFP16RouterGateCache(", "RouterFP16GateCacheEntry",
                                   "router_fp16_gate_cache_", "RouterFP16GatePublicationDomain"})
            EXPECT_EQ(file->find(retired), std::string::npos)
                << "Half router weights must retain model ownership; retired symbol=" << retired;

    const auto weight_manager = readFile(root / "src/v2/loaders/WeightManager.cpp");
    const auto prepared_floating = stripCommentsAndStringLiterals(sliceBetween(
        weight_manager,
        "std::shared_ptr<TensorBase> WeightManager::createModelPreparedFloatingOverride(",
        "const char *WeightManager::weightPrepStateName("));
    EXPECT_NE(prepared_floating.find("PreparedWeightRepresentationContract::resolve("), std::string::npos);
    EXPECT_NE(prepared_floating.find("ModelPreparedWeightRepresentation::FP16"), std::string::npos);
    EXPECT_NE(prepared_floating.find("materializePreparedHalfWeights(*source)"), std::string::npos);
    EXPECT_NE(prepared_floating.find("std::lock_guard<std::mutex> lock(cache_mutex_)"), std::string::npos)
        << "Source release and prepared-cache publication must share the model-owned lock";
    for (const char *identity : {".canonical_name = name", ".role = role", ".target_device = target_device",
                                 ".slice = logical_slice", ".representation = representation"})
        EXPECT_NE(prepared_floating.find(identity), std::string::npos)
            << "Model-prepared half identity must include " << identity;
    expectNeedleBefore(prepared_floating, "registerDerivedMetadata(",
        "model_prepared_floating_overrides_.emplace(",
        "Publish the exact prepared ownership/slice identity before making the half weight adoptable");
    EXPECT_EQ(prepared_floating.find("acquirePersistentSlot("), std::string::npos)
        << "Model-prepared weights must not reserve one backend slot per captured graph";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoERuntimePointerArraysUseLeasedDescriptorIdentity)
{
    const auto root = repoRoot();
    const auto cuda_source = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto cuda_header = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.h");
    const auto rocm_source = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");
    const auto rocm_header = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.h");

    for (const auto &[backend, source, header, slot_helper, execution_begin, execution_end] :
         std::array<
             std::tuple<const char *,
                        const std::string *,
                        const std::string *,
                        const char *,
                        const char *,
                        const char *>,
             2>{
             std::tuple{
                 "CUDA",
                 &cuda_source,
                 &cuda_header,
                 "bool CUDAMoEKernel::runtimePointerWorkspaceSlot(",
                 "bool CUDAMoEKernel::groupedExpertGateUpDecodeFromTable(",
                 "} // namespace llaminar2"},
             std::tuple{
                 "ROCm",
                 &rocm_source,
                 &rocm_header,
                 "bool ROCmMoEKernel::runtimePointerWorkspaceSlot(",
                 "bool ROCmMoEKernel::groupedExpertGateUpDecodeFromTable(",
                 "bool ROCmMoEKernel::groupedExpertDownDecode("}})
    {
        SCOPED_TRACE(backend);
        const auto helper_body = sliceBetween(
            *source,
            slot_helper,
            backend == std::string("CUDA")
                ? "bool CUDAMoEKernel::ensureRuntimeGateUpPointerArrays("
                : "bool ROCmMoEKernel::stageRuntimeGateUpPointerArrays(");
        const auto execution_region = sliceBetween(
            *source,
            execution_begin,
            execution_end);
        const auto executable_helper =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(helper_body));

        EXPECT_NE(
            header->find("std::size_t persistent_descriptor_slot"),
            std::string::npos)
            << backend << " pointer-array helpers must require a globally "
                          "leased descriptor slot, not a kernel-local table id";
        EXPECT_NE(
            executable_helper.find("persistent_descriptor_slot"),
            std::string::npos);
        EXPECT_EQ(executable_helper.find("table_id"), std::string::npos)
            << backend << " pointer-array address selection must not regress "
                          "to caller-local descriptor-table numbering";
        EXPECT_NE(
            execution_region.find(".workspace_slot"),
            std::string::npos)
            << backend << " grouped execution must derive pointer-array "
                          "addresses from the descriptor's retained lease";
        EXPECT_EQ(
            execution_region.find("acquirePersistentSlot("),
            std::string::npos)
            << backend << " graph execution/replay must never touch the host "
                          "lease registry or its mutex";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoEPersistentMetadataOwnershipClosesBeforeCapture)
{
    const auto root = repoRoot();
    const auto cuda_source = readFile(
        root / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto rocm_source = readFile(
        root / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");

    const auto cuda_rebind = sliceBetween(
        cuda_source,
        "bool CUDAMoEKernel::rebindGroupedDescriptorTablesToWorkspace(",
        "void CUDAMoEKernel::resetDynamicState(");
    expectNeedleBefore(
        cuda_rebind,
        "rejectCudaPersistentMetadataMutationDuringCapture(",
        "publishGroupedDownDescriptorTable(",
        "CUDA must reject capture before changing descriptor ownership.");

    const auto cuda_down_upload = sliceBetween(
        cuda_source,
        "int CUDAMoEKernel::uploadGroupedExpertDownDescriptorTable(",
        "int CUDAMoEKernel::uploadGroupedExpertGateUpDescriptorTables(");
    expectNeedleBefore(
        cuda_down_upload,
        "rejectCudaPersistentMetadataMutationDuringCapture(",
        "publishGroupedDownDescriptorTable(",
        "CUDA down descriptors must be published before capture.");

    const auto cuda_gateup_upload = sliceBetween(
        cuda_source,
        "int CUDAMoEKernel::uploadGroupedExpertGateUpDescriptorTables(",
        "bool CUDAMoEKernel::updateGroupedExpertDownDescriptorTable(");
    expectNeedleBefore(
        cuda_gateup_upload,
        "rejectCudaPersistentMetadataMutationDuringCapture(",
        "publishGroupedGateUpDescriptorTable(",
        "CUDA gate/up descriptors must be published before capture.");

    const auto rocm_rebind = sliceBetween(
        rocm_source,
        "bool ROCmMoEKernel::rebindGroupedDescriptorTablesToWorkspace(",
        "void ROCmMoEKernel::resetDynamicState(");
    expectNeedleBefore(
        rocm_rebind,
        "rejectDecodeStagingDuringCapture(",
        "publishGroupedDownDescriptorTable(",
        "ROCm must reject capture before changing descriptor ownership.");

    const auto rocm_down_upload = sliceBetween(
        rocm_source,
        "int ROCmMoEKernel::uploadGroupedExpertDownDescriptorTable(",
        "int ROCmMoEKernel::uploadGroupedExpertGateUpDescriptorTables(");
    expectNeedleBefore(
        rocm_down_upload,
        "rejectDecodeStagingDuringCapture(",
        "publishGroupedDownDescriptorTable(",
        "ROCm down descriptors must be published before capture.");

    const auto rocm_gateup_upload = sliceBetween(
        rocm_source,
        "int ROCmMoEKernel::uploadGroupedExpertGateUpDescriptorTables(",
        "bool ROCmMoEKernel::updateGroupedExpertDownDescriptorTable(");
    expectNeedleBefore(
        rocm_gateup_upload,
        "rejectDecodeStagingDuringCapture(",
        "publishGroupedGateUpDescriptorTable(",
        "ROCm gate/up descriptors must be published before capture.");
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDAMoERouteLogitsScratchReuseRequiresWorkspaceBinding)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const auto header = readFile(repoRoot() / "src/v2/kernels/cuda/moe/CUDAMoEKernel.h");
    const auto route_capacity = sliceBetween(
        source,
        "bool CUDAMoEKernel::ensureRouteBufferCapacity(",
        "bool CUDAMoEKernel::ensureGroupingBufferCapacity(");
    const auto executable_route_capacity =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(route_capacity));

    EXPECT_NE(executable_route_capacity.find("if(route_logits_workspace_bound_&&"),
              std::string::npos)
        << "CUDA MoE routing scratch is owned by the graph workspace. Capacity "
           "alone must not make a cached route buffer reusable across singleton "
           "kernel rebinds.";
    EXPECT_NE(executable_route_capacity.find("d_route_logits_&&"),
              std::string::npos)
        << "Route-logits reuse must also require its non-null workspace pointer.";
    EXPECT_LT(executable_route_capacity.find("if(route_logits_workspace_bound_&&"),
              executable_route_capacity.find("bindWorkspaceBuffer(&route_logits"))
        << "The binding-aware reuse guard must be checked before rebinding route scratch.";

    const auto bind_workspace_buffer = sliceBetween(
        source,
        "bool CUDAMoEKernel::bindWorkspaceBuffer(",
        "void CUDAMoEKernel::clearWorkspaceScratchBindings()");
    EXPECT_NE(bind_workspace_buffer.find("workspace_->device() != expected"), std::string::npos)
        << "CUDA MoE scratch binding must reject workspaces for any other device.";
    EXPECT_NE(bind_workspace_buffer.find("requireCudaDevicePointer(buffer"), std::string::npos)
        << "Workspace scratch must be validated as a CUDA device pointer at bind time.";

    const auto grouping_capacity = sliceBetween(
        source,
        "bool CUDAMoEKernel::ensureGroupingBufferCapacity(",
        "bool CUDAMoEKernel::ensureGroupedPrefillScratchCapacity(");
    const auto executable_grouping_capacity =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(grouping_capacity));
    EXPECT_NE(header.find("bool group_buffers_workspace_bound_ = false"),
              std::string::npos)
        << "Grouped scratch needs an explicit current-workspace ownership proof.";
    EXPECT_NE(executable_grouping_capacity.find("if(group_buffers_workspace_bound_&&"),
              std::string::npos)
        << "Grouped scratch capacity alone must not authorize singleton-kernel reuse.";
    EXPECT_NE(
        executable_grouping_capacity.find(
            "d_group_token_indices_&&d_group_original_to_grouped_&&d_group_original_expert_ids_&&d_group_weights_&&d_group_offsets_&&d_group_counts_&&d_group_active_expert_ids_"),
        std::string::npos)
        << "Every grouped pointer touched by planning or the 0xff initialization must belong to the current workspace.";
    EXPECT_LT(executable_grouping_capacity.find("if(group_buffers_workspace_bound_&&"),
              executable_grouping_capacity.find("bindWorkspaceBuffer(&group_token_indices"))
        << "The binding-aware grouped reuse guard must precede workspace rebinding.";

    const auto clear_bindings = sliceBetween(
        source,
        "void CUDAMoEKernel::clearWorkspaceScratchBindings()",
        "bool CUDAMoEKernel::ensureStagingCapacity(");
    EXPECT_NE(clear_bindings.find("group_buffers_workspace_bound_ = false"),
              std::string::npos)
        << "Workspace replacement must revoke grouped scratch ownership.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ROCmMoEExecutionScratchUsesWorkspace)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");
    const auto route_scratch = sliceBetween(
        source,
        "bool ROCmMoEKernel::ensureSharedGateScratchCapacity(",
        "const ROCmMoEKernel::RouterQ8GateCacheEntry *ROCmMoEKernel::getOrCreateQ8RouterGateCache(");
    const auto device_grouping_scratch = sliceBetween(
        source,
        "bool ROCmMoEKernel::groupTokensByExpertDevice(",
        "    // =========================================================================\n    // Tensor-aware API overrides");
    const auto decode_scratch = sliceBetween(
        source,
        "bool ROCmMoEKernel::ensureStagingCapacity(",
        "bool ROCmMoEKernel::ensureGroupedDecodeCapacity(");
    const auto async_grouping_scratch = sliceBetween(
        source,
        "bool ROCmMoEKernel::prepareExpertGroupsAsync(",
        "bool ROCmMoEKernel::executeGroupedPrefillProjection(");

    expectNoRawGpuAllocationCalls(route_scratch, "ROCmMoEKernel route scratch");
    expectNoRawGpuAllocationCalls(device_grouping_scratch, "ROCmMoEKernel device grouping scratch");
    expectNoRawGpuAllocationCalls(decode_scratch, "ROCmMoEKernel decode scratch");
    expectNoRawGpuAllocationCalls(async_grouping_scratch, "ROCmMoEKernel asynchronous grouping/prefill scratch");

    EXPECT_NE(route_scratch.find("bindWorkspaceBuffer"), std::string::npos);
    EXPECT_NE(device_grouping_scratch.find("bindWorkspaceBuffer"), std::string::npos);
    EXPECT_NE(decode_scratch.find("bindWorkspaceBuffer"), std::string::npos);
    EXPECT_NE(async_grouping_scratch.find("bindWorkspaceBuffer"), std::string::npos);
    EXPECT_NE(source.find("requires graph-owned MoE workspace"), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, ROCmMoEDecodeRouteSelectStaysDeviceResident)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");
    const auto decode_route_select = sliceBetween(
        source,
        "bool ROCmMoEKernel::decodeRouteSelect(",
        "void ROCmMoEKernel::zeroBuffer(");
    const auto executable_decode_route_select =
        stripCommentsAndStringLiterals(decode_route_select);

    EXPECT_EQ(executable_decode_route_select.find("hipMemcpyDeviceToHost"), std::string::npos)
        << "ROCm MoE decode routing is replayed inside MTP graphs. Runtime-table "
           "validation must happen before capture; the hot decode route path must "
           "not synchronize by copying metadata back to the host.";
    EXPECT_EQ(executable_decode_route_select.find("hipStreamSynchronize"), std::string::npos)
        << "ROCm MoE decode routing must remain graph-capturable and device-resident.";
    EXPECT_NE(decode_route_select.find("must stay entirely"), std::string::npos)
        << "Keep an inline note explaining why host validation is intentionally absent.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ROCmVerifierDispatchPolicyIsWorkerLocalAndExplicit)
{
    const auto root = repoRoot();
    const auto launcher_source =
        readFile(root / "src/v2/kernels/rocm/gemm/ROCmGemvKernel_native_quantised.hip");
    const auto kernel_source =
        readFile(root / "src/v2/kernels/rocm/gemm/ROCmQuantisedGemmKernel.cpp");

    EXPECT_NE(
        launcher_source.find(
            "static thread_local int g_native_quantised_decode_equivalent_m1_config"),
        std::string::npos)
        << "ROCm LocalTP runs one verifier worker per GPU in one process. "
           "Decode-equivalent dispatch mode must therefore be worker-local.";
    EXPECT_EQ(
        launcher_source.find(
            "static std::atomic<int> g_native_quantised_decode_equivalent_m1_config"),
        std::string::npos)
        << "A process-global verifier mode lets one LocalTP worker clear a "
           "sibling worker's serial-M1 dispatch contract.";

    const auto grouped_policy = sliceBetween(
        kernel_source,
        "if (g_rocm_native_quantised_decode_equivalent_scope)",
        "if (PerfStatsCollector::isDomainEnabled(\"kernel\") &&\n"
        "                !batched_bypass_reason.empty())");
    EXPECT_FALSE(grouped_policy.empty());
    EXPECT_EQ(
        grouped_policy.find("projections.size() > 1"),
        std::string::npos)
        << "Single-projection grouped verifier stages such as LM_HEAD need the "
           "same explicit serial-M1 policy as fused projection groups.";
    EXPECT_NE(
        grouped_policy.find("rocmGemv_native_quantised_query_serial_m1_config"),
        std::string::npos);
    EXPECT_NE(grouped_policy.find("policy.kb"), std::string::npos);
    EXPECT_NE(grouped_policy.find("policy.target_waves"), std::string::npos)
        << "The resolved serial reduction geometry must be passed into the HIP "
           "launcher, not inferred from mutable process state.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPVerifierGraphWaitsOnSidecarStreamWithoutHostFlush)
{
    const auto source = readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header = readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto runner_source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto preparation_stage_source = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/MTPVerifierPreparationStage.cpp");
    const auto sidecar_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::executeMTPDepth0Batched(",
        "bool DeviceGraphOrchestrator::populateCPUMTPShiftedCacheFromPrefill(");
    const auto flush_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::flushPendingMTPWork()",
        "const char *DeviceGraphOrchestrator::pendingLogitsStreamRoleName(");
    const auto decode_body = sliceBetween(
        runner_source,
        "GenerationResult OrchestrationRunner::decodeStepMTP()",
        "bool OrchestrationRunner::freezeMoEExpertOverlayPlanForLoadedModel()");
    const auto wait_helper = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::waitForPendingLogitsStream(",
        "void *DeviceGraphOrchestrator::peekPendingLogitsStream(");
    const auto verifier_metadata = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(");
    const auto executable_wait_helper = stripCommentsAndStringLiterals(wait_helper);
    const auto compact_wait_helper =
        removeAsciiWhitespace(executable_wait_helper);
    const auto executable_verifier_metadata =
        stripCommentsAndStringLiterals(verifier_metadata);
    const auto compact_verifier_metadata =
        removeAsciiWhitespace(executable_verifier_metadata);
    const auto preparation_stage_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            preparation_stage_source,
            "bool MTPVerifierPreparationStage::execute(IDeviceContext *ctx)",
            "size_t MTPVerifierPreparationStage::estimatedFlops() const")));
    const auto executable_sidecar =
        stripCommentsAndStringLiterals(sidecar_body);
    const auto executable_flush =
        stripCommentsAndStringLiterals(flush_body);
    const auto compact_decode =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(decode_body));

    EXPECT_NE(header.find("waitForPendingLogitsStream("), std::string::npos)
        << "The sidecar-to-verifier ordering edge should stay behind a named helper.";
    EXPECT_NE(compact_wait_helper.find(
                  "insertStreamDependency(consumer_stream,producer_stream)"),
              std::string::npos)
        << "Verifier ordering must be a GPU-side event dependency, not a host sync.";
    EXPECT_EQ(executable_wait_helper.find("synchronizeStream"), std::string::npos)
        << "The pending-logits stream wait helper must not block the CPU.";
    EXPECT_EQ(executable_sidecar.find("synchronizeStream"), std::string::npos)
        << "A GPU sidecar must publish a logits/KV event even on first use.";
    EXPECT_EQ(executable_flush.find("synchronizeStream"), std::string::npos);
    EXPECT_EQ(executable_flush.find(".synchronize("), std::string::npos)
        << "The obsolete flush hook must never drain a GPU stream.";
    const auto compact_flush =
        removeAsciiWhitespace(executable_flush);
    EXPECT_NE(compact_flush.find("if(state_.device_id.is_gpu()){LOG_ERROR("),
              std::string::npos)
        << "Calling the old flush contract on GPU must report the invalid "
           "ordering contract.";
    EXPECT_NE(compact_flush.find("LOG_ERROR();returnfalse;"),
              std::string::npos)
        << "Calling the old flush contract on GPU must fail closed.";
    EXPECT_NE(compact_decode.find(
                  "if(runner_->primaryDeviceId().is_gpu()&&!runner_->supportsMTPSidecarLogitsStreamHandoff())"),
              std::string::npos)
        << "GPU MTP must require the event-owned sidecar contract up front.";
    EXPECT_NE(decode_body.find(
                  "\"sidecar_iteration_host_flushes_avoided\""),
              std::string::npos);
    EXPECT_EQ(decode_body.find(
                  "LLAMINAR_MTP_FORCE_SIDECAR_FLUSH_BEFORE_VERIFIER"),
              std::string::npos)
        << "Diagnostics may not revive a production GPU stream drain.";
    EXPECT_NE(executable_verifier_metadata.find("PendingLogitsStreamRole::MTPSidecar"),
              std::string::npos)
        << "All-position verifier metadata preparation must consume any pending sidecar stream.";
    EXPECT_NE(executable_verifier_metadata.find("waitForPendingShiftedMTPKVReady"),
              std::string::npos)
        << "All-position verifier metadata preparation must consume deferred KV-only sidecar appends.";
    EXPECT_NE(compact_verifier_metadata.find("deviceSequenceCachedTokenCountPtr"),
              std::string::npos)
        << "All-position verifier metadata preparation must snapshot the "
           "device-owned pre-verifier cache length.";
    EXPECT_NE(preparation_stage_execute.find(
                  "deviceCopyAsync(params_.base_cached_tokens_snapshot_device,"),
              std::string::npos)
        << "The pre-verifier base cache count must be staged device-to-device, "
           "inside the typed captured preparation graph.";
    EXPECT_NE(compact_verifier_metadata.find("mtp_publication_base_cache_snapshot_ready_=true"),
              std::string::npos)
        << "Publication should only trust BASE_CACHED_TOKENS after the verifier "
           "prep step marks the device snapshot ready.";
    EXPECT_EQ(compact_verifier_metadata.find("hostToDeviceOnStream(ptrs.base_cached_tokens"),
              std::string::npos)
        << "Verifier metadata preparation must not upload host base cache counts.";
    EXPECT_EQ(compact_verifier_metadata.find(
                  "deviceCopyAsync(ptrs.base_cached_tokens"),
              std::string::npos)
        << "The orchestrator must not launch a loose base-snapshot operation.";
    EXPECT_NE(preparation_stage_execute.find(
                  "captureDeviceSequenceStateCheckpoint("),
              std::string::npos);
    EXPECT_NE(preparation_stage_execute.find(
                  "enqueuePrepareMTPVerifierGeometry("),
              std::string::npos);
    EXPECT_NE(compact_verifier_metadata.find(
                  "materializeMTPVerifierPreparationGraph("),
              std::string::npos);
    EXPECT_NE(compact_verifier_metadata.find(
                  "executeMTPVerifierPreparationCaptured("),
              std::string::npos);
    expectNeedleBefore(
        executable_verifier_metadata,
        "waitForPendingShiftedMTPKVReady",
        "uploadMTPSpecDecodeVerifierInputPlan",
        "Verifier graph metadata staging must be ordered after shifted MTP KV catch-up.");
    expectNeedleBefore(
        compact_verifier_metadata,
        "uploadMTPSpecDecodeVerifierInputPlan",
        "materializeMTPVerifierPreparationGraph",
        "The captured prelude should bind the verifier metadata workspace only "
        "after the row plan has established its resident identity.");
    EXPECT_NE(verifier_metadata.find("all_position_verifier_graph"),
              std::string::npos)
        << "The perf/debug label should make sidecar-to-verifier waits visible.";
    EXPECT_NE(verifier_metadata.find("all_position_verifier_shifted_mtp_kv"),
              std::string::npos)
        << "The perf/debug label should make shifted-KV-to-verifier waits visible.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, GDNDeinterleaveScratchUsesBoundWorkspace)
{
    const auto cuda_source = readFile(repoRoot() / "src/v2/kernels/cuda/gdn/CUDAGatedDeltaNet.h");
    const auto cuda_deinterleave = sliceBetween(
        cuda_source,
        "bool deinterleave_qkv_device(",
        "        // =====================================================================\n        // IWorkspaceConsumer Interface");
    expectNoRawGpuAllocationCalls(cuda_deinterleave, "CUDAGatedDeltaNet deinterleave scratch");
    EXPECT_NE(cuda_deinterleave.find("requires bound graph workspace"), std::string::npos);

    const auto rocm_source = readFile(repoRoot() / "src/v2/kernels/rocm/gdn/ROCmGatedDeltaNet.h");
    const auto rocm_deinterleave = sliceBetween(
        rocm_source,
        "bool deinterleave_qkv_device(",
        "    private:");
    expectNoRawGpuAllocationCalls(rocm_deinterleave, "ROCmGatedDeltaNet deinterleave scratch");
    EXPECT_NE(rocm_deinterleave.find("requires bound graph workspace"), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUFlashAttentionDecodeStateIsWorkspaceAndDeviceOwned)
{
    const auto kernel_header =
        readFile(repoRoot() / "src/v2/kernels/cuda/attention/CUDAFlashAttentionKernelT.h");
    const auto kernel_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/attention/CUDAFlashAttentionKernelT.cpp");
    const auto allocation_body = sliceBetween(
        kernel_source,
        "bool CUDAFlashAttentionKernelT<ActivationPrecision::FP32>::allocateWorkspace(",
        "void CUDAFlashAttentionKernelT<ActivationPrecision::FP32>::freeWorkspace()");

    expectNoRawGpuAllocationCalls(allocation_body, "CUDAFlashAttention split-K partial workspace");
    EXPECT_NE(allocation_body.find("Flash decode requires bound graph workspace"), std::string::npos);
    EXPECT_NE(allocation_body.find("getBuffer(AttentionWorkspaceBuffers::PARTIAL_OUTPUT)"), std::string::npos);
    EXPECT_NE(allocation_body.find("getBufferSize(AttentionWorkspaceBuffers::PARTIAL_OUTPUT)"), std::string::npos);

    const auto attention_wrapper_source = kernel_header + kernel_source;
    EXPECT_EQ(attention_wrapper_source.find("cudaMallocHost("), std::string::npos)
        << "CUDA attention params must not allocate pinned host staging.";
    EXPECT_EQ(attention_wrapper_source.find("cudaFreeHost("), std::string::npos)
        << "CUDA attention params must not own pinned host allocations.";
    EXPECT_EQ(attention_wrapper_source.find("cudaMemcpyHostToDevice"), std::string::npos)
        << "CUDA attention parameter publication must be a device kernel, not H2D.";
    EXPECT_EQ(kernel_header.find("std::array<attention::AttentionDeviceParams"),
              std::string::npos)
        << "CUDA attention must not retain a host parameter mirror.";
    EXPECT_NE(kernel_source.find("writeDynamicAttnParams("), std::string::npos)
        << "Explicit CUDA geometry must enter DEVICE_PARAMS through the device writer.";
    EXPECT_NE(kernel_source.find("getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS)"), std::string::npos)
        << "The CUDA graph-visible attention params must remain workspace-backed.";

    const auto cuda_kernel_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/attention/CUDAFlashAttentionShardImpl.cu.inc");
    expectNoRawGpuAllocationCalls(cuda_kernel_source, "CUDAFlashAttention kernel wrappers");
    EXPECT_NE(cuda_kernel_source.find("cuda_write_attention_params_from_geometry_kernel"),
              std::string::npos)
        << "CUDA explicit geometry must be graph-capturably device-written.";
    EXPECT_EQ(cuda_kernel_source.find("cudaFlashAttn_allocWorkspace"), std::string::npos);
    EXPECT_EQ(cuda_kernel_source.find("cudaFlashAttn_freeWorkspace"), std::string::npos);
    EXPECT_EQ(cuda_kernel_source.find("cudaFlashAttn_prefill_cublas_fp16kv"), std::string::npos);

    const auto rocm_header =
        readFile(repoRoot() / "src/v2/kernels/rocm/attention/ROCmFlashAttentionKernelT.h");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/attention/ROCmFlashAttentionKernelT.cpp");
    const auto rocm_kernel_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/attention/ROCmFlashAttentionKernels.hip");
    const auto rocm_wrapper_source = rocm_header + rocm_source;
    EXPECT_EQ(rocm_wrapper_source.find("h_attn_params_"), std::string::npos)
        << "ROCm attention must not retain a host parameter mirror.";
    EXPECT_EQ(rocm_wrapper_source.find("hipHostMalloc"), std::string::npos)
        << "ROCm attention params must not allocate pinned host staging.";
    EXPECT_EQ(rocm_wrapper_source.find("hipMemcpyHostToDevice"), std::string::npos)
        << "ROCm attention parameter publication must be a device kernel, not H2D.";
    EXPECT_NE(rocm_source.find("writeDynamicAttnParams("), std::string::npos)
        << "Explicit ROCm geometry must enter DEVICE_PARAMS through the device writer.";
    EXPECT_NE(rocm_kernel_source.find("hip_write_attention_params_from_geometry_kernel"),
              std::string::npos)
        << "ROCm explicit geometry must be graph-capturably device-written.";

    const auto debug_env_source =
        readFile(repoRoot() / "src/v2/utils/DebugEnv.h");
    EXPECT_EQ(debug_env_source.find("LLAMINAR_CUBLAS_ATTN"), std::string::npos);
    EXPECT_EQ(debug_env_source.find("cuda_cublas_attn"), std::string::npos);
}

/** @test A placement override is a declaration; its body remains fully scanned. */
TEST(Test__GpuWorkspaceAllocationPolicy, EnsureOnDeviceGuardDistinguishesDeclarations)
{
    for (const auto *source : {
        "virtual bool ensureOnDevice(DeviceId, void* = nullptr) = 0;",
        "bool ensureOnDevice(DeviceId d, void* s = nullptr) override { TransferEngine::prepareDeviceInput(root, d, s); return true; }",
        "bool TensorBase::ensureOnDevice(DeviceId d, void* s) { return true; }",
        "bool ns::Tensor::ensureOnDevice(DeviceId d, void* s) { return true; }",
        "bool\nensureOnDevice /* declaration */ (DeviceId d) { return true; }",
        "// tensor->ensureOnDevice(device);\nconst char* note = \"ensureOnDevice(device)\";",
        "not_ensureOnDevice(device); ensureOnDeviceExtra(device);"})
    {
        SCOPED_TRACE(source);
        EXPECT_FALSE(hasExecutableEnsureOnDeviceCall(source));
    }
}

/** @test Definitions, spacing, qualifiers and comments cannot hide a legacy call. */
TEST(Test__GpuWorkspaceAllocationPolicy, EnsureOnDeviceGuardDetectsCalls)
{
    for (const auto *source : {
        "tensor->ensureOnDevice(device, stream);",
        "tensor.ensureOnDevice (device, stream);",
        "tensor-> /* split */ ensureOnDevice\n\t(device, stream);",
        "return ensureOnDevice(device, stream);",
        "return TensorBase::ensureOnDevice(device, stream);",
        "bool ok = bool(ensureOnDevice(device, stream));",
        "bool ensureOnDevice(DeviceId d, void* s) override { return root->ensureOnDevice(d, s); }",
        "bool Tensor::ensureOnDevice(DeviceId d, void* s) { return ensureOnDevice(d, s); }",
        "bool ensureOnDevice(DeviceId); tensor->ensureOnDevice(device);"})
    {
        SCOPED_TRACE(source);
        EXPECT_TRUE(hasExecutableEnsureOnDeviceCall(source));
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, ProductionEnsureOnDeviceCallersStayExplicit)
{
    const auto root = repoRoot();
    const std::unordered_set<std::string> sanctioned = {
        // Tensor/coherence infrastructure owns the legacy tensor API while
        // callers migrate to TransferEngine, BufferArena, or workspace bindings.
        "src/v2/tensors/TensorBase.cpp",
        "src/v2/tensors/cpu/CPUTensors.h",
        "src/v2/tensors/ITensor.h",
        "src/v2/tensors/TensorClasses.h",
        "src/v2/tensors/TensorSlice.h",
        "src/v2/transfer/TransferEngine.cpp",
    };

    std::vector<std::string> failures;
    const auto source_root = root / "src/v2";
    for (const auto &entry : std::filesystem::recursive_directory_iterator(source_root))
    {
        if (!entry.is_regular_file() || !isSourceFile(entry.path()))
            continue;
        const auto relative = std::filesystem::relative(entry.path(), root).generic_string();
        const auto source = readFile(entry.path());
        if (!hasExecutableEnsureOnDeviceCall(source))
            continue;
        if (sanctioned.find(relative) == sanctioned.end())
            failures.push_back(relative);
    }

    EXPECT_TRUE(failures.empty()) << [&]
    {
        std::ostringstream out;
        out << "New production ensureOnDevice() callers must not be added casually. "
               "Use TransferEngine for tensor movement, BufferArena/StageBufferContract "
               "coherence for graph stages, or IWorkspaceConsumer for graph-owned scratch. "
               "The legacy tensor methods are restricted to tensor and transfer "
               "internals; production callers must not extend this allowlist.\n";
        for (const auto &failure : failures)
            out << failure << '\n';
        return out.str();
    }();
}

TEST(Test__GpuWorkspaceAllocationPolicy, ComputeStageEnsureOnDeviceDebtStaysExplicit)
{
    const auto root = repoRoot();
    const std::unordered_set<std::string> sanctioned = {};

    std::vector<std::string> failures;
    const auto stages_root = root / "src/v2/execution/compute_stages/stages";
    for (const auto &entry : std::filesystem::recursive_directory_iterator(stages_root))
    {
        if (!entry.is_regular_file() || !isSourceFile(entry.path()))
            continue;
        const auto relative = std::filesystem::relative(entry.path(), root).generic_string();
        const auto source = readFile(entry.path());
        if (!hasExecutableEnsureOnDeviceCall(source))
            continue;
        if (sanctioned.find(relative) == sanctioned.end())
            failures.push_back(relative);
    }

    EXPECT_TRUE(failures.empty()) << [&]
    {
        std::ostringstream out;
        out << "New compute-stage ensureOnDevice() calls must not be added casually. "
               "Prefer BufferArena/StageBufferContract coherence for graph stages, or add an explicit "
               "sanction with rationale while migrating old debt.\n";
        for (const auto &failure : failures)
            out << failure << '\n';
        return out.str();
    }();
}

TEST(Test__GpuWorkspaceAllocationPolicy, HiddenStateRowSelectGraphManagedPathDoesNotSelfCohereArenaBuffers)
{
    const auto source = readFile(repoRoot() / "src/v2/execution/compute_stages/stages/HiddenStateRowSelectStage.cpp");
    const auto execute_gpu = sliceBetween(
        source,
        "bool HiddenStateRowSelectStage::executeGPU(",
        "    void HiddenStateRowSelectStage::releaseGpuParamState()");
    const auto launch_path = sliceBetween(
        execute_gpu,
        "        const auto *input_device =",
        "        return true;");

    EXPECT_NE(execute_gpu.find("const bool output_graph_managed"), std::string::npos);
    EXPECT_NE(execute_gpu.find("if (!output_graph_managed)"), std::string::npos);
    EXPECT_EQ(execute_gpu.find("output_base->ensureOnDevice("), std::string::npos)
        << "Row-select writes must allocate outputs without uploading stale host contents";
    EXPECT_EQ(launch_path.find("ensureOnDevice("), std::string::npos)
        << "Graph-managed row-select execution must rely on executor/arena input coherence";
    EXPECT_EQ(launch_path.find("allocateOnDevice("), std::string::npos)
        << "Graph-managed row-select execution must rely on executor/arena output allocation";
    const auto direct_publication = sliceBetween(
        execute_gpu,
        "        if (!output_graph_managed)\n        {\n            /*\n             * A direct-output row selector",
        "        return true;");
    EXPECT_NE(direct_publication.find("if (isGraphCaptureActive())"), std::string::npos);
    EXPECT_NE(
        direct_publication.find("TransferEngine::publishGraphOwnedDeviceWrite("),
        std::string::npos)
        << "Captured direct row-select execution must publish device authority without a standalone event.";
    EXPECT_NE(
        direct_publication.find("gpuExecution().publish(output_base);"),
        std::string::npos)
        << "Only eager direct row-select execution should publish a completion event "
           "through its exact stage device/stream capability.";
    EXPECT_EQ(direct_publication.find("output_base->transitionTo"), std::string::npos)
        << "Compute stages must not mutate tensor coherence outside TransferEngine.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, EmbeddingGraphManagedPathDoesNotSelfMarkArenaOutput)
{
    const auto source = readFile(repoRoot() / "src/v2/execution/compute_stages/stages/EmbeddingStage.cpp");
    const auto execute_body = sliceBetween(
        source,
        "bool EmbeddingStage::execute(IDeviceContext *ctx)",
        "    size_t EmbeddingStage::estimatedFlops() const");

    EXPECT_NE(execute_body.find("!params_.output_buffer_id.has_value()"), std::string::npos)
        << "Graph-managed embedding outputs must be marked written by DeviceGraphExecutor";
    EXPECT_EQ(execute_body.find("TensorCoherenceState::DEVICE_AUTHORITATIVE, std::nullopt"), std::string::npos)
        << "Embedding must record completion events against the explicit stage device, never an unspecified device";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CUDAEmbeddingDoesNotUploadDynamicTokensDuringGraphCapture)
{
    const auto source = readFile(repoRoot() / "src/v2/kernels/cuda/ops/CUDAOpsKernels.cpp");
    const auto apply_tensor = sliceBetween(
        source,
        "bool CUDAEmbeddingKernelT::apply_tensor(",
        "    WorkspaceRequirements CUDAEmbeddingKernelT::getWorkspaceRequirements(");

    EXPECT_NE(apply_tensor.find("isGraphCaptureActive()"), std::string::npos);
    EXPECT_NE(apply_tensor.find("Token IDs were not preloaded before graph capture"), std::string::npos);
    EXPECT_NE(apply_tensor.find("Token ID upload requires an explicit non-null stream"), std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, GPUKVConversionScratchCoversResidentHistoryBeyondGraphBucket)
{
    const auto cuda_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp");

    const auto cuda_requirements = sliceBetween(
        cuda_source,
        "WorkspaceRequirements CUDARingKVCache<Precision>::getWorkspaceRequirements(",
        "    template <ActivationPrecision Precision>\n    void CUDARingKVCache<Precision>::bindWorkspace");
    const auto rocm_requirements = sliceBetween(
        rocm_source,
        "WorkspaceRequirements ROCmRingKVCache<Precision>::getWorkspaceRequirements(",
        "    template <ActivationPrecision Precision>\n    void ROCmRingKVCache<Precision>::bindWorkspace");

    for (const auto *requirements : {&cuda_requirements, &rocm_requirements})
    {
        EXPECT_NE(
            requirements->find(
                "kv_cache_workspace::conversionRequirements(geometry)"),
            std::string::npos)
            << "CUDA and ROCm must delegate conversion-buffer admission to "
               "the one typed KV-cache workspace authority";
        EXPECT_NE(requirements->find("batch_size_"), std::string::npos)
            << "The canonical geometry must receive the configured request capacity";
        EXPECT_NE(requirements->find("max_seq_len_"), std::string::npos)
            << "The canonical geometry must receive the resident KV horizon";
        EXPECT_EQ(
            requirements->find("requirements.buffers.emplace_back"),
            std::string::npos)
            << "Backends may contribute typed geometry but must not recreate "
               "the canonical K/V workspace ledger";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, RoPECanConsumeDeviceResidentPositionIdsWithoutH2D)
{
    const auto graph_input =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/IGraphBuilder.h");
    const auto graph_types =
        readFile(repoRoot() / "src/v2/models/GraphTypes.h");
    const auto tensor_interface =
        readFile(repoRoot() / "src/v2/tensors/TensorKernels.h");
    const auto rope_stage_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/RoPEStage.h");
    const auto rope_stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/RoPEStage.cpp");
    const auto qwen_base =
        readFile(repoRoot() / "src/v2/models/qwen/QwenGraphBase.cpp") +
        readFile(repoRoot() / "src/v2/models/qwen/QwenGraphBase.h");
    const auto cuda_source =
        readFile(repoRoot() / "src/v2/kernels/cuda/ops/CUDARoPEKernelT.h") +
        readFile(repoRoot() / "src/v2/kernels/cuda/ops/CUDAOpsKernels.cpp");
    const auto rocm_source =
        readFile(repoRoot() / "src/v2/kernels/rocm/ops/ROCmRoPEKernelT.h") +
        readFile(repoRoot() / "src/v2/kernels/rocm/ops/ROCmRoPEKernelT.cpp");

    const auto compact_graph_input =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_input));
    const auto compact_graph_types =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(graph_types));
    const auto compact_tensor_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(tensor_interface));
    const auto compact_stage_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rope_stage_header));
    const auto compact_stage_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rope_stage_source));
    const auto compact_qwen_base =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(qwen_base));

    EXPECT_NE(compact_graph_input.find("constvoid*position_ids_device=nullptr"),
              std::string::npos)
        << "ForwardInput must carry device-resident position rows beside host positions.";
    EXPECT_NE(compact_graph_types.find("constvoid*position_ids_device=nullptr"),
              std::string::npos)
        << "MTPForwardInput must carry the same resident position contract.";
    EXPECT_NE(compact_tensor_interface.find("setDynamicDevicePositionIds(constvoid*position_ids_device,intseq_len)"),
              std::string::npos);
    EXPECT_NE(compact_stage_header.find("constvoid*position_ids_device=nullptr"),
              std::string::npos);
    EXPECT_NE(compact_stage_header.find("updateDynamicDevicePositionIds("),
              std::string::npos);
    EXPECT_NE(compact_stage_source.find("kernel->setDynamicDevicePositionIds(params_.position_ids_device,seq_len)"),
              std::string::npos)
        << "RoPEStage execution must bind resident position rows directly.";
    EXPECT_NE(compact_stage_source.find("kernel->setDynamicDevicePositionIds(params_.position_ids_device,params_.seq_len)"),
              std::string::npos)
        << "Graph launch preparation must refresh resident position-row pointers before capture/replay.";
    EXPECT_NE(compact_qwen_base.find(".position_ids_device=position_ids_device"),
              std::string::npos)
        << "Qwen graph helpers must thread device positions into RoPEStage params.";
    EXPECT_NE(compact_qwen_base.find("ForwardInputforward_input=input;"),
              std::string::npos)
        << "The Qwen adapter must preserve the complete ForwardInput policy, "
           "including resident position rows and contiguous-position semantics.";

    const auto assert_backend_contract =
        [&](const std::string &source,
            const std::string &setter_marker,
            const std::string &setter_end_marker)
    {
        const auto compact =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(source));
        EXPECT_NE(compact.find("dynamic_position_ids_device_ptr_"),
                  std::string::npos);
        EXPECT_NE(compact.find("setDynamicDevicePositionIds(constvoid*position_ids_device,intseq_len)"),
                  std::string::npos);
        EXPECT_NE(source.find("Cannot bind device position_ids on a null/default"),
                  std::string::npos)
            << "Resident RoPE positions must not be accepted on the implicit default stream.";
        EXPECT_NE(compact.find("constboolhas_device_position_ids=dynamic_position_ids_device_ptr_!=nullptr"),
                  std::string::npos);
        EXPECT_NE(compact.find("constint*d_position_ids=dynamic_position_ids_device_ptr_"),
                  std::string::npos)
            << "Backend kernels must prefer the caller-owned device pointer over a workspace H2D buffer.";
        EXPECT_NE(compact.find("dynamic_position_ids_device_ptr_=nullptr;upload"),
                  std::string::npos)
            << "Host-position uploads must clear any previously bound resident pointer.";

        const auto setter = sliceBetween(
            source,
            setter_marker,
            setter_end_marker);
        EXPECT_EQ(setter.find("uploadCudaRoPEPositionIds("), std::string::npos);
        EXPECT_EQ(setter.find("uploadHIPRoPEPositionIds("), std::string::npos);
        EXPECT_EQ(setter.find("Memcpy"), std::string::npos)
            << "Resident position binding must not contain a hidden H2D copy.";
    };

    assert_backend_contract(
        cuda_source,
        "CUDARoPEKernelT<ActivationPrecision::FP32>::setDynamicDevicePositionIds",
        "bool CUDARoPEKernelT<ActivationPrecision::FP32>::apply_typed");
    assert_backend_contract(
        rocm_source,
        "ROCmRoPEKernelT<ActivationPrecision::FP32>::setDynamicDevicePositionIds",
        "void ROCmRoPEKernelT<ActivationPrecision::FP32>::bindWorkspace");
}

TEST(Test__GpuWorkspaceAllocationPolicy, DeviceResidentPositionIdsPropagateThroughGraphSessions)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto compact_source =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(source));

    EXPECT_NE(compact_header.find("GraphBuildSession&withDevicePositionIds(constvoid*position_ids_device)"),
              std::string::npos)
        << "Forward graph sessions need a first-class resident-position override.";
    EXPECT_NE(compact_source.find("GraphBuildSession::withDevicePositionIds(constvoid*position_ids_device)"),
              std::string::npos);
    EXPECT_NE(compact_source.find("explicit_position_ids_device_=position_ids_device"),
              std::string::npos);
    EXPECT_NE(compact_source.find("prepared.position_ids_device=explicit_position_ids_device_"),
              std::string::npos)
        << "Session preparation must carry the device pointer into ForwardInput.";

    EXPECT_NE(compact_header.find("AttentionGraphSession&withDevicePositionIds(constvoid*position_ids_device)"),
              std::string::npos)
        << "Layer-level attention graph sessions need the same resident-position contract.";
    EXPECT_NE(compact_source.find("AttentionGraphSession::withDevicePositionIds(constvoid*position_ids_device)"),
              std::string::npos);
    EXPECT_NE(compact_source.find("position_ids_device_=position_ids_device"),
              std::string::npos);
    EXPECT_NE(compact_source.find("kv_cache_,position_ids_,device_.value(),sequence_lengths_,position_ids_device_)"),
              std::string::npos)
        << "Attention graph builders must receive host and device position inputs separately.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, CachedForwardReplayRefreshesResidentPositionRows)
{
    const auto stage_interface =
        readFile(repoRoot() / "src/v2/execution/compute_stages/IComputeStage.h");
    const auto rope_stage =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/RoPEStage.h");
    const auto forward_types =
        readFile(repoRoot() / "src/v2/execution/local_execution/engine/ForwardGraphTypes.h");
    const auto forward_engine =
        readFile(repoRoot() / "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");

    const auto compact_stage_interface =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(stage_interface));
    const auto compact_rope_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rope_stage));
    const auto compact_forward_types =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(forward_types));
    const auto compact_forward_engine =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(forward_engine));
    const auto compact_dynamic_input_helper =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
            forward_engine,
            "bool updateDynamicParamStages(",
            "IComputeStage::MoEOverlayCollectiveRuntimeParams")));

    EXPECT_NE(compact_stage_interface.find("virtualvoidupdateDynamicPositionIds(constint*position_ids,intseq_len)"),
              std::string::npos);
    EXPECT_NE(compact_stage_interface.find("virtualvoidupdateDynamicDevicePositionIds(constvoid*position_ids_device,intseq_len)"),
              std::string::npos);
    EXPECT_NE(compact_rope_stage.find("updateDynamicPositionIds(constint*position_ids,intseq_len)override"),
              std::string::npos);
    EXPECT_NE(compact_rope_stage.find("updateDynamicDevicePositionIds(constvoid*position_ids_device,intseq_len)override"),
              std::string::npos);

    EXPECT_NE(compact_forward_types.find("constvoid*device_position_ids=nullptr"),
              std::string::npos)
        << "Forward graph signatures must name the exact resident-position owner.";
    EXPECT_NE(compact_forward_types.find("device_position_ids==other.device_position_ids"),
              std::string::npos);
    EXPECT_NE(compact_forward_types.find("std::hash<constvoid*>{}(sig.device_position_ids)"),
              std::string::npos);
    EXPECT_NE(compact_forward_engine.find("usesDevicePositionIds()"),
              std::string::npos)
        << "Perf tags should expose whether a cached graph used resident positions.";
    EXPECT_NE(compact_forward_engine.find(".device_position_ids=effective_input.position_ids_device"),
              std::string::npos);
    EXPECT_NE(compact_forward_engine.find(".device_token_ids=effective_input.token_ids_device"),
              std::string::npos)
        << "Both resident input owners must participate in complete capture identity.";

    EXPECT_NE(compact_forward_types.find("constint32_t*device_sequence_lengths=nullptr"),
              std::string::npos)
        << "Forward graph signatures must distinguish request-length-owned row-selection graphs.";
    EXPECT_NE(compact_forward_types.find("device_sequence_lengths==other.device_sequence_lengths"),
              std::string::npos);
    EXPECT_NE(compact_forward_types.find("std::hash<constint32_t*>{}(sig.device_sequence_lengths)"),
              std::string::npos);
    EXPECT_NE(compact_forward_engine.find(".device_sequence_lengths=effective_input.sequence_lengths_device"),
              std::string::npos)
        << "The cache signature and perf tags must record resident request-length ownership.";

    EXPECT_NE(compact_forward_engine.find("constboolhas_position_input=input.position_ids!=nullptr||(input.position_ids_device!=nullptr&&input.device.is_gpu())"),
              std::string::npos)
        << "GPU resident position rows must count as stable graph inputs.";
    EXPECT_NE(compact_forward_engine.find("input.position_ids_device!=nullptr"),
              std::string::npos)
        << "The cache signature should record resident-position mode.";
    EXPECT_NE(compact_forward_types.find("selectForwardReplayHostPositionIds"),
              std::string::npos)
        << "Cache-hit replay must use the current invocation's position rows before cache storage.";
    EXPECT_NE(compact_forward_types.find("forwardPositionRowCount"),
              std::string::npos)
        << "Explicit position rows need one overflow-checked flattened geometry helper.";
    EXPECT_NE(compact_dynamic_input_helper.find("stage->updateDynamicDevicePositionIds(input.position_ids_device,position_row_count)"),
              std::string::npos)
        << "The shared graph-input publisher must refresh every resident RoPE row.";
    EXPECT_NE(compact_dynamic_input_helper.find("stage->updateDynamicPositionIds(host_position_ids,position_row_count)"),
              std::string::npos)
        << "The shared graph-input publisher must refresh every host-owned RoPE row.";
    EXPECT_NE(compact_forward_engine.find("updateDynamicParamStages(input,forward_cache.dynamic_param_stages,replay_position_ids,"),
              std::string::npos)
        << "Cache-hit replay must publish current position rows through the shared helper.";
    EXPECT_NE(compact_forward_engine.find("updateDynamicParamStages(effective_input,cache_miss_dynamic_param_stages,effective_input.position_ids,"),
              std::string::npos)
        << "Cache-miss execution must publish exact position ownership after binding its stream.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, PrefillCapturePreparesArenaStorageBeforeBeginCapture)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto capture_path = sliceBetween(
        source,
        "if (can_attempt_capture && capture_ready_reason == PrefillGraphRejectReason::None)",
        "const std::string capture_launch_boundary");

    expectNeedleBefore(
        capture_path,
        "executor_.prepareGraphStorageForCapture(",
        "host.waitAtPrefillGraphCaptureBoundary(",
        "Every external producer event must be joined before the multi-device "
        "capture-begin rendezvous.");
    expectNeedleBefore(
        capture_path,
        "executor_.prepareGraphStorageForCapture(",
        "cache.captureAndInstantiate(",
        "No arena input may discover an uncaptured producer event after "
        "beginCapture().");
}

/**
 * @brief Require stable arena pointers before launch descriptors are built.
 *
 * Cold first-use capture cannot rely on an eager warmup to allocate scratch.
 * Allocation is a separate, authority-neutral pass; exact-stream coherence
 * remains after launch preparation so metadata producer events are also joined.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     EveryNativeCapturePathPrebindsArenaStorageBeforeLaunchPreparation)
{
    const auto controller_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp");
    const auto executor_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp");
    const auto forward_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");

    const auto phase_two_capture = sliceBetween(
        controller_source,
        "DeviceGraphCaptureController::CapturePhaseResult DeviceGraphCaptureController::executeCapturePhase(",
        "DeviceGraphCaptureController::ReplayPhaseResult DeviceGraphCaptureController::executeReplayPhase(");
    const auto direct_capture_recorder = sliceBetween(
        executor_source,
        "bool DeviceGraphExecutor::recordGraphCaptureBody(",
        "bool DeviceGraphExecutor::captureRetainedGraphFragment(");
    const auto prefill_capture = sliceBetween(
        forward_source,
        "if (can_attempt_capture && capture_ready_reason == PrefillGraphRejectReason::None)",
        "const std::string capture_launch_boundary");

    expectNeedleBefore(
        phase_two_capture,
        "hooks.prebind_storage(seg)",
        "prepareGraphLaunchMetadata(",
        "Segmented capture must allocate every arena address before launch "
        "metadata embeds pointers.");
    expectNeedleBefore(
        direct_capture_recorder,
        "graph.getNode(name)->stage->setGPUStream(",
        "allocateGraphStorageForCapture(",
        "Direct capture must bind each stage's planned lane before storage and launch preparation.");
    expectNeedleBefore(
        direct_capture_recorder,
        "allocateGraphStorageForCapture(",
        "node->stage->prepareGraphLaunch(ctx, node->stage->gpuStream())",
        "Direct native capture must prebind arena addresses before preparing the exact stage lane.");
    expectNeedleBefore(
        prefill_capture,
        "executor_.allocateGraphStorageForCapture(",
        "preparePrefillGraphLaunchMetadata(",
        "Bucketed prefill capture must prebind arena addresses before cold launch preparation.");
}

TEST(Test__GpuWorkspaceAllocationPolicy, EveryNativeCapturePathPreparesStorageBeforeBeginCapture)
{
    const auto controller_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp");
    const auto executor_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp");
    const auto phase_two_capture = sliceBetween(
        controller_source,
        "DeviceGraphCaptureController::CapturePhaseResult DeviceGraphCaptureController::executeCapturePhase(",
        "DeviceGraphCaptureController::ReplayPhaseResult DeviceGraphCaptureController::executeReplayPhase(");
    const auto diagnostic_recapture = sliceBetween(
        controller_source,
        "bool DeviceGraphCaptureController::executeCapturedReplaySegmentRecapture(",
        "DeviceGraphCaptureController::VerifyReplayResult DeviceGraphCaptureController::executeCapturedReplaySegmentVerify(");
    const auto direct_capture_recorder = sliceBetween(
        executor_source,
        "bool DeviceGraphExecutor::recordGraphCaptureBody(",
        "bool DeviceGraphExecutor::captureRetainedGraphFragment(");

    expectNeedleBefore(
        phase_two_capture,
        "if (!hooks.cohere_inputs(seg))",
        "ScopedBackendGraphCapture capture_transaction(",
        "Phase-2 decode/sidecar capture must join every segment input before "
        "the backend capture transaction begins.");
    expectNeedleBefore(
        phase_two_capture,
        "if (!hooks.cohere_inputs(seg))",
        "hooks.capture_boundary(boundary_name, capture_stream)",
        "Input event joins must precede the LocalTP capture rendezvous so all "
        "participants enter capture with complete dependencies.");
    expectNeedleBefore(
        diagnostic_recapture,
        "if (!cohere_inputs_cb(segment))",
        "ScopedBackendGraphCapture capture_transaction(",
        "Diagnostic recapture is not allowed to bypass exact-stream input "
        "preparation.");
    expectNeedleBefore(
        direct_capture_recorder,
        "prepareGraphStorageForCapture(",
        "ScopedBackendGraphCapture capture_transaction(",
        "Immediate replay and retained child composition must enforce the same "
        "pre-capture event contract as cached decode capture.");
}

/**
 * @brief Require ROCm verifier perf cells to use the production capture owner.
 *
 * Tensor publication during capture is provisional graph state. A raw HIP
 * begin/end pair does not install the backend transaction that validates that
 * state, and an exception can leave the stream capturing while fixture
 * destructors free device storage. Every perf cell therefore uses the same
 * exception-safe capture lifecycle as production graph execution.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ROCmMoEVerifierPerfHarnessUsesProductionCaptureTransactions)
{
    const auto source = readFile(
        repoRoot() /
        "tests/v2/performance/kernels/moe/Perf__ROCmMoEVerifierPrefill.cpp");
    const auto executable = stripCommentsAndStringLiterals(source);

    EXPECT_NE(source.find("class ScopedHipPerfGraph"), std::string::npos);
    EXPECT_NE(source.find("llaminar2::HIPGraphCapture graph_"), std::string::npos);
    EXPECT_NE(
        source.find("llaminar2::ScopedBackendGraphCapture transaction_"),
        std::string::npos);
    const size_t capture_owner_count =
        countOccurrences(source, "ScopedHipPerfGraph graph(");
    const size_t capture_close_count =
        countOccurrences(source, "graph.finishAndInstantiate()");
    EXPECT_GT(capture_owner_count, 0u)
        << "The ROCm verifier perf harness must exercise captured execution.";
    EXPECT_EQ(capture_owner_count, capture_close_count)
        << "Every ROCm verifier perf capture closure must belong to one typed "
           "ScopedHipPerfGraph owner.";

    for (const auto &forbidden : {
             "hipStreamBeginCapture(",
             "hipStreamEndCapture(",
             "hipGraphInstantiate(",
             "hipGraphLaunch(",
         })
    {
        EXPECT_EQ(executable.find(forbidden), std::string::npos)
            << "The verifier perf harness must not bypass its capture transaction with "
            << forbidden;
    }
}

/**
 * @brief Require one frozen dependency ledger and canonical stage runner per capture.
 *
 * A recorded producer has not executed yet, so its output cannot be made
 * globally device-authoritative while the native graph is being constructed.
 * Production capture must instead prove the internal edge from the graph's
 * BufferId topology, advance that proof through the canonical stage runner,
 * and publish global authority only after graph launch. This source gate keeps
 * direct, cached, diagnostic-recapture, and monolithic-prefill paths on that
 * same typed transaction and prevents a future direct `stage->execute()` loop
 * from bypassing the producer/consumer ledger.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, NativeCaptureUsesFrozenDependencyTransactions)
{
    const auto root = repoRoot();
    const auto guard_source = readFile(
        root /
        "src/v2/execution/local_execution/graph/GraphCaptureGuard.h");
    const auto executor_source = readFile(
        root /
        "src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp");
    const auto controller_source = readFile(
        root /
        "src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp");
    const auto forward_source = readFile(
        root /
        "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const auto prefill_cache_source = readFile(
        root /
        "src/v2/execution/local_execution/engine/PrefillGraphCache.cpp");
    const auto transfer_source = readFile(
        root / "src/v2/transfer/TransferEngine.cpp");

    EXPECT_NE(guard_source.find("class GraphCaptureDependencyLedger final"),
              std::string::npos)
        << "Capture topology must have one typed, frozen transaction owner.";
    EXPECT_NE(guard_source.find("class ScopedGraphCaptureStage final"),
              std::string::npos)
        << "Stage-order advancement must be structural and exception-safe.";
    EXPECT_NE(guard_source.find("currentGraphCaptureDependencyLedger()"),
              std::string::npos)
        << "Transfer publication must be able to query the exact active ledger.";

    const auto direct_capture_recorder = sliceBetween(
        executor_source,
        "bool DeviceGraphExecutor::recordGraphCaptureBody(",
        "bool DeviceGraphExecutor::captureRetainedGraphFragment(");
    expectNeedleBefore(
        direct_capture_recorder,
        "planGraphCaptureDependencies(",
        "ScopedBackendGraphCapture capture_transaction(",
        "Direct capture recording must freeze dependency topology before beginCapture().");
    EXPECT_NE(direct_capture_recorder.find("runStage("), std::string::npos)
        << "Direct capture recording must advance the ledger through the canonical runner.";
    EXPECT_EQ(direct_capture_recorder.find("node->stage->execute(ctx)"),
              std::string::npos)
        << "Direct stage execution bypasses capture dependency publication.";

    const auto capture_phase = sliceBetween(
        controller_source,
        "DeviceGraphCaptureController::CapturePhaseResult DeviceGraphCaptureController::executeCapturePhase(",
        "DeviceGraphCaptureController::ReplayPhaseResult DeviceGraphCaptureController::executeReplayPhase(");
    expectNeedleBefore(
        capture_phase,
        "planCaptureDependencies(",
        "ScopedBackendGraphCapture capture_transaction(",
        "Cached capture must freeze its segment topology before beginCapture().");
    EXPECT_NE(capture_phase.find("hooks.execute_node(*node)"),
              std::string::npos)
        << "Cached capture must use the executor-owned stage hook.";
    EXPECT_EQ(capture_phase.find("node->stage->execute(ctx)"),
              std::string::npos)
        << "Cached native capture must not bypass the canonical executor.";

    const auto diagnostic_recapture = sliceBetween(
        controller_source,
        "bool DeviceGraphCaptureController::executeCapturedReplaySegmentRecapture(",
        "DeviceGraphCaptureController::VerifyReplayResult DeviceGraphCaptureController::executeCapturedReplaySegmentVerify(");
    expectNeedleBefore(
        diagnostic_recapture,
        "planCaptureDependencies(",
        "ScopedBackendGraphCapture capture_transaction(",
        "Diagnostic recapture must obey the production dependency transaction.");
    EXPECT_NE(diagnostic_recapture.find("execute_node_cb(*node)"),
              std::string::npos)
        << "Diagnostic recapture must use the canonical stage callback.";
    EXPECT_EQ(diagnostic_recapture.find("node->stage->execute(ctx)"),
              std::string::npos)
        << "Diagnostics cannot introduce a second native-capture execution path.";

    const auto prefill_path = sliceBetween(
        forward_source,
        "if (can_attempt_capture && capture_ready_reason == PrefillGraphRejectReason::None)",
        "const std::string capture_launch_boundary");
    expectNeedleBefore(
        prefill_path,
        "executor_.planGraphCaptureDependencies(",
        "cache.captureAndInstantiate(",
        "Monolithic prefill must freeze the complete stage topology before capture.");
    EXPECT_NE(prefill_path.find("dependency_ledger.get()"),
              std::string::npos)
        << "The prefill cache must receive the exact executor-owned ledger.";

    const auto prefill_capture = sliceBetween(
        prefill_cache_source,
        "bool PrefillGraphCache::captureAndInstantiate(",
        "size_t PrefillGraphCache::size() const");
    EXPECT_NE(prefill_capture.find("dependency_ledger"), std::string::npos);
    EXPECT_NE(prefill_capture.find("ScopedBackendGraphCapture capture_transaction("),
              std::string::npos)
        << "Prefill begin/body/end must be one dependency-aware transaction.";

    const auto require_input = sliceBetween(
        transfer_source,
        "void TransferEngine::requireDeviceInput(",
        "void TransferEngine::prepareDeviceOutput(");
    EXPECT_NE(require_input.find("currentGraphCaptureDependencyLedger()"),
              std::string::npos)
        << "Internal recorded reads need the active transaction proof.";
    EXPECT_NE(require_input.find("InputDisposition::InternalRecorded"),
              std::string::npos)
        << "Only an exact earlier producer may satisfy an internal read.";

    const auto publish_write = sliceBetween(
        transfer_source,
        "void TransferEngine::publishDeviceWrite(\n        TensorBase *tensor,",
        "void TransferEngine::publishDeviceWrite(\n        ITensor *tensor,");
    EXPECT_NE(publish_write.find("currentGraphCaptureDependencyLedger()"),
              std::string::npos)
        << "Recorded outputs must validate against the exact active stage.";
    EXPECT_NE(publish_write.find("recordStagePublication("),
              std::string::npos)
        << "Capture-time publication must be recorded against the exact active "
           "stage contract, never installed as global authority.";
}

/**
 * @brief Forbid placement-capable transfer calls from GPU kernel code.
 *
 * Kernel launchers execute after graph storage planning and therefore may only
 * validate exact input residency or output storage. Allowing a kernel to call
 * prepareDeviceInput() or prepareDeviceOutput() reintroduces hidden allocation,
 * migration, upload, and stale-generation event import into the hot path. The
 * backend trees are scanned as one policy surface so CUDA and ROCm cannot drift.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, GPUKernelsCannotOwnTensorPlacement)
{
    const auto root = repoRoot();
    const std::array<std::filesystem::path, 2> backend_roots = {
        root / "src/v2/kernels/cuda",
        root / "src/v2/kernels/rocm",
    };

    for (const auto &backend_root : backend_roots)
    {
        ASSERT_TRUE(std::filesystem::exists(backend_root));
        for (const auto &entry :
             std::filesystem::recursive_directory_iterator(backend_root))
        {
            if (!entry.is_regular_file())
                continue;
            const auto extension = entry.path().extension().string();
            if (extension != ".cpp" && extension != ".cu" &&
                extension != ".hip" && extension != ".h" &&
                extension != ".cuh" &&
                !entry.path().filename().string().ends_with(".cu.inc"))
            {
                continue;
            }

            const auto executable_source =
                stripCommentsAndStringLiterals(readFile(entry.path()));
            EXPECT_EQ(
                executable_source.find("TransferEngine::prepareDeviceInput("),
                std::string::npos)
                << entry.path()
                << " must require executor-prepared input residency.";
            EXPECT_EQ(
                executable_source.find("TransferEngine::prepareDeviceOutput("),
                std::string::npos)
                << entry.path()
                << " must require preallocated output storage.";
        }
    }
}

/**
 * @brief Keep every production routed-expert exit on one publication policy.
 *
 * Canonical LocalTP producers write route-slot contributions while a later
 * reducer owns the final MoE output. A direct publication of `params_.output`
 * after otherwise-correct grouped work would manufacture an event for an
 * inactive tensor with no device storage. The stage API centralizes this
 * choice; this source gate prevents M=1, runtime-table, fixed-table, and
 * grouped-M exits from bypassing it independently.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MoECanonicalProducersShareOnePublicationTarget)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");

    const auto grouped_prefill = sliceBetween(
        source,
        "if (use_fixed_topology_grouped_prefill)",
        "const bool forced_verifier_decode_replay =");
    EXPECT_NE(
        grouped_prefill.find("publishPublicationTarget();"),
        std::string::npos);
    EXPECT_EQ(
        grouped_prefill.find("gpuExecution().publish(params_.output)"),
        std::string::npos)
        << "Ordinary grouped prefill must publish the active canonical or "
           "direct target through one typed policy.";

    const auto single_token = sliceBetween(
        source,
        "bool MoEExpertComputeStage::executeSingleToken(",
        "bool MoEExpertComputeStage::executeCPUGroupedDecodeEquivalentRows(");
    const auto runtime_route = sliceBetween(
        single_token,
        "if (can_try_device_routed_decode)",
        "const bool require_device_routing_tensor_decode =");
    const auto explicit_route = sliceBetween(
        single_token,
        "if (can_try_device_routing_tensor_decode)",
        "if (is_gpu)");
    EXPECT_NE(
        runtime_route.find("publishPublicationTarget();"),
        std::string::npos);
    EXPECT_NE(
        explicit_route.find("publishPublicationTarget();"),
        std::string::npos);

    const auto verifier_prefill = sliceBetween(
        source,
        "bool MoEExpertComputeStage::executeDecodeEquivalentVerifierPrefill(",
        "void MoEExpertComputeStage::ensureGemmEnginesCached()");
    EXPECT_NE(
        verifier_prefill.find("publishPublicationTarget();"),
        std::string::npos);
    EXPECT_EQ(
        verifier_prefill.find("gpuExecution().publish(params_.output)"),
        std::string::npos)
        << "Grouped verifier M must use the same publication target as M=1.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MoERuntimeDecodeUsesFusedWorkspaceBeforeLegacyScratch)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");
    const auto single_token = sliceBetween(
        source,
        "bool MoEExpertComputeStage::executeSingleToken(",
        "bool MoEExpertComputeStage::executeCPUGroupedDecodeEquivalentRows(");

    expectNeedleBefore(
        single_token,
        "kernel->groupedExpertDecodeFromRuntime(",
        "scratch_gate_batch_.resize(top_k)",
        "The workspace-native fused runtime route must return before any legacy "
        "per-slot scratch construction.");
    expectNeedleBefore(
        single_token,
        "kernel->groupedExpertDecodeFromRouting(",
        "scratch_gate_batch_.resize(top_k)",
        "The workspace-native fused explicit route must return before CPU-only "
        "per-slot scratch construction.");

    const auto runtime_route = sliceBetween(
        single_token,
        "if (can_try_device_routed_decode)",
        "const bool require_device_routing_tensor_decode =");
    EXPECT_EQ(
        runtime_route.find("groupedExpertGateUpDecodeFromRuntime("),
        std::string::npos)
        << "Production runtime decode must not retain a two-step scratch fallback.";
    EXPECT_EQ(
        runtime_route.find("using host-routed fallback"),
        std::string::npos)
        << "A failed fused runtime route is fatal, not permission to change execution modes.";

    const auto explicit_route = sliceBetween(
        single_token,
        "if (can_try_device_routing_tensor_decode)",
        "if (is_gpu)");
    EXPECT_EQ(
        explicit_route.find("groupedExpertGateUpDecodeFromRouting("),
        std::string::npos)
        << "Production explicit routing must not retain a two-step gate/up path.";
    EXPECT_EQ(
        explicit_route.find("groupedExpertDownDecodeFromRouting("),
        std::string::npos)
        << "Production explicit routing must not retain a two-step down path.";
    EXPECT_NE(
        explicit_route.find("Mandatory fused explicit-routing"),
        std::string::npos)
        << "A failed fused explicit route must be fatal.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, ResidualAddCannotSplitHomogeneousGpuGraph)
{
    const auto residual_source = readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ResidualAddStage.h");
    EXPECT_EQ(residual_source.find("graph_capture_boundary_before"), std::string::npos)
        << "ResidualAddStage is ordinary capturable compute and must not expose "
           "a switch that can split a homogeneous GPU graph.";
    EXPECT_EQ(residual_source.find("requiresGraphCaptureSegmentBoundaryBefore()"), std::string::npos);

    const auto graph_source = readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto combine_section = sliceBetween(
        graph_source,
        "// Stage 5: Combine expert output + shared expert output",
        "// Stage 6: Explicit residual");

    EXPECT_EQ(combine_section.find("add_params.graph_capture_boundary_before = true"), std::string::npos)
        << "MoE combine should stay in the fused captured graph. Reintroducing this boundary "
           "splits Qwen3.6 MoE verifier replay into one graph segment per layer.";
    EXPECT_EQ(combine_section.find("copy_params.graph_capture_boundary_before = true"), std::string::npos)
        << "The no-shared-expert copy form must not reintroduce per-layer graph segmentation either.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, Qwen35MoEMaintenanceGraphSharesDomainCollectiveLane)
{
    const auto header_source =
        readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.h");
    const auto graph_source =
        readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto binding_section = sliceBetween(
        header_source,
        "struct GraphSideRebalanceBinding",
        "IMoERuntimeTable *moeRuntimeTableForDevice");
    const auto maintenance_build = sliceBetween(
        graph_source,
        "ComputeGraph MoERoutedFFNService::buildDeviceMoERebalanceMaintenanceGraph(",
        "void MoERoutedFFNService::appendPrefixCacheFingerprintMaterial");
    const auto insertion_section = sliceBetween(
        graph_source,
        "moe_graph_rebalance_bindings_[domain_key] = GraphSideRebalanceBinding{",
        "graph_rebalance_plan_inserted = true;");

    EXPECT_NE(binding_section.find("collective_tp_ctx"), std::string::npos);
    EXPECT_EQ(binding_section.find("decode_tp_ctx"), std::string::npos);
    EXPECT_EQ(binding_section.find("maintenance_tp_ctx"), std::string::npos);
    EXPECT_EQ(graph_source.find("maintenanceTPContextForDomain("), std::string::npos)
        << "Maintenance must not create a second LocalTP communicator.";
    EXPECT_EQ(graph_source.find("std::weak_ptr<ILocalTPContext>"), std::string::npos)
        << "The obsolete process-wide maintenance communicator registry must stay deleted.";
    EXPECT_EQ(graph_source.find("createLocalTPContext("), std::string::npos)
        << "A declarative model graph must consume its supplied collective context, not construct another one.";
    EXPECT_NE(
        insertion_section.find(".collective_tp_ctx = local_tp_ctx"),
        std::string::npos)
        << "Decode maintenance must declare the enclosing graph-family communicator.";
    EXPECT_NE(
        maintenance_build.find(
            "params.tp_ctx = binding.collective_tp_ctx"),
        std::string::npos)
        << "The maintenance graph must lower the declared shared-domain context into its stage.";
    EXPECT_NE(
        maintenance_build.find(
            "params.phase = DeviceMoERebalanceStagePhase::PlanCopyApply"),
        std::string::npos)
        << "Maintenance must collect, plan, transfer, and apply in one captured transaction.";
    EXPECT_EQ(
        countOccurrences(maintenance_build, "graph.addNode("),
        1u)
        << "A host-selected probe/payload split would reintroduce an execution gap.";
    EXPECT_EQ(
        maintenance_build.find("PlanAndPreparePayloadAfterSideband"),
        std::string::npos);
    EXPECT_EQ(
        maintenance_build.find("TransferPreparedPayload"),
        std::string::npos);
    EXPECT_EQ(
        maintenance_build.find("payload_edge_mask"),
        std::string::npos)
        << "The graph topology must not depend on a D2H-planned edge mask.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, Qwen35MoEMultiRowVerifierKeepsStrictPublicationGuards)
{
    const auto graph_source = readFile(repoRoot() / "src/v2/models/qwen35moe/Qwen35MoEGraph.cpp");
    const auto predicate_section = sliceBetween(
        graph_source,
        "auto forceDecodeEquivalentMoEVerifier = [&](DeviceId candidate)",
        "LayerWeightBindings layer_bindings");
    const std::string compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(predicate_section));

    EXPECT_NE(compact.find("returncandidate.is_cpu()&&"),
              std::string::npos)
        << "The decode-equivalent verifier lane is CPU-only now. GPU verifier "
           "rows must stay on the economical grouped publication routes instead "
           "of drifting back toward row replay.";
    EXPECT_NE(compact.find("total_tokens>=1&&"),
              std::string::npos)
        << "CPU verifier publication must accept every positive runtime row count.";
    EXPECT_EQ(compact.find("total_tokens<=4"), std::string::npos)
        << "Verifier admission must not encode the retired four-row MTP limit.";

    const auto combined_shared_section = sliceBetween(
        graph_source,
        "const bool can_combine_shared_verifier =",
        "const RoutedExpertTier *local_tp_fast_tier =");
    const std::string compact_combined_shared =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(combined_shared_section));
    EXPECT_NE(compact_combined_shared.find("false"),
              std::string::npos)
        << "The combined routed+shared verifier owner must remain disabled in "
           "production until full-model cosine/L2/KL/max-abs gates prove it. "
           "The accepted route is split routed grouped verifier plus standalone "
           "shared-expert GEMV-many.";

    const auto expert_stage_section = sliceBetween(
        graph_source,
        "auto expert_params = makeExpertParams(moe_output",
        "if (!prepareExpertParams(expert_params, device))");
    const std::string compact_expert_stage =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(expert_stage_section));
    EXPECT_EQ(compact_expert_stage.find("expert_params.combine_shared_expert_in_verifier=true;"),
              std::string::npos)
        << "Do not wire the unaccepted combined routed+shared verifier owner. "
           "It previously passed component microbenches while failing strict "
           "full-model continuation parity.";

    const auto shared_stage_section = sliceBetween(
        graph_source,
        "SharedExpertFFNStage::Params shared_params;",
        "graph.addNode(prefix + \"shared_expert_ffn\"");
    const auto shared_policy_section = sliceBetween(
        graph_source,
        "auto forceGroupedSharedMoEVerifierPrefill = [&](DeviceId candidate)",
        "/*\n         * MTP sidecars need their own persistent MoE metadata");
    const std::string compact_shared =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shared_stage_section));
    const std::string compact_shared_policy =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shared_policy_section));
    EXPECT_FALSE(compact_shared_policy.empty())
        << "Could not find the shared-expert verifier grouping policy.";
    EXPECT_EQ(compact_shared_policy.find("gpu_moe_env.grouped_prefill"),
              std::string::npos)
        << "Grouped shared-expert verifier rows are a hard GPU requirement now; "
           "do not route them through the removed grouped-prefill capability gate.";
    EXPECT_NE(compact_shared_policy.find("forceGroupedMoEVerifierPrefill(candidate)"),
              std::string::npos)
        << "The standalone grouped shared-expert verifier path is promoted for "
           "the same GPU small-M sidecar/main-verifier rows as the routed grouped "
           "prefill path. Do not recouple this with the failed combined "
           "routed+shared shortcut.";
    EXPECT_NE(compact_shared.find(
                  "constboolshared_gpu_table_verifier_prefill="
                  "shared_grouped_verifier_prefill&&"
                  "(shared_device.is_cuda()||shared_device.is_rocm());"),
              std::string::npos)
        << "CUDA and ROCm shared-expert verifier rows should use the promoted "
           "grouped table-prefill route rather than a row-replay verifier lane.";
    EXPECT_NE(compact_shared.find(
                  "shared_params.force_grouped_verifier_prefill_for_decode="
                  "shared_gpu_table_verifier_prefill;"),
              std::string::npos)
        << "The shared expert policy should expose the promoted GPU grouped "
           "table route for both CUDA and ROCm.";
    EXPECT_NE(compact_shared.find(
                  "constboolshared_router_q8_reuse_enabled="
                  "(shared_device.is_cuda()&&"
                  "debugEnv().gemm.cuda_moe_reuse_router_q8_hidden)||"
                  "(shared_device.is_rocm()&&"
                  "debugEnv().rocm.moe_reuse_router_q8_hidden);"),
              std::string::npos)
        << "CUDA and ROCm must derive shared-verifier publication ownership "
           "from their symmetric backend reuse policies.";
    EXPECT_NE(compact_shared.find(
                  "if(shared_requires_router_q8_publication)"),
              std::string::npos)
        << "Router Q8 publication must remain optional when deterministic "
           "execution selects standalone grouped quantization.";
    EXPECT_NE(compact_shared.find(
                  "shared_params.force_decode_equivalent_verifier_prefill="
                  "(!shared_gpu_table_verifier_prefill&&"
                  "(!shared_grouped_verifier_prefill&&"
                  "forceDecodeEquivalentMoEVerifier(shared_device)));"),
              std::string::npos)
        << "Decode-equivalent MoE routing must not force the independent GPU "
           "shared expert back onto row-serial verifier replay.";
    EXPECT_EQ(compact_shared.find("forceDecodeEquivalentMoERouting(shared_device)"),
              std::string::npos)
        << "Routing conservatism belongs to the router/routed-expert path only; "
           "recoupling it here reintroduces a large shared-expert replay cost.";

    const auto shared_dependency_section = sliceBetween(
        graph_source,
        "const bool main_verifier_rows =",
        "shared_ffn_last = prefix + \"shared_expert_ffn\";");
    const std::string compact_shared_dependency =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(shared_dependency_section));
    EXPECT_NE(compact_shared_dependency.find(
                  "constboolshared_verifier_owns_branch_local_math="
                  "main_verifier_rows&&(shared_gpu_table_verifier_prefill||"
                  "shared_params.force_decode_equivalent_verifier_prefill||"
                  "canonical_publication_lowering.usesRankBanks());"),
              std::string::npos)
        << "The standalone and canonical rank-bank shared verifier routes own "
           "branch-local storage and must remain parallel with routed expert "
           "execution until their explicit publication join.";
    EXPECT_NE(compact_shared_dependency.find(
                  "if(main_verifier_rows&&!mapped_cuda_retained_m1&&!mapped_post&&"
                  "!shared_verifier_owns_branch_local_math&&"
                  "!ffn_terminal.empty())"),
              std::string::npos)
        << "The retained CUDA program already owns its shared-math edge, and so does a "
           "model's mapped post megakernel, which takes its producers from the service. "
           "Other routes should serialize only when they lack branch-local ownership.";

    const auto canonical_rank_bank_section = sliceBetween(
        graph_source,
        "if (canonical_publication_lowering.usesRankBanks())\n"
        "            {\n"
        "                if (!canonical_route_contributions",
        "/*\n             * Input-parallel prefill shared-expert down rows");
    const std::string compact_canonical_rank_bank =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(canonical_rank_bank_section));
    EXPECT_NE(compact_canonical_rank_bank.find(
                  "createMoESharedExpertRankBankPublish(publish_params)"),
              std::string::npos)
        << "Canonical LocalTP MoE publication must materialize one explicit "
           "shared rank-bank producer stage.";
    EXPECT_NE(compact_canonical_rank_bank.find(
                  "graph.addDependency("
                  "canonical_publication_lowering.rooted_reduce_node,"
                  "publish_name);"),
              std::string::npos)
        << "The rooted collective must wait for the shared rank-bank publisher; "
           "otherwise routed and shared branches race in one payload.";
    EXPECT_NE(compact_canonical_rank_bank.find(
                  "createMoECanonicalPublicationFinalize(finalize_params)"),
              std::string::npos)
        << "The collective root must finalize route and rank banks through the "
           "typed canonical publication stage.";
    EXPECT_NE(compact_canonical_rank_bank.find(
                  "broadcast_params.operation="
                  "TPLocalRootedCollectiveOperation::Broadcast;"),
              std::string::npos)
        << "Canonical publication must broadcast only the final complete MoE row.";
    EXPECT_EQ(compact_canonical_rank_bank.find("createTPAllreduceStage("),
              std::string::npos)
        << "The canonical rank-bank transaction must not recreate either legacy "
           "branch allreduce inside its lowering.";

    const auto independent_shared_collective_section = sliceBetween(
        graph_source,
        "if (shared_expert_requires_tp_allreduce &&",
        "// Stage 5: Combine expert output");
    const std::string compact_independent_shared_collective =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(
            independent_shared_collective_section));
    EXPECT_NE(compact_independent_shared_collective.find(
                  "shared_expert_requires_tp_allreduce&&"
                  "!canonical_publication_lowering.usesRankBanks()"),
              std::string::npos)
        << "The standalone shared allreduce must be structurally unreachable "
           "when canonical rank-bank publication owns the transaction.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, Qwen35GDNAllPositionVerifierBatchesCarryRequestShape)
{
    const auto graph_source = readFile(repoRoot() / "src/v2/models/qwen35/Qwen35Graph.cpp");
    const auto gdn_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.h");
    const auto shortconv_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.h");
    const auto tensor_header = readFile(repoRoot() / "src/v2/tensors/TensorKernels.h");
    const auto gdn_section = sliceBetween(
        graph_source,
        "ComputeGraph Qwen35Graph::buildGDNAttentionGraph(",
        "// Stage 1: Pre-attention RMSNorm");
    const std::string compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(gdn_section));

    EXPECT_EQ(compact.find("throwstd::runtime_error"),
              std::string::npos)
        << "GDN verifier request batches should fail at the backend capability "
           "boundary, not at graph construction.";
    EXPECT_NE(compact.find("resolveMTPMaxTargetQueryRows(config_.mtp)"),
              std::string::npos)
        << "Hybrid/GDN verifier state snapshots must use the resolver's "
           "already-flattened request capacity.";
    EXPECT_EQ(compact.find("resolveMTPMaxTargetQueryRows(config_.mtp)*std::max(1,batch_size)"),
              std::string::npos)
        << "The MTP capacity resolver already includes max_request_batch; "
           "multiplying it again retains batch-squared snapshot storage.";
    EXPECT_NE(gdn_header.find("int request_count = 1"),
              std::string::npos);
    EXPECT_NE(shortconv_header.find("int request_count = 1"),
              std::string::npos);
    EXPECT_NE(tensor_header.find("supportsRequestLiveStateBank"),
              std::string::npos)
        << "Request-batched GDN publication must be guarded by a backend "
           "live-state-bank capability.";
    EXPECT_NE(tensor_header.find("forwardBatchedRequests"),
              std::string::npos)
        << "Short-conv needs a request-batched execution hook, not a scalar loop.";
    EXPECT_NE(tensor_header.find("chunkForwardBatchedRequests"),
              std::string::npos)
        << "GDN recurrence needs a request-batched execution hook, not a scalar loop.";
    EXPECT_NE(graph_source.find("conv_params.request_count = requests"),
              std::string::npos)
        << "Short-conv verifier capture needs the actual request count, including variable draft counts.";
    EXPECT_NE(graph_source.find("rec_params.request_count = requests"),
              std::string::npos)
        << "GDN recurrence verifier capture needs the actual request count, including variable draft counts.";
    EXPECT_NE(graph_source.find("conv_params.requests_without_stride = row_counts != nullptr"),
              std::string::npos)
        << "Short-conv must distinguish packed variable rows from a fixed stride.";
    EXPECT_NE(graph_source.find("rec_params.requests_without_stride = row_counts != nullptr"),
              std::string::npos)
        << "GDN recurrence must distinguish packed variable rows from a fixed stride.";
    EXPECT_NE(graph_source.find("conv_params.request_seq_lens_host = row_counts ? row_counts : sequence_lengths"),
              std::string::npos);
    EXPECT_NE(graph_source.find("rec_params.request_seq_lens_host = row_counts ? row_counts : sequence_lengths"),
              std::string::npos);
    EXPECT_NE(graph_source.find("conv_params.request_seq_len = seq_len"),
              std::string::npos);
    EXPECT_NE(graph_source.find("rec_params.request_seq_len = seq_len"),
              std::string::npos);
}

TEST(Test__GpuWorkspaceAllocationPolicy, VerifierStateBatchRestoreHasHardFailContract)
{
    const auto stage_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/IComputeStage.h");
    const auto tensor_header =
        readFile(repoRoot() / "src/v2/tensors/TensorKernels.h");
    const auto gdn_stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.cpp");
    const auto shortconv_stage_source =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.cpp");

    EXPECT_NE(stage_header.find("restoreVerifierStateCaptureRowsFromDeviceIndices"),
              std::string::npos)
        << "Request-batched verifier-state publication needs a first-class stage API.";
    EXPECT_NE(stage_header.find("This is not equivalent to looping"),
              std::string::npos)
        << "The stage contract must forbid silently looping scalar restore over a shared live state.";
    EXPECT_NE(tensor_header.find("restoreVerifierStateCaptureRowsFromDeviceIndices"),
              std::string::npos)
        << "GDN/short-conv tensor kernels need a backend hook for request-aware live-state banks.";
    EXPECT_NE(tensor_header.find("false is the correct behavior"),
              std::string::npos)
        << "Backend defaults must fail hard until capture layout and live state are request-aware.";
    EXPECT_NE(gdn_stage_source.find("GDNRecurrenceStage::restoreVerifierStateCaptureRowsFromDeviceIndices"),
              std::string::npos)
        << "GDN recurrence needs a stage-level batch restore hook, not an external special case.";
    EXPECT_NE(shortconv_stage_source.find("ShortConv1dStage::restoreVerifierStateCaptureRowsFromDeviceIndices"),
              std::string::npos)
        << "Short-conv needs a stage-level batch restore hook, not an external special case.";
    EXPECT_NE(removeAsciiWhitespace(stripCommentsAndStringLiterals(gdn_stage_source))
                  .find("params_.kernel->restoreVerifierStateCaptureRowsFromDeviceIndices("),
              std::string::npos)
        << "The GDN stage hook should delegate to the backend batch contract.";
    EXPECT_NE(removeAsciiWhitespace(stripCommentsAndStringLiterals(shortconv_stage_source))
                  .find("params_.kernel->restoreVerifierStateCaptureRowsFromDeviceIndices("),
              std::string::npos)
        << "The short-conv stage hook should delegate to the backend batch contract.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, PrefillReplayStagesPreserveCapturedResetState)
{
    const auto attention_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/AttentionComputeStage.h");
    const auto embedding_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/EmbeddingStage.h");
    const auto rope_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/RoPEStage.h");
    const auto kv_append_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/KVCacheAppendStage.h");
    const auto gdn_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/GDNRecurrenceStage.h");
    const auto shortconv_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/ShortConv1dStage.h");
    const auto moe_routing_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoERoutingStage.h");
    const auto moe_expert_header =
        readFile(repoRoot() / "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.h");
    const auto shared_gate_header = sliceBetween(
        moe_expert_header,
        "class SharedExpertGateStage",
        "class MoECanonicalRouteReduceStage");

    const std::vector<std::pair<std::string, std::string>> headers = {
        {"AttentionComputeStage", attention_header},
        {"EmbeddingStage", embedding_header},
        {"RoPEStage", rope_header},
        {"KVCacheAppendStage", kv_append_header},
        {"GDNRecurrenceStage", gdn_header},
        {"ShortConv1dStage", shortconv_header},
        {"MoERoutingStage", moe_routing_header},
    };

    for (const auto &[name, source] : headers)
    {
        EXPECT_NE(source.find("resetSessionStatePreservingCapturedReplay"),
                  std::string::npos)
            << name << " must not fall back to resetSessionState() when a "
            << "Ready bucketed prefill graph is intentionally preserved.";
        EXPECT_NE(source.find("resetSessionStatePreservingLazyInitialization"),
                  std::string::npos)
            << name << " must keep warmup-created resources alive when an "
            << "Initialized bucket is captured after clear_cache().";
    }

    EXPECT_EQ(shared_gate_header.find("hasPrefillReplayParams() const override"),
              std::string::npos)
        << "SharedExpertGateStage consumes device request geometry and owns no host replay state to reset.";

    EXPECT_NE(attention_header.find("must not call resetDynamicState()"),
              std::string::npos)
        << "Attention reset comments should document why captured device-param "
           "storage survives request reset.";
    EXPECT_NE(gdn_header.find("verifier workspace binding while a Ready"),
              std::string::npos)
        << "GDN reset comments should document why captured verifier-state "
           "workspace identities survive request reset.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, MTPCatchupUsesOneGraphLifecycleContext)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    EXPECT_NE(source.find("kMTPDecodeCatchupContext"), std::string::npos)
        << "Accepted shifted-MTP KV catch-up needs a named logical graph lifecycle context.";
    EXPECT_EQ(source.find("\"mtp_decode_sequential_catchup\""), std::string::npos)
        << "Sequential and batched shifted-MTP catch-up must report the same graph lifecycle lane.";
    EXPECT_EQ(source.find("\"mtp_decode_sequential_catchup_device_target\""), std::string::npos)
        << "Device-token shifted-MTP catch-up must not fork graph lifecycle diagnostics.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, LocalTPMoEGroupedOutcomeRequiresTerminalHiddenCheckpoint)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto policy_body = sliceBetween(
        source,
        "const bool grouped_outcome_localtp_shifted_commit_needs_terminal_hidden_checkpoint",
        "if (use_device_publication_without_rollback_checkpoint)");
    const auto compact =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(policy_body));

    EXPECT_NE(compact.find(
                  "grouped_outcome_localtp_shifted_commit_needs_terminal_hidden_checkpoint="
                  "use_grouped_outcome_device_resident_publication_verifier&&"
                  "plan_.usesLocalTP()&&!runner_->supportsMTPShiftedRowReuseFromSidecar();"),
              std::string::npos)
        << "LocalTP MoE grouped-outcome publication must detect when the first "
           "shifted MTP row cannot be reused from the sidecar.";
    const size_t direct_publication_gate =
        compact.find("use_device_publication_without_rollback_checkpoint=");
    ASSERT_NE(direct_publication_gate, std::string::npos);
    const size_t synthesize_gate =
        compact.find("can_synthesize_verifier_base_checkpoint=");
    ASSERT_NE(synthesize_gate, std::string::npos);
    EXPECT_NE(compact.find(
                  "&&!grouped_outcome_localtp_shifted_commit_needs_terminal_hidden_checkpoint&&",
                  direct_publication_gate),
              std::string::npos)
        << "The initial direct-publication checkpoint path must not manufacture "
           "a token-count-only base when the shifted-row commit needs terminal hidden.";
    EXPECT_NE(compact.find(
                  "&&!grouped_outcome_localtp_shifted_commit_needs_terminal_hidden_checkpoint&&",
                  synthesize_gate),
              std::string::npos)
        << "The post-condition verifier-base checkpoint path must not synthesize "
           "a token-count-only base for this lane either.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, LiveCheckpointStorageUsesReusableDomainCorrectPool)
{
    const auto header_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    EXPECT_NE(header_source.find("LiveCheckpointStorageSlot"), std::string::npos);
    EXPECT_NE(header_source.find("live_checkpoint_storage_pool_"), std::string::npos);
    EXPECT_NE(header_source.find("terminal_hidden_host_storage"), std::string::npos);
    EXPECT_NE(header_source.find("terminal_hidden_device_storage"), std::string::npos);
    EXPECT_NE(header_source.find("std::shared_ptr<void> ready_event"),
              std::string::npos)
        << "Every preallocated checkpoint slot must own a reusable event.";
    EXPECT_EQ(header_source.find(
                  "std::shared_ptr<TensorBase> terminal_hidden_device_storage"),
              std::string::npos)
        << "Transient GPU checkpoint slots must not carry TensorBase host mirrors.";

    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto ensure_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::ensureLiveCheckpointStorage(",
        "bool DeviceGraphOrchestrator::acquireLiveCheckpointStorage(");
    EXPECT_NE(ensure_body.find("return acquireLiveCheckpointStorage(handle);"), std::string::npos)
        << "The hot live-checkpoint path must acquire one reusable domain-correct slot.";
    EXPECT_EQ(ensure_body.find("allocateDeviceByteStorage("), std::string::npos)
        << "Per-step checkpoint device allocation regresses CUDA MoE MTP decode.";

    const auto acquire_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::acquireLiveCheckpointStorage(",
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixCheckpoint(");
    const auto initialize_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::initializeLiveCheckpointStoragePool()",
        "bool DeviceGraphOrchestrator::acquireLiveCheckpointStorage(");
    const auto arena_initialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::initializeInferenceStateFromArena(",
        "bool DeviceGraphOrchestrator::initializeKVCaches(");
    EXPECT_NE(acquire_body.find("hybrid_host_storage.use_count() == 1"), std::string::npos)
        << "Pool slots must not be reused while a PrefixStateSnapshot still owns host payload storage.";
    EXPECT_NE(acquire_body.find("hybrid_device_storage.use_count() == 1"), std::string::npos)
        << "Pool slots must not be reused while a PrefixStateSnapshot still owns device payload storage.";
    EXPECT_NE(acquire_body.find("terminal_hidden_device_storage.use_count() == 1"),
              std::string::npos)
        << "A snapshot-owned terminal row must exclude its storage slot from reuse.";
    EXPECT_NE(acquire_body.find("ready_event.use_count() == 1"),
              std::string::npos)
        << "A retained completion proof must exclude its storage slot from reuse.";
    EXPECT_NE(acquire_body.find("allocatePureDeviceStorage("), std::string::npos);
    EXPECT_EQ(acquire_body.find("allocateDeviceByteStorage("), std::string::npos);
    EXPECT_NE(acquire_body.find("live_prefix_checkpoint_storage_pool_hits"), std::string::npos);
    EXPECT_NE(acquire_body.find("live_prefix_checkpoint_storage_pool_misses"), std::string::npos);
    EXPECT_NE(initialize_body.find("kMTPConcurrentLiveCheckpointSets"),
              std::string::npos)
        << "Runtime preallocation must consume the shared checkpoint lifetime policy.";
    EXPECT_NE(initialize_body.find("payload_layouts_per_checkpoint"),
              std::string::npos)
        << "Each retained checkpoint must reserve only payload layouts used by capture.";
    EXPECT_NE(initialize_body.find("shifted_layout.includes_hybrid_state"),
              std::string::npos)
        << "Full-attention shifted caches must not consume recurrent payload slots.";
    EXPECT_EQ(initialize_body.find("checkpoint_handles_per_snapshot"),
              std::string::npos)
        << "The pool must not count every shifted cache as a large payload owner.";
    EXPECT_NE(initialize_body.find("reservations.push_back(std::move(handle))"),
              std::string::npos)
        << "Prewarming must retain each reservation so acquisition creates distinct slots.";
    EXPECT_NE(initialize_body.find(
                  "live_checkpoint_storage_pool_initialized_ = true"),
              std::string::npos);
    EXPECT_NE(acquire_body.find(
                  "live_checkpoint_storage_pool_initialized_"),
              std::string::npos)
        << "Runtime checkpoint pool exhaustion must fail instead of allocating.";
    EXPECT_NE(acquire_body.find("allocatePersistentDeviceEvent("),
              std::string::npos)
        << "Reusable checkpoint events must be created only while the pool is initialized.";
    EXPECT_NE(arena_initialization_body.find(
                  "initializeLiveCheckpointStoragePool()"),
              std::string::npos)
        << "Checkpoint storage must be allocated before the first inference request.";

    const auto checkpoint_body = sliceBetween(
        source,
        "PrefixStateSnapshot DeviceGraphOrchestrator::captureLivePrefixCheckpoint(",
        "bool DeviceGraphOrchestrator::restoreLivePrefixState(");
    EXPECT_EQ(checkpoint_body.find("captureLivePrefixState("), std::string::npos)
        << "The production transaction checkpoint must never switch to the host payload path.";
    EXPECT_EQ(checkpoint_body.find("live_prefix_checkpoint_payload_required"),
              std::string::npos)
        << "Headroom is an admission invariant, not a reason to change checkpoint architecture.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, QuantizedEmbeddingHasOnePlannedGPURepresentation)
{
    const auto weight_manager_source =
        readFile(repoRoot() / "src/v2/loaders/WeightManager.cpp");
    const auto frozen_non_gemm_body = sliceBetween(
        weight_manager_source,
        "bool WeightManager::uploadFrozenNonGemmWeights(",
        "bool WeightManager::uploadNonGemmWeights(");
    const auto embedding_branch =
        frozen_non_gemm_body.find(
            "binding.identity.role == WeightRole::Embedding");
    const auto prepared_call =
        frozen_non_gemm_body.find("store->prepareEmbedding(");
    const auto raw_upload =
        frozen_non_gemm_body.find(
            "TransferEngine::instance().upload(");

    ASSERT_NE(embedding_branch, std::string::npos);
    ASSERT_NE(prepared_call, std::string::npos);
    ASSERT_NE(raw_upload, std::string::npos);
    EXPECT_LT(embedding_branch, prepared_call);
    EXPECT_LT(prepared_call, raw_upload)
        << "Quantized embeddings must exit through preparation before the generic raw upload.";
    const auto branch_end = frozen_non_gemm_body.find(
        "TensorBase *tensor = binding.tensor;", embedding_branch);
    ASSERT_NE(branch_end, std::string::npos);
    const auto native_embedding_body = stripCommentsAndStringLiterals(
        frozen_non_gemm_body.substr(embedding_branch, branch_end - embedding_branch));
    const auto adopt = native_embedding_body.find("store->adoptPreparedEmbeddingForBinding(");
    const auto prepare = native_embedding_body.find("store->prepareEmbedding(");
    const auto publish = native_embedding_body.find("markPrepState(");
    ASSERT_NE(adopt, std::string::npos);
    ASSERT_NE(prepare, std::string::npos);
    ASSERT_NE(publish, std::string::npos);
    EXPECT_LT(adopt, prepare);
    EXPECT_LT(prepare, publish);
    EXPECT_TRUE(std::regex_search(
        native_embedding_body,
        std::regex(R"(if\s*\(\s*!store->adoptPreparedEmbeddingForBinding\s*\()")))
        << "Prepare native backing only when exact store adoption did not succeed.";
    EXPECT_NE(native_embedding_body.find("prepared_binding.slice.row_start"), std::string::npos);
    EXPECT_NE(native_embedding_body.find("prepared_binding.slice.source_rows"), std::string::npos);
    EXPECT_TRUE(std::regex_search(
        native_embedding_body,
        std::regex(R"(store->prepareEmbedding\s*\([\s\S]*vocab_offset\s*,\s*total_vocab\s*,\s*persistent_owner\s*\))")))
        << "The prepared store must retain the exact vocabulary slice and canonical owner.";
    EXPECT_TRUE(std::regex_search(
        native_embedding_body,
        std::regex(R"(markPrepState\s*\(\s*name\s*,\s*target_device\s*,\s*WeightPrepState::READY\s*,)")))
        << "Native embedding preparation must publish READY before leaving its branch.";
    EXPECT_TRUE(std::regex_search(
        native_embedding_body,
        std::regex(R"(\+\+uploaded_count;\s*continue;\s*\}\s*$)")))
        << "A prepared embedding must leave before raw tensor upload or pointer deduplication.";
    EXPECT_EQ(native_embedding_body.find("TransferEngine::instance().upload("), std::string::npos)
        << "The prepared embedding branch must not create a duplicate raw GPU allocation.";

    const auto orchestrator_source =
        readFile(
            repoRoot() /
            "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto initialization_body = sliceBetween(
        orchestrator_source,
        "void DeviceGraphOrchestrator::initializePreparedWeightStore(",
        "bool DeviceGraphOrchestrator::prepareMTPMoEExpertSlabs(");
    EXPECT_EQ(
        initialization_body.find(
            "prepared_weight_store_->prepareEmbedding("),
        std::string::npos)
        << "Graph construction must not allocate planner-invisible embedding storage.";
    EXPECT_NE(
        initialization_body.find(
            "without a prepared device handle"),
        std::string::npos)
        << "A missing prepared GPU embedding is a fatal lifecycle violation.";
}

/**
 * @brief Guards first-request ownership of persistent MTP sampling history.
 *
 * A fresh GPU runner may enter prefill and verifier execution without a
 * request-boundary reset.  The generated-token histogram therefore has to be
 * initialized and event-published during runner construction; merely allocating
 * its arena address leaves host-authoritative zeroes and makes graph input
 * admission fail on the first request.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     PersistentMTPGeneratedTokenHistoryIsPublishedBeforeFirstRequest)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto initialization_body = removeAsciiWhitespace(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::initializeInferenceStateFromArena(",
        "bool DeviceGraphOrchestrator::initializeKVCaches("));
    const auto publication_body = removeAsciiWhitespace(sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::zeroAndPublishGenerationSamplingInputsOnStream(",
        "bool DeviceGraphOrchestrator::materializePendingMTPVerifierInputTokensOnDevice("));
    const auto reset_body = removeAsciiWhitespace(sliceBetween(
        header,
        "void resetInferenceState(",
        "void clear_cache() override"));

    EXPECT_NE(
        initialization_body.find(
            "explicitGPUStreamForOperation(\"initialize_generation_persistent_state\")"),
        std::string::npos)
        << "Fresh GPU runners need one explicit persistent-state initialization stream.";
    EXPECT_NE(
        initialization_body.find(
            "zeroAndPublishGenerationSamplingInputsOnStream("),
        std::string::npos)
        << "Construction must publish initialized histogram bytes before the first request.";
    EXPECT_NE(
        initialization_body.find("initializeAndPublishDeviceGenerationStorageOnStream("),
        std::string::npos)
        << "Ordinary and speculative generation initialize the same resident controller owner.";
    EXPECT_NE(publication_body.find("backend->memset("), std::string::npos)
        << "The histogram must be initialized directly on its owning GPU.";
    EXPECT_NE(
        publication_body.find("publishPreparedArenaGraphInput("),
        std::string::npos)
        << "The zero-fill must publish its exact producer event to BufferArena.";
    EXPECT_EQ(publication_body.find("copyToDevice("), std::string::npos)
        << "Persistent MTP history initialization must not round-trip through a host mirror.";
    EXPECT_EQ(publication_body.find("synchronize"), std::string::npos)
        << "Initialization ordering is an event edge, never a stream or device synchronization.";
    EXPECT_NE(
        reset_body.find(
            "zeroAndPublishGenerationSamplingInputsOnStream(reset_transaction.executionStream(),reset_reason)"),
        std::string::npos)
        << "Request reset and construction must use the same ownership boundary.";
}

TEST(Test__GpuWorkspaceAllocationPolicy, LiveCheckpointPublicationFailureIsFatal)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordLivePrefixCheckpointReady(",
        "bool DeviceGraphOrchestrator::waitForSnapshotReady(");
    const auto compact_record =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(record_body));

    EXPECT_NE(compact_record.find("std::terminate();"), std::string::npos)
        << "Post-submit checkpoint publication failure cannot release in-flight storage.";
    EXPECT_EQ(compact_record.find("synchronizeStream("), std::string::npos)
        << "Live checkpoint publication must never switch to a stream-sync fallback.";
}

/**
 * @brief Prevent live KV eviction from rebuilding a host metadata mirror.
 *
 * Ordinary and TurboQuant caches share the same canonical device metadata
 * helper. Every production eviction wrapper must call that helper directly and
 * must not observe head/count values or wait for the stream on the host.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GpuKVEvictionIsDeviceOwnedForOrdinaryAndTurboQuantCaches)
{
    const auto root = repoRoot();
    const auto cuda_cache = readFile(
        root / "src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu");
    const auto cuda_tq = readFile(
        root / "src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.cu");
    const auto rocm_cache = readFile(
        root / "src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp");
    const auto rocm_tq = readFile(
        root / "src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip");

    const std::array<std::pair<std::string, std::string>, 4> methods = {
        std::pair{
            sliceBetween(
                cuda_cache,
                "void CUDARingKVCache<Precision>::evict_oldest(",
                "void CUDARingKVCache<Precision>::evict_oldest_layer("),
            "CUDA ordinary"},
        std::pair{
            sliceBetween(
                cuda_tq,
                "void CUDARingKVCacheTQ::evict_oldest(",
                "} // namespace llaminar2"),
            "CUDA TurboQuant"},
        std::pair{
            sliceBetween(
                rocm_cache,
                "void ROCmRingKVCache<Precision>::evict_oldest(",
                "void ROCmRingKVCache<Precision>::evict_oldest_layer("),
            "ROCm ordinary"},
        std::pair{
            sliceBetween(
                rocm_tq,
                "void ROCmRingKVCacheTQ::evict_oldest(",
                "// =========================================================================\n"
                "    // Factory function"),
            "ROCm TurboQuant"},
    };

    for (const auto &[method, label] : methods)
    {
        const auto executable =
            removeAsciiWhitespace(stripCommentsAndStringLiterals(method));
        EXPECT_NE(
            executable.find("evictOldestDeviceSequenceState("),
            std::string::npos)
            << label << " eviction must launch the canonical device mutation.";
        EXPECT_EQ(
            executable.find("observeDeviceSequenceState("),
            std::string::npos)
            << label << " eviction must never download live ring metadata.";
        EXPECT_EQ(
            executable.find("StreamSynchronize("),
            std::string::npos)
            << label << " eviction must never block the host.";
        EXPECT_EQ(
            executable.find("synchronizeStream("),
            std::string::npos)
            << label << " eviction must never hide a backend stream wait.";
    }
}

TEST(Test__GpuWorkspaceAllocationPolicy, OrchestrationSnapshotsExposeTensorParallelSemanticViews)
{
    const auto header =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.h");
    const auto source =
        readFile(repoRoot() / "src/v2/execution/runner/OrchestrationRunner.cpp");

    EXPECT_NE(header.find("snapshot_combined_cache_"), std::string::npos)
        << "OrchestrationRunner must own TP-combined snapshot storage so getSnapshot() "
        << "can return a stable semantic view instead of a child-runner pointer.";
    EXPECT_NE(header.find("local-TP topology details"), std::string::npos)
        << "The snapshot cache member should document why topology-specific TP "
        << "assembly is hidden behind IOrchestrationRunner.";

    const auto get_snapshot_body = sliceBetween(
        source,
        "const float *OrchestrationRunner::getSnapshot(",
        "std::vector<std::string> OrchestrationRunner::getSnapshotKeys()");
    EXPECT_NE(get_snapshot_body.find("dynamic_cast<const RankOrchestrator *>"), std::string::npos)
        << "A RankOrchestrator-backed orchestration runner must publish TP-aware snapshots.";
    EXPECT_NE(get_snapshot_body.find("rank->getTPSnapshot(key)"), std::string::npos)
        << "Snapshot reads must use RankOrchestrator's sharding metadata instead of "
        << "returning only the primary participant snapshot.";
    EXPECT_NE(get_snapshot_body.find("snapshot_combined_cache_[key]"), std::string::npos)
        << "Combined snapshot data must live beyond the temporary TPSnapshot object.";

    const auto enable_body = sliceBetween(
        source,
        "void OrchestrationRunner::enableSnapshotCapture(",
        "void OrchestrationRunner::setSnapshotCaptureFilter(");
    const auto disable_body = sliceBetween(
        source,
        "void OrchestrationRunner::disableSnapshotCapture(",
        "void OrchestrationRunner::clearSnapshots()");
    const auto clear_body = sliceBetween(
        source,
        "void OrchestrationRunner::clearSnapshots()",
        "const float *OrchestrationRunner::getSnapshot(");
    EXPECT_NE(enable_body.find("snapshot_combined_cache_.clear()"), std::string::npos);
    EXPECT_NE(disable_body.find("snapshot_combined_cache_.clear()"), std::string::npos);
    EXPECT_NE(clear_body.find("snapshot_combined_cache_.clear()"), std::string::npos);
}

/**
 * @brief Cached GPU graph snapshots must be owned by the captured graph class.
 *
 * Stage names such as `embedding` repeat across serial, grouped-verifier, and
 * prefill graph geometries. A DeviceGraphExecutor-wide map keyed by stage name
 * therefore lets one graph poison another graph's immutable capture descriptor.
 * Keep both decode segment caches and monolithic prefill caches as explicit
 * manifest owners, and forbid the retired executor-wide maps from returning.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, CachedGraphSnapshotsHavePerGraphOwners)
{
    const auto root = repoRoot();
    const std::string executor_header =
        readFile(root /
                 "src/v2/execution/local_execution/graph/DeviceGraphExecutor.h");
    const std::string forward_types =
        readFile(root /
                 "src/v2/execution/local_execution/engine/ForwardGraphTypes.h");
    const std::string capture_source =
        readFile(root /
                 "src/v2/execution/local_execution/graph/"
                 "DeviceGraphExecutor_GraphCapture.cpp");

    EXPECT_NE(
        executor_header.find(
            "GraphSnapshotManifest snapshot_manifest;"),
        std::string::npos)
        << "GraphSegmentCache must intrinsically own its decode snapshot manifest.";
    EXPECT_NE(
        forward_types.find(
            "DeviceGraphExecutor::GraphSnapshotManifest snapshot_manifest;"),
        std::string::npos)
        << "ForwardGraphCache must own the manifest used by monolithic prefill.";

    EXPECT_EQ(
        executor_header.find("graph_snapshot_copies_"),
        std::string::npos)
        << "The process-wide stage-name snapshot map must remain retired.";
    EXPECT_EQ(
        executor_header.find("graph_snapshot_outputless_stages_"),
        std::string::npos)
        << "Outputless stage metadata belongs to the same graph-owned manifest.";

    const std::string cached_replay = sliceBetween(
        capture_source,
        "bool DeviceGraphExecutor::executeWithCachedGraphReplay(",
        "} // namespace llaminar2");
    const std::string compact_cached_replay =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(cached_replay));
    EXPECT_NE(
        cached_replay.find("segment_cache.snapshot_manifest"),
        std::string::npos)
        << "Cached capture and replay must resolve the manifest from their exact segment cache.";
    EXPECT_NE(
        compact_cached_replay.find("prepare_graph_snapshot_manifest"),
        std::string::npos)
        << "Capture must prepare and bind the graph-owned snapshot manifest "
           "before that same manifest records and publishes snapshots.";
    EXPECT_EQ(compact_cached_replay.find("runStages("), std::string::npos)
        << "Snapshot manifests must not require eager model execution before capture.";
    EXPECT_EQ(
        cached_replay.find("transient_snapshot_manifest_"),
        std::string::npos)
        << "Cached graph execution must never fall through to the uncached eager manifest.";
}

/**
 * @brief Locks prefix archive DMA behind a preflighted event ownership edge.
 *
 * A prefix block owns pinned RAM and may also own a device-hot allocation.
 * Event creation after the first asynchronous copy leaves no safe recovery
 * path if allocation fails. Device-hot promotion now reports a typed lease
 * result rather than a boolean, so this source-level policy test deliberately
 * anchors on the method name while making the required ordering explicit and
 * forbidding exceptional stream synchronization.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, PrefixArchiveReadinessIsPreflightedAndNeverSyncsOnFailure)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto prepare_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::preparePrefixArchivePayloadReady(",
        "bool DeviceGraphOrchestrator::recordPrefixArchivePayloadReady(");
    const auto record_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::recordPrefixArchivePayloadReady(",
        "DeviceGraphOrchestrator::promotePrefixBlockToDeviceHotForRestore(");
    const auto promotion_body = sliceBetween(
        source,
        "DeviceGraphOrchestrator::promotePrefixBlockToDeviceHotForRestore(",
        "bool DeviceGraphOrchestrator::ensurePrefixCacheReady()");
    const auto harvest_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::harvestPrefix(",
        "bool DeviceGraphOrchestrator::ensureLiveCheckpointStorage(");

    const auto compact_prepare =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(prepare_body));
    const auto compact_record =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(record_body));
    const auto compact_promotion =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(promotion_body));
    const auto compact_harvest =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(harvest_body));

    EXPECT_NE(compact_prepare.find("backend->createEvent("), std::string::npos);
    EXPECT_NE(compact_prepare.find("payload_readiness->prepare("), std::string::npos);
    expectNeedleBefore(
        compact_record,
        "backend->recordEvent(",
        "payload_readiness->publishRecorded()",
        "The completion event must be recorded before it becomes consumable.");
    EXPECT_NE(compact_record.find("std::terminate();"), std::string::npos)
        << "A post-submit event failure cannot safely return to ordinary cleanup.";
    EXPECT_EQ(compact_record.find("synchronizeStream("), std::string::npos)
        << "Event publication failure must not switch to a stream-sync fallback.";

    expectNeedleBefore(
        compact_promotion,
        "preparePrefixArchivePayloadReady(",
        "backend->hostToDeviceOnStream(",
        "Device-hot promotion must allocate its event before the first H2D.");
    expectNeedleBefore(
        compact_harvest,
        "preparePrefixArchivePayloadReady(&handle,stream,",
        "prefix_backend->deviceToHostOnStream(",
        "RAM archive event preparation must precede every D2H.");
    expectNeedleBefore(
        compact_harvest,
        "preparePrefixArchivePayloadReady(&device_hot_handle,stream,",
        "prefix_backend->deviceCopyAsync(",
        "Device-hot archive event preparation must precede every D2D.");
}

/**
 * @brief Locks every GPU logits host read behind the typed host bridge.
 *
 * A metadata-only LogitsLocalInfo view does not own graph completion ordering.
 * This policy guard prevents direct tensor downloads and prevents TP gather
 * code from silently returning to non-consuming views or guessed streams.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, GPUHostLogitsPublicationUsesTypedObservationBridge)
{
    const auto orchestrator_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto orchestrator_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto runner_header =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto gatherer_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/LogitsGatherer.cpp");
    const auto rank_source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");

    const auto bridge_body = sliceBetween(
        orchestrator_source,
        "void *DeviceGraphOrchestrator::prepareLogitsHostObservation(",
        "const float *DeviceGraphOrchestrator::publishLogitsTensorToHost(");
    const auto main_accessor = sliceBetween(
        orchestrator_source,
        "const float *DeviceGraphOrchestrator::logits() const",
        "bool DeviceGraphOrchestrator::forwardMTP(");
    const auto mtp_accessor = sliceBetween(
        orchestrator_source,
        "const float *DeviceGraphOrchestrator::mtpLogits() const",
        "bool DeviceGraphOrchestrator::setComputeAllPositionLogits(");
    const auto verifier_accessor = sliceBetween(
        orchestrator_source,
        "const float *DeviceGraphOrchestrator::getAllPositionLogits() const",
        "std::string DeviceGraphOrchestrator::mtpDecodeUnsupportedReason() const");

    const auto compact_bridge =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(bridge_body));
    const auto compact_main =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(main_accessor));
    const auto compact_mtp =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(mtp_accessor));
    const auto compact_verifier =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(verifier_accessor));
    const auto compact_orchestrator_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(orchestrator_header));
    const auto compact_runner_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(runner_header));
    const auto compact_gatherer =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(gatherer_source));
    const auto compact_rank =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(rank_source));

    EXPECT_NE(compact_bridge.find("explicitGPUStreamForOperation("), std::string::npos);
    EXPECT_NE(compact_bridge.find("waitForForwardGraphOutputReady("), std::string::npos);
    EXPECT_NE(compact_bridge.find("waitForPendingLogitsStreamForObservation("), std::string::npos);
    EXPECT_NE(compact_bridge.find("waitForPendingAllPositionVerifierStateReadyForObservation("),
              std::string::npos);
    EXPECT_EQ(compact_bridge.find("waitForPendingLogitsStream("), std::string::npos);
    EXPECT_NE(compact_bridge.find("DeviceTimelineRole::HostResultBridge"), std::string::npos);

    EXPECT_NE(compact_main.find("publishLogitsTensorToHost("), std::string::npos);
    EXPECT_NE(compact_mtp.find("publishLogitsTensorToHost("), std::string::npos);
    EXPECT_NE(compact_verifier.find("publishLogitsTensorToHost("), std::string::npos);
    EXPECT_EQ(compact_main.find("fp32_data("), std::string::npos);
    EXPECT_EQ(compact_mtp.find("fp32_data("), std::string::npos);
    EXPECT_EQ(compact_verifier.find("fp32_data("), std::string::npos);

    EXPECT_NE(
        compact_runner_header.find("consumeLogitsLocalInfoForHostGather()"),
        std::string::npos);
    EXPECT_NE(
        compact_runner_header.find("consumeMTPLogitsLocalInfoForHostGather()"),
        std::string::npos);
    EXPECT_NE(
        compact_runner_header.find("consumeAllPositionLogitsLocalInfoForHostGather()"),
        std::string::npos);
    EXPECT_NE(
        compact_orchestrator_header.find("HostLogitsSurface::Main"),
        std::string::npos);
    EXPECT_NE(
        compact_orchestrator_header.find("HostLogitsSurface::MTPSidecar"),
        std::string::npos);
    EXPECT_NE(
        compact_orchestrator_header.find("HostLogitsSurface::AllPositionVerifier"),
        std::string::npos);

    EXPECT_NE(
        compact_gatherer.find("consumeLogitsLocalInfoForHostGather()"),
        std::string::npos);
    EXPECT_NE(
        compact_gatherer.find("if(!info.stream)"),
        std::string::npos);
    EXPECT_NE(
        compact_rank.find("consumeMTPLogitsLocalInfoForHostGather()"),
        std::string::npos);
    EXPECT_NE(
        compact_rank.find("consumeAllPositionLogitsLocalInfoForHostGather()"),
        std::string::npos);
}

/**
 * @brief Keep read-only verifier sampling from stealing producer readiness.
 *
 * The grouped verifier may be sampled on device and then surfaced to the host
 * for parity diagnostics or result gathering. Both operations are observers.
 * The transaction boundary, not the first observer, owns invalidation of the
 * request-scoped stream token.
 */
TEST(Test__GpuWorkspaceAllocationPolicy, AllPositionGreedyObserversPreserveProducerHandoff)
{
    const auto source =
        readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto single_sample = sliceBetween(
        source,
        "int DeviceGraphOrchestrator::sampleGreedyFromAllPositionLogitsOnDevice(",
        "bool DeviceGraphOrchestrator::sampleGreedyFromAllPositionLogitsOnDeviceRows(");
    const auto batched_sample = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::sampleGreedyFromAllPositionLogitsOnDeviceRows(",
        "bool DeviceGraphOrchestrator::verifyGreedyAllPositionBatchOutcomeOnDeviceResident(");

    const auto compact_single =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(single_sample));
    const auto compact_batched =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(batched_sample));

    EXPECT_NE(compact_single.find(
                  "peekPendingLogitsStream("
                  "PendingLogitsStreamRole::AllPositionVerifier)"),
              std::string::npos);
    EXPECT_NE(compact_batched.find(
                  "peekPendingLogitsStream("
                  "PendingLogitsStreamRole::AllPositionVerifier)"),
              std::string::npos);
    EXPECT_EQ(compact_single.find("consumePendingLogitsStream("),
              std::string::npos);
    EXPECT_EQ(compact_batched.find("consumePendingLogitsStream("),
              std::string::npos);
    EXPECT_EQ(compact_single.find("clearPendingLogitsStream("),
              std::string::npos);
}

/**
 * @brief Eager forward-family declarations must retire their final event edge.
 *
 * Each forward graph build publishes device state. Intermediate declaration
 * edges are consumed before the next participant is built, so this source
 * contract protects the easy-to-miss terminal edge after the final participant.
 * Runtime graph construction must begin with unambiguous event ownership.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ForwardWorkspaceFamilyManifestClosesFinalDeviceStatePublication)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto materialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(");
    const auto compact =
        removeAsciiWhitespace(materialization_body);

    const std::string terminal_wait =
        "waitForPendingGraphBuildDeviceStateReady("
        "main_graph_build_device_state_ready_,"
        "publication_stream,"
        "DeviceTimelineRole::MainForwardGraph,"
        "\"forward_workspace_family_manifest_complete\")";
    ASSERT_NE(compact.find(terminal_wait), std::string::npos)
        << "The manifest must consume its final forward-build publication on "
           "the exact publication stream";

    expectNeedleBefore(
        materialization_body,
        "\"forward_workspace_family_manifest_complete\"",
        "buildMTPWorkspaceFamilyManifest(",
        "The forward publication must be retired before another graph-family "
        "manifest can publish device state");
}

/**
 * @brief The eager family manifest must include the live MTP condition graph.
 *
 * A condition graph has a role-specific GDN/short-conv namespace and consumes
 * durable device token, position, and sequence-length rows. Omitting that exact
 * participant lets first use discover new workspace names after addresses have
 * already been published to captured sibling graphs.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     ForwardWorkspaceFamilyManifestDeclaresMTPConditionParticipant)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto materialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(");
    const auto compact =
        removeAsciiWhitespace(
            stripCommentsAndStringLiterals(materialization_body));

    EXPECT_NE(
        compact.find(
            "ScopedLiveMTPRequestBatchConditionPolicycondition_scope("
            "graph_builder_.get(),&live_mtp_request_batch_condition_,true)"),
        std::string::npos)
        << "Manifest construction must use the typed RAII policy transition so "
           "the builder and orchestrator flag cannot diverge.";
    EXPECT_NE(compact.find("if(!condition_scope.ready())"),
              std::string::npos);
    EXPECT_EQ(compact.find("builder->setLiveMTPRequestBatchCondition(true)"),
              std::string::npos)
        << "Callers must not open-code half of the paired condition-policy transition.";
    EXPECT_NE(
        compact.find(
            "condition_input.token_ids_device="
            "logical_state.next_condition_tokens_device;"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "condition_input.position_ids_device="
            "logical_state.target_cached_tokens_device;"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "condition_input.sequence_lengths_device="
            "logical_state.target_cached_tokens_device;"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "WorkspaceGraphParticipantRole::MTPCondition"),
        std::string::npos);
}

/**
 * @brief Bucket graph declarations bind the permanent request-length owner.
 *
 * Request admission publishes values only when a request exists, while graph
 * family declaration necessarily happens earlier.  This guard prevents future
 * code from treating runtime value readiness as pointer lifetime and restoring
 * a host scalar solely to make the bucket graph declarable.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     BucketPrefillManifestBindsPersistentDeviceRequestLengthOwner)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto materialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(");
    const auto bucket_participant = sliceBetween(
        materialization_body,
        "ForwardInput bucket_input = input;",
        "forward_workspace_family_maximum_prefill_bucket");
    const auto compact = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(bucket_participant));

    EXPECT_NE(
        compact.find(
            "if(!request_sequence_lengths_dev_||"
            "request_sequence_lengths_capacity_<1)"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "bucket_input.sequence_lengths_device="
            "static_cast<constint32_t*>(request_sequence_lengths_dev_);"),
        std::string::npos);
    EXPECT_EQ(compact.find("request_sequence_lengths_active_count_"),
              std::string::npos)
        << "Graph declaration authenticates the permanent address, not whether "
           "a runtime request has populated it yet.";
}

/**
 * @brief Maximum-prefill declaration uses the same durable row owner.
 *
 * The unbucketed maximum-shape participant is also constructed before request
 * admission. Diagnostic terminal-row selectors and any future graph-native
 * padded-row consumer must therefore capture the permanent arena address, not
 * depend on a host length or on the row already containing request data.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MaximumPrefillManifestBindsPersistentDeviceRequestLengthOwner)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto materialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(");
    const auto maximum_prefill_participant = sliceBetween(
        materialization_body,
        "ForwardInput maximum_prefill_input = input;",
        "forward_workspace_family_maximum_prefill");
    const auto compact = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(maximum_prefill_participant));

    EXPECT_NE(
        compact.find(
            "if(!request_token_ids_dev_||"
            "!request_position_ids_dev_||"
            "!request_sequence_lengths_dev_||"
            "request_sequence_lengths_capacity_<batch_size)"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "maximum_prefill_input.token_ids_device="
            "request_token_ids_dev_;"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "maximum_prefill_input.position_ids_device="
            "request_position_ids_dev_;"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "maximum_prefill_input.sequence_lengths_device="
            "static_cast<constint32_t*>(request_sequence_lengths_dev_);"),
        std::string::npos);
    EXPECT_NE(
        compact.find(
            "bindShiftedMTPPrefillTransaction("
            "maximum_prefill_input,batch_size,"
            "ShiftedMTPPrefillGraphBinding::Purpose::"
            "WorkspaceFamilyDeclaration)"),
        std::string::npos)
        << "The maximum prefill participant must include the same integrated "
           "MTP subgraph whose workspace will be used by live prefill.";
    EXPECT_EQ(compact.find("request_sequence_lengths_active_count_"),
              std::string::npos)
        << "The manifest owns a stable address before any request publishes "
           "its length value.";
}

/**
 * @brief Grouped verifier graphs bind one participant-local geometry owner.
 *
 * LocalTP participants cannot borrow another device's request lengths, and the
 * prefill admission row describes prompt geometry rather than verifier padding.
 * The family manifest must therefore capture the dedicated arena row while the
 * replay prelude fills it from the same device valid-row metadata that selects
 * compact logits.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GroupedVerifierManifestBindsDeviceDerivedRequestLengths)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto materialization_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "ExpertTransferResult DeviceGraphOrchestrator::transferExpertWeights(");
    const auto grouped_participant = sliceBetween(
        materialization_body,
        "ForwardInput grouped_input = groupedVerifierWorkspaceInput(",
        "forward_workspace_family_grouped_verifier");
    const auto compact_grouped = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(grouped_participant));

    EXPECT_NE(
        compact_grouped.find("if(state_.device_id.is_gpu())"),
        std::string::npos)
        << "Persistent device rows are the GPU authority, not a requirement "
           "that may leak into CPU workspace discovery.";
    EXPECT_NE(
        compact_grouped.find(
            "grouped_input.sequence_lengths_device="
            "static_cast<constint32_t*>("
            "mtp_verifier_request_lengths_dev_);"),
        std::string::npos)
        << "The captured grouped graph must bind its own permanent length row.";
    EXPECT_NE(
        compact_grouped.find(
            "grouped_input.token_ids="
            "grouped_verifier_tokens.data();"),
        std::string::npos)
        << "CPU grouped-verifier declarations must retain their canonical "
           "host token authority.";
    EXPECT_NE(
        compact_grouped.find(
            "grouped_input.position_ids="
            "grouped_verifier_positions.data();"),
        std::string::npos)
        << "CPU grouped-verifier declarations must retain their canonical "
           "host position authority.";
    EXPECT_NE(
        compact_grouped.find(
            "grouped_input.sequence_lengths="
            "&grouped_verifier_request_lengths;"),
        std::string::npos)
        << "Batched CPU grouped-verifier declarations must carry the same "
           "host ragged-row contract as production execution.";

    const auto metadata_prelude = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
        "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(");
    const auto compact_prelude = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(metadata_prelude));
    const auto preparation_stage = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(readFile(
            repoRoot() /
            "src/v2/execution/compute_stages/stages/MTPVerifierPreparationStage.cpp")));
    EXPECT_NE(
        preparation_stage.find("enqueuePrepareMTPVerifierGeometry("),
        std::string::npos);
    EXPECT_EQ(
        compact_prelude.find("enqueuePrepareMTPVerifierGeometry("),
        std::string::npos)
        << "Geometry publication must not remain a loose pre-replay launch.";
    EXPECT_NE(
        compact_prelude.find("executeMTPVerifierPreparationCaptured("),
        std::string::npos);
    EXPECT_NE(
        compact_prelude.find("ptrs.verifier_logit_rows"),
        std::string::npos)
        << "Ragged recurrent masks must derive from the exact compact-row publication.";
    EXPECT_NE(
        compact_prelude.find("mtp_verifier_request_lengths_dev_"),
        std::string::npos);
    EXPECT_EQ(compact_prelude.find("hostToDevice"), std::string::npos)
        << "Grouped request lengths must not add a host metadata transfer.";
    EXPECT_EQ(compact_prelude.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(compact_prelude.find("synchronizeDevice("), std::string::npos);
}

/**
 * @brief Typed GPU MTP logits must resolve preplanned arena storage first.
 *
 * The generic all-position diagnostics path may still materialize a
 * row-specific tensor, but grouped verifier and condition execution must return
 * from the prepared-owner branch before that allocation site is reachable.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     TypedGPUMTPLogitsCannotReachDynamicTensorAllocation)
{
    const auto source = readFile(
        repoRoot() /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto forward_body = sliceBetween(
        source,
        "bool DeviceGraphOrchestrator::bindAllPositionLogitsOutputs(",
        "void DeviceGraphOrchestrator::releaseBuffers()");

    expectNeedleBefore(
        forward_body,
        "if (typed_gpu_mtp_logits)",
        "tensor_factory_->createFP32(",
        "Typed GPU MTP logits must resolve arena-owned capacity before the "
        "generic row-specific allocation path");
    EXPECT_NE(
        forward_body.find(
            "auto prepared = preplannedMTPLogitsBuffer("),
        std::string::npos);
    EXPECT_NE(
        forward_body.find(
            "if (!prepared)"),
        std::string::npos);
    EXPECT_NE(
        forward_body.find(
        "return prepared;"),
        std::string::npos);

    const auto live_forward_body = sliceBetween(
        source,
        "std::optional<const float *> DeviceGraphOrchestrator::forwardImpl(",
        "bool DeviceGraphOrchestrator::supportsPrefillChunkSchedule(");
    EXPECT_NE(
        live_forward_body.find("bindAllPositionLogitsOutputs("),
        std::string::npos)
        << "Live execution must enter the same fail-closed binding authority.";
    EXPECT_EQ(
        live_forward_body.find("tensor_factory_->createFP32("),
        std::string::npos)
        << "Dynamic allocation must remain encapsulated behind the typed role gate.";
}

/**
 * @brief Lock the fused stochastic MTP outcome into a device-only graph node.
 *
 * Seeded stochastic MTP must sample all compact target rows and summarize the
 * transaction without returning to the host between those operations. This
 * source contract complements the CUDA/ROCm byte-exact integration test: it
 * prevents a later implementation from quietly reintroducing allocation,
 * transfer, callback, or synchronization work into either the typed capture
 * stage or its backend launch wrappers.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     FusedStochasticSerialOutcomeIsStrictDeviceOnlyGraphWork)
{
    const auto root = repoRoot();
    const auto stage_source = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPStochasticOutcomeStage.cpp");
    const auto cuda_source = readFile(
        root / "src/v2/kernels/cuda/ops/CUDASamplingKernels.cu");
    const auto rocm_source = readFile(
        root / "src/v2/kernels/rocm/ops/ROCmSamplingKernels.hip");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto stage_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            stage_source,
            "bool MTPStochasticOutcomeStage::execute(IDeviceContext *ctx)",
            "size_t MTPStochasticOutcomeStage::estimatedMemoryBytes() const")));
    const auto cuda_wrapper = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            cuda_source,
            "cudaOps_sample_and_summarize_serial_equivalent_speculative_batch_device_generation_controls(",
            "bool cudaOps_summarize_greedy_speculative_verify_batch(")));
    const auto rocm_wrapper = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            rocm_source,
            "rocmOps_sample_and_summarize_serial_equivalent_speculative_batch_device_generation_controls(",
            "bool rocmOps_summarize_greedy_speculative_verify_batch(")));
    const auto captured_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::executeMTPStochasticOutcomeCaptured(",
            "bool DeviceGraphOrchestrator::sealDeviceSpeculativeOutcomeVerifierGeometry(")));

    EXPECT_NE(
        stage_execute.find(
            "enqueueSampleAndSummarizeSerialEquivalentSpeculativeBatchDeviceGenerationControls("),
        std::string::npos);
    EXPECT_NE(stage_execute.find("requireGPUStream()"), std::string::npos)
        << "The fused stage must reject a null/default stream.";

    const std::array<const char *, 14> forbidden = {
        "cudaMalloc",
        "hipMalloc",
        "cudaFree",
        "hipFree",
        "cudaMemcpy",
        "hipMemcpy",
        "hostToDevice",
        "deviceToHost",
        "synchronizeStream",
        "synchronizeDevice",
        "cudaStreamSynchronize",
        "hipStreamSynchronize",
        "addHostCallback",
        "enqueueHostCallback"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(stage_execute.find(needle), std::string::npos)
            << "Captured stage contains forbidden host/runtime work: "
            << needle;
        EXPECT_EQ(cuda_wrapper.find(needle), std::string::npos)
            << "CUDA fused wrapper contains forbidden host/runtime work: "
            << needle;
        EXPECT_EQ(rocm_wrapper.find(needle), std::string::npos)
            << "ROCm fused wrapper contains forbidden host/runtime work: "
            << needle;
    }
    EXPECT_EQ(cuda_wrapper.find("atomic"), std::string::npos);
    EXPECT_EQ(rocm_wrapper.find("atomic"), std::string::npos);
    EXPECT_NE(cuda_wrapper.find("!stream"), std::string::npos);
    EXPECT_NE(rocm_wrapper.find("!stream"), std::string::npos);

    EXPECT_NE(
        captured_execute.find(
            "GraphReplayPlanPolicy::RequireFullGraph"),
        std::string::npos)
        << "Homogeneous GPU MTP outcome reduction must fail closed unless the "
           "whole typed stage is captured.";
    EXPECT_NE(
        captured_execute.find("capture_policy.defer_final_sync=true;"),
        std::string::npos);
    EXPECT_EQ(
        captured_execute.find("GraphReplayPlanPolicy::AllowSegmented"),
        std::string::npos);
    EXPECT_EQ(captured_execute.find("force_recapture=true"), std::string::npos);
    EXPECT_EQ(captured_execute.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(captured_execute.find("synchronizeDevice("), std::string::npos);
}

/**
 * @brief Keep grouped-verifier transaction preparation monolithic and resident.
 *
 * Token composition, complete main-KV checkpointing, verifier geometry, and
 * base-count publication describe one speculative state boundary. They must be
 * captured as one typed stage and connected to the forward graph by explicit
 * producer/consumer events. Request penalty policy is a separate admission-time
 * owner and this stage is forbidden from republishing it.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GroupedVerifierPreparationIsOneStrictDeviceGraph)
{
    const auto root = repoRoot();
    const auto stage_source = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPVerifierPreparationStage.cpp");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto stage_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            stage_source,
            "bool MTPVerifierPreparationStage::execute(IDeviceContext *ctx)",
            "size_t MTPVerifierPreparationStage::estimatedFlops() const")));
    const auto captured_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::executeMTPVerifierPreparationCaptured(",
            "bool DeviceGraphOrchestrator::\n        materializeMTPStochasticTargetDistributionGraph(")));
    const auto metadata_prelude = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
            "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(")));
    const auto token_prelude = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::prepareDeviceTokenInputsForForwardGraphExecution(",
            "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(")));

    EXPECT_NE(stage_execute.find("requireGPUStream()"), std::string::npos);
    EXPECT_NE(stage_execute.find("deviceCopyAsync("), std::string::npos);
    EXPECT_NE(
        stage_execute.find("captureDeviceSequenceStateCheckpoint("),
        std::string::npos);
    EXPECT_NE(
        stage_execute.find("enqueuePrepareMTPVerifierGeometry("),
        std::string::npos);
    EXPECT_NE(
        stage_execute.find("enqueuePrepareMTPVerifierControlledRow("),
        std::string::npos)
        << "Controller-owned preparation must fuse token composition, logical "
           "width, positions, and base snapshot into one replay-time kernel.";
    EXPECT_NE(
        stage_execute.find(
            "enqueuePrepareDeviceGenerationTransactionBudget("),
        std::string::npos)
        << "Verifier preparation must publish the exact transaction budget "
           "before either greedy or stochastic reduction reads it.";
    EXPECT_EQ(
        stage_execute.find("enqueueConfigureMTPGreedyPenaltyPolicyDevice("),
        std::string::npos);
    EXPECT_NE(
        metadata_prelude.find("consumeMTPRequestPenaltyPolicyOnDevice("),
        std::string::npos);

    const std::array<const char *, 16> forbidden = {
        "cudaMalloc",
        "hipMalloc",
        "cudaFree",
        "hipFree",
        "hostToDevice",
        "deviceToHost",
        "cudaMemcpyHostToDevice",
        "hipMemcpyHostToDevice",
        "cudaMemcpyDeviceToHost",
        "hipMemcpyDeviceToHost",
        "synchronizeStream",
        "synchronizeDevice",
        "cudaStreamSynchronize",
        "hipStreamSynchronize",
        "addHostCallback",
        "enqueueHostCallback"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(stage_execute.find(needle), std::string::npos)
            << "Captured verifier-preparation stage contains forbidden work: "
            << needle;
    }

    EXPECT_NE(
        captured_execute.find("GraphReplayPlanPolicy::RequireFullGraph"),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("orderCaptureStreamAfter("),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("consumeDeviceGenerationStateReady("),
        std::string::npos)
        << "Preparation is the sole first reader of the resident controller.";
    EXPECT_NE(
        captured_execute.find("DeviceTimelineRole::AllPositionVerifier"),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("orderStreamAfterCapture("),
        std::string::npos);
    EXPECT_EQ(
        captured_execute.find("GraphReplayPlanPolicy::AllowSegmented"),
        std::string::npos);
    EXPECT_EQ(captured_execute.find("force_recapture=true"), std::string::npos);
    EXPECT_EQ(captured_execute.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(captured_execute.find("synchronizeDevice("), std::string::npos);

    EXPECT_NE(
        orchestrator_source.find(
            "params.generation_control_device !=\n"
            "                device_generation_storage_.control_device"),
        std::string::npos)
        << "Parent-loop export must reject any preparation graph that does not "
           "consume the canonical device-generation controller.";

    EXPECT_NE(
        metadata_prelude.find("materializeMTPVerifierPreparationGraph("),
        std::string::npos);
    EXPECT_NE(
        metadata_prelude.find("executeMTPVerifierPreparationCaptured("),
        std::string::npos);
    EXPECT_EQ(
        metadata_prelude.find("captureDeviceSequenceStateCheckpoint("),
        std::string::npos)
        << "KV checkpointing must be owned by the captured stage.";
    EXPECT_EQ(
        metadata_prelude.find("enqueuePrepareMTPVerifierGeometry("),
        std::string::npos)
        << "Geometry must be owned by the captured stage.";
    EXPECT_EQ(metadata_prelude.find("std::vector<"), std::string::npos)
        << "Verifier replay selection must use preallocated identity scratch.";
    EXPECT_NE(
        token_prelude.find(
            "ForwardExecutionRole::GroupedMTPVerifier"),
        std::string::npos);
    EXPECT_NE(
        token_prelude.find(
            "plan.all_tokens_from_host||!plan.first_token_from_device"),
        std::string::npos);
    EXPECT_NE(
        token_prelude.find("returntrue;"),
        std::string::npos)
        << "The token hook must defer the grouped transaction to metadata preparation.";
}

/**
 * @brief Give accepted-state publication sole ownership of MTP penalty history.
 *
 * Request penalty magnitudes are immutable admission data, while the pending
 * condition predicate and generated-token histogram evolve after each accepted
 * speculative transaction. The reducer must only describe an outcome. Exactly
 * one captured publication stage then commits both mutable values on the
 * outcome stream. Disabled penalties still retain the same single-request graph
 * topology: the resident policy makes the publication kernel a device no-op.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MTPPenaltyHistoryHasOneDeviceWriterAndNoPolicyGraphIdentity)
{
    const auto root = repoRoot();
    const auto runner_interface = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/IInferenceRunner.h");
    const auto outcome_source = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPVerifierOutcomeStage.cpp");
    const auto publication_header = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.h");
    const auto publication_source = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto request = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_interface,
            "struct DeviceSpeculativePublicationRequest",
            "struct DeviceResidentLogicalSequenceStateHandle")));
    const auto outcome_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            outcome_source,
            "bool MTPVerifierOutcomeStage::execute(IDeviceContext *ctx)",
            "size_t MTPVerifierOutcomeStage::estimatedMemoryBytes() const")));
    const auto publication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(publication_source));
    const auto capture_identity = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            publication_source,
            "bool MTPSpeculativeStatePublicationStage::hasSameCaptureIdentity(",
            "} // namespace llaminar2")));
    const auto device_publication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
            "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(")));
    const auto lifecycle_finalize = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::finalizeMTPSpeculativeStatePublicationLaunch(",
            "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(")));

    EXPECT_NE(request.find("MTPRequestPenaltyPolicypenalty_policy{}"),
              std::string::npos);
    EXPECT_EQ(request.find("intrequest_count="), std::string::npos)
        << "Publication requests must not redeclare producer-owned request geometry.";
    EXPECT_EQ(request.find("intmax_draft_tokens="), std::string::npos)
        << "Publication requests must not redeclare producer-owned verifier geometry.";
    EXPECT_NE(request.find("logicalVerifierRowsPerRequest()constnoexcept"),
              std::string::npos);
    EXPECT_NE(request.find("physicalVerifierRowsPerRequest()constnoexcept"),
              std::string::npos);
    EXPECT_EQ(request.find("MTPGreedyPenaltyPolicy"), std::string::npos)
        << "Mutable device policy state must not be authorable by a host request.";
    EXPECT_EQ(
        outcome_execute.find("enqueueCommitMTPGreedyPenaltyHistoryDevice("),
        std::string::npos)
        << "Outcome reduction describes acceptance but may not mutate history.";
    EXPECT_EQ(
        countOccurrences(
            publication,
            "enqueueCommitMTPGreedyPenaltyHistoryDevice("),
        1U)
        << "Accepted-state publication must be the sole production history writer.";
    EXPECT_EQ(
        removeAsciiWhitespace(stripCommentsAndStringLiterals(publication_header))
            .find("commit_penalty_history"),
        std::string::npos)
        << "Penalty enabledness must never select a different captured topology.";
    EXPECT_EQ(capture_identity.find("presence_penalty"), std::string::npos);
    EXPECT_EQ(capture_identity.find("frequency_penalty"), std::string::npos);
    EXPECT_EQ(
        capture_identity.find("first_token_already_in_history"),
        std::string::npos);

    EXPECT_NE(
        device_publication.find(
            "request.requestCount()==1&&(!arena_"),
        std::string::npos)
        << "Every single-request publication must consume the resident policy, "
           "including the disabled-policy no-op topology.";
    EXPECT_EQ(
        device_publication.find("request.penalty_policy.enabled()"),
        std::string::npos)
        << "Host policy values must not select publication graph structure.";
    EXPECT_NE(
        lifecycle_finalize.find("if(request.requestCount()==1)"),
        std::string::npos);
    EXPECT_EQ(
        countOccurrences(
            lifecycle_finalize,
            "arena_->markWritten("),
        2U)
        << "The exact accepted-state stream must publish both policy and histogram readiness.";
}

/**
 * @brief Address every verifier prelude through one exact bounded registry key.
 *
 * Parent composition receives controller policy, request count, and physical
 * verifier width. Those values must directly address one immutable slot;
 * recency, nearest-geometry scans, and same-generation replacement would make
 * pointer ownership ambiguous. The paired forward signature lives on that
 * exact slot as well.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     GroupedVerifierPreparationUsesExactBoundedRegistryKeys)
{
    const auto root = repoRoot();
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto compact_header =
        removeAsciiWhitespace(stripCommentsAndStringLiterals(header));
    const auto metadata_prelude = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::prepareAllPositionVerifierGraphMetadata(",
            "bool DeviceGraphOrchestrator::prepareLiveStateForForwardGraphExecution(")));
    const auto registry_lookup = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "DeviceGraphOrchestrator::mtpVerifierPreparationRegistryIndex(",
            "DeviceGraphOrchestrator::mtpSidecarDeviceLoopGraphTemplate(")));
    const auto materializer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::materializeMTPVerifierPreparationGraph(",
            "bool DeviceGraphOrchestrator::executeMTPVerifierPreparationCaptured(")));
    const auto exporter = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "mtpVerifierPreparationDeviceLoopGraphTemplate(",
            "mtpAllPositionVerifierDeviceLoopGraphTemplate(")));
    const auto verifier_exporter = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "mtpAllPositionVerifierDeviceLoopGraphTemplate(",
            "mtpAcceptedTerminalHiddenDeviceLoopGraphTemplate(")));
    const auto row_mode_setter = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::setComputeRowIndexedAllPositionLogits(",
            "bool DeviceGraphOrchestrator::setMTPSpecVerifierInputPlan(")));
    const auto verifier_plan_setter = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::setMTPSpecVerifierInputPlan(",
            "void DeviceGraphOrchestrator::clearMTPSpecVerifierInputPlan(")));

    EXPECT_NE(
        compact_header.find("structMTPVerifierPreparationGraphKey"),
        std::string::npos);
    EXPECT_NE(
        compact_header.find(
            "enumclassMTPVerifierPreparationControlPolicy:uint8_t"),
        std::string::npos);
    EXPECT_NE(
        compact_header.find(
            "MTPVerifierPreparationControlPolicycontrol_policy="),
        std::string::npos);
    EXPECT_NE(
        compact_header.find("intrequest_count=0;"),
        std::string::npos);
    EXPECT_NE(
        compact_header.find("intpadded_seq_len=0;"),
        std::string::npos);
    EXPECT_NE(
        compact_header.find("MTPVerifierPreparationGraphKeykey"),
        std::string::npos)
        << "Each cache owner must retain the exact key assigned to its slot.";
    EXPECT_EQ(
        compact_header.find("ActiveMTPVerifierPreparationGraph"),
        std::string::npos)
        << "Mutable last-transaction identity must not select parent fragments.";
    EXPECT_EQ(
        source.find("active_mtp_verifier_preparation_graph_"),
        std::string::npos);

    EXPECT_NE(
        registry_lookup.find(
            "mtpVerifierPhysicalRowBucket(key.padded_seq_len,mtp_max_verifier_rows_)!=key.padded_seq_len"),
        std::string::npos)
        << "Scalar registry keys must already name a canonical physical bucket.";
    EXPECT_EQ(
        countOccurrences(source, "mtpVerifierPhysicalRowBucket("),
        1U)
        << "Production graph geometry must resolve through the typed "
           "controller-owned width policy; the raw bucketer is reserved for "
           "validating canonical registry addresses.";
    EXPECT_NE(
        registry_lookup.find(
            "(control_policy_index*static_cast<size_t>(stochastic_batch_output_request_capacity_)+static_cast<size_t>(key.request_count-1))*static_cast<size_t>(mtp_max_verifier_rows_)+static_cast<size_t>(key.padded_seq_len-1)"),
        std::string::npos)
        << "Policy and geometry must map directly to one deterministic flat slot.";
    EXPECT_NE(
        registry_lookup.find(
            "mtp_verifier_preparation_graphs_.size()!=expected_registry_size"),
        std::string::npos);

    EXPECT_NE(
        materializer.find(
            "mtpVerifierPreparationRegistryIndex(requested_key,&registry_error)"),
        std::string::npos);
    EXPECT_NE(
        materializer.find("cache.key!=requested_key"),
        std::string::npos);
    EXPECT_NE(
        materializer.find("cache.stage->hasSameCaptureIdentity(params)"),
        std::string::npos)
        << "A populated exact slot must still reject changed pointer topology.";
    EXPECT_EQ(materializer.find("available_index"), std::string::npos);
    EXPECT_EQ(
        materializer.find(
            "for(size_tindex=0;index<mtp_verifier_preparation_graphs_.size()"),
        std::string::npos)
        << "Materialization must never scan for a recent, nearest, or empty slot.";

    EXPECT_NE(
        metadata_prelude.find("MTPVerifierPreparationGraphKeypreparation_key"),
        std::string::npos);
    EXPECT_NE(
        metadata_prelude.find(
            "mtpVerifierPreparationControlPolicyForRequest("),
        std::string::npos)
        << "Preparation must fail on malformed admission rather than silently selecting standalone mode.";
    EXPECT_NE(
        metadata_prelude.find(
            "executeMTPVerifierPreparationCaptured(execution_stream,preparation_key"),
        std::string::npos);

    EXPECT_NE(
        metadata_prelude.find(
            "mtpVerifierPhysicalWidthPolicyForRequest(batch_plan.request_count,&width_policy_error)"),
        std::string::npos)
        << "Verifier preparation must resolve the immutable width policy from "
           "the admitted controller lifecycle.";
    EXPECT_NE(
        metadata_prelude.find(
            "mtpVerifierPhysicalPaddedSeqLen(batch_plan.request_count,batch_plan.logical_padded_seq_len,mtp_max_verifier_rows_,*width_policy)"),
        std::string::npos)
        << "Verifier token plans must validate logical width against the exact "
           "typed physical graph policy.";
    EXPECT_NE(
        metadata_prelude.find(
            "physical_padded_seq_len!=input.seq_len"),
        std::string::npos);
    EXPECT_EQ(
        metadata_prelude.find(
            "batch_plan.logical_padded_seq_len!=input.seq_len"),
        std::string::npos)
        << "Logical depth must not become part of the physical graph identity.";

    EXPECT_NE(
        row_mode_setter.find(
            "mtpVerifierPhysicalWidthPolicyForRequest("),
        std::string::npos)
        << "Row-indexed LM-head geometry must use the same controller-owned "
           "policy as the forward graph.";
    EXPECT_NE(
        row_mode_setter.find("mtpVerifierPhysicalPaddedSeqLen("),
        std::string::npos);
    EXPECT_NE(
        verifier_plan_setter.find(
            "mtpVerifierPhysicalWidthPolicyForRequest("),
        std::string::npos)
        << "Verifier metadata selection must not independently reconstruct a "
           "power-of-two row bucket.";
    EXPECT_NE(
        verifier_plan_setter.find("mtpVerifierPhysicalPaddedSeqLen("),
        std::string::npos);

    EXPECT_NE(
        exporter.find("MTPVerifierPreparationGraphKeykey"),
        std::string::npos);
    EXPECT_NE(
        exporter.find(
            "MTPVerifierPreparationControlPolicy::DeviceGenerationControlled"),
        std::string::npos)
        << "Only the resident-controller capture may be cloned into the device loop.";
    EXPECT_NE(
        exporter.find(
            "mtpVerifierPreparationRegistryIndex(key,&registry_error)"),
        std::string::npos);
    EXPECT_NE(exporter.find("cache.key!=key"),
              std::string::npos);
    EXPECT_NE(exporter.find("deviceLoopGraphTemplate("),
              std::string::npos)
        << "The common strict capture validator must reject segmented graphs.";
    EXPECT_EQ(exporter.find("hasSameCaptureIdentity("), std::string::npos)
        << "Export is not a geometry search; it must use the retained producer identity.";

    EXPECT_NE(
        verifier_exporter.find(
            "mtpVerifierPreparationDeviceLoopGraphTemplate("),
        std::string::npos)
        << "The forward exporter must validate the exact preparation producer first.";
    EXPECT_NE(
        verifier_exporter.find(
            "pairedVerifierForwardSignature(cache)"),
        std::string::npos);
    EXPECT_NE(
        verifier_exporter.find(
            "forward_engine_->deviceLoopGraphTemplate("),
        std::string::npos)
        << "Parent composition must resolve the immutable paired signature exactly.";
    EXPECT_EQ(
        verifier_exporter.find(
            "lastAllPositionVerifierDeviceLoopGraphTemplate("),
        std::string::npos)
        << "Mutable last-executed state must not choose a parent-loop verifier capture.";
    EXPECT_NE(verifier_exporter.find("signature.seq_len!=padded_seq_len"),
              std::string::npos);
    EXPECT_NE(verifier_exporter.find("signature.batch_size!=request_count"),
              std::string::npos);
    EXPECT_NE(
        verifier_exporter.find(
            "signature.all_position_logit_rows!=request_count*padded_seq_len"),
        std::string::npos)
        << "The expensive forward capture must use the bounded physical bucket.";
    EXPECT_EQ(
        verifier_exporter.find(
            "signature.all_position_logit_rows!=preparation.valid_graph_row_count"),
        std::string::npos)
        << "Logical preparation rows may be shorter than the reusable physical forward bucket.";
    EXPECT_NE(verifier_exporter.find("!signature.usesDeviceTokenIds()"),
              std::string::npos);
    EXPECT_NE(verifier_exporter.find("!signature.usesDevicePositionIds()"),
              std::string::npos);
    EXPECT_NE(
        verifier_exporter.find("!signature.usesDeviceSequenceLengths()"),
        std::string::npos);
    EXPECT_NE(
        verifier_exporter.find("bindMTPVerifierForwardGraphPair("),
        std::string::npos);
    EXPECT_NE(
        verifier_exporter.find("cache.key!=key"),
        std::string::npos)
        << "Forward pairing must resolve the same exact registry owner.";
}

/**
 * @brief Lock both grouped sampling topologies into typed backend loop policies.
 *
 * Homogeneous CUDA requires monolithic child captures. A topology containing a
 * CPU, ROCm, or remote participant instead retains the exact segmented sparse
 * transaction and selects it from a device-authenticated ticket. Depth D has D
 * draft rows and D+1 verifier/bonus rows. Greedy uses 2D+4 common fragments
 * because its compact reducer is inside the verifier forward; stochastic adds
 * exactly two child graphs for target-distribution preparation and serial
 * rejection. Dynamic placement may append one device-gated maintenance
 * transaction. Sampling mode and child replacement are cache identity, while
 * unchanged executables remain reusable across request-content reset. This is
 * a typed construction policy, never a redirect after native composition fails.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     DeviceGenerationPolicyOwnsTheCompleteOrderedTransaction)
{
    const auto root = repoRoot();
    const auto header = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.h");
    const auto source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto cuda_capture = readFile(
        root / "src/v2/backends/cuda/CUDAGraphCapture.cu");
    const auto runner_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunner.cpp");
    const auto program = removeAsciiWhitespace(stripCommentsAndStringLiterals(
        readFile(root / "src/v2/execution/mtp/DeviceGenerationGraphProgram.cpp")));

    const auto compact_header = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(header));
    const auto composer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::materializeMTPDeviceGenerationLoopGraph(",
            "bool DeviceGraphOrchestrator::executeMTPDepth0(")));
    const auto publication = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecStateBatchFromDeviceOutcome(",
            "bool DeviceGraphOrchestrator::publishAcceptedMTPSpecState(")));
    const auto admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::beginDeviceResidentGeneration(",
            "bool DeviceGraphOrchestrator::finishDeviceResidentGeneration(")));
    const auto terminal = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::finishDeviceResidentGeneration(",
            "bool DeviceGraphOrchestrator::joinPriorDeviceWorkForRequestStateReset(")));
    const auto conditional_builder = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            cuda_capture,
            "bool CUDAGraphCapture::buildDeviceControlledWhileLoop(",
            "GraphUpdateResult CUDAGraphCapture::tryUpdate()")));
    const auto conditional_fragment_lowerer = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            cuda_capture,
            "DeviceControlledFragmentAppendResult appendDeviceControlledFragment(",
            "#endif")));
    const auto resident_generation_runner_source = sliceBetween(
        runner_source,
        "GenerationResult OrchestrationRunner::completeDeviceResidentGeneration(",
        "std::optional<std::string> OrchestrationRunner::verifyCommittedPrefixReplay(");
    const auto resident_generation_runner = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(resident_generation_runner_source));
    const auto resident_generation_runner_text = removeAsciiWhitespace(
        resident_generation_runner_source);
    const auto decode_step_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunnerMTP.cpp");
    const auto decode_step_text = removeAsciiWhitespace(decode_step_source);
    const auto dynamic_parent_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            decode_step_source,
            "const bool materialize_dynamic_generation_loop_this_step =",
            "if (!admitScalarDeviceResidentGeneration(")));
    const auto pipeline_speculative = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            readFile(root / "src/v2/execution/local_execution/orchestrators/PipelineMTPDeviceGeneration.cpp"),
            "bool PipelineDeviceGeneration::prepareSpeculativeParticipants(",
            "bool PipelineDeviceGeneration::composeSpeculativeParticipants()")));
    const auto pipeline_source = readFile(
        root / "src/v2/execution/local_execution/orchestrators/PipelineDeviceGeneration.cpp");
    const auto pipeline_original_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(pipeline_source,
            "PipelineDeviceGeneration::originalAdmission() const",
            "PipelineDeviceGeneration::domainFor(")));
    const auto pipeline_follower_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(pipeline_source,
            "bool PipelineDeviceGeneration::admitOriginalFollower(",
            "bool PipelineDeviceGeneration::begin(")));
    const auto pipeline_admission = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(pipeline_source,
            "bool PipelineDeviceGeneration::begin(",
            "PipelineDeviceGeneration::nativeStageMaintenance(")));
    const auto declared_execution_policy = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "DeviceGraphOrchestrator::declaredDeviceGenerationExecutionPolicy()",
            "DeviceGraphOrchestrator::deviceGenerationExecutionPolicy(")));
    const auto execution_policy = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "DeviceGraphOrchestrator::deviceGenerationExecutionPolicy(",
            "bool DeviceGraphOrchestrator::beginDeviceResidentGeneration(")));
    const auto verifier_pairing = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            source,
            "bool DeviceGraphOrchestrator::bindMTPVerifierForwardGraphPair(",
            "DeviceGraphOrchestrator::mtpAcceptedTerminalHiddenDeviceLoopGraphTemplate(")));

    EXPECT_NE(
        declared_execution_policy.find("hasHeterogeneousCollectiveExecutionDomain()"),
        std::string::npos)
        << "Process-local CPU/GPU and cross-vendor overlays must declare the "
           "same hosted policy before graph admission and execution.";
    EXPECT_NE(
        declared_execution_policy.find("generationExecutionDomain()"),
        std::string::npos)
        << "Remote sparse participants must enter the immutable declaration "
           "before the later coordinator object is installed.";
    EXPECT_NE(execution_policy.find("declaredDeviceGenerationExecutionPolicy()"),
        std::string::npos);
    EXPECT_EQ(execution_policy.find("moe_overlay_inference_transaction_coordinator_"),
        std::string::npos)
        << "Late mutable coordinator availability cannot change the admitted graph family.";
    EXPECT_NE(
        verifier_pairing.find("deviceGenerationExecutionPolicy(topology)"),
        std::string::npos)
        << "Verifier pairing must consume the one typed generation policy.";
    EXPECT_NE(
        verifier_pairing.find("forward_engine_->retainedDecodeGraph("),
        std::string::npos)
        << "Hosted pairing must admit the exact segmented production plan.";
    EXPECT_NE(
        verifier_pairing.find("forward_engine_->deviceLoopGraphTemplate("),
        std::string::npos)
        << "Native CUDA pairing must retain its stricter composable child.";

    EXPECT_NE(
        compact_header.find(
            "std::vector<DeviceControlledLoopFragment>source_fragments"),
        std::string::npos)
        << "The parent must retain exact capture, execution-policy, and "
           "device-predicate identities.";
    EXPECT_NE(
        compact_header.find(
            "std::optional<DeviceGenerationSamplingMode>sampling_mode"),
        std::string::npos)
        << "Greedy and stochastic parent bodies must never share cache identity.";
    EXPECT_NE(
        compact_header.find("uint64_tsession_epoch_=1;"),
        std::string::npos)
        << "A fresh runner is already a live request session. Epoch zero is "
           "the invalid dispatch-ticket sentinel and must never require an "
           "unrelated cache reset before first-request MTP admission.";
    EXPECT_NE(composer.find("request_count!=1"), std::string::npos);
    EXPECT_NE(
        composer.find("verifier_rows_per_request=draft_depth+1"),
        std::string::npos);
    EXPECT_NE(
        composer.find("mtpVerifierPhysicalWidthPolicyForRequest("),
        std::string::npos)
        << "Parent composition must address verifier fragments through the "
           "same controller-owned width policy as forward capture.";
    EXPECT_NE(
        composer.find("mtpVerifierPhysicalPaddedSeqLen("),
        std::string::npos);
    EXPECT_NE(
        composer.find("common_fragment_count=static_cast<size_t>(2*depth+4)"),
        std::string::npos);
    EXPECT_NE(
        composer.find(
            "sampling_mode==DeviceGenerationSamplingMode::Stochastic?2u:0u"),
        std::string::npos);
    // Native parents compose the complete participant-local cadence
    // (publication, guarded maintenance, acknowledgement) directly; hosted
    // ticket publishers retain one maintenance transaction per depth.
    EXPECT_NE(
        composer.find(
            "include_device_moe_maintenance?(hosted_execution?1u:"
            "DeviceMoERebalanceCadenceRecipe::fragment_count):0u"),
        std::string::npos)
        << "Fragment reservation must count every maintenance fragment the "
           "parent actually composes.";
    EXPECT_NE(
        composer.find("source_fragments.capacity()<expected_fragment_count"),
        std::string::npos)
        << "Composition storage must be reserved before decode.";

    const size_t maintenance = composer.find(
        "maintenance.segment_cache.deviceLoopGraphTemplate(");
    const size_t full_sidecar = composer.find(
        "mtpSidecarDeviceLoopGraphTemplate(MTPSidecarCaptureRole::Full");
    const size_t draft_publication = composer.find(
        "mtpDraftTokenPublicationDeviceLoopGraphTemplate(");
    const size_t verifier_preparation = composer.find(
        "mtpVerifierPreparationDeviceLoopGraphTemplate(");
    const size_t verifier_forward = composer.find(
        "mtpAllPositionVerifierDeviceLoopGraphTemplate(");
    const size_t target_distribution = composer.find(
        "mtpStochasticTargetDistributionDeviceLoopGraphTemplate(");
    const size_t serial_outcome = composer.find(
        "mtpStochasticOutcomeDeviceLoopGraphTemplate(");
    const size_t state_publication = composer.find(
        "mtpSpeculativeStatePublicationDeviceLoopGraphTemplate(");
    const size_t terminal_hidden = composer.find(
        "mtpAcceptedTerminalHiddenDeviceLoopGraphTemplate(");
    ASSERT_NE(maintenance, std::string::npos);
    ASSERT_NE(full_sidecar, std::string::npos);
    ASSERT_NE(draft_publication, std::string::npos);
    ASSERT_NE(verifier_preparation, std::string::npos);
    ASSERT_NE(verifier_forward, std::string::npos);
    ASSERT_NE(target_distribution, std::string::npos);
    ASSERT_NE(serial_outcome, std::string::npos);
    ASSERT_NE(state_publication, std::string::npos);
    ASSERT_NE(terminal_hidden, std::string::npos);
    EXPECT_LT(full_sidecar, draft_publication);
    EXPECT_LT(draft_publication, verifier_preparation);
    EXPECT_LT(verifier_preparation, verifier_forward);
    EXPECT_LT(verifier_forward, target_distribution);
    EXPECT_LT(target_distribution, serial_outcome);
    EXPECT_LT(serial_outcome, state_publication);
    EXPECT_LT(state_publication, terminal_hidden);
    EXPECT_LT(terminal_hidden, maintenance)
        << "Dynamic maintenance must consume exactly the transaction committed by the preceding parent fragments.";
    const size_t native_cadence = composer.find(
        "nativeMoERebalanceCadenceRecipe(&fragment_error)");
    ASSERT_NE(native_cadence, std::string::npos)
        << "Native parents must embed the shared cadence recipe, not a lent conditional graph.";
    EXPECT_LT(terminal_hidden, native_cadence)
        << "The native cadence must also consume the transaction committed by the preceding parent fragments.";
    EXPECT_NE(
        composer.find(
            "DeviceControlledLoopFragmentExecution::IfDeviceWordNonZero"),
        std::string::npos)
        << "Ordinary MTP transactions must skip the complete Dynamic maintenance "
           "body and collective through a device-owned native condition.";
    EXPECT_NE(
        composer.find("offsetof(DeviceMoERebalanceGraphControllerState,maintenance_due)"),
        std::string::npos)
        << "The conditional fragment must consume the authoritative controller "
           "field rather than a duplicated flag.";
    EXPECT_NE(
        composer.find("MTPSidecarCaptureRole::Chained"),
        std::string::npos);

    EXPECT_NE(
        composer.find("supportsDeviceControlledWhileLoop()"),
        std::string::npos);
    EXPECT_NE(composer.find("DeviceGenerationGraphProgram::native("), std::string::npos);
    EXPECT_NE(composer.find("DeviceGenerationGraphProgram::ticketPublisher("), std::string::npos);
    EXPECT_EQ(composer.find("buildDeviceControlledWhileLoop("), std::string::npos)
        << "Algorithms declare fragments; only the shared program compiler lowers native loops.";
    EXPECT_NE(program.find("destination.buildDeviceControlledWhileLoop("), std::string::npos);
    EXPECT_NE(program.find("destination.buildDeviceControlledSelectorWhileLoop("), std::string::npos);
    EXPECT_NE(program.find("destination.instantiate()&&destination.hasExecutable()"), std::string::npos);
    EXPECT_NE(composer.find("capture->hasExecutable()"), std::string::npos);
    EXPECT_NE(
        program.find("healthy_index=kDeviceGenerationControlOk"),
        std::string::npos);
    EXPECT_NE(
        program.find(
            "complete_index=kDeviceGenerationControlRequestComplete"),
        std::string::npos);
    EXPECT_NE(composer.find("source_identity_matches"), std::string::npos);
    EXPECT_NE(
        composer.find("loop.sampling_mode==sampling_mode"),
        std::string::npos);
    EXPECT_NE(
        composer.find("loop.sampling_mode=sampling_mode"),
        std::string::npos);
    const size_t branch_width = composer.find(
        "branch_physical_rows=hosted_execution?transaction_depth+1:physical_verifier_rows_per_request;");
    ASSERT_NE(branch_width, std::string::npos)
        << "Hosted tickets select an exact retained row identity; native "
           "conditional branches retain their admitted physical envelope.";
    EXPECT_LT(branch_width, verifier_preparation);
    EXPECT_NE(composer.find(
        "mtpVerifierPreparationDeviceLoopGraphTemplate(request_count,branch_physical_rows"), std::string::npos);
    EXPECT_NE(
        composer.find(
            "mtpAllPositionVerifierDeviceLoopGraphTemplate(request_count,branch_physical_rows,sampling_mode"),
        std::string::npos)
        << "The retained native forward must authenticate the parent's exact sampling topology and branch width.";
    EXPECT_NE(composer.find("signature.seq_len!=branch_physical_rows"), std::string::npos);
    EXPECT_NE(composer.find(
        "signature.all_position_logit_rows!=request_count*branch_physical_rows"), std::string::npos);
    EXPECT_NE(composer.find(
        "expected_outcome_mode=sampling_mode==DeviceGenerationSamplingMode::Greedy?MTPVerifierOutcomeGraphMode::Greedy:MTPVerifierOutcomeGraphMode::Disabled;"),
        std::string::npos);
    EXPECT_NE(composer.find("signature.mtp_verifier_outcome_graph_mode!=expected_outcome_mode"), std::string::npos)
        << "Hosted forwards must authenticate the same greedy/stochastic law as their parent.";
    EXPECT_NE(composer.find(
        "mtpStochasticTargetDistributionDeviceLoopGraphTemplate(branch_physical_rows"), std::string::npos);
    EXPECT_NE(composer.find(
        "mtpStochasticOutcomeDeviceLoopGraphTemplate(request_count,hosted_execution?branch_physical_rows-1:draft_depth"),
        std::string::npos);
    EXPECT_NE(
        composer.find(
            "mtpSpeculativeStatePublicationDeviceLoopGraphTemplate(request_count,branch_physical_rows"),
        std::string::npos)
        << "Preparation, model, stochastic outcome and accepted-state publication "
           "must consume the same physical branch width.";

    const std::array<const char *, 18> forbidden = {
        "cudaMalloc",
        "hipMalloc",
        "cudaFree",
        "hipFree",
        "backend->allocate(",
        "createStream(",
        "hostToDevice",
        "deviceToHost",
        "cudaMemcpy",
        "hipMemcpy",
        "synchronizeStream",
        "synchronizeDevice",
        "cudaStreamSynchronize",
        "hipStreamSynchronize",
        "addHostCallback",
        "enqueueHostCallback",
        "copyDeviceSpeculativeOutcomesToHostForDiagnostics",
        "GraphReplayPlanPolicy::AllowSegmented"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(composer.find(needle), std::string::npos)
            << "Device-generation parent composition contains forbidden work: "
            << needle;
        EXPECT_EQ(program.find(needle), std::string::npos)
            << "The shared generation compiler inherits the same no-transfer/no-sync contract: "
            << needle;
    }

    const size_t terminal_selection = publication.find(
        "selectMTPTerminalHiddenRowsFromDeviceAcceptedState(");
    const size_t lifecycle_finalize = publication.find(
        "finalizeMTPSpeculativeStatePublicationLaunch(");
    const size_t verifier_clear = publication.find(
        "clearLastAllPositionVerifierForwardGraph()");
    ASSERT_NE(terminal_selection, std::string::npos);
    ASSERT_NE(lifecycle_finalize, std::string::npos);
    ASSERT_NE(verifier_clear, std::string::npos);
    EXPECT_LT(terminal_selection, lifecycle_finalize);
    EXPECT_LT(lifecycle_finalize, verifier_clear);
    EXPECT_EQ(
        publication.find("materializeMTPDeviceGenerationLoopGraph("),
        std::string::npos)
        << "Parent composition is a distinct all-participant prelaunch phase, not part of mailbox publication.";
    EXPECT_EQ(
        admission.find("invalidateSparseQueryParents()"),
        std::string::npos)
        << "Request-content admission must preserve a parent whose complete child identity is unchanged.";
    EXPECT_NE(
        admission.find("sparseQueryParentLaunched()"),
        std::string::npos)
        << "Admission must reject a parent launch that did not cross terminal retirement.";
    EXPECT_NE(
        terminal.find(
            "deviceGenerationLoopGraph().retireCompletedLaunch()"),
        std::string::npos)
        << "Only successful terminal materialization may release parent launch ownership for request reuse.";
    EXPECT_NE(
        admission.find("consumeDeviceGenerationStateReady("),
        std::string::npos);
    EXPECT_NE(admission.find("loop.capture->launch()"), std::string::npos);
    EXPECT_NE(
        admission.find("publishDeviceGenerationStateReady("),
        std::string::npos)
        << "The terminal bridge must consume one event published after the complete parent launch.";

    const size_t parent_prepare = resident_generation_runner.find(
        "runner_->materializeDeviceResidentGeneration(");
    const size_t parent_launch = resident_generation_runner.find(
        "runner_->launchDeviceResidentGeneration()");
    const size_t parent_finish = resident_generation_runner.find(
        "runner_->finishDeviceResidentGeneration(&terminal)");
    const size_t maintenance_ack = resident_generation_runner.find(
        "noteEmbeddedDeviceMoEOverlayMaintenance(");
    ASSERT_NE(parent_prepare, std::string::npos);
    ASSERT_NE(parent_launch, std::string::npos);
    ASSERT_NE(parent_finish, std::string::npos);
    ASSERT_NE(maintenance_ack, std::string::npos);
    EXPECT_LT(parent_prepare, parent_launch)
        << "Every participant must finish parent composition before any parent launch.";
    EXPECT_LT(parent_launch, parent_finish);
    EXPECT_LT(parent_finish, maintenance_ack)
        << "The host may acknowledge device-owned maintenance only after the complete captured parent retires.";
    EXPECT_EQ(
        resident_generation_runner.find(
            "publishDeviceMoEMaintenanceBeforeMTPConsumer("),
        std::string::npos)
        << "Device-resident maintenance is the final conditional child of the captured parent, not a host-published prelaunch transaction.";
    EXPECT_NE(
        resident_generation_runner.find(
            "runner_->finishDeviceResidentGeneration(&terminal)"),
        std::string::npos);
    EXPECT_NE(
        resident_generation_runner_text.find(
            "grouped_decode_equivalent_stochastic_verifier_runs"),
        std::string::npos);
    EXPECT_NE(
        resident_generation_runner_text.find(
            "grouped_decode_equivalent_greedy_verifier_runs"),
        std::string::npos)
        << "A reused resident loop must publish transaction-derived grouped "
           "verifier evidence for both modes because captured iterations do not re-enter "
           "host instrumentation.";
    EXPECT_NE(
        resident_generation_runner.find(
            "static_cast<double>(transactions)"),
        std::string::npos)
        << "Grouped verifier evidence must use the terminal device ledger's "
           "exact transaction count.";
    EXPECT_EQ(
        resident_generation_runner.find(
            "materializeDeviceSpeculativeOutcomesForHostResponse("),
        std::string::npos)
        << "Production device-resident generation must not enter the per-transaction compatibility bridge.";
    EXPECT_EQ(
        resident_generation_runner.find(
            "copyDeviceSpeculativeOutcomesToHostForDiagnostics("),
        std::string::npos)
        << "Production device-resident generation must not enter the diagnostic compact-outcome probe.";

    EXPECT_NE(
        dynamic_parent_admission.find(
            "use_grouped_outcome_device_resident_publication_verifier"),
        std::string::npos);
    EXPECT_NE(dynamic_parent_admission.find(
        "hosted_dynamic_continuation=isHostedDynamicMTPContinuation(mtp);"), std::string::npos);
    EXPECT_NE(dynamic_parent_admission.find(
        "requested_speculative_draft_count=hosted_dynamic_continuation?0:currentMTPDraftDepth(mtp);"), std::string::npos)
        << "A retained hosted continuation takes its first exact width from "
           "the device admission ticket, never from the dormant host learner.";
    EXPECT_NE(
        dynamic_parent_admission.find(
            "transaction_draft_capacity=hosted_dynamic_continuation?effectiveMTPMaxDraftDepth(mtp):materialize_dynamic_generation_loop_this_step&&generation_execution_policy==DeviceGenerationExecutionPolicy::NativeConditionalGraph?effectiveMTPMaxDraftDepth(mtp):requested_speculative_draft_count;"),
        std::string::npos)
        << "Native conditional capture admits its maximum envelope, while a "
           "hosted continuation uses that capacity only for response admission. "
           "Its model work must enter the retained family through ticket zero.";
    const auto continuation_prepare = decode_step_text.find(
        "runner_->prepareDeviceResidentGenerationContinuation(mode)");
    const auto continuation_finish = decode_step_text.find(
        "DeviceGenerationFirstTransaction::AdmissionTicket");
    ASSERT_NE(continuation_prepare, std::string::npos);
    ASSERT_NE(continuation_finish, std::string::npos);
    EXPECT_LT(continuation_prepare, continuation_finish);
    EXPECT_NE(dynamic_parent_admission.find(
        "transaction_draft_capacity<requested_speculative_draft_count"), std::string::npos)
        << "Neither initial-width policy may narrow below the admitted request depth.";
    // A continued response may carry a pending correction whose host token is
    // diagnostic only. Require an authenticated resident scalar when the ready
    // or newly sampled target slot was not already staged by the common setup.
    const auto continuation_entry = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            decode_step_source,
            "        if (hosted_dynamic_continuation)\n        {\n            const auto mode",
            "        std::optional<PrefixStateSnapshot> verifier_replay_base_checkpoint;")));
    const auto continuation_target_guard = continuation_entry.find(
        "if(!first_token_device_target_slot_available)");
    const auto continuation_resident_stage = continuation_entry.find(
        "publishDeviceResidentConditionTokenToTargetSampleSlot(*first_token_resident_state,");
    const auto continuation_target_prepare = continuation_entry.find(
        "prepareDeviceResidentGenerationContinuation(mode)");
    ASSERT_NE(continuation_target_guard, std::string::npos);
    ASSERT_NE(continuation_resident_stage, std::string::npos);
    ASSERT_NE(continuation_target_prepare, std::string::npos);
    EXPECT_LT(continuation_target_guard, continuation_resident_stage);
    EXPECT_LT(continuation_resident_stage, continuation_target_prepare);
    EXPECT_NE(continuation_entry.find("!first_token_resident_state.has_value()"), std::string::npos);
    EXPECT_NE(continuation_entry.find("!first_token_resident_state->coversRequest(0)"), std::string::npos);
    EXPECT_NE(continuation_entry.find("returnfail_after_checkpoint("), std::string::npos);
    EXPECT_EQ(continuation_entry.find("publishForcedDeviceResidentConditionToken("), std::string::npos);
    EXPECT_EQ(continuation_entry.find("materializeDeviceResidentGeneration("), std::string::npos);

    EXPECT_NE(pipeline_original_admission.find(
        "if(rank_topology_)returnrank_admission_;returnstages_[terminalIndex()]->active_device_generation_admission_;"),
        std::string::npos)
        << "An original-rank pipeline borrows published admission; a local pipeline borrows the actual tail.";
    EXPECT_NE(pipeline_speculative.find("constauto&tail_admission=originalAdmission();"), std::string::npos);
    EXPECT_NE(pipeline_speculative.find("if(!tail_admission)"), std::string::npos);
    EXPECT_NE(pipeline_speculative.find(
        "constautodepths=deviceGenerationSpeculativeDepthRange(tail_admission->depth_policy);if(!depths)returnfalse;"),
        std::string::npos)
        << "Follower bounds consume the typed projection of the original policy.";
    EXPECT_NE(pipeline_speculative.find(
        "loop.minimum_draft_depth=depths->minimum;loop.maximum_draft_depth=depths->maximum;"),
        std::string::npos);
    EXPECT_EQ(pipeline_speculative.find("stage.active_device_generation_admission_"), std::string::npos);
    EXPECT_EQ(pipeline_speculative.find("beginDeviceResidentGeneration("), std::string::npos);
    EXPECT_NE(pipeline_admission.find(
        "if(hasLocalTail()&&!tailDomain().runner->beginDeviceResidentGeneration(request))returnfalse;"),
        std::string::npos);
    EXPECT_EQ(countOccurrences(pipeline_admission, "beginDeviceResidentGeneration("), 1u)
        << "The original tail is the sole controller admission site.";
    EXPECT_NE(pipeline_admission.find("if(!admitOriginalFollower(i,request))returnfalse;"), std::string::npos);
    EXPECT_NE(pipeline_follower_admission.find("stage.active_device_generation_admission_||"), std::string::npos)
        << "Follower admission must reject an active controller shadow.";
    EXPECT_EQ(pipeline_follower_admission.find("stage.active_device_generation_admission_="), std::string::npos);
    EXPECT_EQ(pipeline_follower_admission.find("beginDeviceResidentGeneration("), std::string::npos);
    EXPECT_EQ(pipeline_admission.find("stage.active_device_generation_admission_="), std::string::npos);
    EXPECT_EQ(
        dynamic_parent_admission.find("primaryDeviceId().is_cuda()"),
        std::string::npos)
        << "Loop selection must consume the typed backend policy rather than "
           "repeat a device-kind guess in request orchestration.";
    EXPECT_NE(
        dynamic_parent_admission.find(
            "mtp.depth_policy.mode==MTPDepthPolicyMode::Dynamic"),
        std::string::npos);
    EXPECT_EQ(
        dynamic_parent_admission.find("recordMTPDepthObservation("),
        std::string::npos)
        << "Admission must not update a second host-owned dynamic controller.";
    EXPECT_EQ(
        dynamic_parent_admission.find("mtp_depth_controller_->recordStep("),
        std::string::npos)
        << "The device generation controller is the sole dynamic-depth writer.";

    const size_t greedy_resident_generation = decode_step_text.find(
        "completeDeviceResidentGeneration(publication_request,DeviceGenerationSamplingMode::Greedy");
    const size_t greedy_host_bridge = decode_step_text.find(
        "grouped_outcome_greedy_device_outcome_host_bridge");
    ASSERT_NE(greedy_resident_generation, std::string::npos);
    EXPECT_EQ(greedy_host_bridge, std::string::npos)
        << "Grouped greedy generation is terminally owned by the selected device "
           "execution policy; no per-transaction compatibility D2H bridge may remain.";
    EXPECT_EQ(
        decode_step_text.find(
            "grouped_outcome_stochastic_device_outcome_host_bridge"),
        std::string::npos)
        << "Grouped stochastic generation must obey the same terminal-ledger contract.";

    EXPECT_NE(
        conditional_builder.find(
            "cudaGraphConditionalHandleCreate(&condition,graph_,0,cudaGraphCondAssignDefault)"),
        std::string::npos);
    EXPECT_NE(
        conditional_builder.find("initial_predicate_node=prelude.tail"),
        std::string::npos);
    EXPECT_NE(
        conditional_builder.find(
            "cudaGraphAddNode(&conditional_node,graph_,&initial_predicate_node"),
        std::string::npos)
        << "The WHILE node must consume the live controller before iteration zero.";
    EXPECT_NE(
        conditional_builder.find(
            "validateCudaConditionalBodyFragmentGraph("),
        std::string::npos)
        << "Every source fragment must be recursively authenticated before "
           "conditional composition.";
    EXPECT_NE(
        conditional_fragment_lowerer.find(
            "updateDeviceControlledFragmentCondition"),
        std::string::npos)
        << "Conditional transaction fragments must lower to a device-read IF node.";
    EXPECT_NE(
        conditional_fragment_lowerer.find("cudaGraphCondTypeIf"),
        std::string::npos);
    // Local sampling belongs behind request health; collective arrival cannot
    // be guarded by the follower's stale prior command. The shared prelude
    // performs that exchange before the loop's live continuation check.
    const auto fixed_builder = sliceBetween(
        conditional_builder,
        "boolCUDAGraphCapture::buildDeviceControlledWhileLoop(",
        "boolCUDAGraphCapture::buildDeviceControlledSelectorWhileLoop(");
    const auto fixed_body = sliceBetween(
        fixed_builder, "cudaGraph_tloop_body=",
        "cudaGraphNode_tpredicate_node=");
    const auto selector_builder = sliceBetween(
        conditional_builder,
        "boolCUDAGraphCapture::buildDeviceControlledSelectorWhileLoop(",
        "returntransaction_tail!=nullptr;");
    for (const auto *region : {&fixed_body, &selector_builder})
    {
        EXPECT_EQ(countOccurrences(*region, "appendDeviceControlledFragment("), 1u)
            << "Each named program region must reuse the one typed fragment-lowering authority.";
    }
    const auto initialization_builder = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            cuda_capture,
            "DeviceControlledFragmentAppendResult appendGuardedLoopInitialization(",
            "#endif")));
    EXPECT_NE(initialization_builder.find("cudaGraphCondTypeIf"), std::string::npos);
    EXPECT_NE(initialization_builder.find(
        "cudaGraphConditionalHandleCreate(&initialization_condition,graph,0,cudaGraphCondAssignDefault)"),
        std::string::npos)
        << "CUDA IF and WHILE nodes require distinct native conditional handles.";
    EXPECT_NE(initialization_builder.find(
        "cudaGraphKernelNodeSetParams(entry_predicate,&initialization_predicate)"),
        std::string::npos);
    const auto prelude = removeAsciiWhitespace(stripCommentsAndStringLiterals(sliceBetween(
        cuda_capture, "DeviceControlledFragmentAppendResult appendLoopPrelude(", "#endif")));
    const auto admitted = prelude.find("appendGuardedLoopInitialization(");
    const auto arrived = prelude.find("appendLoopEntry(");
    const auto checked = prelude.find("cudaGraphAddKernelNode(&result.tail,graph,dependency?");
    ASSERT_NE(admitted, std::string::npos);
    ASSERT_NE(arrived, std::string::npos);
    ASSERT_NE(checked, std::string::npos);
    EXPECT_LT(admitted, arrived) << "First-token EOS must still be published to followers.";
    EXPECT_LT(arrived, checked) << "A follower cannot read the prior request's command before arrival.";
    EXPECT_NE(fixed_builder.find("appendLoopPrelude("), std::string::npos);
    EXPECT_NE(selector_builder.find("appendLoopPrelude("), std::string::npos);
    EXPECT_EQ(
        cuda_capture.find("lowerCudaConditionalBodyEventHandoffs"),
        std::string::npos)
        << "Composition must never repair producer lifecycle events after capture.";
    EXPECT_EQ(
        cuda_capture.find("contractCudaEventNode"),
        std::string::npos)
        << "Forbidden event nodes are fatal producer defects, not graph edges "
           "for the parent to rewrite.";
}

/**
 * @brief Lock stochastic verifier target preparation into one device graph.
 *
 * Device-history penalties and compact target-distribution construction are a
 * single serial-sampling transaction. Splitting those calls lets a parent MTP
 * graph omit penalties, consume stale logits, or publish the wrong producer
 * stream. This source contract makes the typed stage device-only, requires a
 * strict monolithic graph, and forbids the canonical single-request production
 * lanes from invoking the two old operations independently.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     StochasticVerifierTargetPreparationIsOneStrictDeviceGraph)
{
    const auto root = repoRoot();
    const auto stage_source = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPStochasticTargetDistributionStage.cpp");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto runner_source = readFile(
        root / "src/v2/execution/runner/OrchestrationRunner.cpp");

    const auto stage_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            stage_source,
            "bool MTPStochasticTargetDistributionStage::execute(IDeviceContext *ctx)",
            "size_t MTPStochasticTargetDistributionStage::estimatedFlops() const")));
    const auto captured_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "executeMTPStochasticTargetDistributionCaptured(",
            "bool DeviceGraphOrchestrator::materializeMTPStochasticOutcomeGraph(")));
    const auto public_build = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "buildCapturedStochasticVerifierTargetDistributions(",
            "bool DeviceGraphOrchestrator::buildStochasticDistributionsOnDevice(")));
    const auto mtp_decode = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            runner_source,
            "GenerationResult OrchestrationRunner::decodeStepMTP()",
            "bool OrchestrationRunner::freezeMoEExpertOverlayPlanForLoadedModel()")));

    EXPECT_NE(stage_execute.find("requireGPUStream()"), std::string::npos);
    EXPECT_EQ(
        stage_execute.find(
            "enqueueConfigureMTPGreedyPenaltyPolicyDevice("),
        std::string::npos);
    EXPECT_NE(
        public_build.find("consumeMTPRequestPenaltyPolicyOnDevice("),
        std::string::npos);
    EXPECT_EQ(
        stage_execute.find("enqueueApplyMTPPenaltiesToF32RowsDevice("),
        std::string::npos);
    EXPECT_NE(
        stage_execute.find(
            "enqueueBuildTopKTopPDistributionsF32Device("),
        std::string::npos);

    EXPECT_NE(stage_execute.find("enqueueBuildTopKTopPDistributionsF32WithHistoryDevice("),
              std::string::npos);

    const std::array<const char *, 14> forbidden = {
        "cudaMalloc",
        "hipMalloc",
        "cudaFree",
        "hipFree",
        "cudaMemcpy",
        "hipMemcpy",
        "hostToDevice",
        "deviceToHost",
        "synchronizeStream",
        "synchronizeDevice",
        "cudaStreamSynchronize",
        "hipStreamSynchronize",
        "addHostCallback",
        "enqueueHostCallback"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(stage_execute.find(needle), std::string::npos)
            << "Captured target-preparation stage contains forbidden work: "
            << needle;
    }

    EXPECT_NE(
        captured_execute.find("GraphReplayPlanPolicy::RequireFullGraph"),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("orderCaptureStreamAfter("),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("orderStreamAfterCapture("),
        std::string::npos);
    EXPECT_EQ(
        captured_execute.find("GraphReplayPlanPolicy::AllowSegmented"),
        std::string::npos);
    EXPECT_EQ(
        captured_execute.find("synchronizeStream("),
        std::string::npos);
    EXPECT_EQ(
        captured_execute.find("synchronizeDevice("),
        std::string::npos);

    EXPECT_NE(
        public_build.find(
            "peekPendingLogitsStream(PendingLogitsStreamRole::AllPositionVerifier)"),
        std::string::npos)
        << "The captured transaction must consume the exact verifier producer.";
    EXPECT_EQ(
        public_build.find("explicitGPUStreamForOperation("),
        std::string::npos)
        << "A missing verifier producer stream is fatal, not replaceable.";

    EXPECT_EQ(
        countOccurrences(
            mtp_decode,
            "buildCapturedStochasticVerifierTargetDistributions("),
        1U)
        << "The scalar GPU stochastic verifier must use exactly one combined "
           "captured target-and-bonus transaction.";
    EXPECT_EQ(
        mtp_decode.find(
            "applyDeviceOwnedMTPPenaltiesToLogitRows(DeviceLogitsSource::AllPosition"),
        std::string::npos)
        << "Verifier penalties may not remain a separately callable production step.";
}

/**
 * @brief Lock MTP proposal sampling behind one strict device graph.
 *
 * The sidecar-to-proposal boundary is latency-sensitive and ordering-critical.
 * This contract prevents a later edit from restoring eager argmax, inventing a
 * replacement stream, or adding host diagnostics to the deferred production
 * lane. Optional branch penalties and argmax publication remain one typed,
 * monolithic, exportable transaction.
 */
TEST(Test__GpuWorkspaceAllocationPolicy,
     MTPDraftPublicationIsOneStrictDeviceGraph)
{
    const auto root = repoRoot();
    const auto stage_source = readFile(
        root /
        "src/v2/execution/compute_stages/stages/MTPDraftTokenPublicationStage.cpp");
    const auto orchestrator_source = readFile(
        root /
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");

    const auto stage_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            stage_source,
            "bool MTPDraftTokenPublicationStage::execute(IDeviceContext *ctx)",
            "size_t MTPDraftTokenPublicationStage::estimatedFlops() const")));
    const auto captured_execute = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::executeMTPDraftTokenPublicationCaptured(",
            "materializeMTPStochasticTargetDistributionGraph(")));
    const auto public_publish = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::publishCapturedMTPDraftToken(",
            "bool DeviceGraphOrchestrator::sampleStochasticDraftProposalOnDeviceImpl(")));
    const auto deferred_impl = removeAsciiWhitespace(
        stripCommentsAndStringLiterals(sliceBetween(
            orchestrator_source,
            "bool DeviceGraphOrchestrator::sampleStochasticDraftProposalOnDeviceImpl(",
            "int DeviceGraphOrchestrator::sampleStochasticDraftProposalOnDevice(")));

    EXPECT_NE(stage_execute.find("requireGPUStream()"), std::string::npos);
    EXPECT_NE(
        stage_execute.find(
            "enqueueApplyMTPBranchPenaltiesToF32RowDevice("),
        std::string::npos);
    EXPECT_NE(
        stage_execute.find(
            "enqueueArgmaxF32BatchedRowsAndPublishMTPChainDevice("),
        std::string::npos);
    EXPECT_NE(
        stage_execute.find("next_chain_condition_token_device"),
        std::string::npos)
        << "The exact argmax producer must publish the chained condition token.";
    EXPECT_NE(
        stage_execute.find("next_chain_position_id_device"),
        std::string::npos)
        << "The exact argmax producer must advance the chained position mailbox.";
    EXPECT_NE(
        stage_execute.find("chain_position_increment"),
        std::string::npos)
        << "Chained position advancement must be explicit capture-time policy.";
    EXPECT_EQ(
        stage_execute.find("enqueueArgmaxF32BatchedRowsDevice("),
        std::string::npos)
        << "Draft publication may not bypass producer-owned sidecar publication.";

    const std::array<const char *, 14> forbidden = {
        "cudaMalloc",
        "hipMalloc",
        "cudaFree",
        "hipFree",
        "cudaMemcpy",
        "hipMemcpy",
        "hostToDevice",
        "deviceToHost",
        "synchronizeStream",
        "synchronizeDevice",
        "cudaStreamSynchronize",
        "hipStreamSynchronize",
        "addHostCallback",
        "enqueueHostCallback"};
    for (const char *needle : forbidden)
    {
        EXPECT_EQ(stage_execute.find(needle), std::string::npos)
            << "Captured draft-publication stage contains forbidden work: "
            << needle;
    }

    EXPECT_NE(
        captured_execute.find("GraphReplayPlanPolicy::RequireFullGraph"),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("orderCaptureStreamAfter("),
        std::string::npos);
    EXPECT_NE(
        captured_execute.find("orderStreamAfterCapture("),
        std::string::npos);
    EXPECT_EQ(
        captured_execute.find("GraphReplayPlanPolicy::AllowSegmented"),
        std::string::npos);
    EXPECT_EQ(captured_execute.find("synchronizeStream("), std::string::npos);
    EXPECT_EQ(captured_execute.find("synchronizeDevice("), std::string::npos);

    EXPECT_NE(
        public_publish.find(
            "consumePendingLogitsStream(PendingLogitsStreamRole::MTPSidecar"),
        std::string::npos)
        << "Draft publication must take the exact sidecar producer.";
    EXPECT_EQ(
        public_publish.find("explicitGPUStreamForOperation("),
        std::string::npos)
        << "A missing sidecar producer is fatal, not replaceable.";
    EXPECT_NE(
        public_publish.find("recordStochasticDraftSampleReady("),
        std::string::npos);

    EXPECT_NE(
        deferred_impl.find("publishCapturedMTPDraftToken("),
        std::string::npos)
        << "The deferred production sampler must exercise the captured stage.";
    EXPECT_EQ(
        deferred_impl.find("enqueueArgmaxF32BatchedRowsDevice("),
        std::string::npos)
        << "Deferred production may not retain an eager argmax implementation.";
    EXPECT_EQ(
        deferred_impl.find("mtp_publication_diagnostics"),
        std::string::npos)
        << "Deferred production diagnostics may not introduce a D2H token read.";
}

/** @brief Canonical raw-logit rows receive original admitted storage before any helper captures them. */
TEST(Test__GpuWorkspaceAllocationPolicy, CanonicalMTPLogitsReserveOriginalArenaStorageBeforeCapture)
{
    const auto source = readFile(repoRoot() / "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const auto family = sliceBetween(source,
        "kMTPGraphTensorFamily{", "for (const BufferId id : kMTPGraphTensorFamily)");
    ASSERT_FALSE(family.empty());
    EXPECT_NE(family.find("BufferId::LOGITS,"), std::string::npos);
    EXPECT_NE(family.find("BufferId::LOGITS_LOCAL,"), std::string::npos);
    EXPECT_NE(family.find("BufferId::MTP_LOGITS,"), std::string::npos);
    EXPECT_NE(family.find("BufferId::MTP_LOGITS_GATHERED,"), std::string::npos);
    const auto initialization = sliceBetween(source,
        "bool DeviceGraphOrchestrator::initializeBuffers(",
        "bool DeviceGraphOrchestrator::initializeMTPKVCaches(");
    const auto allocation = initialization.find("arena_->allocateDeviceStorage(id, state_.device_id)");
    const auto original_family = initialization.find("kMTPGraphTensorFamily{");
    ASSERT_NE(original_family, std::string::npos);
    ASSERT_NE(allocation, std::string::npos);
    EXPECT_LT(original_family, allocation);
    const auto owner_loop = sliceBetween(initialization,
        "for (const BufferId id : kMTPGraphTensorFamily)",
        "if (!arena_->isRegistered(BufferId::MTP_LOGITS))");
    EXPECT_NE(owner_loop.find("arena_->isRegistered(id)"), std::string::npos);
    EXPECT_NE(owner_loop.find("arena_->getSharedTensor(id)"), std::string::npos);
    EXPECT_NE(owner_loop.find("!tensor->gpu_data_ptr()"), std::string::npos);
    EXPECT_NE(owner_loop.find("*tensor_device != state_.device_id"), std::string::npos);
    EXPECT_EQ(owner_loop.find("createFP32"), std::string::npos);
    EXPECT_EQ(owner_loop.find("markWritten"), std::string::npos);
    const auto eager = sliceBetween(source,
        "bool DeviceGraphOrchestrator::materializeForwardGraphForShape(",
        "bool DeviceGraphOrchestrator::materializeCPUCurrentBatchLLEPTransaction(");
    // Eager workspace sizing cannot substitute for the original arena root
    // allocation, and the helper cannot capture until sizing has completed.
    ASSERT_FALSE(eager.empty());
    const auto workspace = eager.find("ensureDeviceWorkspaceAllocated(");
    const auto capture_helpers = eager.find("materializeMTPTerminalHiddenPublicationGraphs()");
    ASSERT_NE(workspace, std::string::npos);
    ASSERT_NE(capture_helpers, std::string::npos);
    EXPECT_LT(workspace, capture_helpers);
}
