/**
 * @file Test__NativeRuntimePolicyPortability.cpp
 * @brief Replay portable native resource classes independently from strict live physical selectors.
 */
#include "backends/NativeContextRuntimePolicy.h"
#include "backends/rocm/AMDGPUModuleIdentity.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <array>
#include <optional>
namespace llaminar2::test {
/** @test Authenticate versioned, srcversion-less in-tree, and GNU build-ID amdgpu module identities. */
TEST(NativeRuntimePolicyPortability, LoadedAMDGPUModuleRetainsOriginalIdentity) {
    std::string pattern = (::testing::TempDir() + "/amdgpu-module-XXXXXX");
    ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
    const std::filesystem::path module(pattern);
    struct Cleanup {
        std::filesystem::path directory;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(directory, error); }
    } cleanup{module};
    std::filesystem::create_directory(module / "notes");
    std::ofstream(module / "initstate") << "live\n";
    std::ofstream(module / "srcversion") << "source\n";
    std::ofstream(module / "version") << "dkms\n";
    const auto versioned = AMDGPUModuleIdentity::observe(module, "release");
    EXPECT_EQ(versioned.version, "dkms\n:release");
    EXPECT_EQ(versioned.source, "source\n");
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, ""), std::runtime_error);

    std::filesystem::remove(module / "version");
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);
    const auto note = module / "notes/.note.gnu.build-id";
    const Elf32_Nhdr header{4, 4, NT_GNU_BUILD_ID};
    const auto writeNote = [&](const char* payload) {
        std::ofstream file(note, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&header), sizeof(header));
        file.write("GNU", 4);
        file.write(payload, 4);
    };
    writeNote("\x00\xff\x08\x10");
    const auto linked = AMDGPUModuleIdentity::observe(module, "release");
    EXPECT_EQ(linked.version, "amdgpu-build-id-00ff0810:release");
    EXPECT_EQ(linked.source, versioned.source);
    writeNote("next");
    EXPECT_NE(AMDGPUModuleIdentity::observe(module, "release").version, linked.version);
    std::filesystem::resize_file(note, sizeof(header) + 5);
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);
    std::ofstream(module / "version");
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);
    std::ofstream(module / "version") << "dkms";
    std::filesystem::remove(module / "srcversion");
    // Malformed build-ID note must still reject when srcversion is absent.
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);

    // Valid build-ID note supplies source when srcversion is absent (e.g. CONFIG_MODULE_SRCVERSION_ALL=n).
    writeNote("\x00\xff\x08\x10");
    const auto versionedNoSrc = AMDGPUModuleIdentity::observe(module, "release");
    EXPECT_EQ(versionedNoSrc.version, "dkms:release");
    EXPECT_EQ(versionedNoSrc.source, "amdgpu-build-id-00ff0810");

    // Stock Debian 13 in-tree amdgpu omits both version and srcversion, retaining build-ID identity.
    std::filesystem::remove(module / "version");
    const auto debianInTree = AMDGPUModuleIdentity::observe(module, "release");
    EXPECT_EQ(debianInTree.version, "amdgpu-build-id-00ff0810:release");
    EXPECT_EQ(debianInTree.source, "amdgpu-build-id-00ff0810");
    writeNote("next");
    const auto debianNext = AMDGPUModuleIdentity::observe(module, "release");
    EXPECT_NE(debianNext.version, debianInTree.version);
    EXPECT_NE(debianNext.source, debianInTree.source);

    // An existing but empty srcversion file must still fail closed.
    std::ofstream(module / "srcversion");
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);

    // Removing both srcversion and the build-ID note leaves no module identity source.
    std::filesystem::remove(module / "srcversion");
    std::filesystem::remove(note);
    std::ofstream(module / "version") << "dkms";
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);
}
/** @test Built-in CONFIG_DRM_AMDGPU=y falls back to /sys/kernel/notes without masking loadable-module failures. */
TEST(NativeRuntimePolicyPortability, BuiltInAMDGPUModuleUsesKernelBuildId) {
    std::string pattern = (::testing::TempDir() + "/amdgpu-builtin-XXXXXX");
    ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
    const std::filesystem::path root(pattern);
    struct Cleanup {
        std::filesystem::path directory;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(directory, error); }
    } cleanup{root};
    const auto module = root / "amdgpu";
    const auto kernelNotes = root / "kernel-notes";
    std::filesystem::create_directory(module);
    std::filesystem::create_directory(module / "parameters");

    const auto appendNote = [](std::ofstream& out, std::string_view name, std::string_view desc, Elf32_Word type) {
        const Elf32_Nhdr header{
            static_cast<Elf32_Word>(name.size()),
            static_cast<Elf32_Word>(desc.size()),
            type,
        };
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
        const char zero[4]{};
        if (const auto pad = (4 - (name.size() % 4)) % 4; pad != 0)
            out.write(zero, static_cast<std::streamsize>(pad));
        out.write(desc.data(), static_cast<std::streamsize>(desc.size()));
        if (const auto pad = (4 - (desc.size() % 4)) % 4; pad != 0)
            out.write(zero, static_cast<std::streamsize>(pad));
    };
    const auto writeKernelNotes = [&](std::string_view buildId, bool includeBuildId = true) {
        std::ofstream out(kernelNotes, std::ios::binary | std::ios::trunc);
        appendNote(out, std::string_view("Linux\0", 6), std::string_view("6.12.124+deb13-amd64\0", 21), 256);
        if (includeBuildId) appendNote(out, std::string_view("GNU\0", 4), buildId, NT_GNU_BUILD_ID);
    };

    writeKernelNotes(std::string_view("\xaa\xbb\xcc\xdd", 4));
    // Without explicit kernelNotes path, built-in sysfs dir with no note still fails closed.
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release"), std::runtime_error);
    // Nonexistent module dir must never resolve via kernelNotes.
    EXPECT_THROW(AMDGPUModuleIdentity::observe(root / "absent", "release", kernelNotes), std::runtime_error);

    const auto builtIn = AMDGPUModuleIdentity::observe(module, "release", kernelNotes);
    EXPECT_EQ(builtIn.version, "amdgpu-kernel-build-id-aabbccdd:release");
    EXPECT_EQ(builtIn.source, "amdgpu-kernel-build-id-aabbccdd");

    // Kernel notes lacking a GNU build ID or truncated must reject.
    writeKernelNotes("", false);
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release", kernelNotes), std::runtime_error);
    writeKernelNotes(std::string_view("\xaa\xbb\xcc\xdd", 4));
    std::filesystem::resize_file(kernelNotes, std::filesystem::file_size(kernelNotes) - 2);
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release", kernelNotes), std::runtime_error);
    writeKernelNotes(std::string_view("\xaa\xbb\xcc\xdd", 4));

    // A loadable module (initstate present) missing its own build-ID note must never fall back to vmlinux notes.
    std::ofstream(module / "initstate") << "live\n";
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release", kernelNotes), std::runtime_error);
    std::filesystem::remove(module / "initstate");

    // A module with a notes directory missing .note.gnu.build-id must also fail closed.
    std::filesystem::create_directory(module / "notes");
    EXPECT_THROW(AMDGPUModuleIdentity::observe(module, "release", kernelNotes), std::runtime_error);
}
/** @test Identical hardware geometry and queue policy do not become a physical-UUID catalog allowlist. */
TEST(NativeRuntimePolicyPortability, PhysicalSelectorsDoNotChangeResourceClass){
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm}){
        const bool cuda=backend==DeviceType::CUDA;
        const auto selector=cuda?"CUDA_VISIBLE_DEVICES=":"ROCR_VISIBLE_DEVICES=";
        const auto queue=cuda?"CUDA_DEVICE_MAX_CONNECTIONS=8":"ROC_AQL_QUEUE_SIZE=128";
        const std::array first{std::string(selector)+"GPU-uuid-first",std::string(queue)};
        const std::array second{std::string(selector)+"GPU-uuid-second",std::string(queue)};
        EXPECT_EQ(NativeContextRuntimePolicy::resourceIdentity(backend,first),NativeContextRuntimePolicy::resourceIdentity(backend,second));
        auto changed=second;changed[1]=cuda?"CUDA_DEVICE_MAX_CONNECTIONS=16":"ROC_AQL_QUEUE_SIZE=256";
        EXPECT_NE(NativeContextRuntimePolicy::resourceIdentity(backend,first),NativeContextRuntimePolicy::resourceIdentity(backend,changed));
    }
}
/** @test Changed live UUID selection rejects even when portable resource policy stays equal. */
TEST(NativeRuntimePolicyPortability, LiveSelectorChangeStillRejects){
    for(const auto& [backend,name]:std::array{std::pair{DeviceType::CUDA,"CUDA_VISIBLE_DEVICES"},std::pair{DeviceType::ROCm,"ROCR_VISIBLE_DEVICES"}}){
        const auto& original=NativeContextRuntimePolicy::original(backend);const auto resource=original.identity(),live=original.liveIdentity();
        const auto* previous=std::getenv(name);const std::optional<std::string> saved=previous?std::optional<std::string>(previous):std::nullopt;
        const auto changed=saved.value_or("")+"-different-physical-UUID";
        ASSERT_EQ(::setenv(name,changed.c_str(),1),0);
        EXPECT_THROW((void)original.identity(),std::logic_error);
        EXPECT_THROW((void)original.liveIdentity(),std::logic_error);
        if(saved)ASSERT_EQ(::setenv(name,saved->c_str(),1),0);else ASSERT_EQ(::unsetenv(name),0);
        EXPECT_EQ(original.identity(),resource);EXPECT_EQ(original.liveIdentity(),live);
    }
}
}
