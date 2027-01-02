/**
 * @file AMDGPUModuleIdentity.h
 * @brief Identify the loaded Linux amdgpu module for native context admission.
 *
 * DKMS modules can publish MODULE_VERSION and srcversion. Distribution in-tree
 * modules (such as stock Debian 13 kernels with CONFIG_MODULE_SRCVERSION_ALL
 * disabled) may omit version and/or srcversion while exposing the linked
 * module's original GNU build ID through sysfs notes/.note.gnu.build-id.
 * Built-in kernels (CONFIG_DRM_AMDGPU=y) expose /sys/module/amdgpu without
 * initstate or module notes and bind the linked vmlinux GNU build ID from
 * /sys/kernel/notes. All forms bind the loaded kernel release and a unique
 * binary/source fingerprint without weakening fail-closed admission.
 */
#pragma once

#include <cstring>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace llaminar2 {

/** @brief Original source and version inputs to the ROCm worker's driver digest. */
struct AMDGPUModuleIdentity {
    std::string version;
    std::string source;

    /**
     * @brief Read identity from the loaded module and the running kernel.
     * @param module Sysfs directory of the loaded or built-in amdgpu module.
     * @param release Kernel release returned by uname.
     * @param kernelNotes Optional path to /sys/kernel/notes for built-in CONFIG_DRM_AMDGPU=y.
     * @return Exact version and source bytes, preserving existing versioned/srcversion receipts.
     * @throws std::runtime_error When a required identity is absent or malformed.
     */
    static AMDGPUModuleIdentity observe(const std::filesystem::path& module,
                                       const std::string& release,
                                       const std::filesystem::path& kernelNotes = {}) {
        if (release.empty()) throw std::runtime_error("Missing running kernel release");
        const auto versionPath = module / "version";
        const auto srcversionPath = module / "srcversion";
        const auto notePath = module / "notes/.note.gnu.build-id";
        const bool hasVersion = std::filesystem::exists(versionPath);
        const bool hasSrcversion = std::filesystem::exists(srcversionPath);
        std::string cachedBuildId;
        const auto resolveBuildId = [&]() -> const std::string& {
            if (!cachedBuildId.empty()) return cachedBuildId;
            if (std::filesystem::exists(notePath)) {
                cachedBuildId = linkedBuildId(read(notePath));
            } else if (!kernelNotes.empty() &&
                       std::filesystem::is_directory(module) &&
                       !std::filesystem::exists(module / "initstate") &&
                       !std::filesystem::exists(module / "notes")) {
                cachedBuildId = linkedKernelBuildId(read(kernelNotes));
            } else {
                cachedBuildId = linkedBuildId(read(notePath));
            }
            return cachedBuildId;
        };
        auto source = hasSrcversion ? read(srcversionPath) : resolveBuildId();
        auto version = hasVersion ? read(versionPath) : resolveBuildId();
        return {version + ":" + release, std::move(source)};
    }

private:
    /** @brief Read an original module attribute, retaining any terminal newline or binary zeroes. */
    static std::string read(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot read amdgpu module identity: " + path.string());
        std::string bytes{std::istreambuf_iterator<char>(file), {}};
        if (file.bad() || bytes.empty())
            throw std::runtime_error("Incomplete amdgpu module identity: " + path.string());
        return bytes;
    }

    /** @brief Format raw GNU build ID descriptor bytes as lowercase hex with a stable prefix. */
    static std::string formatBuildId(std::string_view prefix, std::string_view desc) {
        std::string id;
        id.reserve(prefix.size() + desc.size() * 2);
        id.append(prefix);
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char byte : desc) {
            id += hex[byte >> 4];
            id += hex[byte & 15];
        }
        return id;
    }

    /** @brief Decode the single native-endian GNU ELF note exported by the kernel. */
    static std::string linkedBuildId(const std::string& note) {
        Elf32_Nhdr header{};
        constexpr char owner[] = "GNU";
        constexpr auto offset = sizeof(header) + sizeof(owner);
        if (note.size() >= offset) std::memcpy(&header, note.data(), sizeof(header));
        if (header.n_type != NT_GNU_BUILD_ID || header.n_namesz != sizeof(owner) ||
            header.n_descsz == 0 || note.size() < offset ||
            (note.size() - offset) != ((static_cast<std::size_t>(header.n_descsz) + 3) & ~std::size_t{3}) ||
            std::memcmp(note.data() + sizeof(header), owner, sizeof(owner)) != 0)
            throw std::runtime_error("Invalid amdgpu GNU build ID note");
        return formatBuildId("amdgpu-build-id-", std::string_view(note).substr(offset, header.n_descsz));
    }

    /** @brief Decode the unique GNU build ID note from a concatenated /sys/kernel/notes ELF note stream. */
    static std::string linkedKernelBuildId(const std::string& notes) {
        constexpr char owner[] = "GNU";
        std::string found;
        std::size_t pos = 0;
        while (pos < notes.size()) {
            if (notes.size() - pos < sizeof(Elf32_Nhdr))
                throw std::runtime_error("Invalid kernel GNU build ID note");
            Elf32_Nhdr header{};
            std::memcpy(&header, notes.data() + pos, sizeof(header));
            pos += sizeof(header);
            const auto nameSize = static_cast<std::size_t>(header.n_namesz);
            const auto descSize = static_cast<std::size_t>(header.n_descsz);
            const auto alignedName = (nameSize + 3u) & ~std::size_t{3};
            const auto alignedDesc = (descSize + 3u) & ~std::size_t{3};
            if (alignedName < nameSize || alignedDesc < descSize ||
                notes.size() - pos < alignedName ||
                notes.size() - pos - alignedName < alignedDesc)
                throw std::runtime_error("Invalid kernel GNU build ID note");
            const auto nameOffset = pos;
            const auto descOffset = pos + alignedName;
            pos = descOffset + alignedDesc;
            if (header.n_type == NT_GNU_BUILD_ID &&
                nameSize == sizeof(owner) &&
                std::memcmp(notes.data() + nameOffset, owner, sizeof(owner)) == 0) {
                if (descSize == 0 || !found.empty())
                    throw std::runtime_error("Invalid kernel GNU build ID note");
                found = formatBuildId("amdgpu-kernel-build-id-",
                                      std::string_view(notes).substr(descOffset, descSize));
            }
        }
        if (found.empty()) throw std::runtime_error("Invalid kernel GNU build ID note");
        return found;
    }
};
}
