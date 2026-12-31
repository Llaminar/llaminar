/**
 * @file DeepSeekV4DeviceVisionTower.h
 * @brief CUDA DeepSeek-V4 vision tower: placement policy, admitted byte layout and the device owner.
 *
 * Placement: the tower runs where the text model's continuation runs. A CUDA
 * continuation selects this device tower; a CPU continuation keeps the host
 * tower (DeepSeekV4VisionEncoder). There is no fallback between them: a
 * selected device tower that cannot be admitted or loaded fails startup.
 *
 * Mathematics: identical to the host tower (official ``inference/vision.py``),
 * with BF16 GEMM operands and FP32 accumulation on tensor cores (cuBLAS):
 *  - weights stay BF16 on the device (the mmproj's own precision; an F16/F32
 *    projector is rounded to BF16 once at load);
 *  - the residual stream, norms, RoPE, softmax statistics, biases and the final
 *    aligner rows are FP32; every GEMM input (normed activations, attention
 *    probabilities, SwiGLU/GELU outputs, the unfolded aligner input) is rounded
 *    to BF16 exactly once before its GEMM, as the official BF16 tower does;
 *  - attention is bidirectional over the image's patches, computed per head on
 *    query-row tiles ([tile, N] scores, never [N, N]).
 * Results are therefore close to, not byte-identical with, the host FP32 tower;
 * see Test__DeepSeekV4DeviceVisionTower for the measured tolerances.
 *
 * Memory: one TransferEngine device allocation holds the weights and the
 * workspace. Its exact size (VisionDeviceTowerLayout::totalBytes) is the
 * PhysicalMemoryOwner::VisionDeviceTower BOM line on the CUDA continuation and
 * is claimed through PhysicalMemoryAuthority when the tower is created. The
 * workspace covers one image at the admitted maximum resolution; the images of
 * a request (at most kMaxImagesPerRequest) are encoded one after another on the
 * single request-admission stream, so stream order makes the reuse safe and
 * each image writes its rows straight into the participant's bank.
 */
#pragma once

#include "DeepSeekV4VisionEncoder.h"
#include "../../execution/PromptEmbeddingDeviceEncoder.h"
#include "../../planning/VisionTowerMemoryDemand.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
    class PhysicalMemoryAuthority;
}

namespace llaminar2::deepseek4
{
    /** @brief Where the DeepSeek-V4 vision tower executes. */
    enum class VisionTowerPlacement : std::uint8_t
    {
        Host,       ///< DeepSeekV4VisionEncoder on the rank's CPU (CPU continuation).
        CUDADevice, ///< DeepSeekV4DeviceVisionTower on the CUDA continuation device.
    };

    /**
     * @brief Select the tower for the text model's continuation device.
     * @param continuation Device that owns the prompt-embedding bank.
     * @param force_host When true, explicitly run the tower on host RAM even for a CUDA continuation.
     * @return CUDADevice for a CUDA continuation (unless @p force_host), Host for a CPU continuation or @p force_host.
     * @throws std::invalid_argument for ROCm (DeepSeek-V4 is ROCm-unimplemented)
     *         or an invalid device.
     */
    VisionTowerPlacement selectVisionTowerPlacement(DeviceId continuation, bool force_host = false);

    /** @brief One byte region of the device allocation. */
    struct VisionDeviceRegion
    {
        std::size_t offset = 0; ///< Byte offset in the tower allocation (256-byte aligned).
        std::size_t bytes = 0;  ///< Region size.
    };

    /**
     * @brief Exact device byte layout of the tower: weights, then the one-image workspace.
     *
     * Single authority for the admitted VisionDeviceTower bytes and the regions
     * the CUDA owner binds. Matrices are BF16 [out, in] row-major; the patch
     * embedding's K is padded to a multiple of 8 (16-byte rows for tensor-core
     * GEMMs) with zero weights; gate and up are stacked into one [2I, D] matrix.
     */
    struct VisionDeviceTowerLayout
    {
        /** @brief Weights of one ViT block. */
        struct Block
        {
            VisionDeviceRegion ln1, qkv_w, qkv_b, out_w, out_b, ln2, gate_up_w, down_w;
        };

        static constexpr std::size_t kAlignment = 256;            ///< Region alignment.
        static constexpr int kAttentionRowTile = 512;              ///< Query rows per score tile.
        static constexpr std::size_t kBlasWorkspaceBytes = 32u << 20; ///< cuBLAS workspace (Hopper/Blackwell guidance).

        VisionTowerGeometry geometry;
        int patch_k_padded = 0;   ///< Patch width rounded up to a multiple of 8.
        int max_patches = 0;      ///< Workspace patch rows N.
        int max_slots = 0;        ///< Workspace aligner rows L.
        int attention_rows = 0;   ///< Query-row tile min(N, kAttentionRowTile).

        // Weights.
        VisionDeviceRegion patch_w, patch_b, post_ln, mm1_w, mm1_b, mm2_w, mm2_b, sentinels, inv_freq;
        std::vector<Block> blocks;
        // Workspace (one image at maximum resolution).
        VisionDeviceRegion patches_f32, patches_bf16, residual, gemm_out, normed, qkv, attention, hidden,
            scores, probs, rope_cos, rope_sin, perm, blas_workspace;

        std::size_t weight_bytes = 0;    ///< End of the weight regions.
        std::size_t workspace_bytes = 0; ///< Workspace bytes after weight_bytes.

        /** @return Complete admitted device bytes (weights + workspace). */
        [[nodiscard]] std::size_t totalBytes() const noexcept { return weight_bytes + workspace_bytes; }

        /** @brief Plan every region for a validated geometry. */
        static VisionDeviceTowerLayout plan(const VisionTowerGeometry &geometry);
    };

    /**
     * @brief Metadata-only physical-memory demand of the tower selected for @p continuation.
     * @param path deepseek4v mmproj (header and tensor directory only, no payload).
     * @param text_dim Text-model width the projector must match.
     * @param continuation Device that owns the prompt-embedding bank.
     * @return Host placement: VisionHostTower = host weights + encode workspace.
     *         CUDA placement: VisionDeviceTower = VisionDeviceTowerLayout::totalBytes()
     *         on @p continuation, VisionHostTower = the transient parsed
     *         projector during load + visionPreparedRequestHostBytes().
     */
    VisionTowerMemoryDemand visionTowerMemoryDemand(const std::string &path, const IMPIContext &mpi, int text_dim,
                                                    DeviceId continuation, bool force_host = false);

    /**
     * @brief Device vision tower on one CUDA device; implements the bank-row producer.
     *
     * Created once at startup after the rank's PhysicalMemoryAuthority is
     * published. Immutable afterwards except for the reused workspace.
     */
    class DeepSeekV4DeviceVisionTower final : public IPromptEmbeddingDeviceEncoder
    {
    public:
        /**
         * @brief Upload a parsed host tower's weights to @p device.
         * @param host Parsed projector (its BF16/F16/F32 matrices are copied, not retained).
         * @param device Exact CUDA device of the continuation participant.
         * @param memory Rank authority; claims VisionDeviceTower for the complete layout.
         * @throws PhysicalMemoryCapacityExhausted / std::invalid_argument when the
         *         bytes are not admitted for @p device; std::runtime_error on CUDA failure.
         */
        static std::shared_ptr<const DeepSeekV4DeviceVisionTower> create(const DeepSeekV4VisionEncoder &host,
                                                                         DeviceId device,
                                                                         PhysicalMemoryAuthority &memory);

        /**
         * @brief Load a deepseek4v mmproj and create the device tower (the host copy is transient).
         * @param text_dim Text-model width the projector must match.
         */
        static std::shared_ptr<const DeepSeekV4DeviceVisionTower> load(const std::string &path, const IMPIContext &mpi,
                                                                       int text_dim, DeviceId device,
                                                                       PhysicalMemoryAuthority &memory);

        ~DeepSeekV4DeviceVisionTower() override;
        DeepSeekV4DeviceVisionTower(const DeepSeekV4DeviceVisionTower &) = delete;
        DeepSeekV4DeviceVisionTower &operator=(const DeepSeekV4DeviceVisionTower &) = delete;

        [[nodiscard]] DeviceId device() const noexcept override;
        [[nodiscard]] int width() const noexcept override;
        [[nodiscard]] std::size_t learnedRowCount() const noexcept override { return kImageSentinelCount; }
        /** @return The parsed host projector's projectorIdentity(), fixed at create(). */
        [[nodiscard]] std::uint64_t producerIdentity() const noexcept override;
        void validate(std::span<const PromptImagePatches> images) const override;
        void encodeIntoBank(std::span<const PromptImagePatches> images, float *bank_rows,
                            std::size_t bank_row_capacity, void *stream) const override;

        /** @return Preprocessing geometry of this projector (shared with the host pipeline). */
        [[nodiscard]] const VisionPreprocessConfig &preprocessConfig() const noexcept;
        /** @return Bound device layout. */
        [[nodiscard]] const VisionDeviceTowerLayout &layout() const noexcept;
        /** @return Bytes claimed from PhysicalMemoryAuthority (== layout().totalBytes()). */
        [[nodiscard]] std::size_t claimedBytes() const noexcept;

        /**
         * @brief Observer of one layer output: (device pointer, element count, BF16 storage).
         * @details Called on the host right after the producing work is
         * enqueued on the encode stream; the pointer stays valid until the
         * next enqueue on that stream. Diagnostics only.
         */
        using LayerObserver = std::function<void(const void *, std::size_t, bool)>;

        /**
         * @brief Diagnostic encode of one image with layer observation (tests only).
         * @details Observes, in order: the FP32 residual [N, D] after each block,
         * the BF16 final-norm output [N, D] and the FP32 block-ordered aligner
         * rows [L, T] (written to tower scratch, not a bank). The production
         * path (encodeIntoBank) has no observer and never reads device state back.
         */
        void encodeImageWithObserver(const PromptImagePatches &image, void *stream,
                                     const LayerObserver &observe) const;

    private:
        struct State;
        explicit DeepSeekV4DeviceVisionTower(std::unique_ptr<State> state);
        std::unique_ptr<State> state_;
    };
} // namespace llaminar2::deepseek4
