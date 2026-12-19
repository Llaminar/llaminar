/**
 * @file DeepSeekV4DeviceVisionTower.cpp
 * @brief Device-free half of the DeepSeek-V4 device vision tower: placement policy and byte layout.
 *
 * The layout is the single authority for the VisionDeviceTower BOM line: the
 * runner admits VisionDeviceTowerLayout::totalBytes() on the CUDA continuation
 * and the CUDA owner (kernels/cuda/deepseek4/CUDADeepSeekV4VisionTower.cu)
 * claims and binds exactly these regions. Keeping it device-free lets the
 * admission and selection contracts be tested without an accelerator.
 */
#include "DeepSeekV4DeviceVisionTower.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    const char *visionTowerPlacementName(VisionTowerPlacement placement) noexcept
    {
        switch (placement)
        {
        case VisionTowerPlacement::Host: return "host";
        case VisionTowerPlacement::CUDADevice: return "cuda_device";
        }
        return "unknown";
    }

    VisionTowerPlacement selectVisionTowerPlacement(DeviceId continuation)
    {
        if (continuation.is_cpu()) return VisionTowerPlacement::Host;
        if (continuation.is_cuda()) return VisionTowerPlacement::CUDADevice;
        if (continuation.is_rocm()) throw std::invalid_argument("DeepSeek V4: ROCm unimplemented (vision tower)");
        throw std::invalid_argument("DeepSeek-V4 vision tower placement requires a valid continuation device");
    }

    namespace
    {
        /** @brief Checked a * b for byte sizes. */
        std::size_t mul(std::size_t a, std::size_t b)
        {
            if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
                throw std::overflow_error("DeepSeek-V4 device vision tower layout overflows");
            return a * b;
        }

        /** @brief Sequential 256-byte-aligned region allocator over one device allocation. */
        class RegionCursor
        {
        public:
            VisionDeviceRegion take(std::size_t bytes)
            {
                if (bytes == 0) throw std::invalid_argument("DeepSeek-V4 device vision tower region is empty");
                const std::size_t a = VisionDeviceTowerLayout::kAlignment;
                const std::size_t offset = (end_ + a - 1) / a * a;
                if (offset < end_ || bytes > std::numeric_limits<std::size_t>::max() - offset)
                    throw std::overflow_error("DeepSeek-V4 device vision tower layout overflows");
                end_ = offset + bytes;
                return {offset, bytes};
            }
            [[nodiscard]] std::size_t end() const noexcept { return end_; }
            /** @brief Align the end so the next phase starts on a region boundary. */
            void alignEnd()
            {
                const std::size_t a = VisionDeviceTowerLayout::kAlignment;
                end_ = (end_ + a - 1) / a * a;
            }

        private:
            std::size_t end_ = 0;
        };
    } // namespace

    VisionDeviceTowerLayout VisionDeviceTowerLayout::plan(const VisionTowerGeometry &g)
    {
        g.validate();
        constexpr std::size_t f32 = sizeof(float), bf16 = sizeof(std::uint16_t);
        VisionDeviceTowerLayout l;
        l.geometry = g;
        const std::size_t D = static_cast<std::size_t>(g.dim), I = static_cast<std::size_t>(g.inter),
                          T = static_cast<std::size_t>(g.text_dim), U = static_cast<std::size_t>(g.unfoldWidth()),
                          K = static_cast<std::size_t>(g.patchWidth()), hd = static_cast<std::size_t>(g.headDim()),
                          H = static_cast<std::size_t>(g.heads);
        l.patch_k_padded = static_cast<int>((K + 7) / 8 * 8);
        l.max_patches = g.maxPatches();
        l.max_slots = g.maxSlots();
        if (l.max_patches <= 0 || l.max_slots <= 0)
            throw std::invalid_argument("DeepSeek-V4 device vision tower has no admissible image geometry");
        l.attention_rows = std::min(l.max_patches, kAttentionRowTile);
        const std::size_t Kp = static_cast<std::size_t>(l.patch_k_padded), N = static_cast<std::size_t>(l.max_patches),
                          L = static_cast<std::size_t>(l.max_slots), Ta = static_cast<std::size_t>(l.attention_rows);

        RegionCursor cursor;
        l.patch_w = cursor.take(mul(mul(D, Kp), bf16));
        l.patch_b = cursor.take(mul(D, f32));
        l.blocks.resize(static_cast<std::size_t>(g.layers));
        for (auto &b : l.blocks)
        {
            b.ln1 = cursor.take(mul(D, f32));
            b.qkv_w = cursor.take(mul(mul(3 * D, D), bf16));
            b.qkv_b = cursor.take(mul(3 * D, f32));
            b.out_w = cursor.take(mul(mul(D, D), bf16));
            b.out_b = cursor.take(mul(D, f32));
            b.ln2 = cursor.take(mul(D, f32));
            b.gate_up_w = cursor.take(mul(mul(2 * I, D), bf16));
            b.down_w = cursor.take(mul(mul(D, I), bf16));
        }
        l.post_ln = cursor.take(mul(D, f32));
        l.mm1_w = cursor.take(mul(mul(T, U), bf16));
        l.mm1_b = cursor.take(mul(T, f32));
        l.mm2_w = cursor.take(mul(mul(T, T), bf16));
        l.mm2_b = cursor.take(mul(T, f32));
        l.sentinels = cursor.take(mul(mul(static_cast<std::size_t>(kImageSentinelCount), T), f32));
        l.inv_freq = cursor.take(mul(hd / 4, f32));
        cursor.alignEnd();
        l.weight_bytes = cursor.end();

        // One image at the admitted maximum. GEMM outputs share one FP32
        // buffer (QKV [N,3D], gate|up [N,2I], projections [N,D], aligner
        // [L,T]); BF16 GEMM inputs that are never live together share another
        // (SwiGLU [N,I], unfolded aligner input [L,U], GELU output [L,T]).
        const std::size_t gemm_cols = std::max({3 * D, 2 * I, D});
        l.patches_f32 = cursor.take(mul(mul(N, K), f32));
        l.patches_bf16 = cursor.take(mul(mul(N, Kp), bf16));
        l.residual = cursor.take(mul(mul(N, D), f32));
        l.gemm_out = cursor.take(mul(std::max(mul(N, gemm_cols), mul(L, T)), f32));
        l.normed = cursor.take(mul(mul(N, D), bf16));
        l.qkv = cursor.take(mul(mul(N, 3 * D), bf16));
        l.attention = cursor.take(mul(mul(N, D), bf16));
        l.hidden = cursor.take(mul(std::max({mul(N, I), mul(L, U), mul(L, T)}), bf16));
        l.scores = cursor.take(mul(mul(mul(H, Ta), N), f32));
        l.probs = cursor.take(mul(mul(mul(H, Ta), N), bf16));
        l.rope_cos = cursor.take(mul(mul(N, hd / 2), f32));
        l.rope_sin = cursor.take(mul(mul(N, hd / 2), f32));
        l.perm = cursor.take(mul(L, sizeof(std::int32_t)));
        l.blas_workspace = cursor.take(kBlasWorkspaceBytes);
        cursor.alignEnd();
        l.workspace_bytes = cursor.end() - l.weight_bytes;
        return l;
    }

    VisionTowerMemoryDemand visionTowerMemoryDemand(const std::string &path, const IMPIContext &mpi, int text_dim,
                                                    DeviceId continuation)
    {
        const auto placement = selectVisionTowerPlacement(continuation);
        const std::size_t weights = DeepSeekV4VisionEncoder::mmprojHostWeightBytes(path, mpi);
        VisionTowerMemoryDemand demand;
        if (placement == VisionTowerPlacement::Host)
        {
            demand.host_bytes = weights + visionTowerWorkspaceBytes(path, mpi, text_dim);
            if (demand.host_bytes < weights) throw std::overflow_error("DeepSeek-V4 vision tower host demand overflows");
            return demand;
        }
        const auto geometry = VisionTowerGeometry::fromMmproj(path, mpi, text_dim);
        demand.device_tower = continuation;
        demand.device_bytes = VisionDeviceTowerLayout::plan(geometry).totalBytes();
        demand.host_bytes = weights + visionPreparedRequestHostBytes(geometry);
        if (demand.host_bytes < weights) throw std::overflow_error("DeepSeek-V4 vision tower host demand overflows");
        return demand;
    }

#ifndef HAVE_CUDA
    // CPU-only builds cannot select a CUDA continuation (selectVisionTowerPlacement
    // returns Host for CPU). Reaching the device tower here is a configuration
    // defect, never a reason to use the host tower instead.
    struct DeepSeekV4DeviceVisionTower::State
    {
    };

    namespace
    {
        [[noreturn]] void requireCUDABuild()
        {
            throw std::logic_error("DeepSeek-V4 device vision tower requires a CUDA build");
        }
    } // namespace

    std::shared_ptr<const DeepSeekV4DeviceVisionTower> DeepSeekV4DeviceVisionTower::create(
        const DeepSeekV4VisionEncoder &, DeviceId, PhysicalMemoryAuthority &)
    {
        requireCUDABuild();
    }

    std::shared_ptr<const DeepSeekV4DeviceVisionTower> DeepSeekV4DeviceVisionTower::load(
        const std::string &, const IMPIContext &, int, DeviceId, PhysicalMemoryAuthority &)
    {
        requireCUDABuild();
    }

    DeepSeekV4DeviceVisionTower::~DeepSeekV4DeviceVisionTower() = default;
    DeviceId DeepSeekV4DeviceVisionTower::device() const noexcept { return DeviceId::invalid(); }
    std::uint64_t DeepSeekV4DeviceVisionTower::producerIdentity() const noexcept { return 0; }
    int DeepSeekV4DeviceVisionTower::width() const noexcept { return 0; }
    void DeepSeekV4DeviceVisionTower::validate(std::span<const PromptImagePatches>) const { requireCUDABuild(); }
    void DeepSeekV4DeviceVisionTower::encodeIntoBank(std::span<const PromptImagePatches>, float *, std::size_t,
                                                     void *) const
    {
        requireCUDABuild();
    }
    const VisionPreprocessConfig &DeepSeekV4DeviceVisionTower::preprocessConfig() const noexcept
    {
        static const VisionPreprocessConfig unavailable{};
        return unavailable;
    }
    const VisionDeviceTowerLayout &DeepSeekV4DeviceVisionTower::layout() const noexcept
    {
        static const VisionDeviceTowerLayout unavailable{};
        return unavailable;
    }
    std::size_t DeepSeekV4DeviceVisionTower::claimedBytes() const noexcept { return 0; }
    void DeepSeekV4DeviceVisionTower::encodeImageWithObserver(const PromptImagePatches &, void *,
                                                              const LayerObserver &) const
    {
        requireCUDABuild();
    }
#endif
} // namespace llaminar2::deepseek4
