/**
 * @file ROCmNativeQuantisedVerifierLaunch.h
 * @brief Shared grouped operand ABI and native M16 verifier submission contract.
 *
 * Row descriptors borrow original device publications. Physical strides and
 * canonical serial-M1 partition counts survive every dot/WMMA selection.
 * Candidate scopes affect only subsequent construction on one host worker;
 * they own no inference state and are independent of prefill candidate scopes.
 */
#pragma once
#include "ROCmQuantisedEpilogues.h"
#include "kernels/common/ProjectionRowWork.h"
#include "kernels/common/CapturedVerifierExtent.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include <cstdint>
#include <optional>
#include <array>

namespace llaminar2 { enum class VerifierProjectionBundleKind : std::uint8_t; }

inline constexpr int NATIVE_QUANTISED_SMALL_M_MAX_BATCH = 8;

/**
 * @brief Per-launch projection inventory with one borrowed row owner.
 *
 * Each physical scratch tile copies this descriptor, rebases only its outputs,
 * and slices rows in the original controller coordinate system. No device
 * pointer is rebound during replay and no projection maintains its own count.
 */
struct NativeQuantisedSmallMBatchedArgs
{
    int num_projections = 0;
    int total_grid_n = 0;
    int N[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    int grid_offsets[NATIVE_QUANTISED_SMALL_M_MAX_BATCH + 1] = {};
    const uint8_t* payload[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    const uint16_t* scales[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    const uint16_t* mins[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    const uint32_t* emins[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    const float* bias[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    float* output[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    float* partial[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    uint8_t codebook[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    /// Packed metadata layout per projection (nativeQuantisedMetadataLayout): zero
    /// for per-block planes; a superblock-coded matrix carries its codes in
    /// `scales` and its per-superblock d/dmin words in `mins` (no emins).
    uint8_t metadata_layout[NATIVE_QUANTISED_SMALL_M_MAX_BATCH] = {};
    // Preserve the aligned projection planes at the front of the launch ABI.
    // Row admission dies before decoder dispatch, unlike those live operands.
    llaminar2::DeviceRowRange rows; ///< Original prefix/grid geometry.
    llaminar2::ProjectionRowWork work; ///< Independent original-row arithmetic admission.
};

namespace llaminar2::rocm {
/** @brief Original complete public operations covered by the verifier economy panel. */
enum class NativeQuantisedVerifierOperationKind { Projection, SwiGLUDown };
/** @brief Immutable original operation; a singleton policy subgroup cannot mint one. */
struct NativeQuantisedVerifierOperation {
    NativeQuantisedVerifierOperationKind kind; ///< Public operation before any grouping.
    int device, m, n, k; ///< Original participant and full physical shape.
    const uint8_t *weights; ///< Original prepared payload, not an incidental same-shape leaf.
    NativeQuantisedSourceIdentity source; ///< Complete source provenance, including superblock identity.
};
/** @brief Scope a complete public operation; an empty binding hides any outer admission. */
class ScopedNativeQuantisedVerifierOperation final {
public:
    /** @param operation Validated unsliced, unbiased public operation, or unmeasured work. */
    explicit ScopedNativeQuantisedVerifierOperation(std::optional<NativeQuantisedVerifierOperation> operation) noexcept;
    /** @brief Restore the exact enclosing worker scope. */
    ~ScopedNativeQuantisedVerifierOperation();
    ScopedNativeQuantisedVerifierOperation(const ScopedNativeQuantisedVerifierOperation&) = delete;
    ScopedNativeQuantisedVerifierOperation& operator=(const ScopedNativeQuantisedVerifierOperation&) = delete;
    /** @return Original operation on this construction worker, if measured. */
    [[nodiscard]] static std::optional<NativeQuantisedVerifierOperation> current() noexcept;
private:
    std::optional<NativeQuantisedVerifierOperation> operation_; ///< Immutable construction binding only.
    const ScopedNativeQuantisedVerifierOperation *previous_; ///< Exact enclosing scope.
    static thread_local const ScopedNativeQuantisedVerifierOperation *active_; ///< No replay-time host policy.
};
/** @brief Generated serial policy qualification, excluding diagnostic tuning overrides. */
enum class NativeQuantisedVerifierPolicyMatch { Unmeasured, CanonicalSerial };
/** @brief Serial arithmetic partitions and the independent measured launch wave target. */
struct NativeQuantisedVerifierSerialPolicy {
    int partitions; ///< Fixed serial-M1 reduction partition count.
    int target_waves; ///< Generated resident-wave target, independent of partition count.
    bool operator==(const NativeQuantisedVerifierSerialPolicy&) const = default;
};
/**
 * @brief Qualify every member before a homogeneous or mixed subgroup borrows measured timing.
 * @param count Nonempty bounded subgroup size.
 * @param actual Effective policy used by the impending native launch.
 * @param resolve Return each member's canonical policy, or nullopt for an unqualified source/slice.
 * @return Whether every original member owns the effective arithmetic and wave policy.
 */
template<class ResolveMember>
[[nodiscard]] constexpr bool matchesNativeQuantisedVerifierSerialPolicies(int count,
    NativeQuantisedVerifierSerialPolicy actual, ResolveMember&& resolve) {
    if(count<1 || count>NATIVE_QUANTISED_SMALL_M_MAX_BATCH || actual.partitions<1 || actual.target_waves<1)
        return false;
    for(int member=0;member<count;++member) {
        const auto canonical=resolve(member);
        if(!canonical || *canonical!=actual)return false;
    }
    return true;
}
/** @brief Actual producer arguments before physical scratch tiling or row slicing. */
struct NativeQuantisedVerifierWork {
    DeviceRowRange rows; ///< Original count binding and complete physical geometry.
    const uint8_t *weights; ///< First physical payload; only original single projections qualify.
    int n, k, projections; ///< Actual producer dimensions and bundle population.
    uint8_t physical_codebook; ///< Actual decoder identity, distinct from source provenance.
    NativeQuantisedVerifierPolicyMatch policy; ///< Exact canonical M1 partition and launch policy.
    const NativeQuantisedSmallMBatchedArgs *bundle = nullptr; ///< Original actual subgroup before scratch tiling.
    const int8_t *activations = nullptr; ///< Quantization publication owned by the complete operation.
    const float *activation_scales = nullptr; ///< Original block-scale bank.
    const int32_t *activation_sums = nullptr; ///< Original exact block-sum bank.
};
/** @brief One original semantic member, independent of backend policy subgrouping. */
struct NativeQuantisedVerifierBundleMember {
    const uint8_t *weights = nullptr;
    const uint16_t *scales = nullptr, *mins = nullptr;
    const uint32_t *emins = nullptr;
    /// Packed metadata layout of these planes (nativeQuantisedMetadataLayout);
    /// zero is the per-block representation.
    uint8_t metadata_layout = 0;
    float *output = nullptr;
    int n = 0;
    NativeQuantisedSourceIdentity source{};

    /**
     * @brief Record the complete prepared plane binding for bundle and GDN authentication.
     * @param matrix Admitted original matrix, before policy subgrouping.
     * @param output Original destination for this projection.
     * @return Exact member identity, including coded phase and code-bit offset.
     */
    [[nodiscard]] static constexpr NativeQuantisedVerifierBundleMember bind(
        const DeviceNativeQuantisedMatrixDesc &matrix, float *output) noexcept
    {
        return {.weights = matrix.payload,
                .scales = static_cast<const uint16_t *>(matrix.scales),
                .mins = static_cast<const uint16_t *>(matrix.mins),
                .emins = static_cast<const uint32_t *>(matrix.emins),
                .metadata_layout = matrix.metadata_layout,
                .output = output, .n = matrix.n,
                .source = {matrix.source_codebook_id, bool(matrix.source_is_superblock),
                           bool(matrix.source_identity_present)}};
    }
};
/** @brief Fixed-size source and activation provenance for one complete stage operation. */
struct NativeQuantisedVerifierBundleOperation {
    VerifierProjectionBundleKind kind;
    int device, k, count;
    DeviceRowRange rows;
    const int8_t *activations;
    const float *activation_scales;
    const int32_t *activation_sums;
    std::array<NativeQuantisedVerifierBundleMember,3> members{};
};
/** @brief Copy original prepared provenance before subgrouping; never retain a host view on device. */
class ScopedNativeQuantisedVerifierBundle final {
public:
    /** @param operation Authenticated complete stage or an explicit unmeasured boundary. */
    explicit ScopedNativeQuantisedVerifierBundle(std::optional<NativeQuantisedVerifierBundleOperation> operation) noexcept;
    /** @brief Restore the exact enclosing native operation in LIFO order. */
    ~ScopedNativeQuantisedVerifierBundle();
    ScopedNativeQuantisedVerifierBundle(const ScopedNativeQuantisedVerifierBundle&)=delete;
    ScopedNativeQuantisedVerifierBundle& operator=(const ScopedNativeQuantisedVerifierBundle&)=delete;
    /** @return Current immutable original bundle, or null for unmeasured work. */
    [[nodiscard]] static const NativeQuantisedVerifierBundleOperation *current() noexcept;
private:
    std::optional<NativeQuantisedVerifierBundleOperation> operation_;
    const ScopedNativeQuantisedVerifierBundle *previous_;
    static thread_local const ScopedNativeQuantisedVerifierBundle *active_;
};
/** @brief Authenticate one-to-one subgroup membership and its original quantization publication.
 * @param operation Complete original prepared binding. @param work Actual launch before tiling.
 * @param device Exact launch participant. @return Whether this subgroup consumes only its admitted members. */
[[nodiscard]] bool matchesNativeQuantisedVerifierBundle(const NativeQuantisedVerifierBundleOperation &operation,
    const NativeQuantisedVerifierWork &work, int device) noexcept;
/** @brief Resolve measured full-extent bundle keys without querying hardware or live rows.
 * @param operation Complete source/shape/operation identity. @return Whether its original M has qualified native timing. */
[[nodiscard]] bool measuredNativeQuantisedVerifierBundle(const NativeQuantisedVerifierBundleOperation &operation) noexcept;
/** @return Whether this worker has a complete native GDN binding; no tensor headers enter HIP code. */
[[nodiscard]] bool hasNativeQuantisedGDNVerifier() noexcept;

/** @return Whether the original singleton packet belongs to the fixed materialized head.
 * Other fused bundles keep their previously qualified scalar-launch topology. */
[[nodiscard]] bool hasNativeQuantisedMaterializedHead() noexcept;
/** @brief First-class grouped implementations; Automatic retains qualified selection. */
enum class NativeQuantisedVerifierCandidate { Automatic, Dot4, WmmaM16N64 };
/**
 * @brief Whether automatic verifier selection may qualify WMMA for a decoder.
 * @param physical_codebook Actual execution decoder identity.
 * @return False for MXFP4, which has no gfx1100 verifier measurement; its rows
 *         stay on the ordered dot4 producer unless explicitly selected.
 */
[[nodiscard]] constexpr bool nativeQuantisedVerifierWmmaQualified(std::uint8_t physical_codebook) noexcept
{
    return physical_codebook != kNativeQuantisedMXFP4Codebook;
}
/** @brief Construction-only selection bound to one authenticated device. */
struct NativeQuantisedVerifierSelection {
    NativeQuantisedVerifierCandidate candidate; ///< Exact implementation identity.
    int device; ///< Admitted native device, never a live scheduling decision.
};
/** @brief Return this worker's immutable construction override, if bound. */
[[nodiscard]] std::optional<NativeQuantisedVerifierSelection> nativeQuantisedVerifierSelection() noexcept;
/**
 * @brief Bind one candidate before graph construction and restore the prior scope.
 * @details Native WMMA requires actual gfx1100; unsupported forcing throws.
 */
class ScopedNativeQuantisedVerifierCandidate final {
public:
    /** @param candidate Reviewed candidate. @param device Actual participant ordinal. */
    ScopedNativeQuantisedVerifierCandidate(NativeQuantisedVerifierCandidate candidate, int device);
    /** @brief Restore this worker's enclosing construction selection. */
    ~ScopedNativeQuantisedVerifierCandidate();
    ScopedNativeQuantisedVerifierCandidate(const ScopedNativeQuantisedVerifierCandidate&)=delete;
    ScopedNativeQuantisedVerifierCandidate& operator=(const ScopedNativeQuantisedVerifierCandidate&)=delete;
private:
    std::optional<NativeQuantisedVerifierSelection> previous_; ///< Nested scope restoration only.
    const ScopedNativeQuantisedVerifierCandidate *previous_scope_; ///< Exact LIFO owner, never device state.
};
/**
 * @brief Resolve the selected native producer without reading a device count.
 * @param device Actual participant ordinal. @param decode_equivalent Serial-M1 arithmetic mode.
 * @param work Actual original producer binding, before row slicing.
 * @return Explicit diagnostic candidate or the measured exact-hosted producer.
 * @throws std::invalid_argument For a mismatched device or arithmetic phase.
 */
[[nodiscard]] NativeQuantisedVerifierCandidate nativeQuantisedVerifierProducer(
    int device, bool decode_equivalent, const NativeQuantisedVerifierWork &work);
/** @brief Original raw, batched, or split destination and the terminal device-local update. */
enum class VerifierWmmaPublication { Standalone, Batched, OrderedPartial, StandaloneFold };
/** @brief Complete borrowed producer arguments; the caller retains reducer ownership. */
struct NativeQuantisedVerifierWmmaArguments {
    const int8_t *activations; ///< Physical row-major quantized input.
    const float *activation_scales; ///< Physical per-K32 activation scales.
    const int32_t *activation_sums; ///< Original optional whole-block sum plane; fused callers require it.
    NativeQuantisedSmallMBatchedArgs projections; ///< Original bundle and row authority.
    int device; ///< Exact participant owning the authenticated nondefault stream.
    int k; ///< Physical contraction width, multiple of 32.
    int partitions; ///< Canonical serial-M1 split count, including empty tail planes.
    int row_workers; ///< Fixed bounded worker grid; cursors visit original live intervals.
    bool has_request_work; ///< Compile-time ABI choice authenticated before capture.
    VerifierWmmaPublication publication; ///< Exact destination and bias arithmetic.
    ROCmFP32DestinationFold destination_fold; ///< Prior C owned by standalone terminal stores only.
};
/**
 * @brief Submit one native packet preserving the original row and serial arithmetic contracts.
 * @param args Complete persistent operands, physical strides and serial policy.
 * @param stream Exact nondefault producer stream.
 * @throws std::invalid_argument For incomplete operands or geometry.
 */
void submitNativeQuantisedVerifierWmma(const NativeQuantisedVerifierWmmaArguments &args, void *stream);
/**
 * @brief Publish this TU's immutable codebook grids during existing setup.
 * @param device Actual native ordinal. @param iq3s IQ3_S table. @param iq3xxs IQ3_XXS table.
 * @param iq2s IQ2_S table. @param iq2xs IQ2_XS table. @param iq2xxs IQ2_XXS table.
 * @param iq1s Shared IQ1 table. @return True after all tables are published.
 */
bool initializeNativeQuantisedVerifierWmmaGrids(int device, const void *iq3s,
    const void *iq3xxs, const void *iq2s, const void *iq2xs, const void *iq2xxs, const void *iq1s);
}
