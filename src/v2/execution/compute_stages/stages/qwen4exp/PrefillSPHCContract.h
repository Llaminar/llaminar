/**
 * @file PrefillSPHCContract.h
 * @brief Typed contract allowing cold graph lowering to detach HyperConnections
 *        prefixes from retained prefill GDN, QSA, and HC+FFN megakernel stages.
 *
 * When Sequence-Parallel HyperConnections (SP-HC) is admitted for a multi-row
 * LocalTP prefill graph (`M >= M_min`, `P >= 2`), each covered retained prefill
 * megakernel exposes its exact immutable HC prefix descriptor via
 * @ref IPrefillHCPrefixStage and transitions cleanly into `skip_hc_prefix = true`
 * mode (reading allgathered FP32 `mixed_out` directly and skipping Phases 1..3b).
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace llaminar2
{
    class MoEOverlayNodeLocalRouteExchange;
    /** @brief Site classification controlling exact 0-ULP arithmetic inside SP-HC. */
    enum class PrefillSPHCSiteKind : std::uint8_t
    {
        GDN = 0,
        QSA = 1,
        HCFFN = 2,
    };

    /** @brief Complete immutable HC prefix metadata exported by a retained prefill megakernel stage. */
    struct PrefillHCPrefixDescriptor
    {
        PrefillSPHCSiteKind site_kind = PrefillSPHCSiteKind::GDN;
        DeviceId device{};
        int row_capacity = 0;
        int hidden = 0;
        int low_rank = 0;
        float hc_eps = 1e-6f;
        Qwen4ExpStageRows hc_rows{};

        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        std::optional<GEMMStage::Params> injection;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead read;
        bool iq4nl_hc_fast = false; ///< True for ROCm HCFFN ShardIQd when hc_down/hc_up use IQ4_NL.
    };

    /** @brief Cold-graph interface implemented by retained prefill GDN/QSA/HCFFN stages. */
    class IPrefillHCPrefixStage
    {
    public:
        virtual ~IPrefillHCPrefixStage() = default;

        /** @brief Return the exact immutable HC prefix descriptor owned by this stage. */
        [[nodiscard]] virtual const PrefillHCPrefixDescriptor &hcPrefixDescriptor() const noexcept = 0;

        /** @brief Return true iff this cold stage can safely detach its HC prefix into SP-HC. */
        [[nodiscard]] virtual bool canSkipHCPrefix() const noexcept = 0;

        /**
         * @brief Detach the HC prefix (Phases 1..3b) from this cold stage.
         *
         * Transitions the stage's dataflow contract so `read.output` (`mixed_out` /
         * `hc_mixed_out`) becomes an explicit stage input (produced by
         * `PeerPushAllGatherRowsFP32`) and drops the detached HC buffers from its
         * owned input/output ports. Must be called before graph capture admission.
         */
        virtual void enableSkipHCPrefix() = 0;
    };

    /** @brief Replaceable NonRootParticipant mapped dense broadcast receiver info for fused SP-HC Phase 0. */
    struct PrefillSPHCReplaceableDenseReceiveInfo
    {
        TensorBase *combined_output = nullptr;
        BufferId combined_output_buffer_id = BufferId::ATTN_PROJ;
        std::shared_ptr<MoEOverlayNodeLocalRouteExchange> exchange;
        bool dense_pub_fp16 = false;
    };

    /** @brief Cold-graph interface implemented by mapped dense combined-broadcast receiver stages. */
    class IPrefillSPHCReplaceableDenseReceiveStage
    {
    public:
        virtual ~IPrefillSPHCReplaceableDenseReceiveStage() = default;
        [[nodiscard]] virtual PrefillSPHCReplaceableDenseReceiveInfo sphcDenseReceiveInfo() const = 0;
    };
} // namespace llaminar2
