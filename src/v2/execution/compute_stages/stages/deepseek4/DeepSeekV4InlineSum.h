/**
 * @file DeepSeekV4InlineSum.h
 * @brief Borrow the peer endpoint of a decode sum whose transport runs inside the two adjacent megakernels.
 *
 * The TPAllreduceStage stays in the graph. It remains the declaration of the sum, its order and its bill of
 * materials, but launches nothing: the producer kernel pushes each finished column and the consumer kernel adds
 * them in rank order. Both ends resolve the same communicator endpoint here and re-check it before every replay.
 */
#pragma once

#include "../TPAllreduceStage.h"
#include "collective/ILocalTPContext.h"
#include "collective/PeerPushBank.h"
#include "tensors/TensorClasses.h"

#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    class InlineSum
    {
    public:
        /** @return The endpoint source of a declared inline sum, or empty for a sum that keeps its own launch. */
        static std::optional<InlineSum> of(const TPAllreduceStage *sum)
        {
            if (!sum || !sum->transportsInline()) return std::nullopt;
            const auto &p = sum->params();
            return InlineSum(dynamic_cast<ILocalTPContext *>(p.tp_ctx), p.sideband_device_index);
        }

        /** @return The endpoint source of a packed prefill sum that the two adjacent kernels carry, or empty. */
        static std::optional<InlineSum> ofBank(const TPAllreduceStage *sum)
        {
            if (!sum || !sum->transportsInlineBank()) return std::nullopt;
            const auto &p = sum->params();
            return InlineSum(dynamic_cast<ILocalTPContext *>(p.tp_ctx), p.sideband_device_index);
        }

        /**
         * @brief Bind the trailing half of the capacity bank as this participant's receive bank and tell the peer. Not during a capture.
         * @param bank FP32 capacity bank of the sum. Its packed result uses only the leading half, in every row bucket.
         */
        [[nodiscard]] PeerPushBankBinding bindBank(DeviceId device, TensorBase &bank) const
        {
            auto *const base = static_cast<std::uint16_t *>(bank.gpu_data_ptr());
            if (!base || bank.native_type() != TensorType::FP32)
                throw std::logic_error("DeepSeek-V4 inline bank sum requires its resident FP32 capacity bank");
            PeerPushBankBinding result{bind(device), base + bank.numel()};
            if (!tp_->announcePeerBank(participant_, result.receive))
                throw std::logic_error("DeepSeek-V4 inline bank sum lost its prepared peer");
            return result;
        }

        /** @return The endpoint of participant @p participant for kernels that no TPAllreduceStage stands between. */
        static InlineSum between(ILocalTPContext &tp, int participant) { return InlineSum(&tp, participant); }

        /** @brief Resolve the prepared endpoint. The communicator must already own its inbox storage. */
        [[nodiscard]] PeerPushBinding bind(DeviceId device) const
        {
            PeerPushBinding peer;
            if (!tp_ || participant_ < 0 || participant_ >= tp_->degree() ||
                tp_->devices().at(participant_).toLocalDeviceId() != device ||
                !tp_->exportPeerPushBinding(participant_, peer) || peer.rank != participant_ ||
                peer.layout.participants != tp_->degree() || !peer.endpoints || !peer.abort)
                throw std::logic_error("DeepSeek-V4 inline sum requires a prepared peer endpoint on its original communicator");
            return peer;
        }

        /** @brief A captured graph must not outlive the endpoint table it embeds. */
        void verify(DeviceId device, const PeerPushBinding &bound) const
        {
            const auto now = bind(device);
            if (now.endpoints != bound.endpoints || now.abort != bound.abort || now.layout.blocks != bound.layout.blocks ||
                now.layout.bank_elements != bound.layout.bank_elements || now.channels != bound.channels || now.rank != bound.rank)
                throw std::logic_error("DeepSeek-V4 inline sum endpoint changed during a captured lifetime");
        }

        /** @return Number of cards that take part in the sum. */
        [[nodiscard]] int participants() const { return tp_ ? tp_->degree() : 0; }

    private:
        InlineSum(ILocalTPContext *tp, int participant) : tp_(tp), participant_(participant) {}
        ILocalTPContext *tp_;
        int participant_;
    };
} // namespace llaminar2::deepseek4
