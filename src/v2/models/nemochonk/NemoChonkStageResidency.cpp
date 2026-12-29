/**
 * @file NemoChonkStageResidency.cpp
 * @brief One-time graph-build residency, FP32 control conversion and descriptor tables for NemoChonk stages.
 */
#include "NemoChonkStageResidency.h"

#include "../../execution/moe/CpuRoutedExpertStorageCache.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        float fp16BitsToFloat(std::uint16_t h) noexcept
        {
            const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15) << 31;
            const std::uint32_t exp = (h >> 10) & 0x1Fu;
            const std::uint32_t mant = h & 0x3FFu;
            std::uint32_t bits = 0;
            if (exp == 0)
            {
                if (mant == 0)
                    bits = sign;
                else
                {
                    const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                    return sign ? -v : v;
                }
            }
            else if (exp == 31)
                bits = sign | 0x7F800000u | (mant << 13);
            else
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(float));
            return out;
        }

        float bf16BitsToFloat(std::uint16_t b) noexcept
        {
            const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(float));
            return out;
        }
    } // namespace

    NemoChonkStageResidency::NemoChonkStageResidency(DeviceId device) : device_(device)
    {
        if (!device_.is_valid())
            throw std::invalid_argument("NemoChonkStageResidency requires a valid participant device");
    }

    TensorBase *NemoChonkStageResidency::resident(TensorBase *tensor)
    {
        if (!tensor || !device_.is_gpu())
            return tensor;
        if (!tensor->gpu_data_ptr())
            TransferEngine::instance().upload(tensor, device_);
        if (!tensor->gpu_data_ptr())
            throw std::runtime_error("NemoChonkStageResidency could not make a stage buffer device-resident");
        return tensor;
    }

    TensorBase *NemoChonkStageResidency::fp32Control(TensorBase *tensor)
    {
        if (!tensor)
            return nullptr;
        if (tensor->native_type() == TensorType::FP32)
            return resident(tensor);
        if (const auto found = fp32_controls_.find(tensor); found != fp32_controls_.end())
            return found->second.get();
        // FP16/BF16 control matrices (e.g. AtomicChat IQ2_M hc_*_mix) convert exactly once here.
        if (!tensor->raw_data())
            throw std::invalid_argument("NemoChonk non-FP32 control tensor has no host payload to convert");
        const std::size_t n = tensor->numel();
        auto fp32 = std::make_shared<FP32Tensor>(std::vector<std::size_t>{n});
        float *dst = fp32->mutable_data();
        const auto *src = static_cast<const std::uint16_t *>(tensor->raw_data());
        if (tensor->native_type() == TensorType::FP16)
            for (std::size_t i = 0; i < n; ++i)
                dst[i] = fp16BitsToFloat(src[i]);
        else if (tensor->native_type() == TensorType::BF16)
            for (std::size_t i = 0; i < n; ++i)
                dst[i] = bf16BitsToFloat(src[i]);
        else
            throw std::invalid_argument("NemoChonk control tensor has unsupported dtype");
        resident(fp32.get());
        TensorBase *raw = fp32.get();
        fp32_controls_.emplace(tensor, std::move(fp32));
        return raw;
    }

    void NemoChonkStageResidency::residentMatrix(const NemoChonkMatrixRef &ref, PreparedWeightStore *store)
    {
        // Prepared engines own their device payload; only a direct floating fallback needs residency.
        if (ref.tensor && !nemochonkMatrixUsesPreparedEngine(ref, store))
            resident(ref.tensor);
    }

    void NemoChonkStageResidency::prepareEpilogue(NemoChonkPrevEpilogueParams &epilogue, PreparedWeightStore *store)
    {
        if (epilogue.kind == nemochonk::PrevEpilogueKind::None)
            return;
        resident(epilogue.prev_ar_buf);
        epilogue.hc_mix = fp32Control(epilogue.hc_mix);
        epilogue.hc_write = fp32Control(epilogue.hc_write);
        epilogue.routed_norm_w = fp32Control(epilogue.routed_norm_w);
        residentMatrix(epilogue.latent_up, store);
    }

    std::shared_ptr<TensorBase> NemoChonkStageResidency::gridBarrier()
    {
        if (!device_.is_gpu())
            return nullptr;
        auto barrier = std::make_shared<INT32Tensor>(std::vector<std::size_t>{16});
        std::memset(barrier->raw_mutable_data(), 0, 16 * sizeof(std::int32_t));
        resident(barrier.get());
        return barrier;
    }

    std::shared_ptr<TensorBase> NemoChonkStageResidency::descriptorTable(const std::vector<nemochonk::MatrixDesc> &descriptors)
    {
        const std::size_t bytes = descriptors.size() * sizeof(nemochonk::MatrixDesc);
        const std::size_t words = std::max<std::size_t>(1, (bytes + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
        auto table = std::make_shared<INT32Tensor>(std::vector<std::size_t>{words});
        std::memset(table->raw_mutable_data(), 0, words * sizeof(std::int32_t));
        if (bytes)
            std::memcpy(table->raw_mutable_data(), descriptors.data(), bytes);
        resident(table.get());
        return table;
    }

    void NemoChonkStageResidency::prepare(NemoChonkGDPMegakernelStage::Params &p)
    {
        prepareEpilogue(p.prev_epilogue, p.prepared_store);
        for (TensorBase *buffer : {p.streams, p.shortcut_out, p.mixer_out, p.scratch, p.conv_state, p.ssm_state,
                                   p.conv_snapshot, p.ssm_snapshot})
            resident(buffer);
        p.hc_attn_read = fp32Control(p.hc_attn_read);
        p.attn_norm_w = fp32Control(p.attn_norm_w);
        p.hc_moe_read = fp32Control(p.hc_moe_read);
        p.ffn_pre_exp_norm_w = fp32Control(p.ffn_pre_exp_norm_w);
        p.conv_q_w = fp32Control(p.conv_q_w);
        p.ssm_a = fp32Control(p.ssm_a);
        p.ssm_dt_bias = fp32Control(p.ssm_dt_bias);
        p.ssm_norm_w = fp32Control(p.ssm_norm_w);
        for (int i = 0; i < 3; ++i)
        {
            p.conv_k_w[i] = fp32Control(p.conv_k_w[i]);
            p.conv_v_w[i] = fp32Control(p.conv_v_w[i]);
            residentMatrix(p.wk[i], p.prepared_store);
            residentMatrix(p.wv[i], p.prepared_store);
            residentMatrix(p.ssm_beta[i], p.prepared_store);
        }
        for (const auto *ref : {&p.wq, &p.wg, &p.ssm_alpha, &p.wo})
            residentMatrix(*ref, p.prepared_store);
        if (!device_.is_gpu() && p.cpu_shortcut_prefetch.storage_cache)
        {
            p.cpu_shortcut_prefetch.router_bias = fp32Control(p.cpu_shortcut_prefetch.router_bias);
            residentMatrix(p.cpu_shortcut_prefetch.router_w, p.prepared_store);
        }
        p.grid_barrier = gridBarrier();
    }

    void NemoChonkStageResidency::prepare(NemoChonkMQADSAMegakernelStage::Params &p)
    {
        prepareEpilogue(p.prev_epilogue, p.prepared_store);
        for (TensorBase *buffer : {p.streams, p.shortcut_out, p.mixer_out, p.scratch, p.kv_k_cache, p.kv_v_cache,
                                   p.idx_k_cache})
            resident(buffer);
        p.hc_attn_read = fp32Control(p.hc_attn_read);
        p.attn_norm_w = fp32Control(p.attn_norm_w);
        p.hc_moe_read = fp32Control(p.hc_moe_read);
        p.ffn_pre_exp_norm_w = fp32Control(p.ffn_pre_exp_norm_w);
        p.idx_q_norm_w = fp32Control(p.idx_q_norm_w);
        p.idx_q_norm_b = fp32Control(p.idx_q_norm_b);
        p.idx_k_norm_w = fp32Control(p.idx_k_norm_w);
        p.idx_k_norm_b = fp32Control(p.idx_k_norm_b);
        for (const auto *ref : {&p.wq, &p.wk, &p.wv, &p.wo, &p.idx_q_b, &p.idx_k, &p.idx_proj})
            residentMatrix(*ref, p.prepared_store);
        if (!device_.is_gpu() && p.cpu_shortcut_prefetch.storage_cache)
        {
            p.cpu_shortcut_prefetch.router_bias = fp32Control(p.cpu_shortcut_prefetch.router_bias);
            residentMatrix(p.cpu_shortcut_prefetch.router_w, p.prepared_store);
        }
        p.grid_barrier = gridBarrier();
    }

    void NemoChonkStageResidency::prepare(NemoChonkFFNMoEMegakernelStage::Params &p)
    {
        for (TensorBase *buffer : {p.streams, p.attn_out, p.shortcut_in, p.output_buf, p.scratch})
            resident(buffer);
        p.hc_attn_mix = fp32Control(p.hc_attn_mix);
        p.hc_attn_write = fp32Control(p.hc_attn_write);
        p.hc_ffn_read = fp32Control(p.hc_ffn_read);
        p.ffn_norm_w = fp32Control(p.ffn_norm_w);
        p.grid_barrier = gridBarrier();
        if (!p.is_moe)
        {
            residentMatrix(p.dense_up, p.prepared_store);
            residentMatrix(p.dense_down, p.prepared_store);
            return;
        }
        for (const auto *ref : {&p.shared_up, &p.shared_down, &p.router_w, &p.latent_down})
            residentMatrix(*ref, p.prepared_store);
        p.router_bias = fp32Control(p.router_bias);

        // When CPU routed experts are streamed from SSD via CpuRoutedExpertStorageCache,
        // experts are materialized dynamically per step rather than statically bound here.
        if (!device_.is_gpu() && p.cpu_expert_storage_cache &&
            p.cpu_expert_storage_cache->managesLayer(p.layer_idx))
        {
            p.resolved_expert_intermediate = p.expert_intermediate;
            return;
        }

        // Resolve the routed-expert descriptor tables once, before capture.
        const std::size_t experts = static_cast<std::size_t>(std::max(0, p.num_experts));
        std::vector<nemochonk::MatrixDesc> up(experts), down(experts);
        bool all_fast = true;
        bool all_cuda_hot = true;
        int expert_intermediate = 0;
        for (std::size_t e = 0; e < experts; ++e)
        {
            if (e < p.routed_up_exps.size())
            {
                residentMatrix(p.routed_up_exps[e], p.prepared_store);
                up[e] = resolveNemoChonkMatrixDesc(p.routed_up_exps[e], p.prepared_store, device_);
            }
            if (e < p.routed_down_exps.size())
            {
                residentMatrix(p.routed_down_exps[e], p.prepared_store);
                down[e] = resolveNemoChonkMatrixDesc(p.routed_down_exps[e], p.prepared_store, device_);
            }
            if (up[e].rows > 0 && expert_intermediate == 0)
                expert_intermediate = up[e].rows;
            if (!nemochonk::isFastQ8MXFP4Matrix(up[e]) || !nemochonk::isFastQ8MXFP4Matrix(down[e]))
                all_fast = false;
            if ((up[e].rows > 0 && up[e].encoding != nemochonk::MatrixEncoding::NativeQuantised) ||
                (down[e].rows > 0 && down[e].encoding != nemochonk::MatrixEncoding::NativeQuantised) ||
                !nemochonk::isFastCUDAHotMatrix(up[e]) || !nemochonk::isFastCUDAHotMatrix(down[e]))
                all_cuda_hot = false;
        }
        p.routed_fast_q8_mxfp4 = all_fast;
        p.routed_fast_cuda_hot = all_cuda_hot;
        p.resolved_expert_intermediate = expert_intermediate;
        p.routed_up_table = descriptorTable(up);
        p.routed_down_table = descriptorTable(down);
    }

    void NemoChonkStageResidency::prepare(NemoChonkHeadMTPMegakernelStage::Params &p)
    {
        prepareEpilogue(p.prev_epilogue, p.prepared_store);
        for (TensorBase *buffer : {p.streams, p.embd_in, p.hidden_in, p.output, p.pre_norm_hidden_out, p.scratch})
            resident(buffer);
        p.hc_head_read = fp32Control(p.hc_head_read);
        p.norm_w = fp32Control(p.norm_w);
        p.hnorm_w = fp32Control(p.hnorm_w);
        if (p.mode == nemochonk::HeadMTPMegakernelInvocation::Mode::MTPInputMix)
            residentMatrix(p.eh_proj, p.prepared_store);
        p.grid_barrier = gridBarrier();
    }

} // namespace llaminar2
