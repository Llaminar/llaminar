/**
 * @file CUDADeepSeekV4PostAttentionBindHelpers.cuh
 * @brief Shared span-validation helper for DeepSeek-V4 post-attention translation units.
 */
#pragma once
#include <span>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda
{
        /** @brief Require a complete reserved span without reading any device values. */
        template<class T>
        inline void requirePostSpan(std::span<T> view, std::size_t needed, const char *role)
        {
            if (!view.data() || view.size() < needed)
                throw std::invalid_argument(std::string("DeepSeek-V4 post-attention missing admitted ") + role);
        }

} // namespace llaminar2::deepseek4::cuda
