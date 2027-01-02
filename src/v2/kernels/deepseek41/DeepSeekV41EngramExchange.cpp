/**
 * @file DeepSeekV41EngramExchange.cpp
 * @brief Hash operands from the model directory and device-free admission of the exchange.
 */
#include "DeepSeekV41EngramExchange.h"

#include "models/deepseek41/DeepSeekV41Config.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek41
{
namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4.1 n-gram exchange: ") + message);
}
} // namespace

EngramHash EngramHash::from(const DeepSeekV41EngramGeometry &g, const std::int32_t *tokenMap)
{
    const auto rows = g.layers.size() * static_cast<std::size_t>(g.rowsPerLayer());
    require(g.layers.size() <= kMaxLayers && g.maximumOrder >= 2 && g.maximumOrder <= kMaxOrder && rows <= kMaxRows, "the hash geometry exceeds its operand space");
    require(g.multipliers.size() == g.layers.size() * static_cast<std::size_t>(g.maximumOrder) && g.primes.size() == rows && g.offsets.size() == rows && tokenMap,
            "the hash operands are incomplete");
    EngramHash h{.layers = static_cast<int>(g.layers.size()), .order = g.maximumOrder, .headsPerOrder = g.headsPerOrder,
                 .vocab = static_cast<int>(g.tokenMap.size()), .compressedPad = g.compressedPad, .tokenMap = tokenMap};
    for (int layer = 0; layer < h.layers; ++layer)
        std::copy_n(g.multipliers.begin() + layer * h.order, h.order, h.multipliers[layer]);
    std::ranges::copy(g.primes, h.primes);
    std::ranges::copy(g.offsets, h.offsets);
    return h;
}

void admitEngramExchange(const EngramExchangeArguments &a)
{
    require(a.hash.tokenMap && a.hash.rows() > 0 && a.hash.vocab > 0, "the hash operands are incomplete");
    require(a.token && a.position && a.history, "token, position or history is not bound");
    require(a.channel.request && a.channel.completion && a.channel.acknowledgement && a.channel.ids && a.channel.nativeRows && a.channel.table && a.channel.rowBytes,
            "the lookup channel is not bound");
    const auto &w = a.window;
    require(w.capacity >= 0 && w.nextCapacity >= 0 && !w.requestTokens == !w.requestRows && !w.requestRows == !w.requestPosition &&
                (w.capacity == 0 ? !w.rows && !w.requestRows && !w.nextCapacity : w.asked != nullptr) && (w.nextCapacity == 0 || w.requestRows),
            "the rows of the chunk are not described completely");
    const auto rows = static_cast<std::uint64_t>(std::max({1, w.capacity, w.nextCapacity}));
    require(static_cast<std::uint64_t>(a.hash.rows()) * rows <= a.channel.maximumIds, "the table rows of the forward exceed the lookup channel");
    require(a.generation && a.state && a.healthy && a.error, "the generation words are not bound");
    require(a.nativeRows && reinterpret_cast<std::uintptr_t>(a.nativeRows) % 4 == 0 && a.channel.rowBytes % 4 == 0, "the row copy needs whole aligned words");
}

#if defined(HAVE_CUDA)
std::unique_ptr<const IEngramExchange> prepareCUDAEngramExchange(DeviceId device, const EngramExchangeArguments &arguments);
#endif

std::unique_ptr<const IEngramExchange> prepareEngramExchange(DeviceId device, const EngramExchangeArguments &arguments)
{
    admitEngramExchange(arguments);
#if defined(HAVE_CUDA)
    if (device.is_cuda()) return prepareCUDAEngramExchange(device, arguments);
#endif
    throw std::invalid_argument("DeepSeek-V4.1 n-gram exchange: no kernel exists for " + device.to_string());
}
} // namespace llaminar2::deepseek41
