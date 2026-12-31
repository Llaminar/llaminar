/**
 * @file CPURequestStateBankView.h
 * @brief Borrow existing CPU recurrent request banks for read-only publication planning.
 *
 * These addresses refer to the kernel's sole accepted-state allocation. The
 * view neither allocates nor copies state, counts capacity, or changes ownership.
 * GPU implementations have no host view and never implement this CPU-only API.
 */
#pragma once
#include <span>
#include <cstddef>
#include <vector>
namespace llaminar2 {
/** @brief Exact native bank geometry, stable until its current publication retires. */
struct CPURequestStateBankView {
    std::span<float> storage;
    int requests=0,stateElements=0;
    /** @brief Validate a requested prefix against the owner's actual native span. */
    bool contains(int count,int elements)const noexcept {
        return count>0 && elements>0 && count<=requests && elements==stateElements &&
            std::size_t(count)<=storage.size()/std::size_t(elements);
    }
};
/** @brief CPU-only read-only access to an already materialized request state owner. */
class ICPURequestStateBankView {
public:
    /** @brief Retire only the interface; the concrete kernel owns its native bank. */
    virtual ~ICPURequestStateBankView()=default;
    /** @brief Borrow exact existing backing without mutation, allocation, or workspace rebinding. */
    virtual CPURequestStateBankView cpuRequestStateBankView()noexcept=0;
};
/**
 * @brief Where the state of each request of a verifier lives.
 * @param seats The state of every request in a serving step; null when the kernel owns the bank.
 * @param kernel Kernel whose bank holds the states otherwise.
 * @param first Its copy of the state of request zero.
 * @return All live copies per request; empty when there is no complete owner.
 */
template <class Kernel>
std::vector<std::vector<float *>> cpuRequestStates(const std::vector<float *> *seats,Kernel *kernel,float *first,
    int requests,int elements)
{
    std::vector<std::vector<float *>> live;
    if(seats) {
        if(seats->size()!=std::size_t(requests))return {};
        for(auto *seat:*seats)live.push_back({seat});
        return live;
    }
    auto *owner=dynamic_cast<ICPURequestStateBankView *>(kernel);
    if(!owner || !first)return {};
    const auto bank=owner->cpuRequestStateBankView();
    if(!bank.contains(requests,elements))return {};
    for(int request=0;request<requests;++request)
        live.push_back({bank.storage.data()+std::size_t(request)*elements});
    if(live.front().front()!=first)live.front().push_back(first);
    return live;
}
}
