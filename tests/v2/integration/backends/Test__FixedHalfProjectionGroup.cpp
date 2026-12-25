/**
 * @file Test__FixedHalfProjectionGroup.cpp
 * @brief Captured ragged half groups retain the production fixed arithmetic tree.
 *
 * Every short row count, projection cardinality, packed-load edge and model
 * width is compared bytewise with the retained width-grouped production path.
 * Large/small/empty live replays poison all outputs and retain input/weight
 * ownership. Native graph inspection proves one projection node, zero private
 * memory, and no pointer-publication work in the new short-row group.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "utils/TestTensorFactory.h"
#include <gtest/gtest.h>
#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

extern "C" bool cudaFp32_stage_batched_projection_pointers(const float **, const float **,
    float **, const float *const *, const float *const *, float *const *, int, int, void *);
extern "C" bool rocmFp32_stage_batched_projection_pointers(const float **, const float **,
    float **, const float *const *, const float *const *, float *const *, int, int, void *);

namespace
{
using namespace llaminar2;
using namespace llaminar2::test;
/** @brief Reject backend failures at their first explicit observation edge. */
void requireHalf(bool ok, const char *edge) { if (!ok) throw std::runtime_error(edge); }
/** @brief Test-only completion before every borrowed DMA/graph owner retires. */
struct HalfObservationJoin
{
    IBackend *backend; DeviceId device; void *stream;
    ~HalfObservationJoin() { (void)backend->synchronizeStream(stream, device.ordinal); }
};
/** @brief Dispatch only the requested first-class native implementation. */
bool enqueueHalf(DeviceId device, const FixedHalfProjectionGroup &group,
                 int m, int k, void *stream, const DeviceRowRange *rows)
{
#ifdef HAVE_CUDA
    if (device.is_cuda()) return cudaFp16_short_projection_group(group, m, k, device.ordinal, stream, rows);
#endif
#ifdef HAVE_ROCM
    if (device.is_rocm()) return rocmFp16_short_projection_group(group, m, k, device.ordinal, stream, rows);
#endif
    throw std::invalid_argument("Half group fixture requires its compiled backend");
}
/** @brief Retain the independently compiled production width-grouped oracle. */
bool enqueueHalfOracle(DeviceId device, const FixedHalfProjectionGroup &group,
    const float **a, const float **b, float **c, const std::vector<float *> &outputs,
    int m, int k, void *stream, const DeviceRowRange *rows)
{
    for (int p = 0; p < group.size(); ++p)
    {
        const auto *input = reinterpret_cast<const float *>(group.input());
        const auto *weight = reinterpret_cast<const float *>(group.weight(p));
        float *output = outputs[p];
        bool ok = false;
#ifdef HAVE_CUDA
        if (device.is_cuda()) ok = cudaFp32_stage_batched_projection_pointers(a,b,c,
            &input,&weight,&output,1,device.ordinal,stream) &&
            cudaFp16_tiny_batched_projection(a,b,c,m,group.columns(p),k,1,device.ordinal,stream,rows);
#endif
#ifdef HAVE_ROCM
        if (device.is_rocm()) ok = rocmFp32_stage_batched_projection_pointers(a,b,c,
            &input,&weight,&output,1,device.ordinal,stream) &&
            rocmFp16_batched_projection(a,b,c,m,group.columns(p),k,1,device.ordinal,stream,rows);
#endif
        if (!ok) return false;
    }
    return true;
}
/** @brief Authored reduction operands; no host numeric oracle or runtime result. */
enum class HalfWitnessInput { One, AlternatingSignedZeros };
/** @brief Distinct physical half words at two original logical K lanes. */
struct HalfReductionWitness
{
    size_t first, second; ///< Original reduction coordinates.
    uint16_t first_word, second_word; ///< Exact source words; never host float conversions.
    HalfWitnessInput input = HalfWitnessInput::One; ///< Independent input pattern.
};
/**
 * @brief Prove one compact geometry under adversarial live-row replays.
 * @param device Exact native endpoint. @param m Physical short-row capacity.
 * @param k Reduction width. @param widths Independent positive output extents.
 * @param special Include every half word with NaN/Inf arithmetic witnesses.
 * @param witness Optional original-lane dual-NaN or signed-zero control, copied during setup.
 */
void proveHalfGroup(DeviceId device, int m, int k, const std::vector<int> &widths, bool special=false,
    std::optional<HalfReductionWitness> witness=std::nullopt)
{
    auto &context = GPUDeviceContextPool::instance().getContext(device);
    context.submitAndWait([&]
    {
        SCOPED_TRACE(::testing::Message() << device.toString() << " M=" << m << " K=" << k << " count=" << widths.size()
            << " witness=" << bool(witness) << " first=" << (witness?witness->first:0)
            << " second=" << (witness?witness->second:0) << " first_word=" << (witness?witness->first_word:0)
            << " second_word=" << (witness?witness->second_word:0));
        auto *backend = getBackendFor(device); void *stream = context.defaultStream();
        requireHalf(backend && stream, "Half group exact backend stream");
        std::vector<uint16_t> input_words(size_t(m)*k);
        const auto word=[](size_t i) { i%=63488; return uint16_t(i<31744?i:(i-31744)|0x8000u); };
        for(size_t i=0;i<input_words.size();++i) input_words[i]=word(i*73+1);
        if(special && k==1) {
            constexpr uint16_t values[]{0x3c00,0xbc00,0,0x8000,0x7c00,0xfc00,0x7c01,0x7e55};
            for(size_t i=0;i<input_words.size();++i) input_words[i]=values[i%8];
        } else if(special) for(size_t i=0;i<input_words.size();++i) input_words[i]=uint16_t(i*71+17);
        if(witness) {
            requireHalf(witness->first<size_t(k) && witness->second<size_t(k),"Half original-lane witness bounds");
            for(size_t i=0;i<input_words.size();++i)
                input_words[i]=witness->input==HalfWitnessInput::One?uint16_t(0x3c00):uint16_t((i&1)?0x8000:0);
        }
        auto input=std::make_unique<FP16Tensor>(std::vector<size_t>{size_t(m),size_t(k)},input_words);
        auto count=TestTensorFactory::createINT32({1});
        auto pointers=TestTensorFactory::createINT32({3*sizeof(void*)/sizeof(int32_t)});
        std::vector<std::unique_ptr<FP16Tensor>> weights;
        std::vector<std::unique_ptr<FP32Tensor>> outputs,oracle_outputs;
        std::vector<std::vector<uint16_t>> weight_words;
        std::vector<std::vector<float>> observed,expected,poisoned;
        for(size_t p=0;p<widths.size();++p) {
            const int n=widths[p]; weight_words.emplace_back(size_t(n)*k);
            for(size_t i=0;i<weight_words.back().size();++i)
                weight_words.back()[i]=special?uint16_t(i*(k==1?1:193)+(k==1?0:17)):word(i*193+p*113+17);
            if(witness) {
                std::fill(weight_words.back().begin(),weight_words.back().end(),
                    witness->input==HalfWitnessInput::One?uint16_t(0):uint16_t(0x3c00));
                for(int column=0;column<n;++column) {
                    weight_words.back()[size_t(column)*k+witness->first]=witness->first_word;
                    weight_words.back()[size_t(column)*k+witness->second]=witness->second_word;
                }
            }
            weights.push_back(std::make_unique<FP16Tensor>(std::vector<size_t>{size_t(n),size_t(k)},weight_words.back()));
            outputs.push_back(TestTensorFactory::createFP32Zeros({size_t(m+1),size_t(n)}));
            oracle_outputs.push_back(TestTensorFactory::createFP32Zeros({size_t(m+1),size_t(n)}));
            observed.emplace_back(size_t(m+1)*n); expected.emplace_back(size_t(m+1)*n);
            poisoned.emplace_back(size_t(m+1)*n,std::bit_cast<float>(UINT32_C(0x7fc01234)));
        }
        std::vector<float*> oracle_addresses;
        std::vector<uint16_t> returned_input(input_words.size()),returned_weight;
        int live=m;
        auto graph=context.createGraphCapture(stream),oracle=context.createGraphCapture(stream);
        HalfObservationJoin join{backend,device,stream};
        requireHalf(input->ensureOnDevice(device,stream) && count->ensureOnDevice(device,stream) &&
            pointers->allocateOnDevice(device,stream), "Half group admitted input storage");
        for(size_t p=0;p<widths.size();++p) {
            requireHalf(weights[p]->ensureOnDevice(device,stream) && outputs[p]->allocateOnDevice(device,stream) &&
                oracle_outputs[p]->allocateOnDevice(device,stream), "Half group admitted matrix storage");
            oracle_addresses.push_back(static_cast<float*>(oracle_outputs[p]->gpu_data_ptr()));
        }
        auto group=FixedHalfProjectionGroup::single(static_cast<const uint16_t*>(input->gpu_data_ptr()),
            static_cast<const uint16_t*>(weights[0]->gpu_data_ptr()),static_cast<float*>(outputs[0]->gpu_data_ptr()),widths[0]);
        for(size_t p=1;p<widths.size();++p) group.append(static_cast<const uint16_t*>(weights[p]->gpu_data_ptr()),
            static_cast<float*>(outputs[p]->gpu_data_ptr()),widths[p]);
        auto **a=static_cast<const float**>(pointers->gpu_data_ptr()); auto **b=a+1;
        auto **c=static_cast<float**>(pointers->gpu_data_ptr())+2;
        const auto rows=DeviceRowRange::deviceCounted(m,static_cast<const int32_t*>(count->gpu_data_ptr()));
        const auto wrong=DeviceRowRange::fullyActive(m+1);
        EXPECT_FALSE(enqueueHalf(device,group,m,k,nullptr,&rows));
        EXPECT_FALSE(enqueueHalf(device,group,0,k,stream,nullptr));
        EXPECT_FALSE(enqueueHalf(device,group,m,0,stream,&rows));
        EXPECT_FALSE(enqueueHalf(device,group,m,k,stream,&wrong));
        EXPECT_FALSE(enqueueHalf(device,group,kShortHalfProjectionMaxRows+1,k,stream,nullptr));
        requireHalf(backend->synchronizeStream(stream,device.ordinal),"Half group setup complete");
        {
            ScopedBackendGraphCapture capture(context,*graph,"ragged short half group");
            requireHalf(capture.begin(),"Half group capture begin");
            requireHalf(enqueueHalf(device,group,m,k,stream,&rows),"Half group capture body");
            capture.finish();
        }
        std::vector<GPUGraphKernelNodeInfo> nodes;
        ASSERT_TRUE(graph->inspectKernelNodes(nodes)); ASSERT_EQ(nodes.size(),1u);
        EXPECT_NE(nodes[0].name.find("short_half_projection_group_kernel"),std::string::npos);
        EXPECT_EQ(nodes[0].grid_x,unsigned(group.totalColumns())); EXPECT_EQ(nodes[0].grid_y,unsigned(m));
        EXPECT_EQ(nodes[0].local_memory_bytes_per_thread,0u);
        requireHalf(graph->instantiate(),"Half group instantiate");
        {
            ScopedBackendGraphCapture capture(context,*oracle,"retained production half oracle");
            requireHalf(capture.begin(),"Half oracle capture begin");
            requireHalf(enqueueHalfOracle(device,group,a,b,c,oracle_addresses,m,k,stream,&rows),"Half oracle capture body");
            capture.finish();
        }
        requireHalf(oracle->instantiate(),"Half oracle instantiate");
        for(int active:{m,0,1,m/2,m}) {
            live=active;
            requireHalf(backend->hostToDevice(count->gpu_data_ptr(),&live,sizeof(live),device.ordinal,stream),"Half group live publication");
            for(size_t p=0;p<widths.size();++p) requireHalf(
                backend->hostToDevice(outputs[p]->gpu_data_ptr(),poisoned[p].data(),poisoned[p].size()*4,device.ordinal,stream) &&
                backend->hostToDevice(oracle_outputs[p]->gpu_data_ptr(),poisoned[p].data(),poisoned[p].size()*4,device.ordinal,stream),"Half group poison publication");
            requireHalf(oracle->launch() && graph->launch(),"Half group retained replay");
            for(size_t p=0;p<widths.size();++p) requireHalf(
                backend->deviceToHost(observed[p].data(),outputs[p]->gpu_data_ptr(),observed[p].size()*4,device.ordinal,stream) &&
                backend->deviceToHost(expected[p].data(),oracle_outputs[p]->gpu_data_ptr(),expected[p].size()*4,device.ordinal,stream),"Half group terminal observation");
            requireHalf(backend->synchronizeStream(stream,device.ordinal),"Half group observation complete");
            for(size_t p=0;p<widths.size();++p) {
                const int comparison=std::memcmp(observed[p].data(),expected[p].data(),observed[p].size()*4);
                size_t first_difference=0;
                if(comparison!=0)
                    while(first_difference<observed[p].size() &&
                        std::bit_cast<uint32_t>(observed[p][first_difference])==
                        std::bit_cast<uint32_t>(expected[p][first_difference])) ++first_difference;
                ASSERT_EQ(comparison,0) << "projection=" << p << " live=" << live
                    << " first_word=" << first_difference << " observed=0x" << std::hex
                    << (first_difference<observed[p].size()?std::bit_cast<uint32_t>(observed[p][first_difference]):0u)
                    << " expected=0x"
                    << (first_difference<expected[p].size()?std::bit_cast<uint32_t>(expected[p][first_difference]):0u);
                if(witness && witness->input==HalfWitnessInput::AlternatingSignedZeros)
                    for(size_t i=0;i<size_t(live)*widths[p];++i)
                        EXPECT_EQ(std::bit_cast<uint32_t>(expected[p][i]),0u);
                for(size_t i=size_t(live)*widths[p];i<observed[p].size();++i)
                    ASSERT_EQ(std::bit_cast<uint32_t>(observed[p][i]),UINT32_C(0x7fc01234));
            }
        }
        requireHalf(backend->deviceToHost(returned_input.data(),input->gpu_data_ptr(),returned_input.size()*2,device.ordinal,stream) &&
            backend->synchronizeStream(stream,device.ordinal),"Half input immutable observation");
        EXPECT_EQ(returned_input,input_words);
        for(size_t p=0;p<widths.size();++p) {
            returned_weight.resize(weight_words[p].size());
            requireHalf(backend->deviceToHost(returned_weight.data(),weights[p]->gpu_data_ptr(),returned_weight.size()*2,device.ordinal,stream) &&
                backend->synchronizeStream(stream,device.ordinal),"Half weights immutable observation");
            EXPECT_EQ(returned_weight,weight_words[p]);
        }
    });
}
/** @brief Sweep short-row totality, group cardinality and K scheduling boundaries. */
void proveHalfBackend(DeviceId device)
{
    const std::array<int,8> widths{1,3,7,17,32,33,73,128};
    for(int m=1;m<=kShortHalfProjectionMaxRows;++m) {
        proveHalfGroup(device,m,65,std::vector<int>(widths.begin(),widths.begin()+1+m%8));
        if(::testing::Test::HasFatalFailure()) return;
    }
    for(int k:{1,63,64,127,128,129,255,256,257,2047,2048,2049,2559,2560,2561,4095,4096,4097})
        for(int m:{1,8,31}) {
            proveHalfGroup(device,m,k,{17,9,3,5});
            if(::testing::Test::HasFatalFailure()) return;
        }
    proveHalfGroup(device,8,1,{65536,32768},true);
    proveHalfGroup(device,8,257,{257,128,32,32},true);
    // Exact current GDN widths at every observed shard degree and live-row regime.
    for(int width:{48,24,12})for(int m:{1,9,31})
        proveHalfGroup(device,m,2560,{width,width});
    // Distinct signed payloads at every original reduction level, including odd
    // logical ownership. Compare the unchanged captured width-grouped kernel;
    // this test never canonicalizes payloads or substitutes a host sum.
    for(auto edge:{std::pair{0,128},std::pair{1,129},std::pair{0,64},std::pair{0,32},
                   std::pair{0,16},std::pair{0,8},std::pair{0,4},std::pair{0,2},std::pair{0,1}})
        for(unsigned signs=0;signs<4;++signs)for(bool reverse:{false,true}) {
            const uint16_t first=uint16_t((reverse?0x7e22:0x7e11)|((signs&1)?0x8000:0));
            const uint16_t second=uint16_t((reverse?0x7e11:0x7e22)|((signs&2)?0x8000:0));
            proveHalfGroup(device,3,256,{2,1},false,HalfReductionWitness{size_t(edge.first),size_t(edge.second),first,second});
        }
    for(int k:{257,2560})for(unsigned signs=0;signs<4;++signs)
        proveHalfGroup(device,9,k,{12,12},false,HalfReductionWitness{0,1,
            uint16_t((signs&1)?0xbc00:0x3c00),uint16_t((signs&2)?0xbc00:0x3c00),HalfWitnessInput::AlternatingSignedZeros});
}
#ifdef HAVE_CUDA
/**
 * @test One-row 16-bit projections that hold their input row equal the original one-column kernel bit for bit.
 *
 * Output counts cover a partly filled last block, an odd last column and more columns than one round of the resident grid.
 * Weights start on a 4-byte boundary and two bytes behind it. The oracle projects slices below 256 columns, which keep the
 * original one-column kernel. Every output byte beyond the live columns must stay untouched.
 */
TEST(HeldRowProjection, CUDA)
{
    const auto device = DeviceId::cuda(0);
    auto &context = GPUDeviceContextPool::instance().getContext(device);
    context.submitAndWait([&]
    {
        auto *backend = getBackendFor(device);
        void *stream = context.defaultStream();
        requireHalf(backend && stream, "Held row exact backend stream");
        HalfObservationJoin join{backend, device, stream};
        for (const int encoding : {0, 1})       // FP16, BF16
            for (const int k : {512, 2560, 4096})
                for (const int n : {256, 1009, 7001})
                    for (const int shift : {0, 1})
                    {
                        SCOPED_TRACE(::testing::Message() << "encoding=" << encoding << " K=" << k << " N=" << n << " shift=" << shift);
                        std::vector<float> row(k);
                        for (int i = 0; i < k; ++i) row[i] = (float((i * 7919) % 2003) - 1001.f) * 0x1.3p-9f;
                        std::vector<uint16_t> words(size_t(n) * k + 2);
                        for (size_t i = 0; i < words.size(); ++i)
                        {
                            const uint32_t h = uint32_t(i) * 2654435761u >> 9;
                            words[i] = uint16_t((h & 0x8000u) | (encoding ? 0x3b00u + (h & 0x3ffu) : 0x2c00u + (h & 0x1fffu)));
                        }
                        auto input = TestTensorFactory::createFP32Zeros({size_t(k)});
                        auto weights = std::make_unique<FP16Tensor>(std::vector<size_t>{words.size()}, words);
                        auto observed = TestTensorFactory::createFP32Zeros({size_t(n) + 16u});
                        auto expected = TestTensorFactory::createFP32Zeros({size_t(n) + 16u});
                        auto pointers = TestTensorFactory::createINT32({3 * sizeof(void *) / sizeof(int32_t)});
                        requireHalf(input->allocateOnDevice(device, stream) && weights->ensureOnDevice(device, stream) &&
                            observed->allocateOnDevice(device, stream) && expected->allocateOnDevice(device, stream) &&
                            pointers->allocateOnDevice(device, stream), "Held row admitted storage");
                        const std::vector<float> poison(size_t(n) + 16u, std::bit_cast<float>(UINT32_C(0x7fc01234)));
                        requireHalf(backend->hostToDevice(input->gpu_data_ptr(), row.data(), row.size() * 4, device.ordinal, stream) &&
                            backend->hostToDevice(observed->gpu_data_ptr(), poison.data(), poison.size() * 4, device.ordinal, stream) &&
                            backend->hostToDevice(expected->gpu_data_ptr(), poison.data(), poison.size() * 4, device.ordinal, stream),
                            "Held row operand publication");
                        auto **a = static_cast<const float **>(pointers->gpu_data_ptr());
                        auto **b = a + 1;
                        auto **c = static_cast<float **>(pointers->gpu_data_ptr()) + 2;
                        const auto project = [&](int first, int count, void *output) {
                            const auto *x = static_cast<const float *>(input->gpu_data_ptr());
                            const auto *w = reinterpret_cast<const float *>(static_cast<const uint16_t *>(weights->gpu_data_ptr()) + shift + size_t(first) * k);
                            auto *y = static_cast<float *>(output) + first;
                            requireHalf(cudaFp32_stage_batched_projection_pointers(a, b, c, &x, &w, &y, 1, device.ordinal, stream) &&
                                cudaFp32x16_tiny_batched_projection(a, b, c, 1, count, k, 1, encoding, device.ordinal, stream, nullptr, nullptr),
                                "Held row projection launch");
                        };
                        auto graph = context.createGraphCapture(stream);
                        {
                            ScopedBackendGraphCapture capture(context, *graph, "held-row projection");
                            requireHalf(capture.begin(), "Held row capture begin");
                            project(0, n, observed->gpu_data_ptr());
                            capture.finish();
                        }
                        std::vector<GPUGraphKernelNodeInfo> nodes;
                        ASSERT_TRUE(graph->inspectKernelNodes(nodes));
                        ASSERT_EQ(nodes.size(), 2u); // pointer publication and one projection
                        EXPECT_NE(nodes[1].name.find("m1_streaming_projection"), std::string::npos);
                        EXPECT_LE(nodes[1].grid_x, unsigned(n + 15) / 16u);
                        EXPECT_EQ(nodes[1].local_memory_bytes_per_thread, 0u);
                        requireHalf(graph->instantiate() && graph->launch() && graph->launch(), "Held row retained replay");
                        for (int first = 0; first < n; first += 200)
                            project(first, std::min(200, n - first), expected->gpu_data_ptr());
                        std::vector<float> left(poison.size()), right(poison.size());
                        requireHalf(backend->deviceToHost(left.data(), observed->gpu_data_ptr(), left.size() * 4, device.ordinal, stream) &&
                            backend->deviceToHost(right.data(), expected->gpu_data_ptr(), right.size() * 4, device.ordinal, stream) &&
                            backend->synchronizeStream(stream, device.ordinal), "Held row observation complete");
                        ASSERT_EQ(std::memcmp(left.data(), right.data(), left.size() * 4), 0);
                        ASSERT_EQ(std::bit_cast<uint32_t>(left[size_t(n)]), UINT32_C(0x7fc01234));
                        ASSERT_NE(std::bit_cast<uint32_t>(left[size_t(n) - 1u]), UINT32_C(0x7fc01234));
                    }
    });
}

/**
 * @test Two to six rows that share one read of a vocabulary matrix equal the original one-column kernel, row by row and bit for bit.
 *
 * The matrix is wide enough for the held-row schedule on every Hopper device, with a partly filled last round. Rows of 8,192 values use it for four rows only. Other devices keep their kernel and must give the same bits. Weights start on a 4-byte boundary and
 * two bytes behind it. One launch has a device-owned live count below its physical rows: the rows behind it must stay untouched.
 */
TEST(HeldRowsProjection, CUDA)
{
    const auto device = DeviceId::cuda(0);
    auto &context = GPUDeviceContextPool::instance().getContext(device);
    context.submitAndWait([&]
    {
        auto *backend = getBackendFor(device);
        void *stream = context.defaultStream();
        requireHalf(backend && stream, "Held rows exact backend stream");
        HalfObservationJoin join{backend, device, stream};
        constexpr int most = 6, n = 25013;
        const auto bits = [](float v) { return std::bit_cast<uint32_t>(v); };
        for (const int encoding : {0, 1}) // FP16, BF16
            for (const int k : {1024, 4096, 8192})
            {
                std::vector<uint16_t> words(size_t(n) * k + 2);
                for (size_t i = 0; i < words.size(); ++i)
                {
                    const uint32_t h = uint32_t(i) * 2654435761u >> 9;
                    words[i] = uint16_t((h & 0x8000u) | (encoding ? 0x3b00u + (h & 0x3ffu) : 0x2c00u + (h & 0x1fffu)));
                }
                std::vector<float> rows(size_t(most) * k);
                for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float((i * 7919) % 2003) - 1001.f) * 0x1.3p-9f;
                const std::vector<float> poison(size_t(most) * n + 16u, std::bit_cast<float>(UINT32_C(0x7fc01234)));
                auto input = TestTensorFactory::createFP32Zeros({rows.size()});
                auto weights = std::make_unique<FP16Tensor>(std::vector<size_t>{words.size()}, words);
                auto observed = TestTensorFactory::createFP32Zeros({poison.size()});
                auto expected = TestTensorFactory::createFP32Zeros({poison.size()});
                auto count = TestTensorFactory::createINT32({1});
                auto pointers = TestTensorFactory::createINT32({3 * sizeof(void *) / sizeof(int32_t)});
                requireHalf(input->allocateOnDevice(device, stream) && weights->ensureOnDevice(device, stream) && observed->allocateOnDevice(device, stream) &&
                    expected->allocateOnDevice(device, stream) && count->allocateOnDevice(device, stream) && pointers->allocateOnDevice(device, stream),
                    "Held rows admitted storage");
                requireHalf(backend->hostToDevice(input->gpu_data_ptr(), rows.data(), rows.size() * 4, device.ordinal, stream), "Held rows input publication");
                auto **a = static_cast<const float **>(pointers->gpu_data_ptr());
                auto **b = a + 1;
                auto **c = static_cast<float **>(pointers->gpu_data_ptr()) + 2;
                for (const int shift : {0, 1})
                {
                    const auto project = [&](int m, int row, int first, int columns, void *output, const DeviceRowRange *live) {
                        const auto *x = static_cast<const float *>(input->gpu_data_ptr()) + size_t(row) * k;
                        const auto *w = reinterpret_cast<const float *>(static_cast<const uint16_t *>(weights->gpu_data_ptr()) + shift + size_t(first) * k);
                        auto *y = static_cast<float *>(output) + size_t(row) * n + first;
                        requireHalf(cudaFp32_stage_batched_projection_pointers(a, b, c, &x, &w, &y, 1, device.ordinal, stream) &&
                            cudaFp32x16_tiny_batched_projection(a, b, c, m, columns, k, 1, encoding, device.ordinal, stream, live, nullptr),
                            "Held rows projection launch");
                    };
                    requireHalf(backend->hostToDevice(expected->gpu_data_ptr(), poison.data(), poison.size() * 4, device.ordinal, stream), "Held rows poison");
                    for (int row = 0; row < most; ++row)
                        for (int first = 0; first < n; first += 200) project(1, row, first, std::min(200, n - first), expected->gpu_data_ptr(), nullptr);
                    std::vector<float> right(poison.size());
                    requireHalf(backend->deviceToHost(right.data(), expected->gpu_data_ptr(), right.size() * 4, device.ordinal, stream) &&
                        backend->synchronizeStream(stream, device.ordinal), "Held rows oracle observation");
                    for (int m = 2; m <= most; ++m)
                        for (const int live : {m, m - 1, 0})
                        {
                            if (k == 8192 && m != 4) continue;
                            SCOPED_TRACE(::testing::Message() << "encoding=" << encoding << " K=" << k << " shift=" << shift << " rows=" << m << " live=" << live);
                            const auto range = DeviceRowRange::deviceCounted(m, static_cast<const int32_t *>(count->gpu_data_ptr()));
                            requireHalf(backend->hostToDevice(count->gpu_data_ptr(), &live, sizeof(live), device.ordinal, stream) &&
                                backend->hostToDevice(observed->gpu_data_ptr(), poison.data(), poison.size() * 4, device.ordinal, stream), "Held rows operand publication");
                            auto graph = context.createGraphCapture(stream);
                            {
                                ScopedBackendGraphCapture capture(context, *graph, "held-rows projection");
                                requireHalf(capture.begin(), "Held rows capture begin");
                                project(m, 0, 0, n, observed->gpu_data_ptr(), live == m ? nullptr : &range);
                                capture.finish();
                            }
                            std::vector<GPUGraphKernelNodeInfo> nodes;
                            ASSERT_TRUE(graph->inspectKernelNodes(nodes));
                            ASSERT_EQ(nodes.size(), 2u); // pointer publication and one projection
                            const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
                            EXPECT_EQ(nodes[1].name.find("held_rows_projection") != std::string::npos, hardware.sm_major == 9 && hardware.sm_minor == 0) << nodes[1].name;
                            EXPECT_EQ(nodes[1].local_memory_bytes_per_thread, 0u);
                            requireHalf(graph->instantiate() && graph->launch() && graph->launch(), "Held rows retained replay");
                            std::vector<float> left(poison.size());
                            requireHalf(backend->deviceToHost(left.data(), observed->gpu_data_ptr(), left.size() * 4, device.ordinal, stream) &&
                                backend->synchronizeStream(stream, device.ordinal), "Held rows observation complete");
                            ASSERT_EQ(std::memcmp(left.data(), right.data(), size_t(live) * n * 4), 0);
                            for (size_t i = size_t(live) * n; i < left.size(); ++i) ASSERT_EQ(bits(left[i]), UINT32_C(0x7fc01234)) << i;
                        }
                }
            }
    });
}
/** @test CUDA short projection groups retain exact bytes with one native node. */
TEST(FixedHalfProjectionGroup, CUDA) { proveHalfBackend(DeviceId::cuda(0)); }
#endif
#ifdef HAVE_ROCM
/** @test ROCm packed short projection groups retain exact bytes and live extents. */
TEST(FixedHalfProjectionGroup, ROCm) { proveHalfBackend(DeviceId::rocm(0)); }
#endif
} // namespace
