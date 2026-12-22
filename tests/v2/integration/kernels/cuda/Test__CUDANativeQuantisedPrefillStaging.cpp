/**
 * @file Test__CUDANativeQuantisedPrefillStaging.cpp
 * @brief Captured byte/resource proof for production packed-operand staging.
 *
 * All candidates capture the exact BK64 symbol in the production core. No
 * device body is recompiled by this fixture: RDC/compiler flags can otherwise
 * change resource use even when the shared source text is identical.
 * RegisterDecode is the arithmetic oracle; the existing broader GEMM gate
 * independently verifies it against public M1. Sweep all staged encodings, row
 * boundaries, partial tiles, odd K halves, canonical folds and epilogues. Poison
 * output/guards before twenty captured replays. Compiler spills cannot enter
 * capture, and no timing threshold belongs in this functional preflight.
 * Exact-overlay promotion also sweeps every structurally staged output tile;
 * byte proof for the historical tile alone cannot certify another launch grid.
 * BK256 additionally exercises the public launch bridge on every device before
 * any resource query can accidentally configure its context-local attributes.
 * An analytic signed-extreme case independently checks shared activation
 * corrections: zero weight scales and unit minima must yield the exact row sum,
 * including padded tiles, odd K halves, and every staging schedule.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedGemvDispatchHeuristic.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillDiagnostics.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include <algorithm>
#include <array>
#include <barrier>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" {
/** @brief Production prefill bridge; the fixture never recompiles a device body. */
bool cudaNativeQuantisedPrefill_fp32_withPolicy(
    const int8_t*, const uint8_t*, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes,
    float*, const float*, const int32_t*, int, int, int,
    float, float, const float*, const float*, uint8_t, uint8_t, int, void*,
    CUDAPrefillContext*);
/** @brief Select the existing diagnostic BK256 candidate before workers start. */
void cudaNativeQuantisedPrefill_setBK256Mode(int);
/** @brief Preserve the caller's launch policy across the focused fixture. */
int cudaNativeQuantisedPrefill_getBK256Mode();
}

namespace
{

/** @brief Surface the first backend error before accepting any evidence. */
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

/** @brief Stable typed storage owned only by the untimed diagnostic fixture. */
template<class T> struct Buffer {
    T* data = nullptr;
    std::size_t count;
    /** @brief Allocate once before graph construction. */
    explicit Buffer(std::size_t n) : count(n) { check(cudaMalloc(&data,n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    /** @brief Retire after the fixture stream has drained. */
    ~Buffer() { if (data) cudaFree(data); }
    /** @brief Upload the exact host extent on the explicit producer stream. */
    void upload(const std::vector<T>& source,cudaStream_t stream) {
        if (!stream || source.size()!=count) throw std::runtime_error("bad upload");
        check(cudaMemcpyAsync(data,source.data(),count*sizeof(T),cudaMemcpyHostToDevice,stream));
    }
};

/** @brief Own graph lifetimes and the terminal join before buffers are released. */
struct Session {
    cudaStream_t stream = nullptr;
    std::array<cudaGraph_t,4> graphs{};
    std::array<cudaGraphExec_t,4> execs{};
    /** @brief Create the exact non-default stream before capture. */
    Session() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    /** @brief Drain the diagnostic queue and retire graphs before the stream. */
    ~Session() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto e:execs) if(e) cudaGraphExecDestroy(e);
        for (auto g:graphs) if(g) cudaGraphDestroy(g);
        if(stream) cudaStreamDestroy(stream);
    }
};

/** @brief Scope candidate selection; worker threads only read this policy. */
struct BK256Candidate {
    const int previous = cudaNativeQuantisedPrefill_getBK256Mode();
    /** @brief Force both BK256 geometries through the ordinary launch bridge. */
    BK256Candidate() { cudaNativeQuantisedPrefill_setBK256Mode(1); }
    /** @brief Restore AUTO or the original caller selection after all joins. */
    ~BK256Candidate() { cudaNativeQuantisedPrefill_setBK256Mode(previous); }
};

/**
 * @brief Capture the production BK256 launch without metadata-query priming.
 * @param device CUDA ordinal whose current context must own the opt-in.
 * @param rows Logical M; 32 selects narrow and larger M selects wide BK256.
 *
 * Q4_0 nibble 9 with unit FP16 scale decodes to +1. Unit INT8 activations and
 * FP32 block scales therefore have the independent, exactly representable
 * answer K. All buffers precede capture and twenty replays poison output plus
 * guards. Resource queries deliberately happen only AFTER successful replay:
 * those queries configure shared-memory attributes and would hide the defect.
 */
void verifyBK256Context(int device, int rows)
{
    check(cudaSetDevice(device));
    constexpr int n = 896, k = 4864;
    const std::size_t blocks = std::size_t(n) * (k / 32);
    const std::size_t elements = std::size_t(rows) * k;
    const std::size_t outputs = std::size_t(rows) * n;
    Buffer<uint8_t> payload(blocks * 16);
    Buffer<uint16_t> scales(blocks);
    Buffer<int8_t> activation(elements);
    Buffer<float> activation_scales(elements / 32), output(outputs + 8);
    std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)>
        context(cudaPrefillContext_create(device), cudaPrefillContext_destroy);
    if (!context) throw std::runtime_error("missing production prefill context");
    const std::vector<uint8_t> host_payload(payload.count, 0x99);
    const std::vector<uint16_t> host_scales(scales.count, 0x3c00);
    const std::vector<int8_t> host_activation(activation.count, 1);
    const std::vector<float> host_activation_scales(activation_scales.count, 1);
    Session session;
    payload.upload(host_payload, session.stream);
    scales.upload(host_scales, session.stream);
    activation.upload(host_activation, session.stream);
    activation_scales.upload(host_activation_scales, session.stream);
    check(cudaStreamSynchronize(session.stream));
    check(cudaStreamBeginCapture(session.stream, cudaStreamCaptureModeThreadLocal));
    const bool launched = cudaNativeQuantisedPrefill_fp32_withPolicy(
        activation.data, payload.data, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes{scales.data, nullptr, nullptr, 0}, output.data,
        activation_scales.data, nullptr, rows, n, k, 1, 0, nullptr, nullptr,
        0, 0, device, session.stream, context.get());
    // End even an invalidated capture before unwinding its stream/buffers.
    const auto ended = cudaStreamEndCapture(session.stream, &session.graphs[0]);
    if (!launched) throw std::runtime_error("BK256 production launch failed on CUDA:" +
        std::to_string(device) + " rows=" + std::to_string(rows));
    check(ended);
    check(cudaGraphInstantiate(&session.execs[0], session.graphs[0], nullptr, nullptr, 0));
    std::vector<float> actual(output.count);
    for (int replay = 0; replay < 20; ++replay) {
        check(cudaMemsetAsync(output.data, 0x7e, output.count * sizeof(float), session.stream));
        check(cudaGraphLaunch(session.execs[0], session.stream));
        check(cudaMemcpyAsync(actual.data(), output.data, output.count * sizeof(float),
            cudaMemcpyDeviceToHost, session.stream));
        check(cudaStreamSynchronize(session.stream));
        for (std::size_t i = 0; i < outputs; ++i)
            if (actual[i] != float(k)) throw std::runtime_error("BK256 analytic output mismatch");
        for (std::size_t i = outputs; i < actual.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &actual[i], sizeof(bits));
            if (bits != 0x7e7e7e7eu) throw std::runtime_error("BK256 output guard corruption");
        }
    }
    CUDADensePrefillKernelResources primary{}, auxiliary{};
    if (!cudaNativeQuantisedPrefill_queryLastLaunchResources(0, n, k, device, &primary, &auxiliary))
        throw std::runtime_error("BK256 resource identity missing");
    EXPECT_EQ(primary.dynamic_shared_memory_bytes, rows <= 32 ? 40960u : 59392u);
    EXPECT_EQ(primary.local_memory_bytes_per_thread, 0u);
    EXPECT_GT(primary.max_active_blocks_per_sm, 0);
}

/** @brief Cheap deterministic fixture bytes; no source-format conversion occurs. */
uint32_t mixed(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15;
    x *= 0x846ca68bU; return x ^ (x >> 16);
}

/** @brief Explicit final-output arithmetic covered independently of staging. */
enum class Epilogue { Identity, AffineBias };

/**
 * @brief Independently describe the four already-rejected staging identities.
 * @tparam CB Physical packed codebook.
 * @tparam Canonical Whether this is the partitioned arithmetic family.
 * @tparam Mode Requested operand-staging specialization.
 * @param tile Output geometry under test.
 * @return Whether production must expose a spill-free compiled symbol.
 *
 * Previously the diagnostic query exposed these symbols with local memory and
 * this fixture declined to capture them. Build enforcement now excludes them
 * altogether; every other staged identity must still be present and replayed.
 */
template<int CB, bool Canonical, int Mode>
constexpr bool expectedStagingSymbol(int tile)
{
    return !((CB == 5 || CB == 7) && !Canonical && tile == 2 && Mode >= 2);
}

/** @brief Compare the production query with the independently named symbol.
 * @tparam CB Actual packed codebook, including asymmetric metadata variants.
 * @tparam Canonical Whether this symbol publishes disjoint partition partials.
 * @tparam Mode Exact typed staging template encoded by the diagnostic API.
 * This detects a query that accidentally inspects RegisterDecode while a
 * candidate would launch another specialization, before accepting its timings.
 */
template<int CB, bool Canonical, int Mode>
void verifyResourceIdentity(std::set<const void *> &symbols)
{
    using llaminar2::cuda::prefill::PrefillStagingSchedule;
    constexpr int wn = CB == 7 ? 2 : 4;
    constexpr int threads = 4 * wn * 32;
    constexpr int tile = CB == 7 ? 2 : 5;
    constexpr auto staging = static_cast<PrefillStagingSchedule>(Mode);
    SCOPED_TRACE(::testing::Message() << "codebook=" << CB
        << " canonical=" << Canonical << " staging=" << Mode);
    CUDADensePrefillKernelResources primary{}, auxiliary{};
    const bool available = cudaNativeQuantisedPrefill_queryCandidateResources(
        CB, tile, Canonical ? 1 : 0, 0, 0, &primary, &auxiliary, staging);
    ASSERT_EQ(available, (expectedStagingSymbol<CB, Canonical, Mode>(tile)));
    if (!available)
    {
        EXPECT_EQ(primary.kernel_symbol, nullptr);
        EXPECT_EQ(auxiliary.kernel_symbol, nullptr);
        return;
    }
    ASSERT_NE(primary.kernel_symbol, nullptr);
    // A wrong visitor branch must not let two candidate identities inspect
    // and capture the same symbol under different schedule names.
    EXPECT_TRUE(symbols.insert(primary.kernel_symbol).second);
    const char *symbol_name = nullptr;
    check(cudaFuncGetName(&symbol_name, primary.kernel_symbol));
    ASSERT_NE(symbol_name, nullptr);
    EXPECT_NE(std::string(symbol_name).find("nativeQuantisedTC_BK64"), std::string::npos);
    cudaFuncAttributes attributes{};
    int resident = 0;
    check(cudaFuncGetAttributes(&attributes, primary.kernel_symbol));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, primary.kernel_symbol, threads, 0));
    EXPECT_EQ(primary.registers_per_thread, attributes.numRegs);
    EXPECT_EQ(primary.local_memory_bytes_per_thread, attributes.localSizeBytes);
    EXPECT_EQ(primary.static_shared_memory_bytes, attributes.sharedSizeBytes);
    EXPECT_EQ(primary.dynamic_shared_memory_bytes, 0u);
    EXPECT_EQ(primary.threads_per_block, threads);
    EXPECT_EQ(primary.max_threads_per_block, attributes.maxThreadsPerBlock);
    EXPECT_EQ(primary.max_active_blocks_per_sm, resident);
    if constexpr (Canonical)
    {
        ASSERT_NE(auxiliary.kernel_symbol, nullptr);
        check(cudaFuncGetName(&symbol_name, auxiliary.kernel_symbol));
        ASSERT_NE(symbol_name, nullptr);
        EXPECT_NE(std::string(symbol_name).find("canonical_kpart_reduce"), std::string::npos);
        EXPECT_EQ(auxiliary.threads_per_block, 256);
        EXPECT_EQ(auxiliary.local_memory_bytes_per_thread, 0u);
        EXPECT_GT(auxiliary.max_active_blocks_per_sm, 0);
    }
    else
    {
        EXPECT_EQ(auxiliary.kernel_symbol, nullptr);
        EXPECT_EQ(auxiliary.registers_per_thread, 0);
        EXPECT_EQ(auxiliary.threads_per_block, 0);
    }
}

/** @brief Query all four staging identities for both publication families. */
template<int CB>
void verifyCodebookResources(std::set<const void *> &symbols)
{
    [&]<int... Mode>(std::integer_sequence<int, Mode...>) {
        (verifyResourceIdentity<CB, false, Mode>(symbols), ...);
        (verifyResourceIdentity<CB, true, Mode>(symbols), ...);
    }(std::make_integer_sequence<int, 4>{});
}

/** @brief Compare one retained graph family without a performance threshold.
 * @tparam CB Physical codebook of the native nibble-payload family.
 * @tparam Canonical Write every grid-Z partition instead of folding in one CTA.
 * @param m Logical row count, including verifier and prefill boundaries.
 * @param n Logical column count, including partial physical fragments.
 * @param k Reduction width divisible by 32.
 * @param kb Exact partition count of the canonical ordered fold.
 * @param epilogue Identity or scaled/biased final output.
 * @param tile_id Exact production output-tile identity, independent of staging.
 */
template<int CB, bool Canonical = false>
void run(int m,int n,int k,int kb,Epilogue epilogue,int tile_id=CB==7?2:5) {
    if (tile_id < 0 || tile_id > 5 || tile_id == 1)
        throw std::runtime_error("unsupported staged tile identity");
    // Independent launch geometry makes a wrong resource-visitor selection
    // observable: the fixture does not invoke a second device implementation.
    const int tile_rows = tile_id >= 4 ? 128 : 64;
    const int tile_columns = tile_id == 0 ? 64 : 128;
    constexpr auto *format = llaminar2::native_quantised_formats::forSourceIdentity(CB, false);
    static_assert(format != nullptr, "fixture source identity is not in the canonical catalog");
    constexpr int pb = format->payload_bytes;
    if constexpr (Canonical)
        if (kb <= 1) throw std::runtime_error("partition producer requires multiple partitions");
    const std::size_t output_elements = std::size_t(m) * n * (Canonical ? kb : 1);
    const std::size_t blocks=std::size_t(n)*(k/32), elements=std::size_t(m)*k;
    std::vector<uint8_t> payload(blocks*pb);
    std::vector<uint16_t> scales(blocks),mins(blocks);
    std::vector<int8_t> activation(elements);
    std::vector<float> activation_scales(elements/32);
    std::vector<int32_t> sums(elements/32);
    for(std::size_t i=0;i<payload.size();++i) payload[i]=uint8_t(mixed(i+77));
    for(std::size_t i=0;i<blocks;++i) {
        scales[i]=uint16_t(0x2400u+(mixed(i+25)&0x7ffu));
        mins[i]=uint16_t(0xa000u+(mixed(i+51)&0x7ffu));
    }
    if constexpr (llaminar2::nativeQuantisedScalePlaneBytes(CB) == 1) {
        // Native MXFP4: one admitted E8M0 byte per block (2^-10..2^5) plus zero
        // markers. An odd block count leaves a ragged final word, as in production.
        auto *bytes = reinterpret_cast<uint8_t *>(scales.data());
        std::fill(bytes, bytes + scales.size() * sizeof(uint16_t), uint8_t{0});
        for(std::size_t i=0;i<blocks;++i)
            bytes[i] = mixed(i+25)%23==7 ? uint8_t{0} : uint8_t(118u+mixed(i+25)%16u);
    }
    for(std::size_t i=0;i<elements;++i) activation[i]=int(mixed(i+133)%255)-127;
    for(int row=0;row<m;++row) for(int block=0;block<k/32;++block) {
        activation_scales[std::size_t(row)*(k/32)+block]=float(1+mixed(row+block*7)%31)/256;
        int sum=0;
        for(int e=0;e<32;++e) sum+=activation[std::size_t(row)*k+block*32+e];
        sums[std::size_t(block)*m+row]=sum;
    }
    Buffer<uint8_t> p(payload.size()); Buffer<uint16_t> s(blocks),b(blocks);
    Buffer<int8_t> a(elements); Buffer<float> sa(elements/32),out(output_elements+8);
    Buffer<int32_t> asum(elements/32);
    const bool affine = epilogue == Epilogue::AffineBias;
    float alpha = affine ? -0.375f : 1.0f;
    float beta = affine ? 0.625f : 0.0f;
    std::vector<float> previous(std::size_t(m)*n), bias(n);
    for(std::size_t i=0;i<previous.size();++i) previous[i]=float(int(mixed(i+501)%257)-128)/64.0f;
    for(int i=0;i<n;++i) bias[i]=float(int(mixed(i+901)%63)-31)/32.0f;
    Buffer<float> prior(previous.size()), column_bias(bias.size());
    Session session;
    prior.upload(previous,session.stream); column_bias.upload(bias,session.stream);
    p.upload(payload,session.stream);s.upload(scales,session.stream);b.upload(mins,session.stream);
    a.upload(activation,session.stream);sa.upload(activation_scales,session.stream);asum.upload(sums,session.stream);
    check(cudaStreamSynchronize(session.stream));
    bool admitted[4]{};
    auto prepare=[&]<int Mode>() {
        // Every mode uses the same production tile for this codebook. Only
        // payload staging and the selected shared metadata view differ.
        constexpr auto staging = static_cast<llaminar2::cuda::prefill::PrefillStagingSchedule>(Mode);
        CUDADensePrefillKernelResources primary{}, auxiliary{};
        const bool available = cudaNativeQuantisedPrefill_queryCandidateResources(
                CB, tile_id, Canonical ? 1 : 0, 0, 0,
                &primary, &auxiliary, staging);
        if (!expectedStagingSymbol<CB, Canonical, Mode>(tile_id)) {
            if (available || primary.kernel_symbol || auxiliary.kernel_symbol)
                throw std::runtime_error("resource-excluded staging symbol was compiled");
            return;
        }
        if (!available || !primary.kernel_symbol)
            throw std::runtime_error("production candidate symbol is missing");
        admitted[Mode]=primary.local_memory_bytes_per_thread==0 && primary.max_active_blocks_per_sm>0;
        if(!admitted[Mode])
            throw std::runtime_error("required staging symbol failed resource admission");
        // Arguments use the same public partition ABI as the production body.
        // cudaLaunchKernel copies their values into the captured node; all
        // pointed-to storage outlives graph replay and the terminal join.
        uint32_t *emins = nullptr;
        float *prior_data = affine ? prior.data : nullptr;
        float *bias_data = affine ? column_bias.data : nullptr;
        llaminar2::cuda::prefill::CanonicalM1PartitionGeometry partitions{
            kb, (k / 32 + kb - 1) / kb};
        int ordered = 1;
        // The kernel takes one typed metadata-plane argument (per-block planes here).
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta{s.data, b.data, emins, 0};
        void *arguments[]{&a.data, &p.data, &meta,
            &out.data, &sa.data, &asum.data, &prior_data, &bias_data,
            &m, &n, &k, &alpha, &beta, &partitions, &ordered};
        check(cudaStreamBeginCapture(session.stream,cudaStreamCaptureModeThreadLocal));
        const auto launch_error = cudaLaunchKernel(primary.kernel_symbol,
            dim3((m+tile_rows-1)/tile_rows,(n+tile_columns-1)/tile_columns,Canonical?kb:1),
            dim3(primary.threads_per_block), arguments, 0, session.stream);
        const auto end_error=cudaStreamEndCapture(session.stream,&session.graphs[Mode]);
        check(launch_error);check(end_error);
        check(cudaGraphInstantiate(&session.execs[Mode],session.graphs[Mode],nullptr,nullptr,0));
    };
    prepare.template operator()<0>();prepare.template operator()<1>();
    prepare.template operator()<2>();prepare.template operator()<3>();
    if(!admitted[0]) throw std::runtime_error("baseline resources invalid");
    std::vector<float> oracle(out.count),actual(out.count);
    for(int mode=0;mode<4;++mode) if(admitted[mode]) {
        for(int replay=0;replay<20;++replay) {
            check(cudaMemsetAsync(out.data,0x7e,out.count*sizeof(float),session.stream));
            check(cudaGraphLaunch(session.execs[mode],session.stream));
            check(cudaMemcpyAsync(actual.data(),out.data,out.count*sizeof(float),cudaMemcpyDeviceToHost,session.stream));
            check(cudaStreamSynchronize(session.stream));
            for(std::size_t i=output_elements;i<out.count;++i) {
                uint32_t guard; std::memcpy(&guard,&actual[i],4);
                if(guard!=0x7e7e7e7eu) throw std::runtime_error("output guard corruption");
            }
            if(mode==0 && replay==0) oracle=actual;
            else if(std::memcmp(oracle.data(),actual.data(),out.count*sizeof(float)))
                throw std::runtime_error("captured output byte mismatch");
        }
    }
}

/** @brief Exercise all rows through M65 and larger physical-tile boundaries. */
template<int CB>
void verifyCodebook()
{
    for(int m=1;m<=65;++m) {
        SCOPED_TRACE(::testing::Message() << "codebook=" << CB << " m=" << m << " n=9 k=96 partitions=2");
        run<CB>(m,9,96,2,Epilogue::Identity);
    }
    for(int m : {1,33,129,513})
        for(int n : {1,127,128,129})
            for(int partitions : {1,3,20,40})
                for(auto epilogue : {Epilogue::Identity,Epilogue::AffineBias}) {
                    SCOPED_TRACE(::testing::Message() << "codebook=" << CB << " m=" << m << " n=" << n
                        << " k=1056 partitions=" << partitions << " epilogue=" << int(epilogue));
                    run<CB>(m,n,1056,partitions,epilogue);
                }
    // Private producers can begin on an odd 32-value half and can own empty
    // trailing partitions. Compare the entire partial buffer, not just final
    // output, so a later reducer cannot mask an unwritten or reordered slice.
    for (int m : {1, 31, 129})
        for (int partitions : {2, 3, 20, 40})
        {
            SCOPED_TRACE(::testing::Message() << "private codebook=" << CB
                << " m=" << m << " n=129 k=1056 partitions=" << partitions);
            run<CB, true>(m, 129, 1056, partitions, Epilogue::Identity);
        }
}
} // namespace

/** @brief Shared correction producers retain signed range and padded-slot ownership. */
TEST(CUDANativeQuantisedPrefillStaging, SharedActivationCorrectionsMatchExactRowSums)
{
    // This standalone native fixture bypasses backend/DeviceManager startup.
    // Admit physical facts explicitly before any production planner or capture.
    llaminar2::initializeCUDAHardwareMetadata();
    check(cudaSetDevice(0));
    constexpr int m = 129, n = 129, k = 1056;
    const int blocks = n * (k / 32);
    const int outputs = m * n;
    Buffer<int8_t> activation(m * k);
    Buffer<int32_t> activation_block_sums(m * k / 32);
    Buffer<float> activation_scales(m * k / 32), output(outputs + 8);
    Buffer<uint16_t> scales(blocks), minima(blocks);
    std::vector<int8_t> host_activation(m * k);
    std::vector<int32_t> host_block_sums(activation_block_sums.count, 0);
    std::vector<float> expected(m), actual(outputs + 8);
    const std::vector<float> host_activation_scales(activation_scales.count, 1);
    const std::vector<uint16_t> host_scales(scales.count, 0);
    const std::vector<uint16_t> host_minima(minima.count, 0x3c00);
    for (int row = 0; row < m; ++row)
        for (int column = 0; column < k; ++column)
        {
            const int value = ((row + column / 8) % 3 == 0) ? -128 : 127;
            host_activation[row * k + column] = value;
            host_block_sums[(column / 32) * m + row] += value;
            expected[row] += value;
        }
    // Zero unsigned payload and zero scale leave only the additive unit
    // minimum. The answer is exact even across the serial partition fold.
    for (uint8_t codebook : {uint8_t{5}, uint8_t{7}})
    {
        const auto *format = llaminar2::native_quantised_formats::forSourceIdentity(codebook, false);
        ASSERT_NE(format, nullptr);
        Buffer<uint8_t> payload(blocks * format->payload_bytes);
        const std::vector<uint8_t> host_payload(payload.count, 0);
        for (int tile : {3, 5})
            for (int mode = 0; mode < 4; ++mode)
                for (const bool supplied_sums : {false, true})
                {
                    SCOPED_TRACE(::testing::Message() << "CB=" << int(codebook)
                        << " tile=" << tile << " staging=" << mode
                        << " supplied_sums=" << supplied_sums);
                    Session session;
                    activation.upload(host_activation, session.stream);
                    // Exercise both the quantizer-owned block-major sums and
                    // exact on-load sums; neither may use padded-tile strides.
                    activation_block_sums.upload(host_block_sums, session.stream);
                    activation_scales.upload(host_activation_scales, session.stream);
                    payload.upload(host_payload, session.stream);
                    scales.upload(host_scales, session.stream);
                    minima.upload(host_minima, session.stream);
                    check(cudaStreamSynchronize(session.stream));
                    CUDADensePrefillKernelResources primary{}, auxiliary{};
                    ASSERT_TRUE(cudaNativeQuantisedPrefill_queryCandidateResources(
                        codebook, tile, 0, 0, 0, &primary, &auxiliary,
                        static_cast<llaminar2::cuda::prefill::PrefillStagingSchedule>(mode)));
                    ASSERT_EQ(primary.local_memory_bytes_per_thread, 0u);
                    uint32_t *emins = nullptr;
                    int32_t *activation_sums = supplied_sums
                        ? activation_block_sums.data : nullptr;
                    float *prior = nullptr, *bias = nullptr;
                    float alpha = 1, beta = 0;
                    llaminar2::cuda::prefill::CanonicalM1PartitionGeometry partitions{3, 11};
                    int ordered = 1;
                    // CUDA copies these immutable dimensions at capture; it never
                    // retains a pointer to the host's scalar argument array.
                    int rows = m, columns = n, reduction = k;
                    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta{
                        scales.data, minima.data, emins, 0};
                    void *arguments[]{&activation.data, &payload.data, &meta,
                        &output.data, &activation_scales.data,
                        &activation_sums, &prior, &bias, &rows, &columns, &reduction,
                        &alpha, &beta, &partitions, &ordered};
                    check(cudaStreamBeginCapture(session.stream, cudaStreamCaptureModeThreadLocal));
                    const int tile_rows = tile == 5 ? 128 : 64;
                    check(cudaLaunchKernel(primary.kernel_symbol,
                        dim3((m + tile_rows - 1) / tile_rows, (n + 127) / 128),
                        dim3(primary.threads_per_block), arguments, 0, session.stream));
                    check(cudaStreamEndCapture(session.stream, &session.graphs[0]));
                    check(cudaGraphInstantiate(&session.execs[0], session.graphs[0], nullptr, nullptr, 0));
                    for (int replay = 0; replay < 20; ++replay)
                    {
                        check(cudaMemsetAsync(output.data, 0x7e, output.count * sizeof(float), session.stream));
                        check(cudaGraphLaunch(session.execs[0], session.stream));
                        check(cudaMemcpyAsync(actual.data(), output.data, output.count * sizeof(float),
                            cudaMemcpyDeviceToHost, session.stream));
                        check(cudaStreamSynchronize(session.stream));
                        for (int i = 0; i < outputs; ++i)
                            ASSERT_EQ(actual[i], expected[i / n]);
                        for (int i = outputs; i < outputs + 8; ++i)
                        {
                            uint32_t bits;
                            std::memcpy(&bits, &actual[i], sizeof(bits));
                            ASSERT_EQ(bits, 0x7e7e7e7eu);
                        }
                    }
                }
    }
}

/** @brief Device switches cannot reuse another CUDA context's function opt-in. */
TEST(CUDANativeQuantisedPrefillStaging, BK256CapturedLaunchOwnsEveryDeviceContext)
{
    // This standalone native fixture bypasses backend/DeviceManager startup.
    // Admit physical facts explicitly before any production planner or capture.
    llaminar2::initializeCUDAHardwareMetadata();
    int count = 0;
    check(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);
    const BK256Candidate candidate;
    // First launch on each device must work without another API priming it.
    // A single-GPU host still proves the same launch contract; multi-GPU hosts
    // additionally expose the old process-global "already configured" flag.
    for (int device = 0; device < count; ++device) {
        SCOPED_TRACE(::testing::Message() << "device=" << device);
        verifyBK256Context(device, 129);
        verifyBK256Context(device, 32);
    }
    // Fresh instance-owned contexts, reverse device order and the exact failed
    // production bucket exercise stable attributes without changing weights.
    for (int device = count - 1; device >= 0; --device)
        verifyBK256Context(device, 4096);
}

/** @brief Concurrent participants cannot race a shared capability/opt-in cache. */
TEST(CUDANativeQuantisedPrefillStaging, BK256ConcurrentCapturedParticipants)
{
    // This standalone native fixture bypasses backend/DeviceManager startup.
    // Admit physical facts explicitly before any production planner or capture.
    llaminar2::initializeCUDAHardwareMetadata();
    int count = 0;
    check(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);
    const BK256Candidate candidate;
    // Two streams per device exercise concurrent same-context preparation as
    // well as cross-device preparation. No diagnostic policy mutates in flight.
    const int participants = 2 * count;
    std::barrier start(participants);
    std::vector<std::exception_ptr> failures(participants);
    std::vector<std::jthread> workers;
    for (int participant = 0; participant < participants; ++participant)
        workers.emplace_back([&, participant] {
            start.arrive_and_wait();
            try {
                verifyBK256Context(participant % count, 129);
                verifyBK256Context(participant % count, 32);
            } catch (...) {
                failures[participant] = std::current_exception();
            }
        });
    for (auto& worker : workers) worker.join();
    for (auto failure : failures)
        if (failure) std::rethrow_exception(failure);
}

/** @brief Prove every admitted nibble-payload candidate in retained graphs. */
TEST(CUDANativeQuantisedPrefillStaging, CapturedCandidatesMatchRegisterDecode)
{
    // This standalone native fixture bypasses backend/DeviceManager startup.
    // Admit physical facts explicitly before any production planner or capture.
    llaminar2::initializeCUDAHardwareMetadata();
    int count=0;
    ASSERT_EQ(cudaGetDeviceCount(&count),cudaSuccess);
    ASSERT_GT(count,0);
    ASSERT_EQ(cudaSetDevice(0),cudaSuccess);
    verifyCodebook<0>();
    verifyCodebook<4>();
    verifyCodebook<5>();
    verifyCodebook<6>();
    verifyCodebook<7>();
    verifyCodebook<llaminar2::kNativeQuantisedMXFP4Codebook>();
}

/** @brief Every staged tile preserves full output/partials over retained replay. */
TEST(CUDANativeQuantisedPrefillStaging, AllStagedTilesMatchRegisterDecode)
{
    // This standalone native fixture bypasses backend/DeviceManager startup.
    // Admit physical facts explicitly before any production planner or capture.
    llaminar2::initializeCUDAHardwareMetadata();
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto verify = []<int CB>() {
        for (int tile : {0, 2, 3, 4, 5})
            for (int m : {1, 129, 513})
            {
                SCOPED_TRACE(::testing::Message() << "codebook=" << CB
                    << " tile=" << tile << " rows=" << m);
                run<CB>(m, 129, 1056, 3, Epilogue::AffineBias, tile);
                run<CB, true>(m, 129, 1056, 3, Epilogue::Identity, tile);
            }
    };
    verify.template operator()<0>();
    verify.template operator()<4>();
    verify.template operator()<5>();
    verify.template operator()<6>();
    verify.template operator()<7>();
    verify.template operator()<llaminar2::kNativeQuantisedMXFP4Codebook>();
}

/** @brief Every diagnostic identity must inspect the kernel it would launch. */
TEST(CUDANativeQuantisedPrefillStaging, ResourceQueriesNameExactStagingSymbols)
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::set<const void *> symbols;
    verifyCodebookResources<0>(symbols);
    verifyCodebookResources<4>(symbols);
    verifyCodebookResources<5>(symbols);
    verifyCodebookResources<6>(symbols);
    verifyCodebookResources<7>(symbols);
    verifyCodebookResources<llaminar2::kNativeQuantisedMXFP4Codebook>(symbols);
    // The Q5_1 direct tile-2 family excludes AsyncWeight/AsyncAll. Every other
    // codebook (six, including MXFP4), arithmetic family and staging schedule
    // has its own symbol.
    EXPECT_EQ(symbols.size(), 48u - 2u);
    using llaminar2::cuda::prefill::PrefillStagingSchedule;
    CUDADensePrefillKernelResources primary{}, auxiliary{};
    // BK256 has no staged-nibble specialization, and tile 1 lacks a copy
    // owner for each half-block. Neither may masquerade as RegisterDecode.
    EXPECT_FALSE(cudaNativeQuantisedPrefill_queryCandidateResources(
        0, -2, 0, 0, 0, &primary, &auxiliary, PrefillStagingSchedule::AsyncPayload));
    EXPECT_FALSE(cudaNativeQuantisedPrefill_queryCandidateResources(
        4, 1, 0, 0, 0, &primary, &auxiliary, PrefillStagingSchedule::AsyncPayload));
    EXPECT_FALSE(cudaNativeQuantisedPrefill_queryCandidateResources(
        11, 2, 0, 0, 0, &primary, &auxiliary, PrefillStagingSchedule::AsyncPayload));
    EXPECT_FALSE(cudaNativeQuantisedPrefill_queryCandidateResources(
        4, 2, 0, 0, 0, &primary, &auxiliary, static_cast<PrefillStagingSchedule>(255)));
}

/** @brief A diagnostic worker cannot change another thread's launch policy. */
TEST(CUDANativeQuantisedPrefillStaging, StagingControlRejectsInvalidAndIsThreadLocal)
{
    using llaminar2::cuda::prefill::PrefillStagingSchedule;
    const auto original = cudaNativeQuantisedPrefill_getStagingSchedule();
    std::array<bool, 4> outcomes{};
    std::array<std::jthread, 4> workers;
    for (int mode = 0; mode < 4; ++mode)
        workers[mode] = std::jthread([&, mode] {
            const auto chosen = static_cast<PrefillStagingSchedule>(mode);
            outcomes[mode] =
                cudaNativeQuantisedPrefill_getStagingSchedule() == PrefillStagingSchedule::RegisterDecode &&
                cudaNativeQuantisedPrefill_setStagingSchedule(chosen) &&
                !cudaNativeQuantisedPrefill_setStagingSchedule(static_cast<PrefillStagingSchedule>(255)) &&
                cudaNativeQuantisedPrefill_getStagingSchedule() == chosen;
        });
    for (auto &worker : workers) worker.join();
    for (bool outcome : outcomes) EXPECT_TRUE(outcome);
    EXPECT_EQ(cudaNativeQuantisedPrefill_getStagingSchedule(), original);
}

/**
 * @test Track 37 Bug #1: Q2_0 (CB=26) dense prefill must ignore Q4_0-exclusive BK256
 *       overlay records (e.g. M=512, N=12288, K=5120) instead of failing with Invalid,
 *       and produce exact analytic results inside a captured CUDA graph.
 */
TEST(CUDANativeQuantisedPrefillStaging, Q2_0DensePrefillSkipsQ4_0BK256OverlayAndComputesExactResult)
{
    llaminar2::initializeCUDAHardwareMetadata();
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    constexpr uint8_t kQ2_0 = llaminar2::kNativeQuantisedQ2_0Codebook;
    const uint8_t kQ4_0 = llaminar2::nativeQuantisedPolicyCodebook(kQ2_0);
    constexpr int N = 12288, K = 5120;

    // Host policy sweep across all production M buckets at N=12288, K=5120:
    // Q2_0 (8B payload) must never return Invalid and must never inherit
    // Q4_0-only BK256 or 16B/20B-only async staging schedules.
    constexpr int kTestMs[] = {
        64, 128, 256, 384, 448, 512, 544, 576, 600, 608, 640, 672,
        704, 736, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096};
    for (int testM : kTestMs)
    {
        llaminar2::cuda::generated::CUDADensePrefillOverlayConfig q4Cfg{}, q2Cfg{};
        const auto q4Status = llaminar2::cuda::prefill_host::selectDensePrefillOverlay(kQ4_0, testM, N, K, q4Cfg);
        const auto q2Status = llaminar2::cuda::prefill_host::selectDensePrefillOverlay(kQ2_0, testM, N, K, q2Cfg);
        EXPECT_NE(q2Status, llaminar2::cuda::prefill_host::DensePrefillOverlayStatus::Invalid)
            << "M=" << testM;
        if (q2Status == llaminar2::cuda::prefill_host::DensePrefillOverlayStatus::Selected)
        {
            EXPECT_FALSE(q2Cfg.bk256) << "M=" << testM;
            EXPECT_EQ(q2Cfg.staging, llaminar2::cuda::prefill::PrefillStagingSchedule::RegisterDecode)
                << "M=" << testM;
        }
        if (q4Status == llaminar2::cuda::prefill_host::DensePrefillOverlayStatus::Selected &&
            (q4Cfg.bk256 || q4Cfg.staging != llaminar2::cuda::prefill::PrefillStagingSchedule::RegisterDecode))
        {
            EXPECT_EQ(q2Status, llaminar2::cuda::prefill_host::DensePrefillOverlayStatus::NotSelected)
                << "M=" << testM;
        }
    }

    // End-to-end captured GPU launches on BOTH Q4_0-incompatible witness buckets:
    //   - M=512 (Q4_0 AsyncAllOperands cell)
    //   - M=544 (Q4_0 BK256 cell)
    // Q2_0 packs 32 weights per 8 payload bytes (q - 1 in {-1, 0, +1, +2}); byte 0xAA has every
    // 2-bit code q=2 -> decoded weight = +1. With FP16 scale 1.0, INT8 act 1, and act_scale 1.0,
    // every element of C[M, N] is exactly K = 5120.0f.
    constexpr int kMaxM = 544;
    const std::size_t blocks = std::size_t(N) * std::size_t(K / 32);
    const std::size_t max_elements = std::size_t(kMaxM) * std::size_t(K);
    const std::size_t max_outputs = std::size_t(kMaxM) * std::size_t(N);
    Buffer<uint8_t> payload(blocks * 8u);
    Buffer<uint16_t> scales(blocks);
    Buffer<int8_t> activation(max_elements);
    Buffer<float> activation_scales(max_elements / 32u);
    Buffer<float> output(max_outputs + 8u);
    std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)>
        context(cudaPrefillContext_create(0), cudaPrefillContext_destroy);
    ASSERT_NE(context, nullptr);

    Session session;
    check(cudaMemsetAsync(payload.data, 0xAA, payload.count, session.stream));
    const std::vector<uint16_t> host_scales(scales.count, 0x3c00u);
    scales.upload(host_scales, session.stream);
    check(cudaMemsetAsync(activation.data, 1, activation.count, session.stream));
    const std::vector<float> host_act_scales(activation_scales.count, 1.0f);
    activation_scales.upload(host_act_scales, session.stream);
    check(cudaStreamSynchronize(session.stream));

    constexpr int kWitnessMs[2] = {512, 544};
    for (int wi = 0; wi < 2; ++wi)
    {
        const int M = kWitnessMs[wi];
        const std::size_t outputs = std::size_t(M) * std::size_t(N);
        check(cudaStreamBeginCapture(session.stream, cudaStreamCaptureModeThreadLocal));
        const bool launched = cudaNativeQuantisedPrefill_fp32_withPolicy(
            activation.data, payload.data,
            ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes{scales.data, nullptr, nullptr, 0},
            output.data, activation_scales.data, nullptr, M, N, K,
            1.0f, 0.0f, nullptr, nullptr, kQ2_0, kQ4_0,
            0, session.stream, context.get());
        const auto ended = cudaStreamEndCapture(session.stream, &session.graphs[wi]);
        ASSERT_TRUE(launched) << "M=" << M;
        check(ended);
        check(cudaGraphInstantiate(&session.execs[wi], session.graphs[wi], nullptr, nullptr, 0));

        check(cudaMemsetAsync(output.data, 0x7e, output.count * sizeof(float), session.stream));
        check(cudaGraphLaunch(session.execs[wi], session.stream));
        std::vector<float> host_out(outputs);
        check(cudaMemcpyAsync(host_out.data(), output.data, outputs * sizeof(float), cudaMemcpyDeviceToHost, session.stream));
        check(cudaStreamSynchronize(session.stream));
        for (std::size_t i = 0; i < outputs; i += 997u)
            ASSERT_FLOAT_EQ(host_out[i], float(K)) << "M=" << M << " idx=" << i;
        ASSERT_FLOAT_EQ(host_out[0], float(K)) << "M=" << M;
        ASSERT_FLOAT_EQ(host_out[outputs - 1u], float(K)) << "M=" << M;
    }
}

/**
 * @test Track 37 Bug #2: Captured and eager grouped verifier dispatch must be monotonic
 *       across M=15 -> M=16 (never flipping back from TensorCoreMma16 to Dp4aRows at M=16).
 */
TEST(CUDANativeQuantisedPrefillStaging, GroupedVerifierDispatchMonotonicM15ToM16)
{
    using namespace llaminar2::cuda::native_quantised_dispatch;
    struct Shape { uint8_t cb; bool captured; int n; int k; };
    const Shape witnesses[] = {
        {19, true,  3584, 18944},
        {19, true,  4096, 12288},
        {19, true,  5120,  5120},
        {19, true,  5120, 13824},
        {19, true, 10240,  5120},
        {19, true, 12288,  4096},
        {19, true, 13824,  5120},
        {19, true, 27648,  5120},
        {19, false, 3072,  8192},
        {19, false, 5120,  5120},
        {0,  false, 1024,  3072},
        {6,  false, 1024,  5120},
        {9,  false, 2560,  2048},
        {11, false, 1024,  5120},
        {12, true,    48,  5120},
        {14, true,    32,  4096},
        {15, false, 1024,  3072},
        {17, false, 1024,  3072},
    };
    for (const auto &w : witnesses)
    {
        GeneratedGroupedTuning t15{}, t16{};
        ASSERT_TRUE(selectGeneratedGroupedTuningByCodebook(w.cb, w.captured, 15, w.n, w.k, t15))
            << "cb=" << int(w.cb) << " cap=" << w.captured << " " << w.n << "x" << w.k;
        ASSERT_TRUE(selectGeneratedGroupedTuningByCodebook(w.cb, w.captured, 16, w.n, w.k, t16))
            << "cb=" << int(w.cb) << " cap=" << w.captured << " " << w.n << "x" << w.k;
        if (t15.kernel == GeneratedGroupedKernel::TensorCoreMma16)
        {
            EXPECT_EQ(t16.kernel, GeneratedGroupedKernel::TensorCoreMma16)
                << "Non-monotonic M15->M16 flip on cb=" << int(w.cb) << " cap=" << w.captured
                << " " << w.n << "x" << w.k;
            EXPECT_EQ(t16.grouped_rows, 16);
        }
    }
}
