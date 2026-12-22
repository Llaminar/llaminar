/**
 * @file ROCmFullNativeHCFFNPrefixBody.hip.inc
 * @brief Production-owned HC write/norm/down/TwoTerm/up/mix resident phase.
 *
 * All pointers, live rows and arithmetic partitions come from the existing HC
 * declaration. Idle norm CTAs prefetch immutable native Q8 packets; complete
 * output-column owners retain ascending K32 and P accumulators. Three original
 * instance-owned grid publications retire normalized operands, raw down, and
 * mixed respectively. Bounded continuations cover larger admitted geometry;
 * no module state, auxiliary global allocation or host count mirror exists.
 */
#pragma once
#include "ROCmFullNativeHCFFNPrefix.h"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/GPUHCShortKBlockBody.cuh"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/rocm/common/ROCmWorkgroupJoin.h"
#include "kernels/rocm/common/ROCmWaveAddress.h"
#include "kernels/rocm/moe/ROCmMoEWaveReduction.h"
#include "ROCmSmallNFP32ProjectionBody.hip.inc"
#include <type_traits>
namespace llaminar2::rocm::full_hc_native {
#if defined(__HIP_DEVICE_COMPILE__)
template<class T> using PrefixLdsPtr = T __attribute__((opencl_local))*;
template<class T> using PrefixGlobalPtr = T __attribute__((address_space(1)))*;
#else
template<class T> using PrefixLdsPtr = T*;
template<class T> using PrefixGlobalPtr = T*;
#endif
using PrefixRawFloat4 = float __attribute__((ext_vector_type(4)));
using PrefixRawInt4 = int __attribute__((ext_vector_type(4)));
template<class T, class U>
__device__ __forceinline__ PrefixLdsPtr<T> prefixAsLds(U* ptr) {
 return (PrefixLdsPtr<T>)((PrefixLdsPtr<unsigned char>)ptr);
}
template<class T>
__device__ __forceinline__ PrefixGlobalPtr<T> prefixAsGlobal(T* ptr) {
 return reinterpret_cast<PrefixGlobalPtr<T>>(reinterpret_cast<std::uintptr_t>(ptr));
}
template<class T>
__device__ __forceinline__ T prefixWaveUniform(T value) {
 if constexpr (std::is_pointer_v<T>)
  return reinterpret_cast<T>(waveUniformAddress(reinterpret_cast<std::uintptr_t>(value)));
 else if constexpr (std::is_same_v<T, float>)
  return __builtin_bit_cast(float, static_cast<unsigned>(__builtin_amdgcn_readfirstlane(__builtin_bit_cast(unsigned, value))));
 else
  return static_cast<T>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(value)));
}
__device__ __forceinline__ unsigned prefixLane64() {
#if defined(__HIP_DEVICE_COMPILE__)
 unsigned lane;
 asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t"
              "v_mbcnt_hi_u32_b32 %0, -1, %0" : "=&v"(lane));
 return lane;
#else
 return static_cast<unsigned>(threadIdx.x) & 63u;
#endif
}
__device__ __forceinline__ float4 prefixLdsLoadFloat4(PrefixLdsPtr<const PrefixRawFloat4> ptr, unsigned idx) {
 const PrefixRawFloat4 v = ptr[idx];
 return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void prefixLdsStoreFloat4(PrefixLdsPtr<PrefixRawFloat4> ptr, unsigned idx, float4 v) {
 PrefixRawFloat4 raw;
 raw[0] = v.x; raw[1] = v.y; raw[2] = v.z; raw[3] = v.w;
 ptr[idx] = raw;
}
__device__ __forceinline__ int4 prefixLdsLoadInt4(PrefixLdsPtr<const PrefixRawInt4> ptr, unsigned idx) {
 const PrefixRawInt4 v = ptr[idx];
 return make_int4(v[0], v[1], v[2], v[3]);
}
struct PrefixFastDiv16 {
 unsigned d, m;
 __device__ __forceinline__ static PrefixFastDiv16 make(unsigned divisor) {
  return {divisor, (divisor <= 1u) ? 65536u : ((65536u + divisor - 1u) / divisor)};
 }
 __device__ __forceinline__ unsigned div(unsigned n) const {
  return (d <= 1u) ? n : ((n * m) >> 16);
 }
 __device__ __forceinline__ void divmod(unsigned n, unsigned& q, unsigned& r) const {
  q = div(n);
  r = n - q * d;
 }
};
struct PrefixFastDiv32 {
 unsigned d, magic;
 __device__ __forceinline__ static PrefixFastDiv32 make(unsigned divisor) {
  return {divisor, (divisor <= 1u) ? 0xFFFFFFFFu : (0xFFFFFFFFu / divisor)};
 }
 __device__ __forceinline__ void divmod(unsigned n, unsigned& q, unsigned& r) const {
  if (d <= 1u) { q = n; r = 0u; return; }
  q = __umulhi(n, magic);
  r = n - q * d;
  if (r >= d) { ++q; r -= d; }
 }
};
/** @brief Borrow immutable prepared bytes through their admitted global address space.
 * @tparam T Exact existing packet operand, without numeric conversion.
 * @param pointer Real prepared payload/metadata bytes. @return Identical loaded bytes.
 * @pre Only globally owned immutable weights may enter this reader.
 * @details The explicit AS1 load keeps weight completion independent of LDS
 * counters, as in the qualified issue path. It does not signal readiness early.
 */
template<class T>
__device__ __forceinline__ T weightRead(const void* pointer) {
 const auto* source=reinterpret_cast<const unsigned char __attribute__((address_space(1)))*>(
  reinterpret_cast<std::uintptr_t>(pointer));
 T value;__builtin_memcpy(&value,source,sizeof(T));return value;
}
/** @brief Streaming non-temporal global weight read (slc on GFX9/GFX11) to avoid evicting L2-hot activations. */
template<class T>
__device__ __forceinline__ T ntWeightRead(const void* pointer) {
#if defined(__HIP_DEVICE_COMPILE__)
 if constexpr (std::is_same_v<T, int4>) {
  const auto* source=reinterpret_cast<const PrefixRawInt4 __attribute__((address_space(1)))*>(
   reinterpret_cast<std::uintptr_t>(pointer));
  const PrefixRawInt4 v=__builtin_nontemporal_load(source);
  return make_int4(v[0],v[1],v[2],v[3]);
 } else {
  const auto* source=reinterpret_cast<const T __attribute__((address_space(1)))*>(
   reinterpret_cast<std::uintptr_t>(pointer));
  return __builtin_nontemporal_load(source);
 }
#else
 return weightRead<T>(pointer);
#endif
}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
/**
 * @brief Wave-uniform raw buffer descriptor for GFX9 `slc`-only (L1-cached, L2-bypass) reads.
 *
 * Unlike `__builtin_nontemporal_load` (`glc + slc`), `aux = 2` (`slc` without `glc`) keeps the
 * CU L1 vector cache active so straddling codebooks (20B Q5_K, 24B Q6_K, 12B IQ3_XXS) coalesce
 * across 64B cache lines at full HBM2 bandwidth while bypassing L2 to preserve L2-hot state.
 */
struct SlcBufferView {
 __amdgpu_buffer_rsrc_t rsrc;
};
using SlcRawUint4 = std::uint32_t __attribute__((ext_vector_type(4)));
using SlcRawUint3 = std::uint32_t __attribute__((ext_vector_type(3)));
using SlcRawUint2 = std::uint32_t __attribute__((ext_vector_type(2)));
__device__ __forceinline__ SlcBufferView makeSlcBufferView(const void* base) noexcept {
 const auto bits = reinterpret_cast<std::uintptr_t>(base);
 const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
 const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
 void* uniform_base = reinterpret_cast<void*>((std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
 return {__builtin_amdgcn_make_buffer_rsrc(uniform_base, 0, 0x7FFFFFFFu, 0x00020000u)};
}
__device__ __forceinline__ int4 slcBufLoadInt4(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 const SlcRawUint4 r = __builtin_amdgcn_raw_buffer_load_b128(
  v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
 return make_int4(static_cast<int>(r[0]), static_cast<int>(r[1]),
                  static_cast<int>(r[2]), static_cast<int>(r[3]));
}
__device__ __forceinline__ int4 ntBufLoadInt4(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 const SlcRawUint4 r = __builtin_amdgcn_raw_buffer_load_b128(
  v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 3);
 return make_int4(static_cast<int>(r[0]), static_cast<int>(r[1]),
                  static_cast<int>(r[2]), static_cast<int>(r[3]));
}
__device__ __forceinline__ uint3 slcBufLoadUint3(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 const SlcRawUint3 r = __builtin_amdgcn_raw_buffer_load_b96(
  v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
 return make_uint3(r[0], r[1], r[2]);
}
__device__ __forceinline__ std::uint64_t slcBufLoadU64(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 const SlcRawUint2 r = __builtin_amdgcn_raw_buffer_load_b64(
  v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
 return std::uint64_t(r[0]) | (std::uint64_t(r[1]) << 32);
}
__device__ __forceinline__ std::uint32_t slcBufLoadU32(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return __builtin_amdgcn_raw_buffer_load_b32(
  v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
}
__device__ __forceinline__ std::uint16_t slcBufLoadU16(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return __builtin_amdgcn_raw_buffer_load_b16(
  v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
}
#else
struct SlcBufferView {
 const std::uint8_t* base;
};
__device__ __forceinline__ SlcBufferView makeSlcBufferView(const void* base) noexcept {
 return {static_cast<const std::uint8_t*>(base)};
}
__device__ __forceinline__ int4 slcBufLoadInt4(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return ntWeightRead<int4>(v.base + std::size_t(voff) + std::size_t(soff));
}
__device__ __forceinline__ int4 ntBufLoadInt4(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return ntWeightRead<int4>(v.base + std::size_t(voff) + std::size_t(soff));
}
__device__ __forceinline__ uint3 slcBufLoadUint3(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 const std::uint8_t* p = v.base + std::size_t(voff) + std::size_t(soff);
 return make_uint3(ntWeightRead<std::uint32_t>(p),
                   ntWeightRead<std::uint32_t>(p + 4u),
                   ntWeightRead<std::uint32_t>(p + 8u));
}
__device__ __forceinline__ std::uint64_t slcBufLoadU64(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return ntWeightRead<std::uint64_t>(v.base + std::size_t(voff) + std::size_t(soff));
}
__device__ __forceinline__ std::uint32_t slcBufLoadU32(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return weightRead<std::uint32_t>(v.base + std::size_t(voff) + std::size_t(soff));
}
__device__ __forceinline__ std::uint16_t slcBufLoadU16(
 SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept {
 return weightRead<std::uint16_t>(v.base + std::size_t(voff) + std::size_t(soff));
}
#endif
/** @brief Qualified global-address weight acquisition for the sole canonical up body. */
struct GlobalWeightReader {
 /** @brief Load the existing operand without changing its numeric interpretation.
  * @tparam T Actual payload/half type. @param pointer Prepared global bytes.
  * @return Original operand, acquired through AS1 as in the qualified winner.
  */
 template<class T> __device__ __forceinline__ T read(const void* pointer) const {return weightRead<T>(pointer);}
};
/** @brief Immutable compiler-visible Q8 packet; raw scale bits remain unconsumed. */
struct Packet {int4 low,high;unsigned scale_bits;};
/** @brief Read only the actual prepared packet.
 * @param weights Original native19 matrix. @param column Real output column.
 * @param block Real K32 block. @return Eight payload words and original half bits.
 */
__device__ __forceinline__ Packet loadPacket(const DeviceNativeQuantisedMatrixDesc& weights,
 unsigned column,unsigned block) {
 const auto linear=std::size_t(block)*unsigned(weights.n)+column;
 if(__builtin_expect(prefixWaveUniform(weights.codebook_id==4u),0)) {
  return {weightRead<int4>(weights.payload+linear*16u),int4{},
   unsigned(weightRead<unsigned short>(static_cast<const unsigned short*>(weights.scales)+linear))|0x80000000u};
 }
 const auto* p=weights.payload+linear*32;
 return {weightRead<int4>(p),weightRead<int4>(p+16),
  unsigned(weightRead<unsigned short>(static_cast<const unsigned short*>(weights.scales)+linear))};
}
/** @brief Consume one original signed dot8 and its sole original rounded commit.
 * @param packet Completed original packet. @param input Original32-code block.
 * @param scale Original stored activation scale. @return Original K32 contribution.
 */
__device__ __forceinline__ float consumePacket(const Packet& packet,const signed char* input,float scale) {
 int dot=0;
 if(__builtin_expect((packet.scale_bits&0x80000000u)!=0u,0)) {
#pragma unroll 1
  for(unsigned hp=0u;hp<2u;++hp) {
   const int4 xv=weightRead<int4>(input+hp*16u);
   dot=rocm_integer_contract::signedDot4(xv.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.x),hp),dot);
   dot=rocm_integer_contract::signedDot4(xv.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.y),hp),dot);
   dot=rocm_integer_contract::signedDot4(xv.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.z),hp),dot);
   dot=rocm_integer_contract::signedDot4(xv.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.w),hp),dot);
  }
 } else {
  const int4 x0=weightRead<int4>(input);
  const int4 x1=weightRead<int4>(input+16u);
  dot=rocm_integer_contract::signedDot4(x0.x,packet.low.x,dot);
  dot=rocm_integer_contract::signedDot4(x0.y,packet.low.y,dot);
  dot=rocm_integer_contract::signedDot4(x0.z,packet.low.z,dot);
  dot=rocm_integer_contract::signedDot4(x0.w,packet.low.w,dot);
  dot=rocm_integer_contract::signedDot4(x1.x,packet.high.x,dot);
  dot=rocm_integer_contract::signedDot4(x1.y,packet.high.y,dot);
  dot=rocm_integer_contract::signedDot4(x1.z,packet.high.z,dot);
  dot=rocm_integer_contract::signedDot4(x1.w,packet.high.w,dot);
 }
 const float ws=__half2float(__ushort_as_half(static_cast<unsigned short>(packet.scale_bits&0xFFFFu)));
 return device_native_quantised_contract::singleScaleBlock(dot,ws,scale);
}
/** @brief Bind the two original native MUL operand priorities, without extra FP work. */
struct OriginalNormalizedProducts {
 /** @brief Original inner multiply. @param inverse RMS inverse. @param post POST word. @return RN(inverse*POST). */
 __device__ __forceinline__ float inversePost(float inverse,float post) const {
  float value;asm volatile("v_mul_f32 %0, %1, %2":"=v"(value):"v"(inverse),"v"(post));return value;
 }
 /** @brief Original outer multiply. @param value Inner result. @param gain Original gain. @return RN(value*gain). */
 __device__ __forceinline__ float appendGain(float value,float gain) const {
  float result;asm volatile("v_mul_f32 %0, %1, %2":"=v"(result):"v"(value),"v"(gain));return result;
 }
};
/**
 * @brief Publish four original adjacent values through the exact lane0 K32 root.
 * @param value Rounded normalized quad. @param output Original code block.
 * @param scale_output Original scale. @param lane Complete width8 cohort lane.
 * @details Physical4/2/1 transfers virtualize original16/8/4 edges per component;
 * component0/2,1/3 then even/odd retain the original2/1 root operand orientation.
 * The unchanged native reciprocal feeds four original quantizeQ8 leaves.
 */
__device__ __forceinline__ void normQ8Four(float4 value,signed char* output,float* scale_output,unsigned lane) {
 float a=fabsf(value.x),b=fabsf(value.y),c=fabsf(value.z),d=fabsf(value.w);
#pragma unroll
 for(int offset=4;offset>0;offset>>=1) {
  a=fmaxf(a,__shfl_down(a,offset,8));b=fmaxf(b,__shfl_down(b,offset,8));
  c=fmaxf(c,__shfl_down(c,offset,8));d=fmaxf(d,__shfl_down(d,offset,8));
 }
 const float even=fmaxf(a,c),odd=fmaxf(b,d),root=fmaxf(even,odd);
 const float maximum=__shfl(root,0,8);
 const float scale=device_q8_activation_contract::publishPositiveFiniteHalfScale(
  device_q8_activation_contract::boundedScale(maximum));
 const float inverse=1.0f/scale;
 if(lane==0)*scale_output=scale;
 const unsigned q0=unsigned(decode_equivalent::quantizeQ8(value.x,inverse))&255u;
 const unsigned q1=unsigned(decode_equivalent::quantizeQ8(value.y,inverse))&255u;
 const unsigned q2=unsigned(decode_equivalent::quantizeQ8(value.z,inverse))&255u;
 const unsigned q3=unsigned(decode_equivalent::quantizeQ8(value.w,inverse))&255u;
 const unsigned packed=q0|(q1<<8)|(q2<<16)|(q3<<24);
 __builtin_memcpy(output+4*lane,&packed,sizeof(packed));
}
/** @brief Stable original POST view with a bounded phase-local cache. */
struct StagedBranchInput {
 const float *cached,*published;unsigned cached_channels;
 /** @brief Consume an already-published original POST channel.
  * @param channel Real channel. @return Original rounded POST bits.
  */
 __device__ __forceinline__ float retained(unsigned channel) const {
  return channel<cached_channels?cached[channel]:published[channel];
 }
 /** @brief Supply the same original value to the unchanged square/FMA body.
  * @param channel Real channel. @return Original rounded POST bits.
  */
 __device__ __forceinline__ float publish(unsigned channel) const {return retained(channel);}
};
/** @brief Wider normalized publication, sharing the sole original norm body. */
struct RegisterNormQ8Output {
 const float *gain_cache,*gain_public;unsigned cached_channels;
 signed char* codes;float* scales;
 /** @brief Consume completed total explicitly while preserving squareSum's member contract.
  * @tparam Input Original immutable POST source. @tparam Output Original normalized pointer.
  * @param input Stable staged/public POST. @param branch_gain Original gain pointer (bound above).
  * @param output Original public normalized row. @param hidden Original H.
  * @param epsilon Original RMS epsilon. @param base Original branch-major offset.
  * @param logical_sum Original member return (unused). @param completed_total Published lane0 total.
  * @param lane Physical output lane. @param member Original square membership (unused).
  */
 template<class Input,class Output>
 __device__ __forceinline__ void publish(const Input& input,const float* branch_gain,Output output,
  int hidden,float epsilon,std::uint64_t base,float logical_sum,const float* completed_total,
  unsigned lane,bool member) const {
  (void)branch_gain;(void)logical_sum;(void)member;
  using namespace qwen4exp::branch_norm_native;
  for(unsigned quad=lane;quad<unsigned(hidden/4);quad+=1024) {
   const unsigned first=4*quad;
   const float inverse=normalizationInverse(completed_total[0],hidden,epsilon);
   float4 value;
   value.x=normalizedElement(input.retained(first),inverse,
    first<cached_channels?gain_cache[first]:gain_public[first],OriginalNormalizedProducts{});
   value.y=normalizedElement(input.retained(first+1),inverse,
    first+1<cached_channels?gain_cache[first+1]:gain_public[first+1],OriginalNormalizedProducts{});
   value.z=normalizedElement(input.retained(first+2),inverse,
    first+2<cached_channels?gain_cache[first+2]:gain_public[first+2],OriginalNormalizedProducts{});
   value.w=normalizedElement(input.retained(first+3),inverse,
    first+3<cached_channels?gain_cache[first+3]:gain_public[first+3],OriginalNormalizedProducts{});
   output[base+first]=value.x;output[base+first+1]=value.y;
   output[base+first+2]=value.z;output[base+first+3]=value.w;
   normQ8Four(value,codes+(quad/8)*32,scales+quad/8,quad%8);
  }
 }
};
/** @brief One bounded complete-column down panel, sharing issue/consume coordinates. */
struct DownPanel {
 unsigned columns,parts,window,per,blocks;
};
/** @brief Derive actual bounded panel dimensions.
 * @param a Original arithmetic policy. @param owned Complete owner interval.
 * @param words Actual dynamic float capacity. @return Positive panel for a live owner.
 */
__device__ __forceinline__ DownPanel downPanel(const PersistentHCReadArgs& a,unsigned owned,unsigned words) {
 const unsigned blocks=unsigned(a.down_weights.k)/32,per=(blocks+unsigned(a.partitions)-1)/unsigned(a.partitions);
 const unsigned parts=unsigned(fullHCMin(unsigned(a.partitions),32));
 const unsigned window=unsigned(fullHCMin(per,32));
 const unsigned columns=unsigned(fullHCMin(owned,fullHCMin(1024/parts,words/(parts*(window+1)))));
 return {columns,parts,window,per,blocks};
}
/** @brief Issue the original first-window packet only for a valid real leaf.
 * @param a Original down matrix. @param owner Unique complete output interval.
 * @param panel Actual panel geometry. @param item Strided physical item.
 * @return Actual original packet, or an initialized unused value.
 */
__device__ __forceinline__ Packet firstPacket(const PersistentHCReadArgs& a,
 FullHCDownOwnership owner,DownPanel panel,unsigned item) {
 if(owner.columns&&item<panel.parts*panel.window*panel.columns) {
  const unsigned leaf=item/panel.columns,part=leaf/panel.window,offset=leaf%panel.window;
  const unsigned block=part*panel.per+offset;
  if(block<panel.blocks)return loadPacket(a.down_weights,owner.first+item%panel.columns,block);
 }
 return {};
}
/**
 * @brief Append a bounded load-ahead batch without changing any FP addition edge.
 * @param sum Original accumulator. @param values Published leaf plane.
 * @param stride Original columns. @param column Original local column.
 * @param count Exact live leaf count. @return Increasing-index RN fold.
 */
__device__ __forceinline__ float orderedAppend(float sum,const float* values,unsigned stride,
 unsigned column,unsigned count) {
 unsigned i=0;
 for(;i+8<=count;i+=8) {
  float a=values[(i+0)*stride+column],b=values[(i+1)*stride+column];
  float c=values[(i+2)*stride+column],d=values[(i+3)*stride+column];
  float e=values[(i+4)*stride+column],f=values[(i+5)*stride+column];
  float g=values[(i+6)*stride+column],h=values[(i+7)*stride+column];
  asm volatile("":"+v"(a),"+v"(b),"+v"(c),"+v"(d),"+v"(e),"+v"(f),"+v"(g),"+v"(h));
  sum=device_fp32_contract::add(sum,a);sum=device_fp32_contract::add(sum,b);
  sum=device_fp32_contract::add(sum,c);sum=device_fp32_contract::add(sum,d);
  sum=device_fp32_contract::add(sum,e);sum=device_fp32_contract::add(sum,f);
  sum=device_fp32_contract::add(sum,g);sum=device_fp32_contract::add(sum,h);
 }
 if(i+4<=count) {
  float a=values[(i+0)*stride+column],b=values[(i+1)*stride+column];
  float c=values[(i+2)*stride+column],d=values[(i+3)*stride+column];
  asm volatile("":"+v"(a),"+v"(b),"+v"(c),"+v"(d));
  sum=device_fp32_contract::add(sum,a);sum=device_fp32_contract::add(sum,b);
  sum=device_fp32_contract::add(sum,c);sum=device_fp32_contract::add(sum,d);i+=4;
 }
 for(;i<count;++i)sum=device_fp32_contract::add(sum,values[i*stride+column]);
 return sum;
}
__device__ __forceinline__ float prefixOrderedAppendLds(
 float sum, PrefixLdsPtr<const float> values, unsigned stride, unsigned column, unsigned count);
/** @brief Consume one original signed dot8 using AS3 LDS-staged activation codes and scale. */
__device__ __forceinline__ float consumePacketLds(
 const Packet& packet,PrefixLdsPtr<const PrefixRawInt4> codes4_lds,unsigned block,float scale) {
 int dot=0;
 if(__builtin_expect((packet.scale_bits&0x80000000u)!=0u,0)) {
#pragma unroll 1
  for(unsigned hp=0u;hp<2u;++hp) {
   const int4 xv=prefixLdsLoadInt4(codes4_lds,block*2u+hp);
   dot=rocm_integer_contract::signedDot4(xv.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.x),hp),dot);
   dot=rocm_integer_contract::signedDot4(xv.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.y),hp),dot);
   dot=rocm_integer_contract::signedDot4(xv.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.z),hp),dot);
   dot=rocm_integer_contract::signedDot4(xv.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(packet.low.w),hp),dot);
  }
 } else {
  const int4 x0=prefixLdsLoadInt4(codes4_lds,block*2u);
  const int4 x1=prefixLdsLoadInt4(codes4_lds,block*2u+1u);
  dot=rocm_integer_contract::signedDot4(x0.x,packet.low.x,dot);
  dot=rocm_integer_contract::signedDot4(x0.y,packet.low.y,dot);
  dot=rocm_integer_contract::signedDot4(x0.z,packet.low.z,dot);
  dot=rocm_integer_contract::signedDot4(x0.w,packet.low.w,dot);
  dot=rocm_integer_contract::signedDot4(x1.x,packet.high.x,dot);
  dot=rocm_integer_contract::signedDot4(x1.y,packet.high.y,dot);
  dot=rocm_integer_contract::signedDot4(x1.z,packet.high.z,dot);
  dot=rocm_integer_contract::signedDot4(x1.w,packet.high.w,dot);
 }
 const float ws=__half2float(__ushort_as_half(static_cast<unsigned short>(packet.scale_bits&0xFFFFu)));
 return device_native_quantised_contract::singleScaleBlock(dot,ws,scale);
}
/**
 * @brief Complete every original down leaf, partition and raw output for one owner.
 * @param a Original HC binding. @param owner Unique live column interval.
 * @param panel Bounded physical geometry. @param first Prefetched item0 packet.
 * @param second Prefetched item1024 packet. @param prefetched Whether idle issue occurred.
 * @param arena Exclusive dynamic phase arena. @param words Admitted float capacity.
 * @details One thread retains each partition accumulator across bounded K32
 * windows; one column thread retains the raw accumulator across partition
 * windows. Stages Q8 activation codes and scales in AS3 LDS when space allows,
 * uses wave-uniform FastDiv16 instead of integer division, and reads/writes
 * leaf planes via explicit AS3 LDS pointers while keeping idle-CTA early
 * prefetch and zero global down_partials round-trips.
 */
__device__ __forceinline__ void down(const PersistentHCReadArgs& a,FullHCDownOwnership owner,
 DownPanel panel,const Packet& first,const Packet& second,bool prefetched,float* arena,unsigned words) {
 const unsigned tid=threadIdx.x;
 if(!owner.columns) {__syncthreads();__syncthreads();return;}
 auto arena_lds=prefixAsLds<float>(arena);
 const unsigned panel_leaf_words=panel.parts*panel.window*panel.columns;
 const unsigned panel_total_words=(panel_leaf_words+panel.parts*panel.columns+3u)&~3u;
 const unsigned input_codes_words=panel.blocks*8u;
 const unsigned input_scales_words=panel.blocks;
 const bool stage_inputs=prefixWaveUniform(
  panel.blocks>0u&&(panel_total_words+input_codes_words+input_scales_words)<=words);
 PrefixLdsPtr<PrefixRawInt4> lds_codes4=nullptr;
 PrefixLdsPtr<float> lds_scales=nullptr;
 if(stage_inputs) {
  lds_codes4=prefixAsLds<PrefixRawInt4>(arena+panel_total_words);
  lds_scales=arena_lds+panel_total_words+input_codes_words;
  const auto* g_codes4=reinterpret_cast<const int4*>(prefixWaveUniform(a.input_codes));
  const auto* g_scales=prefixWaveUniform(a.input_scales);
  const unsigned num_int4=panel.blocks*2u;
  for(unsigned i=tid;i<num_int4;i+=1024u) {
   const int4 v=weightRead<int4>(g_codes4+i);
   PrefixRawInt4 raw;raw[0]=v.x;raw[1]=v.y;raw[2]=v.z;raw[3]=v.w;
   lds_codes4[i]=raw;
  }
  for(unsigned i=tid;i<panel.blocks;i+=1024u)
   lds_scales[i]=weightRead<float>(g_scales+i);
  workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
 }
 auto lds_codes4_ro=reinterpret_cast<PrefixLdsPtr<const PrefixRawInt4>>(lds_codes4);
 auto arena_lds_ro=reinterpret_cast<PrefixLdsPtr<const float>>(arena_lds);
 const unsigned a_partitions=prefixWaveUniform(unsigned(a.partitions));
 for(unsigned begin_col=0;begin_col<owner.columns;begin_col+=panel.columns) {
  const unsigned columns=prefixWaveUniform(unsigned(fullHCMin(panel.columns,owner.columns-begin_col)));
  const PrefixFastDiv16 col_div=PrefixFastDiv16::make(columns);
  float raw=0.0f;
  for(unsigned begin_part=0;begin_part<a_partitions;begin_part+=panel.parts) {
   const unsigned parts=prefixWaveUniform(unsigned(fullHCMin(panel.parts,a_partitions-begin_part)));
   float sum=0.0f;
   for(unsigned begin_k=0;begin_k<panel.per;begin_k+=panel.window) {
    const unsigned window=prefixWaveUniform(unsigned(fullHCMin(panel.window,panel.per-begin_k)));
    const PrefixFastDiv16 win_div=PrefixFastDiv16::make(window);
    const unsigned items=parts*window*columns;
    for(unsigned item=tid;item<items;item+=1024u) {
     unsigned leaf,col_off,part_off,k_off;
     col_div.divmod(item,leaf,col_off);
     win_div.divmod(leaf,part_off,k_off);
     const unsigned part=begin_part+part_off;
     const unsigned offset=begin_k+k_off;
     const unsigned block=part*panel.per+offset;
     // Invalid partition tails publish no padded leaf and are never consumed.
     if(block<panel.blocks) {
      Packet packet;
      if(prefetched&&begin_col==0&&begin_part==0&&begin_k==0&&item==tid)packet=first;
      else if(prefetched&&begin_col==0&&begin_part==0&&begin_k==0&&item==tid+1024u)packet=second;
      else packet=loadPacket(a.down_weights,owner.first+begin_col+col_off,block);
      arena_lds[item]=stage_inputs
       ?consumePacketLds(packet,lds_codes4_ro,block,lds_scales[block])
       :consumePacket(packet,a.input_codes+block*32u,a.input_scales[block]);
     }
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    if(tid<parts*columns) {
     unsigned part_off,column;
     col_div.divmod(tid,part_off,column);
     const unsigned part=begin_part+part_off;
     const unsigned first_block=part*panel.per+begin_k;
     const unsigned count=first_block<panel.blocks?
      unsigned(fullHCMin(window,panel.blocks-first_block)):0u;
     sum=prefixOrderedAppendLds(sum,arena_lds_ro+part_off*window*columns,columns,column,count);
    }
    // All leaf consumers retire before the next window overwrites its arena.
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
   }
   auto partition_values=arena_lds+panel_leaf_words;
   auto partition_values_ro=arena_lds_ro+panel_leaf_words;
   if(tid<parts*columns) {
    // The old global P plane is retired internal scratch. Only the
    // owner-local terminal values feed the identical final fold.
    partition_values[tid]=__fmul_rn(sum,1.0f);
   }
   workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
   if(tid<columns) {
    // P1 originally publishes its terminal product directly, without an
    // added +0 edge; preserve signed-zero and exceptional operand behavior.
    raw=a_partitions==1u?partition_values_ro[tid]:prefixOrderedAppendLds(raw,partition_values_ro,columns,tid,parts);
   }
   // The completed P window is retired before any next K32 leaf publication.
   workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
  }
  if(tid<columns)prefixAsGlobal(a.raw_down)[owner.first+begin_col+tid]=raw;
  workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
 }
}
/**
 * @brief Original independent FP32 four-output next-write injection.
 * @tparam CompactFastPath When true, emits a single row<8> specialization (0-ULP identical to
 * row<4>/row<1> across all k via row<8>'s tail loop, eliminating ~2.4 KB duplicate .text).
 * @param a Original normalized input, source and explicit load-pair policy.
 * @param scratch Retired norm/down phase storage, at least 256 floats.
 * @details All physical lanes enter the original logical 256 helper. The first
 * global edge retires incoming write gates before a temporally aliased injection
 * output is authored. It is published by the second edge, and retained through
 * the final mixed-ready edge for original downstream consumers.
 */
template<bool CompactFastPath=false>
__device__ __forceinline__ void injection(const PersistentHCReadArgs& a,float* scratch) {
 if(a.injection.weights&&a.injection.rows.activeRows())
  for(unsigned output=blockIdx.x;output<4;output+=gridDim.x) {
   const float* w=a.injection.weights+std::size_t(output)*a.down_weights.k;
   float value;
   if constexpr (CompactFastPath) {
    value=floating_projection_native::row<8>(a.norm.output,w,
     a.down_weights.k,scratch,threadIdx.x,threadIdx.x<256);
   } else {
    if(a.injection.load_pairs==8)value=floating_projection_native::row<8>(a.norm.output,w,
     a.down_weights.k,scratch,threadIdx.x,threadIdx.x<256);
    else if(a.injection.load_pairs==4)value=floating_projection_native::row<4>(a.norm.output,w,
     a.down_weights.k,scratch,threadIdx.x,threadIdx.x<256);
    else value=floating_projection_native::row<1>(a.norm.output,w,
     a.down_weights.k,scratch,threadIdx.x,threadIdx.x<256);
   }
   if(threadIdx.x==0)prefixAsGlobal(a.injection.output)[output]=value;
   if(output+gridDim.x<4u)workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
  }
}
/**
 * @brief Original TwoTerm up contributions and fixed increasing folds over bounded channels.
 * @param a Original immutable source/public output declaration.
 * @param local Published local activation banks, retired only at the final grid.
 * @param arena Exclusive up panel. @param words Admitted float capacity.
 * @param output_demand Frozen external/observation publications; local operands are unconditional.
 * @details Every native weight serves both original dot8 chains via the existing
 * canonical contribution helper. Output owners retain separate p/q chains, then
 * one p+q and original branch0..3 sigmoid/FMA mix. No cross-column reassociation.
 */
__device__ __forceinline__ void up(const PersistentHCReadArgs& a,
 const FullNativeHCFFNPrefixScratch& local,float* arena,unsigned words,FullNativeHCFFNOutputDemand output_demand) {
 const unsigned tid=threadIdx.x,H=unsigned(a.norm.hidden),groups=unsigned(a.up.weights.blocks_per_row);
 const unsigned first=unsigned(std::uint64_t(blockIdx.x)*H/gridDim.x);
 const unsigned end=unsigned(std::uint64_t(blockIdx.x+1)*H/gridDim.x);
 const unsigned panel_channels=unsigned(fullHCMax(1,fullHCMin(end-first,words/(8*groups))));
 auto operands=a.up;operands.primary=const_cast<signed char*>(local.primary);
 operands.residual=const_cast<signed char*>(local.residual);
 operands.primaryScales=const_cast<float*>(local.primary_scales);
 operands.residualScales=const_cast<float*>(local.residual_scales);
 for(unsigned begin=first;begin<end;begin+=panel_channels) {
  const unsigned n=unsigned(fullHCMin(panel_channels,end-begin)),columns=4*n;
  float* primary=arena;float* residual=arena+groups*columns;
  for(unsigned task=tid;task<groups*columns;task+=1024) {
   const unsigned block=task/columns,ci=task%columns;
   const unsigned column=(ci/n)*H+begin+ci%n;
   float p,q;hc_short_k_native::contribution(operands,block,column,p,q,GlobalWeightReader{});
   primary[task]=p;residual[task]=q;
  }
  __syncthreads();
  for(unsigned ci=tid;ci<columns;ci+=1024) {
   float p=0.0f,q=0.0f;
   for(unsigned block=0;block<groups;++block) {
    p=device_fp32_contract::add(p,primary[block*columns+ci]);
    q=device_fp32_contract::add(q,residual[block*columns+ci]);
   }
   const float value=device_fp32_contract::add(p,q);
   if(output_demand.contains(FullNativeHCFFNOutputRole::HCUp))
    a.up.output[std::size_t(ci/n)*H+begin+ci%n]=value;
   primary[ci]=value;
  }
  __syncthreads();
  for(unsigned channel=tid;channel<n;channel+=1024) {
   float mixed=0.0f;
#pragma unroll
   for(unsigned branch=0;branch<4;++branch) {
    const float gate=1.0f/(1.0f+expf(-primary[branch*n+channel]));
    mixed=fmaf(gate,a.norm.output[std::size_t(branch)*H+begin+channel],mixed);
   }
   a.mixed[begin+channel]=mixed*0.25f;
  }
  __syncthreads();
 }
}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
__device__ __forceinline__ float prefixQuietMax32(float4 values) {
 const auto qabs = [] __device__ (float x) {
  float out;
  asm("v_max_f32_e64 %0, |%1|, |%1|" : "=v"(out) : "v"(x));
  return out;
 };
 const float lane_max = fmaxf(fmaxf(qabs(values.x), qabs(values.z)),
                              fmaxf(qabs(values.y), qabs(values.w)));
 float r;
 asm volatile("s_nop 1\n"
              "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n"
              "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n"
              "s_nop 1\n"
              "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
              "s_nop 1\n"
              "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
              : "=&v"(r) : "v"(lane_max));
 return r;
}
#endif
/** @brief Exact 32-bit partition range [floor(bid*count/gdim), floor((bid+1)*count/gdim)) for gdim <= 65535 (no 64-bit div bloat). */
__device__ __forceinline__ void prefixPartitionRangeCompact(
 unsigned bid, unsigned count, unsigned gdim, unsigned& begin_out, unsigned& end_out) {
 if (__builtin_expect(gdim > 65535u, 0)) __builtin_trap();
 const unsigned q = count / gdim;
 const unsigned rem = count - q * gdim;
 const unsigned r0 = bid * rem;
 const unsigned q0 = r0 / gdim;
 const unsigned m0 = r0 - q0 * gdim;
 begin_out = bid * q + q0;
 end_out = begin_out + q + ((m0 + rem >= gdim) ? 1u : 0u);
}
/** @brief Exact even/odd pair sum using 1-cycle GFX906 DPP quad_perm:[1,0,3,2] (0 LDS/bpermute). */
__device__ __forceinline__ int prefixPairSumXor1(int x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
 return x + __builtin_amdgcn_mov_dpp(x, 0xb1, 0xf, 0xf, true);
#else
 return x + __shfl_xor(x, 1, 64);
#endif
}
/** @brief Bit-exact 32-lane absolute-value max using 1 shfl_xor(16) + 1-cycle GFX906 DPP (0 extra bpermutes). */
__device__ __forceinline__ float prefixMax32Dpp(float value) {
 const float a = fabsf(value);
 float m = fmaxf(a, __shfl_xor(a, 16, 32));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
 float r;
 asm volatile(
  "s_nop 4\n\t"
  "v_max_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
  "s_nop 1\n\t"
  "v_max_f32_dpp %1, %0, %0 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
  "v_max_f32_dpp %1, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
  "s_nop 1\n\t"
  "v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
  "s_nop 1\n\t"
  "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
  : "=&v"(r), "+v"(m));
 return r;
#else
#pragma unroll
 for (int distance = 8; distance > 0; distance >>= 1)
  m = fmaxf(m, __shfl_xor(m, distance, 32));
 return m;
#endif
}
/** @brief CompactFastPath /4-SiLU + paired-Q8 publication into LDS (no dead activated write, DPP max). */
__device__ __forceinline__ void prefixCompactHCDownPublish(
 float raw, FullNativeHCFFNPrefixScratch& local, unsigned offset) {
 const float scaled = raw * 0.25f;
 const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
 if (__builtin_expect(!isfinite(value), 0)) __builtin_trap();
 const float maximum = prefixMax32Dpp(value);
 const float stored = device_q8_activation_contract::publishPositiveFiniteHalfScale(
  device_q8_activation_contract::boundedScale(maximum));
 const int primary = decode_equivalent::quantizeQ8(value, 1.0f / stored);
 local.primary[offset] = static_cast<signed char>(primary);
 const float residual = device_fp32_contract::add(
  value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
 if (__builtin_expect(!isfinite(residual), 0)) __builtin_trap();
 const float residual_max = prefixMax32Dpp(residual);
 const float residual_scale = device_q8_activation_contract::publishPositiveFiniteHalfScale(
  device_q8_activation_contract::boundedScale(residual_max));
 local.residual[offset] = static_cast<signed char>(
  decode_equivalent::quantizeQ8(residual, 1.0f / residual_scale));
 if ((offset & 31u) == 0u) {
  local.primary_scales[offset >> 5] = stored;
  local.residual_scales[offset >> 5] = residual_scale;
 }
}
/** @brief Bit-exact 256-lane FP32 injection with 4-pair A/B ping-pong (16 in-flight loads, 0 vmcnt(0) loop drains) and 1-barrier DPP reduction. */
__device__ __forceinline__ void prefixCompactInjection256(const PersistentHCReadArgs& a, float* scratch) {
 const unsigned tid = threadIdx.x;
 const unsigned bid = blockIdx.x;
 const unsigned gdim = gridDim.x;
 const unsigned k_u = prefixWaveUniform(unsigned(a.down_weights.k));
 const unsigned k_chunks = k_u >> 10;
 const float* in_base = prefixWaveUniform(a.norm.output);
 const float* w_base = prefixWaveUniform(a.injection.weights);
 auto scratch_lds = prefixAsLds<float>(scratch);
#pragma unroll 1
 for (unsigned output = bid; output < 4u; output += gdim) {
  float sum = 0.0f;
  if (tid < 256u) {
   const float* w_row = w_base + std::size_t(output) * k_u;
   if (__builtin_expect(k_chunks >= 2u, 1)) {
    const float* in_p = in_base + tid;
    const float* w_p = w_row + tid;
    float aw0 = ntWeightRead<float>(w_p + 0u);
    float aw1 = ntWeightRead<float>(w_p + 256u);
    float aw2 = ntWeightRead<float>(w_p + 512u);
    float aw3 = ntWeightRead<float>(w_p + 768u);
    float ai0 = weightRead<float>(in_p + 0u);
    float ai1 = weightRead<float>(in_p + 256u);
    float ai2 = weightRead<float>(in_p + 512u);
    float ai3 = weightRead<float>(in_p + 768u);
    w_p += 1024u;
    in_p += 1024u;
    unsigned ch = 1u;
#pragma unroll 1
    for (; ch + 1u < k_chunks; ch += 2u) {
     float bw0 = ntWeightRead<float>(w_p + 0u);
     float bw1 = ntWeightRead<float>(w_p + 256u);
     float bw2 = ntWeightRead<float>(w_p + 512u);
     float bw3 = ntWeightRead<float>(w_p + 768u);
     float bi0 = weightRead<float>(in_p + 0u);
     float bi1 = weightRead<float>(in_p + 256u);
     float bi2 = weightRead<float>(in_p + 512u);
     float bi3 = weightRead<float>(in_p + 768u);
     w_p += 1024u;
     in_p += 1024u;
     sum += ai0 * aw0;
     sum += ai1 * aw1;
     sum += ai2 * aw2;
     sum += ai3 * aw3;
     aw0 = ntWeightRead<float>(w_p + 0u);
     aw1 = ntWeightRead<float>(w_p + 256u);
     aw2 = ntWeightRead<float>(w_p + 512u);
     aw3 = ntWeightRead<float>(w_p + 768u);
     ai0 = weightRead<float>(in_p + 0u);
     ai1 = weightRead<float>(in_p + 256u);
     ai2 = weightRead<float>(in_p + 512u);
     ai3 = weightRead<float>(in_p + 768u);
     w_p += 1024u;
     in_p += 1024u;
     sum += bi0 * bw0;
     sum += bi1 * bw1;
     sum += bi2 * bw2;
     sum += bi3 * bw3;
    }
    if (ch < k_chunks) {
     float bw0 = ntWeightRead<float>(w_p + 0u);
     float bw1 = ntWeightRead<float>(w_p + 256u);
     float bw2 = ntWeightRead<float>(w_p + 512u);
     float bw3 = ntWeightRead<float>(w_p + 768u);
     float bi0 = weightRead<float>(in_p + 0u);
     float bi1 = weightRead<float>(in_p + 256u);
     float bi2 = weightRead<float>(in_p + 512u);
     float bi3 = weightRead<float>(in_p + 768u);
     sum += ai0 * aw0;
     sum += ai1 * aw1;
     sum += ai2 * aw2;
     sum += ai3 * aw3;
     sum += bi0 * bw0;
     sum += bi1 * bw1;
     sum += bi2 * bw2;
     sum += bi3 * bw3;
    } else {
     sum += ai0 * aw0;
     sum += ai1 * aw1;
     sum += ai2 * aw2;
     sum += ai3 * aw3;
    }
    if (__builtin_expect((k_u & 1023u) != 0u, 0)) {
#pragma unroll 1
     for (unsigned idx = (k_chunks << 10) + tid; idx < k_u; idx += 256u)
      sum += weightRead<float>(in_base + idx) * ntWeightRead<float>(w_row + idx);
    }
   } else {
#pragma unroll 1
    for (unsigned idx = tid; idx < k_u; idx += 256u)
     sum += weightRead<float>(in_base + idx) * ntWeightRead<float>(w_row + idx);
   }
   scratch_lds[tid] = sum;
  }
  workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
  if (tid < 64u) {
   const float left = __fadd_rn(scratch_lds[tid], scratch_lds[tid + 128u]);
   const float right = __fadd_rn(scratch_lds[tid + 64u], scratch_lds[tid + 192u]);
   float acc = __fadd_rn(left, right);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
   const float p32 = __shfl_down(acc, 32, 64);
   if (tid < 32u) acc = __fadd_rn(acc, p32);
   const float p16 = __shfl_down(acc, 16, 64);
   if (tid < 16u) acc = __fadd_rn(acc, p16);
   const float p8 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0x108, 0xf, 0xf, true));
   if (tid < 8u) acc = __fadd_rn(acc, p8);
   const float p4 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0x104, 0xf, 0xf, true));
   if (tid < 4u) acc = __fadd_rn(acc, p4);
   const float p2 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0xee, 0xf, 0xf, true));
   if (tid < 2u) acc = __fadd_rn(acc, p2);
   const float p1 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0x55, 0xf, 0xf, true));
   if (tid == 0u) prefixAsGlobal(a.injection.output)[output] = __fadd_rn(acc, p1);
#else
#pragma unroll
   for (unsigned stride = 32u; stride > 0u; stride >>= 1) {
    const float partner = __shfl_down(acc, stride, 64);
    if (tid < stride) acc = __fadd_rn(acc, partner);
   }
   if (tid == 0u) prefixAsGlobal(a.injection.output)[output] = acc;
#endif
  }
  if (output + gdim < 4u) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
 }
}
/** @brief Exact quad-lane broadcast for br==0 mixing using 1-cycle GFX906 DPP (0 LDS/bpermute). */
template<int TargetLane>
__device__ __forceinline__ float prefixQuadLane(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
 constexpr int kQuadPerm = TargetLane | (TargetLane << 2) | (TargetLane << 4) | (TargetLane << 6);
 return __builtin_bit_cast(float,
  __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), kQuadPerm, 0xf, 0xf, true));
#else
 return __shfl_down(x, TargetLane, 4);
#endif
}
__device__ __forceinline__ void prefixNormQ8Four(float4 value, signed char* output, float* scale_output, unsigned lane) {
 float maximum;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
 maximum = prefixQuietMax32(value);
#else
 float a=fabsf(value.x),b=fabsf(value.y),c=fabsf(value.z),d=fabsf(value.w);
#pragma unroll
 for(int offset=4;offset>0;offset>>=1) {
  a=fmaxf(a,__shfl_down(a,offset,8));b=fmaxf(b,__shfl_down(b,offset,8));
  c=fmaxf(c,__shfl_down(c,offset,8));d=fmaxf(d,__shfl_down(d,offset,8));
 }
 maximum=__shfl(fmaxf(fmaxf(a,c),fmaxf(b,d)),0,8);
#endif
 const float scale=device_q8_activation_contract::publishPositiveFiniteHalfScale(
  device_q8_activation_contract::boundedScale(maximum));
 const float inverse=1.0f/scale;
 if(lane==0u)*scale_output=scale;
 const unsigned q0=unsigned(decode_equivalent::quantizeQ8(value.x,inverse))&255u;
 const unsigned q1=unsigned(decode_equivalent::quantizeQ8(value.y,inverse))&255u;
 const unsigned q2=unsigned(decode_equivalent::quantizeQ8(value.z,inverse))&255u;
 const unsigned q3=unsigned(decode_equivalent::quantizeQ8(value.w,inverse))&255u;
 const unsigned packed=q0|(q1<<8)|(q2<<16)|(q3<<24);
 __builtin_memcpy(output+4u*lane,&packed,sizeof(packed));
}
struct PrefixLdsBranchInput {
 PrefixLdsPtr<const float> cached;
 __device__ __forceinline__ float retained(unsigned ch) const { return cached[ch]; }
 __device__ __forceinline__ float publish(unsigned ch) const { return cached[ch]; }
};
struct PrefixLdsRegisterNormQ8Output {
 PrefixLdsPtr<const PrefixRawFloat4> post_lds4;
 PrefixLdsPtr<const PrefixRawFloat4> gain_lds4;
 signed char* codes;
 float* scales;
 template<class Input, class Output>
 __device__ __forceinline__ void publish(
  const Input&, const float*, Output output,
  int hidden, float epsilon, std::uint64_t base, float,
  const float* completed_total, unsigned lane, bool) const {
  using namespace qwen4exp::branch_norm_native;
  auto* out_g = prefixAsGlobal(output);
  auto* codes_g = prefixAsGlobal(codes);
  auto* scales_g = prefixAsGlobal(scales);
  const float inverse = normalizationInverse(completed_total[0], hidden, epsilon);
  for (unsigned quad = lane; quad < unsigned(hidden / 4); quad += 1024u) {
   const float4 p4 = prefixLdsLoadFloat4(post_lds4, quad);
   const float4 g4 = prefixLdsLoadFloat4(gain_lds4, quad);
   float4 value;
   value.x = normalizedElement(p4.x, inverse, g4.x, OriginalNormalizedProducts{});
   value.y = normalizedElement(p4.y, inverse, g4.y, OriginalNormalizedProducts{});
   value.z = normalizedElement(p4.z, inverse, g4.z, OriginalNormalizedProducts{});
   value.w = normalizedElement(p4.w, inverse, g4.w, OriginalNormalizedProducts{});
   PrefixRawFloat4 out4;
   out4[0] = value.x; out4[1] = value.y; out4[2] = value.z; out4[3] = value.w;
   reinterpret_cast<PrefixGlobalPtr<PrefixRawFloat4>>(out_g + base)[quad] = out4;
   prefixNormQ8Four(value, reinterpret_cast<signed char*>(codes_g + (quad >> 3) * 32u),
                    reinterpret_cast<float*>(scales_g + (quad >> 3)), quad & 7u);
  }
 }
};
__device__ __forceinline__ float prefixConsumeHCDownPacket(
 const Packet& packet, const signed char* input, float scale) {
 const int4 x0 = weightRead<int4>(input);
 const int4 x1 = weightRead<int4>(input + 16u);
 int dot = 0;
 dot = rocm_integer_contract::signedDot4(x0.x, packet.low.x, dot);
 dot = rocm_integer_contract::signedDot4(x0.y, packet.low.y, dot);
 dot = rocm_integer_contract::signedDot4(x0.z, packet.low.z, dot);
 dot = rocm_integer_contract::signedDot4(x0.w, packet.low.w, dot);
 dot = rocm_integer_contract::signedDot4(x1.x, packet.high.x, dot);
 dot = rocm_integer_contract::signedDot4(x1.y, packet.high.y, dot);
 dot = rocm_integer_contract::signedDot4(x1.z, packet.high.z, dot);
 dot = rocm_integer_contract::signedDot4(x1.w, packet.high.w, dot);
 const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(packet.scale_bits)));
 return device_native_quantised_contract::singleScaleBlock(dot, ws, scale);
}
__device__ __forceinline__ float prefixOrderedAppendLds(
 float sum, PrefixLdsPtr<const float> values, unsigned stride, unsigned column, unsigned count) {
 unsigned i = 0u;
#pragma unroll 1
 for (; i + 8u <= count; i += 8u) {
  float a = values[(i + 0u) * stride + column], b = values[(i + 1u) * stride + column];
  float c = values[(i + 2u) * stride + column], d = values[(i + 3u) * stride + column];
  float e = values[(i + 4u) * stride + column], f = values[(i + 5u) * stride + column];
  float g = values[(i + 6u) * stride + column], h = values[(i + 7u) * stride + column];
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e), "+v"(f), "+v"(g), "+v"(h));
#endif
  sum = device_fp32_contract::add(sum, a); sum = device_fp32_contract::add(sum, b);
  sum = device_fp32_contract::add(sum, c); sum = device_fp32_contract::add(sum, d);
  sum = device_fp32_contract::add(sum, e); sum = device_fp32_contract::add(sum, f);
  sum = device_fp32_contract::add(sum, g); sum = device_fp32_contract::add(sum, h);
 }
 if (i + 4u <= count) {
  float a = values[(i + 0u) * stride + column], b = values[(i + 1u) * stride + column];
  float c = values[(i + 2u) * stride + column], d = values[(i + 3u) * stride + column];
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
#endif
  sum = device_fp32_contract::add(sum, a); sum = device_fp32_contract::add(sum, b);
  sum = device_fp32_contract::add(sum, c); sum = device_fp32_contract::add(sum, d);
  i += 4u;
 }
 if (__builtin_expect(i < count, 0)) {
#pragma unroll 1
  for (; i < count; ++i)
   sum = device_fp32_contract::add(sum, values[i * stride + column]);
 }
 return sum;
}
struct PrefixHCUpPacket { int4 lo, hi; std::uint16_t s_bits; };
__device__ __forceinline__ PrefixHCUpPacket prefixHCUpLoadPacket(
 const std::uint8_t* up_pay, const std::uint16_t* up_sc, unsigned up_n, unsigned column, unsigned block) {
 const std::size_t linear = std::size_t(block) * up_n + column;
 const std::uint8_t* pay = up_pay + linear * 32u;
 return {weightRead<int4>(pay), weightRead<int4>(pay + 16u), weightRead<std::uint16_t>(up_sc + linear)};
}
__device__ __forceinline__ void prefixHCUpConsumePacket(
 const PrefixHCUpPacket& pkt, unsigned block,
 PrefixLdsPtr<const PrefixRawInt4> p_codes4, PrefixLdsPtr<const PrefixRawInt4> r_codes4,
 float ps, float rs, float& p_out, float& q_out) {
 const int4 pa0 = prefixLdsLoadInt4(p_codes4, block * 2u);
 const int4 ra0 = prefixLdsLoadInt4(r_codes4, block * 2u);
 int dp = 0, dq = 0;
 dp = rocm_integer_contract::signedDot4(pa0.x, pkt.lo.x, dp);
 dq = rocm_integer_contract::signedDot4(ra0.x, pkt.lo.x, dq);
 dp = rocm_integer_contract::signedDot4(pa0.y, pkt.lo.y, dp);
 dq = rocm_integer_contract::signedDot4(ra0.y, pkt.lo.y, dq);
 dp = rocm_integer_contract::signedDot4(pa0.z, pkt.lo.z, dp);
 dq = rocm_integer_contract::signedDot4(ra0.z, pkt.lo.z, dq);
 dp = rocm_integer_contract::signedDot4(pa0.w, pkt.lo.w, dp);
 dq = rocm_integer_contract::signedDot4(ra0.w, pkt.lo.w, dq);
 const int4 pa1 = prefixLdsLoadInt4(p_codes4, block * 2u + 1u);
 const int4 ra1 = prefixLdsLoadInt4(r_codes4, block * 2u + 1u);
 dp = rocm_integer_contract::signedDot4(pa1.x, pkt.hi.x, dp);
 dq = rocm_integer_contract::signedDot4(ra1.x, pkt.hi.x, dq);
 dp = rocm_integer_contract::signedDot4(pa1.y, pkt.hi.y, dp);
 dq = rocm_integer_contract::signedDot4(ra1.y, pkt.hi.y, dq);
 dp = rocm_integer_contract::signedDot4(pa1.z, pkt.hi.z, dp);
 dq = rocm_integer_contract::signedDot4(ra1.z, pkt.hi.z, dq);
 dp = rocm_integer_contract::signedDot4(pa1.w, pkt.hi.w, dp);
 dq = rocm_integer_contract::signedDot4(ra1.w, pkt.hi.w, dq);
 const float ws = __half2float(__ushort_as_half(pkt.s_bits));
 p_out = device_native_quantised_contract::singleScaleBlock(dp, ws, ps);
 q_out = device_native_quantised_contract::singleScaleBlock(dq, ws, rs);
}
} // namespace llaminar2::rocm::full_hc_native
namespace llaminar2::rocm {
/**
 * @brief Complete caller-owned production HC prefix with three instance-owned grid edges.
 * @tparam Grid Existing typed per-instance resident barrier, retaining the56B bank.
 * @param prefix Original source/count/write/injection declaration.
 * @param grid Exact admitted grid authority; every physical CTA joins three times.
 * @param local Small static bank, unioned with suffix scratch only after retirement.
 * @param dynamic_storage Borrowed aligned dynamic arena, overlaid with the suffix.
 * @param dynamic_bytes Original cold-derived prefix bound, sealed by the retained kernel node.
 * @pre Exactly1024 physical lanes; original norm/injection arithmetic uses256.
 * @details Uses vectorized AS1/AS3 LDS BranchRMSNorm (WaveOwnsBothRoots + DPP max),
 * FastDiv16 idle-CTA-prefetched single-pass HC Down (zero down_partials round-trip),
 * and balanced 100% single-wave e0..e1 HC Up + Mix across arbitrary gridDim.x while
 * preserving general continuations for large geometries and exact OutputDemand semantics.
 */
template<class Grid,bool RequireFastNorm=false,bool FastQ8Only=false,bool CompactFastPath=false,bool AllowIQ4NLHC=false>
__device__ __forceinline__ void fullNativeHCFFNPrefix(const FullNativeHCFFNPrefixArgs& prefix,
 Grid& grid,FullNativeHCFFNPrefixScratch& local,unsigned char* dynamic_storage,std::size_t dynamic_bytes) {
 using namespace full_hc_native;
 const auto& a=prefix.hc;
 const unsigned tid=threadIdx.x;
 const unsigned bid=blockIdx.x;
 const unsigned gdim=gridDim.x;
 const unsigned H=prefixWaveUniform(unsigned(a.norm.hidden));
 const unsigned R=prefixWaveUniform(unsigned(a.down_weights.n));
 if constexpr (!CompactFastPath) {
  if(blockDim.x!=1024||!dynamic_bytes||dynamic_bytes>65536||(dynamic_bytes&15u)||!dynamic_storage)__builtin_trap();
 }
 float* arena=reinterpret_cast<float*>(dynamic_storage);
 auto arena_lds=prefixAsLds<float>(dynamic_storage);
 const unsigned words=prefixWaveUniform(unsigned(dynamic_bytes>>2));
 const unsigned down_blocks=prefixWaveUniform(unsigned(a.down_weights.k)>>5);
 bool compact_active_row=true;

 // Keep ONLY the minimal phase-1->phase-2 prefetch payload live across Bar1
 // (zero SGPR spills, zero premature activeRows/up-coordinate computation!).
 {
  int4 d_w0{},d_w1{},d_w2{},d_w3{};
  unsigned short d_s0=0u,d_s1=0u,d_s2=0u,d_s3=0u;
  unsigned d_lb0123=0u,d_p_min=0u;
  unsigned d_c_begin=0u,d_cols_all=0u;
  bool did_early_prefetch=false;
  float4 def_p4{},def_n4{};

  if(bid<4u) {
   if constexpr (CompactFastPath) {
    // Unified M=1 row-authority fast path: issue gain/residual/block loads FIRST and overlap
    // the wave-uniform scalar gate load + expf/div and optional liveRows scalar read so bid 0..3
    // never stall before issuing HBM2 loads! Defer the 20 KB residual+norm.output global writes
    // to Phase 2 (overlapped with bid 4..59 HC_Down!) so Bar1 drains only 2.8 KB Q8 codes/scales!
    auto post_lds=arena_lds+256u;
    auto post_lds4=prefixAsLds<PrefixRawFloat4>(post_lds);
    const bool has_res=prefixWaveUniform(prefix.write.residual!=nullptr);
    const unsigned quads=H>>2;
    const auto base=std::size_t(bid)*H;
    const float* gain_p=a.norm.gain+base;
    const float* src_p=(has_res?prefix.write.residual:a.norm.input)+base;
    const float* blk_p=prefix.write.block;
    float4 my_g4{},my_p4{},my_b4{};
    if(tid<quads) {
     my_g4=weightRead<float4>(gain_p+4u*tid);
     my_p4=weightRead<float4>(src_p+4u*tid);
     if(has_res)my_b4=weightRead<float4>(blk_p+4u*tid);
    }
    const float gate=has_res?qwen4exp::branch_norm_native::residualGate(
     prefixWaveUniform(*prefixAsGlobal(prefix.write.gateLogits+bid))):0.0f;
    if(a.norm.extent.liveRows)
     compact_active_row=prefixWaveUniform(*prefixAsGlobal(a.norm.extent.liveRows)!=0);
    if(__builtin_expect(compact_active_row,1)) {
     if(tid<quads) {
      if(has_res) {
       my_p4.x=qwen4exp::branch_norm_native::residualValue(my_p4.x,gate,my_b4.x);
       my_p4.y=qwen4exp::branch_norm_native::residualValue(my_p4.y,gate,my_b4.y);
       my_p4.z=qwen4exp::branch_norm_native::residualValue(my_p4.z,gate,my_b4.z);
       my_p4.w=qwen4exp::branch_norm_native::residualValue(my_p4.w,gate,my_b4.w);
      }
      prefixLdsStoreFloat4(post_lds4,tid,my_p4);
      def_p4=my_p4;
     }
     workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
     if(__builtin_expect(H==2560u,1)) {
      if(tid<256u) {
       float v0=post_lds[tid],v1=post_lds[tid+256u],v2=post_lds[tid+512u],v3=post_lds[tid+768u];
       float v4=post_lds[tid+1024u],v5=post_lds[tid+1280u],v6=post_lds[tid+1536u],v7=post_lds[tid+1792u];
       float v8=post_lds[tid+2048u],v9=post_lds[tid+2304u];
#if defined(__HIP_DEVICE_COMPILE__)
       asm volatile("":"+v"(v0),"+v"(v1),"+v"(v2),"+v"(v3),"+v"(v4),"+v"(v5),"+v"(v6),"+v"(v7),"+v"(v8),"+v"(v9));
#endif
       float partial=0.0f;
       partial=fmaf(v0,v0,partial);partial=fmaf(v1,v1,partial);
       partial=fmaf(v2,v2,partial);partial=fmaf(v3,v3,partial);
       partial=fmaf(v4,v4,partial);partial=fmaf(v5,v5,partial);
       partial=fmaf(v6,v6,partial);partial=fmaf(v7,v7,partial);
       partial=fmaf(v8,v8,partial);partial=fmaf(v9,v9,partial);
       arena_lds[tid]=partial;
      }
      workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
      if(tid<64u) {
       const float left=__fadd_rn(arena_lds[tid],arena_lds[tid+128u]);
       const float right=__fadd_rn(arena_lds[tid+64u],arena_lds[tid+192u]);
       float sum=__fadd_rn(left,right);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
       {
        const float p32=__shfl_down(sum,32,64);
        if(tid<32u)sum=__fadd_rn(sum,p32);
        const float p16=__shfl_down(sum,16,64);
        if(tid<16u)sum=__fadd_rn(sum,p16);
        const float p8=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,sum),0x108,0xf,0xf,true));
        if(tid<8u)sum=__fadd_rn(sum,p8);
        const float p4=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,sum),0x104,0xf,0xf,true));
        if(tid<4u)sum=__fadd_rn(sum,p4);
        const float p2=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,sum),0xee,0xf,0xf,true));
        if(tid<2u)sum=__fadd_rn(sum,p2);
        const float p1=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,sum),0x55,0xf,0xf,true));
        if(tid==0u)arena_lds[0]=__fadd_rn(sum,p1);
       }
#else
#pragma unroll
       for(unsigned stride=32u;stride>0u;stride>>=1) {
        const float partner=__shfl_down(sum,stride,64);
        if(tid<stride)sum=__fadd_rn(sum,partner);
       }
       if(tid==0u)arena_lds[0]=sum;
#endif
      }
      workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
     } else {
      float partial=0.0f;
      if(tid<256u) {
       unsigned ch=tid;
#pragma unroll 1
       for(;ch+768u<H;ch+=1024u) {
        float v0=post_lds[ch],v1=post_lds[ch+256u],v2=post_lds[ch+512u],v3=post_lds[ch+768u];
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("":"+v"(v0),"+v"(v1),"+v"(v2),"+v"(v3));
#endif
        partial=fmaf(v0,v0,partial);
        partial=fmaf(v1,v1,partial);
        partial=fmaf(v2,v2,partial);
        partial=fmaf(v3,v3,partial);
       }
#pragma unroll 1
       for(;ch<H;ch+=256u) {
        const float v=post_lds[ch];
        partial=fmaf(v,v,partial);
       }
      }
      qwen4exp::branch_norm_native::squareSum<
       qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
       partial,arena,tid,tid<256u);
     }
     if(tid<quads) {
      using namespace qwen4exp::branch_norm_native;
      const float inverse=normalizationInverse(arena_lds[0],H,a.norm.epsilon);
      float4 val;
      val.x=normalizedElement(my_p4.x,inverse,my_g4.x,OriginalNormalizedProducts{});
      val.y=normalizedElement(my_p4.y,inverse,my_g4.y,OriginalNormalizedProducts{});
      val.z=normalizedElement(my_p4.z,inverse,my_g4.z,OriginalNormalizedProducts{});
      val.w=normalizedElement(my_p4.w,inverse,my_g4.w,OriginalNormalizedProducts{});
      def_n4=val;
      signed char* codes=a.input_codes+base;
      float* scales=a.input_scales+std::size_t(bid)*(H>>5);
      prefixNormQ8Four(val,reinterpret_cast<signed char*>(prefixAsGlobal(codes)+(tid>>3)*32u),
                       reinterpret_cast<float*>(prefixAsGlobal(scales)+(tid>>3)),tid&7u);
     }
    }
   } else {
   const int norm_rows=prefixWaveUniform(a.norm.extent.liveRows?*prefixAsGlobal(a.norm.extent.liveRows):1);
   if(norm_rows<0||norm_rows>1)__builtin_trap();
   const bool fast_norm=RequireFastNorm||prefixWaveUniform((H&3u)==0u&&words>=256u+2u*H);
   if(RequireFastNorm&&__builtin_expect((H&3u)!=0u||words<256u+2u*H,0))__builtin_trap();
   if(fast_norm) {
    auto post_lds=arena_lds+256u;
    auto gain_lds=post_lds+H;
    auto post_lds4=prefixAsLds<PrefixRawFloat4>(post_lds);
    auto gain_lds4=prefixAsLds<PrefixRawFloat4>(gain_lds);
    const bool has_res=prefixWaveUniform(prefix.write.residual!=nullptr);
    const unsigned quads=H>>2;
    const bool reg_norm=prefixWaveUniform(quads<=1024u);
    const auto run_norm_task=[&](unsigned task) {
     signed char* codes=a.input_codes+std::size_t(task)*H;
     float* scales=a.input_scales+std::size_t(task)*(H>>5);
      if(__builtin_expect(norm_rows!=0,1)) {
       const auto base=std::size_t(task)*H;
       const float* gain_p=a.norm.gain+base;
       const float gate=has_res?qwen4exp::branch_norm_native::residualGate(
        weightRead<float>(prefix.write.gateLogits+task)):0.0f;
       const float* src_p=(has_res?prefix.write.residual:a.norm.input)+base;
       const float* blk_p=prefix.write.block;
       float* out_p=prefix.write.output+base;
       if(__builtin_expect(reg_norm,1)) {
        float4 my_g4{},my_p4{};
        if(tid<quads) {
         my_g4=weightRead<float4>(gain_p+4u*tid);
         my_p4=weightRead<float4>(src_p+4u*tid);
         if(has_res) {
          const float4 b4=weightRead<float4>(blk_p+4u*tid);
          my_p4.x=qwen4exp::branch_norm_native::residualValue(my_p4.x,gate,b4.x);
          my_p4.y=qwen4exp::branch_norm_native::residualValue(my_p4.y,gate,b4.y);
          my_p4.z=qwen4exp::branch_norm_native::residualValue(my_p4.z,gate,b4.z);
          my_p4.w=qwen4exp::branch_norm_native::residualValue(my_p4.w,gate,b4.w);
          PrefixRawFloat4 ro;
          ro[0]=my_p4.x;ro[1]=my_p4.y;ro[2]=my_p4.z;ro[3]=my_p4.w;
          reinterpret_cast<PrefixGlobalPtr<PrefixRawFloat4>>(prefixAsGlobal(out_p))[tid]=ro;
         }
         prefixLdsStoreFloat4(post_lds4,tid,my_p4);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        float partial=0.0f;
        if(tid<256u) {
         unsigned ch=tid;
#pragma unroll 1
         for(;ch+768u<H;ch+=1024u) {
          float v0=post_lds[ch],v1=post_lds[ch+256u],v2=post_lds[ch+512u],v3=post_lds[ch+768u];
#if defined(__HIP_DEVICE_COMPILE__)
          asm volatile("":"+v"(v0),"+v"(v1),"+v"(v2),"+v"(v3));
#endif
          partial=fmaf(v0,v0,partial);
          partial=fmaf(v1,v1,partial);
          partial=fmaf(v2,v2,partial);
          partial=fmaf(v3,v3,partial);
         }
#pragma unroll 1
         for(;ch<H;ch+=256u) {
          const float v=post_lds[ch];
          partial=fmaf(v,v,partial);
         }
        }
        qwen4exp::branch_norm_native::squareSum<
         qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
         partial,arena,tid,tid<256u);
        if(tid<quads) {
         using namespace qwen4exp::branch_norm_native;
         const float inverse=normalizationInverse(arena_lds[0],H,a.norm.epsilon);
         float4 val;
         val.x=normalizedElement(my_p4.x,inverse,my_g4.x,OriginalNormalizedProducts{});
         val.y=normalizedElement(my_p4.y,inverse,my_g4.y,OriginalNormalizedProducts{});
         val.z=normalizedElement(my_p4.z,inverse,my_g4.z,OriginalNormalizedProducts{});
         val.w=normalizedElement(my_p4.w,inverse,my_g4.w,OriginalNormalizedProducts{});
         PrefixRawFloat4 out4;
         out4[0]=val.x;out4[1]=val.y;out4[2]=val.z;out4[3]=val.w;
         reinterpret_cast<PrefixGlobalPtr<PrefixRawFloat4>>(prefixAsGlobal(a.norm.output)+base)[tid]=out4;
         prefixNormQ8Four(val,reinterpret_cast<signed char*>(prefixAsGlobal(codes)+(tid>>3)*32u),
                          reinterpret_cast<float*>(prefixAsGlobal(scales)+(tid>>3)),tid&7u);
        }
       } else {
#pragma unroll 1
        for(unsigned q=tid;q<quads;q+=1024u) {
         const float4 g4=weightRead<float4>(gain_p+4u*q);
         float4 p4=weightRead<float4>(src_p+4u*q);
         if(has_res) {
          const float4 b4=weightRead<float4>(blk_p+4u*q);
          p4.x=qwen4exp::branch_norm_native::residualValue(p4.x,gate,b4.x);
          p4.y=qwen4exp::branch_norm_native::residualValue(p4.y,gate,b4.y);
          p4.z=qwen4exp::branch_norm_native::residualValue(p4.z,gate,b4.z);
          p4.w=qwen4exp::branch_norm_native::residualValue(p4.w,gate,b4.w);
          PrefixRawFloat4 ro;
          ro[0]=p4.x;ro[1]=p4.y;ro[2]=p4.z;ro[3]=p4.w;
          reinterpret_cast<PrefixGlobalPtr<PrefixRawFloat4>>(prefixAsGlobal(out_p))[q]=ro;
         }
         prefixLdsStoreFloat4(post_lds4,q,p4);
         prefixLdsStoreFloat4(gain_lds4,q,g4);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        qwen4exp::branch_norm_native::taskFromBranchInput<
         PrefixLdsBranchInput,float*,PrefixLdsRegisterNormQ8Output,
         qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
         PrefixLdsBranchInput{post_lds},gain_p,a.norm.output,H,a.norm.epsilon,task,
         arena,tid,tid<256u,
         PrefixLdsRegisterNormQ8Output{post_lds4,gain_lds4,codes,scales});
       }
      } else {
       for(unsigned quad=tid;quad<quads;quad+=1024u) {
        const float4 val=weightRead<float4>(a.norm.output+std::size_t(task)*H+4u*quad);
        prefixNormQ8Four(val,codes+(quad>>3)*32u,scales+(quad>>3),quad&7u);
       }
      }
    };
#pragma unroll 1
    for(unsigned task=bid;task<4u;task+=gdim) {
     run_norm_task(task);
     if(task+gdim<4u)workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
   } else if constexpr (!RequireFastNorm) {
    for(unsigned task=bid;task<4u;task+=gdim) {
     signed char* codes=a.input_codes+std::size_t(task)*H;
     float* scales=a.input_scales+std::size_t(task)*(H/32);
     if(norm_rows) {
      const unsigned cache=unsigned(fullHCMin(H,((words-256)/2)/32*32));
      float* post_cache=arena+256;float* gain_cache=post_cache+cache;
      const auto base=std::size_t(task)*H;
      const float* published_post=nullptr;
      if(prefix.write.residual) {
       const float gate=qwen4exp::branch_norm_native::residualGate(prefix.write.gateLogits[task]);
       const qwen4exp::branch_norm_native::ResidualBranchInput original{
        prefix.write.residual+base,prefix.write.block,prefix.write.output+base,gate};
       for(unsigned channel=tid;channel<H;channel+=1024) {
        const float gain=a.norm.gain[base+channel],post=original.publish(channel);
        if(channel<cache){post_cache[channel]=post;gain_cache[channel]=gain;}
       }
       published_post=prefix.write.output+base;
      } else {
       for(unsigned channel=tid;channel<H;channel+=1024) {
        const float gain=a.norm.gain[base+channel],post=a.norm.input[base+channel];
        if(channel<cache){post_cache[channel]=post;gain_cache[channel]=gain;}
       }
       published_post=a.norm.input+base;
      }
      __syncthreads();
      const StagedBranchInput input{post_cache,published_post,cache};
      qwen4exp::branch_norm_native::taskFromBranchInput(input,a.norm.gain+base,a.norm.output,
       H,a.norm.epsilon,task,arena,tid,tid<256,
       RegisterNormQ8Output{gain_cache,a.norm.gain+base,cache,codes,scales});
      __syncthreads();
     } else {
      for(unsigned quad=tid;quad<H/4;quad+=1024) {
       const auto first_value=std::size_t(task)*H+4*quad;
       const float4 value{a.norm.output[first_value],a.norm.output[first_value+1],
        a.norm.output[first_value+2],a.norm.output[first_value+3]};
       normQ8Four(value,codes+(quad/8)*32,scales+quad/8,quad%8);
      }
      __syncthreads();
     }
    }
   }
   }
  } else {
   if constexpr (CompactFastPath) {
    // Split-P HC-Down early prefetch: bid 4..gdim-1 partition (16 * R) contiguous (part, col) pairs
    // (~91-92 contiguous columns per CTA = 2,912B payload & 182B scale bursts -> 15x coalescing!)
    // and stream ALL 4 passes with non-temporal (slc) loads while bid 0..3 execute BranchRMSNorm.
    // Pack lblk0..lblk3 into d_lb0123 so Phase 2 cons executes ZERO divmod instructions!
    const unsigned down_per=down_blocks>>4;
    const unsigned dn_bid=bid-4u;
    const unsigned dn_gdim=gdim-4u;
    const unsigned total_pc=16u*R;
    unsigned pc_end=0u;
    prefixPartitionRangeCompact(dn_bid,total_pc,dn_gdim,d_c_begin,pc_end);
    d_cols_all=pc_end-d_c_begin;
    const unsigned d_tasks=down_per*d_cols_all;
    if(d_cols_all>0u) {
     const unsigned pair=tid>>1,hp=tid&1u;
     const bool dn_iq4nl=AllowIQ4NLHC?prefixWaveUniform(a.down_weights.codebook_id==4u):false;
     const std::uint8_t* wp=prefixWaveUniform(a.down_weights.payload);
     const std::uint8_t* ws_bytes=reinterpret_cast<const std::uint8_t*>(prefixWaveUniform(a.down_weights.scales));
     const auto wp_view=makeSlcBufferView(wp);
     const auto ws_view=makeSlcBufferView(ws_bytes);
     const PrefixFastDiv32 pc_div=PrefixFastDiv32::make(d_cols_all);
     const PrefixFastDiv32 r_div=PrefixFastDiv32::make(R);
     unsigned dummy_c=0u;
     r_div.divmod(d_c_begin,d_p_min,dummy_c);
     d_p_min=prefixWaveUniform(d_p_min);
     unsigned lb0=0u,lb1=0u,lb2=0u,lb3=0u;
     const auto ld=[&](unsigned t,int4& wv,unsigned short& sv,unsigned& lblk_out) {
      if(t<d_tasks) {
       unsigned k_off,lpc,p,col;
       pc_div.divmod(t,k_off,lpc);
       r_div.divmod(d_c_begin+lpc,p,col);
       lblk_out=(p-d_p_min)*down_per+k_off;
       const unsigned blk=p*down_per+k_off;
       const unsigned lin=blk*R+col;
       const unsigned pay_off=dn_iq4nl?(lin<<4):((lin<<5)|(hp<<4));
       wv=ntBufLoadInt4(wp_view,pay_off);
       sv=slcBufLoadU16(ws_view,lin<<1);
      }
     };
     ld(pair,d_w0,d_s0,lb0);
     ld(pair+512u,d_w1,d_s1,lb1);
     ld(pair+1024u,d_w2,d_s2,lb2);
     ld(pair+1536u,d_w3,d_s3,lb3);
     d_lb0123=(lb0&0xFFu)|((lb1&0xFFu)<<8)|((lb2&0xFFu)<<16)|((lb3&0xFFu)<<24);
    }
    if(a.norm.extent.liveRows)
     compact_active_row=prefixWaveUniform(*prefixAsGlobal(a.norm.extent.liveRows)!=0);
   } else {
    // M5d Split ColDown early prefetch: bid 4..gdim-1 own complete contiguous columns and
    // issue up to 2048 Q8/IQ4_NL down packets (100% on 60 CUs) into registers while bid 0..3 run Norm!
    const unsigned total_parts=prefixWaveUniform(unsigned(a.partitions));
    const unsigned dn_lds_rem=(words>down_blocks*9u)?(words-down_blocks*9u):0u;
    const unsigned dn_col_stride=down_blocks+total_parts;
    const unsigned down_per=(total_parts==16u)?(down_blocks>>4):((total_parts==1u)?down_blocks:(down_blocks/total_parts));
    const bool m5d_ok=FastQ8Only||prefixWaveUniform(
     (a.down_weights.codebook_id==19u||a.down_weights.codebook_id==4u)&&!a.down_weights.mins&&!a.down_weights.emins&&
     R>0u&&total_parts>=1u&&down_blocks>=1u&&(down_per*total_parts==down_blocks)&&dn_lds_rem>=dn_col_stride);
    if(m5d_ok) {
     const unsigned dn_bid=bid-4u;
     const unsigned dn_gdim=gdim-4u;
     d_c_begin=unsigned((std::uint64_t(dn_bid)*R)/dn_gdim);
     const unsigned d_c_end=unsigned((std::uint64_t(dn_bid+1u)*R)/dn_gdim);
     d_cols_all=d_c_end-d_c_begin;
     const unsigned max_panel_dn_cols=(dn_lds_rem>=dn_col_stride*d_cols_all)?d_cols_all:(dn_lds_rem/dn_col_stride);
     const unsigned d_first_cols=unsigned(fullHCMin(d_cols_all,max_panel_dn_cols));
     const unsigned d_first_tasks=down_blocks*d_first_cols;
     const bool dn_iq4nl_early=AllowIQ4NLHC?prefixWaveUniform(a.down_weights.codebook_id==4u):false;
     if(d_first_cols>0u&&!dn_iq4nl_early) {
      did_early_prefetch=true;
      const unsigned pair=tid>>1,hp=tid&1u;
      const std::uint8_t* wp=prefixWaveUniform(a.down_weights.payload);
      const unsigned short* ws=prefixWaveUniform(static_cast<const unsigned short*>(a.down_weights.scales));
      const PrefixFastDiv32 col_div=PrefixFastDiv32::make(d_first_cols);
      const auto ld=[&](unsigned t,int4& wv,unsigned short& sv) {
       if(t<d_first_tasks) {
        unsigned blk,lc;
        col_div.divmod(t,blk,lc);
        const std::size_t lin=std::size_t(blk)*R+d_c_begin+lc;
        wv=weightRead<int4>(wp+lin*32u+hp*16u);
        if(hp==0u)sv=weightRead<unsigned short>(ws+lin);
       }
      };
      ld(pair,d_w0,d_s0);
      ld(pair+512u,d_w1,d_s1);
      ld(pair+1024u,d_w2,d_s2);
      ld(pair+1536u,d_w3,d_s3);
     }
    }
   }
  }
  // NoDrainBar1: only bid < 4 wrote global memory before Bar1 (in CompactFastPath, only waves
  // covering tid < quads wrote global memory); bid >= 4 only issued read-only prefetches.
  const unsigned wave_id=prefixWaveUniform(tid>>6);
  const unsigned quad_waves=prefixWaveUniform(((H>>2)+63u)>>6);
  unsigned d0_u=CompactFastPath?((bid<4u&&wave_id<quad_waves)?1u:0u):((bid<4u)?1u:0u);
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("":"+s"(d0_u));
#endif
  grid.syncEx(d0_u!=0u);

  // Phase 2: Injection on bid < 4; Split-P (CompactFastPath) or M5d ColDown on bid >= 4.
  const unsigned total_parts=prefixWaveUniform(unsigned(a.partitions));
  bool selective_b1=false;
  if constexpr (CompactFastPath) {
   const unsigned down_per=down_blocks>>4;
   if(bid<4u) {
    // Phase 2 on bid 0..3: flush deferred 20 KB residual+norm.output writes from Phase 1 registers
    // 100% overlapped with bid 4..59's 2.80 us HC_Down! Injection moves to Phase 3 (zero Bar2 stall!).
    if(__builtin_expect(compact_active_row,1)&&tid<(H>>2)) {
     const auto base=std::size_t(bid)*H;
     if(prefixWaveUniform(prefix.write.residual!=nullptr)) {
      PrefixRawFloat4 ro;
      ro[0]=def_p4.x;ro[1]=def_p4.y;ro[2]=def_p4.z;ro[3]=def_p4.w;
      reinterpret_cast<PrefixGlobalPtr<PrefixRawFloat4>>(prefixAsGlobal(prefix.write.output)+base)[tid]=ro;
     }
     PrefixRawFloat4 no;
     no[0]=def_n4.x;no[1]=def_n4.y;no[2]=def_n4.z;no[3]=def_n4.w;
     reinterpret_cast<PrefixGlobalPtr<PrefixRawFloat4>>(prefixAsGlobal(a.norm.output)+base)[tid]=no;
    }
    selective_b1=true;
   } else if(__builtin_expect(compact_active_row,1)&&d_cols_all>0u) {
    const unsigned pc_begin=d_c_begin;
    const unsigned pc_count=d_cols_all;
    const unsigned d_tasks=down_per*pc_count;
    const unsigned p_min=d_p_min;
    const unsigned p_max=(pc_begin+pc_count-1u)/R;
    const unsigned blk_base=p_min*down_per;
    const unsigned blk_cnt=(p_max-p_min+1u)*down_per;
    if(__builtin_expect(blk_cnt>256u,0))__builtin_trap();
    auto lds_codes4=prefixAsLds<PrefixRawInt4>(dynamic_storage);
    auto lds_scales=arena_lds+blk_cnt*8u;
    auto lds_terms=lds_scales+blk_cnt;
    const auto* g_codes4=reinterpret_cast<const int4*>(prefixWaveUniform(a.input_codes))+blk_base*2u;
    const float* g_scales=prefixWaveUniform(a.input_scales)+blk_base;
    const unsigned num_int4=blk_cnt*2u;
    const unsigned st_total=num_int4+blk_cnt;
    if(__builtin_expect(st_total<=128u,1)) {
     // Stage L2-hot input_codes/scales on waves 14..15 (tid >= 896, which have ZERO Pass 3 d_w3
     // HBM2 prefetches in flight!) so workgroupJoin never stalls behind Pass 3's tail latency.
     if(tid>=896u) {
      const unsigned st=tid-896u;
      if(st<num_int4) {
       const int4 v=weightRead<int4>(g_codes4+st);
       PrefixRawInt4 raw;raw[0]=v.x;raw[1]=v.y;raw[2]=v.z;raw[3]=v.w;
       lds_codes4[st]=raw;
      } else if(st<st_total) {
       lds_scales[st-num_int4]=weightRead<float>(g_scales+(st-num_int4));
      }
     }
    } else {
#pragma unroll 1
     for(unsigned i=tid;i<num_int4;i+=1024u) {
      const int4 v=weightRead<int4>(g_codes4+i);
      PrefixRawInt4 raw;raw[0]=v.x;raw[1]=v.y;raw[2]=v.z;raw[3]=v.w;
      lds_codes4[i]=raw;
     }
#pragma unroll 1
     for(unsigned i=tid;i<blk_cnt;i+=1024u)
      lds_scales[i]=weightRead<float>(g_scales+i);
    }
    const unsigned pair=tid>>1,hp=tid&1u;
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    auto lds_codes4_ro=reinterpret_cast<PrefixLdsPtr<const PrefixRawInt4>>(lds_codes4);
    auto lds_scales_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_scales);
    auto lds_terms_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_terms);
    const bool dn_iq4nl=AllowIQ4NLHC?prefixWaveUniform(a.down_weights.codebook_id==4u):false;
    const auto cons=[&](unsigned t,unsigned lblk,int4 wv,unsigned short sv) {
     if(t<d_tasks) {
      const int4 av=prefixLdsLoadInt4(lds_codes4_ro,lblk*2u+hp);
      if(__builtin_expect(dn_iq4nl,0)) {
       wv.x=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.x),hp);
       wv.y=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.y),hp);
       wv.z=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.z),hp);
       wv.w=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.w),hp);
      }
      int d=0;
      d=rocm_integer_contract::signedDot4(av.x,wv.x,d);
      d=rocm_integer_contract::signedDot4(av.y,wv.y,d);
      d=rocm_integer_contract::signedDot4(av.z,wv.z,d);
      d=rocm_integer_contract::signedDot4(av.w,wv.w,d);
      const int full=prefixPairSumXor1(d);
      if(hp==0u) {
       unsigned sv_u=sv;
#if defined(__HIP_DEVICE_COMPILE__)
       // Anchor v_cvt_f32_f16 after Bar0/workgroupJoin so LLVM never inserts s_waitcnt vmcnt(0) pre-barrier!
       asm volatile("":"+v"(sv_u));
#endif
       const float wf=__half2float(__ushort_as_half(static_cast<unsigned short>(sv_u)));
       lds_terms[t]=device_native_quantised_contract::singleScaleBlock(full,wf,lds_scales_ro[lblk]);
      }
     }
    };
    cons(pair,d_lb0123&0xFFu,d_w0,d_s0);
    cons(pair+512u,(d_lb0123>>8)&0xFFu,d_w1,d_s1);
    cons(pair+1024u,(d_lb0123>>16)&0xFFu,d_w2,d_s2);
    cons(pair+1536u,(d_lb0123>>24)&0xFFu,d_w3,d_s3);
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    if(tid<pc_count) {
     float sum=0.0f;
     unsigned k=0u;
#pragma unroll 1
     for(;k+4u<=down_per;k+=4u) {
      float f0=lds_terms_ro[(k+0u)*pc_count+tid],f1=lds_terms_ro[(k+1u)*pc_count+tid];
      float f2=lds_terms_ro[(k+2u)*pc_count+tid],f3=lds_terms_ro[(k+3u)*pc_count+tid];
#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("":"+v"(f0),"+v"(f1),"+v"(f2),"+v"(f3));
#endif
      sum=device_fp32_contract::add(sum,f0);sum=device_fp32_contract::add(sum,f1);
      sum=device_fp32_contract::add(sum,f2);sum=device_fp32_contract::add(sum,f3);
     }
#pragma unroll 1
     for(;k<down_per;++k)sum=device_fp32_contract::add(sum,lds_terms_ro[k*pc_count+tid]);
     prefixAsGlobal(a.down_partials)[pc_begin+tid]=__fmul_rn(sum,1.0f);
    }
    selective_b1=(pc_count<=128u);
   }
  } else {
   const unsigned dn_lds_rem=(words>down_blocks*9u)?(words-down_blocks*9u):0u;
   const unsigned dn_col_stride=down_blocks+total_parts;
   const unsigned down_per=(total_parts==16u)?(down_blocks>>4):((total_parts==1u)?down_blocks:(down_blocks/total_parts));
   const bool m5d_down=FastQ8Only||prefixWaveUniform(
    (a.down_weights.codebook_id==19u||a.down_weights.codebook_id==4u)&&!a.down_weights.mins&&!a.down_weights.emins&&
    R>0u&&total_parts>=1u&&down_blocks>=1u&&(down_per*total_parts==down_blocks)&&dn_lds_rem>=dn_col_stride);
   if constexpr (FastQ8Only) {
    const bool ok=prefixWaveUniform(
     (a.down_weights.codebook_id==19u||a.down_weights.codebook_id==4u)&&!a.down_weights.mins&&!a.down_weights.emins&&
     R>0u&&total_parts>=1u&&down_blocks>=1u&&(down_per*total_parts==down_blocks)&&dn_lds_rem>=dn_col_stride);
    if(__builtin_expect(!ok,0))__builtin_trap();
   }
   if(m5d_down) {
   if(bid<4u) {
    if(a.injection.weights&&a.injection.rows.activeRows()!=0)injection<false>(a,arena);
   }
   const bool split_down=prefixWaveUniform(gdim>4u);
   if(!split_down||bid>=4u) {
    if(!split_down) {
     d_c_begin=unsigned((std::uint64_t(bid)*R)/gdim);
     const unsigned d_c_end=unsigned((std::uint64_t(bid+1u)*R)/gdim);
     d_cols_all=d_c_end-d_c_begin;
    }
    if(d_cols_all>0u) {
     auto lds_codes4=prefixAsLds<PrefixRawInt4>(dynamic_storage);
     auto lds_scales=arena_lds+down_blocks*8u;
     auto lds_terms=lds_scales+down_blocks;
     const auto* g_codes4=reinterpret_cast<const int4*>(prefixWaveUniform(a.input_codes));
     const float* g_scales=prefixWaveUniform(a.input_scales);
     const unsigned num_int4=down_blocks*2u;
     for(unsigned i=tid;i<num_int4;i+=1024u) {
      const int4 v=weightRead<int4>(g_codes4+i);
      PrefixRawInt4 raw;raw[0]=v.x;raw[1]=v.y;raw[2]=v.z;raw[3]=v.w;
      lds_codes4[i]=raw;
     }
     for(unsigned i=tid;i<down_blocks;i+=1024u)
      lds_scales[i]=weightRead<float>(g_scales+i);
     workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
     auto lds_codes4_ro=reinterpret_cast<PrefixLdsPtr<const PrefixRawInt4>>(lds_codes4);
     auto lds_scales_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_scales);
     auto lds_terms_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_terms);
     const unsigned pair=tid>>1,hp=tid&1u;
     const bool dn_iq4nl=AllowIQ4NLHC?prefixWaveUniform(a.down_weights.codebook_id==4u):false;
     const unsigned max_panel_dn_cols=(dn_lds_rem>=dn_col_stride*d_cols_all)?d_cols_all:(dn_lds_rem/dn_col_stride);
     const std::uint8_t* wp=prefixWaveUniform(a.down_weights.payload);
     const unsigned short* ws=prefixWaveUniform(static_cast<const unsigned short*>(a.down_weights.scales));
     const auto run_down_panel=[&](unsigned c_off) {
      const unsigned d_cols=unsigned(fullHCMin(max_panel_dn_cols,d_cols_all-c_off));
      const unsigned d_tasks=down_blocks*d_cols;
      const unsigned c_base=d_c_begin+c_off;
      const PrefixFastDiv32 col_div=PrefixFastDiv32::make(d_cols);
      const auto cons_q8=[&](unsigned t,int4 wv,unsigned short sv) {
       if(t<d_tasks) {
        unsigned blk,lc;
        col_div.divmod(t,blk,lc);
        const int4 av=prefixLdsLoadInt4(lds_codes4_ro,blk*2u+hp);
        int d=0;
        d=rocm_integer_contract::signedDot4(av.x,wv.x,d);
        d=rocm_integer_contract::signedDot4(av.y,wv.y,d);
        d=rocm_integer_contract::signedDot4(av.z,wv.z,d);
        d=rocm_integer_contract::signedDot4(av.w,wv.w,d);
        const int full=d+__shfl_xor(d,1,64);
        if(hp==0u) {
         const float wf=__half2float(__ushort_as_half(sv));
         lds_terms[t]=device_native_quantised_contract::singleScaleBlock(full,wf,lds_scales_ro[blk]);
        }
       }
      };
      unsigned tail_start=0u;
      if(__builtin_expect(did_early_prefetch&&c_off==0u,1)) {
       cons_q8(pair,d_w0,d_s0);
       cons_q8(pair+512u,d_w1,d_s1);
       cons_q8(pair+1024u,d_w2,d_s2);
       cons_q8(pair+1536u,d_w3,d_s3);
       tail_start=2048u;
      }
      if(__builtin_expect(tail_start<d_tasks,0)) {
#pragma unroll 1
       for(unsigned t=pair+tail_start;t<d_tasks;t+=512u) {
        unsigned blk,lc;
        col_div.divmod(t,blk,lc);
        const std::size_t lin=std::size_t(blk)*R+c_base+lc;
        const unsigned short sv=(hp==0u)?weightRead<unsigned short>(ws+lin):0u;
        const int4 av=prefixLdsLoadInt4(lds_codes4_ro,blk*2u+hp);
        int d=0;
        if(__builtin_expect(dn_iq4nl,0)) {
         const int4 raw=weightRead<int4>(wp+lin*16u);
         d=rocm_integer_contract::signedDot4(av.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.x),hp),d);
         d=rocm_integer_contract::signedDot4(av.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.y),hp),d);
         d=rocm_integer_contract::signedDot4(av.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.z),hp),d);
         d=rocm_integer_contract::signedDot4(av.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.w),hp),d);
        } else {
         const int4 wv=weightRead<int4>(wp+lin*32u+hp*16u);
         d=rocm_integer_contract::signedDot4(av.x,wv.x,d);
         d=rocm_integer_contract::signedDot4(av.y,wv.y,d);
         d=rocm_integer_contract::signedDot4(av.z,wv.z,d);
         d=rocm_integer_contract::signedDot4(av.w,wv.w,d);
        }
        const int full=d+__shfl_xor(d,1,64);
        if(hp==0u) {
         const float wf=__half2float(__ushort_as_half(sv));
         lds_terms[t]=device_native_quantised_contract::singleScaleBlock(full,wf,lds_scales_ro[blk]);
        }
       }
      }
      workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
      if(__builtin_expect(total_parts==16u&&d_cols<=64u,1)) {
       if(tid<16u*d_cols) {
        const unsigned lc=tid>>4;
        const unsigned part=tid&15u;
        const unsigned b0=part*down_per;
        float sum=0.0f;
        unsigned k=0u;
#pragma unroll 1
        for(;k+4u<=down_per;k+=4u) {
         float f0=lds_terms_ro[(b0+k+0u)*d_cols+lc];
         float f1=lds_terms_ro[(b0+k+1u)*d_cols+lc];
         float f2=lds_terms_ro[(b0+k+2u)*d_cols+lc];
         float f3=lds_terms_ro[(b0+k+3u)*d_cols+lc];
#if defined(__HIP_DEVICE_COMPILE__)
         asm volatile("":"+v"(f0),"+v"(f1),"+v"(f2),"+v"(f3));
#endif
         sum=device_fp32_contract::add(sum,f0);sum=device_fp32_contract::add(sum,f1);
         sum=device_fp32_contract::add(sum,f2);sum=device_fp32_contract::add(sum,f3);
        }
        for(;k<down_per;++k)sum=device_fp32_contract::add(sum,lds_terms_ro[(b0+k)*d_cols+lc]);
        const float pval=__fmul_rn(sum,1.0f);
        float raw=0.0f;
#pragma unroll
        for(int p=0;p<16;++p)raw=device_fp32_contract::add(raw,__shfl(pval,p,16));
        if(part==0u)prefixAsGlobal(a.raw_down)[c_base+lc]=raw;
       }
      } else {
       auto lds_parts=lds_terms+d_tasks;
       const unsigned total_part_cols=total_parts*d_cols;
       for(unsigned pt=tid;pt<total_part_cols;pt+=1024u) {
        unsigned part,lc;
        col_div.divmod(pt,part,lc);
        const unsigned b0=part*down_per;
        float sum=0.0f;
        unsigned k=0u;
#pragma unroll 1
        for(;k+4u<=down_per;k+=4u) {
         float f0=lds_terms_ro[(b0+k+0u)*d_cols+lc];
         float f1=lds_terms_ro[(b0+k+1u)*d_cols+lc];
         float f2=lds_terms_ro[(b0+k+2u)*d_cols+lc];
         float f3=lds_terms_ro[(b0+k+3u)*d_cols+lc];
#if defined(__HIP_DEVICE_COMPILE__)
         asm volatile("":"+v"(f0),"+v"(f1),"+v"(f2),"+v"(f3));
#endif
         sum=device_fp32_contract::add(sum,f0);sum=device_fp32_contract::add(sum,f1);
         sum=device_fp32_contract::add(sum,f2);sum=device_fp32_contract::add(sum,f3);
        }
        for(;k<down_per;++k)sum=device_fp32_contract::add(sum,lds_terms_ro[(b0+k)*d_cols+lc]);
        lds_parts[pt]=__fmul_rn(sum,1.0f);
       }
       workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
       if(tid<d_cols) {
        auto lp_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_parts);
        float raw=0.0f;
        if(total_parts==1u) {
         raw=lp_ro[tid];
        } else {
         unsigned p=0u;
#pragma unroll 1
         for(;p+4u<=total_parts;p+=4u) {
          float v0=lp_ro[(p+0u)*d_cols+tid],v1=lp_ro[(p+1u)*d_cols+tid];
          float v2=lp_ro[(p+2u)*d_cols+tid],v3=lp_ro[(p+3u)*d_cols+tid];
#if defined(__HIP_DEVICE_COMPILE__)
          asm volatile("":"+v"(v0),"+v"(v1),"+v"(v2),"+v"(v3));
#endif
          raw=device_fp32_contract::add(raw,v0);raw=device_fp32_contract::add(raw,v1);
          raw=device_fp32_contract::add(raw,v2);raw=device_fp32_contract::add(raw,v3);
         }
         for(;p<total_parts;++p)raw=device_fp32_contract::add(raw,lp_ro[p*d_cols+tid]);
        }
        prefixAsGlobal(a.raw_down)[c_base+tid]=raw;
       }
      }
     };
#pragma unroll 1
     for(unsigned c_off=0u;c_off<d_cols_all;c_off+=max_panel_dn_cols) {
      run_down_panel(c_off);
      if(c_off+max_panel_dn_cols<d_cols_all)workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
     }
    }
   }
   } else if constexpr (!FastQ8Only) {
    if(bid<4u&&a.injection.weights&&a.injection.rows.activeRows()!=0)injection<false>(a,arena);
    const auto slow_owner=fullHCDownOwnership(bid,gdim,R);
    DownPanel slow_panel{};
    if(slow_owner.columns)slow_panel=downPanel(a,slow_owner.columns,words);
    down(a,slow_owner,slow_panel,Packet{},Packet{},false,arena,words);
   }
  }
  unsigned d1_u=CompactFastPath
   ?((bid<4u)?((wave_id<quad_waves)?1u:0u):(selective_b1?((wave_id<2u)?1u:0u):1u))
   :(selective_b1?((bid<4u)?((wave_id==0u)?1u:0u):((wave_id<2u)?1u:0u)):1u);
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("":"+s"(d1_u));
#endif
  grid.syncEx(d1_u!=0u); // All down_partials/raw_down AND norm.output/write.output ready before Phase 3!
 }

 // Phase 3: Injection on bid 0..3 overlapped with 56-CTA PairUp + CoalNV Mix on bid 4..gdim-1!
 if constexpr (CompactFastPath) {
  const unsigned up_groups=prefixWaveUniform(unsigned(a.up.weights.blocks_per_row));
  unsigned up_first=0u,up_end=0u;
  if(bid>=4u)
   prefixPartitionRangeCompact(bid-4u,H,gdim-4u,up_first,up_end);
  const unsigned up_n=up_end-up_first;
  const unsigned up_cols=4u*up_n;
  const unsigned up_tasks=up_groups*up_cols;

  if(bid<4u) {
   // Injection owns its own independent row authority (a.injection.rows), matching
   // the non-compact path even when norm.extent.liveRows == 0.
   if(a.injection.weights&&a.injection.rows.activeRows()!=0)
    prefixCompactInjection256(a,arena);
  } else if(__builtin_expect(compact_active_row,1)) {
   // Wave-rebalanced overlap on 56 HC_Up CTAs (45..46 cols/CTA -> <=1840 tasks, 100% 4-burst!):
   // - Waves 0..5 own Pass 3 of PairUp (t=pair+1536) and hit ld_pair at cycle 0.
   // - Waves 6..8 (disjoint from Pass 3 and publication) load L2-hot norm.output -> lds_nv BEFORE ld_pair.
   // - Waves 11..15 (disjoint from Pass 3) load L2-hot down_partials[0..15] and fold raw_val BEFORE ld_pair,
   //   so dp0..dpf retire BEFORE cold HBM2 PairUp loads issue, leaving ZERO vmcnt dependency when
   //   hc_down_publication::publish(raw_val, ...) runs 100% overlapped with up_w0..w3 HBM2 return!
   auto lds_p=arena_lds;
   auto lds_q=lds_p+up_tasks;
   auto lds_nv=lds_q+up_tasks;
   const unsigned pair=tid>>1,hp=tid&1u;
   const unsigned up_n_tot=4u*H;
   const PrefixFastDiv32 div_n=PrefixFastDiv32::make(up_n);

   const unsigned pub_base=prefixWaveUniform((R<=320u)?704u:0u);
   const bool is_pub=(tid>=pub_base&&tid<pub_base+R);
   const unsigned pub_tid=tid-pub_base;
   float raw_val=0.0f;
   if(is_pub) {
    const float* dp=prefixWaveUniform(a.down_partials)+pub_tid;
    const float dp0=weightRead<float>(dp+0u*R),dp1=weightRead<float>(dp+1u*R);
    const float dp2=weightRead<float>(dp+2u*R),dp3=weightRead<float>(dp+3u*R);
    const float dp4=weightRead<float>(dp+4u*R),dp5=weightRead<float>(dp+5u*R);
    const float dp6=weightRead<float>(dp+6u*R),dp7=weightRead<float>(dp+7u*R);
    const float dp8=weightRead<float>(dp+8u*R),dp9=weightRead<float>(dp+9u*R);
    const float dpa=weightRead<float>(dp+10u*R),dpb=weightRead<float>(dp+11u*R);
    const float dpc=weightRead<float>(dp+12u*R),dpd=weightRead<float>(dp+13u*R);
    const float dpe=weightRead<float>(dp+14u*R),dpf=weightRead<float>(dp+15u*R);
    raw_val=device_fp32_contract::add(raw_val,dp0);raw_val=device_fp32_contract::add(raw_val,dp1);
    raw_val=device_fp32_contract::add(raw_val,dp2);raw_val=device_fp32_contract::add(raw_val,dp3);
    raw_val=device_fp32_contract::add(raw_val,dp4);raw_val=device_fp32_contract::add(raw_val,dp5);
    raw_val=device_fp32_contract::add(raw_val,dp6);raw_val=device_fp32_contract::add(raw_val,dp7);
    raw_val=device_fp32_contract::add(raw_val,dp8);raw_val=device_fp32_contract::add(raw_val,dp9);
    raw_val=device_fp32_contract::add(raw_val,dpa);raw_val=device_fp32_contract::add(raw_val,dpb);
    raw_val=device_fp32_contract::add(raw_val,dpc);raw_val=device_fp32_contract::add(raw_val,dpd);
    raw_val=device_fp32_contract::add(raw_val,dpe);raw_val=device_fp32_contract::add(raw_val,dpf);
    if(bid==4u)prefixAsGlobal(a.raw_down)[pub_tid]=raw_val;
   }

   const unsigned nv_base=prefixWaveUniform((up_cols<=320u)?384u:0u);
   if(tid>=nv_base&&tid<nv_base+up_cols) {
    const unsigned nv_i=tid-nv_base;
    unsigned br_c=0u,ch_c=0u;
    div_n.divmod(nv_i,br_c,ch_c);
    lds_nv[nv_i]=weightRead<float>(a.norm.output+(br_c*H+up_first+ch_c));
   }

   int4 up_w0{},up_w1{};
   unsigned short up_s0=0u,up_s1=0u;
   unsigned up_b01=0u;
   const bool up_iq4nl=AllowIQ4NLHC?prefixWaveUniform(a.up.weights.codebook_id==4u):false;
   const std::uint8_t* w_pay=prefixWaveUniform(a.up.weights.payload);
   const std::uint8_t* w_sc_bytes=reinterpret_cast<const std::uint8_t*>(prefixWaveUniform(a.up.weights.scales));
   const auto w_pay_view=makeSlcBufferView(w_pay);
   const auto w_sc_view=makeSlcBufferView(w_sc_bytes);
   unsigned b0=0u,b1=0u;
   const auto ld_pair_u=[&](unsigned t,int4& wv,unsigned short& sv,unsigned& blk_out) {
    unsigned q=0u,ch=0u;
    div_n.divmod(t,q,ch);
    blk_out=q>>2;
    const unsigned lin=blk_out*up_n_tot+(q&3u)*H+up_first+ch;
    const unsigned pay_off=up_iq4nl?(lin<<4):((lin<<5)|(hp<<4));
    wv=ntBufLoadInt4(w_pay_view,pay_off);
    // L1-cached slc-only scale read: adjacent even/odd lanes share the exact same uint16_t address
    // and 32 pairs coalesce into 1 single 64B L1 cache line while bypassing L2!
    sv=slcBufLoadU16(w_sc_view,lin<<1);
   };
   const auto ld_pair_clamped=[&](unsigned t,int4& wv,unsigned short& sv,unsigned& blk_out) {
    ld_pair_u((t<up_tasks)?t:0u,wv,sv,blk_out);
   };
   // Prefetch ONLY Passes 0 & 1 (4 VMEM/wave x 4 waves/SIMD = 16 exact VMEM FIFO fit, zero overflow!)
   // branch-free before workgroupJoin, then software-pipeline Passes 2 & 3 after workgroupJoin.
   const bool full_3pass=prefixWaveUniform(up_tasks>=1536u);
   if(up_tasks>0u) {
    ld_pair_clamped(pair,up_w0,up_s0,b0);
    ld_pair_clamped(pair+512u,up_w1,up_s1,b1);
   }
   up_b01=(b0&0xFFu)|((b1&0xFFu)<<8);

   if(is_pub) {
    prefixCompactHCDownPublish(raw_val,local,pub_tid);
   }
   workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
   auto p_codes4=prefixAsLds<const PrefixRawInt4>(local.primary);
   auto r_codes4=prefixAsLds<const PrefixRawInt4>(local.residual);
   auto p_scales=prefixAsLds<const float>(local.primary_scales);
   auto r_scales=prefixAsLds<const float>(local.residual_scales);
   const auto cons_pair_u=[&](unsigned t,unsigned blk,int4 wv,unsigned short sb) {
    const int4 pa=prefixLdsLoadInt4(p_codes4,blk*2u+hp);
    const int4 ra=prefixLdsLoadInt4(r_codes4,blk*2u+hp);
    if(__builtin_expect(up_iq4nl,0)) {
     wv.x=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.x),hp);
     wv.y=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.y),hp);
     wv.z=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.z),hp);
     wv.w=hc_short_k_native::decodeIQ4NLHalfWord(unsigned(wv.w),hp);
    }
    int dp=0,dq=0;
    dp=rocm_integer_contract::signedDot4(pa.x,wv.x,dp);
    dq=rocm_integer_contract::signedDot4(ra.x,wv.x,dq);
    dp=rocm_integer_contract::signedDot4(pa.y,wv.y,dp);
    dq=rocm_integer_contract::signedDot4(ra.y,wv.y,dq);
    dp=rocm_integer_contract::signedDot4(pa.z,wv.z,dp);
    dq=rocm_integer_contract::signedDot4(ra.z,wv.z,dq);
    dp=rocm_integer_contract::signedDot4(pa.w,wv.w,dp);
    dq=rocm_integer_contract::signedDot4(ra.w,wv.w,dq);
    const int dp_full=prefixPairSumXor1(dp);
    const int dq_full=prefixPairSumXor1(dq);
    if(hp==0u) {
     unsigned sb_u=sb;
#if defined(__HIP_DEVICE_COMPILE__)
     // Anchor v_cvt_f32_f16 after workgroupJoin so LLVM never inserts s_waitcnt vmcnt(0) pre-barrier!
     asm volatile("":"+v"(sb_u));
#endif
     const float ps=p_scales[blk];
     const float rs=r_scales[blk];
     const float ws=__half2float(__ushort_as_half(static_cast<unsigned short>(sb_u)));
     lds_p[t]=device_native_quantised_contract::singleScaleBlock(dp_full,ws,ps);
     lds_q[t]=device_native_quantised_contract::singleScaleBlock(dq_full,ws,rs);
    }
   };
   if(__builtin_expect(full_3pass,1)) {
    unsigned b2=0u,b3=0u;
    int4 up_w2{};
    unsigned short up_s2=0u;
    ld_pair_u(pair+1024u,up_w2,up_s2,b2);
    cons_pair_u(pair,up_b01&0xFFu,up_w0,up_s0);
    const bool has_p3=(pair+1536u<up_tasks);
    if(has_p3)ld_pair_u(pair+1536u,up_w0,up_s0,b3);
    cons_pair_u(pair+512u,(up_b01>>8)&0xFFu,up_w1,up_s1);
    cons_pair_u(pair+1024u,b2,up_w2,up_s2);
    if(has_p3)cons_pair_u(pair+1536u,b3,up_w0,up_s0);
   } else {
#pragma unroll 1
    for(unsigned t=pair;t<up_tasks;t+=512u) {
     unsigned bt=0u;
     ld_pair_u(t,up_w0,up_s0,bt);
     cons_pair_u(t,bt,up_w0,up_s0);
    }
   }
   if(__builtin_expect(bid==4u,0)) {
    if(tid<R) {
     prefixAsGlobal(a.publication.primary)[tid]=local.primary[tid];
     prefixAsGlobal(a.publication.residual)[tid]=local.residual[tid];
    }
    if(tid<(R>>5)) {
     prefixAsGlobal(a.publication.primaryScales)[tid]=local.primary_scales[tid];
     prefixAsGlobal(a.publication.residualScales)[tid]=local.residual_scales[tid];
    }
   }
   workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
   auto lds_p_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_p);
   auto lds_q_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_q);
   auto lds_nv_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_nv);
   const unsigned ch=tid>>2,br=tid&3u;
   const bool live_col=(tid<up_cols);
   float sig=0.0f,nv=0.0f;
   if(live_col) {
    const unsigned col_idx=br*up_n+ch;
    nv=lds_nv_ro[col_idx];
    float p=0.0f,q=0.0f;
    if(__builtin_expect(up_groups==10u,1)) {
     const float p0=lds_p_ro[0u*up_cols+col_idx],q0=lds_q_ro[0u*up_cols+col_idx];
     const float p1=lds_p_ro[1u*up_cols+col_idx],q1=lds_q_ro[1u*up_cols+col_idx];
     const float p2=lds_p_ro[2u*up_cols+col_idx],q2=lds_q_ro[2u*up_cols+col_idx];
     const float p3=lds_p_ro[3u*up_cols+col_idx],q3=lds_q_ro[3u*up_cols+col_idx];
     const float p4=lds_p_ro[4u*up_cols+col_idx],q4=lds_q_ro[4u*up_cols+col_idx];
     const float p5=lds_p_ro[5u*up_cols+col_idx],q5=lds_q_ro[5u*up_cols+col_idx];
     const float p6=lds_p_ro[6u*up_cols+col_idx],q6=lds_q_ro[6u*up_cols+col_idx];
     const float p7=lds_p_ro[7u*up_cols+col_idx],q7=lds_q_ro[7u*up_cols+col_idx];
     const float p8=lds_p_ro[8u*up_cols+col_idx],q8=lds_q_ro[8u*up_cols+col_idx];
     const float p9=lds_p_ro[9u*up_cols+col_idx],q9=lds_q_ro[9u*up_cols+col_idx];
     p=device_fp32_contract::add(p,p0);p=device_fp32_contract::add(p,p1);
     p=device_fp32_contract::add(p,p2);p=device_fp32_contract::add(p,p3);
     p=device_fp32_contract::add(p,p4);p=device_fp32_contract::add(p,p5);
     p=device_fp32_contract::add(p,p6);p=device_fp32_contract::add(p,p7);
     p=device_fp32_contract::add(p,p8);p=device_fp32_contract::add(p,p9);
     q=device_fp32_contract::add(q,q0);q=device_fp32_contract::add(q,q1);
     q=device_fp32_contract::add(q,q2);q=device_fp32_contract::add(q,q3);
     q=device_fp32_contract::add(q,q4);q=device_fp32_contract::add(q,q5);
     q=device_fp32_contract::add(q,q6);q=device_fp32_contract::add(q,q7);
     q=device_fp32_contract::add(q,q8);q=device_fp32_contract::add(q,q9);
    } else {
     unsigned b=0u;
#pragma unroll 1
     for(;b+4u<=up_groups;b+=4u) {
      float p0=lds_p_ro[(b+0u)*up_cols+col_idx],p1=lds_p_ro[(b+1u)*up_cols+col_idx];
      float p2=lds_p_ro[(b+2u)*up_cols+col_idx],p3=lds_p_ro[(b+3u)*up_cols+col_idx];
      float q0=lds_q_ro[(b+0u)*up_cols+col_idx],q1=lds_q_ro[(b+1u)*up_cols+col_idx];
      float q2=lds_q_ro[(b+2u)*up_cols+col_idx],q3=lds_q_ro[(b+3u)*up_cols+col_idx];
#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("":"+v"(p0),"+v"(p1),"+v"(p2),"+v"(p3),"+v"(q0),"+v"(q1),"+v"(q2),"+v"(q3));
#endif
      p=device_fp32_contract::add(p,p0);p=device_fp32_contract::add(p,p1);
      p=device_fp32_contract::add(p,p2);p=device_fp32_contract::add(p,p3);
      q=device_fp32_contract::add(q,q0);q=device_fp32_contract::add(q,q1);
      q=device_fp32_contract::add(q,q2);q=device_fp32_contract::add(q,q3);
     }
#pragma unroll 1
     for(;b<up_groups;++b) {
      const unsigned idx=b*up_cols+col_idx;
      p=device_fp32_contract::add(p,lds_p_ro[idx]);
      q=device_fp32_contract::add(q,lds_q_ro[idx]);
     }
    }
    sig=1.0f/(1.0f+expf(-device_fp32_contract::add(p,q)));
   }
   const float sg1=prefixQuadLane<1>(sig),n1=prefixQuadLane<1>(nv);
   const float sg2=prefixQuadLane<2>(sig),n2=prefixQuadLane<2>(nv);
   const float sg3=prefixQuadLane<3>(sig),n3=prefixQuadLane<3>(nv);
   if(live_col&&br==0u) {
    float mixed=0.0f;
    mixed=fmaf(sig,nv,mixed);
    mixed=fmaf(sg1,n1,mixed);
    mixed=fmaf(sg2,n2,mixed);
    mixed=fmaf(sg3,n3,mixed);
    prefixAsGlobal(a.mixed)[up_first+ch]=mixed*0.25f;
   }
  }
  const unsigned w2_id=prefixWaveUniform(tid>>6);
  const unsigned up_waves=prefixWaveUniform((up_cols+63u)>>6);
  unsigned d2_u=(bid<4u)?((w2_id==0u)?1u:0u):((bid==4u)?1u:((up_cols<=320u)?((w2_id<up_waves)?1u:0u):1u));
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("":"+s"(d2_u));
#endif
  grid.syncEx(d2_u!=0u);
 } else {
  const bool publish=prefixWaveUniform(a.publication.rows.activeRows()!=0);
  const bool up_active=prefixWaveUniform(
   (a.up.rows.countOwner()==a.publication.rows.countOwner())?publish:(a.up.rows.activeRows()!=0));
  const unsigned up_groups=prefixWaveUniform(unsigned(a.up.weights.blocks_per_row));
  const unsigned up_first=unsigned((std::uint64_t(bid)*H)/gdim);
  const unsigned up_end=unsigned((std::uint64_t(bid+1u)*H)/gdim);
  const unsigned up_n_all=up_end-up_first;
  const bool up_iq4nl=AllowIQ4NLHC?prefixWaveUniform(a.up.weights.codebook_id==4u):false;
  const bool up_q8_ok=up_active&&(FastQ8Only?prefixWaveUniform(H>0u&&up_groups>0u&&up_n_all>0u&&words>=8u*up_groups)
   :prefixWaveUniform(
    (a.up.weights.codebook_id==19u||a.up.weights.codebook_id==4u)&&!a.up.weights.mins&&!a.up.weights.emins&&
    H>0u&&up_groups>0u&&up_n_all>0u&&words>=8u*up_groups));
  const unsigned max_up_panel_ch=up_q8_ok
   ?prefixWaveUniform(unsigned(fullHCMin(256u,(words>=8u*up_groups*up_n_all)?up_n_all:fullHCMax(1u,words/(8u*up_groups)))))
   :0u;
  const unsigned up_first_n=up_q8_ok?unsigned(fullHCMin(up_n_all,max_up_panel_ch)):0u;
  const unsigned up_first_cols=4u*up_first_n;
  const unsigned up_first_tasks=up_groups*up_first_cols;

  float raw_val=0.0f;
  if(tid<R)raw_val=weightRead<float>(a.raw_down+tid);

  if(tid<R) {
   if(__builtin_expect(publish,1)) {
    auto output=a.publication;
    output.activated=local.activated;output.primary=local.primary;output.residual=local.residual;
    output.primaryScales=local.primary_scales;output.residualScales=local.residual_scales;
    hc_down_publication::publish(raw_val,output,tid,
     hc_down_publication::NativePositiveHalfScalePublication{});
   } else {local.primary[tid]=a.up.primary[tid];local.residual[tid]=a.up.residual[tid];}
  }
  if(__builtin_expect(!publish&&tid<(R>>5),0)) {
   local.primary_scales[tid]=a.up.primaryScales[tid];
   local.residual_scales[tid]=a.up.residualScales[tid];
  }

  int4 up_lo0{},up_hi0{},up_lo1{},up_hi1{};
  unsigned short up_s0=0u,up_s1=0u;
  unsigned up_b01=0u;
  if(up_q8_ok&&!up_iq4nl) {
   const unsigned up_n_tot=4u*H;
   const PrefixFastDiv32 div_n=PrefixFastDiv32::make(up_first_n);
   const std::uint8_t* w_pay=prefixWaveUniform(a.up.weights.payload);
   const unsigned short* w_sc=prefixWaveUniform(static_cast<const unsigned short*>(a.up.weights.scales));
   unsigned b0=0u,b1=0u;
   const auto ld_up=[&](unsigned t,int4& lo,int4& hi,unsigned short& sv,unsigned& blk_out) {
    if(t<up_first_tasks) {
     unsigned q=0u,ch=0u;
     div_n.divmod(t,q,ch);
     blk_out=q>>2;
     const std::size_t lin=std::size_t(blk_out)*up_n_tot+std::size_t(q&3u)*H+up_first+ch;
     lo=weightRead<int4>(w_pay+lin*32u);
     hi=weightRead<int4>(w_pay+lin*32u+16u);
     sv=weightRead<unsigned short>(w_sc+lin);
    }
   };
   ld_up(tid,up_lo0,up_hi0,up_s0,b0);
   ld_up(tid+1024u,up_lo1,up_hi1,up_s1,b1);
   up_b01=(b0&0xFFFFu)|(b1<<16);
  }
  workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
  if(__builtin_expect(publish&&bid==0u,0)) {
   if(tid<R){
    prefixAsGlobal(a.publication.primary)[tid]=local.primary[tid];
    prefixAsGlobal(a.publication.residual)[tid]=local.residual[tid];
   }
   if(tid<(R>>5)){
    prefixAsGlobal(a.publication.primaryScales)[tid]=local.primary_scales[tid];
    prefixAsGlobal(a.publication.residualScales)[tid]=local.residual_scales[tid];
   }
  }
  if(__builtin_expect(up_active,1)) {
   if(up_q8_ok) {
    const unsigned up_n_tot=4u*H;
    const std::uint8_t* w_pay=prefixWaveUniform(a.up.weights.payload);
    const unsigned short* w_sc=prefixWaveUniform(static_cast<const unsigned short*>(a.up.weights.scales));
    auto p_codes4=prefixAsLds<const PrefixRawInt4>(local.primary);
    auto r_codes4=prefixAsLds<const PrefixRawInt4>(local.residual);
    auto p_scales=prefixAsLds<const float>(local.primary_scales);
    auto r_scales=prefixAsLds<const float>(local.residual_scales);
    if(!up_iq4nl) {
     auto lds_p0=arena_lds;
     auto lds_q0=lds_p0+up_first_tasks;
     const auto cons0=[&](unsigned t,unsigned blk,int4 lo,int4 hi,unsigned short sb) {
      if(t<up_first_tasks) {
       int dp=0,dq=0;
       {
        const int4 pa0=prefixLdsLoadInt4(p_codes4,blk*2u);
        dp=rocm_integer_contract::signedDot4(pa0.x,lo.x,dp);
        dp=rocm_integer_contract::signedDot4(pa0.y,lo.y,dp);
        dp=rocm_integer_contract::signedDot4(pa0.z,lo.z,dp);
        dp=rocm_integer_contract::signedDot4(pa0.w,lo.w,dp);
        const int4 pa1=prefixLdsLoadInt4(p_codes4,blk*2u+1u);
        dp=rocm_integer_contract::signedDot4(pa1.x,hi.x,dp);
        dp=rocm_integer_contract::signedDot4(pa1.y,hi.y,dp);
        dp=rocm_integer_contract::signedDot4(pa1.z,hi.z,dp);
        dp=rocm_integer_contract::signedDot4(pa1.w,hi.w,dp);
       }
       {
        const int4 ra0=prefixLdsLoadInt4(r_codes4,blk*2u);
        dq=rocm_integer_contract::signedDot4(ra0.x,lo.x,dq);
        dq=rocm_integer_contract::signedDot4(ra0.y,lo.y,dq);
        dq=rocm_integer_contract::signedDot4(ra0.z,lo.z,dq);
        dq=rocm_integer_contract::signedDot4(ra0.w,lo.w,dq);
        const int4 ra1=prefixLdsLoadInt4(r_codes4,blk*2u+1u);
        dq=rocm_integer_contract::signedDot4(ra1.x,hi.x,dq);
        dq=rocm_integer_contract::signedDot4(ra1.y,hi.y,dq);
        dq=rocm_integer_contract::signedDot4(ra1.z,hi.z,dq);
        dq=rocm_integer_contract::signedDot4(ra1.w,hi.w,dq);
       }
       const float ws=__half2float(__ushort_as_half(sb));
       lds_p0[t]=device_native_quantised_contract::singleScaleBlock(dp,ws,p_scales[blk]);
       lds_q0[t]=device_native_quantised_contract::singleScaleBlock(dq,ws,r_scales[blk]);
      }
     };
     cons0(tid,up_b01&0xFFFFu,up_lo0,up_hi0,up_s0);
     cons0(tid+1024u,up_b01>>16,up_lo1,up_hi1,up_s1);
    }
    const auto run_up_panel=[&](unsigned ch_off) {
     const unsigned up_n=unsigned(fullHCMin(max_up_panel_ch,up_n_all-ch_off));
     const unsigned ch_begin=up_first+ch_off;
     const unsigned up_cols=4u*up_n;
     const unsigned up_tasks=up_groups*up_cols;
     auto lds_p=arena_lds;
     auto lds_q=lds_p+up_tasks;
     auto lds_p_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_p);
     auto lds_q_ro=reinterpret_cast<PrefixLdsPtr<const float>>(lds_q);
     const unsigned tail_start=(ch_off==0u&&!up_iq4nl)?2048u:0u;
     const PrefixFastDiv32 div_n=PrefixFastDiv32::make(up_n);
     if(__builtin_expect(tail_start<up_tasks,0)) {
#pragma unroll 1
      for(unsigned t=tid+tail_start;t<up_tasks;t+=1024u) {
       unsigned q,ch;
       div_n.divmod(t,q,ch);
       const unsigned blk=q>>2;
       const std::size_t lin=std::size_t(blk)*up_n_tot+std::size_t(q&3u)*H+ch_begin+ch;
       const unsigned short sb=weightRead<unsigned short>(w_sc+lin);
       int dp=0,dq=0;
       if(__builtin_expect(up_iq4nl,0)) {
        const int4 raw=weightRead<int4>(w_pay+lin*16u);
        {
         const int4 pa0=prefixLdsLoadInt4(p_codes4,blk*2u);
         dp=rocm_integer_contract::signedDot4(pa0.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.x),0u),dp);
         dp=rocm_integer_contract::signedDot4(pa0.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.y),0u),dp);
         dp=rocm_integer_contract::signedDot4(pa0.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.z),0u),dp);
         dp=rocm_integer_contract::signedDot4(pa0.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.w),0u),dp);
         const int4 pa1=prefixLdsLoadInt4(p_codes4,blk*2u+1u);
         dp=rocm_integer_contract::signedDot4(pa1.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.x),1u),dp);
         dp=rocm_integer_contract::signedDot4(pa1.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.y),1u),dp);
         dp=rocm_integer_contract::signedDot4(pa1.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.z),1u),dp);
         dp=rocm_integer_contract::signedDot4(pa1.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.w),1u),dp);
        }
        {
         const int4 ra0=prefixLdsLoadInt4(r_codes4,blk*2u);
         dq=rocm_integer_contract::signedDot4(ra0.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.x),0u),dq);
         dq=rocm_integer_contract::signedDot4(ra0.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.y),0u),dq);
         dq=rocm_integer_contract::signedDot4(ra0.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.z),0u),dq);
         dq=rocm_integer_contract::signedDot4(ra0.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.w),0u),dq);
         const int4 ra1=prefixLdsLoadInt4(r_codes4,blk*2u+1u);
         dq=rocm_integer_contract::signedDot4(ra1.x,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.x),1u),dq);
         dq=rocm_integer_contract::signedDot4(ra1.y,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.y),1u),dq);
         dq=rocm_integer_contract::signedDot4(ra1.z,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.z),1u),dq);
         dq=rocm_integer_contract::signedDot4(ra1.w,hc_short_k_native::decodeIQ4NLHalfWord(unsigned(raw.w),1u),dq);
        }
       } else {
        const int4 lo=weightRead<int4>(w_pay+lin*32u);
        const int4 hi=weightRead<int4>(w_pay+lin*32u+16u);
        {
         const int4 pa0=prefixLdsLoadInt4(p_codes4,blk*2u);
         dp=rocm_integer_contract::signedDot4(pa0.x,lo.x,dp);
         dp=rocm_integer_contract::signedDot4(pa0.y,lo.y,dp);
         dp=rocm_integer_contract::signedDot4(pa0.z,lo.z,dp);
         dp=rocm_integer_contract::signedDot4(pa0.w,lo.w,dp);
         const int4 pa1=prefixLdsLoadInt4(p_codes4,blk*2u+1u);
         dp=rocm_integer_contract::signedDot4(pa1.x,hi.x,dp);
         dp=rocm_integer_contract::signedDot4(pa1.y,hi.y,dp);
         dp=rocm_integer_contract::signedDot4(pa1.z,hi.z,dp);
         dp=rocm_integer_contract::signedDot4(pa1.w,hi.w,dp);
        }
        {
         const int4 ra0=prefixLdsLoadInt4(r_codes4,blk*2u);
         dq=rocm_integer_contract::signedDot4(ra0.x,lo.x,dq);
         dq=rocm_integer_contract::signedDot4(ra0.y,lo.y,dq);
         dq=rocm_integer_contract::signedDot4(ra0.z,lo.z,dq);
         dq=rocm_integer_contract::signedDot4(ra0.w,lo.w,dq);
         const int4 ra1=prefixLdsLoadInt4(r_codes4,blk*2u+1u);
         dq=rocm_integer_contract::signedDot4(ra1.x,hi.x,dq);
         dq=rocm_integer_contract::signedDot4(ra1.y,hi.y,dq);
         dq=rocm_integer_contract::signedDot4(ra1.z,hi.z,dq);
         dq=rocm_integer_contract::signedDot4(ra1.w,hi.w,dq);
        }
       }
       const float ws=__half2float(__ushort_as_half(sb));
       lds_p[t]=device_native_quantised_contract::singleScaleBlock(dp,ws,p_scales[blk]);
       lds_q[t]=device_native_quantised_contract::singleScaleBlock(dq,ws,r_scales[blk]);
      }
     }
     const unsigned ch=tid>>2,br=tid&3u;
     const bool live_col=(tid<up_cols);
     const float nv=live_col?weightRead<float>(a.norm.output+std::size_t(br)*H+ch_begin+ch):0.0f;
     workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
     float sig=0.0f;
     if(live_col) {
      const unsigned col_idx=br*up_n+ch;
      float p=0.0f,q=0.0f;
      unsigned b=0u;
#pragma unroll 1
      for(;b+4u<=up_groups;b+=4u) {
       float p0=lds_p_ro[(b+0u)*up_cols+col_idx],p1=lds_p_ro[(b+1u)*up_cols+col_idx];
       float p2=lds_p_ro[(b+2u)*up_cols+col_idx],p3=lds_p_ro[(b+3u)*up_cols+col_idx];
       float q0=lds_q_ro[(b+0u)*up_cols+col_idx],q1=lds_q_ro[(b+1u)*up_cols+col_idx];
       float q2=lds_q_ro[(b+2u)*up_cols+col_idx],q3=lds_q_ro[(b+3u)*up_cols+col_idx];
#if defined(__HIP_DEVICE_COMPILE__)
       asm volatile("":"+v"(p0),"+v"(p1),"+v"(p2),"+v"(p3),"+v"(q0),"+v"(q1),"+v"(q2),"+v"(q3));
#endif
       p=device_fp32_contract::add(p,p0);p=device_fp32_contract::add(p,p1);
       p=device_fp32_contract::add(p,p2);p=device_fp32_contract::add(p,p3);
       q=device_fp32_contract::add(q,q0);q=device_fp32_contract::add(q,q1);
       q=device_fp32_contract::add(q,q2);q=device_fp32_contract::add(q,q3);
      }
      for(;b<up_groups;++b) {
       const unsigned idx=b*up_cols+col_idx;
       p=device_fp32_contract::add(p,lds_p_ro[idx]);
       q=device_fp32_contract::add(q,lds_q_ro[idx]);
      }
      const float value=device_fp32_contract::add(p,q);
      if(prefix.output_demand.contains(FullNativeHCFFNOutputRole::HCUp))
       prefixAsGlobal(a.up.output)[std::size_t(br)*H+ch_begin+ch]=value;
      sig=1.0f/(1.0f+expf(-value));
     }
     const float s1=__shfl_down(sig,1,4),n1=__shfl_down(nv,1,4);
     const float s2=__shfl_down(sig,2,4),n2=__shfl_down(nv,2,4);
     const float s3=__shfl_down(sig,3,4),n3=__shfl_down(nv,3,4);
     if(live_col&&br==0u) {
      float mixed=0.0f;
      mixed=fmaf(sig,nv,mixed);
      mixed=fmaf(s1,n1,mixed);
      mixed=fmaf(s2,n2,mixed);
      mixed=fmaf(s3,n3,mixed);
      prefixAsGlobal(a.mixed)[ch_begin+ch]=mixed*0.25f;
     }
    };
#pragma unroll 1
    for(unsigned ch_off=0u;ch_off<up_n_all;ch_off+=max_up_panel_ch) {
     run_up_panel(ch_off);
     if(ch_off+max_up_panel_ch<up_n_all)workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
   } else if constexpr (!FastQ8Only) {
    up(a,local,arena,words,prefix.output_demand);
   }
  }
  grid.syncEx(true);
  if(__builtin_expect(publish&&bid==0u&&prefix.output_demand.contains(FullNativeHCFFNOutputRole::HCActivated),0)) {
   if(tid<R)prefixAsGlobal(a.publication.activated)[tid]=local.activated[tid];
   workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
  }
 }
}
} // namespace llaminar2::rocm
