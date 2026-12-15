/** @file GPUHCShortKBlockBody.cuh
 * @brief Original signed-Q8 K32 primary/residual HC contribution shared by standalone/cooperative entries.
 * No contribution, scale rounding or independent ascending-K fold is replaced.
 */
#pragma once
#include "Q8ResidualCorrection.h"
#include "DeviceNativeQuantisedContributionContract.h"
#if defined(__HIPCC__)
#include "kernels/rocm/common/ROCmSignedDot4.h"
#endif
namespace llaminar2::hc_short_k_native {
/** @brief Exact original signed four-byte dot. @param a First packed operand. @param b Original native weight. @param c Integer chain. @return Exact signed-dot accumulator. */
__device__ __forceinline__ int dot4(int a,int b,int c) {
#if defined(__HIPCC__)
 return ::llaminar2::rocm_integer_contract::signedDot4(a,b,c);
#else
 return __dp4a(a,b,c);
#endif
}
/** @brief Original generic-address acquisition, retained for every existing caller. */
struct OriginalWeightReader {
 /** @brief Read one original aligned weight operand.
  * @tparam T Existing int4 payload or half metadata word.
  * @param pointer Original prepared bytes. @return Identical original operand.
  */
 template<class T> __device__ __forceinline__ T read(const void* pointer) const {
  return *reinterpret_cast<const T*>(pointer);
 }
};
/** @brief Decode 4 low (hp=0) or high (hp=1) IQ4_NL nibbles from one packed word into 4 signed int8 codes. */
__device__ __forceinline__ int decodeIQ4NLHalfWord(unsigned w,unsigned hp) {
#if defined(__HIP_DEVICE_COMPILE__)
 const unsigned shifted=w>>(hp<<2);
 const unsigned idx=shifted&0x07070707u;
 const unsigned p0=__builtin_amdgcn_perm(0xf6eaddcfu,0xbfad9881u,idx);
 const unsigned p1=__builtin_amdgcn_perm(0x71594535u,0x26190d01u,idx);
 const unsigned sel=0x03020100u|((shifted>>1u)&0x04040404u);
 return static_cast<int>(__builtin_amdgcn_perm(p1,p0,sel));
#elif defined(__CUDA_ARCH__)
 const unsigned shifted=w>>(hp<<2);
 const unsigned nibs=shifted&0x0f0f0f0fu;
 const unsigned sel=(nibs&0x0007u)|((nibs>>4u)&0x0070u)|((nibs>>8u)&0x0700u)|((nibs>>12u)&0x7000u);
 const unsigned p0=__byte_perm(0xbfad9881u,0xf6eaddcfu,sel);
 const unsigned p1=__byte_perm(0x26190d01u,0x71594535u,sel);
 const unsigned hiMask=((shifted&0x08080808u)>>3u)*0xffu;
 return static_cast<int>((p0&~hiMask)|(p1&hiMask));
#else
 static constexpr signed char kLut[16]{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
 const unsigned shifted=w>>(hp<<2);
 const unsigned b0=static_cast<unsigned char>(kLut[(shifted>>0u)&0xFu]);
 const unsigned b1=static_cast<unsigned char>(kLut[(shifted>>8u)&0xFu]);
 const unsigned b2=static_cast<unsigned char>(kLut[(shifted>>16u)&0xFu]);
 const unsigned b3=static_cast<unsigned char>(kLut[(shifted>>24u)&0xFu]);
 return static_cast<int>(b0|(b1<<8u)|(b2<<16u)|(b3<<24u));
#endif
}
/** @brief Original complete K32 contribution (signed Q8_0 or IQ4_NL).
 * @tparam Reader Weight-address policy; original generic acquisition by default.
 * @param a Original native source/banks. @param group Original K32 index.
 * @param column Original output column. @param p Primary term. @param q Residual term.
 * @param reader Acquisition only; integer chain and FP commit remain canonical.
 */
template<class Reader=OriginalWeightReader>
__device__ __forceinline__ void contribution(const GPUQ8ResidualCorrectionArgs& a,unsigned group,
 std::uint64_t column,float& p,float& q,Reader reader={}) {

  const auto linear=static_cast<std::uint64_t>(group)*a.weights.n+column;
  const auto bits=reader.template read<unsigned short>(static_cast<const unsigned short*>(a.weights.scales)+linear);
  const float weightScale=__half2float(__ushort_as_half(bits));
  const auto*p0=reinterpret_cast<const int*>(a.primary+group*32);
  const auto*p1=reinterpret_cast<const int*>(a.residual+group*32);
  int dot0=0,dot1=0;
  if(a.weights.codebook_id==4u) {
   const int4 raw=reader.template read<int4>(a.weights.payload+linear*16);
#if defined(__HIP_DEVICE_COMPILE__)
   const unsigned words[4]{static_cast<unsigned>(raw.x),static_cast<unsigned>(raw.y),
                           static_cast<unsigned>(raw.z),static_cast<unsigned>(raw.w)};
#pragma unroll 1
   for(int i=0;i<4;++i) {
    const int w0=decodeIQ4NLHalfWord(words[i],0u);
    dot0=hc_short_k_native::dot4(p0[i],w0,dot0);
    dot1=hc_short_k_native::dot4(p1[i],w0,dot1);
    const int w1=decodeIQ4NLHalfWord(words[i],1u);
    dot0=hc_short_k_native::dot4(p0[i+4],w1,dot0);
    dot1=hc_short_k_native::dot4(p1[i+4],w1,dot1);
   }
#else
   // Avoid local-memory spilling of a runtime-indexed 4-word array on nvcc.
   const auto accWord=[&](unsigned word,int i) __attribute__((always_inline)) {
    const int w0=decodeIQ4NLHalfWord(word,0u);
    dot0=hc_short_k_native::dot4(p0[i],w0,dot0);
    dot1=hc_short_k_native::dot4(p1[i],w0,dot1);
    const int w1=decodeIQ4NLHalfWord(word,1u);
    dot0=hc_short_k_native::dot4(p0[i+4],w1,dot0);
    dot1=hc_short_k_native::dot4(p1[i+4],w1,dot1);
   };
   accWord(static_cast<unsigned>(raw.x),0);
   accWord(static_cast<unsigned>(raw.y),1);
   accWord(static_cast<unsigned>(raw.z),2);
   accWord(static_cast<unsigned>(raw.w),3);
#endif
  } else {
   const auto*payload=a.weights.payload+linear*32;
   const int4 low=reader.template read<int4>(payload),high=reader.template read<int4>(payload+16);
   const int weights[8]{low.x,low.y,low.z,low.w,high.x,high.y,high.z,high.w};
#pragma unroll
   for(int word=0;word<8;++word) {
    dot0=hc_short_k_native::dot4(p0[word],weights[word],dot0);
    dot1=hc_short_k_native::dot4(p1[word],weights[word],dot1);
   }
  }
  p=device_native_quantised_contract::singleScaleBlock(dot0,weightScale,a.primaryScales[group]);
  q=device_native_quantised_contract::singleScaleBlock(dot1,weightScale,a.residualScales[group]);

}
}
