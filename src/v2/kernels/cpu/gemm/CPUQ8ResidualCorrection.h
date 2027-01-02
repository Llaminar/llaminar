/**
 * @file CPUQ8ResidualCorrection.h
 * @brief Native prepared-weight two-term Q8 publication and SIMD projection.
 *
 * Existing VNNI microkernels retain their canonical block contributions and
 * independent register accumulators; a typed store policy folds each real
 * row's two final terms once. Two real rows share immutable weight loads.
 * Canonical native source codebooks keep their original packed decode, minima
 * and subscale arithmetic; only the independently quantized activation changes.
 * Output/scratch holes are untouched. The CPU authority validates the complete
 * live prefix before starting its workshare. The operation owns no hot heap
 * allocation; standalone OpenMP team runtime overhead is shared with SingleQ8.
 * HC two-term input publication retains the original activated FP32 value,
 * backend nonlinear arithmetic and prepared projection/workspace authority.
 * HC publication owners span the original256 row-local channels, retaining
 * bounded locality while exposing shallow rows without another team launch.
 * Both publication policies enter one shared non-inlined projection workshare,
 * preserving its code generation independently of nonlinear publication code.
 */
#pragma once
#include "CPUNativeQuantisedGemv.h"
#include "CPUNativeQuantisedCodebookPanelsAMX.h"
#if defined(__AVX2__)
#include "CPUNativeQuantisedCodebookPanelsAVX2.h"
#endif
#include "../CPURetainedTeamBarrier.h"
#include "kernels/common/Q8ResidualCorrection.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include "CPUNativeNEONResidualCorrection.h"
#endif
#include <span>
#include <type_traits>
#include <atomic>
#include <limits>
#include "kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h"
namespace llaminar2::cpu::native_quantised {
#if defined(__aarch64__) && defined(__ARM_NEON)
/** @brief Native signed-byte instruction identity, resolved before publication. */
using CPUQ8ResidualISA = multi_scale::NEONByteDot;
#else
/** @brief Existing x86 choice: true is AVX512, false is AVX2. */
using CPUQ8ResidualISA = bool;
#endif
/** @brief Form one quantized residual against the first block's stored scale.
 * @param input Thirty-two original FP32 values.
 * @param primary Already published unchanged native primary Q8 block.
 * @param residual Exact secondary Q8 destination.
 * @param policy Existing prepared source's activation/reduction contract.
 */
inline void quantizeResidualBlock(const float*input,const Q8_1Block&primary,Q8_1Block&residual,
 CPUProjectionNumericalPolicy policy) {
#if defined(__aarch64__) && defined(__ARM_NEON)
 quantizeResidualBlockNEON(input,primary,residual,policy);
#else
 alignas(64)float values[32];
 const float scale_f = nativeQuantisedFP16ScaleToFP32(primary.d);
#if defined(__AVX512F__) && defined(__AVX512BW__)
 if (activeISALevel() >= ISALevel::AVX512) {
  const __m512 scale = _mm512_set1_ps(scale_f);
  for (int i = 0; i < 32; i += 16) {
   const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(primary.qs + i));
   __m512 decoded = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)), scale);
   asm volatile("" : "+v"(decoded));
   _mm512_store_ps(values + i, _mm512_sub_ps(_mm512_loadu_ps(input + i), decoded));
  }
  quantizeActivationBlock(values, residual, 32, policy);
  return;
 }
#endif
 const auto scale=_mm256_set1_ps(scale_f);
 for(int i=0;i<32;i+=8) {
  const auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(primary.qs+i));
  const auto decoded=persistRoundedAVX2(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)),scale));
  _mm256_store_ps(values+i,_mm256_sub_ps(_mm256_loadu_ps(input+i),decoded));
 }
 quantizeActivationBlock(values,residual,32,policy);
#endif
}
/** @brief Validate and borrow actual immutable native source storage.
 * @param packed Exact prepared engine export; no repack or duplicate source exists.
 * @param m Positive physical row capacity.
 * @param n Exact output width.
 * @param k Exact reduction width.
 * @throws std::invalid_argument For an unsupported source tuple or incomplete shape.
 */
inline void validateCPUQ8ResidualSource(const CPUNativeQuantisedPackedWeights&packed,int m,int n,int k) {
 validateQ8ResidualCorrectionGeometry(m,n,k);
 const auto &format=requireQ8ResidualSourceFormat(
  NativeQuantisedSourceIdentity{packed.codebook_id,packed.is_superblock,true},m,n,k);
 if(packed.N!=n||packed.K!=k||packed.blocks_per_row!=k/32||!packed.hasInterleavedData()||
    packed.is_asymmetric!=format.is_asymmetric||
    (packed.payload_bytes!=format.payload_bytes&&!(packed.usesSignedInt8SingleScale()&&packed.payload_bytes==32))||
    packed.encoding!=preparedEncodingForSource(format)||
    std::int64_t(packed.data_stride)!=preparedDataStride(packed.encoding,packed.codebook_id)||
    std::int64_t(packed.interleaved_block_stride)!=preparedInterleavedBlockStride(packed.encoding,packed.is_asymmetric,packed.codebook_id)||
    packed.numerical_policy!=CPUProjectionNumericalPolicy::BackendNative)
  throw std::invalid_argument("Two-term CPU quantized projection requires its exact canonical prepared source tuple and geometry");
 // Reject unsealed/deferred storage before any team, on every ISA.
 const auto view=packed.readView();
#if defined(__aarch64__) && defined(__ARM_NEON)
 // NEON additionally rejects unimplemented tuples.
 CPUNativeNEONProjectionTile<1>::requireExecutable(view);
#else
 (void)view;
#endif
}
/**
 * @brief Evaluate two real rows as four independent original-source dot chains.
 * @param packed Immutable canonical nibble, expanded, Q6 or multi-scale source.
 * @param primary0 First real row's unchanged native activation blocks.
 * @param residual0 First real row's independently quantized residual blocks.
 * @param primary1 Second row's blocks, or null for an odd final row.
 * @param residual1 Second row's residual blocks, paired with primary1.
 * @param destination0 First row's valid output interval.
 * @param destination1 Second row's valid output interval, or null.
 * @param chunk Original64-column packed-source chunk.
 * @param valid Actual output columns within that final chunk.
 * @param avx512 Actual runtime ISA selected before the workshare.
 *
 * These are existing grouped microkernels, not serial M1 inference replay.
 * Each chain visits the complete K range in its original order, including
 * source-specific minima and IQ subscales. A bounded stack tile receives only
 * four64-column fragments; the two final terms fold once without an MxN mirror.
 * Q8_0 retains its existing fused-store fast path outside this helper.
 */
inline void cpuNativeResidualChunk(const CPUNativeQuantisedPackedWeights &packed,
 const Q8_1Block *primary0,const Q8_1Block *residual0,
 const Q8_1Block *primary1,const Q8_1Block *residual1,
 float *destination0,float *destination1,int chunk,int valid,CPUQ8ResidualISA avx512)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
 if(avx512==multi_scale::NEONByteDot::I8MM)
  return nativeNEONResidualChunk<multi_scale::NEONByteDot::I8MM>(packed.readView(),primary0,residual0,primary1,residual1,
    destination0,destination1,chunk,valid);
#endif
#if defined(__ARM_FEATURE_DOTPROD)
 if(avx512==multi_scale::NEONByteDot::DotProd)
  return nativeNEONResidualChunk<multi_scale::NEONByteDot::DotProd>(packed.readView(),primary0,residual0,primary1,residual1,
    destination0,destination1,chunk,valid);
#endif
 if(avx512!=multi_scale::NEONByteDot::ASIMD)
  throw std::invalid_argument("Native ARM residual projection instruction was not compiled");
 return nativeNEONResidualChunk<multi_scale::NEONByteDot::ASIMD>(packed.readView(),primary0,residual0,primary1,residual1,
   destination0,destination1,chunk,valid);
#else
 alignas(64) float term0[64],term1[64],term2[64],term3[64];
 const int blocks=packed.blocks_per_row;
 const bool nibble=packed.usesNibbleLUT();
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
 if(avx512)
 {
  const auto lut=nibble?build_decode_lut(packed.codebook_id):_mm512_setzero_si512();
  if(primary1)
  {
   if(nibble)gemm_4row_native_1z_chunk(packed,primary0,residual0,primary1,residual1,
     term0,term1,term2,term3,chunk,0,blocks,lut,false);
   else gemm_4row_non_nibble_2z_chunk(packed,primary0,residual0,primary1,residual1,
     term0,term1,term2,term3,chunk,0,blocks,false);
  }
  else if(nibble)gemm_2row_native_chunk(packed,primary0,residual0,term0,term1,chunk,0,blocks,lut,false);
  else gemm_2row_non_nibble_chunk(packed,primary0,residual0,term0,term1,chunk,0,blocks,false);
 }
 else
#endif
 {
  const auto lut=nibble?build_decode_lut_avx2_for_codebook(packed.codebook_id):_mm256_setzero_si256();
  if (primary1 && packed.usesQ6KNativeDualScale())
  {
   gemmQ6KNativeFourRowsAVX2Chunk(packed, primary0, residual0, primary1, residual1,
     term0, term1, term2, term3, chunk, 0, blocks, false);
  }
  else if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
           packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric)
  {
   if (primary1)
    multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 4>(
      packed, std::array{primary0, residual0, primary1, residual1},
      std::array{term0, term1, term2, term3}, chunk, 0, blocks, false, lut);
   else
    multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 2>(
      packed, std::array{primary0, residual0},
      std::array{term0, term1}, chunk, 0, blocks, false, lut);
  }
  else if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
           packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)
  {
   if (primary1)
    multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 4>(
      packed, std::array{primary0, residual0, primary1, residual1},
      std::array{term0, term1, term2, term3}, chunk, 0, blocks, false, lut);
   else
    multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 2>(
      packed, std::array{primary0, residual0},
      std::array{term0, term1}, chunk, 0, blocks, false, lut);
  }
  else if (packed.usesCompactMultiScale() &&
           packed.codebook_id == native_quantised_formats::Q5_K.codebook_id)
  {
   if (primary1)
    multi_scale::avx2_compact::dispatchAVX2(packed, std::array{primary0, residual0, primary1, residual1},
      std::array{term0, term1, term2, term3}, chunk, 0, blocks, false);
   else
    multi_scale::avx2_compact::dispatchAVX2(packed, std::array{primary0, residual0},
      std::array{term0, term1}, chunk, 0, blocks, false);
  }
  else
  {
   if(nibble)gemm_2row_native_chunk_avx2(packed,primary0,residual0,term0,term1,chunk,0,blocks,lut,false);
   else gemm_2row_non_nibble_chunk_avx2(packed,primary0,residual0,term0,term1,chunk,0,blocks,false);
   if(primary1)
   {
    if(nibble)gemm_2row_native_chunk_avx2(packed,primary1,residual1,term2,term3,chunk,0,blocks,lut,false);
    else gemm_2row_non_nibble_chunk_avx2(packed,primary1,residual1,term2,term3,chunk,0,blocks,false);
   }
  }
 }
 // The final sum owns the caller's row. Mask the last store so a short
 // output never writes into the following row or the caller's guard bytes.
 const auto publish = [valid](const float *primary, const float *residual, float *destination) {
  for (int column = 0; column < valid; column += 8)
   storeNativeQuantisedLiveAVX2(destination, valid, column,
    _mm256_add_ps(_mm256_load_ps(primary + column), _mm256_load_ps(residual + column)));
 };
 publish(term0, term1, destination0);
 if (primary1) publish(term2, term3, destination1);
#endif
}
#if !defined(__aarch64__) && defined(__AVX2__)
struct Q6TwoTermActMetaAVX2
{
 std::int32_t low_shift;
 std::int32_t high_shift;
 float scale;
};

/**
 * @brief Decode-once L1d strip-panel AVX2 TwoTermQ8 Q6_K prefill over one 8-col strip (or 16-col cache-line pair).
 *
 * Uses precomputed per-block activation sums/scales (128x fewer activationLowHalfSum + FP16->FP32 calls),
 * keeps dl/dh in registers, and flushes full 64B cache lines via non-temporal WC stores on wide power-of-2
 * outputs (N >= 4096) with 0-ULP bit-identical arithmetic to gemmQ6KNativeFourRowsAVX2Chunk.
 */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
inline void cpuQ6KTwoTermPrefillStripAVX2(
 const CPUNativeQuantisedPackedWeights &packed,
 const Q8_1Block *primary_base,
 const Q8_1Block *residual_base,
 const Q6TwoTermActMetaAVX2 *pri_meta,
 const Q6TwoTermActMetaAVX2 *res_meta,
 float *output,
 int live,
 int chunk,
 int seg,
 int valid,
 bool stream_store = false) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
 const int n = packed.N;
 const int bpr = packed.blocks_per_row;
 const int col = seg * 8;
 if (col >= valid)
  return;
 const int z = seg / 2;
 const int z_half = seg % 2;
 const auto geometry = q6k_detail::q6Geometry(bpr);
 const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
 const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
 const __m256i ones16 = _mm256_set1_epi16(1);
 constexpr int kBlocksPerSB = native_quantised_superblock::kBlocksPerSuperblock;
 constexpr int kRowBatch = 128;

 auto decode_sb = [&](int first, int nb,
                      std::uint8_t (&w_lo)[8][4][32],
                      std::uint8_t (&w_hi)[8][4][32],
                      float (&sc_lo)[8][8],
                      float (&sc_hi)[8][8]) noexcept {
  const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
  const __m256 base = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + col)));
  const auto *unit = data + geometry.blockOffset(0, first);
  for (int t = 0; t < nb; ++t, unit += geometry.block_stride)
  {
   for (int g = 0; g < 4; ++g)
   {
    const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + z * 64 + z_half * 32));
    const __m256i wl = _mm256_or_si256(_mm256_and_si256(raw, nibble_mask),
     q6k_detail::expandHighBitplanesAVX2(unit + 1024 + g * 64 + z * 16, z_half));
    const __m256i wh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask),
     q6k_detail::expandHighBitplanesAVX2(unit + 1024 + (g + 4) * 64 + z * 16, z_half));
    _mm256_store_si256(reinterpret_cast<__m256i *>(w_lo[t][g]), wl);
    _mm256_store_si256(reinterpret_cast<__m256i *>(w_hi[t][g]), wh);
   }
   const auto *coeff = reinterpret_cast<const std::uint16_t *>(unit + 1536) + col;
   const __m256i words = _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(coeff)));
   const __m256 lo_s = _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 24), 24)));
   const __m256 hi_s = _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 16), 24)));
   _mm256_store_ps(sc_lo[t], lo_s);
   _mm256_store_ps(sc_hi[t], hi_s);
  }
 };

 auto meta_for = [&](const Q8_1Block *blk, const Q6TwoTermActMetaAVX2 *m) noexcept -> Q6TwoTermActMetaAVX2 {
  if (m)
   return *m;
  const int ls = q6k_detail::activationLowHalfSum(*blk);
  return {ls << 5, (static_cast<int>(blk->sum_qs) - ls) << 5, nativeQuantisedFP16ScaleToFP32(blk->d)};
 };

 auto accum_block = [&]<int QRows>(
     const std::array<const Q8_1Block *, QRows> &acts,
     const std::array<Q6TwoTermActMetaAVX2, QRows> &metas,
     int t,
     const std::uint8_t (&w_lo)[8][4][32],
     const std::uint8_t (&w_hi)[8][4][32],
     const float (&sc_lo)[8][8],
     const float (&sc_hi)[8][8],
     float (&fp_buf)[QRows][8]) noexcept {
  alignas(32) float lo_term_buf[QRows][8];
  // Low half: pair (g=0+1) and (g=2+3) in INT16, immediately form scale_low * cl
  {
   __m256i dl[QRows];
   {
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][0]));
    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][1]));
#pragma GCC unroll 4
    for (int r = 0; r < QRows; ++r)
    {
     const __m256i a0 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 0));
     const __m256i a1 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 4));
     dl[r] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, a0), _mm256_maddubs_epi16(w1, a1)), ones16);
    }
   }
   {
    const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][2]));
    const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][3]));
    const __m256 sl = _mm256_load_ps(sc_lo[t]);
#pragma GCC unroll 4
    for (int r = 0; r < QRows; ++r)
    {
     const __m256i a2 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 8));
     const __m256i a3 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 12));
     const __m256i d = _mm256_add_epi32(dl[r], _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, a2), _mm256_maddubs_epi16(w3, a3)), ones16));
     const __m256 cl = _mm256_cvtepi32_ps(_mm256_sub_epi32(d, _mm256_set1_epi32(metas[r].low_shift)));
     _mm256_store_ps(lo_term_buf[r], _mm256_mul_ps(sl, cl));
    }
   }
  }
  // High half: pair (g=0+1) and (g=2+3) in INT16, immediately finalize fp_buf[r]
  {
   __m256i dh[QRows];
   {
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][0]));
    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][1]));
#pragma GCC unroll 4
    for (int r = 0; r < QRows; ++r)
    {
     const __m256i a0 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 16));
     const __m256i a1 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 20));
     dh[r] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, a0), _mm256_maddubs_epi16(w1, a1)), ones16);
    }
   }
   {
    const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][2]));
    const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][3]));
    const __m256 sh = _mm256_load_ps(sc_hi[t]);
#pragma GCC unroll 4
    for (int r = 0; r < QRows; ++r)
    {
     const __m256i a2 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 24));
     const __m256i a3 = _mm256_set1_epi32(q6k_detail::packSignedActivationWord(*acts[r], 28));
     const __m256i d = _mm256_add_epi32(dh[r], _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, a2), _mm256_maddubs_epi16(w3, a3)), ones16));
     const __m256 ch = _mm256_cvtepi32_ps(_mm256_sub_epi32(d, _mm256_set1_epi32(metas[r].high_shift)));
     const __m256 dot_term = _mm256_add_ps(_mm256_load_ps(lo_term_buf[r]), _mm256_mul_ps(sh, ch));
     const __m256 contrib = _mm256_mul_ps(_mm256_set1_ps(metas[r].scale), dot_term);
     _mm256_store_ps(fp_buf[r], _mm256_add_ps(_mm256_load_ps(fp_buf[r]), contrib));
    }
   }
  }
 };

 auto store_out = [&](int row, __m256 v) noexcept {
  float *dst = output + static_cast<std::size_t>(row) * n + chunk * 64;
  if (stream_store && col + 8 <= valid)
   _mm256_stream_ps(dst + col, v);
  else
   storeNativeQuantisedLiveAVX2(dst, valid, col, v);
 };

 alignas(32) std::uint8_t w_lo[8][4][32];
 alignas(32) std::uint8_t w_hi[8][4][32];
 alignas(32) float sc_lo[8][8];
 alignas(32) float sc_hi[8][8];

 if (bpr <= kBlocksPerSB)
 {
  decode_sb(0, bpr, w_lo, w_hi, sc_lo, sc_hi);
  int row = 0;
  for (; row + 1 < live; row += 2)
  {
   alignas(32) float fp_buf[4][8]{};
   for (int t = 0; t < bpr; ++t)
   {
    const int idx0 = row * bpr + t;
    const int idx1 = (row + 1) * bpr + t;
    const std::array<const Q8_1Block *, 4> acts{
     primary_base + idx0, residual_base + idx0,
     primary_base + idx1, residual_base + idx1};
    const std::array<Q6TwoTermActMetaAVX2, 4> metas{
     meta_for(acts[0], pri_meta ? pri_meta + idx0 : nullptr),
     meta_for(acts[1], res_meta ? res_meta + idx0 : nullptr),
     meta_for(acts[2], pri_meta ? pri_meta + idx1 : nullptr),
     meta_for(acts[3], res_meta ? res_meta + idx1 : nullptr)};
    accum_block.template operator()<4>(acts, metas, t, w_lo, w_hi, sc_lo, sc_hi, fp_buf);
   }
   store_out(row, _mm256_add_ps(_mm256_load_ps(fp_buf[0]), _mm256_load_ps(fp_buf[1])));
   store_out(row + 1, _mm256_add_ps(_mm256_load_ps(fp_buf[2]), _mm256_load_ps(fp_buf[3])));
  }
  if (row < live)
  {
   alignas(32) float fp_buf[2][8]{};
   for (int t = 0; t < bpr; ++t)
   {
    const int idx0 = row * bpr + t;
    const std::array<const Q8_1Block *, 2> acts{primary_base + idx0, residual_base + idx0};
    const std::array<Q6TwoTermActMetaAVX2, 2> metas{
     meta_for(acts[0], pri_meta ? pri_meta + idx0 : nullptr),
     meta_for(acts[1], res_meta ? res_meta + idx0 : nullptr)};
    accum_block.template operator()<2>(acts, metas, t, w_lo, w_hi, sc_lo, sc_hi, fp_buf);
   }
   store_out(row, _mm256_add_ps(_mm256_load_ps(fp_buf[0]), _mm256_load_ps(fp_buf[1])));
  }
  return;
 }

 alignas(32) float acc_p[kRowBatch][8];
 alignas(32) float acc_r[kRowBatch][8];
 for (int r_blk = 0; r_blk < live; r_blk += kRowBatch)
 {
  const int r_end = std::min(live, r_blk + kRowBatch);
  const int r_cnt = r_end - r_blk;
  std::memset(acc_p, 0, static_cast<std::size_t>(r_cnt) * 8 * sizeof(float));
  std::memset(acc_r, 0, static_cast<std::size_t>(r_cnt) * 8 * sizeof(float));
  for (int first = 0; first < bpr;)
  {
   const int nb = std::min(kBlocksPerSB - (first % kBlocksPerSB), bpr - first);
   decode_sb(first, nb, w_lo, w_hi, sc_lo, sc_hi);
   int lr = 0;
   for (; lr + 1 < r_cnt; lr += 2)
   {
    const int row = r_blk + lr;
    alignas(32) float fp_buf[4][8];
    _mm256_store_ps(fp_buf[0], _mm256_load_ps(acc_p[lr]));
    _mm256_store_ps(fp_buf[1], _mm256_load_ps(acc_r[lr]));
    _mm256_store_ps(fp_buf[2], _mm256_load_ps(acc_p[lr + 1]));
    _mm256_store_ps(fp_buf[3], _mm256_load_ps(acc_r[lr + 1]));
    for (int t = 0; t < nb; ++t)
    {
     const int idx0 = row * bpr + first + t;
     const int idx1 = (row + 1) * bpr + first + t;
     const std::array<const Q8_1Block *, 4> acts{
      primary_base + idx0, residual_base + idx0,
      primary_base + idx1, residual_base + idx1};
     const std::array<Q6TwoTermActMetaAVX2, 4> metas{
      meta_for(acts[0], pri_meta ? pri_meta + idx0 : nullptr),
      meta_for(acts[1], res_meta ? res_meta + idx0 : nullptr),
      meta_for(acts[2], pri_meta ? pri_meta + idx1 : nullptr),
      meta_for(acts[3], res_meta ? res_meta + idx1 : nullptr)};
     accum_block.template operator()<4>(acts, metas, t, w_lo, w_hi, sc_lo, sc_hi, fp_buf);
    }
    _mm256_store_ps(acc_p[lr], _mm256_load_ps(fp_buf[0]));
    _mm256_store_ps(acc_r[lr], _mm256_load_ps(fp_buf[1]));
    _mm256_store_ps(acc_p[lr + 1], _mm256_load_ps(fp_buf[2]));
    _mm256_store_ps(acc_r[lr + 1], _mm256_load_ps(fp_buf[3]));
   }
   if (lr < r_cnt)
   {
    const int row = r_blk + lr;
    alignas(32) float fp_buf[2][8];
    _mm256_store_ps(fp_buf[0], _mm256_load_ps(acc_p[lr]));
    _mm256_store_ps(fp_buf[1], _mm256_load_ps(acc_r[lr]));
    for (int t = 0; t < nb; ++t)
    {
     const int idx0 = row * bpr + first + t;
     const std::array<const Q8_1Block *, 2> acts{primary_base + idx0, residual_base + idx0};
     const std::array<Q6TwoTermActMetaAVX2, 2> metas{
      meta_for(acts[0], pri_meta ? pri_meta + idx0 : nullptr),
      meta_for(acts[1], res_meta ? res_meta + idx0 : nullptr)};
     accum_block.template operator()<2>(acts, metas, t, w_lo, w_hi, sc_lo, sc_hi, fp_buf);
    }
    _mm256_store_ps(acc_p[lr], _mm256_load_ps(fp_buf[0]));
    _mm256_store_ps(acc_r[lr], _mm256_load_ps(fp_buf[1]));
   }
   first += nb;
  }
  for (int lr = 0; lr < r_cnt; ++lr)
   store_out(r_blk + lr, _mm256_add_ps(_mm256_load_ps(acc_p[lr]), _mm256_load_ps(acc_r[lr])));
 }
}
/**
 * @brief Decode-once superblock L1d AVX2 TwoTermQ8 Q5_K prefill over one 64-col chunk.
 *
 * Uses fast SIMD high-bit spread (zero ScalarSpread), 4-group INT16 accumulation (2 vpmaddwd/block),
 * hoisted FP16->FP32 activation scales, and paired 16-col NT stores on wide aligned outputs.
 * Preserves 0-ULP bit-identical arithmetic to multi_scale::dispatch<8> (BackendNative).
 */
inline void cpuQ5KTwoTermPrefillChunkAVX2(
 const CPUNativeQuantisedPackedWeights &packed,
 const Q8_1Block *primary_base,
 const Q8_1Block *residual_base,
 float *output,
 int live,
 int chunk,
 int valid,
 bool use_nt_pair) noexcept
{
 using Ops = multi_scale::SIMD<8>;
 using I = typename Ops::I;
 using F = typename Ops::F;
 using L = coded_metadata::Lanes<Ops>;
 constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
 constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, 7));
 constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, true, 7);
 const int n = packed.N;
 const int bpr = packed.blocks_per_row;
 const auto geometry = preparedBlockGeometry(encoding, true, 7,
  static_cast<std::size_t>(bpr), static_cast<std::size_t>(packed.superblock_phase));
 const std::uint8_t *const chunk_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
 const __m256i mask0f = _mm256_set1_epi8(0x0F);
 const __m256i q5_shuf = _mm256_setr_epi32(
  0, 0, 0x01010101, 0x01010101, 0x02020202, 0x02020202, 0x03030303, 0x03030303);
 const __m256i q5_masks = _mm256_setr_epi32(
  0x08040201, static_cast<int>(0x80402010u), 0x08040201, static_cast<int>(0x80402010u),
  0x08040201, static_cast<int>(0x80402010u), 0x08040201, static_cast<int>(0x80402010u));
 const __m256i q5_v16 = _mm256_set1_epi8(16);
 const __m256i ones16 = _mm256_set1_epi16(1);
 auto q5_hi_vec = [&](const std::uint8_t *fifth) noexcept -> __m256i {
  std::uint32_t pk;
  std::memcpy(&pk, fifth, sizeof(pk));
  const __m256i qh = _mm256_set1_epi32(static_cast<int>(pk));
  const __m256i eq = _mm256_cmpeq_epi8(
   _mm256_and_si256(_mm256_shuffle_epi8(qh, q5_shuf), q5_masks), q5_masks);
  return _mm256_and_si256(eq, q5_v16);
 };
 const int n_strips = (valid + 7) / 8;
 auto decode_strip = [&](const std::uint8_t *header, const std::uint8_t *sb_unit0, int nb, int s,
                         std::uint8_t (&wp)[8][8][32], float (&scp)[8][8], float (&mnp)[8][8]) noexcept {
  const int col = s * 8;
  const I sb_word = L::template superblockWords<7>(header, col);
  const F sb_d = L::half(sb_word);
  const F sb_dmin = L::half(sb_word >> 16);
  const std::uint8_t *unit = sb_unit0;
  for (int t = 0; t < nb; ++t, unit += block_stride)
  {
   const std::uint8_t *const nb_p = unit + col * 4;
   const std::uint8_t *const fb_p = unit + 1024 + col / 2;
   for (int g = 0; g < 4; ++g)
   {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb_p + g * 256));
    _mm256_store_si256(reinterpret_cast<__m256i *>(wp[t][g]),
     _mm256_or_si256(_mm256_and_si256(raw, mask0f), q5_hi_vec(fb_p + 32 * g)));
    _mm256_store_si256(reinterpret_cast<__m256i *>(wp[t][g + 4]),
     _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f), q5_hi_vec(fb_p + 32 * (g + 4))));
   }
   const I code = std::bit_cast<I>(_mm256_cvtepu8_epi32(
    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(unit + data_stride + col)))) |
    (L::nibbles(unit + data_stride + 64, col) << 8);
   _mm256_store_ps(scp[t], std::bit_cast<__m256>(L::staged(sb_d * L::toFloat(code & 63))));
   _mm256_store_ps(mnp[t], std::bit_cast<__m256>(L::staged(-sb_dmin * L::toFloat((code >> 6) & 63))));
  }
 };

 // Paired 2-strip (16-col) inner consumer: shares every activation broadcast across 2 strips
 // (2x fewer vpbroadcastd, 8 INT16 accumulators for QRows==4 in <= 12 live YMMs).
 auto accum_pair = [&]<int QRows>(int nb,
                                  const std::uint8_t (&wp0)[8][8][32], const float (&scp0)[8][8], const float (&mnp0)[8][8],
                                  const std::uint8_t (&wp1)[8][8][32], const float (&scp1)[8][8], const float (&mnp1)[8][8],
                                  const std::array<const Q8_1Block *, QRows> &a_rows,
                                  const std::array<const float *, QRows> &sc_rows,
                                  float (&fp0)[QRows][8], float (&fp1)[QRows][8]) noexcept {
  for (int t = 0; t < nb; ++t)
  {
   alignas(32) std::int32_t dlo0[QRows][8], dlo1[QRows][8];
   {
    __m256i s0[QRows], s1[QRows];
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q) { s0[q] = _mm256_setzero_si256(); s1[q] = _mm256_setzero_si256(); }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 4; ++g)
    {
     const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp0[t][g]));
     const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp1[t][g]));
#pragma GCC unroll 4
     for (int q = 0; q < QRows; ++q)
     {
      const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4));
      s0[q] = _mm256_add_epi16(s0[q], _mm256_maddubs_epi16(w0, av));
      s1[q] = _mm256_add_epi16(s1[q], _mm256_maddubs_epi16(w1, av));
     }
    }
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q)
    {
     _mm256_store_si256(reinterpret_cast<__m256i *>(dlo0[q]), _mm256_madd_epi16(s0[q], ones16));
     _mm256_store_si256(reinterpret_cast<__m256i *>(dlo1[q]), _mm256_madd_epi16(s1[q], ones16));
    }
   }
   __m256i s0[QRows], s1[QRows];
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q) { s0[q] = _mm256_setzero_si256(); s1[q] = _mm256_setzero_si256(); }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
   for (int g = 4; g < 8; ++g)
   {
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp0[t][g]));
    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp1[t][g]));
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q)
    {
     const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4));
     s0[q] = _mm256_add_epi16(s0[q], _mm256_maddubs_epi16(w0, av));
     s1[q] = _mm256_add_epi16(s1[q], _mm256_maddubs_epi16(w1, av));
    }
   }
   const __m256 sc0 = _mm256_load_ps(scp0[t]);
   const __m256 mn0 = _mm256_load_ps(mnp0[t]);
   const __m256 sc1 = _mm256_load_ps(scp1[t]);
   const __m256 mn1 = _mm256_load_ps(mnp1[t]);
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q)
   {
    const __m256i dot0 = _mm256_add_epi32(
     _mm256_load_si256(reinterpret_cast<const __m256i *>(dlo0[q])), _mm256_madd_epi16(s0[q], ones16));
    const __m256i dot1 = _mm256_add_epi32(
     _mm256_load_si256(reinterpret_cast<const __m256i *>(dlo1[q])), _mm256_madd_epi16(s1[q], ones16));
    _mm256_store_ps(fp0[q], accumulateCorrectedSingleScaleBlockAVX2Static<CPUProjectionNumericalPolicy::BackendNative>(
     _mm256_load_ps(fp0[q]), dot0, sc0, a_rows[q][t].sum_qs, mn0, sc_rows[q][t]));
    _mm256_store_ps(fp1[q], accumulateCorrectedSingleScaleBlockAVX2Static<CPUProjectionNumericalPolicy::BackendNative>(
     _mm256_load_ps(fp1[q]), dot1, sc1, a_rows[q][t].sum_qs, mn1, sc_rows[q][t]));
   }
  }
 };

 auto accum_single = [&]<int QRows>(int nb,
                                    const std::uint8_t (&wp)[8][8][32], const float (&scp)[8][8], const float (&mnp)[8][8],
                                    const std::array<const Q8_1Block *, QRows> &a_rows,
                                    const std::array<const float *, QRows> &sc_rows,
                                    float (&fp)[QRows][8]) noexcept {
  for (int t = 0; t < nb; ++t)
  {
   alignas(32) std::int32_t dlo[QRows][8];
   {
    __m256i s16[QRows];
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q) s16[q] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 4; ++g)
    {
     const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp[t][g]));
#pragma GCC unroll 4
     for (int q = 0; q < QRows; ++q)
      s16[q] = _mm256_add_epi16(s16[q], _mm256_maddubs_epi16(
       w, _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4))));
    }
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q)
     _mm256_store_si256(reinterpret_cast<__m256i *>(dlo[q]), _mm256_madd_epi16(s16[q], ones16));
   }
   __m256i s16[QRows];
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q) s16[q] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
   for (int g = 4; g < 8; ++g)
   {
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp[t][g]));
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q)
     s16[q] = _mm256_add_epi16(s16[q], _mm256_maddubs_epi16(
      w, _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4))));
   }
   const __m256 sc = _mm256_load_ps(scp[t]);
   const __m256 mn = _mm256_load_ps(mnp[t]);
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q)
   {
    const __m256i dot = _mm256_add_epi32(
     _mm256_load_si256(reinterpret_cast<const __m256i *>(dlo[q])),
     _mm256_madd_epi16(s16[q], ones16));
    _mm256_store_ps(fp[q], accumulateCorrectedSingleScaleBlockAVX2Static<CPUProjectionNumericalPolicy::BackendNative>(
     _mm256_load_ps(fp[q]), dot, sc, a_rows[q][t].sum_qs, mn, sc_rows[q][t]));
   }
  }
 };

 // Single-superblock fast path (e.g. hc_attn_up / hc_ffn_up K=256, bpr=8):
 // decode each 2-strip weight panel ONCE for all live rows, zero acc_p/acc_r traffic,
 // paired 16-col NT stores on aligned wide outputs.
 if (bpr <= 8 && static_cast<int>(geometry.superblockEnd(0)) >= bpr)
 {
  const std::uint8_t *const header = chunk_base + geometry.headerOffset(0, 0);
  const std::uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, 0);
  alignas(32) std::uint8_t wp0[8][8][32], wp1[8][8][32];
  alignas(32) float scp0[8][8], mnp0[8][8], scp1[8][8], mnp1[8][8];
  int s = 0;
  for (; s + 1 < n_strips; s += 2)
  {
   decode_strip(header, sb_unit0, bpr, s, wp0, scp0, mnp0);
   decode_strip(header, sb_unit0, bpr, s + 1, wp1, scp1, mnp1);
   const int col0 = s * 8;
   const int col1 = (s + 1) * 8;
   int row = 0;
   for (; row + 1 < live; row += 2)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ap1 = primary_base + static_cast<std::size_t>(row + 1) * bpr;
    const Q8_1Block *ar1 = residual_base + static_cast<std::size_t>(row + 1) * bpr;
    float psc0[8], rsc0[8], psc1[8], rsc1[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
     psc1[t] = nativeQuantisedFP16ScaleToFP32(ap1[t].d);
     rsc1[t] = nativeQuantisedFP16ScaleToFP32(ar1[t].d);
    }
    alignas(32) float fp0[4][8]{}, fp1[4][8]{};
    accum_pair.template operator()<4>(bpr, wp0, scp0, mnp0, wp1, scp1, mnp1,
     std::array<const Q8_1Block *, 4>{ap0, ar0, ap1, ar1},
     std::array<const float *, 4>{psc0, rsc0, psc1, rsc1}, fp0, fp1);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    float *d1 = d0 + n;
    const __m256 v00 = _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1]));
    const __m256 v01 = _mm256_add_ps(_mm256_load_ps(fp1[0]), _mm256_load_ps(fp1[1]));
    const __m256 v10 = _mm256_add_ps(_mm256_load_ps(fp0[2]), _mm256_load_ps(fp0[3]));
    const __m256 v11 = _mm256_add_ps(_mm256_load_ps(fp1[2]), _mm256_load_ps(fp1[3]));
    if (use_nt_pair)
    {
     _mm256_stream_ps(d0 + col0, v00);
     _mm256_stream_ps(d0 + col1, v01);
     _mm256_stream_ps(d1 + col0, v10);
     _mm256_stream_ps(d1 + col1, v11);
    }
    else
    {
     storeNativeQuantisedLiveAVX2(d0, valid, col0, v00);
     storeNativeQuantisedLiveAVX2(d0, valid, col1, v01);
     storeNativeQuantisedLiveAVX2(d1, valid, col0, v10);
     storeNativeQuantisedLiveAVX2(d1, valid, col1, v11);
    }
   }
   if (row < live)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    float psc0[8], rsc0[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
    }
    alignas(32) float fp0[2][8]{}, fp1[2][8]{};
    accum_pair.template operator()<2>(bpr, wp0, scp0, mnp0, wp1, scp1, mnp1,
     std::array<const Q8_1Block *, 2>{ap0, ar0},
     std::array<const float *, 2>{psc0, rsc0}, fp0, fp1);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    const __m256 v00 = _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1]));
    const __m256 v01 = _mm256_add_ps(_mm256_load_ps(fp1[0]), _mm256_load_ps(fp1[1]));
    if (use_nt_pair)
    {
     _mm256_stream_ps(d0 + col0, v00);
     _mm256_stream_ps(d0 + col1, v01);
    }
    else
    {
     storeNativeQuantisedLiveAVX2(d0, valid, col0, v00);
     storeNativeQuantisedLiveAVX2(d0, valid, col1, v01);
    }
   }
  }
  if (s < n_strips)
  {
   decode_strip(header, sb_unit0, bpr, s, wp0, scp0, mnp0);
   const int col0 = s * 8;
   int row = 0;
   for (; row + 1 < live; row += 2)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ap1 = primary_base + static_cast<std::size_t>(row + 1) * bpr;
    const Q8_1Block *ar1 = residual_base + static_cast<std::size_t>(row + 1) * bpr;
    float psc0[8], rsc0[8], psc1[8], rsc1[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
     psc1[t] = nativeQuantisedFP16ScaleToFP32(ap1[t].d);
     rsc1[t] = nativeQuantisedFP16ScaleToFP32(ar1[t].d);
    }
    alignas(32) float fp0[4][8]{};
    accum_single.template operator()<4>(bpr, wp0, scp0, mnp0,
     std::array<const Q8_1Block *, 4>{ap0, ar0, ap1, ar1},
     std::array<const float *, 4>{psc0, rsc0, psc1, rsc1}, fp0);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    storeNativeQuantisedLiveAVX2(d0, valid, col0, _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1])));
    storeNativeQuantisedLiveAVX2(d0 + n, valid, col0, _mm256_add_ps(_mm256_load_ps(fp0[2]), _mm256_load_ps(fp0[3])));
   }
   if (row < live)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    float psc0[8], rsc0[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
    }
    alignas(32) float fp0[2][8]{};
    accum_single.template operator()<2>(bpr, wp0, scp0, mnp0,
     std::array<const Q8_1Block *, 2>{ap0, ar0},
     std::array<const float *, 2>{psc0, rsc0}, fp0);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    storeNativeQuantisedLiveAVX2(d0, valid, col0, _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1])));
   }
  }
  return;
 }

 constexpr int kRowBatch = 16; // 16 real rows (32 Q8 rows): acc_p+acc_r (8 KiB) + wp[2] (4 KiB) + acts (9.2 KiB) < 32 KiB L1d!
 alignas(32) float acc_p[kRowBatch][64];
 alignas(32) float acc_r[kRowBatch][64];
 alignas(32) float pri_sc[kRowBatch][8];
 alignas(32) float res_sc[kRowBatch][8];

 for (int r_blk = 0; r_blk < live; r_blk += kRowBatch)
 {
  const int r_cnt = std::min(kRowBatch, live - r_blk);
  for (int first = 0; first < bpr;)
  {
   const int last = std::min(bpr, static_cast<int>(geometry.superblockEnd(first)));
   const int nb = last - first;
   const bool is_first = (first == 0);
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    const int row = r_blk + lr;
    const Q8_1Block *ap = primary_base + static_cast<std::size_t>(row) * bpr + first;
    const Q8_1Block *ar = residual_base + static_cast<std::size_t>(row) * bpr + first;
    for (int t = 0; t < nb; ++t)
    {
     pri_sc[lr][t] = nativeQuantisedFP16ScaleToFP32(ap[t].d);
     res_sc[lr][t] = nativeQuantisedFP16ScaleToFP32(ar[t].d);
    }
   }
   const std::uint8_t *const header = chunk_base + geometry.headerOffset(0, first);
   const std::uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, first);
   alignas(32) std::uint8_t wp0[8][8][32], wp1[8][8][32];
   alignas(32) float scp0[8][8], mnp0[8][8], scp1[8][8], mnp1[8][8];
   int s = 0;
   for (; s + 1 < n_strips; s += 2)
   {
    decode_strip(header, sb_unit0, nb, s, wp0, scp0, mnp0);
    decode_strip(header, sb_unit0, nb, s + 1, wp1, scp1, mnp1);
    const int col0 = s * 8;
    const int col1 = (s + 1) * 8;
    auto run_pair = [&]<int QRows>(int lr0, const std::array<const Q8_1Block *, QRows> &a_rows,
                                   const std::array<const float *, QRows> &sc_rows) noexcept {
     alignas(32) float fp0[QRows][8], fp1[QRows][8];
     if (is_first)
     {
      const __m256 z = _mm256_setzero_ps();
#pragma GCC unroll 4
      for (int q = 0; q < QRows; ++q) { _mm256_store_ps(fp0[q], z); _mm256_store_ps(fp1[q], z); }
     }
     else
     {
      _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr0] + col0));
      _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr0] + col0));
      _mm256_store_ps(fp1[0], _mm256_load_ps(acc_p[lr0] + col1));
      _mm256_store_ps(fp1[1], _mm256_load_ps(acc_r[lr0] + col1));
      if constexpr (QRows == 4)
      {
       _mm256_store_ps(fp0[2], _mm256_load_ps(acc_p[lr0 + 1] + col0));
       _mm256_store_ps(fp0[3], _mm256_load_ps(acc_r[lr0 + 1] + col0));
       _mm256_store_ps(fp1[2], _mm256_load_ps(acc_p[lr0 + 1] + col1));
       _mm256_store_ps(fp1[3], _mm256_load_ps(acc_r[lr0 + 1] + col1));
      }
     }
     accum_pair.template operator()<QRows>(nb, wp0, scp0, mnp0, wp1, scp1, mnp1, a_rows, sc_rows, fp0, fp1);
     _mm256_store_ps(acc_p[lr0] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr0] + col0, _mm256_load_ps(fp0[1]));
     _mm256_store_ps(acc_p[lr0] + col1, _mm256_load_ps(fp1[0]));
     _mm256_store_ps(acc_r[lr0] + col1, _mm256_load_ps(fp1[1]));
     if constexpr (QRows == 4)
     {
      _mm256_store_ps(acc_p[lr0 + 1] + col0, _mm256_load_ps(fp0[2]));
      _mm256_store_ps(acc_r[lr0 + 1] + col0, _mm256_load_ps(fp0[3]));
      _mm256_store_ps(acc_p[lr0 + 1] + col1, _mm256_load_ps(fp1[2]));
      _mm256_store_ps(acc_r[lr0 + 1] + col1, _mm256_load_ps(fp1[3]));
     }
    };
    int lr = 0;
    for (; lr + 1 < r_cnt; lr += 2)
    {
     const int row0 = r_blk + lr;
     const int row1 = row0 + 1;
     run_pair.template operator()<4>(lr,
      std::array<const Q8_1Block *, 4>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first,
       primary_base + static_cast<std::size_t>(row1) * bpr + first,
       residual_base + static_cast<std::size_t>(row1) * bpr + first},
      std::array<const float *, 4>{pri_sc[lr], res_sc[lr], pri_sc[lr + 1], res_sc[lr + 1]});
    }
    if (lr < r_cnt)
    {
     const int row0 = r_blk + lr;
     run_pair.template operator()<2>(lr,
      std::array<const Q8_1Block *, 2>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first},
      std::array<const float *, 2>{pri_sc[lr], res_sc[lr]});
    }
   }
   if (s < n_strips)
   {
    decode_strip(header, sb_unit0, nb, s, wp0, scp0, mnp0);
    const int col = s * 8;
    auto run_single = [&]<int QRows>(int lr0, const std::array<const Q8_1Block *, QRows> &a_rows,
                                     const std::array<const float *, QRows> &sc_rows) noexcept {
     alignas(32) float fp[QRows][8];
     if (is_first)
     {
      const __m256 z = _mm256_setzero_ps();
#pragma GCC unroll 4
      for (int q = 0; q < QRows; ++q) _mm256_store_ps(fp[q], z);
     }
     else
     {
      _mm256_store_ps(fp[0], _mm256_load_ps(acc_p[lr0] + col));
      _mm256_store_ps(fp[1], _mm256_load_ps(acc_r[lr0] + col));
      if constexpr (QRows == 4)
      {
       _mm256_store_ps(fp[2], _mm256_load_ps(acc_p[lr0 + 1] + col));
       _mm256_store_ps(fp[3], _mm256_load_ps(acc_r[lr0 + 1] + col));
      }
     }
     accum_single.template operator()<QRows>(nb, wp0, scp0, mnp0, a_rows, sc_rows, fp);
     _mm256_store_ps(acc_p[lr0] + col, _mm256_load_ps(fp[0]));
     _mm256_store_ps(acc_r[lr0] + col, _mm256_load_ps(fp[1]));
     if constexpr (QRows == 4)
     {
      _mm256_store_ps(acc_p[lr0 + 1] + col, _mm256_load_ps(fp[2]));
      _mm256_store_ps(acc_r[lr0 + 1] + col, _mm256_load_ps(fp[3]));
     }
    };
    int lr = 0;
    for (; lr + 1 < r_cnt; lr += 2)
    {
     const int row0 = r_blk + lr;
     const int row1 = row0 + 1;
     run_single.template operator()<4>(lr,
      std::array<const Q8_1Block *, 4>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first,
       primary_base + static_cast<std::size_t>(row1) * bpr + first,
       residual_base + static_cast<std::size_t>(row1) * bpr + first},
      std::array<const float *, 4>{pri_sc[lr], res_sc[lr], pri_sc[lr + 1], res_sc[lr + 1]});
    }
    if (lr < r_cnt)
    {
     const int row0 = r_blk + lr;
     run_single.template operator()<2>(lr,
      std::array<const Q8_1Block *, 2>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first},
      std::array<const float *, 2>{pri_sc[lr], res_sc[lr]});
    }
   }
   first = last;
  }
  if (use_nt_pair)
  {
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    float *dst = output + static_cast<std::size_t>(r_blk + lr) * n + chunk * 64;
    for (int s = 0; s < 8; s += 2)
    {
     _mm256_stream_ps(dst + s * 8 + 0, _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8 + 0), _mm256_load_ps(acc_r[lr] + s * 8 + 0)));
     _mm256_stream_ps(dst + s * 8 + 8, _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8 + 8), _mm256_load_ps(acc_r[lr] + s * 8 + 8)));
    }
   }
  }
  else
  {
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    float *dst = output + static_cast<std::size_t>(r_blk + lr) * n + chunk * 64;
    for (int s = 0; s < n_strips; ++s)
     storeNativeQuantisedLiveAVX2(dst, valid, s * 8,
      _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8), _mm256_load_ps(acc_r[lr] + s * 8)));
   }
  }
 }
}

/**
 * @brief Zero-spill decode-once superblock L1d AVX2 TwoTermQ8 Q4_K prefill over one 64-col chunk.
 *
 * Unpacks each Q4_K superblock ONCE into 16-col L1d strip pairs (8-group unsigned INT16 ->
 * 1 vpmaddwd/block, zero register spills, ~740 GMAC/s on Zen 2) and reuses across all live
 * primary+residual row pairs with 0-ULP bit-identical arithmetic to nibbleSingleScaleRowsAVX2<5,4>.
 */
template <CPUProjectionNumericalPolicy Policy>
inline void cpuQ4KTwoTermPrefillChunkAVX2(
 const CPUNativeQuantisedPackedWeights &packed,
 const Q8_1Block *primary_base,
 const Q8_1Block *residual_base,
 float *output,
 int live,
 int chunk,
 int valid,
 bool use_nt_pair) noexcept
{
 using Ops = multi_scale::SIMD<8>;
 using I = typename Ops::I;
 using F = typename Ops::F;
 using L = coded_metadata::Lanes<Ops>;
 constexpr auto encoding = CPUNativeQuantisedEncoding::Q4KSuperblockCoded;
 constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, 5));
 constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, true, 5);
 const int n = packed.N;
 const int bpr = packed.blocks_per_row;
 const auto geometry = preparedBlockGeometry(encoding, true, 5,
  static_cast<std::size_t>(bpr), static_cast<std::size_t>(packed.superblock_phase));
 const std::uint8_t *const chunk_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
 const __m256i mask0f = _mm256_set1_epi8(0x0F);
 const __m256i ones16 = _mm256_set1_epi16(1);
 const int n_strips = (valid + 7) / 8;

 auto decode_strip = [&](const std::uint8_t *header, const std::uint8_t *sb_unit0, int nb, int s,
                         std::uint8_t (&wp)[8][8][32], float (&scp)[8][8], float (&mnp)[8][8]) noexcept {
  const int col = s * 8;
  const I sb_word = L::template superblockWords<5>(header, col);
  const F sb_d = L::half(sb_word);
  const F sb_dmin = L::half(sb_word >> 16);
  const std::uint8_t *unit = sb_unit0;
  for (int t = 0; t < nb; ++t, unit += block_stride)
  {
   const std::uint8_t *const nb_p = unit + col * 4;
   for (int g = 0; g < 4; ++g)
   {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb_p + g * 256));
    _mm256_store_si256(reinterpret_cast<__m256i *>(wp[t][g]), _mm256_and_si256(raw, mask0f));
    _mm256_store_si256(reinterpret_cast<__m256i *>(wp[t][g + 4]), _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
   }
   const I code = L::template code<5>(unit + data_stride, col);
   const auto factors = coded_metadata::reconstruct<5, Ops>(code, {sb_d, sb_dmin});
   _mm256_store_ps(scp[t], std::bit_cast<__m256>(factors.primary));
   _mm256_store_ps(mnp[t], std::bit_cast<__m256>(factors.secondary));
  }
 };

 auto accum_pair = [&]<int QRows>(int nb,
                                  const std::uint8_t (&wp0)[8][8][32], const float (&scp0)[8][8], const float (&mnp0)[8][8],
                                  const std::uint8_t (&wp1)[8][8][32], const float (&scp1)[8][8], const float (&mnp1)[8][8],
                                  const std::array<const Q8_1Block *, QRows> &a_rows,
                                  const std::array<const float *, QRows> &sc_rows,
                                  float (&fp0)[QRows][8], float (&fp1)[QRows][8]) noexcept {
  for (int t = 0; t < nb; ++t)
  {
   __m256i s0[QRows], s1[QRows];
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q) { s0[q] = _mm256_setzero_si256(); s1[q] = _mm256_setzero_si256(); }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
   for (int g = 0; g < 8; ++g)
   {
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp0[t][g]));
    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp1[t][g]));
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q)
    {
     const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4));
     s0[q] = _mm256_add_epi16(s0[q], _mm256_maddubs_epi16(w0, av));
     s1[q] = _mm256_add_epi16(s1[q], _mm256_maddubs_epi16(w1, av));
    }
    if constexpr (QRows == 4)
     asm volatile("" : "+x"(s0[0]), "+x"(s0[1]), "+x"(s0[2]), "+x"(s0[3]), "+x"(s1[0]), "+x"(s1[1]), "+x"(s1[2]), "+x"(s1[3]));
   }
   asm volatile("" ::: "memory");
   const __m256 sc0 = _mm256_load_ps(scp0[t]);
   const __m256 mn0 = _mm256_load_ps(mnp0[t]);
   const __m256 sc1 = _mm256_load_ps(scp1[t]);
   const __m256 mn1 = _mm256_load_ps(mnp1[t]);
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q)
   {
    _mm256_store_ps(fp0[q], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
     _mm256_load_ps(fp0[q]), _mm256_madd_epi16(s0[q], ones16), sc0, a_rows[q][t].sum_qs, mn0, sc_rows[q][t]));
    _mm256_store_ps(fp1[q], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
     _mm256_load_ps(fp1[q]), _mm256_madd_epi16(s1[q], ones16), sc1, a_rows[q][t].sum_qs, mn1, sc_rows[q][t]));
   }
   asm volatile("" ::: "memory");
  }
 };

 auto accum_single = [&]<int QRows>(int nb,
                                    const std::uint8_t (&wp)[8][8][32], const float (&scp)[8][8], const float (&mnp)[8][8],
                                    const std::array<const Q8_1Block *, QRows> &a_rows,
                                    const std::array<const float *, QRows> &sc_rows,
                                    float (&fp)[QRows][8]) noexcept {
  for (int t = 0; t < nb; ++t)
  {
   __m256i s0[QRows];
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q) s0[q] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
   for (int g = 0; g < 8; ++g)
   {
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp[t][g]));
#pragma GCC unroll 4
    for (int q = 0; q < QRows; ++q)
    {
     const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4));
     s0[q] = _mm256_add_epi16(s0[q], _mm256_maddubs_epi16(w0, av));
    }
   }
   const __m256 sc0 = _mm256_load_ps(scp[t]);
   const __m256 mn0 = _mm256_load_ps(mnp[t]);
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q)
    _mm256_store_ps(fp[q], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
     _mm256_load_ps(fp[q]), _mm256_madd_epi16(s0[q], ones16), sc0, a_rows[q][t].sum_qs, mn0, sc_rows[q][t]));
  }
 };

 if (bpr <= 8 && static_cast<int>(geometry.superblockEnd(0)) >= bpr)
 {
  const std::uint8_t *const header = chunk_base + geometry.headerOffset(0, 0);
  const std::uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, 0);
  alignas(32) std::uint8_t wp0[8][8][32], wp1[8][8][32];
  alignas(32) float scp0[8][8], mnp0[8][8], scp1[8][8], mnp1[8][8];
  int s = 0;
  for (; s + 1 < n_strips; s += 2)
  {
   decode_strip(header, sb_unit0, bpr, s, wp0, scp0, mnp0);
   decode_strip(header, sb_unit0, bpr, s + 1, wp1, scp1, mnp1);
   const int col0 = s * 8;
   const int col1 = (s + 1) * 8;
   int row = 0;
   for (; row + 1 < live; row += 2)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ap1 = primary_base + static_cast<std::size_t>(row + 1) * bpr;
    const Q8_1Block *ar1 = residual_base + static_cast<std::size_t>(row + 1) * bpr;
    float psc0[8], rsc0[8], psc1[8], rsc1[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
     psc1[t] = nativeQuantisedFP16ScaleToFP32(ap1[t].d);
     rsc1[t] = nativeQuantisedFP16ScaleToFP32(ar1[t].d);
    }
    alignas(32) float fp0[4][8]{}, fp1[4][8]{};
    accum_pair.template operator()<4>(bpr, wp0, scp0, mnp0, wp1, scp1, mnp1,
     std::array<const Q8_1Block *, 4>{ap0, ar0, ap1, ar1},
     std::array<const float *, 4>{psc0, rsc0, psc1, rsc1}, fp0, fp1);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    float *d1 = d0 + n;
    const __m256 v00 = _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1]));
    const __m256 v01 = _mm256_add_ps(_mm256_load_ps(fp1[0]), _mm256_load_ps(fp1[1]));
    const __m256 v10 = _mm256_add_ps(_mm256_load_ps(fp0[2]), _mm256_load_ps(fp0[3]));
    const __m256 v11 = _mm256_add_ps(_mm256_load_ps(fp1[2]), _mm256_load_ps(fp1[3]));
    if (use_nt_pair)
    {
     _mm256_stream_ps(d0 + col0, v00); _mm256_stream_ps(d0 + col1, v01);
     _mm256_stream_ps(d1 + col0, v10); _mm256_stream_ps(d1 + col1, v11);
    }
    else
    {
     storeNativeQuantisedLiveAVX2(d0, valid, col0, v00); storeNativeQuantisedLiveAVX2(d0, valid, col1, v01);
     storeNativeQuantisedLiveAVX2(d1, valid, col0, v10); storeNativeQuantisedLiveAVX2(d1, valid, col1, v11);
    }
   }
   if (row < live)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    float psc0[8], rsc0[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
    }
    alignas(32) float fp0[2][8]{}, fp1[2][8]{};
    accum_pair.template operator()<2>(bpr, wp0, scp0, mnp0, wp1, scp1, mnp1,
     std::array<const Q8_1Block *, 2>{ap0, ar0},
     std::array<const float *, 2>{psc0, rsc0}, fp0, fp1);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    const __m256 v00 = _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1]));
    const __m256 v01 = _mm256_add_ps(_mm256_load_ps(fp1[0]), _mm256_load_ps(fp1[1]));
    if (use_nt_pair) { _mm256_stream_ps(d0 + col0, v00); _mm256_stream_ps(d0 + col1, v01); }
    else { storeNativeQuantisedLiveAVX2(d0, valid, col0, v00); storeNativeQuantisedLiveAVX2(d0, valid, col1, v01); }
   }
  }
  if (s < n_strips)
  {
   decode_strip(header, sb_unit0, bpr, s, wp0, scp0, mnp0);
   const int col0 = s * 8;
   int row = 0;
   for (; row + 1 < live; row += 2)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ap1 = primary_base + static_cast<std::size_t>(row + 1) * bpr;
    const Q8_1Block *ar1 = residual_base + static_cast<std::size_t>(row + 1) * bpr;
    float psc0[8], rsc0[8], psc1[8], rsc1[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
     psc1[t] = nativeQuantisedFP16ScaleToFP32(ap1[t].d);
     rsc1[t] = nativeQuantisedFP16ScaleToFP32(ar1[t].d);
    }
    alignas(32) float fp0[4][8]{};
    accum_single.template operator()<4>(bpr, wp0, scp0, mnp0,
     std::array<const Q8_1Block *, 4>{ap0, ar0, ap1, ar1},
     std::array<const float *, 4>{psc0, rsc0, psc1, rsc1}, fp0);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    storeNativeQuantisedLiveAVX2(d0, valid, col0, _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1])));
    storeNativeQuantisedLiveAVX2(d0 + n, valid, col0, _mm256_add_ps(_mm256_load_ps(fp0[2]), _mm256_load_ps(fp0[3])));
   }
   if (row < live)
   {
    const Q8_1Block *ap0 = primary_base + static_cast<std::size_t>(row) * bpr;
    const Q8_1Block *ar0 = residual_base + static_cast<std::size_t>(row) * bpr;
    float psc0[8], rsc0[8];
    for (int t = 0; t < bpr; ++t)
    {
     psc0[t] = nativeQuantisedFP16ScaleToFP32(ap0[t].d);
     rsc0[t] = nativeQuantisedFP16ScaleToFP32(ar0[t].d);
    }
    alignas(32) float fp0[2][8]{};
    accum_single.template operator()<2>(bpr, wp0, scp0, mnp0,
     std::array<const Q8_1Block *, 2>{ap0, ar0},
     std::array<const float *, 2>{psc0, rsc0}, fp0);
    float *d0 = output + static_cast<std::size_t>(row) * n + chunk * 64;
    storeNativeQuantisedLiveAVX2(d0, valid, col0, _mm256_add_ps(_mm256_load_ps(fp0[0]), _mm256_load_ps(fp0[1])));
   }
  }
  return;
 }

 constexpr int kRowBatch = 16;
 alignas(32) float acc_p[kRowBatch][64];
 alignas(32) float acc_r[kRowBatch][64];
 alignas(32) float pri_sc[kRowBatch][8];
 alignas(32) float res_sc[kRowBatch][8];
 for (int r_blk = 0; r_blk < live; r_blk += kRowBatch)
 {
  const int r_cnt = std::min(kRowBatch, live - r_blk);
  for (int first = 0; first < bpr;)
  {
   const int last = std::min(bpr, static_cast<int>(geometry.superblockEnd(first)));
   const int nb = last - first;
   const bool is_first = (first == 0);
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    const int row = r_blk + lr;
    const Q8_1Block *ap = primary_base + static_cast<std::size_t>(row) * bpr + first;
    const Q8_1Block *ar = residual_base + static_cast<std::size_t>(row) * bpr + first;
    for (int t = 0; t < nb; ++t)
    {
     pri_sc[lr][t] = nativeQuantisedFP16ScaleToFP32(ap[t].d);
     res_sc[lr][t] = nativeQuantisedFP16ScaleToFP32(ar[t].d);
    }
   }
   const std::uint8_t *const header = chunk_base + geometry.headerOffset(0, first);
   const std::uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, first);
   alignas(32) std::uint8_t wp0[8][8][32], wp1[8][8][32];
   alignas(32) float scp0[8][8], mnp0[8][8], scp1[8][8], mnp1[8][8];
   int s = 0;
   for (; s + 1 < n_strips; s += 2)
   {
    decode_strip(header, sb_unit0, nb, s, wp0, scp0, mnp0);
    decode_strip(header, sb_unit0, nb, s + 1, wp1, scp1, mnp1);
    const int col0 = s * 8, col1 = (s + 1) * 8;
    auto run_pair = [&]<int QRows>(int lr0, const std::array<const Q8_1Block *, QRows> &a_rows,
                                   const std::array<const float *, QRows> &sc_rows) noexcept {
     alignas(32) float fp0[QRows][8], fp1[QRows][8];
     if (is_first)
     {
      const __m256 z = _mm256_setzero_ps();
#pragma GCC unroll 4
      for (int q = 0; q < QRows; ++q) { _mm256_store_ps(fp0[q], z); _mm256_store_ps(fp1[q], z); }
     }
     else
     {
      _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr0] + col0));
      _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr0] + col0));
      _mm256_store_ps(fp1[0], _mm256_load_ps(acc_p[lr0] + col1));
      _mm256_store_ps(fp1[1], _mm256_load_ps(acc_r[lr0] + col1));
      if constexpr (QRows == 4)
      {
       _mm256_store_ps(fp0[2], _mm256_load_ps(acc_p[lr0 + 1] + col0));
       _mm256_store_ps(fp0[3], _mm256_load_ps(acc_r[lr0 + 1] + col0));
       _mm256_store_ps(fp1[2], _mm256_load_ps(acc_p[lr0 + 1] + col1));
       _mm256_store_ps(fp1[3], _mm256_load_ps(acc_r[lr0 + 1] + col1));
      }
     }
     accum_pair.template operator()<QRows>(nb, wp0, scp0, mnp0, wp1, scp1, mnp1, a_rows, sc_rows, fp0, fp1);
     _mm256_store_ps(acc_p[lr0] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr0] + col0, _mm256_load_ps(fp0[1]));
     _mm256_store_ps(acc_p[lr0] + col1, _mm256_load_ps(fp1[0]));
     _mm256_store_ps(acc_r[lr0] + col1, _mm256_load_ps(fp1[1]));
     if constexpr (QRows == 4)
     {
      _mm256_store_ps(acc_p[lr0 + 1] + col0, _mm256_load_ps(fp0[2]));
      _mm256_store_ps(acc_r[lr0 + 1] + col0, _mm256_load_ps(fp0[3]));
      _mm256_store_ps(acc_p[lr0 + 1] + col1, _mm256_load_ps(fp1[2]));
      _mm256_store_ps(acc_r[lr0 + 1] + col1, _mm256_load_ps(fp1[3]));
     }
    };
    int lr = 0;
    for (; lr + 1 < r_cnt; lr += 2)
    {
     const int row0 = r_blk + lr;
     run_pair.template operator()<4>(lr,
      std::array<const Q8_1Block *, 4>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first,
       primary_base + static_cast<std::size_t>(row0 + 1) * bpr + first,
       residual_base + static_cast<std::size_t>(row0 + 1) * bpr + first},
      std::array<const float *, 4>{pri_sc[lr], res_sc[lr], pri_sc[lr + 1], res_sc[lr + 1]});
    }
    if (lr < r_cnt)
    {
     const int row0 = r_blk + lr;
     run_pair.template operator()<2>(lr,
      std::array<const Q8_1Block *, 2>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first},
      std::array<const float *, 2>{pri_sc[lr], res_sc[lr]});
    }
   }
   if (s < n_strips)
   {
    decode_strip(header, sb_unit0, nb, s, wp0, scp0, mnp0);
    const int col0 = s * 8;
    int lr = 0;
    for (; lr + 1 < r_cnt; lr += 2)
    {
     alignas(32) float fp0[4][8];
     if (is_first) { const __m256 z = _mm256_setzero_ps(); for (int q = 0; q < 4; ++q) _mm256_store_ps(fp0[q], z); }
     else
     {
      _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr] + col0));
      _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr] + col0));
      _mm256_store_ps(fp0[2], _mm256_load_ps(acc_p[lr + 1] + col0));
      _mm256_store_ps(fp0[3], _mm256_load_ps(acc_r[lr + 1] + col0));
     }
     const int row0 = r_blk + lr;
     accum_single.template operator()<4>(nb, wp0, scp0, mnp0,
      std::array<const Q8_1Block *, 4>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first,
       primary_base + static_cast<std::size_t>(row0 + 1) * bpr + first,
       residual_base + static_cast<std::size_t>(row0 + 1) * bpr + first},
      std::array<const float *, 4>{pri_sc[lr], res_sc[lr], pri_sc[lr + 1], res_sc[lr + 1]}, fp0);
     _mm256_store_ps(acc_p[lr] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr] + col0, _mm256_load_ps(fp0[1]));
     _mm256_store_ps(acc_p[lr + 1] + col0, _mm256_load_ps(fp0[2]));
     _mm256_store_ps(acc_r[lr + 1] + col0, _mm256_load_ps(fp0[3]));
    }
    if (lr < r_cnt)
    {
     alignas(32) float fp0[2][8];
     if (is_first) { const __m256 z = _mm256_setzero_ps(); _mm256_store_ps(fp0[0], z); _mm256_store_ps(fp0[1], z); }
     else { _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr] + col0)); _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr] + col0)); }
     const int row0 = r_blk + lr;
     accum_single.template operator()<2>(nb, wp0, scp0, mnp0,
      std::array<const Q8_1Block *, 2>{
       primary_base + static_cast<std::size_t>(row0) * bpr + first,
       residual_base + static_cast<std::size_t>(row0) * bpr + first},
      std::array<const float *, 2>{pri_sc[lr], res_sc[lr]}, fp0);
     _mm256_store_ps(acc_p[lr] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr] + col0, _mm256_load_ps(fp0[1]));
    }
   }
   first = last;
  }
  if (use_nt_pair)
  {
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    float *dst = output + static_cast<std::size_t>(r_blk + lr) * n + chunk * 64;
    for (int s = 0; s < 8; s += 2)
    {
     _mm256_stream_ps(dst + s * 8 + 0, _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8 + 0), _mm256_load_ps(acc_r[lr] + s * 8 + 0)));
     _mm256_stream_ps(dst + s * 8 + 8, _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8 + 8), _mm256_load_ps(acc_r[lr] + s * 8 + 8)));
    }
   }
  }
  else
  {
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    float *dst = output + static_cast<std::size_t>(r_blk + lr) * n + chunk * 64;
    for (int s = 0; s < n_strips; ++s)
     storeNativeQuantisedLiveAVX2(dst, valid, s * 8,
      _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8), _mm256_load_ps(acc_r[lr] + s * 8)));
   }
  }
 }
}

/**
 * @brief Zero-spill L1d K-tiled AVX2 TwoTermQ8 Q8_0 prefill over one 64-col chunk.
 */
template <CPUProjectionNumericalPolicy Policy>
inline void cpuQ8TwoTermPrefillChunkAVX2(
 const CPUNativeQuantisedPackedWeights &packed,
 const Q8_1Block *primary_base,
 const Q8_1Block *residual_base,
 float *output,
 int live,
 int chunk,
 int valid,
 bool use_nt_pair) noexcept
{
 const int n = packed.N;
 const int bpr = packed.blocks_per_row;
 const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
 const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
 const std::uint8_t *const chunk_base = packed.interleavedBase() +
  static_cast<std::size_t>(chunk) * static_cast<std::size_t>(bpr) * block_stride;
 const __m256i ones16 = _mm256_set1_epi16(1);
 const int n_strips = (valid + 7) / 8;

 auto accum_pair = [&]<int QRows>(int nb, const std::uint8_t *kb_base, int col0, int col1,
                                  const float (&scp0)[8][8], const float (&scp1)[8][8],
                                  const std::array<const Q8_1Block *, QRows> &a_rows,
                                  const std::array<const float *, QRows> &sc_rows,
                                  const bool (&any_min)[8],
                                  float (&fp0)[QRows][8], float (&fp1)[QRows][8]) noexcept {
  const std::uint8_t *unit = kb_base;
  for (int t = 0; t < nb; ++t, unit += block_stride)
  {
   __m256i d0[QRows], d1[QRows];
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q) { d0[q] = _mm256_setzero_si256(); d1[q] = _mm256_setzero_si256(); }
   if (__builtin_expect(!any_min[t], 1))
   {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g)
    {
     const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col0 * 4));
     const __m256i aw0 = _mm256_abs_epi8(w0);
     const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col1 * 4));
     const __m256i aw1 = _mm256_abs_epi8(w1);
#pragma GCC unroll 4
     for (int q = 0; q < QRows; ++q)
     {
      const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4));
      d0[q] = _mm256_add_epi32(d0[q], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(av, w0)), ones16));
      d1[q] = _mm256_add_epi32(d1[q], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(av, w1)), ones16));
     }
     if constexpr (QRows == 4)
      asm volatile("" : "+x"(d0[0]), "+x"(d0[1]), "+x"(d0[2]), "+x"(d0[3]), "+x"(d1[0]), "+x"(d1[1]), "+x"(d1[2]), "+x"(d1[3]));
    }
   }
   else
   {
    for (int g = 0; g < 8; ++g)
    {
     const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col0 * 4));
     const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col1 * 4));
#pragma GCC unroll 4
     for (int q = 0; q < QRows; ++q)
     {
      const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[q][t], g * 4));
      const __m256i aa = _mm256_abs_epi8(av);
      d0[q] = _mm256_add_epi32(d0[q], _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(w0, av)), ones16));
      d1[q] = _mm256_add_epi32(d1[q], _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(w1, av)), ones16));
     }
    }
   }
   asm volatile("" ::: "memory");
   const __m256 sc0 = _mm256_load_ps(scp0[t]);
   const __m256 sc1 = _mm256_load_ps(scp1[t]);
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q)
   {
    _mm256_store_ps(fp0[q], accumulateSingleScaleBlockAVX2Static<Policy>(
     _mm256_load_ps(fp0[q]), d0[q], sc0, sc_rows[q][t]));
    _mm256_store_ps(fp1[q], accumulateSingleScaleBlockAVX2Static<Policy>(
     _mm256_load_ps(fp1[q]), d1[q], sc1, sc_rows[q][t]));
   }
   asm volatile("" ::: "memory");
  }
 };

 auto accum_single = [&]<int QRows>(int nb, const std::uint8_t *kb_base, int col0,
                                    const float (&scp0)[8][8],
                                    const std::array<const Q8_1Block *, QRows> &a_rows,
                                    const std::array<const float *, QRows> &sc_rows,
                                    const bool (&any_min)[8],
                                    float (&fp0)[QRows][8]) noexcept {
  const std::uint8_t *unit = kb_base;
  for (int t = 0; t < nb; ++t, unit += block_stride)
  {
   std::array<const Q8_1Block *, static_cast<std::size_t>(QRows)> blk;
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q) blk[static_cast<std::size_t>(q)] = &a_rows[q][t];
   const auto dots = __builtin_expect(any_min[t], 0)
    ? dotSignedQ8BlockAVX2<static_cast<std::size_t>(QRows)>(unit + col0 * 4, blk)
    : dotSignedQ8BlockFastAVX2<static_cast<std::size_t>(QRows)>(unit + col0 * 4, blk);
   const __m256 sc0 = _mm256_load_ps(scp0[t]);
#pragma GCC unroll 4
   for (int q = 0; q < QRows; ++q)
    _mm256_store_ps(fp0[q], accumulateSingleScaleBlockAVX2Static<Policy>(
     _mm256_load_ps(fp0[q]), dots.values[q], sc0, sc_rows[q][t]));
  }
 };

 constexpr int kRowBatch = 16;
 alignas(32) float acc_p[kRowBatch][64];
 alignas(32) float acc_r[kRowBatch][64];
 alignas(32) Q8_1Block pri_tile[kRowBatch][8];
 alignas(32) Q8_1Block res_tile[kRowBatch][8];
 alignas(32) float pri_sc[kRowBatch][8];
 alignas(32) float res_sc[kRowBatch][8];
 bool pair_any_min[kRowBatch / 2 + 1][8];

 for (int r_blk = 0; r_blk < live; r_blk += kRowBatch)
 {
  const int r_cnt = std::min(kRowBatch, live - r_blk);
  for (int kb0 = 0; kb0 < bpr; kb0 += 8)
  {
   const int nb = std::min(8, bpr - kb0);
   const bool is_first = (kb0 == 0);
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    const int row = r_blk + lr;
    std::memcpy(pri_tile[lr], primary_base + static_cast<std::size_t>(row) * bpr + kb0, static_cast<std::size_t>(nb) * sizeof(Q8_1Block));
    std::memcpy(res_tile[lr], residual_base + static_cast<std::size_t>(row) * bpr + kb0, static_cast<std::size_t>(nb) * sizeof(Q8_1Block));
    for (int t = 0; t < nb; ++t)
    {
     pri_sc[lr][t] = nativeQuantisedFP16ScaleToFP32(pri_tile[lr][t].d);
     res_sc[lr][t] = nativeQuantisedFP16ScaleToFP32(res_tile[lr][t].d);
    }
   }
   for (int pg = 0; pg * 2 < r_cnt; ++pg)
   {
    const int lr0 = pg * 2;
    const bool has1 = (lr0 + 1 < r_cnt);
    for (int t = 0; t < nb; ++t)
    {
     bool m = q8BlockHasInt8MinAVX2(pri_tile[lr0][t]) || q8BlockHasInt8MinAVX2(res_tile[lr0][t]);
     if (has1)
      m = m || q8BlockHasInt8MinAVX2(pri_tile[lr0 + 1][t]) || q8BlockHasInt8MinAVX2(res_tile[lr0 + 1][t]);
     pair_any_min[pg][t] = m;
    }
   }
   const std::uint8_t *const kb_base = chunk_base + static_cast<std::size_t>(kb0) * block_stride;
   alignas(32) float scp0[8][8], scp1[8][8];
   int s = 0;
   for (; s + 1 < n_strips; s += 2)
   {
    const int col0 = s * 8, col1 = (s + 1) * 8;
    for (int t = 0; t < nb; ++t)
    {
     const auto *sc_p = reinterpret_cast<const std::uint16_t *>(kb_base + static_cast<std::size_t>(t) * block_stride + data_stride);
     _mm256_store_ps(scp0[t], loadScales256(packed, sc_p + col0));
     _mm256_store_ps(scp1[t], loadScales256(packed, sc_p + col1));
    }
    int lr = 0, pg = 0;
    for (; lr + 1 < r_cnt; lr += 2, ++pg)
    {
     alignas(32) float fp0[4][8], fp1[4][8];
     if (is_first)
     {
      const __m256 z = _mm256_setzero_ps();
      for (int q = 0; q < 4; ++q) { _mm256_store_ps(fp0[q], z); _mm256_store_ps(fp1[q], z); }
     }
     else
     {
      _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr] + col0));
      _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr] + col0));
      _mm256_store_ps(fp0[2], _mm256_load_ps(acc_p[lr + 1] + col0));
      _mm256_store_ps(fp0[3], _mm256_load_ps(acc_r[lr + 1] + col0));
      _mm256_store_ps(fp1[0], _mm256_load_ps(acc_p[lr] + col1));
      _mm256_store_ps(fp1[1], _mm256_load_ps(acc_r[lr] + col1));
      _mm256_store_ps(fp1[2], _mm256_load_ps(acc_p[lr + 1] + col1));
      _mm256_store_ps(fp1[3], _mm256_load_ps(acc_r[lr + 1] + col1));
     }
     accum_pair.template operator()<4>(nb, kb_base, col0, col1, scp0, scp1,
      std::array<const Q8_1Block *, 4>{pri_tile[lr], res_tile[lr], pri_tile[lr + 1], res_tile[lr + 1]},
      std::array<const float *, 4>{pri_sc[lr], res_sc[lr], pri_sc[lr + 1], res_sc[lr + 1]},
      pair_any_min[pg], fp0, fp1);
     _mm256_store_ps(acc_p[lr] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr] + col0, _mm256_load_ps(fp0[1]));
     _mm256_store_ps(acc_p[lr + 1] + col0, _mm256_load_ps(fp0[2]));
     _mm256_store_ps(acc_r[lr + 1] + col0, _mm256_load_ps(fp0[3]));
     _mm256_store_ps(acc_p[lr] + col1, _mm256_load_ps(fp1[0]));
     _mm256_store_ps(acc_r[lr] + col1, _mm256_load_ps(fp1[1]));
     _mm256_store_ps(acc_p[lr + 1] + col1, _mm256_load_ps(fp1[2]));
     _mm256_store_ps(acc_r[lr + 1] + col1, _mm256_load_ps(fp1[3]));
    }
    if (lr < r_cnt)
    {
     alignas(32) float fp0[2][8], fp1[2][8];
     if (is_first)
     {
      const __m256 z = _mm256_setzero_ps();
      for (int q = 0; q < 2; ++q) { _mm256_store_ps(fp0[q], z); _mm256_store_ps(fp1[q], z); }
     }
     else
     {
      _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr] + col0));
      _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr] + col0));
      _mm256_store_ps(fp1[0], _mm256_load_ps(acc_p[lr] + col1));
      _mm256_store_ps(fp1[1], _mm256_load_ps(acc_r[lr] + col1));
     }
     accum_pair.template operator()<2>(nb, kb_base, col0, col1, scp0, scp1,
      std::array<const Q8_1Block *, 2>{pri_tile[lr], res_tile[lr]},
      std::array<const float *, 2>{pri_sc[lr], res_sc[lr]},
      pair_any_min[pg], fp0, fp1);
     _mm256_store_ps(acc_p[lr] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr] + col0, _mm256_load_ps(fp0[1]));
     _mm256_store_ps(acc_p[lr] + col1, _mm256_load_ps(fp1[0]));
     _mm256_store_ps(acc_r[lr] + col1, _mm256_load_ps(fp1[1]));
    }
   }
   if (s < n_strips)
   {
    const int col0 = s * 8;
    for (int t = 0; t < nb; ++t)
    {
     const auto *sc_p = reinterpret_cast<const std::uint16_t *>(kb_base + static_cast<std::size_t>(t) * block_stride + data_stride);
     _mm256_store_ps(scp0[t], loadScales256(packed, sc_p + col0));
    }
    int lr = 0, pg = 0;
    for (; lr + 1 < r_cnt; lr += 2, ++pg)
    {
     alignas(32) float fp0[4][8];
     if (is_first) { const __m256 z = _mm256_setzero_ps(); for (int q = 0; q < 4; ++q) _mm256_store_ps(fp0[q], z); }
     else
     {
      _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr] + col0));
      _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr] + col0));
      _mm256_store_ps(fp0[2], _mm256_load_ps(acc_p[lr + 1] + col0));
      _mm256_store_ps(fp0[3], _mm256_load_ps(acc_r[lr + 1] + col0));
     }
     accum_single.template operator()<4>(nb, kb_base, col0, scp0,
      std::array<const Q8_1Block *, 4>{pri_tile[lr], res_tile[lr], pri_tile[lr + 1], res_tile[lr + 1]},
      std::array<const float *, 4>{pri_sc[lr], res_sc[lr], pri_sc[lr + 1], res_sc[lr + 1]},
      pair_any_min[pg], fp0);
     _mm256_store_ps(acc_p[lr] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr] + col0, _mm256_load_ps(fp0[1]));
     _mm256_store_ps(acc_p[lr + 1] + col0, _mm256_load_ps(fp0[2]));
     _mm256_store_ps(acc_r[lr + 1] + col0, _mm256_load_ps(fp0[3]));
    }
    if (lr < r_cnt)
    {
     alignas(32) float fp0[2][8];
     if (is_first) { const __m256 z = _mm256_setzero_ps(); _mm256_store_ps(fp0[0], z); _mm256_store_ps(fp0[1], z); }
     else { _mm256_store_ps(fp0[0], _mm256_load_ps(acc_p[lr] + col0)); _mm256_store_ps(fp0[1], _mm256_load_ps(acc_r[lr] + col0)); }
     accum_single.template operator()<2>(nb, kb_base, col0, scp0,
      std::array<const Q8_1Block *, 2>{pri_tile[lr], res_tile[lr]},
      std::array<const float *, 2>{pri_sc[lr], res_sc[lr]},
      pair_any_min[pg], fp0);
     _mm256_store_ps(acc_p[lr] + col0, _mm256_load_ps(fp0[0]));
     _mm256_store_ps(acc_r[lr] + col0, _mm256_load_ps(fp0[1]));
    }
   }
  }
  if (use_nt_pair)
  {
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    float *dst = output + static_cast<std::size_t>(r_blk + lr) * n + chunk * 64;
    for (int s = 0; s < 8; s += 2)
    {
     _mm256_stream_ps(dst + s * 8 + 0, _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8 + 0), _mm256_load_ps(acc_r[lr] + s * 8 + 0)));
     _mm256_stream_ps(dst + s * 8 + 8, _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8 + 8), _mm256_load_ps(acc_r[lr] + s * 8 + 8)));
    }
   }
  }
  else
  {
   for (int lr = 0; lr < r_cnt; ++lr)
   {
    float *dst = output + static_cast<std::size_t>(r_blk + lr) * n + chunk * 64;
    for (int s = 0; s < n_strips; ++s)
     storeNativeQuantisedLiveAVX2(dst, valid, s * 8,
      _mm256_add_ps(_mm256_load_ps(acc_p[lr] + s * 8), _mm256_load_ps(acc_r[lr] + s * 8)));
   }
  }
 }
}
/**
 * @brief Unified decode-once AVX2 TwoTermQ8 panel projection over one 64-col chunk
 *        for all NativeQuantised codebooks (1.0x DRAM read for live >= 2).
 */
inline void cpuCodebookPanelTwoTermChunkAVX2(
 const CPUNativeQuantisedPackedWeights &packed,
 const Q8_1Block *primary_base,
 const Q8_1Block *residual_base,
 float *output,
 int live,
 int chunk,
 int valid,
 bool use_nt) noexcept
{
 const int n = packed.N;
 const int bpr = packed.blocks_per_row;
 constexpr int kRowBatch = 16;
 const Q8_1Block *row_ptrs[2 * kRowBatch];
 alignas(32) float out_buf[2 * kRowBatch][64];
 for (int r0 = 0; r0 < live; r0 += kRowBatch)
 {
  const int rn = std::min(kRowBatch, live - r0);
  for (int lr = 0; lr < rn; ++lr)
  {
   const std::size_t off = static_cast<std::size_t>(r0 + lr) * static_cast<std::size_t>(bpr);
   row_ptrs[2 * lr + 0] = primary_base + off;
   row_ptrs[2 * lr + 1] = residual_base + off;
  }
  codebook_panels_avx2::runCodebookStripChunkPanelAVX2(
   packed, row_ptrs, 2 * rn, out_buf, chunk, bpr, /*k_tiles=*/1, bpr);
  for (int lr = 0; lr < rn; ++lr)
  {
   float *dst = output + static_cast<std::size_t>(r0 + lr) * static_cast<std::size_t>(n) + static_cast<std::size_t>(chunk) * 64u;
   if (use_nt && valid == 64)
   {
    for (int c = 0; c < 64; c += 8)
     _mm256_stream_ps(dst + c, _mm256_add_ps(_mm256_load_ps(out_buf[2 * lr + 0] + c), _mm256_load_ps(out_buf[2 * lr + 1] + c)));
   }
   else
   {
    for (int c = 0; c < valid; c += 8)
     storeNativeQuantisedLiveAVX2(dst, valid, c,
      _mm256_add_ps(_mm256_load_ps(out_buf[2 * lr + 0] + c), _mm256_load_ps(out_buf[2 * lr + 1] + c)));
   }
  }
 }
}
#endif

/**
 * @brief Run one shared compiled projection workshare after either publication policy.
 * @param packed Admitted immutable prepared source, shared by all team members.
 * @param output Admitted live-row FP32 destination.
 * @param live Already validated authoritative live row count.
 * @param primary Complete published primary blocks; read-only after the barrier.
 * @param residual Complete published residual blocks; read-only after the barrier.
 * @param avx512 Existing runtime projection ISA choice, resolved before publication.
 * @pre Every member of the existing team calls after the same finite-publication
 * check and the publication workshare's implicit barrier. This helper creates
 * no team, allocates no storage and retains the original static workshare.
 * @details Keep dispatch and bounded output stores outside the publication
 * template so HC and already-activated inputs execute the same compiled loop.
 * GCC noipa also prevents cloning/constant-propagation variants; other supported
 * compilers retain an explicit noinline boundary whose actual callee identity
 * must be authenticated by native ISA evidence before performance acceptance.
 */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noipa))
#else
__attribute__((noinline))
#endif
inline void cpuQ8ResidualProjectionWorkshare(const CPUNativeQuantisedPackedWeights&packed,
 float*output,int live,std::span<const Q8_1Block>primary,std::span<const Q8_1Block>residual,CPUQ8ResidualISA avx512,
 int reserve_last_worker = 0, bool no_barrier = false, bool already_private = false,
 void (*on_cols_written)(int col_begin, int col_end, void *ctx) = nullptr,
 void *on_cols_ctx = nullptr) {
 const int n=packed.N,bpr=packed.blocks_per_row;
 const std::int64_t tiles=(static_cast<std::int64_t>(live)+1)/2,chunks=(static_cast<std::int64_t>(n)+63)/64;
 // Stage freshly published Q8 banks (<= 256 blocks = 9.2 KiB/bank, covering M=1..4
 // gdn_qkv and M=1..16 hc_up) into compact thread-private stack storage in staggered order so
 // primary and residual sit back-to-back in L1d (4.6 KiB contiguous for M=1).
 constexpr int kMaxLocalBlocks = 256;
 alignas(64) Q8_1Block local_storage[2 * kMaxLocalBlocks];
 const Q8_1Block *primary_base = primary.data();
 const Q8_1Block *residual_base = residual.data();
 const int team_nt = std::max(1, omp_get_num_threads());
 const int tid_self = omp_get_thread_num();
 const bool use_reserved = (live == 1 && reserve_last_worker > 0 && team_nt > 1);
 const int eff_nt = use_reserved ? (team_nt - 1) : team_nt;
 const int total_act_blks = live * bpr;
 if (!already_private && live >= 1 && total_act_blks > 0 && total_act_blks <= kMaxLocalBlocks &&
     team_nt > 1 && (!use_reserved || tid_self < eff_nt)) {
  Q8_1Block *local_primary = local_storage;
  Q8_1Block *local_residual = local_storage + total_act_blks;
  const int start = (tid_self * total_act_blks) / eff_nt;
  for (int step = 0; step < total_act_blks; ++step) {
   int idx = start + step;
   if (idx >= total_act_blks) idx -= total_act_blks;
   local_primary[idx] = primary_base[idx];
   local_residual[idx] = residual_base[idx];
  }
  primary_base = local_primary;
  residual_base = local_residual;
 }
#if !defined(__aarch64__)
 // For single-row Q8_0 projections whose 64-col chunk count leaves a worker wave tail
 // (e.g. Qwen4-35B gdn_qkv N=4096 -> 64 chunks = 1.31x wave tail on 28 cores; hc_up N=8192 -> 128),
 // split each 64-column chunk into its four independent 16-column ZMM sub-chunks so all
 // cores saturate DDR4 bandwidth evenly with bitwise-identical K-reduction order.
 const bool is_q8_0_direct =
     packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
     !packed.is_superblock && !packed.is_asymmetric &&
     packed.usesSignedInt8SingleScale();
 const int team_threads = eff_nt;
 if (live == 1 && is_q8_0_direct && team_threads > 1 &&
     (use_reserved || chunks * 2 <= team_threads || (chunks < 6 * team_threads && (chunks % team_threads) != 0)))
 {
  // Full-chunks-first + tail-subchunks workshare: every worker runs floor(chunks/nt)
  // 100% aligned contiguous 64-col 4-ZMM chunks (zero cross-core chunk shredding),
  // and only the trailing (chunks % nt) chunks are subchunked evenly across workers.
  const int tid = tid_self;
  const int nt = team_threads;
  if (!use_reserved || tid < nt)
  {
  auto exec_range = [&](std::int64_t r_begin, std::int64_t r_end) {
   for (std::int64_t task = r_begin; task < r_end;)
   {
    const int chunk = static_cast<int>(task / 4);
    const int z = static_cast<int>(task % 4);
    if (chunk * 64 + z * 16 >= n)
    {
     ++task;
     continue;
    }
    float *destination = output + chunk * 64;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    if (avx512)
    {
     const int next_c = (chunk + 1 < chunks && (chunk + 1) * 4 < r_end) ? (chunk + 1) : -1;
     if (z == 0 && task + 4 <= r_end && chunk * 64 + 64 <= n)
     {
      gemm_2row_non_nibble_chunk<true>(packed, primary_base, residual_base,
       destination, nullptr, chunk, 0, bpr, false, 64, next_c);
      if (on_cols_written)
       on_cols_written(chunk * 64, chunk * 64 + 64, on_cols_ctx);
      task += 4;
      continue;
     }
     if ((z == 0 || z == 1) && task + 3 <= r_end && chunk * 64 + (z + 3) * 16 <= n)
     {
      gemm_2row_q8_three_z_avx512<true>(packed, primary_base, residual_base,
       destination, nullptr, chunk, z, 0, bpr, false, next_c);
      if (on_cols_written)
       on_cols_written(chunk * 64 + z * 16, chunk * 64 + (z + 3) * 16, on_cols_ctx);
      task += 3;
      continue;
     }
     if ((z == 0 || z == 2) && task + 2 <= r_end && chunk * 64 + (z + 2) * 16 <= n)
     {
      gemm_2row_q8_halfchunk_avx512<true>(packed, primary_base, residual_base,
       destination, nullptr, chunk, z / 2, 0, bpr, false, next_c);
      if (on_cols_written)
       on_cols_written(chunk * 64 + z * 16, chunk * 64 + (z + 2) * 16, on_cols_ctx);
      task += 2;
      continue;
     }
     gemm_2row_q8_subchunk_avx512<true>(packed, primary_base, residual_base,
      destination, nullptr, chunk, z, 0, bpr, false, next_c);
     if (on_cols_written)
      on_cols_written(chunk * 64 + z * 16, std::min(n, chunk * 64 + (z + 1) * 16), on_cols_ctx);
     ++task;
     continue;
    }
#endif
    gemm_2row_q8_subchunk_avx2<true>(packed, primary_base, residual_base,
     destination, nullptr, chunk, z, 0, bpr, false);
    if (on_cols_written)
     on_cols_written(chunk * 64 + z * 16, std::min(n, chunk * 64 + (z + 1) * 16), on_cols_ctx);
    ++task;
   }
  };
  const std::int64_t full_per_thread = chunks / nt;
  if (full_per_thread > 0)
  {
   const std::int64_t f_begin = static_cast<std::int64_t>(tid) * full_per_thread * 4;
   exec_range(f_begin, f_begin + full_per_thread * 4);
  }
  const std::int64_t rem_chunks = chunks - full_per_thread * nt;
  if (rem_chunks > 0)
  {
   const std::int64_t tail_off = full_per_thread * nt * 4;
   const std::int64_t rem_sub = rem_chunks * 4;
   const std::int64_t t_base = rem_sub / nt;
   const std::int64_t t_rem = rem_sub % nt;
   const std::int64_t t_begin = tail_off + static_cast<std::int64_t>(tid) * t_base + std::min<std::int64_t>(tid, t_rem);
   const std::int64_t t_end = t_begin + t_base + (tid < t_rem ? 1 : 0);
   exec_range(t_begin, t_end);
  }
  }
  if (!no_barrier)
  {
   ::llaminar2::cpu::retainedTeamBarrier();
  }
  return;
 }
#endif
#if LLAMINAR_COMPILED_WITH_AMX
 if (avx512 && !on_cols_written &&
     codebook_panels_amx::canUseCodebookPanelAMX(packed, ISALevel::AVX512) &&
     live * 2 >= codebook_panels_amx::codebookPanelMinRowsAMX(packed))
 {
  codebook_panels_amx::AMXWorkerRegionGuard amx_guard;
  const bool use_nt = codebook_panels_amx::shouldUseNTStoreAMX(live, static_cast<std::size_t>(n), output);
  const auto kind = codebook_panels_amx::classifyCodebookPanelAMX(packed);
  const bool can_prepack = (kind != codebook_panels_amx::PanelCodebookKindAMX::IQ1_M);
  const bool need_sum = can_prepack && codebook_panels_amx::codebookPanelNeedsSumAMX(packed);
  const bool need_low = can_prepack && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(packed);
  thread_local codebook_panels_amx::AMXPrepackBuffer tl_tt_prepack;
  codebook_panels_amx::PrepackedAMXInputView pre_view{};
  bool packed_local = false;
#pragma omp for schedule(static) nowait
  for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
  {
   if (can_prepack && !packed_local)
   {
    pre_view = tl_tt_prepack.packTwoTerm(
        primary_base, residual_base, nullptr, nullptr, live, bpr, need_low, need_sum);
    packed_local = true;
   }
   const int valid = std::min<std::int64_t>(64, n - chunk * 64);
   codebook_panels_amx::runCodebookTwoTermChunkPanelAMX(
       packed, primary_base, residual_base, output, static_cast<std::size_t>(n),
       live, static_cast<int>(chunk), valid, nullptr, nullptr, use_nt && valid == 64,
       packed_local ? &pre_view : nullptr);
  }
  if (use_nt)
   _mm_sfence();
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#endif
#if !defined(__aarch64__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
 if (avx512 && (live == 2 || live == 3) && is_q8_0_direct && packed.usesSignedInt8SingleScale() &&
     team_nt > 1 && chunks > 0 && chunks < 4 * team_nt && (chunks % team_nt) != 0 && (n % 64) == 0)
 {
  const std::int64_t full_per_thread = chunks / team_nt;
  const std::int64_t f_begin = static_cast<std::int64_t>(tid_self) * full_per_thread;
  const std::int64_t f_end = f_begin + full_per_thread;
  for (std::int64_t chunk = f_begin; chunk < f_end; ++chunk)
  {
   float *d0 = output + chunk * 64;
   if (live == 3)
   {
    gemm_6row_unsigned_int8_2z_sum_pairs(
        packed,
        primary_base + 0 * bpr, residual_base + 0 * bpr,
        primary_base + 1 * bpr, residual_base + 1 * bpr,
        primary_base + 2 * bpr, residual_base + 2 * bpr,
        d0, d0 + n, d0 + 2 * n, static_cast<int>(chunk), 0, bpr);
   }
   else
   {
    gemm_4row_non_nibble_2z_chunk<true>(
        packed,
        primary_base + 0 * bpr, residual_base + 0 * bpr,
        primary_base + 1 * bpr, residual_base + 1 * bpr,
        d0, nullptr, d0 + n, nullptr, static_cast<int>(chunk), 0, bpr, false);
   }
  }
  const std::int64_t rem_chunks = chunks - full_per_thread * team_nt;
  const std::int64_t tail_off = full_per_thread * team_nt * 4;
  const std::int64_t rem_sub = rem_chunks * 4;
  const std::int64_t t_base = rem_sub / team_nt;
  const std::int64_t t_rem = rem_sub % team_nt;
  const std::int64_t t_begin = tail_off + static_cast<std::int64_t>(tid_self) * t_base + std::min<std::int64_t>(tid_self, t_rem);
  const std::int64_t t_end = t_begin + t_base + (tid_self < t_rem ? 1 : 0);
  for (std::int64_t task = t_begin; task < t_end; ++task)
  {
   const int chunk = static_cast<int>(task / 4);
   const int z = static_cast<int>(task % 4);
   float *d0 = output + chunk * 64;
   gemm_4row_q8_subchunk_avx512<true>(
       packed, primary_base + 0 * bpr, residual_base + 0 * bpr,
       primary_base + 1 * bpr, residual_base + 1 * bpr,
       d0, nullptr, d0 + n, nullptr, chunk, z, 0, bpr, false);
   if (live == 3)
   {
    gemm_2row_q8_subchunk_avx512<true>(
        packed, primary_base + 2 * bpr, residual_base + 2 * bpr,
        d0 + static_cast<std::int64_t>(2) * n, nullptr,
        chunk, z, 0, bpr, false);
   }
  }
  if (!no_barrier)
  {
   ::llaminar2::cpu::retainedTeamBarrier();
  }
  return;
 }
 if (avx512 && live >= 3 && is_q8_0_direct && packed.usesSignedInt8SingleScale())
 {
  const std::int64_t tiles3 = (static_cast<std::int64_t>(live) + 2) / 3;
#pragma omp for schedule(static) nowait
  for (std::int64_t task = 0; task < tiles3 * chunks; ++task)
  {
   const auto row = (task % tiles3) * 3;
   const auto chunk = static_cast<int>(task / tiles3);
   float *destination0 = output + row * n + chunk * 64;
   if (row + 2 < live)
   {
    gemm_6row_unsigned_int8_2z_sum_pairs(
        packed,
        primary_base + row * bpr, residual_base + row * bpr,
        primary_base + (row + 1) * bpr, residual_base + (row + 1) * bpr,
        primary_base + (row + 2) * bpr, residual_base + (row + 2) * bpr,
        destination0, destination0 + n, destination0 + 2 * n,
        chunk, 0, bpr);
   }
   else if (row + 1 < live)
   {
    const int valid = std::min<std::int64_t>(64, n - chunk * 64);
    alignas(64) float tail0[64], tail1[64];
    float *d0 = valid == 64 ? destination0 : tail0;
    float *d1 = valid == 64 ? destination0 + n : tail1;
    gemm_4row_non_nibble_2z_chunk<true>(
        packed,
        primary_base + row * bpr, residual_base + row * bpr,
        primary_base + (row + 1) * bpr, residual_base + (row + 1) * bpr,
        d0, nullptr, d1, nullptr,
        chunk, 0, bpr, false);
    if (valid < 64)
    {
     std::copy_n(tail0, valid, destination0);
     std::copy_n(tail1, valid, destination0 + n);
    }
   }
   else
   {
    const int valid = std::min<std::int64_t>(64, n - chunk * 64);
    alignas(64) float tail0[64];
    float *d0 = valid == 64 ? destination0 : tail0;
    gemm_2row_non_nibble_chunk<true>(
        packed, primary_base + row * bpr, residual_base + row * bpr,
        d0, nullptr, chunk, 0, bpr, false, 64, -1);
    if (valid < 64)
     std::copy_n(tail0, valid, destination0);
   }
  }
  if (!no_barrier)
  {
   ::llaminar2::cpu::retainedTeamBarrier();
  }
  return;
 }
#endif
#if !defined(__aarch64__) && defined(__AVX2__)
 if (!avx512 && packed.usesQ6KNativeDualScale() && live >= 2)
 {
  constexpr int kMaxMetaBlocks = 8192;
  Q6TwoTermActMetaAVX2 pri_meta_buf[kMaxMetaBlocks];
  Q6TwoTermActMetaAVX2 res_meta_buf[kMaxMetaBlocks];
  const bool have_meta = (total_act_blks > 0 && total_act_blks <= kMaxMetaBlocks);
  if (have_meta)
  {
   for (int idx = 0; idx < total_act_blks; ++idx)
   {
    const int lsp = q6k_detail::activationLowHalfSum(primary_base[idx]);
    pri_meta_buf[idx] = {lsp << 5, (static_cast<int>(primary_base[idx].sum_qs) - lsp) << 5,
                         nativeQuantisedFP16ScaleToFP32(primary_base[idx].d)};
    const int lsr = q6k_detail::activationLowHalfSum(residual_base[idx]);
    res_meta_buf[idx] = {lsr << 5, (static_cast<int>(residual_base[idx].sum_qs) - lsr) << 5,
                         nativeQuantisedFP16ScaleToFP32(residual_base[idx].d)};
   }
  }
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
  const std::int64_t total_strips = chunks * 8;
#pragma omp for schedule(static) nowait
  for (std::int64_t strip = 0; strip < total_strips; ++strip)
  {
   const int chunk = static_cast<int>(strip / 8);
   const int seg = static_cast<int>(strip % 8);
   const int valid = std::min<std::int64_t>(64, n - static_cast<std::int64_t>(chunk) * 64);
   cpuQ6KTwoTermPrefillStripAVX2(packed, primary_base, residual_base,
    have_meta ? pri_meta_buf : nullptr, have_meta ? res_meta_buf : nullptr,
    output, live, chunk, seg, valid, use_nt && valid == 64);
  }
  if (use_nt)
   _mm_sfence();
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (!avx512 && packed.usesCompactMultiScale() &&
     packed.codebook_id == native_quantised_formats::Q5_K.codebook_id && live >= 2)
 {
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
#pragma omp for schedule(static) nowait
  for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
  {
   const int valid = std::min<std::int64_t>(64, n - chunk * 64);
   cpuQ5KTwoTermPrefillChunkAVX2(packed, primary_base, residual_base,
    output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
  }
  if (use_nt)
   _mm_sfence();
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (!avx512 && packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
     packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric && live >= 2)
 {
  if (live <= 4 && bpr > 8)
  {
   // Keep each 64-col Q4_K chunk L2-resident across rows 0..live-1 using direct
   // zero-spill nibbleSingleScaleRowsAVX2<5, 4/2> (100% DRAM saturation at M=2..4).
#pragma omp for schedule(static) nowait
   for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
   {
    const int valid = std::min<std::int64_t>(64, n - chunk * 64);
    for (int row = 0; row < live; row += 2)
    {
     const bool second = (row + 1 < live);
     cpuNativeResidualChunk(packed,
      primary_base + static_cast<std::size_t>(row) * bpr,
      residual_base + static_cast<std::size_t>(row) * bpr,
      second ? primary_base + static_cast<std::size_t>(row + 1) * bpr : nullptr,
      second ? residual_base + static_cast<std::size_t>(row + 1) * bpr : nullptr,
      output + static_cast<std::size_t>(row) * n + chunk * 64,
      second ? output + static_cast<std::size_t>(row + 1) * n + chunk * 64 : nullptr,
      static_cast<int>(chunk), valid, false);
    }
   }
   if (!no_barrier)
    ::llaminar2::cpu::retainedTeamBarrier();
   return;
  }
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
  if (bpr > 8)
  {
#pragma omp for schedule(static) nowait
   for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
   {
    const int valid = std::min<std::int64_t>(64, n - chunk * 64);
    cpuCodebookPanelTwoTermChunkAVX2(packed, primary_base, residual_base,
     output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
   }
  }
  else
  {
   const bool gpu_pol = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
#pragma omp for schedule(static) nowait
   for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
   {
    const int valid = std::min<std::int64_t>(64, n - chunk * 64);
    if (gpu_pol)
     cpuQ4KTwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
      packed, primary_base, residual_base, output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
    else
     cpuQ4KTwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::BackendNative>(
      packed, primary_base, residual_base, output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
   }
  }
  if (use_nt)
   _mm_sfence();
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (!avx512 && is_q8_0_direct && live >= 3)
 {
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
  const bool gpu_pol = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
#pragma omp for schedule(static) nowait
  for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
  {
   const int valid = std::min<std::int64_t>(64, n - chunk * 64);
   if (gpu_pol)
    cpuQ8TwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
     packed, primary_base, residual_base, output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
   else
    cpuQ8TwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::BackendNative>(
     packed, primary_base, residual_base, output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
  }
  if (use_nt)
   _mm_sfence();
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (!avx512 && live >= 2 && !is_q8_0_direct &&
     packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
     packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric && live <= 4)
 {
#pragma omp for schedule(static) nowait
  for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
  {
   const int valid = std::min<std::int64_t>(64, n - chunk * 64);
   for (int row = 0; row < live; row += 2)
   {
    const bool second = (row + 1 < live);
    cpuNativeResidualChunk(packed,
     primary_base + static_cast<std::size_t>(row) * bpr,
     residual_base + static_cast<std::size_t>(row) * bpr,
     second ? primary_base + static_cast<std::size_t>(row + 1) * bpr : nullptr,
     second ? residual_base + static_cast<std::size_t>(row + 1) * bpr : nullptr,
     output + static_cast<std::size_t>(row) * n + chunk * 64,
     second ? output + static_cast<std::size_t>(row + 1) * n + chunk * 64 : nullptr,
     static_cast<int>(chunk), valid, false);
   }
  }
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (!avx512 && live >= 2 && !is_q8_0_direct && codebook_panels_avx2::supportsCodebookPanelAVX2(packed))
 {
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
#pragma omp for schedule(static) nowait
  for (std::int64_t chunk = 0; chunk < chunks; ++chunk)
  {
   const int valid = std::min<std::int64_t>(64, n - chunk * 64);
   cpuCodebookPanelTwoTermChunkAVX2(packed, primary_base, residual_base,
    output, live, static_cast<int>(chunk), valid, use_nt && valid == 64);
  }
  if (use_nt)
   _mm_sfence();
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#endif
#pragma omp for schedule(static) nowait
  for(std::int64_t task=0;task<tiles*chunks;++task) {
   const auto row=task%tiles*2,chunk=task/tiles;
   const int valid=std::min<std::int64_t>(64,n-chunk*64);
#if defined(__aarch64__) && defined(__ARM_NEON)
   const bool second=row+1<live;
   cpuNativeResidualChunk(packed,primary_base+row*bpr,residual_base+row*bpr,
     second?primary_base+(row+1)*bpr:nullptr,second?residual_base+(row+1)*bpr:nullptr,
     output+row*n+chunk*64,second?output+(row+1)*n+chunk*64:nullptr,chunk,valid,avx512);
   if (live == 1 && on_cols_written)
    on_cols_written(static_cast<int>(chunk * 64), static_cast<int>(chunk * 64 + valid), on_cols_ctx);
#else
   // Preserve the original Q8_0 kernel and its register-store fold exactly.
   // All other canonical encodings retain their own source arithmetic above.
   if(packed.codebook_id!=native_quantised_formats::Q8_0.codebook_id||packed.is_superblock||
      packed.is_asymmetric||!packed.usesSignedInt8SingleScale())
   {
    const bool second=row+1<live;
    cpuNativeResidualChunk(packed,primary_base+row*bpr,residual_base+row*bpr,
      second?primary_base+(row+1)*bpr:nullptr,second?residual_base+(row+1)*bpr:nullptr,
      output+row*n+chunk*64,second?output+(row+1)*n+chunk*64:nullptr,chunk,valid,avx512);
    if (live == 1 && on_cols_written)
     on_cols_written(static_cast<int>(chunk * 64), static_cast<int>(chunk * 64 + valid), on_cols_ctx);
    continue;
   }
   alignas(64) float tail0[64], tail1[64];
   float *destination0 = valid == 64 ? output + row * n + chunk * 64 : tail0;
   float *destination1 = row + 1 < live ? (valid == 64 ? output + (row + 1) * n + chunk * 64 : tail1) : nullptr;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
   if(avx512&&row+1<live) {
    gemm_4row_non_nibble_2z_chunk<true>(packed,primary_base+row*bpr,residual_base+row*bpr,
      primary_base+(row+1)*bpr,residual_base+(row+1)*bpr,
      destination0,nullptr,destination1,nullptr,chunk,0,bpr,false);
    if (valid < 64) {
     std::copy_n(tail0, valid, output + row * n + chunk * 64);
     std::copy_n(tail1, valid, output + (row + 1) * n + chunk * 64);
    }
    continue;
   }
#endif
   if (!avx512 && row + 1 < live) {
    projectSignedQ8AVX2<4, true>(packed,
      std::array{primary_base + row * bpr, residual_base + row * bpr,
                 primary_base + (row + 1) * bpr, residual_base + (row + 1) * bpr},
      std::array{destination0, static_cast<float *>(nullptr), destination1, static_cast<float *>(nullptr)},
      chunk, 0, bpr, false);
    if (valid < 64) {
     std::copy_n(tail0, valid, output + row * n + chunk * 64);
     std::copy_n(tail1, valid, output + (row + 1) * n + chunk * 64);
    }
    continue;
   }
   for(auto current=row;current<std::min<std::int64_t>(row+2,live);++current) {
    float *destination = current == row ? destination0 : destination1;
    const int next_c = (live == 1 && chunk + 1 < chunks) ? static_cast<int>(chunk + 1) : -1;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    if(avx512)gemm_2row_non_nibble_chunk<true>(packed,primary_base+current*bpr,residual_base+current*bpr,
      destination,nullptr,chunk,0,bpr,false,64,next_c);
    else
#endif
      gemm_2row_non_nibble_chunk_avx2<true>(packed,primary_base+current*bpr,residual_base+current*bpr,
        destination,nullptr,chunk,0,bpr,false);
    if (valid < 64)
     std::copy_n(destination, valid, output + current * n + chunk * 64);
    if (live == 1 && on_cols_written)
     on_cols_written(static_cast<int>(chunk * 64), static_cast<int>(chunk * 64 + valid), on_cols_ctx);
   }
#endif
  }
  if (!no_barrier)
   ::llaminar2::cpu::retainedTeamBarrier();
}

/**
 * @brief Run TwoTermQ8 projection on a disjoint per-branch column slice across all branches.
 *
 * Designed for TP-sharded HyperConnection `hc_up [branches * H, R]` where rank `r`
 * computes only `[chunk_offset, chunk_offset + local_chunks_per_branch)` of each of the
 * `branches` contiguous blocks (`branches * branch_chunks * 64 == packed.N`), cutting
 * DRAM traffic by `1 / TP` with 0-ULP bit-identical outputs on the owned columns across
 * all 18 NativeQuantised codebooks and AVX-512 / AVX2 / NEON.
 */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noipa))
#else
__attribute__((noinline))
#endif
inline void cpuQ8ResidualProjectionBranchSliceWorkshare(
 const CPUNativeQuantisedPackedWeights &packed,
 float *output,
 int live,
 std::span<const Q8_1Block> primary,
 std::span<const Q8_1Block> residual,
 CPUQ8ResidualISA avx512,
 int branches,
 int branch_chunks,
 int chunk_offset,
 int local_chunks_per_branch,
 bool already_private = false)
{
 const int n = packed.N;
 const int bpr = packed.blocks_per_row;
 const std::int64_t local_chunks = static_cast<std::int64_t>(branches) * static_cast<std::int64_t>(local_chunks_per_branch);
 const auto mapChunk = [branch_chunks, chunk_offset, local_chunks_per_branch](std::int64_t lc) noexcept -> int {
  const int b = static_cast<int>(lc / local_chunks_per_branch);
  const int c = static_cast<int>(lc % local_chunks_per_branch);
  return b * branch_chunks + chunk_offset + c;
 };

 constexpr int kMaxLocalBlocks = 256;
 alignas(64) Q8_1Block local_storage[2 * kMaxLocalBlocks];
 const Q8_1Block *primary_base = primary.data();
 const Q8_1Block *residual_base = residual.data();
 const int team_nt = std::max(1, omp_get_num_threads());
 const int tid_self = omp_get_thread_num();
 const int total_act_blks = live * bpr;
 if (!already_private && live >= 1 && total_act_blks > 0 && total_act_blks <= kMaxLocalBlocks && team_nt > 1)
 {
  Q8_1Block *local_primary = local_storage;
  Q8_1Block *local_residual = local_storage + total_act_blks;
  const int start = (tid_self * total_act_blks) / team_nt;
  for (int step = 0; step < total_act_blks; ++step)
  {
   int idx = start + step;
   if (idx >= total_act_blks) idx -= total_act_blks;
   local_primary[idx] = primary_base[idx];
   local_residual[idx] = residual_base[idx];
  }
  primary_base = local_primary;
  residual_base = local_residual;
 }
#if !defined(__aarch64__)
 const bool is_q8_0_direct =
     packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
     !packed.is_superblock && !packed.is_asymmetric &&
     packed.usesSignedInt8SingleScale();
 if (live == 1 && is_q8_0_direct && team_nt > 1 &&
     (local_chunks * 2 <= team_nt || (local_chunks < 6 * team_nt && (local_chunks % team_nt) != 0)))
 {
  auto exec_range = [&](std::int64_t r_begin, std::int64_t r_end) {
   for (std::int64_t task = r_begin; task < r_end;)
   {
    const std::int64_t lc = task / 4;
    const int z = static_cast<int>(task % 4);
    const int chunk = mapChunk(lc);
    float *destination = output + chunk * 64;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    if (avx512)
    {
     if (z == 0 && task + 4 <= r_end)
     {
      gemm_2row_non_nibble_chunk<true>(packed, primary_base, residual_base,
       destination, nullptr, chunk, 0, bpr, false, 64, -1);
      task += 4;
      continue;
     }
     if ((z == 0 || z == 2) && task + 2 <= r_end)
     {
      gemm_2row_q8_halfchunk_avx512<true>(packed, primary_base, residual_base,
       destination, nullptr, chunk, z / 2, 0, bpr, false);
      task += 2;
      continue;
     }
     gemm_2row_q8_subchunk_avx512<true>(packed, primary_base, residual_base,
      destination, nullptr, chunk, z, 0, bpr, false);
     ++task;
     continue;
    }
#endif
    gemm_2row_q8_subchunk_avx2<true>(packed, primary_base, residual_base,
     destination, nullptr, chunk, z, 0, bpr, false);
    ++task;
   }
  };
  const std::int64_t full_per_thread = local_chunks / team_nt;
  if (full_per_thread > 0)
  {
   const std::int64_t f_begin = static_cast<std::int64_t>(tid_self) * full_per_thread * 4;
   exec_range(f_begin, f_begin + full_per_thread * 4);
  }
  const std::int64_t rem_chunks = local_chunks - full_per_thread * team_nt;
  if (rem_chunks > 0)
  {
   const std::int64_t tail_off = full_per_thread * team_nt * 4;
   const std::int64_t rem_sub = rem_chunks * 4;
   const std::int64_t t_base = rem_sub / team_nt;
   const std::int64_t t_rem = rem_sub % team_nt;
   const std::int64_t t_begin = tail_off + static_cast<std::int64_t>(tid_self) * t_base + std::min<std::int64_t>(tid_self, t_rem);
   const std::int64_t t_end = t_begin + t_base + (tid_self < t_rem ? 1 : 0);
   exec_range(t_begin, t_end);
  }
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#endif
#if LLAMINAR_COMPILED_WITH_AMX
 if (avx512 && codebook_panels_amx::canUseCodebookPanelAMX(packed, ISALevel::AVX512) &&
     live * 2 >= codebook_panels_amx::codebookPanelMinRowsAMX(packed))
 {
  codebook_panels_amx::AMXWorkerRegionGuard amx_guard;
  const bool use_nt = codebook_panels_amx::shouldUseNTStoreAMX(live, static_cast<std::size_t>(n), output);
  const auto kind = codebook_panels_amx::classifyCodebookPanelAMX(packed);
  const bool can_prepack = (kind != codebook_panels_amx::PanelCodebookKindAMX::IQ1_M);
  const bool need_sum = can_prepack && codebook_panels_amx::codebookPanelNeedsSumAMX(packed);
  const bool need_low = can_prepack && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(packed);
  thread_local codebook_panels_amx::AMXPrepackBuffer tl_tt_branch_prepack;
  codebook_panels_amx::PrepackedAMXInputView pre_view{};
  bool packed_local = false;
#pragma omp for schedule(static) nowait
  for (std::int64_t lc = 0; lc < local_chunks; ++lc)
  {
   if (can_prepack && !packed_local)
   {
    pre_view = tl_tt_branch_prepack.packTwoTerm(
        primary_base, residual_base, nullptr, nullptr, live, bpr, need_low, need_sum);
    packed_local = true;
   }
   const int chunk = mapChunk(lc);
   codebook_panels_amx::runCodebookTwoTermChunkPanelAMX(
       packed, primary_base, residual_base, output, static_cast<std::size_t>(n),
       live, chunk, 64, nullptr, nullptr, use_nt, packed_local ? &pre_view : nullptr);
  }
  if (use_nt)
   _mm_sfence();
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#endif
#if !defined(__aarch64__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
 if (avx512 && (live == 2 || live == 3) && is_q8_0_direct && packed.usesSignedInt8SingleScale() &&
     team_nt > 1 && local_chunks > 0 && local_chunks < 4 * team_nt && (local_chunks % team_nt) != 0)
 {
  const std::int64_t full_per_thread = local_chunks / team_nt;
  const std::int64_t f_begin = static_cast<std::int64_t>(tid_self) * full_per_thread;
  const std::int64_t f_end = f_begin + full_per_thread;
  for (std::int64_t lc = f_begin; lc < f_end; ++lc)
  {
   const int chunk = mapChunk(lc);
   float *d0 = output + chunk * 64;
   if (live == 3)
   {
    gemm_6row_unsigned_int8_2z_sum_pairs(
        packed,
        primary_base + 0 * bpr, residual_base + 0 * bpr,
        primary_base + 1 * bpr, residual_base + 1 * bpr,
        primary_base + 2 * bpr, residual_base + 2 * bpr,
        d0, d0 + n, d0 + 2 * n, chunk, 0, bpr);
   }
   else
   {
    gemm_4row_non_nibble_2z_chunk<true>(
        packed,
        primary_base + 0 * bpr, residual_base + 0 * bpr,
        primary_base + 1 * bpr, residual_base + 1 * bpr,
        d0, nullptr, d0 + n, nullptr, chunk, 0, bpr, false);
   }
  }
  const std::int64_t rem_chunks = local_chunks - full_per_thread * team_nt;
  const std::int64_t tail_off = full_per_thread * team_nt * 4;
  const std::int64_t rem_sub = rem_chunks * 4;
  const std::int64_t t_base = rem_sub / team_nt;
  const std::int64_t t_rem = rem_sub % team_nt;
  const std::int64_t t_begin = tail_off + static_cast<std::int64_t>(tid_self) * t_base + std::min<std::int64_t>(tid_self, t_rem);
  const std::int64_t t_end = t_begin + t_base + (tid_self < t_rem ? 1 : 0);
  for (std::int64_t task = t_begin; task < t_end; ++task)
  {
   const int chunk = mapChunk(task / 4);
   const int z = static_cast<int>(task % 4);
   float *d0 = output + chunk * 64;
   gemm_4row_q8_subchunk_avx512<true>(
       packed, primary_base + 0 * bpr, residual_base + 0 * bpr,
       primary_base + 1 * bpr, residual_base + 1 * bpr,
       d0, nullptr, d0 + n, nullptr, chunk, z, 0, bpr, false);
   if (live == 3)
   {
    gemm_2row_q8_subchunk_avx512<true>(
        packed, primary_base + 2 * bpr, residual_base + 2 * bpr,
        d0 + static_cast<std::int64_t>(2) * n, nullptr,
        chunk, z, 0, bpr, false);
   }
  }
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (avx512 && live >= 3 && is_q8_0_direct && packed.usesSignedInt8SingleScale())
 {
  const std::int64_t tiles3 = (static_cast<std::int64_t>(live) + 2) / 3;
#pragma omp for schedule(static) nowait
  for (std::int64_t task = 0; task < tiles3 * local_chunks; ++task)
  {
   const auto row = (task % tiles3) * 3;
   const int chunk = mapChunk(task / tiles3);
   float *destination0 = output + row * n + chunk * 64;
   if (row + 2 < live)
   {
    gemm_6row_unsigned_int8_2z_sum_pairs(
        packed,
        primary_base + row * bpr, residual_base + row * bpr,
        primary_base + (row + 1) * bpr, residual_base + (row + 1) * bpr,
        primary_base + (row + 2) * bpr, residual_base + (row + 2) * bpr,
        destination0, destination0 + n, destination0 + 2 * n,
        chunk, 0, bpr);
   }
   else if (row + 1 < live)
   {
    gemm_4row_non_nibble_2z_chunk<true>(
        packed,
        primary_base + row * bpr, residual_base + row * bpr,
        primary_base + (row + 1) * bpr, residual_base + (row + 1) * bpr,
        destination0, nullptr, destination0 + n, nullptr,
        chunk, 0, bpr, false);
   }
   else
   {
    gemm_2row_non_nibble_chunk<true>(
        packed, primary_base + row * bpr, residual_base + row * bpr,
        destination0, nullptr, chunk, 0, bpr, false, 64, -1);
   }
  }
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#endif
#if !defined(__aarch64__) && defined(__AVX2__)
 if (!avx512 && packed.usesQ6KNativeDualScale() && live >= 2)
 {
  constexpr int kMaxMetaBlocks = 2048;
  Q6TwoTermActMetaAVX2 pri_meta_buf[kMaxMetaBlocks];
  Q6TwoTermActMetaAVX2 res_meta_buf[kMaxMetaBlocks];
  const bool have_meta = (total_act_blks > 0 && total_act_blks <= kMaxMetaBlocks);
  if (have_meta)
  {
   for (int idx = 0; idx < total_act_blks; ++idx)
   {
    const int lsp = q6k_detail::activationLowHalfSum(primary_base[idx]);
    pri_meta_buf[idx] = {lsp << 5, (static_cast<int>(primary_base[idx].sum_qs) - lsp) << 5,
                         nativeQuantisedFP16ScaleToFP32(primary_base[idx].d)};
    const int lsr = q6k_detail::activationLowHalfSum(residual_base[idx]);
    res_meta_buf[idx] = {lsr << 5, (static_cast<int>(residual_base[idx].sum_qs) - lsr) << 5,
                         nativeQuantisedFP16ScaleToFP32(residual_base[idx].d)};
   }
  }
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
  const std::int64_t total_strips = local_chunks * 8;
#pragma omp for schedule(static) nowait
  for (std::int64_t strip = 0; strip < total_strips; ++strip)
  {
   const int chunk = mapChunk(strip / 8);
   const int seg = static_cast<int>(strip % 8);
   cpuQ6KTwoTermPrefillStripAVX2(packed, primary_base, residual_base,
    have_meta ? pri_meta_buf : nullptr, have_meta ? res_meta_buf : nullptr,
    output, live, chunk, seg, 64, use_nt);
  }
  if (use_nt)
   _mm_sfence();
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
 if (!avx512 && live >= 2 && codebook_panels_avx2::supportsCodebookPanelAVX2(packed))
 {
  const bool use_nt = codebook_panels_avx2::shouldUseNTStoreAVX2(live, static_cast<std::size_t>(n), output);
  const bool is_q4k = packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
      packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric;
  const bool is_q5k = packed.usesCompactMultiScale() &&
      packed.codebook_id == native_quantised_formats::Q5_K.codebook_id;
  const bool gpu_pol = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
#pragma omp for schedule(static) nowait
  for (std::int64_t lc = 0; lc < local_chunks; ++lc)
  {
   const int chunk = mapChunk(lc);
   if (is_q4k)
   {
    if (gpu_pol)
     cpuQ4KTwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
      packed, primary_base, residual_base, output, live, chunk, 64, use_nt);
    else
     cpuQ4KTwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::BackendNative>(
      packed, primary_base, residual_base, output, live, chunk, 64, use_nt);
   }
   else if (is_q5k)
    cpuQ5KTwoTermPrefillChunkAVX2(packed, primary_base, residual_base, output, live, chunk, 64, use_nt);
   else if (is_q8_0_direct)
   {
    if (gpu_pol)
     cpuQ8TwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
      packed, primary_base, residual_base, output, live, chunk, 64, use_nt);
    else
     cpuQ8TwoTermPrefillChunkAVX2<CPUProjectionNumericalPolicy::BackendNative>(
      packed, primary_base, residual_base, output, live, chunk, 64, use_nt);
   }
   else
    cpuCodebookPanelTwoTermChunkAVX2(packed, primary_base, residual_base, output, live, chunk, 64, use_nt);
  }
  if (use_nt)
   _mm_sfence();
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#endif
 const std::int64_t tiles = (static_cast<std::int64_t>(live) + 1) / 2;
#pragma omp for schedule(static) nowait
 for (std::int64_t task = 0; task < tiles * local_chunks; ++task)
 {
  const auto row = (task % tiles) * 2;
  const int chunk = mapChunk(task / tiles);
#if defined(__aarch64__) && defined(__ARM_NEON)
  const bool second = row + 1 < live;
  cpuNativeResidualChunk(packed, primary_base + row * bpr, residual_base + row * bpr,
   second ? primary_base + (row + 1) * bpr : nullptr,
   second ? residual_base + (row + 1) * bpr : nullptr,
   output + row * n + chunk * 64,
   second ? output + (row + 1) * n + chunk * 64 : nullptr,
   chunk, 64, avx512);
#else
  if (!is_q8_0_direct)
  {
   const bool second = row + 1 < live;
   cpuNativeResidualChunk(packed, primary_base + row * bpr, residual_base + row * bpr,
    second ? primary_base + (row + 1) * bpr : nullptr,
    second ? residual_base + (row + 1) * bpr : nullptr,
    output + row * n + chunk * 64,
    second ? output + (row + 1) * n + chunk * 64 : nullptr,
    chunk, 64, avx512);
   continue;
  }
  float *destination0 = output + row * n + chunk * 64;
  float *destination1 = row + 1 < live ? (output + (row + 1) * n + chunk * 64) : nullptr;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
  if (avx512 && row + 1 < live)
  {
   gemm_4row_non_nibble_2z_chunk<true>(packed, primary_base + row * bpr, residual_base + row * bpr,
    primary_base + (row + 1) * bpr, residual_base + (row + 1) * bpr,
    destination0, nullptr, destination1, nullptr, chunk, 0, bpr, false);
   continue;
  }
#endif
  for (auto current = row; current < std::min<std::int64_t>(row + 2, live); ++current)
  {
   float *destination = current == row ? destination0 : destination1;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
   if (avx512)
    gemm_2row_non_nibble_chunk<true>(packed, primary_base + current * bpr, residual_base + current * bpr,
     destination, nullptr, chunk, 0, bpr, false, 64, -1);
   else
#endif
    gemm_2row_non_nibble_chunk_avx2<true>(packed, primary_base + current * bpr, residual_base + current * bpr,
     destination, nullptr, chunk, 0, bpr, false);
  }
#endif
 }
 ::llaminar2::cpu::retainedTeamBarrier();
}

/**
 * @brief Fused zero-intermediate-barrier M=1 TwoTermQ8 `hc_up` + `ResidualRead` workshare.
 *
 * Computes all 4 branches of each owned 64-col chunk (or 32-col halfchunk on AVX-512 Q8_0)
 * into a 1 KiB L1d stack buffer and immediately invokes `consume_full64(local_c, gate4)` or
 * `consume_half32(local_c, half, gate4_64)`, eliminating:
 *   1. The intermediate 28-core barrier between `hc_up` and `ResidualRead` (-80 barriers/tok),
 *   2. The 16 KiB `up_out` write + cross-core L2 HitM read roundtrip (-1.28 MB/tok),
 *   3. 1-ZMM strided subchunks on `rem_chunks` tails (uses balanced 4-ZMM full chunks + 2-ZMM
 *      halfchunks with `tid == 0` always receiving the lightest slice to trigger `allgatherFloats` first).
 *
 * Bitwise 0-ULP identical to `cpuQ8ResidualProjectionBranchSliceWorkshare` + `ResidualRead` across
 * every NativeQuantised codebook and ISA (AVX-512, AVX2, AArch64 NEON).
 */
template <typename ConsumeFull64, typename ConsumeHalf32, typename ConsumeSpan16>
inline void cpuQ8ResidualProjectionBranchSliceFusedReadWorkshare(
 const CPUNativeQuantisedPackedWeights &packed,
 std::span<const Q8_1Block> primary,
 std::span<const Q8_1Block> residual,
 CPUQ8ResidualISA avx512,
 int branch_chunks,
 int chunk_offset,
 int local_chunks_per_branch,
 bool already_private,
 bool allow_strip16,
 std::uint64_t *deferred_local_blk32_mask_out,
 ConsumeFull64 &&consume_full64,
 ConsumeHalf32 &&consume_half32,
 ConsumeSpan16 &&consume_span16)
{
 if (deferred_local_blk32_mask_out)
  *deferred_local_blk32_mask_out = 0u;
 const int bpr = packed.blocks_per_row;
 constexpr int kMaxLocalBlocks = 256;
 alignas(64) Q8_1Block local_storage[2 * kMaxLocalBlocks];
 const Q8_1Block *primary_base = primary.data();
 const Q8_1Block *residual_base = residual.data();
 const int team_nt = std::max(1, omp_get_num_threads());
 const int tid_self = omp_get_thread_num();
 if (!already_private && bpr > 0 && bpr <= kMaxLocalBlocks && team_nt > 1)
 {
  Q8_1Block *local_primary = local_storage;
  Q8_1Block *local_residual = local_storage + bpr;
  const int start = (tid_self * bpr) / team_nt;
  for (int step = 0; step < bpr; ++step)
  {
   int idx = start + step;
   if (idx >= bpr) idx -= bpr;
   local_primary[idx] = primary_base[idx];
   local_residual[idx] = residual_base[idx];
  }
  primary_base = local_primary;
  residual_base = local_residual;
 }

#if !defined(__aarch64__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
 const bool is_q8_0_direct =
     packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
     !packed.is_superblock && !packed.is_asymmetric &&
     packed.usesSignedInt8SingleScale();
 if (avx512 && is_q8_0_direct)
 {
  const int total_blks32 = local_chunks_per_branch * 2;
  // When 32-col granularity leaves a 2.0x wave tail (e.g. 32 blocks on 28 cores: 4 cores get
  // 64 cols = 69.6 KiB while 24 cores get 32 cols = 34.8 KiB!), partition at 16-col ZMM-strip
  // granularity (64 strips on 28 cores: 20 cores get 32 cols = 34.8 KiB, 8 cores get 48 cols =
  // 52.2 KiB using dedicated 3-ZMM + 2-ZMM kernels — cuts peak per-core DRAM traffic by -25%!).
  // Only the <=4 odd-boundary 32-col blocks are marked in deferred_local_blk32_mask_out and
  // quantized alongside the caller's existing deferred remote pass (zero extra barrier!).
  if (allow_strip16 && team_nt > local_chunks_per_branch && total_blks32 <= 64 &&
      total_blks32 > team_nt && total_blks32 < 2 * team_nt && (total_blks32 % team_nt) != 0)
  {
   const int total_strips16 = local_chunks_per_branch * 4;
   const int s_base = total_strips16 / team_nt;
   const int s_rem = total_strips16 % team_nt;
   const int s_extra_start = team_nt - s_rem;
   const int s_begin = tid_self * s_base + std::max(0, tid_self - s_extra_start);
   const int s_end = s_begin + s_base + (tid_self >= s_extra_start ? 1 : 0);
   if (deferred_local_blk32_mask_out)
   {
    std::uint64_t mask = 0u;
    for (int t = 0; t < team_nt; ++t)
    {
     const int te = (t + 1) * s_base + std::max(0, (t + 1) - s_extra_start);
     if (te < total_strips16 && (te & 1))
      mask |= (std::uint64_t{1} << (te >> 1));
    }
    *deferred_local_blk32_mask_out = mask;
   }
   alignas(64) float gate4[4][64];
   for (int s = s_begin; s < s_end;)
   {
    const int lc = s >> 2;
    const int z0 = s & 3;
    const int avail_in_chunk = std::min(4 - z0, s_end - s);
    const int next_lc = (s + avail_in_chunk < s_end) ? ((s + avail_in_chunk) >> 2) : -1;
    const int tail_next_chunk = (next_lc >= 0) ? (chunk_offset + next_lc) : -1;
    if (avail_in_chunk == 4)
    {
     for (int b = 0; b < 4; ++b)
     {
      const int chunk = b * branch_chunks + chunk_offset + lc;
      const int next_c = (b + 1 < 4) ? ((b + 1) * branch_chunks + chunk_offset + lc) : tail_next_chunk;
      gemm_2row_non_nibble_chunk<true>(
          packed, primary_base, residual_base, gate4[b], nullptr, chunk, 0, bpr, false, 64, next_c);
     }
    }
    else if (avail_in_chunk == 3)
    {
     for (int b = 0; b < 4; ++b)
     {
      const int chunk = b * branch_chunks + chunk_offset + lc;
      const int next_c = (b + 1 < 4) ? ((b + 1) * branch_chunks + chunk_offset + lc) : tail_next_chunk;
      gemm_2row_q8_three_z_avx512<true>(
          packed, primary_base, residual_base, gate4[b], nullptr, chunk, z0, 0, bpr, false, next_c);
     }
    }
    else if (avail_in_chunk == 2 && (z0 == 0 || z0 == 2))
    {
     for (int b = 0; b < 4; ++b)
     {
      const int chunk = b * branch_chunks + chunk_offset + lc;
      const int next_c = (b + 1 < 4) ? ((b + 1) * branch_chunks + chunk_offset + lc) : tail_next_chunk;
      gemm_2row_q8_halfchunk_avx512<true>(
          packed, primary_base, residual_base, gate4[b], nullptr, chunk, z0 >> 1, 0, bpr, false, next_c);
     }
    }
    else
    {
     for (int dz = 0; dz < avail_in_chunk; ++dz)
     {
      for (int b = 0; b < 4; ++b)
      {
       const int chunk = b * branch_chunks + chunk_offset + lc;
       const int next_c = (b + 1 < 4) ? ((b + 1) * branch_chunks + chunk_offset + lc) : tail_next_chunk;
       gemm_2row_q8_subchunk_avx512<true>(
           packed, primary_base, residual_base, gate4[b], nullptr, chunk, z0 + dz, 0, bpr, false, next_c);
      }
     }
    }
    consume_span16(lc, z0, avail_in_chunk, gate4);
    s += avail_in_chunk;
   }
   // Quantize every complete 32-col block fully contained within [s_begin, s_end) directly from local_dst!
   const int lb_first = (s_begin + 1) >> 1;
   const int lb_last = s_end >> 1;
   if (lb_first < lb_last)
    consume_span16(-1, lb_first, lb_last - lb_first, gate4);
   ::llaminar2::cpu::retainedTeamBarrier();
   return;
  }

  // Partition 2 * local_chunks_per_branch 32-col blocks across team_nt workers with
  // remainder blocks on the LAST workers so `tid == 0` always finishes first for allgather,
  // and adjacent even-aligned pairs coalesce automatically into 4-ZMM full chunks!
  const int base = total_blks32 / team_nt;
  const int rem = total_blks32 % team_nt;
  const int extra_start = team_nt - rem;
  const int blk_begin = tid_self * base + std::max(0, tid_self - extra_start);
  const int blk_end = blk_begin + base + (tid_self >= extra_start ? 1 : 0);
  alignas(64) float gate4[4][64];
  for (int blk = blk_begin; blk < blk_end;)
  {
   const int lc = blk >> 1;
   const int half = blk & 1;
   if (half == 0 && blk + 2 <= blk_end)
   {
    const int next_blk_lc = (blk + 2 < blk_end) ? ((blk + 2) >> 1) : -1;
    const int tail_next_chunk = (next_blk_lc >= 0) ? (chunk_offset + next_blk_lc) : -1;
    for (int b = 0; b < 4; ++b)
    {
     const int chunk = b * branch_chunks + chunk_offset + lc;
     const int next_chunk = (b + 1 < 4) ? ((b + 1) * branch_chunks + chunk_offset + lc) : tail_next_chunk;
     gemm_2row_non_nibble_chunk<true>(
         packed, primary_base, residual_base, gate4[b], nullptr, chunk, 0, bpr, false, 64, next_chunk);
    }
    consume_full64(lc, gate4);
    blk += 2;
   }
   else
   {
    const int next_blk_lc = (blk + 1 < blk_end) ? ((blk + 1) >> 1) : -1;
    const int tail_next_chunk = (next_blk_lc >= 0) ? (chunk_offset + next_blk_lc) : -1;
    for (int b = 0; b < 4; ++b)
    {
     const int chunk = b * branch_chunks + chunk_offset + lc;
     const int next_chunk = (b + 1 < 4) ? ((b + 1) * branch_chunks + chunk_offset + lc) : tail_next_chunk;
     gemm_2row_q8_halfchunk_avx512<true>(
         packed, primary_base, residual_base, gate4[b], nullptr, chunk, half, 0, bpr, false, next_chunk);
    }
    consume_half32(lc, half, gate4);
    ++blk;
   }
  }
  ::llaminar2::cpu::retainedTeamBarrier();
  return;
 }
#else
 (void)allow_strip16;
 (void)consume_half32;
 (void)consume_span16;
#endif

#if !defined(__aarch64__)
 const bool is_q8_0_direct_fallback =
     packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
     !packed.is_superblock && !packed.is_asymmetric &&
     packed.usesSignedInt8SingleScale();
#endif
#pragma omp for schedule(static) nowait
 for (int lc = 0; lc < local_chunks_per_branch; ++lc)
 {
  alignas(64) float gate4[4][64];
  for (int b = 0; b < 4; ++b)
  {
   const int chunk = b * branch_chunks + chunk_offset + lc;
#if defined(__aarch64__) && defined(__ARM_NEON)
   cpuNativeResidualChunk(packed, primary_base, residual_base, nullptr, nullptr,
    gate4[b], nullptr, chunk, 64, avx512);
#else
   if (!is_q8_0_direct_fallback)
   {
    cpuNativeResidualChunk(packed, primary_base, residual_base, nullptr, nullptr,
     gate4[b], nullptr, chunk, 64, avx512);
   }
   else
   {
    gemm_2row_non_nibble_chunk_avx2<true>(
        packed, primary_base, residual_base, gate4[b], nullptr, chunk, 0, bpr, false);
   }
#endif
  }
  consume_full64(lc, gate4);
 }
 ::llaminar2::cpu::retainedTeamBarrier();
}
/**
 * @brief Full-4-ZMM-first branch-slice M=1 TwoTermQ8 projection into a compact local gate buffer.
 *
 * When `4 * local_chunks_per_branch >= team_nt` (e.g. Qwen4-35B TP=2: 64 chunks on 28 cores),
 * partitioning flat `(branch, lc)` chunks as `floor(64/nt)` full 64-column 4-ZMM sequential
 * chunks plus 32-column 2-ZMM halfchunks for the remainder avoids shredding all 64 chunks into
 * strided 1-ZMM/2-ZMM/3-ZMM reads (cutting peak per-core DRAM traffic by >2x and reducing the
 * wave tail from 1.50x to 1.09x while keeping 0-ULP bit-exact K-reduction order).
 */
inline void cpuQ8ResidualProjectionBranchSliceFull4ZWorkshare(
 const CPUNativeQuantisedPackedWeights &packed,
 std::span<const Q8_1Block> primary,
 std::span<const Q8_1Block> residual,
 float *local_up_out,
 int branch_chunks,
 int chunk_offset,
 int local_chunks_per_branch,
 bool already_private,
 bool use_avx512 = true) noexcept
{
 const int bpr = packed.blocks_per_row;
 const int team_nt = std::max(1, omp_get_num_threads());
 const int tid = omp_get_thread_num();
 constexpr int kMaxLocalBlocks = 64;
 alignas(64) Q8_1Block local_primary[kMaxLocalBlocks];
 alignas(64) Q8_1Block local_residual[kMaxLocalBlocks];
 const Q8_1Block *primary_base = primary.data();
 const Q8_1Block *residual_base = residual.data();
 if (!already_private && bpr > 0 && bpr <= kMaxLocalBlocks && team_nt > 1)
 {
  const int start = (tid * bpr) / team_nt;
  for (int step = 0; step < bpr; ++step)
  {
   int idx = start + step;
   if (idx >= bpr) idx -= bpr;
   local_primary[idx] = primary_base[idx];
   local_residual[idx] = residual_base[idx];
  }
  primary_base = local_primary;
  residual_base = local_residual;
 }
#if !defined(__aarch64__) && (defined(__AVX512F__) || defined(__AVX2__))
 const bool is_q8_0_direct =
     packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
     !packed.is_superblock && !packed.is_asymmetric &&
     packed.usesSignedInt8SingleScale();
 const int total_chunks = 4 * local_chunks_per_branch;
 const int full_per_thread = total_chunks / team_nt;
 const int f_begin = tid * full_per_thread;
 const int f_end = f_begin + full_per_thread;
 for (int g = f_begin; g < f_end; ++g)
 {
  const int b = g / local_chunks_per_branch;
  const int lc = g % local_chunks_per_branch;
  const int chunk = b * branch_chunks + chunk_offset + lc;
  if (!is_q8_0_direct)
  {
   cpuNativeResidualChunk(packed, primary_base, residual_base, nullptr, nullptr,
       local_up_out + static_cast<size_t>(g) * 64u, nullptr, chunk, 64, use_avx512);
   continue;
  }
  int next_c = -1;
  if (g + 1 < f_end)
  {
   const int nb = (g + 1) / local_chunks_per_branch;
   const int nlc = (g + 1) % local_chunks_per_branch;
   next_c = nb * branch_chunks + chunk_offset + nlc;
  }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
  if (use_avx512)
  {
   gemm_2row_non_nibble_chunk<true>(
       packed, primary_base, residual_base,
       local_up_out + static_cast<size_t>(g) * 64u, nullptr,
       chunk, 0, bpr, false, 64, next_c);
   continue;
  }
#endif
#if defined(__AVX2__)
  const uint8_t *const next_data = (next_c >= 0)
      ? (packed.interleavedBase() + packed.blockOffset(next_c, 0))
      : nullptr;
  gemm_2row_non_nibble_chunk_avx2<true>(
      packed, primary_base, residual_base,
      local_up_out + static_cast<size_t>(g) * 64u, nullptr,
      chunk, 0, bpr, false, 64, next_data);
#else
  (void)next_c;
  (void)use_avx512;
#endif
 }
 const int rem_chunks = total_chunks - full_per_thread * team_nt;
 if (rem_chunks > 0)
 {
  const int tail_chunk_base = full_per_thread * team_nt;
  if (!is_q8_0_direct)
  {
   if (tid < rem_chunks)
   {
    const int g = tail_chunk_base + tid;
    const int b = g / local_chunks_per_branch;
    const int lc = g % local_chunks_per_branch;
    const int chunk = b * branch_chunks + chunk_offset + lc;
    cpuNativeResidualChunk(packed, primary_base, residual_base, nullptr, nullptr,
        local_up_out + static_cast<size_t>(g) * 64u, nullptr, chunk, 64, use_avx512);
   }
  }
  else
  {
  const int rem_halves = rem_chunks * 2;
  const int h_base = rem_halves / team_nt;
  const int h_rem = rem_halves % team_nt;
  const int extra_start = team_nt - h_rem;
  const int h_begin = tid * h_base + std::max(0, tid - extra_start);
  const int h_end = h_begin + h_base + (tid >= extra_start ? 1 : 0);
  for (int hi = h_begin; hi < h_end; ++hi)
  {
   const int g = tail_chunk_base + (hi >> 1);
   const int half = hi & 1;
   const int b = g / local_chunks_per_branch;
   const int lc = g % local_chunks_per_branch;
   const int chunk = b * branch_chunks + chunk_offset + lc;
   int next_c = -1;
   if (hi + 1 < h_end)
   {
    const int ng = tail_chunk_base + ((hi + 1) >> 1);
    const int nb = ng / local_chunks_per_branch;
    const int nlc = ng % local_chunks_per_branch;
    next_c = nb * branch_chunks + chunk_offset + nlc;
   }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
   if (use_avx512)
   {
    gemm_2row_q8_halfchunk_avx512<true>(
        packed, primary_base, residual_base,
        local_up_out + static_cast<size_t>(g) * 64u, nullptr,
        chunk, half, 0, bpr, false, next_c);
    continue;
   }
#endif
#if defined(__AVX2__)
   (void)next_c;
   gemm_2row_q8_subchunk_avx2<true>(
       packed, primary_base, residual_base,
       local_up_out + static_cast<size_t>(g) * 64u, nullptr,
       chunk, half * 2 + 0, 0, bpr, false);
   gemm_2row_q8_subchunk_avx2<true>(
       packed, primary_base, residual_base,
       local_up_out + static_cast<size_t>(g) * 64u, nullptr,
       chunk, half * 2 + 1, 0, bpr, false);
#endif
  }
  }
 }
#else
 (void)local_up_out; (void)branch_chunks; (void)chunk_offset; (void)local_chunks_per_branch; (void)use_avx512;
#endif
 ::llaminar2::cpu::retainedTeamBarrier();
}
/** @brief Already-activated source retains the original publisher. */
struct ActivatedQ8Publication {};
/** @brief HC publication additionally authors the existing FP32 activation output. */
struct HCDownQ8Publication { float* activated; };
/** @brief Execute the explicit paired-Q8 operation over one borrowed prepared source.
 * @param packed Actual prepared native source with fixed arithmetic policy.
 * @param input Distinct host-valid FP32 rows.
 * @param output Host-owned destination; only live rows are authored.
 * @param rows Immutable capacity and optional CPU-owned authoritative count.
 * @param primary Participant-owned first Q8 block bank.
 * @param residual Independently owned second Q8 block bank.
 * @param publication Original activated input or typed HC activation destination.
 * @tparam Publication Compile-time semantic input operation, never a runtime skip.
 */
/**
 * @brief Checked-finite primary + residual Q8_1 block quantization (canonical TwoTermQ8 leaf).
 * @param source Complete 32-element FP32 activation block.
 * @param primary Output primary Q8_1 block (scale forced to 0x7c00 on nonfinite input).
 * @param residual Output residual Q8_1 block (written when primary scale is finite).
 * @param policy Canonical CPU projection numerical policy.
 * @param use_avx512 True when AVX-512 is active for the 32-element finiteness check.
 * @return True if all 32 inputs and the primary FP16 scale are finite; false otherwise.
 */
[[gnu::always_inline]] inline bool quantizeTwoTermQ8BlockChecked(
 const float* source, Q8_1Block& primary, Q8_1Block& residual,
 CPUProjectionNumericalPolicy policy, bool use_avx512) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
 if (use_avx512 && policy == CPUProjectionNumericalPolicy::BackendNative) {
  // Single-pass in-register AVX-512 TwoTermQ8 quantization: loads `source[0..31]`
  // once, checks finiteness, publishes primary Q8_1, computes exact residual in ZMM
  // registers (with fp-contract barrier matching `quantizeResidualBlock`), and
  // publishes residual Q8_1 with zero stack roundtrips and zero `activeISALevel()` calls.
  const __m512 v0 = _mm512_loadu_ps(source);
  const __m512 v1 = _mm512_loadu_ps(source + 16);
  const __m512 abs0 = _mm512_abs_ps(v0);
  const __m512 abs1 = _mm512_abs_ps(v1);
  const __m512 inf_v = _mm512_set1_ps(std::numeric_limits<float>::infinity());
  const __mmask16 m0 = _mm512_cmp_ps_mask(abs0, inf_v, _CMP_LT_OQ);
  const __mmask16 m1 = _mm512_cmp_ps_mask(abs1, inf_v, _CMP_LT_OQ);
  if (__builtin_expect((m0 & m1) != 0xffffu, 0)) {
   primary.d = 0x7c00u;
   return false;
  }
  const float max_abs = _mm512_reduce_max_ps(_mm512_max_ps(abs0, abs1));
  constexpr float kMinScaleThreshold = 1e-10f;
  if (__builtin_expect(max_abs < kMinScaleThreshold, 0)) {
   primary.d = 0;
   primary.sum_qs = 0;
   std::memset(primary.qs, 0, 32);
   residual.d = 0;
   residual.sum_qs = 0;
   std::memset(residual.qs, 0, 32);
   return true;
  }
  const float d = max_abs / 127.0f;
  const float id = 1.0f / d;
  const __m128i v_h = _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT);
  const std::uint16_t d_fp16 = static_cast<std::uint16_t>(_mm_cvtsi128_si32(v_h));
  primary.d = d_fp16;
  const __m512 vinv = _mm512_set1_ps(id);
  const __m128i i8_0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)));
  const __m128i i8_1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv)));
  const __m256i i8_all = _mm256_set_m128i(i8_1, i8_0);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(primary.qs), i8_all);
  const __m256i ones_u8 = _mm256_set1_epi8(1);
  const __m256i ones_i16 = _mm256_set1_epi16(1);
  const __m256i sum_p_v = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, i8_all), ones_i16);
  __m128i sp = _mm_add_epi32(_mm256_castsi256_si128(sum_p_v), _mm256_extracti128_si256(sum_p_v, 1));
  sp = _mm_add_epi32(sp, _mm_shuffle_epi32(sp, _MM_SHUFFLE(1, 0, 3, 2)));
  sp = _mm_add_epi32(sp, _mm_shuffle_epi32(sp, _MM_SHUFFLE(0, 0, 0, 1)));
  primary.sum_qs = static_cast<int16_t>(_mm_cvtsi128_si32(sp));
  if (__builtin_expect((d_fp16 & 0x7c00u) == 0x7c00u, 0))
   return false;

  const __m512 p_scale = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(v_h)));
  __m512 dec0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i8_0)), p_scale);
  __m512 dec1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i8_1)), p_scale);
  asm volatile("" : "+v"(dec0), "+v"(dec1));
  const __m512 r0 = _mm512_sub_ps(v0, dec0);
  const __m512 r1 = _mm512_sub_ps(v1, dec1);
  const float r_max_abs = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(r0), _mm512_abs_ps(r1)));
  if (__builtin_expect(r_max_abs < kMinScaleThreshold, 0)) {
   residual.d = 0;
   residual.sum_qs = 0;
   std::memset(residual.qs, 0, 32);
   return true;
  }
  const float rd = r_max_abs / 127.0f;
  const float rid = 1.0f / rd;
  residual.d = static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(rd), _MM_FROUND_TO_NEAREST_INT)));
  const __m512 rvinv = _mm512_set1_ps(rid);
  const __m128i ri8_0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(r0, rvinv)));
  const __m128i ri8_1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(r1, rvinv)));
  const __m256i ri8_all = _mm256_set_m128i(ri8_1, ri8_0);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(residual.qs), ri8_all);
  const __m256i sum_r_v = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, ri8_all), ones_i16);
  __m128i sr = _mm_add_epi32(_mm256_castsi256_si128(sum_r_v), _mm256_extracti128_si256(sum_r_v, 1));
  sr = _mm_add_epi32(sr, _mm_shuffle_epi32(sr, _MM_SHUFFLE(1, 0, 3, 2)));
  sr = _mm_add_epi32(sr, _mm_shuffle_epi32(sr, _MM_SHUFFLE(0, 0, 0, 1)));
  residual.sum_qs = static_cast<int16_t>(_mm_cvtsi128_si32(sr));
  return true;
 }
#endif
#if defined(__AVX2__) && defined(__F16C__)
 if (policy == CPUProjectionNumericalPolicy::BackendNative) {
  // Single-pass in-register AVX2+F16C TwoTermQ8 quantization: loads `source[0..31]`
  // once, checks finiteness, publishes primary Q8_1, computes exact residual in YMM
  // registers (with fp-contract barrier matching `quantizeResidualBlock`), and
  // publishes residual Q8_1 with zero stack roundtrips and zero `activeISALevel()` calls.
  const __m256 v0 = _mm256_loadu_ps(source + 0);
  const __m256 v1 = _mm256_loadu_ps(source + 8);
  const __m256 v2 = _mm256_loadu_ps(source + 16);
  const __m256 v3 = _mm256_loadu_ps(source + 24);
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 abs0 = _mm256_and_ps(v0, abs_mask);
  const __m256 abs1 = _mm256_and_ps(v1, abs_mask);
  const __m256 abs2 = _mm256_and_ps(v2, abs_mask);
  const __m256 abs3 = _mm256_and_ps(v3, abs_mask);
  const __m256 inf_v = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(abs0, inf_v, _CMP_LT_OQ));
  const int m1 = _mm256_movemask_ps(_mm256_cmp_ps(abs1, inf_v, _CMP_LT_OQ));
  const int m2 = _mm256_movemask_ps(_mm256_cmp_ps(abs2, inf_v, _CMP_LT_OQ));
  const int m3 = _mm256_movemask_ps(_mm256_cmp_ps(abs3, inf_v, _CMP_LT_OQ));
  if (__builtin_expect((m0 & m1 & m2 & m3) != 0xff, 0)) {
   primary.d = 0x7c00u;
   return false;
  }
  auto hmax256 = [](__m256 x) noexcept -> float {
   __m128 hi = _mm256_extractf128_ps(x, 1);
   __m128 lo = _mm256_castps256_ps128(x);
   lo = _mm_max_ps(lo, hi);
   lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
   lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
   return _mm_cvtss_f32(lo);
  };
  auto pack_i32x4_to_i8 = [](__m256i q0, __m256i q1, __m256i q2, __m256i q3) noexcept -> __m256i {
   const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), _MM_SHUFFLE(3, 1, 2, 0));
   const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), _MM_SHUFFLE(3, 1, 2, 0));
   return _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0));
  };
  const float max_abs = hmax256(_mm256_max_ps(_mm256_max_ps(abs0, abs1), _mm256_max_ps(abs2, abs3)));
  constexpr float kMinScaleThreshold = 1e-10f;
  if (__builtin_expect(max_abs < kMinScaleThreshold, 0)) {
   primary.d = 0;
   primary.sum_qs = 0;
   std::memset(primary.qs, 0, 32);
   residual.d = 0;
   residual.sum_qs = 0;
   std::memset(residual.qs, 0, 32);
   return true;
  }
  const float d = max_abs / 127.0f;
  const float id = 1.0f / d;
  const __m128i v_h = _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT);
  const std::uint16_t d_fp16 = static_cast<std::uint16_t>(_mm_cvtsi128_si32(v_h));
  primary.d = d_fp16;
  const __m256 vinv = _mm256_set1_ps(id);
  const __m256i i8_all = pack_i32x4_to_i8(
      _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)),
      _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)),
      _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv)),
      _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv)));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(primary.qs), i8_all);
  const __m256i ones_u8 = _mm256_set1_epi8(1);
  const __m256i ones_i16 = _mm256_set1_epi16(1);
  const __m256i sum_p_v = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, i8_all), ones_i16);
  __m128i sp = _mm_add_epi32(_mm256_castsi256_si128(sum_p_v), _mm256_extracti128_si256(sum_p_v, 1));
  sp = _mm_add_epi32(sp, _mm_shuffle_epi32(sp, _MM_SHUFFLE(1, 0, 3, 2)));
  sp = _mm_add_epi32(sp, _mm_shuffle_epi32(sp, _MM_SHUFFLE(0, 0, 0, 1)));
  primary.sum_qs = static_cast<int16_t>(_mm_cvtsi128_si32(sp));
  if (__builtin_expect((d_fp16 & 0x7c00u) == 0x7c00u, 0))
   return false;

  const __m256 p_scale = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(v_h)));
  const __m128i i8_lo = _mm256_castsi256_si128(i8_all);
  const __m128i i8_hi = _mm256_extracti128_si256(i8_all, 1);
  __m256 dec0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_lo)), p_scale);
  __m256 dec1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(i8_lo, 8))), p_scale);
  __m256 dec2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_hi)), p_scale);
  __m256 dec3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(i8_hi, 8))), p_scale);
  asm volatile("" : "+x"(dec0), "+x"(dec1), "+x"(dec2), "+x"(dec3));
  const __m256 r0 = _mm256_sub_ps(v0, dec0);
  const __m256 r1 = _mm256_sub_ps(v1, dec1);
  const __m256 r2 = _mm256_sub_ps(v2, dec2);
  const __m256 r3 = _mm256_sub_ps(v3, dec3);
  const float r_max_abs = hmax256(_mm256_max_ps(
      _mm256_max_ps(_mm256_and_ps(r0, abs_mask), _mm256_and_ps(r1, abs_mask)),
      _mm256_max_ps(_mm256_and_ps(r2, abs_mask), _mm256_and_ps(r3, abs_mask))));
  if (__builtin_expect(r_max_abs < kMinScaleThreshold, 0)) {
   residual.d = 0;
   residual.sum_qs = 0;
   std::memset(residual.qs, 0, 32);
   return true;
  }
  const float rd = r_max_abs / 127.0f;
  const float rid = 1.0f / rd;
  residual.d = static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(rd), _MM_FROUND_TO_NEAREST_INT)));
  const __m256 rvinv = _mm256_set1_ps(rid);
  const __m256i ri8_all = pack_i32x4_to_i8(
      _mm256_cvtps_epi32(_mm256_mul_ps(r0, rvinv)),
      _mm256_cvtps_epi32(_mm256_mul_ps(r1, rvinv)),
      _mm256_cvtps_epi32(_mm256_mul_ps(r2, rvinv)),
      _mm256_cvtps_epi32(_mm256_mul_ps(r3, rvinv)));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(residual.qs), ri8_all);
  const __m256i sum_r_v = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, ri8_all), ones_i16);
  __m128i sr = _mm_add_epi32(_mm256_castsi256_si128(sum_r_v), _mm256_extracti128_si256(sum_r_v, 1));
  sr = _mm_add_epi32(sr, _mm_shuffle_epi32(sr, _MM_SHUFFLE(1, 0, 3, 2)));
  sr = _mm_add_epi32(sr, _mm_shuffle_epi32(sr, _MM_SHUFFLE(0, 0, 0, 1)));
  residual.sum_qs = static_cast<int16_t>(_mm_cvtsi128_si32(sr));
  return true;
 }
#endif
 bool finite = true;
#if defined(__AVX512F__)
 if (use_avx512) {
  const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  const __m512 inf_v = _mm512_set1_ps(std::numeric_limits<float>::infinity());
  const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_and_ps(_mm512_loadu_ps(source), abs_mask), inf_v, _CMP_LT_OQ);
  const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_and_ps(_mm512_loadu_ps(source + 16), abs_mask), inf_v, _CMP_LT_OQ);
  finite = ((m0 & m1) == 0xffffu);
 } else
#else
 (void)use_avx512;
#endif
#if defined(__AVX2__)
 {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 inf_v = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(source + 0), abs_mask), inf_v, _CMP_LT_OQ));
  const int m1 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(source + 8), abs_mask), inf_v, _CMP_LT_OQ));
  const int m2 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(source + 16), abs_mask), inf_v, _CMP_LT_OQ));
  const int m3 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(source + 24), abs_mask), inf_v, _CMP_LT_OQ));
  finite = ((m0 & m1 & m2 & m3) == 0xff);
 }
#else
 {
  for (int element = 0; element < 32; ++element)
   finite = finite && std::isfinite(source[element]);
 }
#endif
 if (!finite) {
  primary.d = 0x7c00u;
  return false;
 }
 quantizeActivationBlock(source, primary, 32, policy);
 if ((primary.d & 0x7c00u) == 0x7c00u)
  return false;
 quantizeResidualBlock(source, primary, residual, policy);
 return true;
}

template<class Publication>
inline void cpuQ8ResidualCorrectedProjectionImpl(const CPUNativeQuantisedPackedWeights&packed,const float*input,
 float*output,DeviceRowRange rows,std::span<Q8_1Block>primary,std::span<Q8_1Block>residual,Publication publication,
 std::atomic<std::uint64_t>*shared_failed_epoch=nullptr,std::uint64_t epoch_tag=0u) {
 const int physical=rows.physicalRows(),n=packed.N,k=packed.K,bpr=packed.blocks_per_row;
 validateCPUQ8ResidualSource(packed,physical,n,k);
 const auto needed=cpuProjectionQ8Blocks(physical,k);
 if(!input||!output||input==output||primary.size()<needed||residual.size()<needed||primary.data()==residual.data())
  throw std::invalid_argument("Two-term CPU Q8 requires distinct prepared operands and complete admitted primary/residual banks");
 const std::array writes{
  Q8ResidualStorageSpan{output,static_cast<std::size_t>(physical)*n*sizeof(float),alignof(float)},
  Q8ResidualStorageSpan{primary.data(),needed*sizeof(Q8_1Block),alignof(Q8_1Block)},
  Q8ResidualStorageSpan{residual.data(),needed*sizeof(Q8_1Block),alignof(Q8_1Block)}};
 const std::array reads{
  Q8ResidualStorageSpan{input,static_cast<std::size_t>(physical)*k*sizeof(float),alignof(float)},
  Q8ResidualStorageSpan{packed.interleavedBase(),interleavedWorkspaceSize(packed),1},
  Q8ResidualStorageSpan{rows.countOwner(),rows.countOwner()?sizeof(std::int32_t):0,alignof(std::int32_t)},
  Q8ResidualStorageSpan{&packed,sizeof(packed),alignof(CPUNativeQuantisedPackedWeights)}};
 validateQ8ResidualStorage(writes,reads);
 if constexpr(std::is_same_v<Publication,HCDownQ8Publication>) {
  const auto bytes=static_cast<std::size_t>(physical)*k*sizeof(float);
  const std::array activationWrites{Q8ResidualStorageSpan{publication.activated,bytes,alignof(float)}};
  const std::array activationReads{
   Q8ResidualStorageSpan{input,publication.activated==input?0:bytes,alignof(float)},
   reads[1],reads[2],reads[3],writes[0],writes[1],writes[2]};
  if(!publication.activated)throw std::invalid_argument("HC CPU requires its retained activation output");
  validateQ8ResidualStorage(activationWrites,activationReads);
 }
 const int live=rows.activeRowsFor(rows.countOwner()?*rows.countOwner():rows.countCapacity());
 if(live<0)throw std::invalid_argument("Two-term CPU Q8 live count exceeds retained capacity");
 if(!llaminar::v2::beginWorkshare(live!=0))return;
#if defined(__aarch64__) && defined(__ARM_NEON)
 const auto avx512=neon_execution::instruction(ISAPath::AUTO);
#else
 const bool avx512=activeISALevel()>=ISALevel::AVX512;
#endif
 const int publicationWidth=[] {
  if constexpr(std::is_same_v<Publication,HCDownQ8Publication>)return qwen4exp::cpu_detail::vectorWidth();
  else return 1;
 }();
 // HC retains the original row-local256-channel activation grain. Each task
 // publishes its own eight-or-fewer complete Q8 blocks, so M1/K320 exposes
 // two independent owners instead of serializing all SiLU work on one row.
 // Wider tasks also amortize ISA dispatch without ten adjacent block writers
 // contending on the compact36-byte Q8 bank cache lines. Ordinary already-
 // activated publication keeps one task per row and its original block loop.
 constexpr bool hcPublication=std::is_same_v<Publication,HCDownQ8Publication>;
 // For single-row M=1 HC decode (e.g. bpr=10, K=320), split across 2-block
 // (72-byte) pairs so 5 workers quantize in parallel with minimal cache-line
 // sharing; for single-row wide-K ActivatedQ8Publication (e.g. hc_down bpr=320,
 // K=10240), split into 16-block chunks so 20 workers quantize in parallel
 // instead of serializing all 10,240 floats on one core.
 const int pubBlocksPerTask = hcPublication
     ? ((live == 1 && bpr > 2) ? 2 : 8)
     : ((live == 1 && bpr >= 16) ? 16 : bpr);
 const std::int64_t publicationTilesPerRow =
     (pubBlocksPerTask > 0 && pubBlocksPerTask < bpr)
         ? (static_cast<std::int64_t>(bpr) + pubBlocksPerTask - 1) / pubBlocksPerTask
         : 1;
 // Shared nonfinite flag published inside the quantization workshare; the
 // workshare's implicit barrier guarantees every thread observes the complete
 // validity decision in O(1) without rescanning all live*bpr blocks.
 std::atomic<bool> failed{false};
 auto work=[&]() {
#pragma omp for schedule(static)
  for(std::int64_t task=0;task<static_cast<std::int64_t>(live)*publicationTilesPerRow;++task) {
   const auto row=task/publicationTilesPerRow;
   const int firstBlock=publicationTilesPerRow>1?static_cast<int>(task%publicationTilesPerRow)*pubBlocksPerTask:0;
   const int lastBlock=publicationTilesPerRow>1?std::min(firstBlock+pubBlocksPerTask,bpr):bpr;
   if constexpr(std::is_same_v<Publication,HCDownQ8Publication>) {
    //256 and every admitted K are multiples of32, hence each SIMD vector has
    // the same original row/channel boundary. Exact input/activated alias is
    // safe: another tile never reads or writes any channel owned by this tile.
    const auto base=static_cast<std::size_t>(row)*k;
    qwen4exp::cpu_detail::residualDownChannels(input+base,publication.activated+base,
      firstBlock*32,lastBlock*32,publicationWidth);
   }
#if defined(__AVX512F__)
   const bool use_avx512_finite = avx512;
#else
   constexpr bool use_avx512_finite = false;
#endif
   bool tile_failed = false;
   for(int block=firstBlock;block<lastBlock;++block) {
   const auto offset=static_cast<std::size_t>(row)*bpr+block;
   const auto*source=input+static_cast<std::size_t>(row)*k+block*32;
   if constexpr(std::is_same_v<Publication,HCDownQ8Publication>) {
    source=publication.activated+static_cast<std::size_t>(row)*k+block*32;
   }
   if(!quantizeTwoTermQ8BlockChecked(source,primary[offset],residual[offset],
     packed.numerical_policy,use_avx512_finite))
    tile_failed=true;
   }
   if(tile_failed) {
    failed.store(true,std::memory_order_relaxed);
    if(shared_failed_epoch && epoch_tag!=0u)
     shared_failed_epoch->store(epoch_tag,std::memory_order_relaxed);
   }
  }
  // The first workshare's implicit barrier authenticates every active primary
  // scale. All workers observe the same status without a throw inside this
  // workshare. When called inside an enclosing lexical workshare with a
  // caller-owned monotonic failure epoch, one atomic load replaces (T-1)*bpr
  // redundant primary-scale scans across all workers.
  bool any_failed = false;
  if (llaminar::v2::inLexicalWorkshare()) {
   if (shared_failed_epoch && epoch_tag != 0u) {
    any_failed = (shared_failed_epoch->load(std::memory_order_relaxed) == epoch_tag);
   } else {
    const int total_blocks = live * bpr;
    for (int i = 0; i < total_blocks; ++i) {
     if ((primary[i].d & 0x7c00u) == 0x7c00u) {
      any_failed = true;
      break;
     }
    }
   }
   if (any_failed) failed.store(true, std::memory_order_relaxed);
  } else {
   any_failed = failed.load(std::memory_order_relaxed);
  }
  if(!any_failed) {
   cpuQ8ResidualProjectionWorkshare(packed,output,live,primary,residual,avx512);
  } else {
   (void)llaminar::v2::beginWorkshare(false);
  }
 };
 OMP_WORKSHARE_REGION(work);
 if(failed.load(std::memory_order_relaxed))throw std::invalid_argument("Two-term CPU Q8 activation is nonfinite or its native primary half scale overflows");
}
/** @brief Preserve the original already-activated CPU entrypoint and source program.
 * @param packed Exact retained prepared source.
 * @param input Original activated FP32 rows.
 * @param output Distinct retained FP32 projection output.
 * @param rows Original physical/live prefix authority.
 * @param primary Admitted primary Q8 block bank.
 * @param residual Admitted residual Q8 block bank.
 * @param shared_failed_epoch Optional caller-owned monotonic failure-epoch atomic for O(1) lexical workshare checks.
 * @param epoch_tag Strictly unique positive tag for this invocation when @p shared_failed_epoch is provided.
 */
inline void cpuQ8ResidualCorrectedProjection(const CPUNativeQuantisedPackedWeights& packed,const float* input,
 float* output,DeviceRowRange rows,std::span<Q8_1Block> primary,std::span<Q8_1Block> residual,
 std::atomic<std::uint64_t>* shared_failed_epoch = nullptr, std::uint64_t epoch_tag = 0u) {
 cpuQ8ResidualCorrectedProjectionImpl(packed,input,output,rows,primary,residual,ActivatedQ8Publication{},
  shared_failed_epoch,epoch_tag);
}
/** @brief Author original HC activation and both banks before the same projection workshare.
 * @param packed Exact retained prepared source.
 * @param input Original raw down-projection values.
 * @param activated Retained original /4 SiLU result; exact input alias is permitted.
 * @param output Distinct retained FP32 projection output.
 * @param rows Original physical/live prefix authority.
 * @param primary Admitted primary Q8 block bank.
 * @param residual Admitted residual Q8 block bank.
 * @param shared_failed_epoch Optional caller-owned monotonic failure-epoch atomic for O(1) lexical workshare checks.
 * @param epoch_tag Strictly unique positive tag for this invocation when @p shared_failed_epoch is provided.
 */
inline void cpuHCResidualDownQ8Projection(const CPUNativeQuantisedPackedWeights& packed,const float* input,float* activated,
 float* output,DeviceRowRange rows,std::span<Q8_1Block> primary,std::span<Q8_1Block> residual,
 std::atomic<std::uint64_t>* shared_failed_epoch = nullptr, std::uint64_t epoch_tag = 0u) {
 cpuQ8ResidualCorrectedProjectionImpl(packed,input,output,rows,primary,residual,HCDownQ8Publication{activated},
  shared_failed_epoch,epoch_tag);
}

}
