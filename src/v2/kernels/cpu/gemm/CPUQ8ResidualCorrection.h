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
  if(nibble)gemm_2row_native_chunk_avx2(packed,primary0,residual0,term0,term1,chunk,0,blocks,lut,false);
  else gemm_2row_non_nibble_chunk_avx2(packed,primary0,residual0,term0,term1,chunk,0,blocks,false);
  if(primary1)
  {
   if(nibble)gemm_2row_native_chunk_avx2(packed,primary1,residual1,term2,term3,chunk,0,blocks,lut,false);
   else gemm_2row_non_nibble_chunk_avx2(packed,primary1,residual1,term2,term3,chunk,0,blocks,false);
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
#pragma omp for schedule(static)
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
 bool already_private) noexcept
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
#if !defined(__aarch64__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
 const int total_chunks = 4 * local_chunks_per_branch;
 const int full_per_thread = total_chunks / team_nt;
 const int f_begin = tid * full_per_thread;
 const int f_end = f_begin + full_per_thread;
 for (int g = f_begin; g < f_end; ++g)
 {
  const int b = g / local_chunks_per_branch;
  const int lc = g % local_chunks_per_branch;
  const int chunk = b * branch_chunks + chunk_offset + lc;
  int next_c = -1;
  if (g + 1 < f_end)
  {
   const int nb = (g + 1) / local_chunks_per_branch;
   const int nlc = (g + 1) % local_chunks_per_branch;
   next_c = nb * branch_chunks + chunk_offset + nlc;
  }
  gemm_2row_non_nibble_chunk<true>(
      packed, primary_base, residual_base,
      local_up_out + static_cast<size_t>(g) * 64u, nullptr,
      chunk, 0, bpr, false, 64, next_c);
 }
 const int rem_chunks = total_chunks - full_per_thread * team_nt;
 if (rem_chunks > 0)
 {
  const int tail_chunk_base = full_per_thread * team_nt;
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
   gemm_2row_q8_halfchunk_avx512<true>(
       packed, primary_base, residual_base,
       local_up_out + static_cast<size_t>(g) * 64u, nullptr,
       chunk, half, 0, bpr, false, next_c);
  }
 }
#else
 (void)local_up_out; (void)branch_chunks; (void)chunk_offset; (void)local_chunks_per_branch;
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
 {
  for (int element = 0; element < 32; ++element)
   finite = finite && std::isfinite(source[element]);
 }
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
