/**
 * @file ROCmQ8ResidualGrouped.cuh
 * @brief gfx906 native grouped two-term dots with cooperative operand reuse.
 *
 * The installed NativeQuantised group maps four rows and adjacent columns to each
 * worker. The retained Q8 fast specialization stages both original activation banks
 * and unchanged native weight words once per 32-row production tile. The exact
 * gfx906 program stages successive K32 pairs using separate 64-thread producers
 * and one producer/retirement join per pair. Other native programs and the
 * explicit original reference retain single-group staging. Output ownership and
 * each independent K32 FP32 contribution/fold remain unchanged; the complete
 * terms receive one final sum. Both schedules retain the shipping zero-spill
 * gate and need no global partials.
 * Native signed INT8 dot products share the exact unsaturated arithmetic
 * contract across gfx906 and gfx1100; lane ownership and reductions are unchanged.
 */
#pragma once
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/common/Q8ResidualCorrection.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
namespace llaminar2::rocm_q8_residual {
/**
 * @brief Compute one 32x64 native-dot tile over the actual live rows only.
 * @tparam StagingMode Zero selects the compiled native production schedule; one retains the original single-group reference.
 * @param a Borrowed prepared source, device count and four persistent Q8 banks.
 *
 * Production mode (`StagingMode == 0`) uses double-buffered BPT=2 K-group
 * staging (`2` K32 blocks per buffer = `0.5` barriers/K-block), `uint4`
 * coalesced global loads across all 256 threads, `int4`/`int2` LDS vector
 * reads, and simultaneous primary/residual `sdot4` sharing one weight LDS
 * load. Output ownership and every K32 FP32 contribution/fold remain
 * bit-identical to `StagingMode == 1`.
 */
template<int StagingMode, bool Coalesced = false>
#if defined(__GFX9__)
__global__ __launch_bounds__(256, (StagingMode == 0 && !Coalesced) ? 3 : 2)
#else
__global__ __launch_bounds__(256, 2)
#endif
void projectGrouped(GPUQ8ResidualCorrectionArgs a) {
 static_assert(StagingMode==0||StagingMode==1,"Two-term Q8 staging must name native production or the original single-group reference");
 constexpr int Rows=32,Cols=64,Words=8,RowsPerThread=4;
 const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(a.weights.n));
 const auto columnTiles=(nCols+Cols-1u)/Cols;
 const auto rowTiles=(static_cast<unsigned>(a.rows.physicalRows())+Rows-1u)/Rows;
 const unsigned rowBase=__builtin_amdgcn_readfirstlane((StagingMode==0)
  ? (blockIdx.x%rowTiles)*Rows
  : (blockIdx.x/columnTiles)*Rows);
 const unsigned columnBase=__builtin_amdgcn_readfirstlane((StagingMode==0)
  ? (blockIdx.x/rowTiles)*Cols
  : (blockIdx.x%columnTiles)*Cols);
 const int live=__builtin_amdgcn_readfirstlane(a.rows.activeRows());if(rowBase>=static_cast<unsigned>(live)||columnBase>=nCols)return;
 const int localRow=(StagingMode==0 && Coalesced)?((threadIdx.x>>5)*RowsPerThread):((threadIdx.x&7)*RowsPerThread);
 const int localColumn=(StagingMode==0 && Coalesced)?((threadIdx.x&31)*2):((threadIdx.x>>3)*2);
 float sum0[RowsPerThread][2]{},sum1[RowsPerThread][2]{};
 if constexpr (StagingMode == 0) {
  const unsigned bpr = __builtin_amdgcn_readfirstlane(a.weights.blocks_per_row);
  if (bpr > 0u) {
   // Bank-conflict-free double-buffered BPT=2 cooperative staging with column-major
   // L2 tile order (rowBase varies fastest so weight columns remain hot in L2).
   // Threads 0..63 load 2x32 primary K32 blocks, 64..127 load 2x32 residual blocks,
   // and 128..255 load 2x64 weight blocks (full 32B = 2x uint4 per thread -> 0 LDS
   // write bank conflicts). Simultaneous dot0/dot1 shares one sW LDS load per word
   // (<=84 VGPRs, 0B spills, 3 waves/SIMD on gfx906).
   constexpr int BPT = 2;
   __shared__ __align__(16) int sP[2][BPT * Words][Rows + 4];
   __shared__ __align__(16) int sR[2][BPT * Words][Rows + 4];
   __shared__ __align__(16) int sW[2][BPT * Words][Cols + 4];
   __shared__ __align__(16) float sPS[2][BPT][Rows];
   __shared__ __align__(16) float sRS[2][BPT][Rows];
   __shared__ __align__(16) float sWS[2][BPT][Cols];

   const int tid = static_cast<int>(threadIdx.x);
   const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live));
   const bool mFull = (__builtin_amdgcn_readfirstlane(rowBase + Rows <= uLive ? 1 : 0) != 0);
   const bool nFull = (__builtin_amdgcn_readfirstlane(columnBase + Cols <= nCols ? 1 : 0) != 0);
   const std::int8_t* __restrict__ pBase = a.primary;
   const float* __restrict__ pScBase = a.primaryScales;
   const std::int8_t* __restrict__ rBase = a.residual;
   const float* __restrict__ rScBase = a.residualScales;
   const std::uint8_t* __restrict__ wBase = a.weights.payload;
   const unsigned short* __restrict__ wScBase = static_cast<const unsigned short*>(a.weights.scales);
   uint4 d0 = make_uint4(0u, 0u, 0u, 0u), d1 = make_uint4(0u, 0u, 0u, 0u);
   unsigned sc_raw = 0u;

   auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
    if (tid < 128) {
     const bool isR = (tid >= 64);
     const int l = tid & 63;
     const int bp = l >> 5;
     const int mi = l & 31;
     const unsigned gb = blkBase + static_cast<unsigned>(bp);
     const unsigned gm = rowBase + static_cast<unsigned>(mi);
     if (gb < bpr && (mFull || gm < uLive)) {
      const std::uint64_t ab = static_cast<std::uint64_t>(gm) * bpr + gb;
      const uint4 *ptr = reinterpret_cast<const uint4 *>((isR ? rBase : pBase) + ab * 32u);
      d0 = ptr[0];
      d1 = ptr[1];
      sc_raw = __float_as_uint((isR ? rScBase : pScBase)[ab]);
     } else {
      d0 = make_uint4(0u, 0u, 0u, 0u);
      d1 = make_uint4(0u, 0u, 0u, 0u);
      sc_raw = 0u;
     }
    } else {
     const int l = tid - 128;
     const int bp = l >> 6;
     const int ni = l & 63;
     const unsigned gb = blkBase + static_cast<unsigned>(bp);
     const unsigned gn = columnBase + static_cast<unsigned>(ni);
     if (gb < bpr && (nFull || gn < nCols)) {
      const std::uint64_t wb = static_cast<std::uint64_t>(gb) * nCols + gn;
      const uint4 *ptr = reinterpret_cast<const uint4 *>(wBase + wb * 32u);
      d0 = ptr[0];
      d1 = ptr[1];
      sc_raw = static_cast<unsigned>(wScBase[wb]);
     } else {
      d0 = make_uint4(0u, 0u, 0u, 0u);
      d1 = make_uint4(0u, 0u, 0u, 0u);
      sc_raw = 0u;
     }
    }
   };
   auto stage = [&](int buf) __attribute__((always_inline)) {
    if (tid < 64) {
     const int bp = tid >> 5, mi = tid & 31, kg = bp * Words;
     sP[buf][kg + 0][mi] = static_cast<int>(d0.x);
     sP[buf][kg + 1][mi] = static_cast<int>(d0.y);
     sP[buf][kg + 2][mi] = static_cast<int>(d0.z);
     sP[buf][kg + 3][mi] = static_cast<int>(d0.w);
     sP[buf][kg + 4][mi] = static_cast<int>(d1.x);
     sP[buf][kg + 5][mi] = static_cast<int>(d1.y);
     sP[buf][kg + 6][mi] = static_cast<int>(d1.z);
     sP[buf][kg + 7][mi] = static_cast<int>(d1.w);
     sPS[buf][bp][mi] = __uint_as_float(sc_raw);
    } else if (tid < 128) {
     const int l = tid - 64, bp = l >> 5, mi = l & 31, kg = bp * Words;
     sR[buf][kg + 0][mi] = static_cast<int>(d0.x);
     sR[buf][kg + 1][mi] = static_cast<int>(d0.y);
     sR[buf][kg + 2][mi] = static_cast<int>(d0.z);
     sR[buf][kg + 3][mi] = static_cast<int>(d0.w);
     sR[buf][kg + 4][mi] = static_cast<int>(d1.x);
     sR[buf][kg + 5][mi] = static_cast<int>(d1.y);
     sR[buf][kg + 6][mi] = static_cast<int>(d1.z);
     sR[buf][kg + 7][mi] = static_cast<int>(d1.w);
     sRS[buf][bp][mi] = __uint_as_float(sc_raw);
    } else {
     const int l = tid - 128, bp = l >> 6, ni = l & 63, kg = bp * Words;
     sW[buf][kg + 0][ni] = static_cast<int>(d0.x);
     sW[buf][kg + 1][ni] = static_cast<int>(d0.y);
     sW[buf][kg + 2][ni] = static_cast<int>(d0.z);
     sW[buf][kg + 3][ni] = static_cast<int>(d0.w);
     sW[buf][kg + 4][ni] = static_cast<int>(d1.x);
     sW[buf][kg + 5][ni] = static_cast<int>(d1.y);
     sW[buf][kg + 6][ni] = static_cast<int>(d1.z);
     sW[buf][kg + 7][ni] = static_cast<int>(d1.w);
     sWS[buf][bp][ni] = __half2float(__ushort_as_half(static_cast<unsigned short>(sc_raw)));
    }
   };

   issue(0u);
   stage(0);
   __syncthreads();
   int cur = 0;

#pragma clang loop unroll(disable)
   for (unsigned groupBase = 0u; groupBase < bpr; groupBase += 2u) {
    const bool hasNext = (groupBase + 2u < bpr);
    if (hasNext) issue(groupBase + 2u);
#pragma unroll 1
    for (int slot = 0; slot < BPT; ++slot) {
     if (groupBase + static_cast<unsigned>(slot) >= bpr) break;
     int dot0[RowsPerThread][2], dot1[RowsPerThread][2];
     int4 pv = *reinterpret_cast<const int4 *>(&sP[cur][slot * Words + 0][localRow]);
     int2 wv = *reinterpret_cast<const int2 *>(&sW[cur][slot * Words + 0][localColumn]);
#pragma unroll
     for (int word = 0; word < Words; ++word) {
      const int4 rv = *reinterpret_cast<const int4 *>(&sR[cur][slot * Words + word][localRow]);
      const int p[4] = {pv.x, pv.y, pv.z, pv.w};
      const int w[2] = {wv.x, wv.y};
#pragma unroll
      for (int row = 0; row < RowsPerThread; ++row) {
       dot0[row][0] = (word == 0) ? ::llaminar2::rocm_integer_contract::signedDot4(p[row], w[0], 0)
                                  : ::llaminar2::rocm_integer_contract::signedDot4(p[row], w[0], dot0[row][0]);
       dot0[row][1] = (word == 0) ? ::llaminar2::rocm_integer_contract::signedDot4(p[row], w[1], 0)
                                  : ::llaminar2::rocm_integer_contract::signedDot4(p[row], w[1], dot0[row][1]);
      }
      int4 pvn{};
      int2 wvn{};
      if (word < Words - 1) {
       pvn = *reinterpret_cast<const int4 *>(&sP[cur][slot * Words + word + 1][localRow]);
       wvn = *reinterpret_cast<const int2 *>(&sW[cur][slot * Words + word + 1][localColumn]);
      }
      const int r[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
      for (int row = 0; row < RowsPerThread; ++row) {
       dot1[row][0] = (word == 0) ? ::llaminar2::rocm_integer_contract::signedDot4(r[row], w[0], 0)
                                  : ::llaminar2::rocm_integer_contract::signedDot4(r[row], w[0], dot1[row][0]);
       dot1[row][1] = (word == 0) ? ::llaminar2::rocm_integer_contract::signedDot4(r[row], w[1], 0)
                                  : ::llaminar2::rocm_integer_contract::signedDot4(r[row], w[1], dot1[row][1]);
      }
      pv = pvn;
      wv = wvn;
     }
     const float2 wsv = *reinterpret_cast<const float2 *>(&sWS[cur][slot][localColumn]);
     const float wScale[2] = {wsv.x, wsv.y};
#pragma unroll
     for (int row = 0; row < RowsPerThread; ++row) {
      const float pSc = sPS[cur][slot][localRow + row];
      const float rSc = sRS[cur][slot][localRow + row];
#pragma unroll
      for (int column = 0; column < 2; ++column) {
       sum0[row][column] = device_fp32_contract::add(sum0[row][column],
        device_native_quantised_contract::singleScaleBlock(dot0[row][column], wScale[column], pSc));
       sum1[row][column] = device_fp32_contract::add(sum1[row][column],
        device_native_quantised_contract::singleScaleBlock(dot1[row][column], wScale[column], rSc));
      }
     }
    }
    if (hasNext) {
     cur ^= 1;
     stage(cur);
     __syncthreads();
    }
   }
  }
  const bool vec2Store = ((a.weights.n & 1) == 0) &&
   (columnBase + Cols <= static_cast<unsigned>(a.weights.n)) &&
   ((reinterpret_cast<std::uintptr_t>(a.output) & 7u) == 0u);
#pragma unroll
  for (int row = 0; row < RowsPerThread; ++row) {
   const auto mr = rowBase + static_cast<std::uint64_t>(localRow + row);
   if (mr < static_cast<std::uint64_t>(live)) {
    if (vec2Store) {
     const float v0 = device_fp32_contract::add(sum0[row][0], sum1[row][0]);
     const float v1 = device_fp32_contract::add(sum0[row][1], sum1[row][1]);
#if defined(__GFX9__)
     if constexpr (Coalesced) {
      // Bypass MI50 L2 on streaming 20+ MB HC_Up output writes so the 3.28 MB Q8 weight
      // matrix stays L2-resident across row tiles without RFO write-allocate traffic.
      using f32x2 = float __attribute__((ext_vector_type(2)));
      __builtin_nontemporal_store(
          f32x2{v0, v1},
          reinterpret_cast<f32x2 *>(a.output + mr * a.weights.n + columnBase + localColumn));
     } else {
      *reinterpret_cast<float2 *>(a.output + mr * a.weights.n + columnBase + localColumn) = make_float2(v0, v1);
     }
#else
     *reinterpret_cast<float2 *>(a.output + mr * a.weights.n + columnBase + localColumn) = make_float2(v0, v1);
#endif
    } else {
#pragma unroll
     for (int column = 0; column < 2; ++column) {
      const unsigned nc = columnBase + static_cast<unsigned>(localColumn + column);
      if (nc < static_cast<unsigned>(a.weights.n))
       a.output[mr * a.weights.n + nc] = device_fp32_contract::add(sum0[row][column], sum1[row][column]);
     }
    }
   }
  }
  return;
 } else {
  constexpr int StagedK32Groups=1;
  __shared__ int primary[StagedK32Groups][Words][Rows],residual[StagedK32Groups][Words][Rows],weights[StagedK32Groups][Words][Cols];
  __shared__ float primaryScale[StagedK32Groups][Rows],residualScale[StagedK32Groups][Rows],weightScale[StagedK32Groups][Cols];
  const int producerSlot=0;
  const int producerThread=threadIdx.x;
  for(unsigned groupBase=0;groupBase<a.weights.blocks_per_row;++groupBase) {
   const auto group=groupBase;
   if(producerThread<Rows) {
    const auto row=rowBase+producerThread;
    const auto block=row*a.weights.blocks_per_row+group;
#pragma unroll
    for(int word=0;word<Words;++word) {
     primary[producerSlot][word][producerThread]=row<static_cast<unsigned>(live)?reinterpret_cast<const int*>(a.primary+block*32)[word]:0;
     residual[producerSlot][word][producerThread]=row<static_cast<unsigned>(live)?reinterpret_cast<const int*>(a.residual+block*32)[word]:0;
    }
    primaryScale[producerSlot][producerThread]=row<static_cast<unsigned>(live)?a.primaryScales[block]:0.f;
    residualScale[producerSlot][producerThread]=row<static_cast<unsigned>(live)?a.residualScales[block]:0.f;
   }
   if(producerThread<Cols) {
    const unsigned column=columnBase+producerThread;
    const auto block=static_cast<std::uint64_t>(group)*a.weights.n+column;
#pragma unroll
    for(int word=0;word<Words;++word)
     weights[producerSlot][word][producerThread]=column<static_cast<unsigned>(a.weights.n)?reinterpret_cast<const int*>(a.weights.payload+block*32)[word]:0;
    weightScale[producerSlot][producerThread]=column<static_cast<unsigned>(a.weights.n)?
     __half2float(__ushort_as_half(static_cast<const unsigned short*>(a.weights.scales)[block])):0.f;
   }
   __syncthreads();
   int dot0[RowsPerThread][2]{},dot1[RowsPerThread][2]{};
#pragma clang loop unroll_count(2)
   for(int word=0;word<Words;++word) {
    int p[RowsPerThread],r[RowsPerThread],w[2];
#pragma unroll
    for(int row=0;row<RowsPerThread;++row) {
     p[row]=primary[0][word][localRow+row];
     r[row]=residual[0][word][localRow+row];
    }
#pragma unroll
    for(int column=0;column<2;++column)
     w[column]=weights[0][word][localColumn+column];
#pragma unroll
    for(int row=0;row<RowsPerThread;++row) {
#pragma unroll
     for(int column=0;column<2;++column) {
      dot0[row][column]=::llaminar2::rocm_integer_contract::signedDot4(p[row],w[column],dot0[row][column]);
      dot1[row][column]=::llaminar2::rocm_integer_contract::signedDot4(r[row],w[column],dot1[row][column]);
     }
    }
   }
   float pScale[RowsPerThread],rScale[RowsPerThread],wScale[2];
#pragma unroll
   for(int row=0;row<RowsPerThread;++row) {
    pScale[row]=primaryScale[0][localRow+row];
    rScale[row]=residualScale[0][localRow+row];
   }
#pragma unroll
   for(int column=0;column<2;++column)wScale[column]=weightScale[0][localColumn+column];
#pragma unroll
   for(int row=0;row<RowsPerThread;++row) {
#pragma unroll
    for(int column=0;column<2;++column) {
     sum0[row][column]=device_fp32_contract::add(sum0[row][column],
      device_native_quantised_contract::singleScaleBlock(dot0[row][column],wScale[column],pScale[row]));
     sum1[row][column]=device_fp32_contract::add(sum1[row][column],
      device_native_quantised_contract::singleScaleBlock(dot1[row][column],wScale[column],rScale[row]));
    }
   }
   __syncthreads();
  }
#pragma unroll
  for(int row=0;row<RowsPerThread;++row) {
#pragma unroll
   for(int column=0;column<2;++column) {
    const auto mr=rowBase+localRow+row;const unsigned nc=columnBase+localColumn+column;
    if(mr<static_cast<unsigned>(live)&&nc<static_cast<unsigned>(a.weights.n))
     a.output[mr*a.weights.n+nc]=device_fp32_contract::add(sum0[row][column],sum1[row][column]);
   }
  }
 }
}
/**
 * @brief Cooperative native-codebook tile, sharing original weights and both activation terms.
 * @tparam C Exact native physical codebook, including raw source factors and IQ signs.
 * @param a Original prepared planes and device-owned live row range.
 * @param tables Cold original-generation IQ view; no publication occurs here.
 *
 * Every K32 dot is exact integer arithmetic. Half dots and subgroup sums retain
 * the canonical asymmetric/IQ contribution tree; each term has its own increasing
 * K fold and the two complete terms are added only once. Inactive rows are never
 * read or written globally. LDS-only zero lanes are arithmetic tile padding.
 */
template <std::uint8_t C>
__global__ __launch_bounds__(256, 2) void projectNativeGrouped(GPUQ8ResidualCorrectionArgs a,
                                                               NativeEmbeddingIQTables tables)
{
    using Traits = NativeDecoder::CodebookTraits<C>;
    constexpr int Rows = 32, Cols = 64, Words = 8;
    const auto columnTiles = (static_cast<unsigned>(a.weights.n) + Cols - 1) / Cols;
    const auto rowBase = static_cast<std::uint64_t>(blockIdx.x / columnTiles) * Rows;
    const unsigned columnBase = (blockIdx.x % columnTiles) * Cols;
    const int live = a.rows.activeRows();
    if (rowBase >= static_cast<unsigned>(live))
        return;
    NativeDecoder decoder(tables);
    __shared__ float primaryScale[Rows], residualScale[Rows];
    __shared__ int primarySums[4][Rows], residualSums[4][Rows];
    __shared__ std::uint16_t scales[Cols], secondary[Cols], signs[Cols];
    __shared__ std::uint32_t emins[Cols];
    __shared__ int primary[Words][Rows], residual[Words][Rows], weights[Words][Cols];
    const int localRow = (threadIdx.x % 8) * 4, localColumn = (threadIdx.x / 8) * 2;
    float sum0[4][2]{}, sum1[4][2]{};
    for (unsigned group = 0; group < a.weights.blocks_per_row; ++group)
    {
        if (threadIdx.x < Rows)
        {
            const auto row = rowBase + threadIdx.x, index = row * a.weights.blocks_per_row + group;
            int sp[4]{}, sq[4]{};
#pragma unroll
            for (int word = 0; word < Words; ++word)
            {
                const int p = row < static_cast<unsigned>(live)
                                  ? reinterpret_cast<const int *>(a.primary + index * 32)[word]
                                  : 0;
                const int q = row < static_cast<unsigned>(live)
                                  ? reinterpret_cast<const int *>(a.residual + index * 32)[word]
                                  : 0;
                primary[word][threadIdx.x] = p;
                residual[word][threadIdx.x] = q;
                if constexpr (Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m)
                {
                    sp[word / 2] = ::llaminar2::rocm_integer_contract::signedDot4(p, 0x01010101, sp[word / 2]);
                    sq[word / 2] = ::llaminar2::rocm_integer_contract::signedDot4(q, 0x01010101, sq[word / 2]);
                }
            }
            if constexpr (Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m)
            {
#pragma unroll
                for (int part = 0; part < 4; ++part)
                {
                    primarySums[part][threadIdx.x] = sp[part];
                    residualSums[part][threadIdx.x] = sq[part];
                }
            }
            primaryScale[threadIdx.x] = row < static_cast<unsigned>(live) ? a.primaryScales[index] : 0.f;
            residualScale[threadIdx.x] = row < static_cast<unsigned>(live) ? a.residualScales[index] : 0.f;
        }
        if (threadIdx.x < Cols)
        {
            const unsigned column = columnBase + threadIdx.x;
            int w[8]{};
            NativeBlock<C> meta;
            if (column < static_cast<unsigned>(a.weights.n))
            {
                const auto block = static_cast<std::uint64_t>(group) * a.weights.n + column;
                const auto *payload = a.weights.payload + block * Traits::payload_bytes;
                decoder.decode_groups<C>(payload, w);
                meta = NativeBlock<C>(a.weights, group, column, payload);
            }
#pragma unroll
            for (int word = 0; word < Words; ++word)
            {
                weights[word][threadIdx.x] = w[word];
            }
            scales[threadIdx.x] = meta.scale;
            secondary[threadIdx.x] = meta.secondary;
            emins[threadIdx.x] = meta.emin;
            signs[threadIdx.x] = meta.qh;
        }
        __syncthreads();
        int dot0[2][4][2]{}, dot1[2][4][2]{};
#pragma clang loop unroll_count(2)
        for (int word = 0; word < Words; ++word)
        {
            const int half = Traits::is_dual_scale ? word / 4 : 0;
            int p[4], q[4], w[2];
#pragma unroll
            for (int row = 0; row < 4; ++row)
            {
                p[row] = primary[word][localRow + row];
                q[row] = residual[word][localRow + row];
            }
#pragma unroll
            for (int column = 0; column < 2; ++column)
                w[column] = weights[word][localColumn + column];
#pragma unroll
            for (int row = 0; row < 4; ++row)
            {
#pragma unroll
                for (int column = 0; column < 2; ++column)
                {
                    dot0[half][row][column] =
                        ::llaminar2::rocm_integer_contract::signedDot4(p[row], w[column], dot0[half][row][column]);
                    dot1[half][row][column] =
                        ::llaminar2::rocm_integer_contract::signedDot4(q[row], w[column], dot1[half][row][column]);
                }
            }
        }
#pragma unroll
        for (int row = 0; row < 4; ++row)
        {
            int sp[4]{}, sq[4]{};
            if constexpr (Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m)
            {
#pragma unroll
                for (int part = 0; part < 4; ++part)
                {
                    sp[part] = primarySums[part][localRow + row];
                    sq[part] = residualSums[part][localRow + row];
                }
            }
#pragma unroll
            for (int column = 0; column < 2; ++column)
            {
                const int c = localColumn + column;
                NativeBlock<C> meta;
                meta.scale = scales[c];
                meta.secondary = secondary[c];
                meta.emin = emins[c];
                meta.qh = signs[c];
                sum0[row][column] = device_fp32_contract::add(
                    sum0[row][column],
                    nativeContribution<C>(decoder, meta, dot0[0][row][column], dot0[1][row][column],
                                          primaryScale[localRow + row], sp));
                sum1[row][column] = device_fp32_contract::add(
                    sum1[row][column],
                    nativeContribution<C>(decoder, meta, dot1[0][row][column], dot1[1][row][column],
                                          residualScale[localRow + row], sq));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int row = 0; row < 4; ++row)
    {
#pragma unroll
        for (int column = 0; column < 2; ++column)
        {
            const auto r = rowBase + localRow + row;
            const unsigned c = columnBase + localColumn + column;
            if (r < static_cast<unsigned>(live) && c < static_cast<unsigned>(a.weights.n))
                a.output[r * a.weights.n + c] =
                    device_fp32_contract::add(sum0[row][column], sum1[row][column]);
        }
    }
}

}
