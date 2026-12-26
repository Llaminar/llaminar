/** @file CUDADeepSeekV4PostAttentionFlow.cuh
 * @brief The post-attention kernel of one decode row as a dataflow, without a barrier of the whole grid.
 *
 *   residual      32 blocks update the streams with the attention output, mix, collapse and normalize (CUDADeepSeekV4FlowResidual.cuh)
 *   router        blocks that already hold their router rows score the experts; every score travels as one packet
 *   ranker        one block picks the experts and sends their numbers, weights and addresses as packets, nothing else
 *   clerk         one block checks and records the choice beside the expert math
 *   half tiles    Gate or Up of 32 columns of one routed expert per block: 384 equal pieces on three blocks per SM. The Gate half hands
 *                 its 32 sums to the block with the Up half
 *   stripes       256 blocks own 16 output columns each. Their shared-expert weights are in shared memory from the start, their routed
 *                 Down weights travel while other blocks still compute Gate and Up
 *
 * Arithmetic, chains and folds are those of packedDecodePostAttentionKernel(), so all results keep their bits.
 *
 * Requires what the host admits (admitsPostAttentionFlow): SM90, the prepared FP8 shared expert, MXFP4 matrices for every routed expert,
 * 256 experts with six routes and room for PostAttentionSchedule::kGrid resident blocks. Included after the post-attention primitives.
 */
#pragma once
#include "CUDADeepSeekV4FlowSignals.cuh"
#include "CUDADeepSeekV4FlowColumns.cuh"
#include "CUDADeepSeekV4FlowResidual.cuh"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace post_attention_flow
    {
        using Schedule = decode_flow::PostAttentionSchedule;
        using Bank = decode_flow::PostAttentionBank;
        enum Event : unsigned { Opened, Hidden, Coefficients, Packed, Ranked, SharedGates, SharedRow, Gates, EventCount };
        static_assert(EventCount <= flow::Signals::kEvents);
        constexpr unsigned kExperts = Schedule::kExperts, kRoutes = Schedule::kRoutes, kTiles = Schedule::kTiles, kStripes = Schedule::kStripes;
        constexpr unsigned kPackers = Schedule::kPackers, kRowsPerRouter = Schedule::kRowsPerRouter, kRouters = Schedule::kRouters;
        constexpr unsigned kEarlyRoutes = 2; ///< Down matrices that are loaded while the half tile is computed. More would delay its own weights.

        constexpr auto kMX = ::llaminar2::kNativeQuantisedMXFP4Codebook;
        /** @brief Fields of one routed matrix that the math needs. */
        struct Plane
        {
            const int4 *payload;
            const std::uint8_t *exponent;
        };
        /**
         * The products read eight rows of weights at once. Rows whose distance is a multiple of 128 bytes lie in the same banks of shared
         * memory, and eight lanes would wait for each other on every load. Sixteen more bytes per row put neighbouring rows in different banks.
         */
        constexpr unsigned kRowSkew = 16u;
        // ------------------------------------------------------------------------------------------ choice of the experts
        /** @brief Scratch of the ranker. */
        struct Team : pa::decode256::Team
        {
            unsigned next[6], slot[6], nextSlot[6]; ///< slot[r]: place of the expert of rank r in the order it was found.
            float weight[6];
        };
        /** @return This lane's expert bias. It depends on the input token only, so it may be read before the scores exist. */
        __device__ __forceinline__ float expertBias(const pa::ScoredPostAttentionRoutes &a)
        {
            const auto &p = a.selection;
            const int token = p.imageBias ? p.tokens[0] : -1;
            return (p.imageBias && token >= p.imageBase && token < p.imageBase + p.imageCount ? p.imageBias : p.bias)[threadIdx.x];
        }
        /**
         * @brief decode256::selectTeam() for scores that arrive as packets, with the experts known before their ranks and weights.
         * @param found Runs when s.pick holds the six experts in the order they were found. Their weights can be loaded from then on; ranks and
         *              probabilities take another three microseconds and are needed much later. s.slot leads from a rank to that order.
         */
        template <class Found>
        __device__ __forceinline__ void selectTeam(const pa::ScoredPostAttentionRoutes &a, Team &s, float bias, float x, const Found &found)
        {
            const unsigned t = threadIdx.x;
            const float score = sqrtf(x > 20.f ? x : log1pf(expf(x)));
            // The scores arrive one by one, and lanes that leave a polling loop separately keep running in separate groups.
            // Bring every warp back together first: the reductions below otherwise take four times as long.
            __syncthreads();
            float v = score + bias;
            bool ranked = true;
#pragma unroll 1
            for (;;)
            {
                pa::decode256::choose(s, pa::decode256::ordered(v));
                if (!ranked) break;
                bool keep = false;
#pragma unroll
                for (int i = 0; i < 6; ++i)
                    keep |= s.pick[i] == t;
                v = keep ? logf(score) : -1.e30f;
                // Six scores survive. Rank them among themselves; a second tournament of all is needed only when one of them has
                // underflowed below the finite mask, because a masked expert can win then.
                s.value[t] = v;
                if (!__syncthreads_or(int(keep && !(v > -1.e30f)))) break;
                ranked = false;
            }
            found();
            if (ranked)
            {
                if (t < 6u)
                {
                    const unsigned id = s.pick[t], key = pa::decode256::ordered(s.value[id]);
                    unsigned rank = 0;
#pragma unroll
                    for (int k = 0; k < 6; ++k)
                    {
                        const unsigned other = s.pick[k], theirs = pa::decode256::ordered(s.value[other]);
                        rank += unsigned(theirs > key || (theirs == key && other < id));
                    }
                    s.next[rank] = id;
                    s.nextSlot[rank] = t;
                }
                __syncthreads();
                if (t < 6u)
                {
                    s.pick[t] = s.next[t];
                    s.slot[t] = s.nextSlot[t];
                }
                __syncthreads();
            }
            else if (t < 6u) s.slot[t] = t;
            if (s.pick[0] == t) s.top = v;
            __syncthreads();
            const float value = expf(v - s.top);
            s.value[t] = value;
            __syncthreads();
            if (t < 32)
            {
                const float lo = (s.value[t] + s.value[t + 128]) + (s.value[t + 64] + s.value[t + 192]);
                const float hi = (s.value[t + 32] + s.value[t + 160]) + (s.value[t + 96] + s.value[t + 224]);
                float sum = lo + hi;
#pragma unroll
                for (int d = 16; d; d >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, d);
                if (!t) s.total = sum;
            }
            __syncthreads();
            a.logits[t] = s.value[t] = s.total > 0 ? value / s.total : 0.f;
            __syncthreads();
            if (t < 6)
            {
                float denom = 0.f;
#pragma unroll
                for (int k = 0; k < 6; ++k)
                    denom += s.value[s.pick[k]];
                const unsigned id = s.pick[t];
                const float own = s.value[id];
                a.ids[t] = float(id);
                a.weights[t] = s.weight[t] = __fmul_rn(denom > 0 ? own / denom : own, a.routeScale);
            }
        }

        /** @brief Addresses of one routed matrix; null when this program cannot use it. */
        struct Pointers { unsigned long long payload, exponent; };
        struct Slab
        {
            struct Expert
            {
                unsigned input[128][8]; ///< Activation packets in the order of the MXFP4 selectors.
                float scale[128];
                float part[2][16][32];
            };
            /** @brief This stripe's sixteen columns of one routed Down matrix. */
            struct Route
            {
                int4 payload[32][16];
                unsigned char exponent[32][16];
            };
            static_assert(sizeof(Expert) <= sizeof(Route));
            struct Down
            {
                unsigned input[kRoutes][32][8];
                float scale[kRoutes][32];
                float part[kRoutes][16][16], routes[kRoutes][16];
            };
            union {
                residual::Scratch residual;
                struct
                {
                    union {
                        struct
                        {
                            unsigned char gateUp[8][4096 + kRowSkew];
                            unsigned char gap[(kRoutes - 1u) * sizeof(Route) - 8u * (4096u + kRowSkew)];
                            Expert expert; ///< In the last route slot: the others are filled while the half tile is computed.
                        } early;
                        Route ring[kRoutes]; ///< 51 KB. Follows the shared Gate and Up weights.
                        struct { unsigned char router[kRowsPerRouter][8192]; float chains[256]; };
                        Team team;
                        pa::ScoredPostAttentionScratch<1024, 16, kThreads> routing;
                        rank_experts::plan_body::DescriptorTile selected;
                        float fold[8][256];
                    };
                    union {
                        struct { shared_fp8::diagonal::Partials panel; unsigned char sharedDown[16][1024 + kRowSkew]; };
                        Down down; ///< Follows once the shared expert is finished.
                    };
                };
            };
            float sharedOut[16], row[32];
            unsigned ticket[2]; ///< Block number and launch tag: parked here while the expert math needs every register.
            unsigned long long bank;
            unsigned order[2 * kRoutes]; ///< Per rank: place of its expert in the order they were found, and its weight (bits).
            Pointers own, routed[kRoutes]; ///< Matrix of the half tile; Down of all chosen experts in the order they were found.
        };
        static_assert(sizeof(DeviceNativeQuantisedMatrixDesc) <= 80 && sizeof(DeviceNativeQuantisedMatrixDesc) % 8 == 0);
        static_assert(sizeof(Slab) <= decode_flow::kSharedBytes);
        static_assert(offsetof(Slab, early.expert) - offsetof(Slab, ring) == (kRoutes - 1u) * sizeof(Slab::Route));
        // ------------------------------------------------------------------------------------------ router
        __device__ __forceinline__ void holdRouterRows(const __nv_bfloat16 *gate, unsigned first, Slab &s)
        {
            // 24 KB in three steps, so that the queue stays short for the residual block.
#pragma unroll
            for (unsigned r = 0; r < kRowsPerRouter; ++r)
            {
                if (first + r < kExperts)
#pragma unroll
                    for (unsigned k = 0; k < 2; ++k)
                        held_columns::copy16(s.router[r] + (threadIdx.x + 256u * k) * 16u, reinterpret_cast<const char *>(gate) + std::size_t(first + r) * 8192u + (threadIdx.x + 256u * k) * 16u);
                held_columns::closeGroup();
                if (r + 1u < kRowsPerRouter) held_columns::awaitAllBut<0>();
            }
        }
        /** @brief Eight 32-lane folds, then the zero-extended warp fold: the router's own reduction tree. */
        __device__ __forceinline__ void scoreRows(const HCReadArgs &h, const float (&gain)[16], unsigned first, Bank &memory, unsigned tag, Slab &s)
        {
            const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
            float x[16];
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) x[j] = memory.residual.collapsed[t + 256u * j];
            const float inverse = residual::inverseRMS(h, memory.residual.square[t], s.chains);
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) x[j] = x[j] * inverse * gain[j];
            held_columns::awaitAllBut<0>();
            __syncthreads();
            const auto fold = [](float sum) {
#pragma unroll
                for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
                return sum;
            };
#pragma unroll
            for (unsigned r = 0; r < kRowsPerRouter; ++r)
            {
                const auto *w = reinterpret_cast<const __nv_bfloat16 *>(s.router[r]) + t;
                float sum = 0.f;
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) sum += x[j] * __bfloat162float(w[256u * j]);
                sum = fold(sum);
                if (!lane) s.row[r * 8u + warp] = sum;
            }
            __syncthreads();
            if (warp < kRowsPerRouter && first + warp < kExperts)
            {
                const float logit = fold(lane < 8u ? s.row[warp * 8u + lane] : 0.f);
                if (!lane) flow::send(memory.logit + first + warp, tag, logit);
            }
            __syncthreads();
        }
        /** @brief quantizeDecodeRow() for the normalized row, on kPackers blocks. */
        __device__ __forceinline__ void packHidden(const PackedDecodePostArguments &a, Bank &memory, const float (&gain)[4], unsigned packer, Slab &s)
        {
            const unsigned lane = threadIdx.x & 31u, group = packer * 8u + (threadIdx.x >> 5);
            const float *const collapsed = memory.residual.collapsed;
            float value[4], x[4], peak = 1e-4f;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) value[i] = collapsed[group * 128u + lane + i * 32u];
            const float inverse = residual::inverseRMS(a.read, memory.residual.square[threadIdx.x], s.chains);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) value[i] = value[i] * inverse * gain[i];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                s.fold[i][threadIdx.x] = value[i];
                x[i] = __bfloat162float(__float2bfloat16_rn(value[i]));
                peak = fmaxf(peak, fabsf(x[i]));
            }
#pragma unroll 1 // One copy of a long function.
            for (unsigned i = 0; i < 4; ++i)
                ::llaminar2::cuda::moe::publishExpertK32(s.fold[i][threadIdx.x], a.experts.hiddenCodes + group * 128u + i * 32u, a.experts.hiddenScales + group * 4u + i, lane);
            if (__any_sync(0xffffffffu, !isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) || !isfinite(x[3]))) __trap();
            for (unsigned step = 16; step != 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
            const auto bits = __float_as_uint(__fdiv_rn(peak, 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            if (!lane) memory.hiddenFactors[group] = scale;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                memory.hiddenCodes[group * 128u + lane + i * 32u] = __nv_cvt_float_to_fp8(fminf(448.f, fmaxf(-448.f, __fdiv_rn(x[i], scale))), __NV_SATFINITE, __NV_E4M3);
        }
        /** @brief quantizeDecodeRow() for the shared SwiGLU row, in one block: eight groups of 128, one per warp. */
        __device__ __forceinline__ void packSharedRow(const shared_fp8::DecodeWave &w, const shared_fp8::SharedDownInput &live)
        {
            const unsigned lane = threadIdx.x & 31u, group = threadIdx.x >> 5;
            float gate[4], up[4], x[4], peak = 1e-4f;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                gate[i] = w.gate[group * 128u + lane + i * 32u];
                up[i] = w.up[group * 128u + lane + i * 32u];
            }
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                const float g = w.limit > 0.f ? fminf(gate[i], w.limit) : gate[i];
                const float u = w.limit > 0.f ? fminf(w.limit, fmaxf(-w.limit, up[i])) : up[i];
                const float value = (g / (1.f + expf(-g))) * u;
                x[i] = __bfloat162float(__float2bfloat16_rn(value));
                peak = fmaxf(peak, fabsf(x[i]));
            }
            if (__any_sync(0xffffffffu, !isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) || !isfinite(x[3]))) __trap();
            for (unsigned step = 16; step != 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
            const auto bits = __float_as_uint(__fdiv_rn(peak, 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            __syncthreads(); // Every FP32 reader is done before a writer borrows the Gate bytes.
            if (!lane) live.scales[group] = scale;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                live.codes[group * 128u + lane + i * 32u] = __nv_cvt_float_to_fp8(fminf(448.f, fmaxf(-448.f, __fdiv_rn(x[i], scale))), __NV_SATFINITE, __NV_E4M3);
        }
        /** @brief Issue one load now. Plain loads whose results are only needed behind a condition would wait for it, one trip each. */
        __device__ __forceinline__ unsigned long long issue8(const void *p)
        {
            unsigned long long v;
            asm volatile("ld.global.u64 %0,[%1];" : "=l"(v) : "l"(p));
            return v;
        }
        __device__ __forceinline__ unsigned issue4(const void *p)
        {
            unsigned v;
            asm volatile("ld.global.u32 %0,[%1];" : "=r"(v) : "l"(p));
            return v;
        }
        /**
         * @brief Address of the placement bank of this request, after two trips to memory. acquire() checks everything about it, one read after the
         * other, and that takes as long as the whole update of the residual streams. The ranker works with this address, and compares it
         * with the checked one as soon as the choice is out.
         */
        __device__ __forceinline__ unsigned long long bankAddress(const void *table)
        {
            const auto *const runtime = static_cast<const ::DeviceMoELayerRuntimeView *>(table);
            const unsigned long long ticket = issue8(&runtime->overlay_epoch_ticket), overlay = issue8(&runtime->overlay_placement_banks);
            const unsigned transient = issue4(&runtime->current_batch_llep_transient_bank_active), active = issue4(&runtime->active_bank);
            const auto *const banks = transient || !overlay ? runtime->banks : reinterpret_cast<const ::DeviceMoEPlacementBankView *>(overlay);
            unsigned index = active;
            if (ticket && !transient) index = unsigned(issue8(&reinterpret_cast<const ::llaminar2::DeviceMoEOverlayEpochTicket *>(ticket)->selector));
            return reinterpret_cast<unsigned long long>(banks + (index & 1u));
        }
        /** @brief Experts of a target layer: the placement bank of the request. */
        struct PlacedExperts
        {
            static constexpr bool kPlaced = true;
            __device__ __forceinline__ static unsigned long long table(const PackedDecodePostArguments &a) { return bankAddress(reinterpret_cast<const void *>(a.experts.routes.runtime)); }
        };
        /** @brief Experts of a draft layer: a fixed table. The matrices are cut like those of a target layer. */
        struct StaticExpertTable
        {
            static constexpr bool kPlaced = false;
            __device__ __forceinline__ static unsigned long long table(const PackedDecodePostArguments &a) { return reinterpret_cast<unsigned long long>(a.staticExperts); }
        };
        constexpr unsigned kMiddlePitch = 1024; ///< Middle columns of one participant, the distance of neighbouring K blocks in Gate and Up.
        /** @brief Addresses of Gate, Up and Down of one expert, checked for this program. */
        struct ExpertPointers { Pointers matrix[3]; };
        /**
         * @brief Look one expert up. Every thread of the choosing block does this for its own expert before the scores exist, and the winners
         * send the addresses with the choice. The blocks that load the weights would otherwise make one more dependent trip to the descriptors.
         */
        __device__ __forceinline__ ExpertPointers lookUp(unsigned long long bank, unsigned expert)
        {
            using Matrix = DeviceNativeQuantisedMatrixDesc;
            constexpr unsigned book = offsetof(Matrix, codebook_id), layout = offsetof(Matrix, metadata_layout), shape = offsetof(Matrix, n);
            static_assert(sizeof(Matrix) % 8 == 0 && shape % 8 == 0 && offsetof(Matrix, k) == shape + 4);
            const auto *const row = reinterpret_cast<const unsigned char *>(bank + std::size_t(expert) * sizeof(::DeviceMoEExpertDescriptorView));
            unsigned long long word[3][5];
#pragma unroll
            for (unsigned m = 0; m < 3; ++m)
            {
                const unsigned char *const d = row + m * sizeof(Matrix);
                word[m][0] = issue8(d + offsetof(Matrix, payload));
                word[m][1] = issue8(d + offsetof(Matrix, scales));
                word[m][2] = issue8(d + shape);
                word[m][3] = issue8(d + book / 8u * 8u);
                word[m][4] = issue8(d + layout / 8u * 8u);
            }
            ExpertPointers p;
#pragma unroll
            for (unsigned m = 0; m < 3; ++m)
            {
                const auto *const w = word[m];
                const unsigned long long size = m == 2u ? 4096ull | (unsigned long long)(kMiddlePitch) << 32 : kMiddlePitch | 4096ull << 32; // n, k
                // Admission has seen every expert of the layer. A matrix that this program cannot use stops the block that would load it.
                const bool usable = (unsigned(w[3] >> (book % 8u * 8u)) & 255u) == kMX && !(unsigned(w[4] >> (layout % 8u * 8u)) & 255u) && w[2] == size && !((w[0] | w[1]) & 15u);
                p.matrix[m] = {usable ? w[0] : 0ull, usable ? w[1] : 0ull};
            }
            return p;
        }
        __device__ __forceinline__ void sendExpert(Bank &memory, unsigned place, unsigned tag, const ExpertPointers &p)
        {
#pragma unroll
            for (unsigned m = 0; m < 3; ++m)
            {
                flow::sendWord(memory.where[place][m] + 0, tag, unsigned(p.matrix[m].payload));
                flow::sendWord(memory.where[place][m] + 1, tag, unsigned(p.matrix[m].payload >> 32));
                flow::sendWord(memory.where[place][m] + 2, tag, unsigned(p.matrix[m].exponent));
                flow::sendWord(memory.where[place][m] + 3, tag, unsigned(p.matrix[m].exponent >> 32));
            }
        }
        /** @brief Receive the addresses of matrix @p m of places first..first+count-1. */
        __device__ __forceinline__ void learnWhere(const Bank &memory, unsigned first, unsigned count, unsigned m, unsigned tag, Pointers *to)
        {
            const unsigned t = threadIdx.x;
            if (t < 4u * count) reinterpret_cast<unsigned *>(to)[t] = flow::collectWord(memory.where[first + (t >> 2)][m] + (t & 3u), tag);
            __syncthreads();
        }
        /** @brief Two messages: which experts, as soon as that is known, and later for every rank the place among them and the weight. */
        __device__ __forceinline__ void sendRank(Bank &memory, unsigned tag, unsigned k, unsigned slot, float weight)
        {
            flow::sendWord(memory.order + 2u * k, tag, slot);
            flow::send(memory.order + 2u * k + 1u, tag, weight);
        }
        /** @brief Rank the experts by their scores and send the choice. Every other policy uses rankGeneral(). */
        template <class Experts = PlacedExperts>
        __device__ __forceinline__ void rank(const PackedDecodePostArguments &a, Bank &memory, unsigned tag, Slab &s)
        {
            const auto &r = a.routes;
            const float bias = expertBias(r);
            if (!threadIdx.x) s.bank = Experts::table(a);
            __syncthreads();
            const ExpertPointers mine = lookUp(s.bank, threadIdx.x & (kExperts - 1u));
            float x[1];
            flow::collect(x, tag, [&](unsigned) { return memory.logit + threadIdx.x; });
            selectTeam(r, s.team, bias, x[0], [&] {
#pragma unroll 1
                for (unsigned k = 0; k < kRoutes; ++k)
                    if (s.team.pick[k] == threadIdx.x) sendExpert(memory, k, tag, mine);
            });
            if (threadIdx.x < kRoutes) sendRank(memory, tag, threadIdx.x, s.team.slot[threadIdx.x], s.team.weight[threadIdx.x]);
        }
        /** @brief The same with the general row program, for hash-routed layers. */
        __device__ __forceinline__ void rankGeneral(const PackedDecodePostArguments &a, Bank &memory, unsigned tag, Slab &s)
        {
            const auto &r = a.routes;
            if (!threadIdx.x) s.bank = bankAddress(reinterpret_cast<const void *>(a.experts.routes.runtime));
            float x[1];
            flow::collect(x, tag, [&](unsigned) { return memory.logit + threadIdx.x; });
            r.logits[threadIdx.x] = x[0];
            __syncthreads();
            pa::routing::transformScoredRouterRow<pa::routing::ScoredRouterRanking::WarpTournament>(r.logits, 0, r.selection, s.routing.scored);
            __syncthreads();
            pa::routing::publishOriginalRouterTopKRow(r.logits, r.selection.experts, r.selection.topK, true, s.routing.selected, [&](int k, int expert, float probability) {
                r.ids[k] = static_cast<float>(expert);
                const float weight = r.routeScale == 1.f ? probability : __fmul_rn(probability, r.routeScale);
                r.weights[k] = weight;
                sendExpert(memory, unsigned(k), tag, lookUp(s.bank, unsigned(expert)));
                sendRank(memory, tag, unsigned(k), unsigned(k), weight);
            });
        }

        // ------------------------------------------------------------------------------------------ shared expert
        /** @brief This thread's share of one row for projectHeld(): codes and factors of its weight sweeps. */
        template <unsigned K>
        struct HeldInput
        {
            static constexpr unsigned kPasses = K == 4096u ? 2u : 1u;
            uint2 codes[kPasses];
            float factor[kPasses];
        };
        /** @brief Request a row for projectHeld(). For several rows: request the next one before this one is multiplied. */
        template <unsigned K>
        __device__ __forceinline__ HeldInput<K> requestHeld(const unsigned char *codes, const float *scales, const unsigned char *exponents)
        {
            const unsigned lane = threadIdx.x % 128u, group = threadIdx.x / 128u;
            HeldInput<K> x;
#pragma unroll
            for (unsigned pass = 0; pass < HeldInput<K>::kPasses; ++pass)
            {
                const unsigned p = K == 4096u ? (group + pass * 2u) * 8u : 0u;
                x.codes[pass] = *reinterpret_cast<const uint2 *>(codes + p * 128u + lane * 8u);
                x.factor[pass] = lane < 8u ? scales[p + lane] * __uint_as_float(unsigned(exponents[p + lane]) << 23u) : 0.f;
            }
            return x;
        }
        /**
         * @brief shared_fp8::diagonal::project() for weights that this block already holds, one weight sweep at a time.
         * The original keeps both sweeps in registers to overlap their global reads. Held weights need no overlap, and half the
         * registers let three blocks share an SM. K = 4096: eight columns of both warpgroups; K = 1024: eight columns per warpgroup.
         */
        template <unsigned K>
        __device__ __forceinline__ void projectHeld(shared_fp8::diagonal::Partials &s, const HeldInput<K> &input, const unsigned char (*weights)[K + kRowSkew], float *out)
        {
            using namespace cute;
            using E = float_e4m3_t;
            using Op = SM90::GMMA::MMA_64x8x32_F32E4M3E4M3_RS_TN<>;
            using Layout = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW128_Atom<E>{}, Shape<_8, _128>{}));
            static_assert(K == 4096 || K == 1024);
            constexpr unsigned panels = K / 128u, passes = K == 4096u ? 2u : 1u;
            const unsigned lane = threadIdx.x % 128u, group = threadIdx.x / 128u, rowBase = K == 1024u ? group * 8u : 0u;
            auto thr = make_tiled_mma(Op{}).get_slice(lane);
            auto ac = thr.partition_A(make_identity_tensor(Shape<_64, _32>{}));
            auto cc = thr.partition_C(make_identity_tensor(Shape<_64, _8>{}));
            const auto *const rows = weights + rowBase;
#pragma unroll
            for (unsigned pass = 0; pass < passes; ++pass)
            {
                const unsigned slot = group + pass * 2u, p = K == 4096u ? slot * 8u : 0u;
                auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[slot].bytes)), Layout{});
                const unsigned col = lane / 16u, off = (lane % 16u) * 8u;
                *reinterpret_cast<uint2 *>(&b(col, off)) = input.codes[pass];
                if (lane < 8u) s.factor[rowBase + p + lane] = input.factor[pass];
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync %0,128;" :: "r"(group + 1u) : "memory");
#pragma unroll 1
            for (unsigned pass = 0; pass < passes; ++pass)
            {
                const unsigned slot = group + pass * 2u, p = K == 4096u ? slot * 8u : 0u;
                unsigned word[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    auto [row, inner] = ac(i * 4);
                    const auto *line = rows[int(row) % 8] + (p + unsigned(int(row)) / 8u) * 128u + int(inner);
#pragma unroll
                    for (int j = 0; j < 4; ++j) word[j][i] = *reinterpret_cast<const unsigned *>(line + j * 32);
                }
                auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[slot].bytes)), Layout{});
                auto fb = thr.make_fragment_B(thr.partition_B(b));
                float part[4] = {};
#pragma unroll
                for (auto &v : part) warpgroup_fence_operand(v);
                warpgroup_arrive();
#pragma unroll
                for (int j = 0; j < 4; ++j) Op::fma(word[j][0], word[j][1], word[j][2], word[j][3], fb(0, 0, j), part[0], part[1], part[2], part[3]);
                warpgroup_commit_batch();
                warpgroup_wait<0>();
#pragma unroll
                for (auto &v : part) warpgroup_fence_operand(v);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    auto [row, c] = cc(i);
                    if (int(row) / 8 == int(c)) s.raw[rowBase + p + int(c)][int(row) % 8] = part[i];
                }
            }
            if constexpr (K == 1024) asm volatile("bar.sync %0,128;" :: "r"(group + 1u) : "memory");
            else __syncthreads();
            if ((K == 1024 ? lane : threadIdx.x) < 8u)
            {
                float sum = 0;
#pragma unroll
                for (unsigned p = 0; p < panels; ++p) sum = __fmaf_rn(s.raw[rowBase + p][lane], s.factor[rowBase + p], sum);
                out[rowBase + lane] = __bfloat162float(__float2bfloat16_rn(sum));
            }
            __syncthreads();
        }

        // ------------------------------------------------------------------------------------------ routed experts
        __device__ __forceinline__ Plane plane(const Pointers &p)
        {
            const auto payload = p.payload, exponent = p.exponent;
            if (!payload) __trap();
            return {reinterpret_cast<const int4 *>(payload), reinterpret_cast<const std::uint8_t *>(exponent)};
        }
        /** @brief Exact contribution of one K32 packet. @p input holds the activations in selector order. */
        __device__ __forceinline__ float contribution(const unsigned (&input)[8], float scale, int4 packed, unsigned exponent)
        {
            constexpr unsigned lo = 0x03020100u, hi = 0x0c080604u;
            const unsigned data[4] = {unsigned(packed.x), unsigned(packed.y), unsigned(packed.z), unsigned(packed.w)};
            const int4 a = *reinterpret_cast<const int4 *>(input), b = *reinterpret_cast<const int4 *>(input + 4);
            const int in[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            int positive = 0, negative = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const unsigned index = data[j / 2] >> ((j & 1) * 16);
                unsigned pos, neg;
                asm("prmt.b32 %0,%1,%2,%3;" : "=r"(pos) : "r"(lo), "r"(hi), "r"(index));
                asm("prmt.b32 %0,%1,%2,%3;" : "=r"(neg) : "r"(lo), "r"(hi), "r"(index ^ 0x8888u));
                positive = __dp4a(in[j], int(pos), positive);
                negative = __dp4a(in[j], int(neg), negative);
            }
            return ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kMX>(
                positive - negative, 0, scale, ::llaminar2::mxfp4::powerOfTwoBF16Word(static_cast<std::uint8_t>(exponent)), 0, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        }
        /** @brief Bring sixteen activation bytes of a packet half into selector order. Neighbouring threads hold the two halves. */
        __device__ __forceinline__ void stagePacket(const int4 &half, unsigned odd, unsigned (&input)[8])
        {
            const int own[4] = {half.x, half.y, half.z, half.w};
            int other[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) other[j] = __shfl_xor_sync(0xffffffffu, own[j], 1);
            if (!odd)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    input[2 * j] = __byte_perm(own[j], other[j], 0x5140);
                    input[2 * j + 1] = __byte_perm(own[j], other[j], 0x7362);
                }
        }
        __device__ __forceinline__ int4 load16(const int4 *p)
        {
            int4 v;
            asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
            return v;
        }
        __device__ __forceinline__ unsigned load1(const std::uint8_t *p)
        {
            unsigned v;
            asm volatile("ld.global.u8 %0,[%1];" : "=r"(v) : "l"(p));
            return v;
        }
        /** @brief Hidden row for the half tile of this block: requested together with the row of the shared expert, stored when there is time. */
        struct HiddenPart { int4 half; float scale; };
        __device__ __forceinline__ HiddenPart requestHidden(const PackedDecodePostArguments &a)
        {
            const unsigned t = threadIdx.x;
            return {load16(reinterpret_cast<const int4 *>(a.experts.hiddenCodes) + t), a.experts.hiddenScales[t & 127u]};
        }
        __device__ __forceinline__ void stageHidden(const HiddenPart &h, Slab::Expert &s)
        {
            const unsigned t = threadIdx.x;
            stagePacket(h.half, t & 1u, s.input[t >> 1]);
            if (t < 128u) s.scale[t] = h.scale;
            __syncthreads();
        }
        /** @brief Gate or Up of 32 columns: sixteen ordered partials of eight packets, folded in this block. Lane i of warp 0 gets column i. */
        /** @param beside Runs before batch 0..3 of the weights is requested. */
        template <class Beside>
        __device__ __forceinline__ float halfTile(const Plane &w, unsigned first, Slab::Expert &s, const Beside &beside)
        {
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#pragma unroll 1
            for (unsigned base = 0; base < 16; base += 8)
            {
                const unsigned k = (warp + base) * 8u;
                float sum = 0.f;
#pragma unroll 1
                for (unsigned from = 0; from < 8; from += 4)
                {
                    beside((base + from) / 4u);
                    int4 packed[4];
                    unsigned exponents = 0;
                    {
                        const unsigned at = (k + from) * kMiddlePitch + first + lane;
                        unsigned exponent[4];
#pragma unroll
                        for (unsigned j = 0; j < 4; ++j)
                        {
                            packed[j] = load16(w.payload + at + j * kMiddlePitch);
                            exponent[j] = load1(w.exponent + at + j * kMiddlePitch);
                        }
                        exponents = exponent[0] | exponent[1] << 8 | exponent[2] << 16 | exponent[3] << 24; // one register while the packets are used
                    }
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        sum = __fadd_rn(sum, contribution(s.input[k + from + j], s.scale[k + from + j], packed[j], exponents >> (8u * j) & 255u));
                }
                s.part[0][warp + base][lane] = sum;
            }
            __syncthreads();
            float value = 0.f;
            if (!warp)
#pragma unroll
                for (int part = 0; part < 16; ++part) value = ::moe_accumulate_rn(value, s.part[0][part][lane]);
            return value;
        }

        // ------------------------------------------------------------------------------------------ stripes
        /** @brief Copy this stripe's columns of one routed Down matrix into a slot, as one group. */
        __device__ __forceinline__ void holdDownFrom(const Pointers &matrix, unsigned stripe, Slab::Route &to)
        {
            const Plane w = plane(matrix);
#pragma unroll
            for (unsigned i = 0; i < 2; ++i)
            {
                const unsigned n = threadIdx.x + 256u * i, k = n >> 4, c = n & 15u;
                held_columns::copy16(&to.payload[k][c], w.payload + std::size_t(k) * 4096u + stripe * 16u + c);
            }
            if (threadIdx.x < 32u) held_columns::copy16(to.exponent[threadIdx.x], w.exponent + std::size_t(threadIdx.x) * 4096u + stripe * 16u);
            held_columns::closeGroup();
        }
        /** @brief Copy this stripe's columns of the routed Down matrix @p r into its slot, as one group. */
        __device__ __forceinline__ void holdDown(unsigned r, unsigned stripe, Slab &s) { holdDownFrom(s.routed[r], stripe, s.ring[r]); }
        static_assert(kEarlyRoutes <= 4); // one per batch of the half tile, which itself works in the last slot
        /** @brief This thread's share of the activations of all routes. */
        struct RoutedPart { int4 first, second; float scale; };
        __device__ __forceinline__ RoutedPart requestRouted(const PackedDecodePostArguments &a)
        {
            const unsigned t = threadIdx.x;
            const auto *codes = reinterpret_cast<const int4 *>(a.experts.routed.codes);
            return {load16(codes + t), load16(codes + (t < 128u ? t + 256u : t)), a.experts.routed.scales[t < 192u ? t : 0u]};
        }
        /** @tparam Activations Anything with the input and scale members of Slab::Down. */
        template <class Activations>
        __device__ __forceinline__ void storeRouted(const RoutedPart &own, Activations &s)
        {
            const unsigned t = threadIdx.x;
            stagePacket(own.first, t & 1u, reinterpret_cast<unsigned (*)[8]>(s.input)[t >> 1]);
            if (t < 128u) stagePacket(own.second, t & 1u, reinterpret_cast<unsigned (*)[8]>(s.input)[128u + (t >> 1)]);
            if (t < 192u) reinterpret_cast<float *>(s.scale)[t] = own.scale;
        }
        /** @brief Activations of all routes. The rows are complete when the last Up half has arrived. */
        __device__ __forceinline__ void stageRouted(const PackedDecodePostArguments &a, Slab::Down &s)
        {
            storeRouted(requestRouted(a), s);
            __syncthreads();
        }
        __device__ __forceinline__ float foldRoutes(Slab::Down &d, const unsigned (&order)[2 * kRoutes]);
        /** @brief Partials of one routed Down matrix. @param d Activations of its row. */
        template <class Activations>
        __device__ __forceinline__ void downPartial(const Activations &d, unsigned r, const Slab::Route &w, float (&to)[16][16])
        {
            const unsigned part = threadIdx.x >> 4, lane = threadIdx.x & 15u, k = 2u * part;
            const float first = __fadd_rn(0.f, contribution(d.input[r][k], d.scale[r][k], w.payload[k][lane], w.exponent[k][lane]));
            to[part][lane] = __fadd_rn(first, contribution(d.input[r][k + 1u], d.scale[r][k + 1u], w.payload[k + 1u][lane], w.exponent[k + 1u][lane]));
        }
        /** @brief Routed Down of sixteen columns, ordered folds and the weighted sum in router order. Threads 0..15 get their column. The experts lie in the order they were found. */
        __device__ __forceinline__ float routedDown(Slab &s)
        {
            held_columns::awaitAllBut<0>();
            __syncthreads();
#pragma unroll 1
            for (unsigned r = 0; r < kRoutes; ++r) downPartial(s.down, r, s.ring[r], s.down.part[r]);
            __syncthreads();
            return foldRoutes(s.down, s.order);
        }
        /** @param order Slab::order of the row. Every partial of the row is complete. */
        __device__ __forceinline__ float foldRoutes(Slab::Down &d, const unsigned (&order)[2 * kRoutes])
        {
            const unsigned part = threadIdx.x >> 4, lane = threadIdx.x & 15u;
            if (part < kRoutes)
            {
                float row = 0.f;
#pragma unroll
                for (int p = 0; p < 16; ++p) row = ::moe_accumulate_rn(row, d.part[order[2u * part]][p][lane]);
                d.routes[part][lane] = ::moe_weight_route_rn(__uint_as_float(order[2u * part + 1u]), row);
            }
            __syncthreads();
            float total = 0.f;
            if (!part)
#pragma unroll
                for (unsigned r = 0; r < kRoutes; ++r) total = device_fp32_contract::add(total, d.routes[r][lane]);
            return total;
        }

        // ------------------------------------------------------------------------------------------ the kernel
        /** @brief Read a parked value back. Opaque to the compiler, which would otherwise keep the original in a register. */
        __device__ __forceinline__ unsigned parked(const Slab &s, unsigned i)
        {
            unsigned v;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&s.ticket[i]))) : "memory");
            return v;
        }
        __device__ __forceinline__ void execute(const PackedDecodePostArguments &a, Bank &memory, Slab &s)
        {
            const unsigned G = gridDim.x, t = threadIdx.x, b = decode_flow::logicalBlock(blockIdx.x, Schedule::kGrid);
            const auto &h = a.read;
            const shared_fp8::DecodeWave wave{h.output, a.sharedFP8.gate.codes, a.sharedFP8.gate.scales, a.sharedFP8.down.codes, a.sharedFP8.down.scales,
                                              memory.hiddenCodes, memory.hiddenFactors,
                                              a.sharedFloating.gateScratch, a.sharedFloating.upScratch, a.sharedFloating.output, a.sharedFloating.operandLimit};
            if (G != Schedule::kGrid || h.hc != 4 || h.hidden != 4096 || h.head || !h.gain || a.mix.kind != native_projection::DecodeKind::F32 ||
                a.mix.reduction != 16384 || a.mix.columns != 24 || a.routes.selection.experts != int(kExperts) || a.routes.selection.topK != int(kRoutes) ||
                a.experts.routed.intermediate != 1024 || a.experts.width != 4096 || !a.sharedFloating.output || a.experts.shared.output ||
                (reinterpret_cast<std::uintptr_t>(a.routerGate) & 15u)) cuda_detail::invalidDeviceState();
            const unsigned tag = flow::launchTag(memory.signals);
            const flow::Phase phase{memory.signals, tag};
            if (!t)
            {
                s.ticket[0] = b;
                s.ticket[1] = tag;
            }
            phase.arrive(Opened);
            const unsigned stripe = b - Schedule::kFirstStripe;

            // ---- weights that this block needs whatever the router decides
            if (b >= Schedule::kFirstStripe)
            {
#pragma unroll
                for (unsigned part = 0; part < 4; ++part)
                {
#pragma unroll
                    for (unsigned k = 0; k < 2; ++k)
                    {
                        const unsigned row = 2u * part + k; // 8 KB per part
                        held_columns::copy16(s.early.gateUp[row] + t * 16u, wave.gateUpCodes + (std::size_t(stripe) * 8u + row) * 4096u + t * 16u);
                    }
                    held_columns::closeGroup();
                    held_columns::awaitAllBut<0>();
                }
#pragma unroll
                for (unsigned k = 0; k < 4; ++k)
                    held_columns::copy16(s.sharedDown[k * 4u + t / 64u] + t % 64u * 16u, wave.downCodes + (std::size_t(stripe) * 16u + k * 4u + t / 64u) * 1024u + t % 64u * 16u);
                held_columns::closeGroup();
            }
            else if (b >= Schedule::kFirstRouter && b < Schedule::kFirstRouter + kRouters)
                holdRouterRows(a.routerGate, (b - Schedule::kFirstRouter) * kRowsPerRouter, s);
            // ---- residual streams
            if (b >= Schedule::kFirstWorker && b < Schedule::kFirstWorker + residual::kWorkers)
            {
                const unsigned worker = b - Schedule::kFirstWorker;
                residual::update(a.output.hc, static_cast<const float *>(a.mix.floatingWeights), worker, s.residual, residual::Arriving{a.output.sum, a.output.hc.block});
                residual::mix(memory.residual, tag, worker, s.residual);
                residual::collapse(h, memory.residual, tag, worker, s.residual);
                phase.arrive(Hidden);
            }
            if (b >= Schedule::kFirstRouter && b < Schedule::kFirstRouter + kRouters)
            {
                float gain[16];
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) gain[j] = h.gain[t + 256u * j];
                phase.await(Hidden, residual::kWorkers);
                scoreRows(h, gain, (b - Schedule::kFirstRouter) * kRowsPerRouter, memory, tag, s);
            }
            if (b == Schedule::kRanker && !a.routes.selection.hashTable) rank(a, memory, tag, s);
            if (b >= Schedule::kFirstPacker && b < Schedule::kFirstPacker + kPackers)
            {
                float gain[4];
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) gain[i] = h.gain[((b - Schedule::kFirstPacker) * 8u + (t >> 5)) * 128u + (t & 31u) + i * 32u];
                phase.await(Hidden, residual::kWorkers);
                packHidden(a, memory, gain, b - Schedule::kFirstPacker, s);
                phase.arrive(Packed);
            }
            HiddenPart hidden = {};
            // ---- shared Gate/Up
            if (b >= Schedule::kFirstStripe)
            {
                phase.await(Packed, kPackers);
                hidden = requestHidden(a);
                held_columns::awaitAllBut<0>();
                __syncthreads();
                const unsigned col = stripe * 8u;
                projectHeld<4096>(s.panel, requestHeld<4096>(wave.activationCodes, wave.activationScales, wave.gateUpExponents + (col / 64u) * 32u), s.early.gateUp,
                                  (col & 64u ? wave.up : wave.gate) + (col / 128u) * 64u + col % 64u);
                phase.arrive(SharedGates);
            }
            // ---- routed Gate/Up
            if (b >= Schedule::kFirstHalf)
            {
                if (b < Schedule::kFirstStripe)
                {
                    phase.await(Packed, kPackers);
                    hidden = requestHidden(a);
                }
                stageHidden(hidden, s.early.expert);
                if (t >= 32u && b >= Schedule::kFirstStripe && t < 32u + 4u * kRoutes)
                    reinterpret_cast<unsigned *>(s.routed)[t - 32u] = flow::collectWord(memory.where[(t - 32u) >> 2][2] + (t & 3u), tag);
                learnWhere(memory, (b - Schedule::kFirstHalf) >> 6, 1u, (b - Schedule::kFirstHalf) & 1u, tag, &s.own);
                // The shared Gate and Up weights are used up. Their place takes the first routed Down columns, a few per batch: the products
                // of the half tile keep the ALUs busy longer than its own weights keep the memory busy.
                const float own = halfTile(plane(s.own), ((b - Schedule::kFirstHalf) >> 1 & 31u) * 32u, s.early.expert, [&](unsigned batch) {
                    const unsigned block = parked(s, 0);
                    if (batch < kEarlyRoutes && block >= Schedule::kFirstStripe) holdDown(batch, block - Schedule::kFirstStripe, s);
                });
                const unsigned half = parked(s, 0) - Schedule::kFirstHalf, tag = parked(s, 1), tile = half >> 1, which = half & 1u, route = tile >> 5, first = (tile & 31u) * 32u;
                if (t < 32u)
                {
                    if (!which) flow::send(memory.gate[tile] + t, tag, own);
                    else
                    {
                        float gate[1];
                        flow::collect(gate, tag, [&](unsigned) { return memory.gate[tile] + t; });
                        const std::size_t offset = std::size_t(route) * 1024u + first;
                        rank_experts::publishExpertDecodeSwiGLUK32(gate[0], own, a.experts.routed.codes + offset, a.experts.routed.scales + offset / 32u, int(t), a.experts.routed.operandLimit);
                    }
                }
                if (which) flow::Phase{memory.signals, tag}.arrive(Gates);
            }
            // ---- Down and the sum of the FFN
            if (parked(s, 0) >= Schedule::kFirstStripe)
            {
                const unsigned stripe = parked(s, 0) - Schedule::kFirstStripe;
                const flow::Phase phase{memory.signals, parked(s, 1)};
                __syncthreads();
#pragma unroll 1
                for (unsigned r = kEarlyRoutes; r < kRoutes; ++r) holdDown(r, stripe, s);
                if (t < 2u * kRoutes) s.order[t] = flow::collectWord(memory.order + t, parked(s, 1)); // Sent long ago, and not needed before the last sum.
                // The sum of the attention output uses the same communicator. Its retirement, which precedes Coefficients, opens the exchange of this sum.
                phase.awaitBoth(SharedRow, 1u, Coefficients, 1u);
                const unsigned epoch = pa::openDecodeFFNSum(a.experts.ffnSum, stripe * 16u);
                const shared_fp8::SharedDownInput live(wave.gate);
                projectHeld<1024>(s.panel, requestHeld<1024>(live.codes, live.scales, wave.downExponents + (stripe * 16u / 128u) * 8u), s.sharedDown, s.sharedOut);
                phase.await(Gates, kTiles);
                stageRouted(a, s.down);
                const float routed = routedDown(s);
                if (t < 16u)
                {
                    const unsigned column = stripe * 16u + t;
                    const float shared = s.sharedOut[t], combined = a.terminal.shared ? __fadd_rn(shared, routed) : routed;
                    wave.output[column] = shared;
                    a.terminal.routed[column] = routed;
                    a.terminal.combined[column] = combined;
                    if (a.terminal.trunk.output) // One card: the FFN output goes straight into the streams.
                        cuda_detail::publishHCColumn(a.terminal.trunk, 0u, static_cast<int>(column), combined);
                    if (a.experts.ffnSum.endpoints) ::llaminar2::cuda::inline_rank_sum::send(a.experts.ffnSum, column, combined, epoch);
                }
            }
            // ---- single jobs of the blocks without a half tile. Nobody waits for most of them, so they stand behind the critical sections.
            if (parked(s, 0) < Schedule::kFirstHalf)
            {
                const unsigned b = parked(s, 0), tag = parked(s, 1);
                const flow::Phase phase{memory.signals, tag};
                __syncthreads();
                if (b == Schedule::kSwiGLU)
                {
                    phase.await(SharedGates, kStripes);
                    const shared_fp8::SharedDownInput live(wave.gate);
                    packSharedRow(wave, live);
                    phase.arrive(SharedRow);
                }
                if (b == Schedule::kCoefficients)
                {
                    residual::finish(h, memory.residual, tag, a.mix.output, s.fold);
                    if (a.output.sum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(a.output.sum, 4096u);
                    phase.arrive(Coefficients);
                    phase.await(Hidden, residual::kWorkers); // The readers normalize the row themselves; the declared output follows here.
                    residual::publishHidden(h, memory.residual, s.fold[0]);
                }
                if (b == Schedule::kClerk)
                {
                    // Checks and records of the choice, beside the expert math. A failed check traps before this kernel ends, so its output is never used.
                    phase.await(Ranked, 1u);
                    const auto held = rank_experts::plan_body::acquire(a.experts.routes);
                    rank_experts::plan_body::publishWarps(a.experts.routes, held, s.selected, [](int, const void *, const auto &) {});
                }
                if (b == Schedule::kRanker)
                {
                    if (a.routes.selection.hashTable) rankGeneral(a, memory, tag, s);
                    // All checks of the bank, now that nobody waits for them.
                    if (!threadIdx.x && reinterpret_cast<unsigned long long>(rank_experts::plan_body::acquire(a.experts.routes).source) != s.bank) __trap();
                    phase.arrive(Ranked);
                    phase.await(Opened, Schedule::kGrid);
                    phase.close();
                }
            }
        }
    }

    /** @brief The local-route shared-FP8 program as a dataflow, three blocks per SM. */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionFlowKernel(const __grid_constant__ PackedDecodePostArguments a,
        decode_flow::PostAttentionBank *memory)
    {
        static_assert(kThreads == decode_flow::kThreads);
        visitGrid<GridRegion::Post>(a.visit, 1);
        __shared__ post_attention_flow::Slab slab;
        post_attention_flow::execute(a, *memory, slab);
    }
}
}
