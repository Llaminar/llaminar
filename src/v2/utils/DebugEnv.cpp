/**
 * @file DebugEnv.cpp
 * @brief Out-of-line environment parsing and defaults for llaminar2::DebugEnv.
 */

#include "utils/DebugEnv.h"
#include "execution/moe/DeviceMoERebalancePolicyShared.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace llaminar2
{
    DebugEnv::MoERebalanceConfig::MoERebalanceConfig()
        : dynamic_imbalance_threshold_per_mille(
              static_cast<int>(moe_rebalance_policy::kDefaultDynamicImbalanceThresholdPerMille)),
          dynamic_min_improvement_per_mille(
              static_cast<int>(moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille)),
          dynamic_max_swaps_per_layer(
              static_cast<int>(moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer)),
          dynamic_max_plan_entries_per_wave(
              static_cast<int>(moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave)),
          dynamic_min_window_activations(
              moe_rebalance_policy::kDefaultDynamicMinWindowActivations),
          device_rebalance_min_load_spread_improvement_divisor(
              static_cast<int>(moe_rebalance_policy::kDefaultDeviceMinLoadSpreadImprovementDivisor))
    {
    }

    bool qfnGroupedHCUpShortKExperiment(bool qualified_default)
    {
        static const std::optional<bool> enabled=[]() -> std::optional<bool> {
            const char *mode = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_HC_UP_SHORT_K");
            if (!mode) return std::nullopt;
            if (std::strcmp(mode,"0")==0) return false;
            if (std::strcmp(mode,"1")==0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_HC_UP_SHORT_K accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool qfnGroupedHCDownLongKExperiment()
    {
        static const bool enabled = [] {
            const char* mode = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_HC_DOWN_LONG_K");
            if (!mode || std::strcmp(mode, "0") == 0) return false;
            if (std::strcmp(mode, "1") == 0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_HC_DOWN_LONG_K accepts 0 or 1");
        }();
        return enabled;
    }


    bool qfnGroupedHCDownReducePublishEnabled()
    {
        static const bool enabled = [] {
            const char* mode = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_HC_DOWN_REDUCE_PUBLISH");
            if (!mode || std::strcmp(mode, "1") == 0) return true;
            if (std::strcmp(mode, "0") == 0) return false;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_HC_DOWN_REDUCE_PUBLISH accepts 0 or 1");
        }();
        return enabled;
    }


    bool qfnGroupedGDNConvK4Experiment(bool qualified_default)
    {
        static const std::optional<bool> enabled=[]() -> std::optional<bool> {
            const char* mode = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_GDN_CONV_K4");
            if (!mode) return std::nullopt;
            if (std::strcmp(mode, "0") == 0) return false;
            if (std::strcmp(mode, "1") == 0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_GDN_CONV_K4 accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool qfnGroupedGDNAcceptedVectorExperiment(bool qualified_default)
    {
        static const std::optional<bool> enabled=[]() -> std::optional<bool> {
            const char* mode = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_GDN_ACCEPTED_VECTOR4");
            if (!mode) return std::nullopt;
            if (std::strcmp(mode, "0") == 0) return false;
            if (std::strcmp(mode, "1") == 0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_GDN_ACCEPTED_VECTOR4 accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool qfnGroupedTopKRegisterOptIn(bool qualified_default)
    {
        static const std::optional<bool> enabled=[]() -> std::optional<bool> {
            const char* value = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_TOPK_REGISTERS");
            if (!value) return std::nullopt;
            if (std::strcmp(value, "0") == 0) return false;
            if (std::strcmp(value, "1") == 0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_TOPK_REGISTERS accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool qfnGroupedFP16RouterFixedRowsOptIn(bool qualified_default)
    {
        static const std::optional<bool> enabled=[]() -> std::optional<bool> {
            const char* mode = std::getenv("LLAMINAR_QFN_ROCM_GROUPED_FP16_ROUTER_FIXED_ROWS");
            if (!mode) return std::nullopt;
            if (std::strcmp(mode, "0") == 0) return false;
            if (std::strcmp(mode, "1") == 0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_FP16_ROUTER_FIXED_ROWS accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    int qfnGPUExpertPreferredIntermediateGrain(int automatic_grain)
    {
        static const int diagnostic_grain = [] {
            const char* mode = std::getenv("LLAMINAR_GPU_EXPERT_BALANCE_NATIVE_TILES");
            if (!mode) return 0;
            if (std::strcmp(mode, "0") == 0) return 128;
            if (std::strcmp(mode, "1") == 0) return 32;
            throw std::invalid_argument("LLAMINAR_GPU_EXPERT_BALANCE_NATIVE_TILES accepts 0 or 1");
        }();
        return diagnostic_grain ? diagnostic_grain : automatic_grain;
    }


    bool qfnGroupedFFNDirectBankExperiment(bool qualified_default)
    {
        static const std::optional<bool> enabled= []() -> std::optional<bool> {
            const auto* value=std::getenv("LLAMINAR_QFN_ROCM_GROUPED_FFN_DIRECT_BANK");
            if(!value)return std::nullopt;
            if(std::strcmp(value,"0")==0)return false;
            if(std::strcmp(value,"1")==0)return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_FFN_DIRECT_BANK accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool qfnGroupedFFNEqualFrontierOptIn(bool qualified_default)
    {
        static const std::optional<bool> enabled= []() -> std::optional<bool> {
            const auto* value=std::getenv("LLAMINAR_QFN_ROCM_GROUPED_FFN_EQUAL_FRONTIER");
            if(!value)return std::nullopt;
            if(std::strcmp(value,"0")==0)return false;
            if(std::strcmp(value,"1")==0)return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_FFN_EQUAL_FRONTIER accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool qfnGroupedFFNAllFormatsOptIn()
    {
        static const bool enabled=[] {
            const auto* value=std::getenv("LLAMINAR_QFN_ROCM_GROUPED_FFN_ALL_FORMATS");
            if(!value || std::strcmp(value,"0")==0)return false;
            if(std::strcmp(value,"1")==0)return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_FFN_ALL_FORMATS accepts 0 or 1");
        }();
        return enabled;
    }


    bool qfnGroupedFFNFrontierOptIn(bool qualified_default)
    {
        static const std::optional<bool> enabled= []() -> std::optional<bool> {
            const auto* value=std::getenv("LLAMINAR_QFN_ROCM_GROUPED_FFN_FRONTIER");
            if(!value)return std::nullopt;
            if(std::strcmp(value,"0")==0)return false;
            if(std::strcmp(value,"1")==0)return true;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_GROUPED_FFN_FRONTIER accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    bool lmHeadShadowScreenEnabled(bool qualified_default)
    {
        static const std::optional<bool> enabled = []() -> std::optional<bool> {
            const auto *value = std::getenv("LLAMINAR_LM_HEAD_SHADOW_SCREEN");
            if (!value)
                return std::nullopt;
            if (std::strcmp(value, "0") == 0)
                return false;
            if (std::strcmp(value, "1") == 0)
                return true;
            throw std::invalid_argument("LLAMINAR_LM_HEAD_SHADOW_SCREEN accepts 0 or 1");
        }();
        return enabled.value_or(qualified_default);
    }


    Qwen4ExpSequenceParallelHCMode qfnSequenceParallelHCMode()
    {
        static const Qwen4ExpSequenceParallelHCMode mode = []() -> Qwen4ExpSequenceParallelHCMode {
            const char *value = std::getenv("LLAMINAR_QFN_SP_HC");
            if (!value || std::strcmp(value, "auto") == 0)
                return Qwen4ExpSequenceParallelHCMode::Auto;
            if (std::strcmp(value, "on") == 0 || std::strcmp(value, "1") == 0)
                return Qwen4ExpSequenceParallelHCMode::On;
            if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0)
                return Qwen4ExpSequenceParallelHCMode::Off;
            throw std::invalid_argument("LLAMINAR_QFN_SP_HC accepts auto, on/1, or off/0");
        }();
        return mode;
    }


    EnvPresenceConfig::EnvPresenceConfig()
    {
            reload();
        }


    bool EnvPresenceConfig::has(const char *name) const
    {
            return name != nullptr && present.find(name) != present.end();
        }


    void EnvPresenceConfig::reload()
    {
            present.clear();
            for (const char *name : trackedNames())
            {
                if (std::getenv(name) != nullptr)
                    present.insert(name);
            }
        }


    const std::vector<const char *> &EnvPresenceConfig::trackedNames()
    {
            static const std::vector<const char *> names = {
                "LLAMINAR_PREFILL_GRAPH_BUCKETS",
                "LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES",
                "LLAMINAR_PREFILL_GRAPH_REQUIRED",
                "LLAMINAR_GPU_GRAPHS",
                "LLAMINAR_QFN_NGRAM_LOOKUP_SCHEDULE",
                "LLAMINAR_ALLREDUCE_PRECISION",
                "LLAMINAR_MOE_REBALANCE",
                "LLAMINAR_MOE_REBALANCE_WINDOW",
                "LLAMINAR_MOE_REBALANCE_MAX_WINDOW",
                "LLAMINAR_MOE_REBALANCE_WINDOW_GROWTH",
                "LLAMINAR_MOE_DYNAMIC_IMBALANCE_THRESHOLD_PERMILLE",
                "LLAMINAR_MOE_DYNAMIC_MIN_IMPROVEMENT_PERMILLE",
                "LLAMINAR_MOE_DYNAMIC_MAX_SWAPS_PER_LAYER",
                "LLAMINAR_MOE_DYNAMIC_MAX_PLAN_ENTRIES_PER_WAVE",
                "LLAMINAR_MOE_DYNAMIC_MIN_WINDOW_ACTIVATIONS",
                "LLAMINAR_MOE_REBALANCE_REPLICAS",
                "LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT",
                "LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR",
                "LLAMINAR_MOE_DEVICE_REBALANCE_MIN_WAVE_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT",
                "LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT",
                "LLAMINAR_MOE_DEVICE_REBALANCE_MIN_ROUTER_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT",
                "LLAMINAR_MOE_DEVICE_REBALANCE_MAX_POST_WAVE_LOAD_SPREAD_PERMILLE",
            };
            return names;
        }


    RuntimeDebugConfig::RuntimeDebugConfig()
    {
            reload();
        }


    void RuntimeDebugConfig::reload()
    {
            no_splash = isPresent("LLAMINAR_NO_SPLASH");
            no_color_output = isPresent("NO_COLOR") || isPresent("LLAMINAR_NO_COLOR");
            assert_thread_affinity = isExactlyOne("LLAMINAR_ASSERT_THREAD_AFFINITY");
            benchmark_memory_log = isPresent("LLAMINAR_BENCH_MEM_LOG");
            bool measured_valid = true;
            bool warmup_valid = true;
            benchmark_iterations = readIntClamped("LLAMINAR_BENCHMARK_ITERATIONS", 3, 1, 100, measured_valid);
            benchmark_warmup_iterations = readIntClamped("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", 1, 0, 100, warmup_valid);
            benchmark_iteration_overrides_valid = measured_valid && warmup_valid;
            profiler_normal_exit = readTruthy("LLAMINAR_PROFILER_NORMAL_EXIT");
            rope_on_read = readBoolDefaultTrue("LLAMINAR_ROPE_ON_READ");
            sync_after_stage = isPresent("LLAMINAR_SYNC_AFTER_STAGE");
            serialize_tp_forward = isPresent("LLAMINAR_SERIALIZE_TP_FORWARD");
            tp_host_allreduce_trace = isPresent("LLAMINAR_TP_HOST_ALLREDUCE_TRACE");
            layer_trace = isPresent("LLAMINAR_LAYER_TRACE");
            trace_generated_tokens = readTruthy("LLAMINAR_TRACE_GENERATED_TOKENS");
            moe_grouped_verifier_snapshot_diagnostic =
                readTruthy("LLAMINAR_MOE_GROUPED_VERIFIER_SNAPSHOT_DIAGNOSTIC");
            mtp_publication_diagnostics =
                readTruthy("LLAMINAR_MTP_PUBLICATION_DIAGNOSTICS");
            mtp_device_phase_snapshots =
                readTruthy("LLAMINAR_MTP_DEVICE_PHASE_SNAPSHOTS");
            if (readTruthy("LLAMINAR_MTP_DEPTH_WINDOW_JOURNAL"))
                throw std::invalid_argument("LLAMINAR_MTP_DEPTH_WINDOW_JOURNAL was retired; use LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE");
            mtp_depth_transaction_trace = readTruthy("LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE");
            mtp_condition_graph_contract_trace =
                readTruthy(
                    "LLAMINAR_MTP_CONDITION_GRAPH_CONTRACT_TRACE");
            gpu_graph_kernel_inventory =
                readTruthy("LLAMINAR_GPU_GRAPH_KERNEL_INVENTORY");
            cuda_gdn_pointer_trace =
                readTruthy("LLAMINAR_CUDA_GDN_PTR_TRACE");
            allow_numa_bind_fallback = readTruthy("LLAMINAR_ALLOW_NUMA_BIND_FALLBACK");
            stage_checksum_trace = readTruthy("LLAMINAR_STAGE_CHECKSUM_TRACE");
            stage_checksum_filter = readString("LLAMINAR_STAGE_CHECKSUM_FILTER");
            nccl_graph_mixing_support =
                readOptionalString("NCCL_GRAPH_MIXING_SUPPORT");
        }


    bool RuntimeDebugConfig::isPresent(const char *name)
    {
            return std::getenv(name) != nullptr;
        }


    bool RuntimeDebugConfig::isExactlyOne(const char *name)
    {
            const char *value = std::getenv(name);
            return value != nullptr && std::strcmp(value, "1") == 0;
        }


    bool RuntimeDebugConfig::readBoolDefaultTrue(const char *name)
    {
            const char *value = std::getenv(name);
            return value == nullptr || std::atoi(value) != 0;
        }


    bool RuntimeDebugConfig::readTruthy(const char *name)
    {
            const char *value = std::getenv(name);
            if (value == nullptr || value[0] == '\0')
                return false;
            std::string flag(value);
            std::transform(flag.begin(), flag.end(), flag.begin(),
                           [](unsigned char ch)
                           { return static_cast<char>(std::tolower(ch)); });
            return flag != "0" && flag != "false" && flag != "off" && flag != "no";
        }


    std::string RuntimeDebugConfig::readString(const char *name)
    {
            const char *value = std::getenv(name);
            return value != nullptr ? std::string(value) : std::string{};
        }


    std::optional<std::string> RuntimeDebugConfig::readOptionalString(const char *name)
    {
            const char *value = std::getenv(name);
            if (value == nullptr)
                return std::nullopt;
            return std::string(value);
        }


    int RuntimeDebugConfig::readIntClamped(const char *name, int default_value, int min_value,
            int max_value, bool &declaration_valid)
    {
            const char *value = std::getenv(name);
            declaration_valid = true;
            if (!value)
                return default_value;
            if (value[0] == '\0')
            {
                declaration_valid = false;
                return default_value;
            }
            char *end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            if (end == value)
            {
                declaration_valid = false;
                return default_value;
            }
            declaration_valid = *end == '\0' && parsed >= min_value && parsed <= max_value;
            return static_cast<int>(std::clamp(parsed, static_cast<long>(min_value), static_cast<long>(max_value)));
        }


    DequantConfig::DequantConfig()
    {
            // Parse environment variables
            const char *m_tile_env = std::getenv("LLAMINAR_IQ4_M_TILE");
            if (m_tile_env)
            {
                iq4_m_tile = static_cast<size_t>(std::atoi(m_tile_env));
            }

            const char *n_tile_env = std::getenv("LLAMINAR_IQ4_N_TILE");
            if (n_tile_env)
            {
                iq4_n_tile = static_cast<size_t>(std::atoi(n_tile_env));
            }

            const char *microkernel_env = std::getenv("LLAMINAR_IQ4_MICROKERNEL");
            if (microkernel_env)
            {
                iq4_microkernel = (std::atoi(microkernel_env) != 0);
            }

            const char *direct_decode_env = std::getenv("LLAMINAR_IQ4_DIRECT_DECODE");
            if (direct_decode_env)
            {
                iq4_direct_decode = (std::atoi(direct_decode_env) != 0);
            }

            const char *gemm_micro_env = std::getenv("LLAMINAR_IQ4_GEMM_MICROKERNEL");
            if (gemm_micro_env)
            {
                iq4_gemm_microkernel = (std::atoi(gemm_micro_env) != 0);
            }

            // SIMD path control for testing
            const char *simd_path_env = std::getenv("LLAMINAR_DEQUANT_SIMD_PATH");
            if (simd_path_env)
            {
                simd_path = simd_path_env;
            }
        }


    ProfileConfig::ProfileConfig()
    {
            reload();
        }


    void ProfileConfig::reload()
    {
            enabled = false;
            per_layer = false;
            per_iteration = false;
            print_interval = 0;

            const char *enabled_env = std::getenv("LLAMINAR_PROFILE_KERNELS");
            if (enabled_env)
            {
                enabled = (std::atoi(enabled_env) != 0);
            }

            const char *per_layer_env = std::getenv("LLAMINAR_PROFILE_PER_LAYER");
            if (per_layer_env)
            {
                per_layer = (std::atoi(per_layer_env) != 0);
            }

            const char *per_iter_env = std::getenv("LLAMINAR_PROFILE_PER_ITER");
            if (per_iter_env)
            {
                per_iteration = (std::atoi(per_iter_env) != 0);
            }

            const char *interval_env = std::getenv("LLAMINAR_PROFILE_INTERVAL");
            if (interval_env)
            {
                print_interval = std::atoi(interval_env);
            }
        }


    GemmConfig::GemmConfig()
    {
            reload();
        }


    void GemmConfig::reload()
    {
            const char *gdn_arithmetic = std::getenv("LLAMINAR_GDN_PROJECTION_ARITHMETIC");
            gdn_projection_arithmetic = gdn_arithmetic ? parseGDNProjectionArithmetic(gdn_arithmetic) :
                kDefaultGDNProjectionArithmetic;
            const char *qfn_hc_up = std::getenv("LLAMINAR_QFN_HC_UP_ACTIVATION");
            qfn_hc_up_activation = qfn_hc_up ? parseQuantizedActivationOperandPrecision(qfn_hc_up) :
                kDefaultQwen4ExpHCUpActivation;
            const char *qfn_gdn_output = std::getenv("LLAMINAR_QFN_GDN_OUTPUT_ACTIVATION");
            qfn_gdn_output_activation = qfn_gdn_output ? parseQuantizedActivationOperandPrecision(qfn_gdn_output) :
                QuantizedActivationOperandPrecision::SingleQ8;
            // Setup parses once; graph/planner records carry the frozen policy.
            const char *qfn_fa_output = std::getenv("LLAMINAR_QFN_FA_OUTPUT_ACTIVATION");
            qfn_fa_output_activation = qfn_fa_output ? parseQuantizedActivationOperandPrecision(qfn_fa_output) :
                QuantizedActivationOperandPrecision::SingleQ8;
            const char *qfn_gdn_qkv = std::getenv("LLAMINAR_QFN_GDN_QKV_ACTIVATION");
            qfn_gdn_qkv_activation = qfn_gdn_qkv ? parseQuantizedActivationOperandPrecision(qfn_gdn_qkv) :
                QuantizedActivationOperandPrecision::SingleQ8;
            const char *router_arithmetic = std::getenv("LLAMINAR_MOE_ROUTER_ARITHMETIC");
            moe_router_arithmetic = router_arithmetic ? parseMoERouterArithmetic(router_arithmetic) :
                MoERouterArithmetic::ModelDefault;
            const char *sa_comp_env = std::getenv("LLAMINAR_USE_SA_COMPENSATION");
            if (sa_comp_env)
            {
                use_sa_compensation = (std::atoi(sa_comp_env) != 0);
            }

            const char *dense_env = std::getenv("LLAMINAR_USE_DENSE_DPBUSD");
            if (dense_env)
            {
                use_dense_dpbusd = (std::atoi(dense_env) != 0);
            }

            const char *l2_limit_env = std::getenv("LLAMINAR_GEMM_L2_LIMIT_PCT");
            if (l2_limit_env)
            {
                gemm_l2_limit_pct = std::strtof(l2_limit_env, nullptr);
            }

            const char *k_tile_env = std::getenv("LLAMINAR_GEMM_K_TILE_THRESHOLD_PCT");
            if (k_tile_env)
            {
                gemm_k_tile_threshold_pct = std::strtof(k_tile_env, nullptr);
            }

            const char *target_b_env = std::getenv("LLAMINAR_GEMM_TARGET_B_SIZE_PCT");
            if (target_b_env)
            {
                gemm_target_b_size_pct = std::strtof(target_b_env, nullptr);
            }

            const char *oversub_env = std::getenv("LLAMINAR_GEMM_OVERSUBSCRIPTION_FACTOR");
            if (oversub_env)
                gemm_oversubscription_factor = std::atoi(oversub_env);

            const char *min_block_env = std::getenv("LLAMINAR_GEMM_MIN_BLOCK_SIZE");
            if (min_block_env)
                gemm_min_block_size = std::atoi(min_block_env);

            const char *jit_prefetch_env = std::getenv("LLAMINAR_GEMM_JIT_PREFETCH_DISTANCE");
            if (jit_prefetch_env)
                gemm_jit_prefetch_distance = std::atoi(jit_prefetch_env);

            const char *jit_unroll_env = std::getenv("LLAMINAR_GEMM_JIT_UNROLL_N");
            if (jit_unroll_env)
                gemm_jit_unroll_n = std::atoi(jit_unroll_env);

            const char *jit_unroll_k_env = std::getenv("LLAMINAR_GEMM_JIT_UNROLL_K");
            if (jit_unroll_k_env)
                gemm_jit_unroll_k = std::atoi(jit_unroll_k_env);

            const char *jit_m_blocking_env = std::getenv("LLAMINAR_GEMM_JIT_M_BLOCKING");
            if (jit_m_blocking_env)
                gemm_jit_m_blocking = std::atoi(jit_m_blocking_env);

            const char *dynamic_sched_env = std::getenv("LLAMINAR_GEMM_DYNAMIC_SCHEDULE");
            if (dynamic_sched_env)
                gemm_dynamic_schedule = (std::atoi(dynamic_sched_env) != 0);

            const char *n_tile_env = std::getenv("LLAMINAR_GEMM_N_TILE");
            if (n_tile_env)
                gemm_n_tile = std::atoi(n_tile_env);

            const char *k_min_env = std::getenv("LLAMINAR_GEMM_K_TILE_MIN_BLOCKS");
            if (k_min_env)
                gemm_k_tile_min_blocks = std::atoi(k_min_env);

            const char *k_max_env = std::getenv("LLAMINAR_GEMM_K_TILE_MAX_BLOCKS");
            if (k_max_env)
                gemm_k_tile_max_blocks = std::atoi(k_max_env);

            const char *l3_share_env = std::getenv("LLAMINAR_GEMM_L3_SHARE_PCT");
            if (l3_share_env)
                gemm_l3_share_pct = std::strtof(l3_share_env, nullptr);

            const char *m_gran_env = std::getenv("LLAMINAR_GEMM_M_TASK_GRANULARITY");
            if (m_gran_env)
                gemm_m_task_granularity = std::atoi(m_gran_env);

            const char *m_unroll_env = std::getenv("LLAMINAR_GEMM_M_UNROLL_FACTOR");
            if (m_unroll_env)
                gemm_m_unroll_factor = std::atoi(m_unroll_env);

            const char *quant_thresh_env = std::getenv("LLAMINAR_GEMM_QUANT_PARALLEL_THRESHOLD");
            if (quant_thresh_env)
                gemm_quant_parallel_threshold = std::atoi(quant_thresh_env);

            const char *trace_q8_env = std::getenv("LLAMINAR_TRACE_Q8_1_DIRECT");
            if (trace_q8_env)
                trace_q8_1_direct = (std::atoi(trace_q8_env) != 0);

            const char *cuda_concurrent_env = std::getenv("LLAMINAR_CUDA_CONCURRENT_PREFILL");
            cuda_concurrent_prefill = true;
            if (cuda_concurrent_env)
                cuda_concurrent_prefill = (std::atoi(cuda_concurrent_env) != 0);

            const char *cuda_concurrent_decode_env = std::getenv("LLAMINAR_CUDA_CONCURRENT_DECODE");
            cuda_concurrent_decode = true;
            if (cuda_concurrent_decode_env)
                cuda_concurrent_decode = (std::atoi(cuda_concurrent_decode_env) != 0);

            const char *fused_trace_env = std::getenv("LLAMINAR_CUDA_FUSED_GEMM_TRACE");
            if (fused_trace_env)
                cuda_fused_gemm_trace = (std::atoi(fused_trace_env) != 0);

            const char *deterministic_env = std::getenv("LLAMINAR_DETERMINISTIC");
            deterministic = deterministic_env && std::atoi(deterministic_env) != 0;
            if (deterministic)
            {
                /*
                 * Large-M prefill candidates may select a different tiling or
                 * reduction policy, so deterministic execution keeps that
                 * experimental scheduler disabled.  Fused M=1 decode and
                 * grouped verifier projections are different: every projection
                 * retains its canonical fixed reduction and writes disjoint
                 * output/scratch storage.  Their persistent-stream fork/join
                 * changes only launch overlap, not arithmetic order, and is
                 * covered by captured all-codebook byte-equivalence tests.
                 */
                cuda_concurrent_prefill = false;
            }


            const char *bk256_env = std::getenv("LLAMINAR_BK256_MODE");
            cuda_bk256_mode = bk256_env ? std::atoi(bk256_env) : 0;

            const char *force_tile_env = std::getenv("LLAMINAR_FORCE_PREFILL_TILE");
            cuda_force_prefill_tile = force_tile_env ? std::atoi(force_tile_env) : -1;

            // Gate/up and canonical down publication are independent kernels.
            // Their block widths affect occupancy but not arithmetic, so keep
            // the two launch-policy axes explicit instead of forcing both
            // projections through one historical shared knob. Both values are
            // capture-time geometry and therefore remain whole-warp widths in
            // the practical Ampere occupancy range.
            cuda_moe_gateup_ordered_kpart_tile_n = 128;
            cuda_moe_gateup_ordered_kpart_tile_n_override_active = false;
            const char *moe_gateup_ordered_tile_n_env =
                std::getenv("LLAMINAR_CUDA_MOE_GATEUP_ORDERED_KPART_TILE_N");
            if (moe_gateup_ordered_tile_n_env)
            {
                const int requested = std::atoi(moe_gateup_ordered_tile_n_env);
                if (requested >= 64 && requested <= 256 &&
                    (requested % 32) == 0)
                {
                    cuda_moe_gateup_ordered_kpart_tile_n = requested;
                    cuda_moe_gateup_ordered_kpart_tile_n_override_active = true;
                }
            }
            cuda_moe_down_ordered_kpart_tile_n = 128;
            const char *moe_down_ordered_tile_n_env =
                std::getenv("LLAMINAR_CUDA_MOE_DOWN_ORDERED_KPART_TILE_N");
            if (moe_down_ordered_tile_n_env)
            {
                const int requested = std::atoi(moe_down_ordered_tile_n_env);
                if (requested >= 64 && requested <= 256 &&
                    (requested % 32) == 0)
                {
                    cuda_moe_down_ordered_kpart_tile_n = requested;
                }
            }

            cuda_moe_imma_gateup_columns = 32;
            cuda_moe_imma_down_columns = 32;
            cuda_moe_imma_gateup_schedule = 0;
            cuda_moe_imma_geometry_override_active = false;
            const char *moe_imma_gateup_columns_env =
                std::getenv("LLAMINAR_CUDA_MOE_IMMA_GATEUP_COLUMNS");
            const char *moe_imma_down_columns_env =
                std::getenv("LLAMINAR_CUDA_MOE_IMMA_DOWN_COLUMNS");
            const char *moe_imma_gateup_schedule_env =
                std::getenv("LLAMINAR_CUDA_MOE_IMMA_GATEUP_SCHEDULE");
            if (moe_imma_gateup_columns_env || moe_imma_down_columns_env ||
                moe_imma_gateup_schedule_env)
            {
                cuda_moe_imma_gateup_columns = moe_imma_gateup_columns_env
                                                   ? std::atoi(
                                                         moe_imma_gateup_columns_env)
                                                   : 32;
                cuda_moe_imma_down_columns = moe_imma_down_columns_env
                                                 ? std::atoi(
                                                       moe_imma_down_columns_env)
                                                 : 32;
                cuda_moe_imma_gateup_schedule =
                    moe_imma_gateup_schedule_env
                        ? std::atoi(moe_imma_gateup_schedule_env)
                        : 0;
                cuda_moe_imma_geometry_override_active = true;
            }
            // CUDA MoE decode router Q8 path mirrors ROCm's cached Q8 router.
            // It reduces router GEMV traffic and lets the grouped gate/up decode
            // reuse the same hidden quantization in production runtime-table flow.
            cuda_moe_router_q8 = true;
            cuda_moe_reuse_router_q8_hidden = true;
            const char *moe_router_q8_env = std::getenv("LLAMINAR_CUDA_MOE_ROUTER_Q8");
            if (moe_router_q8_env)
                cuda_moe_router_q8 = (std::atoi(moe_router_q8_env) != 0);
            cuda_moe_router_prefill = CUDARouterPrefillArithmetic::FP32;
            if (const char *value = std::getenv("LLAMINAR_CUDA_MOE_ROUTER_PREFILL"))
                cuda_moe_router_prefill = parseCUDARouterPrefillArithmetic(value);
            if (cuda_moe_router_prefill == CUDARouterPrefillArithmetic::Q8 && !cuda_moe_router_q8)
                throw std::invalid_argument("CUDA Q8 prefill requires the prepared Q8 router enabled");
            const char *moe_reuse_router_q8_hidden_env = std::getenv("LLAMINAR_CUDA_MOE_REUSE_ROUTER_Q8_HIDDEN");
            if (moe_reuse_router_q8_hidden_env)
                cuda_moe_reuse_router_q8_hidden = (std::atoi(moe_reuse_router_q8_hidden_env) != 0);
            /*
             * Router Q8 publication has a fixed quantizer and immutable
             * producer/consumer ordering, so deterministic execution keeps it
             * enabled. Explicit backend overrides remain authoritative.
             */

            // CUDA grouped MoE prefill tokens-per-block (kTileM). Default auto
            // chooses 2/4 for MTP verifier rows and 16 for larger prompt prefill.
            cuda_moe_prefill_tile_m = 0;
            const char *moe_prefill_tile_m_env = std::getenv("LLAMINAR_CUDA_MOE_PREFILL_TILE_M");
            if (moe_prefill_tile_m_env)
            {
                const int requested = std::atoi(moe_prefill_tile_m_env);
                if (requested == 0 || requested == 2 || requested == 4 || requested == 8 || requested == 16)
                    cuda_moe_prefill_tile_m = requested;
            }

            // CUDA grouped MoE prefill SwiGLU+quant fusion toggle (default ON). When set to
            // "0" the legacy split path (FP32 gate/up scratch + separate swiglu_quantize) runs.
            cuda_moe_prefill_fuse_swiglu = true;
            const char *moe_fuse_swiglu_env = std::getenv("LLAMINAR_CUDA_MOE_PREFILL_FUSE_SWIGLU");
            if (moe_fuse_swiglu_env && std::atoi(moe_fuse_swiglu_env) == 0)
                cuda_moe_prefill_fuse_swiglu = false;
        }


    RMSNormConfig::RMSNormConfig()
    {
            reload();
        }


    void RMSNormConfig::reload()
    {
            const char *pure_int_env = std::getenv("LLAMINAR_Q8_PURE_INTEGER_RMSNORM");
            if (pure_int_env)
            {
                q8_pure_integer = (std::atoi(pure_int_env) != 0);
            }

            const char *twopass_env = std::getenv("LLAMINAR_Q8_RMSNORM_TWOPASS");
            if (twopass_env)
            {
                q8_twopass = (std::atoi(twopass_env) != 0);
            }

            const char *min_rows_env = std::getenv("LLAMINAR_RMSNORM_PARALLEL_MIN_ROWS");
            if (min_rows_env)
            {
                parallel_min_rows = std::atoi(min_rows_env);
            }

            const char *min_elems_env = std::getenv("LLAMINAR_RMSNORM_PARALLEL_MIN_ELEMS");
            if (min_elems_env)
            {
                parallel_min_elems = std::atoi(min_elems_env);
            }

            const char *elems_per_thread_env = std::getenv("LLAMINAR_RMSNORM_MIN_ELEMS_PER_THREAD");
            if (elems_per_thread_env)
            {
                min_elems_per_thread = std::atoi(elems_per_thread_env);
            }

            const char *max_threads_env = std::getenv("LLAMINAR_RMSNORM_MAX_THREADS");
            if (max_threads_env)
            {
                max_threads = std::atoi(max_threads_env);
            }

            // Q8_1-specific thresholds
            const char *q8_bytes_per_thread_env = std::getenv("LLAMINAR_RMSNORM_Q8_BYTES_PER_THREAD");
            if (q8_bytes_per_thread_env)
            {
                q8_bytes_per_thread = static_cast<size_t>(std::atol(q8_bytes_per_thread_env));
            }

            const char *q8_min_rows_env = std::getenv("LLAMINAR_RMSNORM_Q8_MIN_ROWS_PER_THREAD");
            if (q8_min_rows_env)
            {
                q8_min_rows_per_thread = std::atoi(q8_min_rows_env);
            }
        }


    AttentionConfig::AttentionConfig()
    {
            reload();
        }


    bool AttentionConfig::debugEffectiveKVSnapshotLayerSelected(int layer_idx) const
    {
            return !debug_effective_kv_snapshot_layer || *debug_effective_kv_snapshot_layer == layer_idx;
        }


    bool AttentionConfig::debugKVCacheSnapshotLayerSelected(int layer_idx) const
    {
            return !debug_kv_cache_snapshot_layer || *debug_kv_cache_snapshot_layer == layer_idx;
        }


    bool AttentionConfig::debugKVAppendSourceLayerSelected(int layer_idx) const
    {
            return !debug_kv_append_source_layer || *debug_kv_append_source_layer == layer_idx;
        }


    void AttentionConfig::reload()
    {
            const char *qfn_sparse = std::getenv("LLAMINAR_QFN_SPARSE_ATTENTION");
            qfn_sparse_attention =
                qfn_sparse ? std::optional{qwen4exp::parseQwenSparseAttentionArithmetic(qfn_sparse)}
                           : std::nullopt;
            const char *qfn_schedule=std::getenv("LLAMINAR_QFN_SPARSE_ATTENTION_PHASE_SCHEDULE");
            qfn_sparse_attention_phase_schedule =
                qfn_schedule
                    ? std::optional{qwen4exp::parseQwenSparseAttentionPhaseSchedule(qfn_schedule)}
                    : std::nullopt;
            const char *fp32_scores_env = std::getenv("LLAMINAR_Q8_ATTENTION_FP32_SCORES");
            if (fp32_scores_env)
            {
                fp32_scores = (std::atoi(fp32_scores_env) != 0);
            }

            const char *wo_vnni_env = std::getenv("LLAMINAR_Q8_WO_VNNI_PACKED");
            if (wo_vnni_env)
            {
                wo_vnni_packed = (std::atoi(wo_vnni_env) != 0);
            }

            flash_kv_tile = -1;
            const char *flash_tile_env = std::getenv("LLAMINAR_FLASH_ATTN_KV_TILE");
            if (flash_tile_env)
            {
                const int parsed = std::atoi(flash_tile_env);
                flash_kv_tile = parsed > 0 ? parsed : -1;
            }

            const char *effective_kv_snapshot_env = std::getenv("LLAMINAR_DEBUG_EFFECTIVE_KV_SNAPSHOT");
            debug_effective_kv_snapshot = effective_kv_snapshot_env && std::atoi(effective_kv_snapshot_env) != 0;
            debug_effective_kv_snapshot_layer = selectedLayerFromEnv("LLAMINAR_DEBUG_EFFECTIVE_KV_SNAPSHOT_LAYER");

            const char *dump_effective_kv_env = std::getenv("LLAMINAR_DUMP_EFFECTIVE_KV");
            dump_effective_kv = dump_effective_kv_env && std::atoi(dump_effective_kv_env) != 0;
            const char *dump_effective_kv_all_env = std::getenv("LLAMINAR_DUMP_EFFECTIVE_KV_ALL");
            dump_effective_kv_all = dump_effective_kv_all_env && std::atoi(dump_effective_kv_all_env) != 0;

            enable_fused_tq_attention = std::getenv("LLAMINAR_ENABLE_FUSED_TQ_ATTN") != nullptr;

            const char *kv_cache_snapshot_env = std::getenv("LLAMINAR_DEBUG_KV_CACHE_SNAPSHOT");
            debug_kv_cache_snapshot = kv_cache_snapshot_env && std::atoi(kv_cache_snapshot_env) != 0;
            debug_kv_cache_snapshot_layer = selectedLayerFromEnv("LLAMINAR_DEBUG_KV_CACHE_SNAPSHOT_LAYER");

            const char *kv_append_source_snapshot_env = std::getenv("LLAMINAR_DEBUG_KV_APPEND_SOURCE_SNAPSHOT");
            debug_kv_append_source_snapshot = kv_append_source_snapshot_env && std::atoi(kv_append_source_snapshot_env) != 0;
            debug_kv_append_source_layer = selectedLayerFromEnv("LLAMINAR_DEBUG_KV_APPEND_SOURCE_SNAPSHOT_LAYER");

            const char *cuda_fa2_tile_kv_env = std::getenv("LLAMINAR_FA2_TILE_KV");
            cuda_fa2_tile_kv = cuda_fa2_tile_kv_env ? std::atoi(cuda_fa2_tile_kv_env) : 0;

            const char *cuda_fa2_q_warp_groups_env =
                std::getenv("LLAMINAR_FA2_Q_WARP_GROUPS");
            cuda_fa2_q_warp_groups = cuda_fa2_q_warp_groups_env
                                         ? std::atoi(cuda_fa2_q_warp_groups_env)
                                         : 0;

            cuda_fa2_hd256_pv_warps = parseCUDAFA2PVWarps(
                std::getenv("LLAMINAR_FA2_HD256_PV_WARPS"));
        }


    int AttentionConfig::parseCUDAFA2PVWarps(const char *value)
    {
            if (!value)
                return 0;
            if (value[0] == '\0' || value[1] != '\0')
                return -1;
            switch (value[0])
            {
            case '0': return 0;
            case '1': return 1;
            case '2': return 2;
            case '4': return 4;
            default: return -1;
            }
        }


    std::optional<int> AttentionConfig::selectedLayerFromEnv(const char *name)
    {
            const char *value = std::getenv(name);
            if (!value || *value == '\0')
                return std::nullopt;
            return std::atoi(value);
        }


    Q16AttentionDumpConfig::Q16AttentionDumpConfig()
    { reload(); }


    void Q16AttentionDumpConfig::reload()
    {
            const char *enabled_env = std::getenv("LLAMINAR_Q16_ATTN_DUMP");
            if (enabled_env)
            {
                enabled = (std::atoi(enabled_env) != 0);
            }

            const char *once_env = std::getenv("LLAMINAR_Q16_ATTN_DUMP_ONCE");
            if (once_env)
            {
                once = (std::atoi(once_env) != 0);
            }

            const char *layer_env = std::getenv("LLAMINAR_Q16_ATTN_DUMP_LAYER");
            if (layer_env)
            {
                layer = std::atoi(layer_env);
            }

            const char *head_env = std::getenv("LLAMINAR_Q16_ATTN_DUMP_HEAD");
            if (head_env)
            {
                head = std::atoi(head_env);
            }

            const char *row_env = std::getenv("LLAMINAR_Q16_ATTN_DUMP_ROW");
            if (row_env)
            {
                row = std::atoi(row_env);
            }

            const char *topk_env = std::getenv("LLAMINAR_Q16_ATTN_DUMP_TOPK");
            if (topk_env)
            {
                topk = std::atoi(topk_env);
            }
        }


    ExecutionConfig::ExecutionConfig()
    {
            reload();
        }


    void ExecutionConfig::reload()
    {
            const char* lookup_schedule=std::getenv("LLAMINAR_QFN_NGRAM_LOOKUP_SCHEDULE");
            qfn_ngram_lookup_schedule=lookup_schedule?std::optional{parseImmutableLookupSchedule(lookup_schedule)}:std::nullopt;

            const char *cuda_gdn_layout = std::getenv("LLAMINAR_CUDA_GDN_STATE_LAYOUT");
            const char *rocm_gdn_layout = std::getenv("LLAMINAR_ROCM_GDN_STATE_LAYOUT");
            cuda_gdn_state_layout = cuda_gdn_layout
                ? parseGDNRecurrenceStateLayout(cuda_gdn_layout) : kDefaultCUDAGDNStateLayout;
            rocm_gdn_state_layout = rocm_gdn_layout
                ? parseGDNRecurrenceStateLayout(rocm_gdn_layout) : kDefaultROCmGDNStateLayout;
            fast_decode = true;
            executor_profiling = false;
            gpu_graphs = true;
            gpu_graph_verify = false;
            gpu_graph_recapture = false;
            gpu_graph_max_stages = 0;
            gpu_graph_collective_segmented = false;
            gpu_graph_capture_collectives = true;
            gpu_graph_defer_captured_collective_final_sync = false;
            gpu_graph_stream_only = false;
            gpu_graph_stream_only_default = false;

            const char *use_exec_env = std::getenv("LLAMINAR_USE_LAYER_EXECUTOR");
            if (use_exec_env)
            {
                use_layer_executor = (std::atoi(use_exec_env) != 0);
            }

            const char *mode_env = std::getenv("LLAMINAR_EXECUTION_MODE");
            if (mode_env)
            {
                execution_mode = mode_env;
            }

            const char *prof_env = std::getenv("LLAMINAR_EXECUTOR_PROFILING");
            if (prof_env)
            {
                executor_profiling = (std::atoi(prof_env) != 0);
            }

            const char *valid_env = std::getenv("LLAMINAR_EXECUTOR_VALIDATION");
            if (valid_env)
            {
                executor_validation = (std::atoi(valid_env) != 0);
            }

            const char *auto_xfer_env = std::getenv("LLAMINAR_AUTO_WEIGHT_TRANSFER");
            if (auto_xfer_env)
            {
                auto_weight_transfer = (std::atoi(auto_xfer_env) != 0);
            }

            const char *graph_buf_env = std::getenv("LLAMINAR_USE_GRAPH_BUFFER_MANAGEMENT");
            if (graph_buf_env)
            {
                use_graph_buffer_management = (std::atoi(graph_buf_env) != 0);
            }

            const char *full_forward_env = std::getenv("LLAMINAR_EXEC_FULL_FORWARD");
            if (full_forward_env)
            {
                exec_full_forward = (std::atoi(full_forward_env) != 0);
            }

            const char *fast_decode_env = std::getenv("LLAMINAR_FAST_DECODE");
            if (fast_decode_env)
            {
                fast_decode = (std::atoi(fast_decode_env) != 0);
            }

            const char *gpu_graphs_env = std::getenv("LLAMINAR_GPU_GRAPHS");
            if (gpu_graphs_env)
            {
                gpu_graphs = (std::atoi(gpu_graphs_env) != 0);
            }

            const char *gpu_graph_verify_env = std::getenv("LLAMINAR_GPU_GRAPH_VERIFY");
            if (gpu_graph_verify_env)
            {
                gpu_graph_verify = (std::atoi(gpu_graph_verify_env) != 0);
            }

            const char *gpu_graph_recapture_env = std::getenv("LLAMINAR_GPU_GRAPH_RECAPTURE");
            if (gpu_graph_recapture_env)
            {
                gpu_graph_recapture = (std::atoi(gpu_graph_recapture_env) != 0);
            }

            const char *gpu_graph_max_stages_env = std::getenv("LLAMINAR_GPU_GRAPH_MAX_STAGES");
            if (gpu_graph_max_stages_env)
            {
                gpu_graph_max_stages = std::atoi(gpu_graph_max_stages_env);
            }

            const char *gpu_graph_collective_segmented_env = std::getenv("LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED");
            if (gpu_graph_collective_segmented_env)
            {
                gpu_graph_collective_segmented = (std::atoi(gpu_graph_collective_segmented_env) != 0);
            }

            const char *gpu_graph_capture_collectives_env = std::getenv("LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES");
            if (gpu_graph_capture_collectives_env)
            {
                gpu_graph_capture_collectives = (std::atoi(gpu_graph_capture_collectives_env) != 0);
            }

            const char *gpu_graph_defer_captured_collective_sync_env =
                std::getenv("LLAMINAR_GPU_GRAPH_DEFER_CAPTURED_COLLECTIVE_FINAL_SYNC");
            if (gpu_graph_defer_captured_collective_sync_env)
            {
                gpu_graph_defer_captured_collective_final_sync =
                    (std::atoi(gpu_graph_defer_captured_collective_sync_env) != 0);
            }

            gpu_graph_collective_segmented_capture_allow.clear();
            const char *gpu_graph_collective_segmented_allow_env = std::getenv("LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED_CAPTURE_ALLOW");
            if (gpu_graph_collective_segmented_allow_env && *gpu_graph_collective_segmented_allow_env)
            {
                std::stringstream ss(gpu_graph_collective_segmented_allow_env);
                std::string token;
                while (std::getline(ss, token, ','))
                {
                    token.erase(0, token.find_first_not_of(" \t"));
                    token.erase(token.find_last_not_of(" \t") + 1);
                    if (!token.empty())
                    {
                        gpu_graph_collective_segmented_capture_allow.push_back(token);
                    }
                }
            }

            const char *gpu_graph_stream_only_env = std::getenv("LLAMINAR_GPU_GRAPH_STREAM_ONLY");
            if (gpu_graph_stream_only_env)
            {
                gpu_graph_stream_only = (std::atoi(gpu_graph_stream_only_env) != 0);
            }

            const char *gpu_graph_stream_only_default_env = std::getenv("LLAMINAR_GPU_GRAPH_STREAM_ONLY_DEFAULT");
            if (gpu_graph_stream_only_default_env)
            {
                gpu_graph_stream_only_default = (std::atoi(gpu_graph_stream_only_default_env) != 0);
            }


            const char *force_mpi_collective_ctx_env = std::getenv("LLAMINAR_FORCE_MPI_COLLECTIVE_CONTEXT");
            if (force_mpi_collective_ctx_env)
            {
                force_mpi_collective_context = (std::atoi(force_mpi_collective_ctx_env) != 0);
            }

            // Prefill graph capture configuration
            // Removing a diagnostic floor must restore the canonical ladder,
            // not retain the previous override in this configuration object.
            prefill_graph_min_seq = kDefaultPrefillGraphMinBucketSize;
            const char *prefill_graph_min_seq_env = std::getenv("LLAMINAR_PREFILL_GRAPH_MIN_SEQ");
            if (prefill_graph_min_seq_env)
            {
                prefill_graph_min_seq = std::atoi(prefill_graph_min_seq_env);
            }

            const char *prefill_graph_trace_env = std::getenv("LLAMINAR_PREFILL_GRAPH_TRACE");
            if (prefill_graph_trace_env)
            {
                prefill_graph_trace = (std::atoi(prefill_graph_trace_env) != 0);
            }

            const char *prefill_graph_buckets_env = std::getenv("LLAMINAR_PREFILL_GRAPH_BUCKETS");
            if (prefill_graph_buckets_env)
            {
                prefill_graph_buckets = (std::atoi(prefill_graph_buckets_env) != 0);
            }

            const char *prefill_graph_required_env = std::getenv("LLAMINAR_PREFILL_GRAPH_REQUIRED");
            if (prefill_graph_required_env)
            {
                prefill_graph_required = (std::atoi(prefill_graph_required_env) != 0);
            }
            else
            {
                prefill_graph_required = false;
            }

            prefill_graph_bucket_sizes = defaultPrefillGraphBucketSizes();
            const char *prefill_graph_bucket_sizes_env = std::getenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES");
            if (prefill_graph_bucket_sizes_env && *prefill_graph_bucket_sizes_env)
            {
                prefill_graph_bucket_sizes.clear();
                std::stringstream ss(prefill_graph_bucket_sizes_env);
                std::string token;
                while (std::getline(ss, token, ','))
                {
                    token.erase(0, token.find_first_not_of(" \t"));
                    const auto last = token.find_last_not_of(" \t");
                    if (last == std::string::npos)
                        continue;
                    token.erase(last + 1);

                    const int bucket = std::atoi(token.c_str());
                    if (bucket > 0)
                        prefill_graph_bucket_sizes.push_back(bucket);
                }
                std::sort(prefill_graph_bucket_sizes.begin(), prefill_graph_bucket_sizes.end());
                prefill_graph_bucket_sizes.erase(
                    std::unique(prefill_graph_bucket_sizes.begin(), prefill_graph_bucket_sizes.end()),
                    prefill_graph_bucket_sizes.end());
            }

            prefill_graph_max_cached_buckets =
                static_cast<int>(kDefaultPrefillGraphMaxCachedEntries);
            const char *prefill_graph_max_buckets_env = std::getenv("LLAMINAR_PREFILL_GRAPH_MAX_BUCKETS");
            prefill_graph_max_cached_buckets_explicit = prefill_graph_max_buckets_env != nullptr;
            if (prefill_graph_max_buckets_env)
            {
                prefill_graph_max_cached_buckets = std::max(0, std::atoi(prefill_graph_max_buckets_env));
            }

            const char *prefill_graph_pad_token_env = std::getenv("LLAMINAR_PREFILL_GRAPH_PAD_TOKEN_ID");
            if (prefill_graph_pad_token_env)
            {
                prefill_graph_pad_token_id = std::atoi(prefill_graph_pad_token_env);
            }

            // Model-level operation flags (embedding, lm_head)
            const char *embedding_env = std::getenv("LLAMINAR_EXEC_EMBEDDING");
            if (embedding_env)
                exec_embedding = (std::atoi(embedding_env) != 0);

            const char *lm_head_env = std::getenv("LLAMINAR_EXEC_LM_HEAD");
            if (lm_head_env)
                exec_lm_head = (std::atoi(lm_head_env) != 0);

            // Layer-level operation flags
            const char *rmsnorm_env = std::getenv("LLAMINAR_EXEC_RMSNORM");
            if (rmsnorm_env)
                exec_rmsnorm = (std::atoi(rmsnorm_env) != 0);

            const char *rope_env = std::getenv("LLAMINAR_EXEC_ROPE");
            if (rope_env)
                exec_rope = (std::atoi(rope_env) != 0);

            const char *attn_env = std::getenv("LLAMINAR_EXEC_ATTENTION");
            if (attn_env)
                exec_attention = (std::atoi(attn_env) != 0);

            const char *gemm_env = std::getenv("LLAMINAR_EXEC_GEMM");
            if (gemm_env)
                exec_gemm = (std::atoi(gemm_env) != 0);

            const char *swiglu_env = std::getenv("LLAMINAR_EXEC_SWIGLU");
            if (swiglu_env)
                exec_swiglu = (std::atoi(swiglu_env) != 0);

            const char *residual_env = std::getenv("LLAMINAR_EXEC_RESIDUAL");
            if (residual_env)
                exec_residual = (std::atoi(residual_env) != 0);

            // Device placement configuration
            const char *cpu_prefill_env = std::getenv("LLAMINAR_CPU_PREFILL_PARTICIPATE");
            if (cpu_prefill_env)
            {
                std::string val(cpu_prefill_env);
                cpu_prefill_participate = (val == "1" || val == "true");
            }

            // Stage tracing configuration
            const char *trace_stages_env = std::getenv("LLAMINAR_TRACE_STAGES");
            if (trace_stages_env)
                trace_stages = (std::atoi(trace_stages_env) != 0);

            const char *trace_shapes_env = std::getenv("LLAMINAR_TRACE_SHAPES");
            if (trace_shapes_env)
                trace_shapes = (std::atoi(trace_shapes_env) != 0);

            const char *trace_count_env = std::getenv("LLAMINAR_TRACE_SAMPLE_COUNT");
            if (trace_count_env)
                trace_sample_count = std::atoi(trace_count_env);

            const char *trace_filter_env = std::getenv("LLAMINAR_TRACE_FILTER");
            if (trace_filter_env)
                trace_filter = trace_filter_env;

            const char *trace_checksums_env = std::getenv("LLAMINAR_TRACE_CHECKSUMS");
            if (trace_checksums_env)
                trace_checksums = (std::atoi(trace_checksums_env) != 0);

            // NOTE: Legacy cascade logic removed (Dec 2025)
            // All exec_* flags now default to true. The cascade logic below was
            // for incremental migration - now that Graph is the primary path,
            // all stages are always enabled unless explicitly disabled for debugging.
        }


    SnapshotConfig::SnapshotConfig()
    {
            reload();
        }


    void SnapshotConfig::reload()
    {
            const char *enabled_env = std::getenv("LLAMINAR_SNAPSHOT_TENSOR_DUMP");
            if (enabled_env)
            {
                tensor_dump_enabled = (std::atoi(enabled_env) != 0);
            }

            const char *dir_env = std::getenv("LLAMINAR_SNAPSHOT_DUMP_DIR");
            if (dir_env)
            {
                dump_dir = dir_env;
            }

            const char *layers_env = std::getenv("LLAMINAR_SNAPSHOT_DUMP_LAYERS");
            if (layers_env)
            {
                std::string layers_str(layers_env);
                if (layers_str == "all")
                {
                    dump_all_layers = true;
                    dump_layers.clear();
                }
                else
                {
                    dump_all_layers = false;
                    dump_layers.clear();
                    std::istringstream iss(layers_str);
                    std::string token;
                    while (std::getline(iss, token, ','))
                    {
                        // Trim whitespace
                        token.erase(0, token.find_first_not_of(" \t"));
                        token.erase(token.find_last_not_of(" \t") + 1);
                        if (!token.empty())
                        {
                            dump_layers.insert(std::atoi(token.c_str()));
                        }
                    }
                }
            }

            const char *stages_env = std::getenv("LLAMINAR_SNAPSHOT_DUMP_STAGES");
            if (stages_env)
            {
                std::string stages_str(stages_env);
                if (stages_str == "all")
                {
                    dump_all_stages = true;
                    dump_stages.clear();
                }
                else
                {
                    dump_all_stages = false;
                    dump_stages.clear();
                    std::istringstream iss(stages_str);
                    std::string token;
                    while (std::getline(iss, token, ','))
                    {
                        // Trim whitespace
                        token.erase(0, token.find_first_not_of(" \t"));
                        token.erase(token.find_last_not_of(" \t") + 1);
                        if (!token.empty())
                        {
                            dump_stages.insert(token);
                        }
                    }
                }
            }

            const char *rank_env = std::getenv("LLAMINAR_SNAPSHOT_DUMP_RANK");
            if (rank_env)
            {
                dump_rank = std::atoi(rank_env);
            }
        }


    bool SnapshotConfig::shouldDumpLayer(int layer_idx) const
    {
            return dump_all_layers || dump_layers.count(layer_idx) > 0;
        }


    bool SnapshotConfig::shouldDumpStage(const std::string &stage_name) const
    {
            return dump_all_stages || dump_stages.count(stage_name) > 0;
        }


    bool SnapshotConfig::shouldDump(int layer_idx, const std::string &stage_name) const
    {
            if (!tensor_dump_enabled)
                return false;
            if (layer_idx >= 0 && !shouldDumpLayer(layer_idx))
                return false;
            return shouldDumpStage(stage_name);
        }


    void SnapshotConfig::parseSnapshotKey(const std::string &key, int &layer_idx, std::string &stage_name)
    {
            // Check for "layer<N>_" prefix
            if (key.substr(0, 5) == "layer")
            {
                size_t underscore = key.find('_');
                if (underscore != std::string::npos)
                {
                    layer_idx = std::atoi(key.substr(5, underscore - 5).c_str());
                    stage_name = key.substr(underscore + 1);
                    return;
                }
            }
            // No layer prefix - global stage
            layer_idx = -1;
            stage_name = key;
        }


    bool SnapshotConfig::shouldDumpKey(const std::string &key) const
    {
            if (!tensor_dump_enabled)
                return false;

            int layer_idx;
            std::string stage_name;
            parseSnapshotKey(key, layer_idx, stage_name);
            return shouldDump(layer_idx, stage_name);
        }


    bool SnapshotConfig::shouldDumpRank(int rank) const
    {
            return dump_rank == -1 || dump_rank == rank;
        }


    StageDumpConfig::StageDumpConfig()
    {
            reload();
        }


    void StageDumpConfig::reload()
    {
            const char *enabled_env = std::getenv("LLAMINAR_STAGE_DUMP_ENABLED");
            if (enabled_env)
            {
                enabled = (std::atoi(enabled_env) != 0);
            }

            const char *dir_env = std::getenv("LLAMINAR_STAGE_DUMP_DIR");
            if (dir_env)
            {
                dump_dir = dir_env;
            }

            const char *types_env = std::getenv("LLAMINAR_STAGE_DUMP_TYPES");
            if (types_env)
            {
                std::string types_str(types_env);
                if (types_str == "all")
                {
                    dump_all_types = true;
                    dump_types.clear();
                }
                else
                {
                    dump_all_types = false;
                    dump_types.clear();
                    std::istringstream iss(types_str);
                    std::string token;
                    while (std::getline(iss, token, ','))
                    {
                        token.erase(0, token.find_first_not_of(" \t"));
                        token.erase(token.find_last_not_of(" \t") + 1);
                        if (!token.empty())
                        {
                            dump_types.insert(token);
                        }
                    }
                }
            }

            const char *names_env = std::getenv("LLAMINAR_STAGE_DUMP_NAMES");
            if (names_env)
            {
                std::string names_str(names_env);
                if (names_str == "all")
                {
                    dump_all_names = true;
                    dump_names.clear();
                }
                else
                {
                    dump_all_names = false;
                    dump_names.clear();
                    std::istringstream iss(names_str);
                    std::string token;
                    while (std::getline(iss, token, ','))
                    {
                        token.erase(0, token.find_first_not_of(" \t"));
                        token.erase(token.find_last_not_of(" \t") + 1);
                        if (!token.empty())
                        {
                            dump_names.insert(token);
                        }
                    }
                }
            }

            const char *layers_env = std::getenv("LLAMINAR_STAGE_DUMP_LAYERS");
            if (layers_env)
            {
                std::string layers_str(layers_env);
                if (layers_str == "all")
                {
                    dump_all_layers = true;
                    dump_layers.clear();
                }
                else
                {
                    dump_all_layers = false;
                    dump_layers.clear();
                    std::istringstream iss(layers_str);
                    std::string token;
                    while (std::getline(iss, token, ','))
                    {
                        token.erase(0, token.find_first_not_of(" \t"));
                        token.erase(token.find_last_not_of(" \t") + 1);
                        if (!token.empty())
                        {
                            dump_layers.insert(std::atoi(token.c_str()));
                        }
                    }
                }
            }

            const char *iterations_env = std::getenv("LLAMINAR_STAGE_DUMP_ITERATION");
            if (iterations_env)
            {
                std::string iter_str(iterations_env);
                if (iter_str == "all")
                {
                    dump_all_iterations = true;
                    dump_iterations.clear();
                }
                else
                {
                    dump_all_iterations = false;
                    dump_iterations.clear();
                    std::istringstream iss(iter_str);
                    std::string token;
                    while (std::getline(iss, token, ','))
                    {
                        token.erase(0, token.find_first_not_of(" \t"));
                        token.erase(token.find_last_not_of(" \t") + 1);
                        if (!token.empty())
                        {
                            dump_iterations.insert(std::atoi(token.c_str()));
                        }
                    }
                }
            }

            const char *rank_env = std::getenv("LLAMINAR_STAGE_DUMP_RANK");
            if (rank_env)
            {
                dump_rank = std::atoi(rank_env);
            }

            const char *max_env = std::getenv("LLAMINAR_STAGE_DUMP_MAX");
            if (max_env)
            {
                max_dumps_per_type = std::atoi(max_env);
            }

            const char *inputs_env = std::getenv("LLAMINAR_STAGE_DUMP_INPUTS");
            if (inputs_env)
            {
                dump_inputs = (std::atoi(inputs_env) != 0);
            }

            const char *outputs_env = std::getenv("LLAMINAR_STAGE_DUMP_OUTPUTS");
            if (outputs_env)
            {
                dump_outputs = (std::atoi(outputs_env) != 0);
            }

            const char *weights_env = std::getenv("LLAMINAR_STAGE_DUMP_WEIGHTS");
            if (weights_env)
            {
                dump_weights = (std::atoi(weights_env) != 0);
            }

            const char *async_env = std::getenv("LLAMINAR_STAGE_DUMP_ASYNC");
            if (async_env)
            {
                async_dump = (std::atoi(async_env) != 0);
            }

            const char *async_threads_env = std::getenv("LLAMINAR_STAGE_DUMP_ASYNC_THREADS");
            if (async_threads_env)
            {
                async_threads = std::atoi(async_threads_env);
                if (async_threads < 1)
                    async_threads = 1;
                if (async_threads > 16)
                    async_threads = 16;
            }
        }


    bool StageDumpConfig::shouldDumpType(const std::string &type_name) const
    {
            return dump_all_types || dump_types.count(type_name) > 0;
        }


    bool StageDumpConfig::shouldDumpLayer(int layer_idx) const
    {
            if (layer_idx < 0)
                return true; // Non-layer stages always pass layer filter
            return dump_all_layers || dump_layers.count(layer_idx) > 0;
        }


    bool StageDumpConfig::shouldDumpIteration(int iteration) const
    {
            if (iteration < 0)
                return true; // Prefill always passes iteration filter
            return dump_all_iterations || dump_iterations.count(iteration) > 0;
        }


    bool StageDumpConfig::shouldDumpRank(int rank) const
    {
            return dump_rank == -1 || dump_rank == rank;
        }


    bool StageDumpConfig::shouldDumpName(const std::string &stage_name) const
    {
            if (dump_all_names)
                return true;

            // Substring matching: any filter string that appears in stage_name matches
            for (const auto &filter : dump_names)
            {
                if (stage_name.find(filter) != std::string::npos)
                    return true;
            }
            return false;
        }


    bool StageDumpConfig::shouldDump(const std::string &type_name, const std::string &stage_name,
                        int layer_idx, int iteration, int rank) const
    {
            if (!enabled)
                return false;
            return shouldDumpType(type_name) &&
                   shouldDumpName(stage_name) &&
                   shouldDumpLayer(layer_idx) &&
                   shouldDumpIteration(iteration) &&
                   shouldDumpRank(rank);
        }


    bool StageDumpConfig::shouldDump(const std::string &type_name, int layer_idx, int iteration, int rank) const
    {
            return shouldDump(type_name, "", layer_idx, iteration, rank);
        }


    MPILoggingConfig::MPILoggingConfig()
    {
            reload();
        }


    void MPILoggingConfig::reload()
    {
            const char *log_collectives_env = std::getenv("LLAMINAR_MPI_LOG_COLLECTIVES");
            if (log_collectives_env)
            {
                log_collectives = (std::atoi(log_collectives_env) != 0);
            }

            const char *log_timing_env = std::getenv("LLAMINAR_MPI_LOG_TIMING");
            if (log_timing_env)
            {
                log_timing = (std::atoi(log_timing_env) != 0);
            }

            const char *verify_checksums_env = std::getenv("LLAMINAR_MPI_VERIFY_CHECKSUMS");
            if (verify_checksums_env)
            {
                verify_checksums = (std::atoi(verify_checksums_env) != 0);
            }

            const char *recv_timeout_env = std::getenv("LLAMINAR_MPI_RECV_TIMEOUT_MS");
            if (recv_timeout_env)
            {
                recv_timeout_ms = std::atoi(recv_timeout_env);
            }
        }


    StageOutputPrintConfig::StageOutputPrintConfig()
    {
            reload();
        }


    void StageOutputPrintConfig::reload()
    {
            const char *enabled_env = std::getenv("LLAMINAR_STAGE_OUTPUT_PRINT");
            if (enabled_env)
            {
                enabled = (std::atoi(enabled_env) != 0);
            }

            const char *num_elements_env = std::getenv("LLAMINAR_STAGE_OUTPUT_PRINT_N");
            if (num_elements_env)
            {
                num_elements = std::atoi(num_elements_env);
                if (num_elements < 1)
                    num_elements = 1;
            }

            const char *num_rows_env = std::getenv("LLAMINAR_STAGE_OUTPUT_PRINT_ROWS");
            if (num_rows_env)
            {
                num_rows = std::atoi(num_rows_env);
                if (num_rows < 1)
                    num_rows = 1;
            }

            const char *stages_env = std::getenv("LLAMINAR_STAGE_OUTPUT_PRINT_STAGES");
            if (stages_env)
            {
                std::string stages_str(stages_env);
                std::stringstream ss(stages_str);
                std::string stage;
                while (std::getline(ss, stage, ','))
                {
                    // Trim whitespace and convert to lowercase
                    stage.erase(0, stage.find_first_not_of(" \t"));
                    stage.erase(stage.find_last_not_of(" \t") + 1);
                    std::transform(stage.begin(), stage.end(), stage.begin(), ::tolower);
                    if (!stage.empty())
                    {
                        stages.insert(stage);
                    }
                }
            }
        }


    bool StageOutputPrintConfig::shouldPrint(const std::string &stage_name) const
    {
            if (!enabled)
                return false;
            if (stages.empty())
                return true; // Print all stages if no filter specified

            // Convert stage name to lowercase for comparison
            std::string lower_name = stage_name;
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);

            // Check for substring match (e.g., "lm_head" matches "layer23_lm_head")
            for (const auto &pattern : stages)
            {
                if (lower_name.find(pattern) != std::string::npos)
                {
                    return true;
                }
            }
            return false;
        }


    ValidationConfig::ValidationConfig()
    {
            reload();
        }


    void ValidationConfig::reload()
    {
            // Auto-enable buffer validation when assertions are active
            // This is the default for Debug and Integration builds
#if LLAMINAR_ASSERTIONS_ACTIVE
            validate_buffers = true;
            validate_inputs = true; // Enable input validation in debug builds
            fail_on_nan = true;     // NaN/Inf is always a bug, fail by default
            fail_on_zero = true;    // All-zero OUTPUTS are almost always bugs
#endif

            // Environment variables can override the defaults
            const char *validate_env = std::getenv("LLAMINAR_VALIDATE_BUFFERS");
            if (validate_env)
            {
                validate_buffers = (std::atoi(validate_env) != 0);
            }

            const char *validate_inputs_env = std::getenv("LLAMINAR_VALIDATE_INPUTS");
            if (validate_inputs_env)
            {
                validate_inputs = (std::atoi(validate_inputs_env) != 0);
            }

            const char *fail_zero_env = std::getenv("LLAMINAR_FAIL_ON_ZERO");
            if (fail_zero_env)
            {
                fail_on_zero = (std::atoi(fail_zero_env) != 0);
            }

            const char *fail_nan_env = std::getenv("LLAMINAR_FAIL_ON_NAN");
            if (fail_nan_env)
            {
                fail_on_nan = (std::atoi(fail_nan_env) != 0);
            }

            const char *dump_env = std::getenv("LLAMINAR_DUMP_ON_FAILURE");
            if (dump_env)
            {
                dump_on_failure = (std::atoi(dump_env) != 0);
            }

            const char *sample_rows_env = std::getenv("LLAMINAR_VALIDATION_SAMPLE_ROWS");
            if (sample_rows_env)
            {
                sample_rows = std::atoi(sample_rows_env);
                if (sample_rows < 1)
                    sample_rows = 1;
            }

            const char *gpu_ptrs_env = std::getenv("LLAMINAR_VALIDATE_GPU_PTRS");
            if (gpu_ptrs_env)
            {
                validate_gpu_ptrs = (std::atoi(gpu_ptrs_env) != 0);
            }

            const char *sync_stage_env = std::getenv("LLAMINAR_SYNC_EACH_STAGE");
            if (sync_stage_env)
            {
                sync_each_stage = (std::atoi(sync_stage_env) != 0);
            }

            const char *sync_embed_env = std::getenv("LLAMINAR_SYNC_AFTER_EMBEDDING_STAGE");
            if (sync_embed_env)
            {
                sync_after_embedding_stage = (std::atoi(sync_embed_env) != 0);
            }

            const char *sync_local_tp_env = std::getenv("LLAMINAR_SYNC_LOCAL_TP_ALLREDUCE");
            if (sync_local_tp_env)
            {
                sync_local_tp_allreduce = (std::atoi(sync_local_tp_env) != 0);
            }

            const char *serialize_embed_env = std::getenv("LLAMINAR_SERIALIZE_EMBEDDING_STAGE");
            if (serialize_embed_env)
            {
                serialize_embedding_stage = (std::atoi(serialize_embed_env) != 0);
            }

            const char *serialize_rocm_gemm_env = std::getenv("LLAMINAR_SERIALIZE_ROCM_GEMM_STAGE");
            if (serialize_rocm_gemm_env)
            {
                serialize_rocm_gemm_stage = (std::atoi(serialize_rocm_gemm_env) != 0);
            }

            const char *strict_local_tp_stage_env = std::getenv("LLAMINAR_STRICT_LOCAL_TP_STAGE_BARRIER");
            if (strict_local_tp_stage_env)
            {
                strict_local_tp_stage_barrier = (std::atoi(strict_local_tp_stage_env) != 0);
            }

            const char *serialize_local_tp_launch_env = std::getenv("LLAMINAR_SERIALIZE_LOCAL_TP_ALLREDUCE_LAUNCH");
            if (serialize_local_tp_launch_env)
            {
                serialize_local_tp_allreduce_launch = (std::atoi(serialize_local_tp_launch_env) != 0);
            }

            const char *trace_local_tp_ptr_env = std::getenv("LLAMINAR_TRACE_LOCAL_TP_PTR");
            if (trace_local_tp_ptr_env && trace_local_tp_ptr_env[0] != '\0')
            {
                char *end_ptr = nullptr;
                const unsigned long long parsed = std::strtoull(trace_local_tp_ptr_env, &end_ptr, 0);
                if (end_ptr != trace_local_tp_ptr_env)
                {
                    trace_local_tp_pointer = true;
                    trace_local_tp_pointer_address = static_cast<uint64_t>(parsed);
                }
            }
        }


    StreamingEnv::StreamingEnv()
    {
            reload();
        }


    void StreamingEnv::reload()
    {
            // Reset to defaults first (enables proper re-reading when env vars are unset)
            enabled = false;
            memory_budget_mb = 0;
            prefetch_depth = 1;
            eviction_policy = "lru";
            verbose = false;

            const char *enabled_env = std::getenv("LLAMINAR_WEIGHT_STREAMING");
            if (enabled_env)
            {
                enabled = (std::atoi(enabled_env) != 0);
            }

            const char *memory_env = std::getenv("LLAMINAR_STREAM_MEMORY_MB");
            if (memory_env)
            {
                memory_budget_mb = static_cast<size_t>(std::atol(memory_env));
            }

            const char *prefetch_env = std::getenv("LLAMINAR_STREAM_PREFETCH_DEPTH");
            if (prefetch_env)
            {
                prefetch_depth = std::atoi(prefetch_env);
                if (prefetch_depth < 0)
                    prefetch_depth = 0;
            }

            const char *policy_env = std::getenv("LLAMINAR_STREAM_EVICTION_POLICY");
            if (policy_env)
            {
                std::string policy(policy_env);
                // Normalize to lowercase
                std::transform(policy.begin(), policy.end(), policy.begin(), ::tolower);
                // Validate policy
                if (policy == "lru" || policy == "fifo" || policy == "none")
                {
                    eviction_policy = policy;
                }
                // Invalid values keep the default "lru"
            }

            const char *verbose_env = std::getenv("LLAMINAR_STREAM_VERBOSE");
            if (verbose_env)
            {
                verbose = (std::atoi(verbose_env) != 0);
            }
        }


    void TransferTracingConfig::resetCounters() const
    {
            h2d_count.store(0, std::memory_order_relaxed);
            d2h_count.store(0, std::memory_order_relaxed);
            h2d_bytes.store(0, std::memory_order_relaxed);
            d2h_bytes.store(0, std::memory_order_relaxed);
        }


    void TransferTracingConfig::recordH2D(size_t bytes) const
    {
            h2d_count.fetch_add(1, std::memory_order_relaxed);
            h2d_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }


    void TransferTracingConfig::recordD2H(size_t bytes) const
    {
            d2h_count.fetch_add(1, std::memory_order_relaxed);
            d2h_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }


    TransferTracingConfig::TransferTracingConfig()
    {
            reload();
        }


    void TransferTracingConfig::reload()
    {
            enabled = false;
            include_stacktrace = false;
            throw_on_transfer = false;
            min_bytes = 0;
            only_d2h = false;

            const char *trace_env = std::getenv("LLAMINAR_TRACE_TRANSFERS");
            if (trace_env)
            {
                enabled = (std::atoi(trace_env) != 0);
            }

            const char *stack_env = std::getenv("LLAMINAR_TRACE_TRANSFERS_STACKTRACE");
            if (stack_env)
            {
                include_stacktrace = (std::atoi(stack_env) != 0);
            }

            const char *throw_env = std::getenv("LLAMINAR_TRACE_TRANSFERS_THROW");
            if (throw_env)
            {
                throw_on_transfer = (std::atoi(throw_env) != 0);
            }

            const char *min_env = std::getenv("LLAMINAR_TRACE_TRANSFERS_MIN_BYTES");
            if (min_env)
            {
                min_bytes = static_cast<size_t>(std::atoll(min_env));
            }

            const char *only_d2h_env = std::getenv("LLAMINAR_TRACE_TRANSFERS_ONLY_D2H");
            if (only_d2h_env)
            {
                only_d2h = (std::atoi(only_d2h_env) != 0);
            }
        }


    LoggerConfig::LoggerConfig()
    {
            reload();
        }


    void LoggerConfig::reload()
    {
            log_level.clear();
            buffer_lines = 0;

            const char *level_env = std::getenv("LLAMINAR_LOG_LEVEL");
            if (level_env && *level_env)
            {
                log_level = level_env;
            }

            const char *buffer_env = std::getenv("LLAMINAR_LOG_BUFFER_LINES");
            if (buffer_env)
            {
                int lines = std::atoi(buffer_env);
                if (lines > 0)
                {
                    buffer_lines = lines;
                }
            }
        }


    TopologyEnvConfig::TopologyEnvConfig()
    {
            reload();
        }


    void TopologyEnvConfig::reload()
    {
            cuda_visible_devices.clear();
            hip_visible_devices.clear();

            const char *cuda_visible = std::getenv("CUDA_VISIBLE_DEVICES");
            if (cuda_visible && *cuda_visible)
            {
                cuda_visible_devices = cuda_visible;
            }

            const char *hip_visible = std::getenv("HIP_VISIBLE_DEVICES");
            if (hip_visible && *hip_visible)
            {
                hip_visible_devices = hip_visible;
            }
        }


    BackendStartupConfig::BackendStartupConfig()
    {
            reload();
        }


    void BackendStartupConfig::reload()
    {
            force_cpu_only = readNonZeroInteger("LLAMINAR_FORCE_CPU_ONLY_STARTUP");
            skip_cuda = readNonZeroInteger("LLAMINAR_SKIP_CUDA_STARTUP");
            skip_rocm = readNonZeroInteger("LLAMINAR_SKIP_ROCM_STARTUP");
            const char *rocm_backing = std::getenv("HSA_USERPTR_FOR_PAGED_MEM");
            rocm_userptr_for_paged_mem = rocm_backing
                ? std::optional<std::string>{rocm_backing} : std::nullopt;
            const char *rocm_registration = std::getenv("HSA_USE_SVM");
            rocm_use_svm = rocm_registration
                ? std::optional<std::string>{rocm_registration} : std::nullopt;
        }


    bool BackendStartupConfig::acceleratorsEnabled() const noexcept
    {
            return !force_cpu_only;
        }


    bool BackendStartupConfig::cudaEnabled() const noexcept
    {
            return acceleratorsEnabled() && !skip_cuda;
        }


    bool BackendStartupConfig::rocmEnabled() const noexcept
    {
            return acceleratorsEnabled() && !skip_rocm;
        }


    bool BackendStartupConfig::readNonZeroInteger(const char *name)
    {
            const char *value = std::getenv(name);
            return value != nullptr && std::atoi(value) != 0;
        }


    MPIBootstrapEnvConfig::MPIBootstrapEnvConfig()
    {
            reload();
        }


    void MPIBootstrapEnvConfig::reload()
    {
            auto read_env = [](const char *name) -> std::string
            {
                const char *val = std::getenv(name);
                if (val && *val)
                {
                    return std::string(val);
                }
                return "";
            };

            ompi_comm_world_size = read_env("OMPI_COMM_WORLD_SIZE");
            ompi_comm_world_rank = read_env("OMPI_COMM_WORLD_RANK");
            pmi_size = read_env("PMI_SIZE");
            pmi_rank = read_env("PMI_RANK");
            slurm_ntasks = read_env("SLURM_NTASKS");
            slurm_procid = read_env("SLURM_PROCID");
            mpi_localrankid = read_env("MPI_LOCALRANKID");
            ompi_comm_world_local_rank = read_env("OMPI_COMM_WORLD_LOCAL_RANK");
            ompi_mca_btl_vader_single_copy_mechanism = read_env("OMPI_MCA_btl_vader_single_copy_mechanism");
            hwloc_components = read_env("HWLOC_COMPONENTS");
        }


    std::optional<std::string> MPIBootstrapEnvConfig::get(const char *name) const
    {
            const auto value = getRef(name);
            if (!value.empty())
            {
                return value;
            }
            return std::nullopt;
        }


    const std::string &MPIBootstrapEnvConfig::getRef(const char *name) const
    {
            if (std::strcmp(name, "OMPI_COMM_WORLD_SIZE") == 0)
                return ompi_comm_world_size;
            if (std::strcmp(name, "OMPI_COMM_WORLD_RANK") == 0)
                return ompi_comm_world_rank;
            if (std::strcmp(name, "PMI_SIZE") == 0)
                return pmi_size;
            if (std::strcmp(name, "PMI_RANK") == 0)
                return pmi_rank;
            if (std::strcmp(name, "SLURM_NTASKS") == 0)
                return slurm_ntasks;
            if (std::strcmp(name, "SLURM_PROCID") == 0)
                return slurm_procid;
            if (std::strcmp(name, "MPI_LOCALRANKID") == 0)
                return mpi_localrankid;
            if (std::strcmp(name, "OMPI_COMM_WORLD_LOCAL_RANK") == 0)
                return ompi_comm_world_local_rank;
            if (std::strcmp(name, "OMPI_MCA_btl_vader_single_copy_mechanism") == 0)
                return ompi_mca_btl_vader_single_copy_mechanism;
            if (std::strcmp(name, "HWLOC_COMPONENTS") == 0)
                return hwloc_components;
            static const std::string empty;
            return empty;
        }


    ROCmConfig::ROCmConfig()
    {
            reload();
        }


    void ROCmConfig::reload()
    {
            trace_coherence = false;
            trace_kernels = false;
            sync_after_kernel = false;
            fa_decode_num_splits_present = false;
            fa_decode_num_splits.reset();
            fa_decode_tpb.reset();
            fa_decode_via_prefill = false;
            fa_disable_native_kv = false;
            gdn_ptr_trace = false;
            gdn_sync = false;
            gemv_mode = "fp32";
            gemv_layout = "row";
            pack_vnni_only_host = false;
            vnni_prefill_grid_kpar = false;
            vnni_prefill_grid_kpar_splits = 0;
            vnni_prefill_cpt = 1;
            vnni_prefill_grid_kpar_kb = 0;
            vnni_prefill_variant = -1;
            vnni_prefill_grid_variant = -1;
            vnni_prefill_ffn_override = false;
            vnni_prefill_ffn_override_grid_kpar = -1;
            vnni_prefill_ffn_override_splits = 0;
            vnni_prefill_ffn_override_cpt = 0;
            vnni_prefill_ffn_override_variant = -1;
            vnni_prefill_ffn_override_kernel_body = 2;
            vnni_prefill_grid_swizzle = -1;
            vnni_prefill_ffn_override_grid_swizzle = 1;
            wide_tile_v3 = false;
            wide_tile_v7 = false;
            wide_tile_kt = 16;
            blockwise_v3_mt = -1;
            blockwise_v7_mt = -1;
            blockwise_v3_unroll = -1;
            blockwise_v7_unroll = -1;
            blockwise_force_v3 = false;
            blockwise_force_v7 = false;
            blockwise_quant_variant = 0;
            native_quantised_mt = -1;
            native_quantised_unroll = -1;
            native_quantised_min_blocks = -1;
            native_quantised_force_n64 = false;
            native_quantised_force_n128 = false;
            native_quantised_full_tiles = -1;
            native_quantised_gemv_kb = -1;
            native_quantised_gemv_target_waves = -1;
            native_quantised_disable_generated = false;
            ratio_prefill_variant = -1;
            ratio_prefill_kb = 0;
            ratio_prefill_linear_variant = -1;
            ratio_prefill_linear_kb = 0;
            ratio_prefill_iq4_variant = -1;
            ratio_prefill_iq4_kb = 0;
            concurrent_prefill = true;
            concurrent_decode = false;
            gdn_concurrent_decode = true;
            moe_grouped_decode = true;
            moe_grouped_decode_router = true;
            moe_router_q8 = true;
            moe_router_kpart_decode = false;
            moe_router_kparts = 8;
            moe_router_wave_topk = true;
            moe_reuse_router_q8_hidden = true;
            moe_prefill_gateup_tile_m = -1;
            moe_prefill_gateup_tile_n = -1;
            moe_prefill_down_tile_m = -1;
            moe_prefill_down_tile_n = -1;
            moe_device_routed_decode = true;
            topk_smallk_partial_blocks = 0;
            repack_slots = 3;
            repack_budget_mb = 512;
            repack_streams = 3;

            const char *trace_coh_env = std::getenv("LLAMINAR_ROCM_TRACE_COHERENCE");
            if (trace_coh_env)
            {
                trace_coherence = (std::atoi(trace_coh_env) != 0);
            }

            const char *trace_kern_env = std::getenv("LLAMINAR_ROCM_TRACE_KERNELS");
            if (trace_kern_env)
            {
                trace_kernels = (std::atoi(trace_kern_env) != 0);
            }

            const char *sync_env = std::getenv("LLAMINAR_ROCM_SYNC_AFTER_KERNEL");
            if (sync_env)
            {
                sync_after_kernel = (std::atoi(sync_env) != 0);
            }

            const char *fa_decode_splits_env = std::getenv("LLAMINAR_ROCM_FA_DECODE_NUM_SPLITS");
            fa_decode_num_splits_present = fa_decode_splits_env != nullptr;
            if (fa_decode_splits_env && *fa_decode_splits_env)
            {
                fa_decode_num_splits = std::atoi(fa_decode_splits_env);
            }

            const char *fa_decode_tpb_env = std::getenv("LLAMINAR_ROCM_FA_DECODE_TPB");
            if (fa_decode_tpb_env && *fa_decode_tpb_env)
            {
                fa_decode_tpb = std::atoi(fa_decode_tpb_env);
            }

            const char *fa_decode_via_prefill_env = std::getenv("LLAMINAR_ROCM_FA_DECODE_VIA_PREFILL");
            fa_decode_via_prefill = fa_decode_via_prefill_env && std::atoi(fa_decode_via_prefill_env) != 0;

            const char *fa_disable_native_kv_env = std::getenv("LLAMINAR_ROCM_FA_DISABLE_NATIVE_KV");
            fa_disable_native_kv = fa_disable_native_kv_env && std::atoi(fa_disable_native_kv_env) != 0;

            gdn_ptr_trace = std::getenv("LLAMINAR_ROCM_GDN_PTR_TRACE") != nullptr;
            gdn_sync = std::getenv("LLAMINAR_ROCM_GDN_SYNC") != nullptr;

            const char *gemv_env = std::getenv("LLAMINAR_ROCM_GEMV_MODE");
            if (gemv_env)
            {
                gemv_mode = gemv_env;
                std::transform(gemv_mode.begin(), gemv_mode.end(), gemv_mode.begin(),
                               [](unsigned char c)
                               { return static_cast<char>(std::tolower(c)); });
            }

            const char *gemv_layout_env = std::getenv("LLAMINAR_ROCM_GEMV_LAYOUT");
            if (gemv_layout_env)
            {
                gemv_layout = gemv_layout_env;
                std::transform(gemv_layout.begin(), gemv_layout.end(), gemv_layout.begin(),
                               [](unsigned char c)
                               { return static_cast<char>(std::tolower(c)); });
            }

            const char *pack_vnni_only_env = std::getenv("LLAMINAR_ROCM_PACK_VNNI_ONLY");
            if (pack_vnni_only_env)
            {
                pack_vnni_only_host = (std::atoi(pack_vnni_only_env) != 0);
            }

            const char *vnni_prefill_grid_kpar_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR");
            if (vnni_prefill_grid_kpar_env)
            {
                vnni_prefill_grid_kpar = (std::atoi(vnni_prefill_grid_kpar_env) != 0);
            }

            const char *vnni_prefill_grid_kpar_splits_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR_SPLITS");
            if (vnni_prefill_grid_kpar_splits_env)
            {
                vnni_prefill_grid_kpar_splits = std::clamp(std::atoi(vnni_prefill_grid_kpar_splits_env), 0, 32);
            }

            const char *vnni_prefill_cpt_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_CPT");
            if (vnni_prefill_cpt_env)
            {
                const int requested_cpt = std::atoi(vnni_prefill_cpt_env);
                if (requested_cpt == 1 || requested_cpt == 2 || requested_cpt == 4)
                {
                    vnni_prefill_cpt = requested_cpt;
                }
            }

            const char *vnni_prefill_grid_kpar_kb_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_GRID_KPAR_KB");
            if (vnni_prefill_grid_kpar_kb_env)
            {
                vnni_prefill_grid_kpar_kb = std::clamp(std::atoi(vnni_prefill_grid_kpar_kb_env), 0, 128);
            }

            const char *vnni_prefill_variant_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_VARIANT");
            if (vnni_prefill_variant_env)
            {
                vnni_prefill_variant = std::clamp(std::atoi(vnni_prefill_variant_env), -1, 3);
            }

            const char *vnni_prefill_grid_variant_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_GRID_VARIANT");
            if (vnni_prefill_grid_variant_env)
            {
                vnni_prefill_grid_variant = std::clamp(std::atoi(vnni_prefill_grid_variant_env), -1, 3);
            }

            const char *vnni_prefill_ffn_override_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE");
            if (vnni_prefill_ffn_override_env)
            {
                vnni_prefill_ffn_override = (std::atoi(vnni_prefill_ffn_override_env) != 0);
            }

            const char *vnni_prefill_ffn_override_grid_kpar_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_GRID_KPAR");
            if (vnni_prefill_ffn_override_grid_kpar_env)
            {
                vnni_prefill_ffn_override_grid_kpar = std::clamp(std::atoi(vnni_prefill_ffn_override_grid_kpar_env), -1, 1);
            }

            const char *vnni_prefill_ffn_override_splits_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_SPLITS");
            if (vnni_prefill_ffn_override_splits_env)
            {
                vnni_prefill_ffn_override_splits = std::clamp(std::atoi(vnni_prefill_ffn_override_splits_env), 0, 32);
            }

            const char *vnni_prefill_ffn_override_cpt_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_CPT");
            if (vnni_prefill_ffn_override_cpt_env)
            {
                const int requested_cpt = std::atoi(vnni_prefill_ffn_override_cpt_env);
                if (requested_cpt == 0 || requested_cpt == 1 || requested_cpt == 2 || requested_cpt == 4)
                {
                    vnni_prefill_ffn_override_cpt = requested_cpt;
                }
            }

            const char *vnni_prefill_ffn_override_variant_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_VARIANT");
            if (vnni_prefill_ffn_override_variant_env)
            {
                vnni_prefill_ffn_override_variant = std::clamp(std::atoi(vnni_prefill_ffn_override_variant_env), -1, 3);
            }

            const char *vnni_prefill_ffn_override_kernel_body_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_KERNEL_BODY");
            if (vnni_prefill_ffn_override_kernel_body_env)
            {
                vnni_prefill_ffn_override_kernel_body = std::clamp(std::atoi(vnni_prefill_ffn_override_kernel_body_env), 0, 2);
            }

            const char *vnni_prefill_grid_swizzle_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_GRID_SWIZZLE");
            if (vnni_prefill_grid_swizzle_env)
            {
                vnni_prefill_grid_swizzle = std::clamp(std::atoi(vnni_prefill_grid_swizzle_env), -1, 1);
            }

            const char *vnni_prefill_ffn_override_grid_swizzle_env = std::getenv("LLAMINAR_ROCM_VNNI_PREFILL_FFN_OVERRIDE_GRID_SWIZZLE");
            if (vnni_prefill_ffn_override_grid_swizzle_env)
            {
                vnni_prefill_ffn_override_grid_swizzle = std::clamp(std::atoi(vnni_prefill_ffn_override_grid_swizzle_env), -1, 1);
            }

            const char *wide_tile_v3_env = std::getenv("LLAMINAR_ROCM_WIDE_TILE_V3");
            if (wide_tile_v3_env)
            {
                wide_tile_v3 = (std::atoi(wide_tile_v3_env) != 0);
            }

            const char *wide_tile_v7_env = std::getenv("LLAMINAR_ROCM_WIDE_TILE_V7");
            if (wide_tile_v7_env)
            {
                wide_tile_v7 = (std::atoi(wide_tile_v7_env) != 0);
            }

            const char *wide_tile_kt_env = std::getenv("LLAMINAR_ROCM_WIDE_TILE_KT");
            if (wide_tile_kt_env)
            {
                const int kt = std::atoi(wide_tile_kt_env);
                if (kt == 4 || kt == 8 || kt == 16)
                {
                    wide_tile_kt = kt;
                }
            }

            const char *bw_v3_mt_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_V3_MT");
            if (bw_v3_mt_env)
            {
                blockwise_v3_mt = std::atoi(bw_v3_mt_env);
            }

            const char *bw_v7_mt_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_V7_MT");
            if (bw_v7_mt_env)
            {
                blockwise_v7_mt = std::atoi(bw_v7_mt_env);
            }

            const char *bw_v3_unroll_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_V3_UNROLL");
            if (bw_v3_unroll_env)
            {
                blockwise_v3_unroll = std::clamp(std::atoi(bw_v3_unroll_env), -1, 4);
            }

            const char *bw_v7_unroll_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_V7_UNROLL");
            if (bw_v7_unroll_env)
            {
                blockwise_v7_unroll = std::clamp(std::atoi(bw_v7_unroll_env), -1, 4);
            }

            const char *bw_force_v3_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_FORCE_V3");
            if (bw_force_v3_env)
            {
                blockwise_force_v3 = (std::atoi(bw_force_v3_env) != 0);
            }

            const char *bw_force_v7_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_FORCE_V7");
            if (bw_force_v7_env)
            {
                blockwise_force_v7 = (std::atoi(bw_force_v7_env) != 0);
            }

            const char *bw_quant_var_env = std::getenv("LLAMINAR_ROCM_BLOCKWISE_QUANT_VARIANT");
            if (bw_quant_var_env)
            {
                blockwise_quant_variant = std::clamp(std::atoi(bw_quant_var_env), 0, 5);
            }

            const char *native_quantised_mt_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_MT");
            if (native_quantised_mt_env)
            {
                native_quantised_mt = std::atoi(native_quantised_mt_env);
            }

            const char *native_quantised_unroll_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_UNROLL");
            if (native_quantised_unroll_env)
            {
                native_quantised_unroll = std::clamp(std::atoi(native_quantised_unroll_env), -1, 8);
            }

            const char *native_quantised_min_blocks_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_MIN_BLOCKS");
            if (native_quantised_min_blocks_env)
            {
                native_quantised_min_blocks = std::clamp(std::atoi(native_quantised_min_blocks_env), -1, 3);
            }

            const char *native_quantised_force_n64_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_FORCE_N64");
            if (native_quantised_force_n64_env)
            {
                native_quantised_force_n64 = (std::atoi(native_quantised_force_n64_env) != 0);
            }

            const char *native_quantised_force_n128_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_FORCE_N128");
            if (native_quantised_force_n128_env)
            {
                native_quantised_force_n128 = (std::atoi(native_quantised_force_n128_env) != 0);
            }

            const char *native_quantised_full_tiles_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_FULL_TILES");
            if (native_quantised_full_tiles_env)
            {
                native_quantised_full_tiles = std::clamp(std::atoi(native_quantised_full_tiles_env), -1, 1);
            }

            const char *native_quantised_gemv_kb_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_KB");
            if (native_quantised_gemv_kb_env)
            {
                native_quantised_gemv_kb = std::clamp(std::atoi(native_quantised_gemv_kb_env), -1, 64);
            }

            const char *native_quantised_gemv_target_waves_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_TARGET_WAVES");
            if (native_quantised_gemv_target_waves_env)
            {
                native_quantised_gemv_target_waves = std::clamp(std::atoi(native_quantised_gemv_target_waves_env), -1, 64);
            }

            const char *native_quantised_disable_generated_env = std::getenv("LLAMINAR_ROCM_NATIVE_QUANTISED_DISABLE_GENERATED");
            if (native_quantised_disable_generated_env)
            {
                native_quantised_disable_generated = (std::atoi(native_quantised_disable_generated_env) != 0);
            }

            const char *ratio_prefill_variant_env = std::getenv("LLAMINAR_ROCM_RATIO_PREFILL_VARIANT");
            if (ratio_prefill_variant_env)
            {
                ratio_prefill_variant = std::clamp(std::atoi(ratio_prefill_variant_env), -1, 3);
            }

            const char *ratio_prefill_kb_env = std::getenv("LLAMINAR_ROCM_RATIO_PREFILL_KB");
            if (ratio_prefill_kb_env)
            {
                ratio_prefill_kb = std::clamp(std::atoi(ratio_prefill_kb_env), 0, 32);
            }

            const char *ratio_prefill_linear_variant_env = std::getenv("LLAMINAR_ROCM_RATIO_PREFILL_LINEAR_VARIANT");
            if (ratio_prefill_linear_variant_env)
            {
                ratio_prefill_linear_variant = std::clamp(std::atoi(ratio_prefill_linear_variant_env), -1, 3);
            }

            const char *ratio_prefill_linear_kb_env = std::getenv("LLAMINAR_ROCM_RATIO_PREFILL_LINEAR_KB");
            if (ratio_prefill_linear_kb_env)
            {
                ratio_prefill_linear_kb = std::clamp(std::atoi(ratio_prefill_linear_kb_env), 0, 32);
            }

            const char *ratio_prefill_iq4_variant_env = std::getenv("LLAMINAR_ROCM_RATIO_PREFILL_IQ4_VARIANT");
            if (ratio_prefill_iq4_variant_env)
            {
                ratio_prefill_iq4_variant = std::clamp(std::atoi(ratio_prefill_iq4_variant_env), -1, 3);
            }

            const char *ratio_prefill_iq4_kb_env = std::getenv("LLAMINAR_ROCM_RATIO_PREFILL_IQ4_KB");
            if (ratio_prefill_iq4_kb_env)
            {
                ratio_prefill_iq4_kb = std::clamp(std::atoi(ratio_prefill_iq4_kb_env), 0, 32);
            }

            const char *concurrent_prefill_env = std::getenv("LLAMINAR_ROCM_CONCURRENT_PREFILL");
            if (concurrent_prefill_env)
            {
                concurrent_prefill = (std::atoi(concurrent_prefill_env) != 0);
            }

            const char *concurrent_decode_env = std::getenv("LLAMINAR_ROCM_CONCURRENT_DECODE");
            if (concurrent_decode_env)
            {
                concurrent_decode = (std::atoi(concurrent_decode_env) != 0);
            }

            const char *gdn_concurrent_decode_env = std::getenv("LLAMINAR_ROCM_GDN_CONCURRENT_DECODE");
            if (gdn_concurrent_decode_env)
            {
                gdn_concurrent_decode = (std::atoi(gdn_concurrent_decode_env) != 0);
            }


            const char *moe_grouped_decode_env = std::getenv("LLAMINAR_ROCM_MOE_GROUPED_DECODE");
            if (moe_grouped_decode_env)
            {
                moe_grouped_decode = (std::atoi(moe_grouped_decode_env) != 0);
            }

            const char *moe_grouped_decode_router_env = std::getenv("LLAMINAR_ROCM_MOE_GROUPED_DECODE_ROUTER");
            if (moe_grouped_decode_router_env)
            {
                moe_grouped_decode_router = (std::atoi(moe_grouped_decode_router_env) != 0);
            }

            const char *moe_router_q8_env = std::getenv("LLAMINAR_ROCM_MOE_ROUTER_Q8");
            if (moe_router_q8_env)
            {
                moe_router_q8 = (std::atoi(moe_router_q8_env) != 0);
            }

            const char *moe_router_kpart_decode_env = std::getenv("LLAMINAR_ROCM_MOE_ROUTER_KPART_DECODE");
            if (moe_router_kpart_decode_env)
            {
                moe_router_kpart_decode = (std::atoi(moe_router_kpart_decode_env) != 0);
            }
            const char *moe_router_kparts_env = std::getenv("LLAMINAR_ROCM_MOE_ROUTER_KPARTS");
            if (moe_router_kparts_env)
            {
                const int requested = std::atoi(moe_router_kparts_env);
                if (requested == 2 || requested == 4 || requested == 8 || requested == 16)
                {
                    moe_router_kparts = requested;
                }
            }

            const char *moe_router_wave_topk_env = std::getenv("LLAMINAR_ROCM_MOE_ROUTER_WAVE_TOPK");
            if (moe_router_wave_topk_env)
            {
                moe_router_wave_topk = (std::atoi(moe_router_wave_topk_env) != 0);
            }

            const char *moe_reuse_router_q8_hidden_env = std::getenv("LLAMINAR_ROCM_MOE_REUSE_ROUTER_Q8_HIDDEN");
            if (moe_reuse_router_q8_hidden_env)
            {
                moe_reuse_router_q8_hidden = (std::atoi(moe_reuse_router_q8_hidden_env) != 0);
            }

            const auto read_moe_prefill_tile = [](const char *name, int default_value)
            {
                const char *value = std::getenv(name);
                return value ? std::atoi(value) : default_value;
            };
            moe_prefill_gateup_tile_m = read_moe_prefill_tile(
                "LLAMINAR_ROCM_MOE_PREFILL_GATEUP_TILE_M", -1);
            moe_prefill_gateup_tile_n = read_moe_prefill_tile(
                "LLAMINAR_ROCM_MOE_PREFILL_GATEUP_TILE_N", -1);
            moe_prefill_down_tile_m = read_moe_prefill_tile(
                "LLAMINAR_ROCM_MOE_PREFILL_DOWN_TILE_M", -1);
            moe_prefill_down_tile_n = read_moe_prefill_tile(
                "LLAMINAR_ROCM_MOE_PREFILL_DOWN_TILE_N", -1);

            const char *deterministic_env = std::getenv("LLAMINAR_DETERMINISTIC");
            if (deterministic_env && std::atoi(deterministic_env) != 0)
            {
                concurrent_prefill = false;
                concurrent_decode = false;
                gdn_concurrent_decode = false;
                moe_router_kpart_decode = false;
                moe_router_wave_topk = false;
                moe_grouped_decode_router = false;
            }

            const char *moe_device_routed_decode_env = std::getenv("LLAMINAR_ROCM_MOE_DEVICE_ROUTED_DECODE");
            if (moe_device_routed_decode_env)
            {
                moe_device_routed_decode = (std::atoi(moe_device_routed_decode_env) != 0);
            }

            const char *topk_partial_blocks_env = std::getenv("LLAMINAR_ROCM_TOPK_SMALLK_PARTIAL_BLOCKS");
            if (topk_partial_blocks_env)
            {
                const int requested = std::atoi(topk_partial_blocks_env);
                if (requested == 0 || requested == 16 || requested == 32 ||
                    requested == 64 || requested == 128)
                {
                    topk_smallk_partial_blocks = requested;
                }
            }

            const char *repack_slots_env = std::getenv("LLAMINAR_ROCM_REPACK_SLOTS");
            if (repack_slots_env)
            {
                repack_slots = std::clamp(std::atoi(repack_slots_env), 1, 8);
            }

            const char *repack_budget_env = std::getenv("LLAMINAR_GPU_LOAD_STAGING_MB");
            if (!repack_budget_env)
            {
                repack_budget_env = std::getenv("LLAMINAR_ROCM_REPACK_BUDGET_MB");
            }
            if (repack_budget_env)
            {
                repack_budget_mb = std::max(0, std::atoi(repack_budget_env));
            }

            const char *repack_streams_env = std::getenv("LLAMINAR_ROCM_REPACK_STREAMS");
            if (repack_streams_env)
            {
                repack_streams = std::clamp(std::atoi(repack_streams_env), 1, 8);
            }
        }


    HybridQ16Config::HybridQ16Config()
    {
            reload();
        }


    void HybridQ16Config::reload()
    {
            trace = false;
            const char *trace_env = std::getenv("LLAMINAR_HYBRIDQ16_TRACE");
            if (trace_env)
            {
                trace = (std::atoi(trace_env) != 0);
            }
        }


    CPUVNNIConfig::CPUVNNIConfig()
    {
            reload();
        }


    void CPUVNNIConfig::reload()
    {
            auto readInt = [](const char *name) -> int
            {
                const char *v = std::getenv(name);
                return v ? std::atoi(v) : 0;
            };
            n_block_chunks = readInt("LLAMINAR_CPU_VNNI_N_BLOCK_CHUNKS");
            k_tile_blocks = readInt("LLAMINAR_CPU_VNNI_K_TILE_BLOCKS");
            m_unroll = readInt("LLAMINAR_CPU_VNNI_M_UNROLL");
            k_tiles = readInt("LLAMINAR_CPU_VNNI_K_TILES");
            min_bpr_k_parallel = readInt("LLAMINAR_CPU_VNNI_MIN_BPR_K_PARALLEL");
        }


    const char *DebugEnv::envValue(const char *name)
    {
            return name ? std::getenv(name) : nullptr;
        }


    std::string DebugEnv::normalizedEnvValue(const char *value)
    {
            if (!value)
                return {};
            std::string normalized(value);
            normalized.erase(normalized.begin(), std::find_if(normalized.begin(), normalized.end(), [](unsigned char ch)
                                                              { return !std::isspace(ch); }));
            normalized.erase(std::find_if(normalized.rbegin(), normalized.rend(), [](unsigned char ch)
                                          { return !std::isspace(ch); })
                                 .base(),
                             normalized.end());
            std::transform(normalized.begin(), normalized.end(), normalized.begin(), [](unsigned char ch)
                           { return static_cast<char>(std::tolower(ch)); });
            return normalized;
        }


    bool DebugEnv::isTruthyEnvValue(const char *value)
    {
            const std::string normalized = normalizedEnvValue(value);
            if (!normalized.empty() &&
                std::all_of(normalized.begin(), normalized.end(), [](unsigned char ch)
                            { return std::isdigit(ch) != 0; }))
            {
                return std::atoi(normalized.c_str()) != 0;
            }
            return normalized == "1" || normalized == "true" || normalized == "on" || normalized == "yes";
        }


    bool DebugEnv::isFalseyEnvValue(const char *value)
    {
            const std::string normalized = normalizedEnvValue(value);
            return normalized.empty() || normalized == "0" || normalized == "false" || normalized == "off" || normalized == "no";
        }


    bool DebugEnv::isTruthyEnv(const char *name)
    {
            return isTruthyEnvValue(envValue(name));
        }


    bool DebugEnv::isFalseyEnv(const char *name)
    {
            return isFalseyEnvValue(envValue(name));
        }


    void DebugEnv::reloadMoEExpertOverlayEnv()
    {
            moe_expert_overlay.dense_transfer = isTruthyEnvValue(std::getenv("LLAMINAR_MOE_EP_DENSE_TRANSFER"));
            moe_expert_overlay.trace = isTruthyEnvValue(std::getenv("LLAMINAR_MOE_EP_TRACE"));
            moe_expert_overlay.dump_placement = isTruthyEnvValue(std::getenv("LLAMINAR_MOE_EP_DUMP_PLACEMENT"));
            moe_expert_overlay.transfer_trace = isTruthyEnvValue(std::getenv("LLAMINAR_MOE_EP_TRANSFER_TRACE"));

            moe_expert_overlay.profile_csv_enabled = false;
            moe_expert_overlay.profile_csv_path = "/tmp/llaminar_moe_ep_profile.csv";
            const char *csv = std::getenv("LLAMINAR_MOE_EP_PROFILE_CSV");
            if (!csv || isFalseyEnvValue(csv))
                return;
            moe_expert_overlay.profile_csv_enabled = true;
            if (!isTruthyEnvValue(csv))
                moe_expert_overlay.profile_csv_path = csv;
        }


    DebugEnv::DebugEnv()
    {
            const char *tp_env = std::getenv("LLAMINAR_TP_TIMING");
            tp_timing = tp_env && std::string(tp_env) == "1";
            const char *skip_ar = std::getenv("LLAMINAR_SKIP_ALLREDUCE");
            skip_allreduce = skip_ar && std::string(skip_ar) == "1";
            tp_collective_contract_trace = isTruthyEnvValue(std::getenv("LLAMINAR_TP_COLLECTIVE_CONTRACT_TRACE"));
            const char *stl_env = std::getenv("LLAMINAR_GPU_STAGE_TIMING");
            gpu_stage_timing = isTruthyEnvValue(stl_env);
            const char *stl_detail = std::getenv("LLAMINAR_GPU_STAGE_TIMING_DETAIL");
            gpu_stage_timing_detail = stl_detail && std::string(stl_detail) == "1";
            if (gpu_stage_timing_detail)
                gpu_stage_timing = true;
            const char *ar_prec = std::getenv("LLAMINAR_ALLREDUCE_PRECISION");
            allreduce_precision = ar_prec ? ar_prec : kDefaultAllreducePrecision;
            allreduce_fp16_min_elements = kDefaultAllreduceFP16MinimumElements;
            if (const char *ar_fp16_min = std::getenv("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS"))
                allreduce_fp16_min_elements = static_cast<size_t>(std::max(0, std::atoi(ar_fp16_min)));
            const char *collect_timeout = std::getenv("LLAMINAR_TP_COLLECT_TIMEOUT_MS");
            if (collect_timeout)
                tp_collect_timeout_ms = std::atoi(collect_timeout);
            const char *weight_trace = std::getenv("LLAMINAR_WEIGHT_LIFECYCLE_TRACE");
            weight_lifecycle_trace = weight_trace && std::string(weight_trace) == "1";
            vram_trace = isTruthyEnvValue(std::getenv("LLAMINAR_VRAM_TRACE"));
            vram_bom = isTruthyEnvValue(std::getenv("LLAMINAR_VRAM_BOM"));
            const char *coh_audit = std::getenv("LLAMINAR_COHERENCE_AUDIT");
            coherence_audit = coh_audit && std::string(coh_audit) == "1";
            const char *act_rot = std::getenv("LLAMINAR_ACTIVATION_ROTATION");
            if (act_rot && std::string(act_rot) == "0")
                activation_rotation = false;
            const char *rot_bdim = std::getenv("LLAMINAR_ROTATION_BLOCK_DIM");
            if (rot_bdim)
                rotation_block_dim = std::atoi(rot_bdim);
            const char *kv_rot = std::getenv("LLAMINAR_KV_ROTATION");
            if (kv_rot && std::string(kv_rot) == "0")
                kv_rotation = false;
            // MoE rebalancing
            const char *moe_reb = std::getenv("LLAMINAR_MOE_REBALANCE");
            if (moe_reb)
                moe_rebalance.mode = moe_reb;
            const char *moe_reb_win = std::getenv("LLAMINAR_MOE_REBALANCE_WINDOW");
            if (moe_reb_win)
                moe_rebalance.window_size = std::atoi(moe_reb_win);
            const char *moe_reb_max_win = std::getenv("LLAMINAR_MOE_REBALANCE_MAX_WINDOW");
            if (moe_reb_max_win)
                moe_rebalance.max_window_size = std::atoi(moe_reb_max_win);
            const char *moe_reb_growth = std::getenv("LLAMINAR_MOE_REBALANCE_WINDOW_GROWTH");
            if (moe_reb_growth)
                moe_rebalance.window_growth_factor = std::atof(moe_reb_growth);
            if (const char *moe_dynamic_threshold =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_IMBALANCE_THRESHOLD_PERMILLE"))
                moe_rebalance.dynamic_imbalance_threshold_per_mille =
                    std::max(0, std::atoi(moe_dynamic_threshold));
            if (const char *moe_dynamic_improvement =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MIN_IMPROVEMENT_PERMILLE"))
                moe_rebalance.dynamic_min_improvement_per_mille =
                    std::max(0, std::atoi(moe_dynamic_improvement));
            if (const char *moe_dynamic_swaps =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MAX_SWAPS_PER_LAYER"))
                moe_rebalance.dynamic_max_swaps_per_layer =
                    std::max(0, std::atoi(moe_dynamic_swaps));
            if (const char *moe_dynamic_entries =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MAX_PLAN_ENTRIES_PER_WAVE"))
                moe_rebalance.dynamic_max_plan_entries_per_wave =
                    std::max(0, std::atoi(moe_dynamic_entries));
            if (const char *moe_dynamic_min_activations =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MIN_WINDOW_ACTIVATIONS"))
            {
                char *end = nullptr;
                const unsigned long long parsed =
                    std::strtoull(moe_dynamic_min_activations, &end, 10);
                if (end != moe_dynamic_min_activations)
                    moe_rebalance.dynamic_min_window_activations =
                        static_cast<uint64_t>(parsed);
            }
            const char *moe_reb_replicas = std::getenv("LLAMINAR_MOE_REBALANCE_REPLICAS");
            if (moe_reb_replicas)
                moe_rebalance.max_replicas = std::atoi(moe_reb_replicas);
            const char *moe_gpu_cache = std::getenv("LLAMINAR_MOE_GPU_EXPERT_CACHE");
            if (!moe_gpu_cache)
                moe_gpu_cache = std::getenv("LLAMINAR_MOE_GPU_EXPERT_CACHE_PER_LAYER");
            if (moe_gpu_cache)
                moe_rebalance.gpu_cache_experts_per_layer = std::atoi(moe_gpu_cache);
            if (const char *moe_wave = std::getenv("LLAMINAR_MOE_GPU_DIRECT_TRANSFER_WAVE_EXPERTS"))
                moe_rebalance.gpu_direct_transfer_wave_experts = std::max(1, std::atoi(moe_wave));
            if (const char *moe_buffers = std::getenv("LLAMINAR_MOE_GPU_DIRECT_TRANSFER_BUFFERS"))
                moe_rebalance.gpu_direct_transfer_buffers = std::max(1, std::atoi(moe_buffers));
            if (const char *moe_maintenance_graph = std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_GRAPH"))
                moe_rebalance.device_rebalance_maintenance_graph =
                    (std::atoi(moe_maintenance_graph) != 0);
            if (const char *moe_legacy_collective_transfer =
                    std::getenv("LLAMINAR_MOE_ALLOW_LEGACY_COLLECTIVE_REBALANCE_TRANSFER"))
                moe_rebalance.allow_legacy_collective_rebalance_transfer =
                    (std::atoi(moe_legacy_collective_transfer) != 0);
            if (const char *moe_payload_sideband =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_PAYLOAD_SIDEBAND"))
                moe_rebalance.device_rebalance_payload_sideband =
                    (std::atoi(moe_payload_sideband) != 0);
            if (const char *moe_layer_wave = std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_LAYER_WAVE"))
                moe_rebalance.device_rebalance_layer_wave_count =
                    std::max(0, std::atoi(moe_layer_wave));
            if (const char *moe_payload_slots =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_COMPACT_PAYLOAD_SLOTS"))
                moe_rebalance.device_rebalance_compact_payload_slots =
                    std::max(1, std::atoi(moe_payload_slots));
            if (const char *moe_decode_apply_poll =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_DECODE_APPLY_POLL"))
                moe_rebalance.device_rebalance_decode_apply_poll =
                    (std::atoi(moe_decode_apply_poll) != 0);
            if (const char *moe_maintenance_slack =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_SLACK_TOKENS"))
                moe_rebalance.device_rebalance_maintenance_slack_tokens =
                    std::max(0, std::atoi(moe_maintenance_slack));
            if (const char *moe_maintenance_period =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_MAINTENANCE_PERIOD_TOKENS"))
                moe_rebalance.device_rebalance_min_maintenance_period_tokens =
                    std::max(0, std::atoi(moe_maintenance_period));
            if (const char *moe_initial_maintenance_period =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_INITIAL_MAINTENANCE_PERIOD_TOKENS"))
                moe_rebalance.device_rebalance_initial_maintenance_period_tokens =
                    std::max(0, std::atoi(moe_initial_maintenance_period));
            if (const char *moe_no_work_backoff =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_NO_WORK_BACKOFF_PERIODS"))
                moe_rebalance.device_rebalance_no_work_backoff_periods =
                    std::max(0, std::atoi(moe_no_work_backoff));
            if (const char *moe_load_stats = std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_LOAD_STATS"))
                moe_rebalance.device_rebalance_collect_load_stats =
                    (std::atoi(moe_load_stats) != 0);
            if (const char *moe_min_improvement =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT"))
                moe_rebalance.device_rebalance_min_load_spread_improvement =
                    std::max(0, std::atoi(moe_min_improvement));
            if (const char *moe_min_improvement_divisor =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR"))
                moe_rebalance.device_rebalance_min_load_spread_improvement_divisor =
                    std::max(0, std::atoi(moe_min_improvement_divisor));
            if (const char *moe_min_wave_improvement =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_WAVE_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT"))
                moe_rebalance.device_rebalance_min_wave_spread_improvement_per_payload_slot =
                    std::max(0, std::atoi(moe_min_wave_improvement));
            if (const char *moe_min_foreign_rows =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT"))
                moe_rebalance
                    .device_rebalance_min_foreign_rows_per_critical_path_payload_slot =
                    std::max(0, std::atoi(moe_min_foreign_rows));
            if (const char *moe_min_router_improvement =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_ROUTER_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT"))
                moe_rebalance.device_rebalance_min_router_spread_improvement_per_payload_slot =
                    std::max(0, std::atoi(moe_min_router_improvement));
            if (const char *moe_max_post_spread =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MAX_POST_WAVE_LOAD_SPREAD_PERMILLE"))
                moe_rebalance.device_rebalance_max_post_wave_load_spread_per_mille =
                    std::max(0, std::atoi(moe_max_post_spread));
            const char *moe_reb_release_ctor = std::getenv("LLAMINAR_MOE_RELEASE_RAW_WEIGHTS");
            if (moe_reb_release_ctor)
                moe_rebalance.release_raw_weights = (std::atoi(moe_reb_release_ctor) != 0);
            reloadMoEExpertOverlayEnv();
        }


    void DebugEnv::reload()
    {
            presence.reload();
            runtime_debug.reload();
            const char *tp_env = std::getenv("LLAMINAR_TP_TIMING");
            tp_timing = tp_env && std::string(tp_env) == "1";
            const char *skip_ar = std::getenv("LLAMINAR_SKIP_ALLREDUCE");
            skip_allreduce = skip_ar && std::string(skip_ar) == "1";
            tp_collective_contract_trace = isTruthyEnvValue(std::getenv("LLAMINAR_TP_COLLECTIVE_CONTRACT_TRACE"));
            const char *stl_env = std::getenv("LLAMINAR_GPU_STAGE_TIMING");
            gpu_stage_timing = isTruthyEnvValue(stl_env);
            const char *stl_detail = std::getenv("LLAMINAR_GPU_STAGE_TIMING_DETAIL");
            gpu_stage_timing_detail = stl_detail && std::string(stl_detail) == "1";
            if (gpu_stage_timing_detail)
                gpu_stage_timing = true;
            const char *ar_prec = std::getenv("LLAMINAR_ALLREDUCE_PRECISION");
            allreduce_precision = ar_prec ? ar_prec : kDefaultAllreducePrecision;
            allreduce_fp16_min_elements = kDefaultAllreduceFP16MinimumElements;
            if (const char *ar_fp16_min = std::getenv("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS"))
                allreduce_fp16_min_elements = static_cast<size_t>(std::max(0, std::atoi(ar_fp16_min)));
            const char *collect_timeout = std::getenv("LLAMINAR_TP_COLLECT_TIMEOUT_MS");
            if (collect_timeout)
                tp_collect_timeout_ms = std::atoi(collect_timeout);
            const char *weight_trace = std::getenv("LLAMINAR_WEIGHT_LIFECYCLE_TRACE");
            weight_lifecycle_trace = weight_trace && std::string(weight_trace) == "1";
            vram_trace = isTruthyEnvValue(std::getenv("LLAMINAR_VRAM_TRACE"));
            vram_bom = isTruthyEnvValue(std::getenv("LLAMINAR_VRAM_BOM"));
            const char *coh_audit = std::getenv("LLAMINAR_COHERENCE_AUDIT");
            coherence_audit = coh_audit && std::string(coh_audit) == "1";
            activation_rotation = true; // default on
            const char *act_rot = std::getenv("LLAMINAR_ACTIVATION_ROTATION");
            if (act_rot && std::string(act_rot) == "0")
                activation_rotation = false;
            const char *rot_bdim = std::getenv("LLAMINAR_ROTATION_BLOCK_DIM");
            if (rot_bdim)
                rotation_block_dim = std::atoi(rot_bdim);
            kv_rotation = true; // default on
            const char *kv_rot = std::getenv("LLAMINAR_KV_ROTATION");
            if (kv_rot && std::string(kv_rot) == "0")
                kv_rotation = false;
            // MoE rebalancing
            moe_rebalance.mode = "dynamic";
            const char *moe_reb = std::getenv("LLAMINAR_MOE_REBALANCE");
            if (moe_reb)
                moe_rebalance.mode = moe_reb;
            moe_rebalance.window_size = 256;
            const char *moe_reb_win = std::getenv("LLAMINAR_MOE_REBALANCE_WINDOW");
            if (moe_reb_win)
                moe_rebalance.window_size = std::atoi(moe_reb_win);
            moe_rebalance.max_window_size = 4096;
            const char *moe_reb_max_win = std::getenv("LLAMINAR_MOE_REBALANCE_MAX_WINDOW");
            if (moe_reb_max_win)
                moe_rebalance.max_window_size = std::atoi(moe_reb_max_win);
            moe_rebalance.window_growth_factor = 1.5f;
            const char *moe_reb_growth = std::getenv("LLAMINAR_MOE_REBALANCE_WINDOW_GROWTH");
            if (moe_reb_growth)
                moe_rebalance.window_growth_factor = std::atof(moe_reb_growth);
            moe_rebalance.dynamic_imbalance_threshold_per_mille =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicImbalanceThresholdPerMille);
            if (const char *moe_dynamic_threshold =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_IMBALANCE_THRESHOLD_PERMILLE"))
                moe_rebalance.dynamic_imbalance_threshold_per_mille =
                    std::max(0, std::atoi(moe_dynamic_threshold));
            moe_rebalance.dynamic_min_improvement_per_mille =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille);
            if (const char *moe_dynamic_improvement =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MIN_IMPROVEMENT_PERMILLE"))
                moe_rebalance.dynamic_min_improvement_per_mille =
                    std::max(0, std::atoi(moe_dynamic_improvement));
            moe_rebalance.dynamic_max_swaps_per_layer =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer);
            if (const char *moe_dynamic_swaps =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MAX_SWAPS_PER_LAYER"))
                moe_rebalance.dynamic_max_swaps_per_layer =
                    std::max(0, std::atoi(moe_dynamic_swaps));
            moe_rebalance.dynamic_max_plan_entries_per_wave =
                static_cast<int>(moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave);
            if (const char *moe_dynamic_entries =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MAX_PLAN_ENTRIES_PER_WAVE"))
                moe_rebalance.dynamic_max_plan_entries_per_wave =
                    std::max(0, std::atoi(moe_dynamic_entries));
            moe_rebalance.dynamic_min_window_activations =
                moe_rebalance_policy::kDefaultDynamicMinWindowActivations;
            if (const char *moe_dynamic_min_activations =
                    std::getenv("LLAMINAR_MOE_DYNAMIC_MIN_WINDOW_ACTIVATIONS"))
            {
                char *end = nullptr;
                const unsigned long long parsed =
                    std::strtoull(moe_dynamic_min_activations, &end, 10);
                if (end != moe_dynamic_min_activations)
                    moe_rebalance.dynamic_min_window_activations =
                        static_cast<uint64_t>(parsed);
            }
            moe_rebalance.max_replicas = 0;
            const char *moe_reb_replicas = std::getenv("LLAMINAR_MOE_REBALANCE_REPLICAS");
            if (moe_reb_replicas)
                moe_rebalance.max_replicas = std::atoi(moe_reb_replicas);
            moe_rebalance.gpu_cache_experts_per_layer = 0;
            const char *moe_gpu_cache = std::getenv("LLAMINAR_MOE_GPU_EXPERT_CACHE");
            if (!moe_gpu_cache)
                moe_gpu_cache = std::getenv("LLAMINAR_MOE_GPU_EXPERT_CACHE_PER_LAYER");
            if (moe_gpu_cache)
                moe_rebalance.gpu_cache_experts_per_layer = std::atoi(moe_gpu_cache);
            moe_rebalance.gpu_direct_transfer_wave_experts = 2;
            if (const char *moe_wave = std::getenv("LLAMINAR_MOE_GPU_DIRECT_TRANSFER_WAVE_EXPERTS"))
                moe_rebalance.gpu_direct_transfer_wave_experts = std::max(1, std::atoi(moe_wave));
            moe_rebalance.gpu_direct_transfer_buffers = 2;
            if (const char *moe_buffers = std::getenv("LLAMINAR_MOE_GPU_DIRECT_TRANSFER_BUFFERS"))
                moe_rebalance.gpu_direct_transfer_buffers = std::max(1, std::atoi(moe_buffers));
            moe_rebalance.device_rebalance_maintenance_graph = true;
            if (const char *moe_maintenance_graph = std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_GRAPH"))
                moe_rebalance.device_rebalance_maintenance_graph =
                    (std::atoi(moe_maintenance_graph) != 0);
            moe_rebalance.allow_legacy_collective_rebalance_transfer = false;
            if (const char *moe_legacy_collective_transfer =
                    std::getenv("LLAMINAR_MOE_ALLOW_LEGACY_COLLECTIVE_REBALANCE_TRANSFER"))
                moe_rebalance.allow_legacy_collective_rebalance_transfer =
                    (std::atoi(moe_legacy_collective_transfer) != 0);
            moe_rebalance.device_rebalance_payload_sideband = false;
            if (const char *moe_payload_sideband =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_PAYLOAD_SIDEBAND"))
                moe_rebalance.device_rebalance_payload_sideband =
                    (std::atoi(moe_payload_sideband) != 0);
            moe_rebalance.device_rebalance_layer_wave_count = 4;
            if (const char *moe_layer_wave = std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_LAYER_WAVE"))
                moe_rebalance.device_rebalance_layer_wave_count =
                    std::max(0, std::atoi(moe_layer_wave));
            moe_rebalance.device_rebalance_compact_payload_slots = 1;
            if (const char *moe_payload_slots =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_COMPACT_PAYLOAD_SLOTS"))
                moe_rebalance.device_rebalance_compact_payload_slots =
                    std::max(1, std::atoi(moe_payload_slots));
            moe_rebalance.device_rebalance_decode_apply_poll = false;
            if (const char *moe_decode_apply_poll =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_DECODE_APPLY_POLL"))
                moe_rebalance.device_rebalance_decode_apply_poll =
                    (std::atoi(moe_decode_apply_poll) != 0);
            moe_rebalance.device_rebalance_maintenance_slack_tokens = 1;
            if (const char *moe_maintenance_slack =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_SLACK_TOKENS"))
                moe_rebalance.device_rebalance_maintenance_slack_tokens =
                    std::max(0, std::atoi(moe_maintenance_slack));
            moe_rebalance.device_rebalance_min_maintenance_period_tokens = 512;
            if (const char *moe_maintenance_period =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_MAINTENANCE_PERIOD_TOKENS"))
                moe_rebalance.device_rebalance_min_maintenance_period_tokens =
                    std::max(0, std::atoi(moe_maintenance_period));
            moe_rebalance.device_rebalance_initial_maintenance_period_tokens = 321;
            if (const char *moe_initial_maintenance_period =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_INITIAL_MAINTENANCE_PERIOD_TOKENS"))
                moe_rebalance.device_rebalance_initial_maintenance_period_tokens =
                    std::max(0, std::atoi(moe_initial_maintenance_period));
            moe_rebalance.device_rebalance_no_work_backoff_periods = 1;
            if (const char *moe_no_work_backoff =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_NO_WORK_BACKOFF_PERIODS"))
                moe_rebalance.device_rebalance_no_work_backoff_periods =
                    std::max(0, std::atoi(moe_no_work_backoff));
            moe_rebalance.device_rebalance_collect_load_stats = false;
            if (const char *moe_load_stats = std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_LOAD_STATS"))
                moe_rebalance.device_rebalance_collect_load_stats =
                    (std::atoi(moe_load_stats) != 0);
            moe_rebalance.device_rebalance_min_load_spread_improvement = 0;
            if (const char *moe_min_improvement =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT"))
                moe_rebalance.device_rebalance_min_load_spread_improvement =
                    std::max(0, std::atoi(moe_min_improvement));
            moe_rebalance.device_rebalance_min_load_spread_improvement_divisor =
                static_cast<int>(
                    moe_rebalance_policy::kDefaultDeviceMinLoadSpreadImprovementDivisor);
            if (const char *moe_min_improvement_divisor =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR"))
                moe_rebalance.device_rebalance_min_load_spread_improvement_divisor =
                    std::max(0, std::atoi(moe_min_improvement_divisor));
            moe_rebalance.device_rebalance_min_wave_spread_improvement_per_payload_slot = 256;
            if (const char *moe_min_wave_improvement =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_WAVE_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT"))
                moe_rebalance.device_rebalance_min_wave_spread_improvement_per_payload_slot =
                    std::max(0, std::atoi(moe_min_wave_improvement));
            moe_rebalance
                .device_rebalance_min_foreign_rows_per_critical_path_payload_slot = 0;
            if (const char *moe_min_foreign_rows =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT"))
                moe_rebalance
                    .device_rebalance_min_foreign_rows_per_critical_path_payload_slot =
                    std::max(0, std::atoi(moe_min_foreign_rows));
            moe_rebalance.device_rebalance_min_router_spread_improvement_per_payload_slot = 128;
            if (const char *moe_min_router_improvement =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_ROUTER_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT"))
                moe_rebalance.device_rebalance_min_router_spread_improvement_per_payload_slot =
                    std::max(0, std::atoi(moe_min_router_improvement));
            moe_rebalance.device_rebalance_max_post_wave_load_spread_per_mille = 100;
            if (const char *moe_max_post_spread =
                    std::getenv("LLAMINAR_MOE_DEVICE_REBALANCE_MAX_POST_WAVE_LOAD_SPREAD_PERMILLE"))
                moe_rebalance.device_rebalance_max_post_wave_load_spread_per_mille =
                    std::max(0, std::atoi(moe_max_post_spread));
            moe_rebalance.release_raw_weights = true;
            const char *moe_reb_release = std::getenv("LLAMINAR_MOE_RELEASE_RAW_WEIGHTS");
            if (moe_reb_release)
                moe_rebalance.release_raw_weights = (std::atoi(moe_reb_release) != 0);
            reloadMoEExpertOverlayEnv();
            gemm.reload();
            profile.reload();
            rmsnorm.reload();
            attention.reload();
            q16_attention_dump.reload();
            execution.reload();
            snapshot.reload();
            stage_dump.reload();
            mpi_logging.reload();
            stage_output_print.reload();
            validation.reload();
            streaming.reload();
            hybrid_q16.reload();
            rocm.reload();
            transfer_tracing.reload();
            logger.reload();
            topology.reload();
            backend_startup.reload();
            mpi_bootstrap.reload();
        }


    DebugEnv &mutableDebugEnv()
    {
        static DebugEnv env;
        return env;
    }


    const DebugEnv &debugEnv()
    {
        return mutableDebugEnv();
    }


    bool qfnRetainedM1HCFFNEnabled(bool qualified_domain)
    {
        static const std::optional<bool> selected = []() -> std::optional<bool> {
            const char *value = std::getenv("LLAMINAR_QFN_RETAINED_M1_HC_FFN_CANDIDATE");
            if (!value) return std::nullopt;
            if (std::strcmp(value, "0") == 0) return false;
            if (std::strcmp(value, "1") == 0) return true;
            throw std::invalid_argument("LLAMINAR_QFN_RETAINED_M1_HC_FFN_CANDIDATE requires 0 or 1");
        }();
        return selected.value_or(qualified_domain);
    }


    bool qfnCUDAMappedRetainedM1HCFFNCandidate()
    {
        static const bool enabled = [] {
            const char *value = std::getenv("LLAMINAR_QFN_CUDA_MAPPED_RETAINED_M1_HC_FFN_CANDIDATE");
            if (!value || std::strcmp(value, "1") == 0) return true;
            if (std::strcmp(value, "0") == 0) return false;
            throw std::invalid_argument("LLAMINAR_QFN_CUDA_MAPPED_RETAINED_M1_HC_FFN_CANDIDATE requires 0 or 1");
        }();
        return enabled;
    }


    bool qfnROCmMappedRetainedM1HCFFNCandidate()
    {
        static const bool enabled = [] {
            const char *value = std::getenv("LLAMINAR_QFN_ROCM_MAPPED_RETAINED_M1_HC_FFN_CANDIDATE");
            if (!value || std::strcmp(value, "1") == 0) return true;
            if (std::strcmp(value, "0") == 0) return false;
            throw std::invalid_argument("LLAMINAR_QFN_ROCM_MAPPED_RETAINED_M1_HC_FFN_CANDIDATE requires 0 or 1");
        }();
        return enabled;
    }


} // namespace llaminar2
