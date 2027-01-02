/**
 * @file ImmutableRowTableAdmissionWire.cpp
 * @brief Authenticate bounded setup-only table candidate metadata with no payload reads.
 *
 * Version20 binds allocator physical backing alongside the common arena assignment
 * and GPU intermediate tiling. Earlier frames cannot restore that combined geometry.
 * Version17 introduced independent local-hot intent and cannot silently
 * supply SSD defaults. Predictor head ownership remains beside resolved arithmetic and
 * the original attention schedule. Unknown values reject before narrowing; reloadable debug
 * state is never consulted when restoring an admitted remote provision.
 * Sender frames serialize and authenticate within readiness consensus before
 * any table metadata payload collective begins.
 */
#include "ImmutableRowTableAdmissionWire.h"
#include "ImmutableRowTableDescription.h"
#include "MemoryPlanner.h"
#include <limits>
#include <bit>
#include <cmath>
#include <array>
#include <stdexcept>
#include <type_traits>
namespace llaminar2
{
namespace
{
    // v21 adds per-GPU owner graph-object sizes after the GPU resources; a v20
    // frame lacks them and is rejected rather than reinterpreted. v23 adds the
    // conversations that an arena keeps (ActivationGraphMemoryGeometry::prefix_slots).
    constexpr std::uint32_t Magic = 0x4e475231u, Version = 23;
    /** @brief Which source geometry a frame carries for its execution provision. */
    enum class ProvisionArm : std::uint32_t { Absent = 0, GPULayout = 1, HostTable = 2 };
    /** @brief Exact typed QFN layout words carried by this schema, without native padding. */
    constexpr std::array QfnLayoutWords{
        &Qwen4ExpMemoryGeometry::residual_width,
        &Qwen4ExpMemoryGeometry::terminal_head_width,
        &Qwen4ExpMemoryGeometry::residual_branches,
        &Qwen4ExpMemoryGeometry::residual_gate_rank,
        &Qwen4ExpMemoryGeometry::indexer_query_heads,
        &Qwen4ExpMemoryGeometry::indexer_key_heads,
        &Qwen4ExpMemoryGeometry::indexer_head_dimension,
        &Qwen4ExpMemoryGeometry::compression_ratio,
        &Qwen4ExpMemoryGeometry::selected_token_budget,
        &Qwen4ExpMemoryGeometry::maximum_selected_tokens,
        &Qwen4ExpMemoryGeometry::ple_decoder_layer,
        &Qwen4ExpMemoryGeometry::ple_heads,
        &Qwen4ExpMemoryGeometry::ple_row_elements,
        &Qwen4ExpMemoryGeometry::ple_convolution_kernel,
        &Qwen4ExpMemoryGeometry::ple_convolution_dilation,
        &Qwen4ExpMemoryGeometry::ple_convolution_history,
        &Qwen4ExpMemoryGeometry::ple_hash_history_tokens,
        &Qwen4ExpMemoryGeometry::ple_table_gguf_type,
    };

/** @brief Encode one unsigned scalar in explicit little-endian order. */
template<class T> void append(std::vector<std::uint8_t> &out,T value)
{
    static_assert(std::is_unsigned_v<T>);
    for(std::size_t i=0;i<sizeof(T);++i) out.push_back(static_cast<std::uint8_t>(value>>(i*8u)));
}
/** @brief One framed immutable sender segment with checked scalar extraction. */
class Reader
{
public:
    /** @brief Retain only the caller-owned exact wire bytes for this synchronous parse. */
    explicit Reader(std::span<const std::uint8_t> bytes):bytes_(bytes){}
    /** @return One authenticated scalar, failing before any out-of-bounds access. */
    template<class T> T read()
    {
        static_assert(std::is_unsigned_v<T>);
        if(sizeof(T)>bytes_.size()-position_) throw std::invalid_argument("Ngram admission wire is truncated");
        T value=0;
        for(std::size_t i=0;i<sizeof(T);++i) value|=static_cast<T>(bytes_[position_++])<<(i*8u);
        return value;
    }
    /** @return Bytes left in this sender's exact frame. */
    std::size_t remaining() const noexcept{return bytes_.size()-position_;}
private:
    std::span<const std::uint8_t> bytes_;std::size_t position_=0;
};
/** @return Checked fixed wire count, independent of native size_t width. */
std::uint32_t count(std::size_t n)
{
    if(n>std::numeric_limits<std::uint32_t>::max()) throw std::overflow_error("Ngram admission wire count overflows");
    return static_cast<std::uint32_t>(n);
}
/** @brief Encode only an empty or exact SHA256 identity, never a process address or caller limits. */
void hashIdentity(std::vector<std::uint8_t>& out,const std::string& hash){
    if(!hash.empty()&&(hash.size()!=64||!std::all_of(hash.begin(),hash.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');})))
        throw std::invalid_argument("CPU service wire requires an exact immutable source identity");
    append(out,count(hash.size()));for(const unsigned char c:hash)append(out,static_cast<std::uint8_t>(c));
}
/** @return One checked fixed source digest; no native metadata query occurs here. */
std::string hashIdentity(Reader& in){
    const auto count=in.read<std::uint32_t>();if((count!=0&&count!=64)||count>in.remaining())throw std::invalid_argument("CPU service wire identity is truncated/invalid");
    std::string result;result.reserve(count);for(std::uint32_t i=0;i<count;++i){const auto c=in.read<std::uint8_t>();if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))throw std::invalid_argument("CPU service wire digest contains invalid characters");result.push_back(c);}return result;
}
/** @return A representable physical capacity, never a truncating conversion. */
std::size_t size(Reader &reader)
{
    const auto value=reader.read<std::uint64_t>();
    if(value>std::numeric_limits<std::size_t>::max()) throw std::overflow_error("Ngram admission wire capacity exceeds size_t");
    return static_cast<std::size_t>(value);
}
/** @brief Encode an exact observed physical allocator, including its sender rank. */
void resource(std::vector<std::uint8_t> &out,const PhysicalMemoryResource &r)
{
    if(!r.valid()||r.world_rank<0) throw std::invalid_argument("Ngram wire requires an exact observed resource");
    append(out,static_cast<std::uint32_t>(r.world_rank));append(out,static_cast<std::uint32_t>(r.device.type));
    append(out,static_cast<std::uint32_t>(r.device.ordinal));append(out,static_cast<std::uint64_t>(r.total_bytes));
    append(out,static_cast<std::uint64_t>(r.admission_available_bytes));
    append(out,static_cast<std::uint32_t>(r.backing));append(out,static_cast<std::uint64_t>(r.pool_available_bytes));
}
/** @return Exact resource authenticated to the actual communicator sender. */
PhysicalMemoryResource resource(Reader &in,int rank)
{
    const auto wire_rank=in.read<std::uint32_t>();const auto type=in.read<std::uint32_t>();const auto ordinal=in.read<std::uint32_t>();
    if(rank<0||wire_rank!=static_cast<std::uint32_t>(rank)||ordinal>static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Ngram admission wire contains a foreign or invalid allocator identity");
    if(type!=static_cast<std::uint32_t>(DeviceType::CPU) && type!=static_cast<std::uint32_t>(DeviceType::CUDA) &&
        type!=static_cast<std::uint32_t>(DeviceType::ROCm))
        throw std::invalid_argument("Ngram admission wire device type is unknown");
    PhysicalMemoryResource r{rank,DeviceId{static_cast<DeviceType>(type),static_cast<int>(ordinal)},size(in),size(in)};
    const auto backing=in.read<std::uint32_t>();
    if(backing>std::numeric_limits<std::uint8_t>::max()) throw std::invalid_argument("Ngram admission wire backing is unknown");
    r.backing=physicalMemoryBackingFromWire(static_cast<std::uint8_t>(backing));r.pool_available_bytes=size(in);
    if(!r.valid()) throw std::invalid_argument("Ngram admission wire contains an invalid physical resource");
    return r;
}
/** @brief Preserve one declaration endpoint without inventing capacity observations. */
void participant(std::vector<std::uint8_t> &out,const AdaptiveGPUCacheParticipant &p)
{
    append(out,static_cast<std::uint32_t>(p.world_rank));append(out,static_cast<std::uint32_t>(p.backend));append(out,static_cast<std::uint32_t>(p.ordinal));
}
/** @return Exact sender-local storage endpoint, checked before any native API. */
AdaptiveGPUCacheParticipant participant(Reader &in,int rank)
{
    const auto r=in.read<std::uint32_t>(),b=in.read<std::uint32_t>(),o=in.read<std::uint32_t>();
    if(r!=static_cast<std::uint32_t>(rank) || o>static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
       (b!=static_cast<std::uint32_t>(DeviceType::CUDA) && b!=static_cast<std::uint32_t>(DeviceType::ROCm)))
        throw std::invalid_argument("GPU cache declaration wire contains a foreign/unknown endpoint");
    return {rank,static_cast<DeviceType>(b),static_cast<int>(o)};
}
/** @brief Encode exact typed owner lines; the canonical builder owns their interpretation. */
void plan(std::vector<std::uint8_t> &out,const PhysicalMemoryPlan &p)
{
    append(out,count(p.resources().size()));
    for(const auto &bom:p.resources())
    {
        resource(out,bom.resource());
        for(std::size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i)
        {
            const auto owner=PhysicalMemoryBOM::ownerAt(i);
            append(out,static_cast<std::uint64_t>(bom.bytes(owner)));
            append(out,static_cast<std::uint64_t>(bom.alreadyResidentBytes(owner)));
        }
    }
}
/** @return Canonical immutable plan rebuilt from exact owner lines, with overflow checks. */
PhysicalMemoryPlan plan(Reader &in,int rank)
{
    const auto n=in.read<std::uint32_t>();
    constexpr auto record=28u+16u*PhysicalMemoryBOM::ownerCount();
    if(n>in.remaining()/record) throw std::invalid_argument("Ngram admission wire plan count exceeds its frame");
    PhysicalMemoryPlanBuilder builder;
    for(std::uint32_t j=0;j<n;++j)
    {
        const auto r=resource(in,rank);PhysicalMemoryBOMBuilder bom(r);
        for(std::size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i)
        {
            const auto planned=size(in),resident=size(in);
            bom.add(PhysicalMemoryBOM::ownerAt(i),planned,resident);
        }
        builder.add(bom.build());
    }
    return builder.build();
}
}
std::vector<std::uint8_t> serializeImmutableRowTableAdmissionRequests(
    std::span<const ImmutableRowTableAdmissionRequest> requests)
{
    if(requests.size()>1u) throw std::invalid_argument("One rank may author only one PLE storage request");
    std::vector<std::uint8_t> out;
    append(out,Magic);append(out,Version);append(out,count(PhysicalMemoryBOM::ownerCount()));append(out,count(requests.size()));
    for(const auto &request:requests)
    {
        if (request.input.fixedHeadPipeline())
            throw std::invalid_argument("Fixed PLE pipeline placement remains on its original rank and cannot enter the cross-rank admission wire");
        request.requested.validate();
        append(out,static_cast<std::uint32_t>(request.requested.storage));
        append(out,static_cast<std::uint32_t>(request.requested.distribution));
        append(out,static_cast<std::uint64_t>(request.requested.window_bytes));
        append(out,static_cast<std::uint64_t>(request.requested.window_count));
        const auto &a=request.requested.host_adaptive;
        append(out,a.maximum_cache_rows);append(out,static_cast<std::uint64_t>(a.cache_physical_byte_limit));
        append(out,a.policy.aging_accesses);append(out,a.policy.protected_numerator);append(out,a.policy.protected_denominator);
        const auto &g=request.requested.gpu_adaptive;
        append(out,static_cast<std::uint32_t>(g.source_backing));
        append(out,g.maximum_gpu_cache_rows);append(out,static_cast<std::uint64_t>(g.gpu_cache_physical_byte_limit));
        append(out,g.gpu_policy.aging_accesses);append(out,g.gpu_policy.protected_numerator);append(out,g.gpu_policy.protected_denominator);
        append(out,g.host.maximum_cache_rows);append(out,static_cast<std::uint64_t>(g.host.cache_physical_byte_limit));
        append(out,g.host.policy.aging_accesses);append(out,g.host.policy.protected_numerator);append(out,g.host.policy.protected_denominator);
        append(out,static_cast<std::uint32_t>(g.placement.mode));append(out,count(g.placement.owners.size()));
        for(const auto &owner:g.placement.owners)
        {
            participant(out,owner.participant);append(out,owner.maximum_cache_rows);
            append(out,static_cast<std::uint64_t>(owner.cache_physical_byte_limit));
        }
        append(out,static_cast<std::uint32_t>(g.placement.coordinator.has_value()));
        if(g.placement.coordinator)participant(out,*g.placement.coordinator);
        append(out, static_cast<std::uint32_t>(g.local_hot_cache.has_value()));
        if (g.local_hot_cache)
        {
            const auto& local = *g.local_hot_cache;
            append(out, local.maximum_cache_rows);
            append(out, static_cast<std::uint64_t>(local.cache_physical_byte_limit));
            append(out, local.policy.aging_accesses);
            append(out, local.policy.protected_numerator);
            append(out, local.policy.protected_denominator);
            append(out, count(local.consumer_overrides.size()));
            for (const auto& override : local.consumer_overrides)
            {
                participant(out, override.participant);
                append(out, override.maximum_cache_rows);
                append(out, static_cast<std::uint64_t>(override.cache_physical_byte_limit));
            }
        }
        const auto &e=request.input.extent();append(out,static_cast<std::uint32_t>(e.format()));
        append(out,e.rows());append(out,static_cast<std::uint64_t>(e.rowBytes()));
        resource(out,request.input.host());
        const auto node=request.input.hostPlacement().numaNode();
        append(out,static_cast<std::uint32_t>(node.has_value()));
        append(out,static_cast<std::uint32_t>(node.value_or(0))); // Reserved zero in task-policy wire arm.
        append(out,count(request.input.consumers().size()));
        for(const auto &consumer:request.input.consumers()) resource(out,consumer);
        append(out,count(request.input.gpuResources().size()));
        for(const auto &device:request.input.gpuResources())resource(out,device);
        // The sender owns these rank-local GPUs and publishes its adapter
        // sizes, so a receiver never prices them with its own binary's ABI.
        for(const auto &device:request.input.gpuResources())
        {
            const PhysicalMemoryAllocatorIdentity owner{device.world_rank,device.device};
            const bool published=device.device.is_gpu() && request.input.graphObjects().contains(owner);
            append(out,static_cast<std::uint32_t>(published));
            if(published)append(out,static_cast<std::uint64_t>(request.input.graphObjects().bytes(owner)));
        }
        append(out, static_cast<std::uint32_t>(request.input.gpuCachePeerAccess().has_value()));
        if (request.input.gpuCachePeerAccess()) append(out, static_cast<std::uint32_t>(*request.input.gpuCachePeerAccess()));
        append(out, count(request.input.readerPeerAccess().size()));
        for (const auto &edge : request.input.readerPeerAccess()) {
            participant(out, {edge.coordinator.world_rank, edge.coordinator.device.type, edge.coordinator.device.ordinal});
            participant(out, {edge.reader.world_rank, edge.reader.device.type, edge.reader.device.ordinal});
            append(out, static_cast<std::uint32_t>(edge.coverage));
        }
        append(out,static_cast<std::uint32_t>(request.contributions.vram.has_value()));
        if(request.contributions.vram) plan(out,*request.contributions.vram);
        plan(out,request.contributions.ram);plan(out,request.contributions.mmap);
        append(out,static_cast<std::uint32_t>(!request.execution_provision ? ProvisionArm::Absent
            : request.execution_provision->hasGPULayout() ? ProvisionArm::GPULayout : ProvisionArm::HostTable));
        if(request.execution_provision)
        {
            const auto &p=*request.execution_provision;p.require(request.requested,request.input,p.requiredBase());
            // Only explicit immutable layout words are sent. The receiver
            // compares all of them with its existing authenticated source.
            if(!p.hasGPULayout())
            {
                const auto &table=p.table();
                for(const auto value:{table.gguf_type,table.row_elements,table.rows_per_token})append(out,value);
                for(const auto value:{table.rows,table.row_bytes,table.native_bytes})append(out,value);
                append(out,count(table.reader_layers.size()));
                for(const auto layer:table.reader_layers)append(out,layer);
            }
            else
            {
                const auto &source=p.source();
                for(const auto field:QfnLayoutWords)append(out,source.*field);
                append(out,source.ple_table_rows);append(out,source.ple_table_row_bytes);
                append(out,source.ple_table_native_bytes);
                for(const auto *values:{&source.ple_head_offsets,&source.ple_head_vocab_sizes})
                {
                    append(out,count(values->size()));
                    for(const auto value:*values)append(out,value);
                }
                append(out,count(source.sparse_decoder_layers.size()));
                for(const auto layer:source.sparse_decoder_layers)append(out,layer);
            }
            append(out,count(p.consumers().size()));
            for(const auto &c:p.consumers())
            {
                resource(out,c.resource);
                for(const int value:{c.rows,c.batch,c.context,c.local_heads,c.first_layer,c.last_layer,c.shards,
                    c.mtp_rows,c.retained_mtp_rows,c.request_capacity})
                {
                    if(value<0)throw std::invalid_argument("Ngram provision wire requires normalized nonnegative graph geometry");
                    append(out,static_cast<std::uint32_t>(value));
                }
                if(c.tp_coordinate< -1 || c.tp_coordinate>=8)
                    throw std::invalid_argument("Ngram wire TP coordinate is out of range");
                append(out,static_cast<std::uint32_t>(c.tp_coordinate+1));
                append(out,static_cast<std::uint32_t>(c.tp_topology));
                if (c.query_head_start < 0 || c.kv_head_start < 0 || c.assigned_kv_heads < 0)
                    throw std::invalid_argument("Ngram wire head coordinates must be nonnegative");
                append(out,static_cast<std::uint32_t>(c.query_head_start));
                append(out,static_cast<std::uint32_t>(c.kv_head_start));
                append(out,static_cast<std::uint32_t>(c.assigned_kv_heads));
                const auto &a=c.activation;
                qwen4exp::validateQwenSparseAttentionArithmetic(a.attention_arithmetic,
                                                                c.resource.device.type);
                if (a.attention_arithmetic ==
                        qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 ||
                    (a.attention_phase_schedule ==
                         qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33 &&
                     a.attention_arithmetic !=
                         qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals))
                    throw std::invalid_argument(
                        "Ngram wire QSA policy is unresolved or conflicting");
                if(a.attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform &&
                   a.attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33)
                    throw std::invalid_argument("Ngram wire attention phase schedule is invalid");
                if (a.mtp_shifted_kv_head_layout != MTPShiftedKVHeadLayout::PrimaryTensorParallelShard &&
                    a.mtp_shifted_kv_head_layout != MTPShiftedKVHeadLayout::FullModelPerParticipant)
                    throw std::invalid_argument("Ngram wire predictor ownership is invalid");
                for (const int value : {a.local_d_ff,
                                        a.local_n_heads,
                                        a.local_n_kv_heads,
                                        a.local_vocab,
                                        static_cast<int>(a.replicated_dense_decode),
                                        static_cast<int>(a.routed_compute_policy),
                                        static_cast<int>(a.mtp_terminal_logits_layout),
                                        static_cast<int>(a.attention_phase_schedule),
                                        static_cast<int>(a.attention_arithmetic),
                                        static_cast<int>(a.mtp_shifted_kv_head_layout),
                                        static_cast<int>(a.gpu_expert_intermediate_tiling),
                                        a.prefix_slots})
                {
                    if(value<0)throw std::invalid_argument("Ngram common activation geometry must be nonnegative");
                    append(out,static_cast<std::uint32_t>(value));
                }
                // The tier request must reprice the same original common arena after
                // transport. Preserve the original shared FFN interval and its device.
                if(a.shard_index<0 || a.shard_index>=a.total_shards)
                    throw std::invalid_argument("Ngram wire common arena shard index is invalid");
                append(out,std::uint32_t(a.shard_index));
                append(out,std::uint32_t(a.shared_tp_assignment.has_value()));
                if(a.shared_tp_assignment)
                {
                    const auto& assignment=*a.shared_tp_assignment;
                    if(assignment.device!=c.resource.device ||
                       !std::isfinite(assignment.work_fraction) ||
                       assignment.work_fraction<0.0f || assignment.work_fraction>1.0f)
                        throw std::invalid_argument("Ngram wire activation assignment has a foreign owner");
                    for(const int value:{assignment.head_start,assignment.head_count,
                        assignment.kv_head_start,assignment.kv_head_count,assignment.d_ff_start,
                        assignment.d_ff_count,assignment.vocab_start,assignment.vocab_count,assignment.local_rank})
                    {
                        if(value<0)throw std::invalid_argument("Ngram wire activation assignment has a negative coordinate");
                        append(out,std::uint32_t(value));
                    }
                    append(out,std::bit_cast<std::uint32_t>(assignment.work_fraction));
                    // Zero for an assignment that was not bound to the axis of the shared source.
                    if(assignment.native_shared_ffn_width && *assignment.native_shared_ffn_width<=0)
                        throw std::invalid_argument("Ngram wire activation assignment has an empty shared axis");
                    append(out,std::uint32_t(assignment.native_shared_ffn_width.value_or(0)));
                }
                hashIdentity(out,c.host_service_resource_identity);hashIdentity(out,c.host_service_live_identity);
                const bool service=!c.host_service_resource_identity.empty()||!c.host_service_live_identity.empty();
                if(service!=c.host_service_declaration.has_value())throw std::invalid_argument("Ngram service declaration presence is inconsistent");
                append(out,std::uint32_t(c.host_service_declaration.has_value()));
                if(c.host_service_declaration){const auto& d=*c.host_service_declaration;d.requireValid();
                    for(const auto value:{d.stackBytes,d.guardBytes,d.pageBytes,d.objectBytes,d.objectAlignment,d.tlsBytes,d.opaqueBytes})append(out,std::uint64_t(value));}

            }
            plan(out,p.executionPlan());plan(out,p.requiredBase());
        }
    }
    return out;
}
std::vector<ImmutableRowTableAdmissionRequest> parseImmutableRowTableAdmissionRequests(
    std::span<const std::uint8_t> bytes,int expected_rank,const ModelMemoryProfile *canonical_source)
{
    return ImmutableRowTableAdmissionParser::parse(bytes,expected_rank,canonical_source,NativeOrderingEventBudgetProjection::installed());
}
std::vector<ImmutableRowTableAdmissionRequest> ImmutableRowTableAdmissionParser::parse(
    std::span<const std::uint8_t> bytes,int expected_rank,const ModelMemoryProfile *canonical_source,const NativeOrderingEventBudgetProjection& ordering,
    const std::shared_ptr<const RetainedHostServiceDeclarations>& hostServices)
{
    Reader in(bytes);
    if(expected_rank<0||in.read<std::uint32_t>()!=Magic||in.read<std::uint32_t>()!=Version||
        in.read<std::uint32_t>()!=PhysicalMemoryBOM::ownerCount())
        throw std::invalid_argument("Ngram admission wire source/schema/version is invalid");
    const auto n=in.read<std::uint32_t>();
    if(n>1u) throw std::invalid_argument("Ngram admission wire duplicates rank authority");
    std::vector<ImmutableRowTableAdmissionRequest> result;
    if(n)
    {
        ImmutableRowTablePolicy policy;
        const auto preference=in.read<std::uint32_t>();
        if(preference>static_cast<std::uint32_t>(ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD))
            throw std::invalid_argument("Ngram admission wire preference is unknown");
        policy.storage=static_cast<ImmutableRowStoragePreference>(preference);
        const auto distribution=in.read<std::uint32_t>();
        if(distribution>static_cast<std::uint32_t>(ImmutableRowTableDistribution::FixedHeadSharded))
            throw std::invalid_argument("Ngram wire distribution is unknown");
        policy.distribution=static_cast<ImmutableRowTableDistribution>(distribution);
        policy.window_bytes=size(in);policy.window_count=size(in);
        policy.host_adaptive.maximum_cache_rows=in.read<std::uint64_t>();policy.host_adaptive.cache_physical_byte_limit=size(in);
        policy.host_adaptive.policy.aging_accesses=in.read<std::uint64_t>();
        policy.host_adaptive.policy.protected_numerator=in.read<std::uint32_t>();
        policy.host_adaptive.policy.protected_denominator=in.read<std::uint32_t>();
        auto &g=policy.gpu_adaptive;
        const auto backing=in.read<std::uint32_t>();
        // Validate the complete wire value before narrowing to the uint8 enum;
        // 256/257 must never alias the declared SSD/RAM arms.
        if(backing!=static_cast<std::uint32_t>(AdaptiveImmutableRowBacking::SSD) &&
           backing!=static_cast<std::uint32_t>(AdaptiveImmutableRowBacking::RAM))
            throw std::invalid_argument("Unknown full-width adaptive source backing in ngram wire");
        g.source_backing=static_cast<AdaptiveImmutableRowBacking>(backing);
        g.maximum_gpu_cache_rows=in.read<std::uint64_t>();g.gpu_cache_physical_byte_limit=size(in);
        g.gpu_policy.aging_accesses=in.read<std::uint64_t>();g.gpu_policy.protected_numerator=in.read<std::uint32_t>();
        g.gpu_policy.protected_denominator=in.read<std::uint32_t>();
        g.host.maximum_cache_rows=in.read<std::uint64_t>();g.host.cache_physical_byte_limit=size(in);
        g.host.policy.aging_accesses=in.read<std::uint64_t>();g.host.policy.protected_numerator=in.read<std::uint32_t>();
        g.host.policy.protected_denominator=in.read<std::uint32_t>();
        const auto placementMode=in.read<std::uint32_t>();
        if(placementMode!=static_cast<std::uint32_t>(AdaptiveGPUCachePlacementMode::ConsumerLocal) &&
           placementMode!=static_cast<std::uint32_t>(AdaptiveGPUCachePlacementMode::DeclaredRankLocal))
            throw std::invalid_argument("Unknown full-width adaptive GPU placement in ngram wire");
        g.placement.mode=static_cast<AdaptiveGPUCachePlacementMode>(placementMode);
        const auto owner_count=in.read<std::uint32_t>();
        if(owner_count>in.remaining()/28u)throw std::invalid_argument("GPU owner declaration exceeds its wire frame");
        for(std::uint32_t i=0;i<owner_count;++i)
        {
            const auto p=participant(in,expected_rank);const auto rows=in.read<std::uint64_t>();const auto bytes=size(in);
            g.placement.owners.push_back({p,rows,bytes});
        }
        const auto coordinator=in.read<std::uint32_t>();
        if(coordinator>1u)throw std::invalid_argument("GPU cache coordinator wire arm is invalid");
        if(coordinator)g.placement.coordinator=participant(in,expected_rank);
        const auto has_local = in.read<std::uint32_t>();
        if (has_local > 1u) throw std::invalid_argument("Local hot cache wire arm is invalid");
        if (has_local)
        {
            auto& local = g.local_hot_cache.emplace();
            local.maximum_cache_rows = in.read<std::uint64_t>();
            local.cache_physical_byte_limit = size(in);
            local.policy.aging_accesses = in.read<std::uint64_t>();
            local.policy.protected_numerator = in.read<std::uint32_t>();
            local.policy.protected_denominator = in.read<std::uint32_t>();
            const auto overrides = in.read<std::uint32_t>();
            if (overrides > in.remaining() / 28u)
                throw std::invalid_argument("Local hot cache overrides exceed their wire frame");
            for (std::uint32_t i = 0; i < overrides; ++i)
            {
                const auto endpoint = participant(in, expected_rank);
                const auto rows = in.read<std::uint64_t>();
                local.consumer_overrides.push_back({endpoint, rows, size(in)});
            }
        }
        policy.validate();
        const auto format=static_cast<GGUFTensorType>(in.read<std::uint32_t>());
        const auto rows=in.read<std::uint64_t>();const auto row_bytes=size(in);
        const auto extent=ImmutableRowTableExtent::fromNative(format,rows,row_bytes);
        const auto host=resource(in,expected_rank);
        const auto bound=in.read<std::uint32_t>(),node=in.read<std::uint32_t>();
        if(bound>1u || (!bound && node) || node>static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Ngram admission wire RAM locality is invalid");
        const auto locality=bound ? ImmutableRowTableHostPlacement::onNode(static_cast<int>(node)) :
            ImmutableRowTableHostPlacement::taskPolicy();
        const auto consumers=in.read<std::uint32_t>();
        if(consumers>in.remaining()/28u) throw std::invalid_argument("Ngram admission consumer count exceeds its frame");
        std::vector<PhysicalMemoryResource> observed;
        for(std::uint32_t i=0;i<consumers;++i) observed.push_back(resource(in,expected_rank));
        auto input=ImmutableRowTablePlacementInput::forConsumers(extent,host,observed,locality);
        const auto gpu_count=in.read<std::uint32_t>();
        if(gpu_count>in.remaining()/28u)throw std::invalid_argument("GPU storage observations exceed wire frame");
        std::vector<PhysicalMemoryResource> gpu_resources;
        for(std::uint32_t i=0;i<gpu_count;++i)gpu_resources.push_back(resource(in,expected_rank));
        NativeGraphObjectGeometry graph_objects;
        for(const auto &device:gpu_resources)
        {
            const auto published=in.read<std::uint32_t>();
            if(published>1u || (published && !device.device.is_gpu()))
                throw std::invalid_argument("Ngram wire graph-object arm is invalid");
            if(published)graph_objects.publish({device.world_rank,device.device},size(in));
        }
        if(policy.isGPUAdaptive())input=input.withGPUCacheResources(policy,gpu_resources);
        else
        {
            if(gpu_resources.size()!=observed.size())throw std::invalid_argument("Non-adaptive wire invented storage-only observations");
            for(std::size_t i=0;i<observed.size();++i)
                if(gpu_resources[i].world_rank!=observed[i].world_rank || gpu_resources[i].device!=observed[i].device ||
                   !gpu_resources[i].sameAllocator(observed[i]))
                    throw std::invalid_argument("Non-adaptive wire changed original consumer observations");
        }
        const auto peerArm = in.read<std::uint32_t>();
        if (peerArm > 1) throw std::invalid_argument("Invalid pooled peer observation arm");
        if (peerArm) {
            const auto coverage = static_cast<PeerAccessCoverage>(in.read<std::uint32_t>());
            input = input.withGPUCachePeerAccess(coverage);
        }
        const auto reader_edges = in.read<std::uint32_t>();
        if (reader_edges > in.remaining() / 28u)
            throw std::invalid_argument("Shared reader edge count exceeds its admission frame");
        std::vector<ImmutableRowTableReaderPeerAccess> reader_peer_access;
        for (std::uint32_t i = 0; i < reader_edges; ++i) {
            const auto coordinator = participant(in, expected_rank);
            const auto reader = participant(in, expected_rank);
            reader_peer_access.push_back({{coordinator.world_rank, coordinator.device()},
                {reader.world_rank, reader.device()}, static_cast<PeerAccessCoverage>(in.read<std::uint32_t>())});
        }
        if (reader_edges) input = input.withReaderPeerAccess(reader_peer_access);
        input = input.withGraphObjects(std::move(graph_objects));
        const auto available=in.read<std::uint32_t>();
        if(available>1u) throw std::invalid_argument("Ngram admission wire eligibility is invalid");
        std::optional<PhysicalMemoryPlan> vram;
        if(available) vram=plan(in,expected_rank);
        auto ram=plan(in,expected_rank),mmap=plan(in,expected_rank);
        const auto provision_arm=static_cast<ProvisionArm>(in.read<std::uint32_t>());
        if(provision_arm>ProvisionArm::HostTable || (canonical_source && provision_arm==ProvisionArm::Absent))
            throw std::invalid_argument("Ngram admission wire lacks its production execution provision");
        std::shared_ptr<const ImmutableRowTableExecutionProvision> provision;
        if(provision_arm!=ProvisionArm::Absent)
        {
            if(!canonical_source)throw std::invalid_argument("Ngram wire provision requires independent receiver-owned source metadata");
            if(provision_arm==ProvisionArm::HostTable)
            {
                ImmutableRowTableDescription table;
                for(auto *value:{&table.gguf_type,&table.row_elements,&table.rows_per_token})*value=in.read<std::uint32_t>();
                for(auto *value:{&table.rows,&table.row_bytes,&table.native_bytes})*value=in.read<std::uint64_t>();
                const auto readers=in.read<std::uint32_t>();
                if(readers>in.remaining()/4u)throw std::invalid_argument("Ngram wire reader layer count exceeds its frame");
                for(std::uint32_t i=0;i<readers;++i)table.reader_layers.push_back(in.read<std::uint32_t>());
                if(canonical_source->flash_next || immutableRowTableDescription(*canonical_source)!=table)
                    throw std::invalid_argument("Ngram wire provision table disagrees with independent receiver source metadata");
            }
            else
            {
                Qwen4ExpMemoryGeometry layout;
                for(const auto field:QfnLayoutWords)layout.*field=in.read<std::uint32_t>();
                layout.ple_table_rows=in.read<std::uint64_t>();layout.ple_table_row_bytes=in.read<std::uint64_t>();
                layout.ple_table_native_bytes=in.read<std::uint64_t>();
                for(auto *values:{&layout.ple_head_offsets,&layout.ple_head_vocab_sizes})
                {
                    const auto n=in.read<std::uint32_t>();
                    if(n>16 || n>in.remaining()/8u)throw std::invalid_argument("Ngram original head metadata exceeds its source/frame");
                    for(std::uint32_t h=0;h<n;++h)values->push_back(in.read<std::uint64_t>());
                }
                const auto sparse=in.read<std::uint32_t>();
                if(sparse>in.remaining()/4u)throw std::invalid_argument("Ngram wire layout layer count exceeds its frame");
                for(std::uint32_t i=0;i<sparse;++i)layout.sparse_decoder_layers.push_back(in.read<std::uint32_t>());
                if(!canonical_source->flash_next || layout!=*canonical_source->flash_next)
                    throw std::invalid_argument("Ngram wire provision layout disagrees with independent receiver source metadata");
            }
            const auto instances=in.read<std::uint32_t>();
            if (instances == 0 || instances > in.remaining() / 128u)
                throw std::invalid_argument("Ngram wire provision geometry count exceeds its exact frame");
            std::vector<ImmutableRowTableExecutionConsumer> geometry;
            for(std::uint32_t i=0;i<instances;++i)
            {
                const auto r=resource(in,expected_rank);int fields[10];
                for(int &field:fields)
                {
                    const auto value=in.read<std::uint32_t>();
                    if(value>static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
                        throw std::invalid_argument("Ngram wire provision geometry exceeds native range");
                    field=static_cast<int>(value);
                }
                const auto coordinate=in.read<std::uint32_t>(),topology=in.read<std::uint32_t>();
                if(coordinate>8 || topology>static_cast<std::uint32_t>(ImmutableRowTableTPTopology::HomogeneousFullMainRankLocal))
                    throw std::invalid_argument("Ngram wire TP provenance is invalid");
                const auto queryStart = in.read<std::uint32_t>(), kvStart = in.read<std::uint32_t>(), assignedKVHeads = in.read<std::uint32_t>();
                if (queryStart > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
                    kvStart > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
                    assignedKVHeads > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
                    throw std::invalid_argument("Ngram wire head coordinate exceeds native range");
                int common[12];
                for(int &field:common)
                {
                    const auto value=in.read<std::uint32_t>();
                    if(value>static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
                        throw std::invalid_argument("Ngram common activation geometry exceeds native range");
                    field=static_cast<int>(value);
                }
                if(common[4]>1 || common[5]>static_cast<int>(RoutedExpertComputePolicy::GateUpOwnedDownColumns) ||
                    common[6]>static_cast<int>(MTPTerminalLogitsLayout::VocabularyShardPerParticipant) ||
                    common[9]>static_cast<int>(MTPShiftedKVHeadLayout::FullModelPerParticipant) ||
                    common[10]>static_cast<int>(GPUExpertIntermediateTiling::BalancedNativeK32))
                    throw std::invalid_argument("Ngram wire common activation policy is invalid");
                if(common[7]!=static_cast<int>(qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform) &&
                   common[7]!=static_cast<int>(qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33))
                    throw std::invalid_argument("Ngram wire attention phase schedule is invalid");
                if (common[8] !=
                        static_cast<int>(qwen4exp::QwenSparseAttentionArithmetic::FixedFP32) &&
                    common[8] !=
                        static_cast<int>(
                            qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals))
                    throw std::invalid_argument("Ngram wire base arithmetic is invalid");
                const auto arithmetic =
                    static_cast<qwen4exp::QwenSparseAttentionArithmetic>(common[8]);
                qwen4exp::validateQwenSparseAttentionArithmetic(arithmetic, r.device.type);
                if (arithmetic ==
                        qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 ||
                    (common[7] ==
                         static_cast<int>(
                             qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33) &&
                     arithmetic != qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals))
                    throw std::invalid_argument(
                        "Ngram wire QSA policy is unresolved or conflicting");
                const auto shard=in.read<std::uint32_t>();
                const auto assigned=in.read<std::uint32_t>();
                if(shard>=std::uint32_t(fields[6]) || assigned>1)
                    throw std::invalid_argument("Ngram wire common activation owner is invalid");
                std::optional<DeviceShardingAssignment> original;
                if(assigned)
                {
                    original.emplace();
                    auto& assignment=*original;
                    assignment.device=r.device;
                    for(auto* field:{&assignment.head_start,&assignment.head_count,&assignment.kv_head_start,
                        &assignment.kv_head_count,&assignment.d_ff_start,&assignment.d_ff_count,&assignment.vocab_start,
                        &assignment.vocab_count,&assignment.local_rank})
                    {
                        const auto value=in.read<std::uint32_t>();
                        if(value>std::uint32_t(std::numeric_limits<int>::max()))
                            throw std::invalid_argument("Ngram wire activation assignment exceeds native coordinates");
                        *field=static_cast<int>(value);
                    }
                    assignment.work_fraction=std::bit_cast<float>(in.read<std::uint32_t>());
                    if(!std::isfinite(assignment.work_fraction) ||
                       assignment.work_fraction<0.0f || assignment.work_fraction>1.0f)
                        throw std::invalid_argument("Ngram wire activation assignment fraction is invalid");
                    if(const auto width=in.read<std::uint32_t>())
                    {
                        if(width>std::uint32_t(std::numeric_limits<int>::max()))
                            throw std::invalid_argument("Ngram wire activation assignment exceeds native coordinates");
                        assignment.native_shared_ffn_width=static_cast<int>(width);
                    }
                }
                ActivationGraphMemoryGeometry activation{
                    .batch_size = fields[1],
                    .resident_graph_rows = fields[0],
                    .context_tokens = fields[2],
                    .prefix_slots = common[11],
                    .local_d_ff = common[0],
                    .local_n_heads = common[1],
                    .local_n_kv_heads = common[2],
                    .local_vocab = common[3],
                    .replicated_dense_decode = bool(common[4]),
                    .first_layer = fields[4],
                    .last_layer = fields[5],
                    .total_shards = fields[6],
                    .shard_index = static_cast<int>(shard),
                    .shared_tp_assignment = original,
                    .routed_compute_policy = static_cast<RoutedExpertComputePolicy>(common[5]),
                    .gpu_expert_intermediate_tiling = static_cast<GPUExpertIntermediateTiling>(common[10]),
                    .mtp_target_query_rows = fields[7],
                    .retained_mtp_candidate_rows = fields[8],
                    .mtp_terminal_logits_layout = static_cast<MTPTerminalLogitsLayout>(common[6]),
                    .generation_request_capacity = fields[9],
                    .attention_arithmetic = arithmetic,
                    .attention_phase_schedule =
                        static_cast<qwen4exp::QwenSparseAttentionPhaseSchedule>(common[7]),
                    .mtp_shifted_kv_head_layout = static_cast<MTPShiftedKVHeadLayout>(common[9])};
                auto family=hashIdentity(in),live=hashIdentity(in);
                const auto serviceArm=in.read<std::uint32_t>();if(serviceArm>1)throw std::invalid_argument("Ngram wire service arm is invalid");
                std::optional<RetainedHostServiceResourceDeclaration> declaration;
                if(serviceArm){declaration.emplace();auto& d=*declaration;
                    for(auto* field:{&d.stackBytes,&d.guardBytes,&d.pageBytes,&d.objectBytes,&d.objectAlignment,&d.tlsBytes,&d.opaqueBytes}){
                        const auto value=in.read<std::uint64_t>();if(value>std::numeric_limits<std::size_t>::max())throw std::invalid_argument("Ngram CPU descriptor extent does not fit");*field=static_cast<std::size_t>(value);}
                    d.requireValid();}
                if((!family.empty()||!live.empty())!=bool(declaration))throw std::invalid_argument("Ngram wire CPU descriptor presence is inconsistent");
                geometry.push_back({r,fields[0],fields[1],fields[2],fields[3],fields[4],fields[5],fields[6],fields[7],fields[8],fields[9],activation,
                    static_cast<int>(coordinate)-1,static_cast<ImmutableRowTableTPTopology>(topology),std::move(family),std::move(live),declaration,
                    static_cast<int>(queryStart),static_cast<int>(kvStart),static_cast<int>(assignedKVHeads)});
            }
            auto execution=plan(in,expected_rank),required=plan(in,expected_rank);
            provision=MemoryPlanner::restoreImmutableRowTableExecutionProvisionWithOrderingProjection(*canonical_source,policy,input,
                std::move(geometry),std::move(execution),std::move(required),ordering,hostServices);
        }
        result.push_back({policy,std::move(input),{std::move(vram),std::move(ram),std::move(mmap)},std::move(provision),ordering,hostServices});
    }
    if(in.remaining()) throw std::invalid_argument("Ngram admission wire has trailing bytes");
    return result;
}
}

namespace llaminar2
{
ImmutableRowTableAdmissionSendFrame ImmutableRowTableAdmissionSendFrame::prepare(
    std::span<const ImmutableRowTableAdmissionRequest> requests, int sender_rank,
    const ModelMemoryProfile *canonical_source)
{
    auto bytes = serializeImmutableRowTableAdmissionRequests(requests);
    if (bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("Ngram admission sender metadata exceeds MPI extent");
    // Decode with independently owned metadata and the actual sender before
    // readiness consensus. This cannot defer a structural failure until peers
    // have entered the first payload collective.
    const auto ordering=requests.empty()?NativeOrderingEventBudgetProjection::installed():requests.front().native_ordering_events;
    (void)ImmutableRowTableAdmissionParser::parse(bytes,sender_rank,canonical_source,ordering,requests.empty()?nullptr:requests.front().retained_host_services);
    return ImmutableRowTableAdmissionSendFrame(std::move(bytes), sender_rank);
}
} // namespace llaminar2
