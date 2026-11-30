/**
 * @file PooledKVAppendStage.cpp
 * @brief P2 production-caller pooled append: page write + typed ref mint.
 *
 * Contract (R24 M1-M6):
 * - CPU, FP32, single-row decode only (fail-closed otherwise). Multi-row
 *   append is allowed ONLY on an empty bank (initial prefill); a prior
 *   publication with multi-row append is refused before mutation (M4).
 * - The caller supplies the SAME admitted pool and table (one PMA instance);
 *   a foreign pair is rejected before any mutation.
 * - ALL page frames come from the caller's pre-admitted step grant (M6).
 *   The stage never calls tryAdmit, never allocates a staging vector: K/V
 *   rows are written in the native per-row interleaved layout directly from
 *   the K/V tensors (K row, then V row, at the KVNativeStorageLayout stride).
 * - On any failure nothing is published and `ref_out` is cleared; the prior
 *   cell (a DISTINCT object) is never touched (M1).
 * - The bank is bound exactly once at commit (M5, table enforces).
 */
#include "PooledKVAppendStage.h"
#include "PooledKVDecodeBinding.h"  // LIVE tail plan of the binding (single authority)
#include "utils/Assertions.h"
#include "utils/PerfStatsCollector.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include <cstring>

namespace llaminar2
{
namespace
{
/** @brief Native per-row interleaved byte geometry (K row then V row). */
struct InterleaveGeometry
{
    std::size_t k_bytes = 0; ///< K extent of one token row.
    std::size_t v_bytes = 0; ///< V extent of one token row.
    std::size_t row_stride = 0; ///< Native stride between token rows (k+v).
    std::size_t row_floats = 0; ///< Floats of one K row (tensor row width).
};

InterleaveGeometry nativeInterleave(int kv_heads, int head_dim)
{
    const auto layout = KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly,
        kv_heads, head_dim, "fp32", DeviceId::cpu());
    const auto pair = layout.pagePayload(1);
    if (pair.k_bytes != pair.v_bytes ||
        (pair.k_bytes % sizeof(float)) != 0)
        throw std::invalid_argument("Pooled FP32 interleave requires equal aligned K/V rows");
    InterleaveGeometry geometry;
    geometry.k_bytes = pair.k_bytes;
    geometry.v_bytes = pair.v_bytes;
    geometry.row_stride = pair.totalBytes();
    geometry.row_floats = pair.k_bytes / sizeof(float);
    return geometry;
}

/** @brief Copy one page worth of rows from K/V tensors via fragment copies. */
template <typename WriteLike>
void writePageRows(WriteLike &write, const float *k,
    const float *v, int row0, int rows, const InterleaveGeometry &geometry)
{
    for (int row = row0; row < row0 + rows; ++row)
    {
        const auto *k_row = k + static_cast<std::size_t>(row) * geometry.row_floats;
        const auto *v_row = v + static_cast<std::size_t>(row) * geometry.row_floats;
        write.copyNext(std::as_bytes(std::span(k_row, geometry.k_bytes / sizeof(float))));
        write.copyNext(std::as_bytes(std::span(v_row, geometry.v_bytes / sizeof(float))));
    }
}
} // namespace

PooledKVAppendStage::PooledKVAppendStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
}

bool PooledKVAppendStage::execute(IDeviceContext *ctx)
{
    (void)ctx;
    // M1: clearing ref_out must never affect the prior cell. The prior is a
    // different object; this clears only the NEXT cell of the caller.
    if (params_.ref_out)
        *params_.ref_out = {}; // No stale publication on any failure path.

    if (!params_.pool || !params_.table)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append requires the admitted pool and table");
        return false;
    }
    if (!params_.pool->admissionAuthority() ||
        params_.pool->admissionAuthority().get() != params_.table->issuerForAdmission())
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append pool/table must share ONE PMA instance");
        return false;
    }
    if (!params_.device_id.is_cpu())
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append supports only CPU");
        return false;
    }
    if (!params_.K || !params_.V || !params_.ref_out)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append requires K, V and a ref cell");
        return false;
    }
    if (params_.K->dtype_name() != std::string("FP32") ||
        params_.V->dtype_name() != std::string("FP32"))
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append supports FP32 K/V only");
        return false;
    }
    // M3: native per-row interleaved layout and stride from the layout
    // authority, never a hard-coded 2*width assumption.
    InterleaveGeometry geometry;
    try
    {
        geometry = nativeInterleave(params_.kv_heads, params_.head_dim);
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled interleave geometry refused: " << e.what());
        return false;
    }
    if (params_.K->fp32_data() == nullptr || params_.V->fp32_data() == nullptr)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append requires host FP32 K/V backing");
        return false;
    }
    const float *k = params_.K->fp32_data();
    const float *v = params_.V->fp32_data();

    // Resolve the LIVE tail plan at execute time. CPU forward graphs are
    // rebuilt per forward but the builder materializes stage parameters at
    // graph-build time; the stage params then point at binding state whose
    // VALUES change between steps (mode, rolled frames, row counts). The
    // binding is the single authority: read it NOW, never replay a baked
    // bool from a previous step's build.
    bool exclusive_tail = params_.exclusive_tail;
    bool tail_finishes_last_page = params_.tail_finishes_last_page;
    PhysicalPagePool::Grant *tail_grant = params_.tail_grant;
    const PhysicalPagePool::FrameHandle *tail_frame = params_.tail_frame;
    const PhysicalPagePool::FrameHandle *fresh_tail_frame = params_.fresh_tail_frame;
    const int live_rows = params_.live_rows > 0 ? params_.live_rows
                                                : static_cast<int>(params_.K->rows());
    const int rows = live_rows;
    if (rows <= 0)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append requires positive live rows");
        return false;
    }
    // Grouped pooled decode: this stage appends only ITS OWN row of the batch
    // K/V projection (offset 0 = the ordinary single-request path, where the
    // multi-row prefill semantics already use live_rows). An offset into a
    // row outside the tensor refuses before mutation; offset 0 keeps the
    // existing live_rows contract (a 1-row tensor may drive a multi-row
    // prefill in the direct-stage fixture).
    if (params_.row_offset < 0 ||
        (params_.row_offset > 0 &&
         (static_cast<std::size_t>(params_.row_offset) >= params_.K->rows() ||
          static_cast<std::size_t>(params_.row_offset + rows) > params_.K->rows())))
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append row offset outside the K/V tensor"
                  << " offset=" << params_.row_offset
                  << " rows=" << rows
                  << " K_rows=" << params_.K->rows());
        return false;
    }
    if (params_.row_offset > 0)
    {
        // The batch K/V projection is row-major [batch_tokens, kv_width];
        // each request's row is kv_heads*head_dim floats. The tensor's
        // declarative cols() can differ (GQA/token layout), so the AUTHENTIC
        // per-row stride is the native K row width from the layout authority
        // — exactly what writePageRows later uses per row.
        const std::size_t k_row_floats = geometry.row_floats;
        if (params_.K->cols() < k_row_floats)
        {
            LOG_ERROR("[PooledKVAppendStage] K/V tensor narrower than the native K row"
                      << " cols=" << params_.K->cols()
                      << " needed=" << k_row_floats);
            return false;
        }
        k += static_cast<std::size_t>(params_.row_offset) * k_row_floats;
        v += static_cast<std::size_t>(params_.row_offset) * k_row_floats;
    }
    if (params_.kv_heads <= 0 || params_.head_dim <= 0 || params_.page_tokens <= 0)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled append requires positive KV geometry");
        return false;
    }
    if (params_.binding && params_.kv_heads > 0 && params_.head_dim > 0)
    {
        const auto mode = params_.binding->stepTailMode(params_.layer_idx, live_rows);
        exclusive_tail = mode != PooledKVDecodeBinding::StepTailMode::None;
        tail_finishes_last_page = params_.binding->stepFinishesOnTailFrame(
            params_.layer_idx, live_rows);
        tail_grant = params_.binding->tailGrant();
        tail_frame = params_.binding->tailFrame(params_.layer_idx);
        fresh_tail_frame = params_.binding->freshTailFrame(params_.layer_idx);
    }

    // The exclusive-tail path needs the persistent tail grant; a tail-only
    // step admits no step grant. Both cannot be absent.
    if (exclusive_tail && (!tail_grant || !tail_frame))
    {
        LOG_ERROR("[PooledKVAppendStage] Exclusive tail step requires the persistent tail grant/frame");
        return false;
    }
    // A non-exclusive step ALWAYS requires the pre-admitted step grant.
    if (!params_.grant)
    {
        if (!exclusive_tail)
        {
            LOG_ERROR("[PooledKVAppendStage] Pooled append requires the pre-admitted step grant");
            return false;
        }
    }
    else if (params_.grant->issuer() != params_.pool->issuerForAdmission())
    {
        LOG_ERROR("[PooledKVAppendStage] Step grant must come from the same pool authority");
        return false;
    }
    // S4 exit: each layer publication admits through the same live root gate
    // (the finite-issuance reservation is deleted).
    std::optional<CPUFP32PagedKVTable::Update> update =
        params_.table->tryBeginUpdate();
    if (!update)
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled table has no available bank (root capacity exhausted)");
        return false;
    }

    // Complete history enters the next publication as shared map chunks,
    // not by republishing its descriptors. A partial last page is excluded
    // from the retained prefix and replaced by exactly one new incarnation.
    const CPUFP32KVPage *prior_last = nullptr;
    if (params_.prior && params_.prior->live())
    {
        const auto &prior = params_.prior->snapshot;
        prior_last = prior.pageAt(prior.pageCount() - 1);
        const auto partial = prior_last->rows() < params_.page_tokens;
        update->retainFullPrefix(prior, prior.pageCount() - (partial ? 1 : 0));
    }

    int written = 0;
    if (prior_last && prior_last->rows() < params_.page_tokens)
    {
        const int tail_rows = std::min(params_.page_tokens - prior_last->rows(), rows);
        const auto fresh = static_cast<std::size_t>(tail_rows) * geometry.row_stride;
        if (exclusive_tail && prior_last->privatePublication())
        {
            auto tail_write = tail_grant->prepareExclusiveTail(
                *tail_frame, *prior_last->privatePublication(), fresh);
            if (!tail_write)
            {
                // This step was admitted for an exclusive tail, not a COW
                // destination. Do not silently switch the pre-admitted work.
                LOG_ERROR("[PooledKVAppendStage] Admitted exclusive tail is no longer writable");
                return false;
            }
            writePageRows(*tail_write, k, v, 0, tail_rows, geometry);
            PerfStatsCollector::addCounter(
                "pooled_kv_decode", "in_place_tail_bytes_per_step", static_cast<double>(fresh),
                "decode", params_.device_id.toString(),
                {{"layer", std::to_string(params_.layer_idx)}, {"rows", std::to_string(rows)}});
            PerfStatsCollector::addCounter(
                "pooled_kv_decode", "in_place_tail_bytes_per_token", static_cast<double>(fresh) / rows,
                "decode", params_.device_id.toString(), {{"layer", std::to_string(params_.layer_idx)}});
            auto committed = tail_write->commit();
            if (prior_last->rows() + tail_rows == params_.page_tokens)
            {
                // Transfer a newly full tail out of its original writable
                // grant before it becomes immutable history. Old snapshots
                // still own their exact prefix of the frame.
                update->appendShared(committed.share(), params_.kv_heads, params_.head_dim);
            }
            else
                update->append(CPUFP32KVPage(std::move(committed), params_.kv_heads, params_.head_dim));
        }
        else
        {
            if (!params_.grant)
            {
                LOG_ERROR("[PooledKVAppendStage] Admitted copy-on-write tail lacks a destination grant");
                return false;
            }
            auto source = prior_last->share();
            auto tail_write = params_.grant->prepareCOW(source, fresh);
            if (!tail_write)
            {
                LOG_ERROR("[PooledKVAppendStage] Pooled COW extension preparation refused");
                return false;
            }
            tail_write->copySource();
            writePageRows(*tail_write, k, v, 0, tail_rows, geometry);
            const auto copied = static_cast<double>(prior_last->storage().size() + fresh);
            PerfStatsCollector::addCounter(
                "pooled_kv_decode", "cow_tail_bytes_per_step", copied,
                "decode", params_.device_id.toString(),
                {{"layer", std::to_string(params_.layer_idx)}, {"rows", std::to_string(rows)}});
            PerfStatsCollector::addCounter(
                "pooled_kv_decode", "cow_tail_bytes_per_token", copied / rows,
                "decode", params_.device_id.toString(), {{"layer", std::to_string(params_.layer_idx)}});
            update->appendShared(tail_write->commit().share(), params_.kv_heads, params_.head_dim);
        }
        written = tail_rows;
    }
    // Fresh pages for the remainder. With an exclusive tail, the step's LAST
    // partial page is written into the (rolled) TAIL frame — never shared
    // history — so the next step can extend it in place again.
    while (written < rows)
    {
        const bool final_partial =
            tail_finishes_last_page &&
            (rows - written) < params_.page_tokens;
        const int page_rows = final_partial
            ? (rows - written)
            : std::min(params_.page_tokens, rows - written);
        const std::size_t page_bytes =
            static_cast<std::size_t>(page_rows) * geometry.row_stride;
        if (final_partial)
        {
            const auto *destination = fresh_tail_frame
                ? fresh_tail_frame : tail_frame;
            auto tail_write = tail_grant->prepareFreshWrite(*destination, page_bytes);
            if (!tail_write)
            {
                LOG_ERROR("[PooledKVAppendStage] Pooled fresh tail frame preparation refused");
                return false;
            }
            writePageRows(*tail_write, k, v, written, page_rows, geometry);
            PerfStatsCollector::addCounter(
                "pooled_kv_decode", "in_place_tail_bytes_per_step",
                static_cast<double>(page_bytes),
                "decode", params_.device_id.toString(),
                {{"layer", std::to_string(params_.layer_idx)},
                 {"rows", std::to_string(rows)}});
            auto committed = tail_write->commit();
            update->append(CPUFP32KVPage(std::move(committed), params_.kv_heads, params_.head_dim));
            written += page_rows;
            continue;
        }
        if (!params_.grant || params_.grant->remainingCommitment() == 0)
        {
            LOG_ERROR("[PooledKVAppendStage] Pre-admitted step grant exhausted mid-append"
                << " (written=" << written << " rows=" << rows
                << " exclusive=" << exclusive_tail
                << " tail_last=" << tail_finishes_last_page
                << " prior_rows=" << (prior_last ? prior_last->rows() : 0) << ")");
            return false;
        }
        llaminar2::PhysicalPagePool::FrameHandle frame;
        try
        {
            frame = params_.grant->assignFrame();
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("[PooledKVAppendStage] Step grant frame assignment refused: " << e.what());
            return false;
        }
        auto write = params_.grant->prepareAppend(frame, page_bytes);
        if (!write)
        {
            LOG_ERROR("[PooledKVAppendStage] Pooled page append preparation refused");
            return false;
        }
        writePageRows(*write, k, v, written, page_rows, geometry);
        auto committed = write->commit();
        auto shared = committed.share();
        update->appendShared(std::move(shared), params_.kv_heads, params_.head_dim);
        written += page_rows;
    }
    auto snapshot = update->commit();
    if (!params_.table->bindPublication(snapshot, params_.request_id, params_.slot))
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled publication binding refused");
        return false;
    }
    auto ref = params_.table->refFor(snapshot, params_.request_id, params_.slot);
    if (!ref.valid())
    {
        LOG_ERROR("[PooledKVAppendStage] Pooled publication ref mint refused");
        return false;
    }
    params_.ref_out->ref = ref;
    params_.ref_out->snapshot = std::move(snapshot);
    return true;
}
StageDumpInfo PooledKVAppendStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    if (params_.K)
        info.addInput("K", params_.K, params_.K->rows(), params_.K->cols());
    if (params_.V)
        info.addInput("V", params_.V, params_.V->rows(), params_.V->cols());
    info.addScalarInt("layer_idx", params_.layer_idx);
    info.addScalarInt("request_id_low32", static_cast<int>(params_.request_id & 0xFFFFFFFFu));
    return info;
}
} // namespace llaminar2
