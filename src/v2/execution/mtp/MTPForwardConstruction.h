/**
 * @file MTPForwardConstruction.h
 * @brief Borrow original MTP construction inputs through the shared forward scope.
 *
 * This projection owns no tensor, stream, cache or request state. Its stack
 * lifetime is bounded by graph construction and each stage retains its original
 * immutable inputs. Device token/position owners exclude diagnostic host views.
 */
#pragma once
#include "kernels/common/PagedBodyRecorder.h"
#include "models/GraphTypes.h"
#include "execution/local_execution/graph/IGraphBuilder.h"

namespace llaminar2
{
/**
 * @brief Project the original sidecar input for existing reusable graph builders.
 * @param input Exact MTP pointer, geometry and construction-purpose declaration.
 * @return Borrowed forward input for one scoped construction interval.
 * @throws std::invalid_argument For an unknown construction purpose or inconsistent sidecar cache role.
 */
inline ForwardInput mtpForwardConstructionInput(const MTPForwardInput &input)
{
    if (input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
        !executableForwardSubmissionIntent(input.graph_submission_intent))
        throw std::invalid_argument("Unknown MTP graph construction intent");
    switch (input.capture_role)
    {
    case MTPSidecarCaptureRole::Full:
    case MTPSidecarCaptureRole::Chained:
        break;
    case MTPSidecarCaptureRole::KVOnly:
        if (!input.kv_cache_only)
            throw std::invalid_argument("KV-only sidecar cache role requires its original KV-only graph purpose");
        break;
    default:
        throw std::invalid_argument("Unknown original sidecar cache role");
    }
    if ((input.pooled_kv || input.pooled_kv_group) &&
        (!input.device.is_cpu() || input.kv_cache || input.first_sequence_index != 0 ||
         (input.pooled_kv ? input.pooled_kv_group || input.batch_size != 1
                          : input.pooled_kv_group->size() != static_cast<std::size_t>(input.batch_size))))
        throw std::invalid_argument("Pooled MTP needs one CPU seat per request and no ring cache");
    if (input.paged_body)
    {
        const auto &b = input.paged_body->binding();
        const bool counted_piece = !b.decode && b.piece != nullptr && input.batch_size == 1 &&
            input.sequence_lengths_device == reinterpret_cast<const std::int32_t *>(&b.piece->rows);
        if (!input.device.is_gpu() || input.kv_cache || input.pooled_kv || input.pooled_kv_group ||
            (input.sequence_lengths_device && !counted_piece))
            throw std::invalid_argument("A predictor body on a GPU has the page pool as the only owner of its KV");
    }
    ForwardInput result;
    result.paged_body = input.paged_body;
    result.pooled_kv = input.pooled_kv;
    result.pooled_kv_group = input.pooled_kv_group;
    result.mtp_sidecar_capture_role = input.kv_cache_only
        ? MTPSidecarCaptureRole::KVOnly : input.capture_role;
    result.graph_submission_intent = input.graph_submission_intent;
    result.token_ids = input.draft_token_ids_device ? nullptr : input.draft_token_ids;
    result.token_ids_device = input.draft_token_ids_device;
    result.position_ids = input.position_ids_device ? nullptr : input.position_ids;
    result.position_ids_device = input.position_ids_device;
    result.batch_size = input.batch_size;
    result.seq_len = input.seq_len;
    result.device = input.device;
    result.kv_cache = input.kv_cache;
    result.sequence_lengths = input.sequence_lengths;
    result.sequence_lengths_device = input.sequence_lengths_device;
    result.device_state_publication_stream = input.device_state_publication_stream;
    result.execution_phase = input.kv_cache_only
        ? ForwardExecutionPhase::Prefill : ForwardExecutionPhase::Decode;
    return result;
}
}
