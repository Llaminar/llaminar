/**
 * @file ServingWindowCalibrator.h
 * @brief Shared startup calibration driver for single-GPU and multi-GPU CUDA serving windows.
 *
 * Runs the planned probes from ServingCostCalibration.h through the already-captured window
 * (1-token dummy prompts, greedy, fixed depth, zero stop tokens, gated with permitted=0 during
 * prefill so all P seats start decode in lockstep at position 1), fits the four affine cost
 * parameters in microseconds, resets all mutable device and seat state cleanly, and installs
 * the exact consensus ledger into serving_step::State.
 */
#pragma once

#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/ServingBatch.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/common/ServingCostCalibration.h"
#include "utils/Logger.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::serving_cost
{

/** @brief Extract calibration geometry from a GPU serving session geometry. */
[[nodiscard]] inline CalibrationGeometry calibrationGeometryOf(const GPUServingGeometry &g) noexcept
{
    return {
        .seats = g.seats,
        .most_body_rows = g.most_body_rows,
        .most_drafts = g.most_drafts,
        .block_drafts = g.block_drafts,
        .batched_block_drafts = g.batched_block_drafts,
        .mixed_block_verify = g.mixed_block_verify,
        .context = g.context,
        .frames = g.frames,
        .page_rows = g.page_rows
    };
}

/**
 * @brief Execute startup calibration probes on @p window, install the fitted ledger, and reset cleanly.
 *
 * @tparam Window CUDAServingWindowDevice or CUDAServingWindowGroup providing:
 *                prepareSeat(), runCalibrationWindow(), setStepCostLedger(), resetAfterCalibration().
 */
template <class Window>
[[nodiscard]] inline StepCostLedger calibrateServingWindow(Window &window, const GPUServingGeometry &g)
{
    const auto cg = calibrationGeometryOf(g);
    const auto probes = planCalibrationProbes(cg);
    if (probes.empty())
    {
        LOG_WARN("[Serving] Skipping startup cost-curve calibration (geometry cannot schedule speculative probe steps)");
        return {};
    }

    const auto started = std::chrono::steady_clock::now();
    // Give each dummy seat a distinct, deterministic vocabulary token outside any multimodal
    // image sentinel range so MoE routers exercise realistic expert diversity across seats
    // rather than collapsing all seats onto identical experts during k=0 baseline probes.
    const auto seatToken = [&](std::uint32_t seat) -> std::int32_t {
        if (g.vocabulary <= 1u) return 0;
        std::uint32_t tok = (17u + seat * 997u) % g.vocabulary;
        for (std::uint32_t tries = 0u; tries < 8u && g.image_tokens; ++tries)
        {
            const std::int32_t signed_tok = static_cast<std::int32_t>(tok);
            if (signed_tok < g.image_token ||
                static_cast<std::uint32_t>(signed_tok - g.image_token) >= g.image_tokens)
                break;
            tok = (tok + 131u) % g.vocabulary;
        }
        return static_cast<std::int32_t>(tok);
    };

    std::vector<CalibrationSample> samples;
    samples.reserve(probes.size());
    std::uint64_t next_id = 1u;
    std::uint32_t next_order = 1u;

    try
    {
        for (const auto &probe : probes)
        {
            window.resetAfterCalibration();

            ServingBatchRequest req{};
            req.prompt = {seatToken(0u)};
            req.max_new_tokens = static_cast<int>(probe.max_output);
            req.sampling.temperature = 0.0f;

            const auto policy = probe.draft_depth
                ? sampling_math::DeviceGenerationPolicy::fixed(static_cast<int>(probe.draft_depth))
                : sampling_math::DeviceGenerationPolicy::ordinary();
            std::vector<std::int32_t> depth(g.most_drafts ? sampling_math::kDeviceGenerationControlCount : 0u);
            if (!depth.empty() && !sampling_math::initialize_device_generation_control(
                    req.max_new_tokens, req.max_new_tokens, policy, depth.data()))
                throw std::logic_error("serving startup calibration: failed to initialize probe depth policy");

            std::vector<serving_step::Command> admit_cmds;
            std::vector<serving_step::Command> permit_cmds;
            admit_cmds.reserve(probe.seats);
            permit_cmds.reserve(probe.seats);
            std::string error;
            for (std::uint32_t seat = 0u; seat < probe.seats; ++seat)
            {
                req.id = next_id++;
                req.prompt[0] = seatToken(seat);
                if (!window.prepareSeat(static_cast<int>(seat), req, depth, error))
                    throw std::runtime_error("serving startup calibration: prepareSeat failed: " + error);

                serving_step::Command admit{};
                admit.kind = serving_step::Command::Kind::Admit;
                admit.seat = seat;
                admit.id = admit.request.id = req.id;
                admit.request.order = next_order++;
                admit.request.prompt_tokens = 1u;
                admit.request.max_output = probe.max_output;
                // Gate output emission during prefill so all P seats finish 1-token prefill in Phase::Ready
                // without decoding early, then enter Phase::Decode together at position 1.
                admit.request.permitted = 0u;
                admit.request.drafts = probe.draft_depth;
                admit_cmds.push_back(admit);

                serving_step::Command permit{};
                permit.kind = serving_step::Command::Kind::Permit;
                permit.seat = seat;
                permit.id = req.id;
                permit.outputs = probe.max_output;
                permit_cmds.push_back(permit);
            }

            double unused_us = 0.0;
            // Prefill all P 1-token prompts (first window carries Admit commands; each 1-step window prefills 1 seat).
            for (std::uint32_t i = 0u; i < probe.seats; ++i)
            {
                const std::span<const serving_step::Command> cmds =
                    i == 0u ? std::span<const serving_step::Command>(admit_cmds) : std::span<const serving_step::Command>{};
                if (!window.runCalibrationWindow(cmds, 1u, unused_us, error))
                    throw std::runtime_error("serving startup calibration: prefill step failed: " + error);
            }

            // Release all P seats into Phase::Decode simultaneously on the first decode launch.
            bool sent_permit = false;
            const auto runDecodeStep = [&](double &out_us) {
                const std::span<const serving_step::Command> cmds =
                    !sent_permit ? std::span<const serving_step::Command>(permit_cmds) : std::span<const serving_step::Command>{};
                sent_permit = true;
                if (!window.runCalibrationWindow(cmds, 1u, out_us, error))
                    throw std::runtime_error("serving startup calibration: decode step failed: " + error);
            };

            for (std::uint32_t w = 0u; w < probe.warmup_steps; ++w)
                runDecodeStep(unused_us);

            std::vector<double> durations;
            durations.reserve(probe.timed_steps);
            for (std::uint32_t t = 0u; t < probe.timed_steps; ++t)
            {
                double step_us = 0.0;
                runDecodeStep(step_us);
                durations.push_back(step_us);
            }
            samples.push_back({probe, medianDurationUs(std::move(durations))});
        }
    }
    catch (...)
    {
        try { window.resetAfterCalibration(); } catch (...) {}
        throw;
    }

    const StepCostLedger ledger = fitStepCostLedger(cg, samples);
    window.resetAfterCalibration();
    if (!ledger.valid())
        throw std::runtime_error("serving startup calibration: failed to fit a valid affine step cost ledger");
    window.setStepCostLedger(ledger);

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    std::string probe_summary;
    for (std::size_t i = 0u; i < samples.size(); ++i)
    {
        if (i) probe_summary += ", ";
        probe_summary += "(" + std::to_string(samples[i].probe.seats) + ","
            + std::to_string(samples[i].probe.draft_depth) + ")->"
            + std::to_string(static_cast<std::uint64_t>(std::llround(samples[i].step_us))) + "us";
    }
    const std::string slope_desc = ledger.target_knee_rows > 0u
        ? (std::to_string(ledger.target_row_us) + " us/row (knee=" + std::to_string(ledger.target_knee_rows)
           + " rows -> " + std::to_string(ledger.target_row_hi_us) + " us/row)")
        : (std::to_string(ledger.target_row_us) + " us/row");
    LOG_INFO("[Serving] Calibration probes (P,k->median): " << probe_summary);
    LOG_INFO("[Serving] Calibrated runtime step cost ledger on " << g.cards << " CUDA card"
             << (g.cards > 1u ? "s" : "") << " in " << elapsed_ms << " ms: "
             << "target_base=" << ledger.target_base_us << " us, "
             << "target_row=" << slope_desc << ", "
             << "draft_start=" << ledger.draft_start_us << " us, "
             << "draft_per=" << ledger.draft_per_us << " us/req");
    return ledger;
}

} // namespace llaminar2::serving_cost
