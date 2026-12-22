/**
 * @file DeepSeekV4SpeculativeAdmission.h
 * @brief One cold declaration of a resolved drafter for live startup and automatic planning.
 */
#pragma once

namespace llaminar2
{
class ModelLoader;
class PlanningModelMetadata;
struct DevicePlanConfig;
} // namespace llaminar2

namespace llaminar2::deepseek4
{
class SpeculativePlan;

/**
 * @brief Attach the drafter's weights, workspace and banks to its participant's memory input.
 * @param loader Loader whose drafter source is bound and active; only its directory is read.
 * @param target Published metadata of the same target and drafter pair.
 * @param plan Resolved method, depth policy and retained widths.
 * @param targetSupport Sampling support to retain, clamped to the vocabulary.
 * @param[in,out] participant One continuation owner; it receives the declaration of its backend.
 * @param members Owners in the target's local tensor-parallel domain. Each declares its own copy of the drafter.
 * @details Planner and runner must quote identical bytes, so neither builds this input itself.
 */
void declareSpeculativeMemory(ModelLoader &loader, const PlanningModelMetadata &target, const SpeculativePlan &plan,
    int targetSupport, DevicePlanConfig &participant, int members = 1);
} // namespace llaminar2::deepseek4
