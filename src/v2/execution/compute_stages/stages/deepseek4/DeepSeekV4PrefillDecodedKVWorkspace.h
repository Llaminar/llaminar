/** @file DeepSeekV4PrefillDecodedKVWorkspace.h
 *  @brief The named PMA quote shared by DSV4 sparse lowering and model planning. */
#pragma once
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"

namespace llaminar2::deepseek4
{
    /** @brief The capture bank is scratch overlaid over serial layers, never persisted across chunks. */
    inline WorkspaceDescriptor prefillDecodedKVDescriptor(const PrefillDecodedKVLayout &layout)
    {
        WorkspaceDescriptor descriptor{kPrefillDecodedKVBank, layout.bytes(), kDecodedKVAlignment, true,
            WorkspaceExecutionRegime::PrefillOnly};
        descriptor.alias_with = prefillLaunchScratchAliases();
        return descriptor;
    }
}
