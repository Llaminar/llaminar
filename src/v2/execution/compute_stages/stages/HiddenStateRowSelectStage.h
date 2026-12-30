/**
 * @file HiddenStateRowSelectStage.h
 * @brief Graph-capturable final hidden-state row selection stage.
 *
 * Copies one FP32 hidden-state row from a padded prefill bucket into a stable
 * one-row scratch tensor. The LM head can then always GEMM from row zero of the
 * scratch tensor, avoiding captured GEMM source offsets that would otherwise be
 * fixed to the first real length used by a bucket graph.
 *
 * Thread-safety: stage instances are not thread-safe; they are owned by one
 * ComputeGraph and updated by the forward execution engine on that graph's
 * execution thread.
 *
 * Lifecycle: dynamic replay uses a device scalar declared in graph workspace.
 * Replay setters update only host-side intent and mark the scalar dirty. The
 * GPU upload is performed from executeGPU(), after DeviceGraphExecutor has
 * rebound the current workspace manager and an explicit non-null stream.
 * Captured execution reads the already-resident device scalar and must not
 * record a host-to-device scalar copy. Device-owned request metadata uses
 * SelectionPolicy::DeviceResidentRequestLength instead: the captured row-copy
 * kernel reads the terminal row directly from a stable device length pointer,
 * with no host scalar, workspace allocation, or replay-time upload.
 *
 * Exact-shape graph checkpoints use SelectionPolicy::FixedDeviceRow. Their row
 * is immutable for the lifetime of the graph, so the selected index is encoded
 * directly in the captured D2D source address. Padded checkpoints use the
 * device-resident request-length policy above. Both policies declare no scalar
 * workspace, allocate no pinned host state, and introduce no H2D lifecycle
 * into graph capture.
 */

#pragma once

#include "../IComputeStage.h"
#include "../StageParamsBase.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../../memory/BufferId.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace llaminar2
{

    /**
     * @brief Selects the last real prefill row into a stable one-row buffer.
     *
     * CPU execution performs a direct memcpy. Production GPU execution either
     * encodes a fixed row in the captured D2D node or derives the terminal row
     * from a device-resident request length. The legacy dynamic-scalar policy is
     * retained only for CPU replay and must never create a GPU host mirror.
     */
    class HiddenStateRowSelectStage : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        static constexpr const char *WS_SELECTED_ROW_SCALAR = "hidden_row_select_selected_row_scalar";

        /**
         * @brief Select how the source row is owned across graph replays.
         */
        enum class SelectionPolicy : uint8_t
        {
            /**
             * @brief Mutate the row directly for CPU replay.
             *
             * GPU graphs must use FixedDeviceRow or
             * DeviceResidentRequestLength so row ownership remains on device.
             */
            DynamicDeviceScalar,

            /**
             * @brief Encode an immutable row directly in the GPU D2D copy.
             *
             * Graph diagnostic checkpoints use this policy. Their source row
             * is fixed by graph geometry, so introducing mutable host replay
             * state would add ownership machinery without adding capability.
             */
            FixedDeviceRow,

            /**
             * @brief Derive the terminal row from a resident request length.
             *
             * Padded single-request GPU graphs retain a fixed physical
             * `seq_len` while their real row count changes between replays.
             * The serving boundary already publishes that count into a
             * persistent device allocation. This policy makes that allocation
             * the only row owner: the captured copy kernel reads
             * `request_sequence_length_device[0]`, clamps it to the physical
             * graph shape for memory safety, and copies row `length - 1`.
             */
            DeviceResidentRequestLength,
        };

        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            const ITensor *input = nullptr; ///< Source hidden states [seq_len, d_model], FP32.
            ITensor *output = nullptr;      ///< Destination scratch row [1, d_model], FP32.
            int seq_len = 0;                ///< Fixed bucket sequence length.
            int d_model = 0;                ///< Hidden-state width.
            int selected_row_idx = -1;      ///< Initial selected row; -1 means seq_len - 1.
            SelectionPolicy selection_policy =
                SelectionPolicy::DynamicDeviceScalar; ///< Row ownership across graph replays.
            const int32_t *request_sequence_length_device = nullptr; ///< Stable device INT32 real-row count.

            std::optional<BufferId> input_buffer_id;  ///< Arena input binding, usually NORMALIZED.
            std::optional<BufferId> output_buffer_id; ///< Arena output binding, usually LM_HEAD_INPUT_ROW.
            enum class OutputLayout { ModelWidthRow, BorrowedWordPrefix };
            OutputLayout output_layout = OutputLayout::ModelWidthRow; ///< A borrowed prefix uses total owner capacity, not its logical stride.
            std::string workspace_buffer_name;        ///< Optional stable selected-row scalar buffer name.
        };

        explicit HiddenStateRowSelectStage(Params params);
        ~HiddenStateRowSelectStage() override;

        bool execute(IDeviceContext *ctx) override;
        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return params_.device_id.is_cpu() ? CPURetainedTeamMode::MasterSingle : CPURetainedTeamMode::None;
        }
        ComputeStageType type() const override { return ComputeStageType::ROW_SELECT; }
        size_t estimatedFlops() const override { return 0; }
        size_t estimatedMemoryBytes() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        StageDumpInfo buildDumpInfoImpl() const override;
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        CoherencePolicy coherencePolicy() const override
        {
            return (params_.input_buffer_id || params_.output_buffer_id)
                       ? CoherencePolicy::FULL
                       : CoherencePolicy::NONE;
        }
        bool hasPrefillReplayParams() const override
        {
            return params_.selection_policy ==
                   SelectionPolicy::DynamicDeviceScalar;
        }
        WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override;
        void bindWorkspace(DeviceWorkspaceManager *workspace) override;
        void unbindWorkspace() override;
        bool hasWorkspace() const override { return bound_workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return bound_workspace_; }
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return params_.device_id.is_gpu() &&
                           params_.selection_policy ==
                               SelectionPolicy::DynamicDeviceScalar
                       ? GraphLaunchPreparationPolicy::CaptureAndReplay
                       : GraphLaunchPreparationPolicy::None;
        }

        /**
         * @brief Update selected source row for fixed-bucket prefill replay.
         *
         * @param replay Real-token and bucket metadata for the next prefill graph launch.
         */
        void updatePrefillReplayParams(const PrefillReplayParams &replay) override;

        /** @return Immutable original row policy and arena roles for cold graph contraction. */
        [[nodiscard]] const Params &declaration() const noexcept { return params_; }

        /// @brief Return the currently selected source row, mainly for tests.
        int selectedRowForTesting() const { return selected_row_idx_; }

        /// @brief Return the immutable row-ownership policy, mainly for graph-construction tests.
        SelectionPolicy selectionPolicyForTesting() const
        {
            return params_.selection_policy;
        }

        /// @brief Return the borrowed device length owner, mainly for graph-construction tests.
        const int32_t *requestSequenceLengthDeviceForTesting() const
        {
            return params_.request_sequence_length_device;
        }

        /**
         * @brief Update the selected source row for direct graph replay users.
         *
         * The workspace buffer name remains stable; this method never dereferences
         * a bound workspace. executeGPU() consumes the dirty value after the
         * executor binds the current workspace and stream.
         */
        void setSelectedRowForReplay(int selected_row_idx);

    private:
        struct GpuParamState;

        Params params_;
        int selected_row_idx_ = 0;
        std::unique_ptr<GpuParamState> gpu_state_;
        DeviceWorkspaceManager *bound_workspace_ = nullptr;
        uint32_t workspace_slice_id_ = 0;

        int normalizeSelectedRow(int requested_row) const;
        std::string selectedRowScalarBufferName() const;
        bool validateCommon(TensorBase **input_base, TensorBase **output_base);
        bool executeCPU(TensorBase *input_base, TensorBase *output_base);
        bool executeGPU(TensorBase *input_base, TensorBase *output_base);
        bool ensureGpuParamStateInitialized();
        bool uploadGpuSelectedRow();
        void refreshPinnedSelectedRow();
        void releaseGpuParamState();
    };

} // namespace llaminar2
