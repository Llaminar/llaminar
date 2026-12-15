/**
 * @file RCCLDynamicLoader.h
 * @brief Dynamic loader for RCCL library using dlopen/dlsym
 *
 * This module loads RCCL at runtime using dlopen with RTLD_LOCAL to isolate
 * RCCL symbols from NCCL. Both libraries export identical symbol names
 * (ncclAllReduce, ncclCommInitRank, etc.), and using RTLD_LOCAL prevents
 * symbol conflicts in the global namespace.
 *
 * Without dynamic loading, whichever library loads first would shadow the
 * other's symbols, causing NVIDIA code to call AMD's RCCL or vice versa.
 * Dependency selection belongs to CMake's RCCL_LIBRARY; runtime loading never
 * searches for a substitute if that configured installation is unavailable.
 * The selected path remains owned with its callbacks until explicit unload;
 * a live handle cannot certify a different or empty requested selection.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "collective/NativeCollectiveBytes.h"

#include <cstddef>
#include "../NativeCollectiveRows.h"
#include "RCCLHostTransportStorage.h"
#include <string>

namespace llaminar2
{
    namespace rccl_dynamic
    {
        /**
         * @brief Load the exact selected RCCL dependency with isolated symbols.
         * @param library_path Explicit absolute diagnostic DSO path, or nullptr for the
         *        exact RCCL_LIBRARY selected by CMake. No alternate DSO is tried.
         * @return True for the same retained path or complete required-symbol
         *         admission; false for invalid/different selection or load failure.
         * Empty explicit paths always reject, including after successful loading.
         * Repeated identical selection retains the handle; different paths reject
         * until unload retires both selection identity and borrowed callbacks.
         *
         * The library is loaded with RTLD_NOW | RTLD_LOCAL to:
         * - RTLD_NOW: Resolve all symbols immediately (fail fast on missing symbols)
         * - RTLD_LOCAL: Keep symbols in local namespace (avoid conflicts with NCCL)
         */
        bool load(const char *library_path = nullptr);

        /**
         * @brief Retire the selected path and all callbacks before closing its DSO.
         * Native operations must have retired before this call. Callback clearing
         * preserves failed-partial-load safety; a later load can bind a new path.
         */
        void unload();

        /**
         * @brief Check if RCCL is loaded
         */
        bool isLoaded();

        /**
         * @brief Get error message from last failed operation
         */
        const char *getLastError();

        // =========================================================================
        // RCCL Type Definitions (matching rccl.h / nccl.h API)
        // =========================================================================

        // Opaque types - we don't need the actual structure, just pointers
        using ncclComm_t = void *;

        // ncclUniqueId is a 128-byte structure (same as NCCL)
        struct ncclUniqueId
        {
            char internal[128];
        };

        // Result codes (same as NCCL)
        enum ncclResult_t
        {
            ncclSuccess = 0,
            ncclUnhandledCudaError = 1,
            ncclSystemError = 2,
            ncclInternalError = 3,
            ncclInvalidArgument = 4,
            ncclInvalidUsage = 5,
            ncclRemoteError = 6,
            ncclInProgress = 7,
            ncclNumResults = 8
        };

        // Data types (same as NCCL)
        enum ncclDataType_t
        {
            ncclInt8 = 0,
            ncclChar = 0,
            ncclUint8 = 1,
            ncclInt32 = 2,
            ncclInt = 2,
            ncclUint32 = 3,
            ncclInt64 = 4,
            ncclUint64 = 5,
            ncclFloat16 = 6,
            ncclHalf = 6,
            ncclFloat32 = 7,
            ncclFloat = 7,
            ncclFloat64 = 8,
            ncclDouble = 8,
            ncclBfloat16 = 9,
            ncclNumTypes = 10
        };

        // Native reduction ordinals, independently compiler-checked against the configured vendor header.
        // Internal backend wrapper op codes are translated separately and are not these ABI values.
        // Reduction operations (same as NCCL)
        enum ncclRedOp_t
        {
            ncclSum = 0,
            ncclProd = 1,
            ncclMax = 2,
            ncclMin = 3,
            ncclAvg = 4,
            ncclNumOps = 5
        };

        // =========================================================================
        // RCCL API Function Wrappers
        // =========================================================================

        // Unique ID management
        /** @return True only from the compiler/header-checked native reduction ABI TU. */
        bool configuredReductionABIContract() noexcept;

        ncclResult_t ncclGetUniqueId(ncclUniqueId *uniqueId);

        // Communicator management
        ncclResult_t ncclCommInitRank(ncclComm_t *comm, int nranks, ncclUniqueId commId, int rank);
        /**
         * @brief Initialize one rank with an explicit RCCL CTA channel budget via ncclCommInitRankConfig.
         * @param comm Output communicator handle for this rank.
         * @param nranks Total clique size.
         * @param commId Shared unique clique identity.
         * @param rank Zero-based rank coordinate within the clique.
         * @param min_ctas Minimum cooperative channel CTAs (>= 1).
         * @param max_ctas Maximum cooperative channel CTAs (>= min_ctas).
         * @return Native RCCL status; missing config ABI fails closed without fallback.
         */
        ncclResult_t ncclCommInitRankWithChannelBudget(
            ncclComm_t *comm, int nranks, ncclUniqueId commId, int rank, int min_ctas, int max_ctas);
        /**
         * @brief Check if ncclCommInitRankConfig and ncclGetVersion are available in loaded RCCL.
         */
        bool isCommInitRankConfigAvailable();
        ncclResult_t ncclCommInitAll(ncclComm_t *comms, int ndev, const int *devlist);
        ncclResult_t ncclCommDestroy(ncclComm_t comm);

        /**
         * @brief Abort and destroy a communicator without coordinated shutdown
         *
         * Unlike ncclCommDestroy, ncclCommAbort does not require coordination
         * with other ranks and safely handles partially-initialized or unused
         * communicators. This avoids null-pointer dereferences in the ROCm CLR
         * runtime when destroying communicators that never performed operations.
         *
         * @param comm Communicator to abort (may be unused/partially initialized)
         * @return ncclSuccess on success
         * @note Optional symbol - may not be available in older RCCL versions.
         *       Use isCommAbortAvailable() to check before calling.
         */
        ncclResult_t ncclCommAbort(ncclComm_t comm);

        /**
         * @brief Check if ncclCommAbort is available in the loaded RCCL library
         */
        bool isCommAbortAvailable();

        /**
         * @brief Finalize a communicator before destroying it (NCCL 2.14+ API)
         *
         * ncclCommFinalize marks the communicator as no longer in use and allows
         * RCCL to clean up internal async resources. Must be followed by
         * ncclCommDestroy after all streams have been synchronized.
         *
         * @param comm Communicator to finalize
         * @return ncclSuccess on success
         */
        ncclResult_t ncclCommFinalize(ncclComm_t comm);

        /**
         * @brief Check if ncclCommFinalize is available in the loaded RCCL library
         */
        bool isCommFinalizeAvailable();

        ncclResult_t ncclCommCount(const ncclComm_t comm, int *count);
        ncclResult_t ncclCommCuDevice(const ncclComm_t comm, int *device);
        ncclResult_t ncclCommUserRank(const ncclComm_t comm, int *rank);

        /**
         * @brief Read native transport ownership without transfers or a shadow ledger.
         * @param comm Initialized communicator, quiescent at setup/result collection.
         * @param receipt Caller-owned fixed ABI record; its identity is checked.
         * @return Native query result; unavailable or incompatible evidence fails.
         * @note Diagnostic only. Never use observed extents for allocation admission.
         */
        ncclResult_t hostTransportStorage(ncclComm_t comm, RCCLHostTransportStorage &receipt);

        // Error handling
        const char *ncclGetErrorString(ncclResult_t result);

        // Collective operations
        ncclResult_t ncclAllReduce(const void *sendbuff, void *recvbuff, size_t count,
                                   ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                   void *stream);

        ncclResult_t ncclBroadcast(const void *sendbuff, void *recvbuff, size_t count,
                                   ncclDataType_t datatype, int root, ncclComm_t comm,
                                   void *stream);

        ncclResult_t ncclReduce(const void *sendbuff, void *recvbuff, size_t count,
                                ncclDataType_t datatype, ncclRedOp_t op, int root,
                                ncclComm_t comm, void *stream);

        ncclResult_t ncclAllGather(const void *sendbuff, void *recvbuff, size_t sendcount,
                                   ncclDataType_t datatype, ncclComm_t comm, void *stream);

        ncclResult_t ncclReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount,
                                       ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                       void *stream);

        /** @brief Publish only original native abort words; no destruction or reset.
         * @param comm Original retained communicator.
         * @return Native status; missing completed-family signal is a hard rejection.
         */
        ncclResult_t signalNativeCompletionAbort(ncclComm_t comm);

        /** @brief Borrow immutable pointers from the exact original native communicator.
         * @param comm Original retained communicator, not a device ordinal.
         * @param original Host output for immutable device pointer identity; no value is read.
         * @return Explicit native status; missing completed ABI never falls back.
         */
        ncclResult_t nativeCompletionAuthority(ncclComm_t comm, ncclLlaminarCompletionAuthority* original);

        /** @brief Query immutable observation storage from the already admitted native library.
         * @param shape Host geometry output; contains no live device state.
         * @return Native status; missing original diagnostic symbol fails closed.
         */
        ncclResult_t nativeP2pProgressGeometry(ncclLlaminarP2pProgressShape* shape);

        /** @brief Observe existing original connector progress on its ordered explicit stream.
         * @param original Immutable identity borrowed from the strongly retained actual cohort.
         * @param peer Actual distinct original coordinate.
         * @param snapshot Persistent PMA-admitted output, retained until terminal completion.
         * @param bytes Exact native geometry from nativeP2pProgressGeometry.
         * @param stream Exact original stream ordered after observed work.
         * @return Native launch status. The terminal test readout never controls inference.
         */
        ncclResult_t nativeP2pProgressSnapshot(ncclLlaminarCompletionAuthority original,
            int peer,ncclLlaminarP2pProgress* snapshot,std::size_t bytes,void* stream);

        /** @brief Submit only the named original communicator edge with device-owned live bytes.
         * @param payload Exact local bank. @param bytes Original count/slice descriptor.
         * @param edge Original endpoints. @param participant Actual local coordinate.
         * @param comm Same admitted original communicator. @param stream Exact non-null stream.
         * @return Original native status; no route search or count read occurs. */
        ncclResult_t nativeTransferBytes(void* payload,const NativeCollectiveBytes& bytes,
            NativeByteEdge edge,int participant,ncclComm_t comm,void* stream);

        /**
         * @brief Enqueue one typed original fixed/prefix/slice native Broadcast.
         * @param send Original source bank; only root contributes payload.
         * @param receive Original local destination bank.
         * @param bytes Checked borrowed communication metadata and bounds.
         * @param root Original native communicator root.
         * @param comm Original retained native communicator.
         * @param stream Exact original CUDA/HIP stream.
         * @return Native status; an absent selected counted ABI fails explicitly.
         */
        ncclResult_t nativeBroadcastBytes(const void* send, void* receive,
            const NativeCollectiveBytes& bytes, int root, ncclComm_t comm, void* stream);

        /**
         * @brief Record exact live rows through the canonical native dependency ABI.
         * @param operation Native collective, never an emulated transport.
         * @param send Input bank; only allreduce may alias the output.
         * @param receive Output bank with immutable capacity-sized rank strides.
         * @param rows Borrowed ordered device count or an exact fully-live range.
         * @param datatype Native scalar/wire representation.
         * @param op Native reduction operation (ignored for gather).
         * @param payload_bytes Optional persistent passive device payload counter.
         * @param comm Existing initialized node-local communicator.
         * @param stream Exact non-null CUDA/HIP stream.
         * @return Native enqueue result; a missing live-extent ABI fails closed.
         */
        ncclResult_t nativeRows(
            NativeRowCollective operation, const void *send, void *receive,
            const NativeCollectiveRows &rows, ncclDataType_t datatype, ncclRedOp_t op,
            unsigned long long *payload_bytes, ncclComm_t comm, void *stream);

        // Point-to-point operations
        ncclResult_t ncclSend(const void *sendbuff, size_t count, ncclDataType_t datatype,
                              int peer, ncclComm_t comm, void *stream);

        ncclResult_t ncclRecv(void *recvbuff, size_t count, ncclDataType_t datatype,
                              int peer, ncclComm_t comm, void *stream);

        // Group operations
        ncclResult_t ncclGroupStart();
        ncclResult_t ncclGroupEnd();

    } // namespace rccl_dynamic
} // namespace llaminar2
