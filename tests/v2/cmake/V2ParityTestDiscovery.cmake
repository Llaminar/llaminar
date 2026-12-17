# =============================================================================
# @file V2ParityTestDiscovery.cmake
# @brief Generate exact CTest registrations from the linked executable in script mode.
#
# POST_BUILD helper script: runs a GTest binary with --gtest_list_tests
# (no mpirun), parses the output, and generates a CTest include file with
# isolated focused tests plus backend-grouped ProductionParity campaigns.
# Production binaries identify their model/scope and matrix role, never one
# placement, precision, or MTP cell. Discovery enforces that role before it
# publishes campaign registrations; focused-only binaries remain independent.
# The original native MPI owner wraps every focused/campaign process world;
# bounded metadata hashes keep exact long logical names out of filesystem components.
# FullSourceAdmission, CandidateSourceAdmission, RejectUnsupportedSourceAdmission
# and RejectCapacitySourceAdmission
# are setup-only contracts:
# each retains exact model
# dependencies and backend startup isolation without numerical-reference labels
# or campaign admission. The real fixture still owns materialization/teardown.
# Console parameter comments are opaque and may contain truncated JSON. Remove
# them before converting lines to a CMake list: unmatched brackets in comments
# otherwise absorb later test names. Structured parameters belong exclusively
# to Google's complete JSON export, not this registration-name parser.
#
# Inputs (via -D):
#   MODEL_FREE_NATIVE - Explicit model-free original singleton codec discovery
#   NATIVE_BACKENDS  - Configured compiled CUDA/ROCm families (no codec roster)
#   TEST_EXECUTABLE  - Full path to the GTest binary registered in CTest
#   DISCOVERY_EXECUTABLE - Optional host-portable listing binary (defaults to
#                      TEST_EXECUTABLE) so cross-ISA builds can discover
#                      compiled format inventories without executing target-ISA
#                      instructions on the build host.
#   CTEST_FILE       - Output .cmake file to generate
#   MPI_SESSION_HELPER - Exact built original native MPI owner executable
#   MPI_SESSION_ROOT - Absolute build-owned parent for per-test session bases
#   TEST_PREFIX      - CTest name prefix (e.g. V2_Integration_Parity_Qwen2_SingleDevice)
#   LABELS           - Semicolon-separated CTest labels
#   MPI_PROCS        - Number of MPI processes for test execution
#   NUM_SOCKETS      - Detected CPU socket count
#   CORES_PER_SOCKET - Cores per socket
#   WORKING_DIR      - Working directory for tests
#   TIMEOUT          - Optional ordinary focused-test timeout in seconds
#   SOURCE_ADMISSION_TIMEOUT - Optional source-only setup deadline; takes precedence
#   PRODUCTION_PERF_STATS_FILTER - Optional campaign PerfStats domains
#   PRODUCTION_ISOLATED_TESTS_SERIALIZED - Pipe-separated literal GTest-name
#                         fragments whose matching cells require a fresh MPI
#                         application lifetime
#   MODEL_FILES_SERIALIZED - Pipe-separated GGUF inputs owned by this binary
#   SOURCE_ADMISSION_MTP_SOURCE_KIND - Embedded or Paired for active source cells
#   SOURCE_ADMISSION_MTP_MODEL_FILES_SERIALIZED - External Paired predictor inputs only
#   <BACKEND>_MODEL_FILES_SERIALIZED - Additional inputs for that backend
# =============================================================================

# A cmake -P process starts with its own policy scope. Use the same floor
# that provides CTest timeout signals and grace periods for native MPI owners.
cmake_minimum_required(VERSION 3.27)

# A selected preflight-only placeholder must fail, while CTest inventory and
# unrelated label selections remain usable before this target's first build.
if(NATIVE_DISCOVERY_REQUIRED)
    message(FATAL_ERROR "Build ${NATIVE_DISCOVERY_REQUIRED} before required native codec discovery")
endif()

# The 75-minute economy requirement is a reporting target, never an execution
# timeout. This separate ceiling exists only to terminate a stuck standalone
# campaign; the aggregate runner applies the same safety horizon to the matrix.
set(_production_campaign_completion_timeout_seconds 21600)

# The original owner and builder namespace are mandatory registration inputs.
# No runtime search or global /tmp directory may substitute for either one.
if(NOT IS_ABSOLUTE "${MPI_SESSION_HELPER}" OR NOT EXISTS "${MPI_SESSION_HELPER}" OR IS_DIRECTORY "${MPI_SESSION_HELPER}")
    message(FATAL_ERROR "Parity discovery requires its exact built MPI_SESSION_HELPER")
endif()
if(NOT IS_ABSOLUTE "${MPI_SESSION_ROOT}")
    message(FATAL_ERROR "Parity discovery requires its absolute build-owned MPI_SESSION_ROOT")
endif()

# --- Run the binary to discover tests (no mpirun needed) --------------------
set(_discovery_executable "${TEST_EXECUTABLE}")
if(DEFINED DISCOVERY_EXECUTABLE AND NOT "${DISCOVERY_EXECUTABLE}" STREQUAL "")
    if(NOT IS_ABSOLUTE "${DISCOVERY_EXECUTABLE}" OR NOT EXISTS "${DISCOVERY_EXECUTABLE}" OR IS_DIRECTORY "${DISCOVERY_EXECUTABLE}")
        message(FATAL_ERROR "V2ParityTestDiscovery: Invalid DISCOVERY_EXECUTABLE: ${DISCOVERY_EXECUTABLE}")
    endif()
    set(_discovery_executable "${DISCOVERY_EXECUTABLE}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env
        "HWLOC_COMPONENTS=-gl,-opencl"
        "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1"
        "${_discovery_executable}" --gtest_list_tests
    OUTPUT_VARIABLE _test_list_output
    ERROR_VARIABLE _discovery_error
    RESULT_VARIABLE _result
    TIMEOUT 30
)

if(NOT _result EQUAL 0)
    message(FATAL_ERROR "V2ParityTestDiscovery: Failed to list tests from ${_discovery_executable} (exit ${_result}): ${_discovery_error}")
endif()

# --- Parse gtest_list_tests output -------------------------------------------
# Format:
#   SuiteName.
#     TestMethod/ConfigName  # GetParam() = ...
#     TestMethod/AnotherConfig
#   AnotherSuite.
#     ...
#
# Full test name = <suite_line><case_line_trimmed>  (suite ends with '.')

set(_current_suite "")
set(_all_tests "")

string(REGEX REPLACE "  #[^\n]*" "" _test_names_output "${_test_list_output}")
string(REPLACE "\n" ";" _lines "${_test_names_output}")
foreach(_line IN LISTS _lines)
    # Skip empty lines
    if("${_line}" STREQUAL "")
        continue()
    endif()

    # Check if this is a suite line (does not start with whitespace)
    string(REGEX MATCH "^[^ ]" _is_suite "${_line}")
    # Regex matches are strings, not booleans: a suite beginning with N
    # matches "N", which CMake otherwise interprets as false.
    if(NOT "${_is_suite}" STREQUAL "")
        # Suite line: strip trailing whitespace, keep the trailing dot
        string(STRIP "${_line}" _current_suite)
    else()
        # Parameter comments were removed before list conversion above.
        string(STRIP "${_line}" _case_name)

        if(NOT "${_case_name}" STREQUAL "" AND NOT "${_current_suite}" STREQUAL "")
            # Full GTest name: SuiteName.TestCase  (suite already has trailing dot)
            set(_full_name "${_current_suite}${_case_name}")
            list(APPEND _all_tests "${_full_name}")
        endif()
    endif()
endforeach()

list(LENGTH _all_tests _test_count)
if(_test_count EQUAL 0)
    message(FATAL_ERROR "V2ParityTestDiscovery: No tests discovered from ${TEST_EXECUTABLE}")
endif()

# Shared startup environment remains identical for parity and native replay.
include(${CMAKE_CURRENT_LIST_DIR}/V2ParityEnvironment.cmake)
if(NOT CORES_PER_SOCKET MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "V2ParityTestDiscovery requires checked affinity-visible cores/socket; no default geometry is admitted")
endif()

set(_env_vars
    "LLAMINAR_TEST_MPI_SESSION_HELPER=${MPI_SESSION_HELPER}"
    "LLAMINAR_LOG_LEVEL=DEBUG"
    "LLAMINAR_TP_COLLECT_TIMEOUT_MS=30000"
    "HWLOC_COMPONENTS=-gl,-opencl"
    "OMP_NUM_THREADS=${CORES_PER_SOCKET}"
    "OMP_PLACES=sockets"
    "OMP_PROC_BIND=close"
    "OMP_NESTED=false"
    "OMP_DYNAMIC=false"
    "KMP_AFFINITY=granularity=fine,compact,1,0"
    "KMP_BLOCKTIME=0"
    "MKL_NUM_THREADS=${CORES_PER_SOCKET}"
    "MKL_DYNAMIC=false"
    "OMPI_MCA_mpi_leave_pinned=1"
    "OMPI_MCA_btl_openib_allow_ib=1"
)

# Model-free native codecs reuse this parser and original process guardian.
# The compiled ValuesIn(canonical formats) registration owns the codec roster;
# CMake selects backend families only and never copies the format table.
if(MODEL_FREE_NATIVE)
    if(NOT NATIVE_BACKENDS OR NOT MPI_PROCS EQUAL 1 OR
       NOT TIMEOUT MATCHES "^[1-9][0-9]*$" OR TIMEOUT GREATER 120)
        message(FATAL_ERROR "Native codec discovery requires backends, singleton ownership and deadline <=120")
    endif()
    v2_parity_escape_literal(_native_working_directory "${WORKING_DIR}")
    set(_seen_backends "")
    set(_output "# Compiled model-free native codec registrations; do not edit.\n")
    foreach(_backend IN LISTS NATIVE_BACKENDS)
        if(NOT _backend MATCHES "^(CUDA|ROCm)$" OR _backend IN_LIST _seen_backends)
            message(FATAL_ERROR "Invalid or duplicate native backend: ${_backend}")
        endif()
        list(APPEND _seen_backends "${_backend}")
        string(TOLOWER "${_backend}" _family)
        set(_selected "")
        foreach(_full_name IN LISTS _all_tests)
            if(_full_name MATCHES "^AllNativeCodecs/NativeFixedHeadPipelineFormats\\.${_backend}2/")
                if(NOT _full_name MATCHES "^AllNativeCodecs/NativeFixedHeadPipelineFormats\\.${_backend}2/([A-Za-z0-9_]+)$")
                    message(FATAL_ERROR "Malformed native codec selection: ${_full_name}")
                endif()
                set(_codec "${CMAKE_MATCH_1}")
                if(_codec IN_LIST _selected)
                    message(FATAL_ERROR "Duplicate native codec selection: ${_full_name}")
                endif()
                list(APPEND _selected "${_codec}")
                set(_ctest_name "${TEST_PREFIX}_${_backend}2Formats_${_codec}")
                string(SHA256 _session_component "${TEST_EXECUTABLE}\n${_ctest_name}")
                set(_session_base "${MPI_SESSION_ROOT}/${_session_component}")
                file(MAKE_DIRECTORY "${_session_base}")
                set(_cmd "${MPI_SESSION_HELPER}" --session-base "${_session_base}" --
                    "${TEST_EXECUTABLE}" "--pipeline-native-family=${_family}"
                    --pipeline-native-degree=2 "--gtest_filter=${_full_name}")
                set(_cmd_str "")
                foreach(_arg IN LISTS _cmd)
                    v2_parity_escape_literal(_escaped "${_arg}")
                    string(APPEND _cmd_str " \"${_escaped}\"")
                endforeach()
                string(APPEND _output "add_test(\"${_ctest_name}\"${_cmd_str})\n")
                set(_native_labels ${LABELS} ${_backend} ProcessOwned)
                list(REMOVE_DUPLICATES _native_labels)
                set(_native_environment ${_env_vars})
                foreach(_property IN ITEMS _native_labels _native_environment)
                    v2_parity_escape_literal(${_property} "${${_property}}")
                endforeach()
                string(APPEND _output "set_tests_properties(\"${_ctest_name}\" PROPERTIES\n"
                    " LABELS \"${_native_labels}\"\n ENVIRONMENT \"${_native_environment}\"\n"
                    " WORKING_DIRECTORY \"${_native_working_directory}\"\n TIMEOUT ${TIMEOUT}\n"
                    " TIMEOUT_SIGNAL_NAME SIGTERM\n TIMEOUT_SIGNAL_GRACE_PERIOD 36\n"
                    " PROCESSORS 4\n RESOURCE_LOCK Integration_Serial\n"
                    " FAIL_REGULAR_EXPRESSION \"0 tests? from 0 test suites?;\\\\[ *SKIPPED *\\\\]\"\n")
                if(_backend STREQUAL "ROCm")
                    string(APPEND _output " ENVIRONMENT_MODIFICATION \"HSA_OVERRIDE_GFX_VERSION=unset:\"\n")
                endif()
                string(APPEND _output ")\n")
            endif()
        endforeach()
        if(NOT _selected)
            message(FATAL_ERROR "Missing compiled native codec family: ${_backend}")
        endif()
        # Backend symmetry is checked from compiled names, without another roster.
        list(SORT _selected)
        if(DEFINED _original_codec_selection AND NOT _selected STREQUAL _original_codec_selection)
            message(FATAL_ERROR "Native backend codec populations differ")
        endif()
        set(_original_codec_selection "${_selected}")
    endforeach()
    file(WRITE "${CTEST_FILE}" "${_output}")
    return()
endif()

# --- Establish the default MPI world ----------------------------------------
if(NOT MPI_PROCS)
    set(MPI_PROCS 1)
endif()

v2_parity_environment_deserialize(_explicit_environment "${ENVIRONMENT_SERIALIZED}")

# --- Establish parity-only instrumentation policy ---------------------------

if(NOT PRODUCTION_PERF_STATS_FILTER)
    # The standard campaign owns graph, MTP, prefix, and ExpertOverlay path
    # evidence even when a particular typed cell disables one of those axes.
    # Enabling the producers is not policy selection: the generated C++ case
    # remains the sole runtime authority, while zero counters are meaningful
    # evidence for Static/no-MTP cells.
    set(PRODUCTION_PERF_STATS_FILTER
        "forward_graph,mtp,prefix_cache,moe_rebalance,moe_overlay_residency,moe_placement,immutable_lookup,qsa")
endif()

# Immutable lookup reuse is a shared production-fixture invariant, including
# ordinary numerical cells. Its actual source/remote enqueue counters must not
# disappear when a target supplies an explicit numerical-domain filter.
if(NOT PRODUCTION_PERF_STATS_FILTER MATCHES "(^|,)ngram_lookup(,|$)")
    string(APPEND PRODUCTION_PERF_STATS_FILTER ",ngram_lookup")
endif()

# Source admission and focused native exact replay share this explicit source intent. Embedded MTP
# needs no external predictor; Paired MTP must name its own source closure.
# Do not infer this from a model name or impose paired GGUFs on future embedded MTP.
if(SOURCE_ADMISSION_MTP_SOURCE_KIND AND
   NOT SOURCE_ADMISSION_MTP_SOURCE_KIND MATCHES "^(Embedded|Paired)$")
    message(FATAL_ERROR "Invalid SOURCE_ADMISSION_MTP_SOURCE_KIND: ${SOURCE_ADMISSION_MTP_SOURCE_KIND}")
endif()
if(SOURCE_ADMISSION_MTP_MODEL_FILES_SERIALIZED AND
   NOT SOURCE_ADMISSION_MTP_SOURCE_KIND STREQUAL "Paired")
    message(FATAL_ERROR "External source-admission MTP inputs require Paired source kind")
endif()

# Normalize the binary-owned model manifest once. Production campaigns expose
# the same list through REQUIRED_FILES for machine-readable aggregate discovery
# and through an environment contract for runtime path-remap validation.
foreach(_model_scope IN ITEMS COMMON CPU CUDA ROCM SOURCE_ADMISSION_MTP)
    if(_model_scope STREQUAL "COMMON")
        set(_serialized_scope_models "${MODEL_FILES_SERIALIZED}")
    else()
        set(_serialized_scope_models
            "${${_model_scope}_MODEL_FILES_SERIALIZED}")
    endif()
    set(_production_model_files_${_model_scope} "")
    if(_serialized_scope_models)
        string(REPLACE "|" ";" _declared_model_files
            "${_serialized_scope_models}")
    else()
        set(_declared_model_files "")
    endif()
    foreach(_model_file IN LISTS _declared_model_files)
        if(IS_ABSOLUTE "${_model_file}")
            get_filename_component(_model_file_absolute "${_model_file}" ABSOLUTE)
        else()
            get_filename_component(
                _model_file_absolute "${_model_file}" ABSOLUTE
                BASE_DIR "${WORKING_DIR}")
        endif()
        list(APPEND _production_model_files_${_model_scope}
            "${_model_file_absolute}")
    endforeach()
    list(REMOVE_DUPLICATES _production_model_files_${_model_scope})
endforeach()

set(_all_production_model_files
    ${_production_model_files_COMMON}
    ${_production_model_files_CPU}
    ${_production_model_files_CUDA}
    ${_production_model_files_ROCM})
list(REMOVE_DUPLICATES _all_production_model_files)

# Graph-native parity is only meaningful when the captured production graph
# path is admitted.  Keep the full KV context capacity independent from the
# resident activation bucket: runtime planning chooses the largest fitting
# bucket and long prompts are scheduled through those bounded captures.
set(_graph_native_capture_env "")
if("${LABELS}" MATCHES "GraphNative")
    set(_graph_native_capture_env
        "LLAMINAR_GPU_GRAPHS=1"
        "LLAMINAR_PREFILL_GRAPH_BUCKETS=1"
        "LLAMINAR_PREFILL_GRAPH_REQUIRED=1")
    list(APPEND _env_vars ${_graph_native_capture_env})
endif()

# --- Generate CTest include file --------------------------------------------
set(_output "# Auto-generated by V2ParityTestDiscovery.cmake\n")
string(APPEND _output "# Source: ${TEST_EXECUTABLE}\n")
string(APPEND _output "# Tests discovered: ${_test_count}\n\n")
foreach(_entry IN LISTS _explicit_environment)
    string(REGEX MATCH "^[^=]+" _name "${_entry}")
    if(_name MATCHES "^LLAMINAR_(GPU_GRAPHS|PREFILL_GRAPH_BUCKETS|PREFILL_GRAPH_REQUIRED)$")
        message(FATAL_ERROR "Explicit parity ENVIRONMENT cannot replace canonical setting ${_name}")
    endif()
    foreach(_canonical IN LISTS _env_vars _graph_native_capture_env)
        if("${_canonical}" MATCHES "^${_name}=")
            message(FATAL_ERROR "Explicit parity ENVIRONMENT cannot replace canonical setting ${_name}")
        endif()
    endforeach()
endforeach()
list(APPEND _env_vars ${_explicit_environment})

set(_production_campaign_keys "")
set(_production_isolated_test_patterns "")
if(PRODUCTION_ISOLATED_TESTS_SERIALIZED)
    string(REPLACE "|" ";" _production_isolated_test_patterns
        "${PRODUCTION_ISOLATED_TESTS_SERIALIZED}")
endif()

foreach(_full_name IN LISTS _all_tests)
    set(_focused_native_exact FALSE)
    set(_focused_native_generation FALSE)
    if("${_full_name}" MATCHES "\\.NativeGeneration/")
        set(_focused_native_generation TRUE)
    endif()
    if("${_full_name}" MATCHES "\\.MTPExactReplay/")
        set(_focused_native_exact TRUE)
    endif()
    if("${_full_name}" MATCHES "ProductionParity")
        # One CTest campaign owns every precision cell for a backend signature
        # in this executable.  GTest still reports each parameterized cell, but
        # keeping them in one process lets the fixture retain the immutable
        # model/PreparedWeightStore authority while rebuilding exact runner,
        # arena, graph, and KV policy state for every cell.
        set(_backend_signature "")
        foreach(_backend IN ITEMS CPU CUDA ROCm)
            if("${_full_name}" MATCHES "${_backend}")
                if(_backend_signature)
                    string(APPEND _backend_signature "_${_backend}")
                else()
                    set(_backend_signature "${_backend}")
                endif()
            endif()
        endforeach()
        if(NOT _backend_signature)
            message(FATAL_ERROR
                "ProductionParity case has no backend identity: ${_full_name}")
        endif()

        # A process campaign has one exact MPI world size.  Parameterized
        # binaries can contain both 2xMPI and 4xMPI cells; grouping those under
        # the target-level default silently launches at least one cell with the
        # wrong topology.  An explicit `<N>xMPI` config suffix is authoritative,
        # while cases without one retain the target's declared MPI_PROCS.
        set(_campaign_mpi_procs "${MPI_PROCS}")
        if("${_full_name}" MATCHES "([0-9]+)xMPI")
            set(_campaign_mpi_procs "${CMAKE_MATCH_1}")
        endif()

        # Current-batch LLEP owns a distinct request-scoped movement lifecycle
        # from durable Static/Dynamic residency. Keep it in a canonical CTest
        # campaign, but never hide it inside the same process campaign. This
        # lets a sprint exclude the explicitly unfinished policy by registered
        # campaign identity while Static and Dynamic still amortize one model
        # load and remain part of the normal aggregate matrix.
        set(_campaign_policy_slice "")
        if("${_full_name}" MATCHES "CurrentBatchLLEP")
            set(_campaign_policy_slice "LLEP")
        endif()
        # A few production cells exercise a complete MPI application lifecycle
        # that cannot validly follow another runner teardown in the same world.
        # Give those explicitly declared cells a unique campaign key. The hash
        # is derived from the exact GTest name, so one fragment matching several
        # cases still creates one fresh MPI world per case.
        set(_campaign_variant "")
        foreach(_isolation_pattern IN LISTS _production_isolated_test_patterns)
            if(_isolation_pattern STREQUAL "")
                continue()
            endif()
            string(FIND "${_full_name}" "${_isolation_pattern}"
                _isolation_match)
            if(NOT _isolation_match EQUAL -1)
                string(MAKE_C_IDENTIFIER "${_isolation_pattern}"
                    _isolation_label)
                string(SHA256 _isolation_hash "${_full_name}")
                string(SUBSTRING "${_isolation_hash}" 0 12
                    _isolation_hash_short)
                set(_campaign_variant
                    "Isolated_${_isolation_label}_${_isolation_hash_short}")
                break()
            endif()
        endforeach()
        set(_campaign_key "${_backend_signature}__MPI_${_campaign_mpi_procs}")
        if(_campaign_policy_slice)
            string(APPEND _campaign_key
                "__POLICY_${_campaign_policy_slice}")
        endif()
        if(_campaign_variant)
            string(APPEND _campaign_key "__${_campaign_variant}")
        endif()
        string(MAKE_C_IDENTIFIER "${_campaign_key}" _signature_id)
        set(_campaign_tests_var "_production_campaign_tests_${_signature_id}")
        set(_campaign_backend_var "_production_campaign_backend_${_signature_id}")
        set(_campaign_mpi_var "_production_campaign_mpi_${_signature_id}")
        set(_campaign_policy_var
            "_production_campaign_policy_${_signature_id}")
        set(_campaign_variant_var "_production_campaign_variant_${_signature_id}")
        set(${_campaign_backend_var} "${_backend_signature}")
        set(${_campaign_mpi_var} "${_campaign_mpi_procs}")
        set(${_campaign_policy_var} "${_campaign_policy_slice}")
        set(${_campaign_variant_var} "${_campaign_variant}")
        list(APPEND ${_campaign_tests_var} "${_full_name}")
        list(FIND _production_campaign_keys
            "${_campaign_key}" _signature_index)
        if(_signature_index EQUAL -1)
            list(APPEND _production_campaign_keys "${_campaign_key}")
        endif()
        continue()
    endif()

    # Sanitize the full gtest name into a valid CTest name suffix
    # Replace . / with _
    string(REPLACE "." "_" _sanitized "${_full_name}")
    string(REPLACE "/" "_" _sanitized "${_sanitized}")
    set(_ctest_name "${TEST_PREFIX}_${_sanitized}")

    # Focused topology tests may require a different MPI world from the
    # target-level default. Keep that requirement explicit in the GTest name,
    # using the same `<N>xMPI` taxonomy as process-resident campaigns, so CTest
    # cannot silently launch a multi-rank topology with one rank.
    set(_focused_mpi_procs "${MPI_PROCS}")
    if("${_full_name}" MATCHES "([0-9]+)xMPI")
        set(_focused_mpi_procs "${CMAKE_MATCH_1}")
    endif()
    set(_test_mpi_cmd
        "mpirun"
        "-np" "${_focused_mpi_procs}"
        "--bind-to" "socket"
        "--map-by" "socket"
        "--mca" "mpi_leave_pinned" "1"
        "--mca" "orte_allowed_exit_without_sync" "1")
    if(NUM_SOCKETS AND _focused_mpi_procs GREATER NUM_SOCKETS)
        list(APPEND _test_mpi_cmd "--oversubscribe")
    endif()
    if(_focused_native_exact OR _focused_native_generation)
        foreach(_name IN ITEMS LLAMINAR_PRODUCTION_PARITY
                LLAMINAR_PRODUCTION_PARITY_PROCESS_CAMPAIGN LLAMINAR_GPU_GRAPHS
                LLAMINAR_PREFILL_GRAPH_BUCKETS LLAMINAR_PREFILL_GRAPH_REQUIRED
                LLAMINAR_PERF_STATS_SUMMARY LLAMINAR_PERF_STATS_FILTER
                LLAMINAR_PRODUCTION_PARITY_DECLARED_MODELS)
            list(APPEND _test_mpi_cmd "-x" "${_name}")
        endforeach()
    endif()
    foreach(_export IN LISTS _explicit_environment)
        list(APPEND _test_mpi_cmd "-x" "${_export}")
    endforeach()
    foreach(_export IN LISTS _graph_native_capture_env)
        # mpirun must explicitly forward graph admission settings to every
        # participant; CTest ENVIRONMENT alone is not reliable for OpenMPI.
        list(APPEND _test_mpi_cmd "-x" "${_export}")
    endforeach()
    if("${_full_name}" MATCHES "Profiler")
        # OpenMPI does not always forward CTest-set environment variables to
        # launched ranks unless they are explicitly exported. These legacy
        # profiler-row parity tests intentionally request the hand-instrumented
        # table instead of the graph-safe PerfStats compatibility alias.
        list(APPEND _test_mpi_cmd "-x" "LLAMINAR_PROFILE_KERNELS=1")
    endif()

    # Keep exact logical identity while bounding the filesystem component.
    string(SHA256 _session_component "${TEST_EXECUTABLE}\n${_ctest_name}")
    set(_session_base "${MPI_SESSION_ROOT}/${_session_component}")
    file(MAKE_DIRECTORY "${_session_base}")
    set(_cmd "${MPI_SESSION_HELPER}" --session-base "${_session_base}" --
        ${_test_mpi_cmd} -- "${TEST_EXECUTABLE}" "--gtest_filter=${_full_name}")

    # Convert command list to space-separated string for add_test
    # We need to properly quote each argument
    set(_cmd_str "")
    foreach(_arg IN LISTS _cmd)
        v2_parity_escape_literal(_arg "${_arg}")
        if(_cmd_str)
            string(APPEND _cmd_str " \"${_arg}\"")
        else()
            set(_cmd_str "\"${_arg}\"")
        endif()
    endforeach()

    string(APPEND _output "add_test(\"${_ctest_name}\" ${_cmd_str})\n")

    set(_test_labels ${LABELS} ProcessOwned)
    set(_focused_explicit_inputs FALSE)
    set(_focused_active_mtp FALSE)
    set(_focused_model_files "")
    set(_focused_backend_signature "")
    if(_focused_native_exact OR _focused_native_generation OR "${_full_name}" MATCHES "\\.(FullSourceAdmission|CandidateSourceAdmission|RejectUnsupportedSourceAdmission|RejectCapacitySourceAdmission)/")
        set(_focused_explicit_inputs TRUE)
        # An admission fixture must not inherit every backend (or reference
        # dependency) named by the binary's numerical matrix. Select only its
        # actual participant signature, as for a numerical campaign above.
        list(REMOVE_ITEM _test_labels CPU CUDA ROCm PyTorch GoldenReference Parity)
        list(APPEND _test_labels RealModel FullModel)
        if(_focused_native_exact OR _focused_native_generation)
            if(_focused_native_generation)
                list(APPEND _test_labels NativeGeneration Functional UnqualifiedCandidate)
            else()
                list(APPEND _test_labels NativeExactReplay Functional MTP ByteExact Snapshots)
            endif()
        else()
            list(APPEND _test_labels Admission)
        endif()
        if("${_full_name}" MATCHES "\\.RejectCapacitySourceAdmission/")
            list(APPEND _test_labels NegativeAdmission CapacityAdmission)
        elseif("${_full_name}" MATCHES "\\.RejectUnsupportedSourceAdmission/")
            list(APPEND _test_labels NegativeAdmission)
        elseif("${_full_name}" MATCHES "\\.CandidateSourceAdmission/")
            list(APPEND _test_labels UnqualifiedCandidate)
        endif()
        set(_focused_model_files ${_production_model_files_COMMON})
        foreach(_backend IN ITEMS CPU CUDA ROCm)
            if("${_full_name}" MATCHES "${_backend}")
                list(APPEND _focused_backend_signature "${_backend}")
                list(APPEND _test_labels "${_backend}")
                string(TOUPPER "${_backend}" _backend_upper)
                list(APPEND _focused_model_files ${_production_model_files_${_backend_upper}})
            endif()
        endforeach()
        if(NOT _focused_backend_signature)
            message(FATAL_ERROR "Source-admission case has no backend identity: ${_full_name}")
        endif()
        # These suffixes are the five active typed ModelParityMTP policies.
        # Off and numerical methods retain their original manifests unchanged.
        if("${_full_name}" MATCHES "MTP(Depth1|Depth2|Depth3|Depth15|DynamicDepth)$")
            set(_focused_active_mtp TRUE)
            if(NOT SOURCE_ADMISSION_MTP_SOURCE_KIND)
                message(FATAL_ERROR "Active source-admission MTP case requires explicit Embedded or Paired source kind: ${_full_name}")
            endif()
            if(SOURCE_ADMISSION_MTP_SOURCE_KIND STREQUAL "Paired")
                if(NOT _production_model_files_SOURCE_ADMISSION_MTP)
                    message(FATAL_ERROR "Paired source-admission MTP case has no declared predictor inputs: ${_full_name}")
                endif()
                list(APPEND _focused_model_files ${_production_model_files_SOURCE_ADMISSION_MTP})
            endif()
        elseif("${_full_name}" MATCHES "_MTP[^/]*$" AND NOT "${_full_name}" MATCHES "_MTPOff$")
            message(FATAL_ERROR "Unsupported source-admission MTP policy suffix: ${_full_name}")
        endif()
        list(REMOVE_DUPLICATES _focused_model_files)
        if(NOT _focused_model_files)
            message(FATAL_ERROR "Source-admission case has no declared MODEL_FILES: ${_full_name}")
        endif()
    endif()
    if("${_full_name}" MATCHES "Profiler")
        list(FIND _test_labels "Profiler" _profiler_label_index)
        if(_profiler_label_index EQUAL -1)
            list(APPEND _test_labels "Profiler")
        endif()
    endif()
    list(REMOVE_DUPLICATES _test_labels)
    string(JOIN ";" _labels_joined ${_test_labels})

    set(_test_env_vars ${_env_vars})
    if(_focused_explicit_inputs)
        if(_focused_backend_signature STREQUAL "CPU")
            list(APPEND _test_env_vars "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1")
        else()
            list(APPEND _test_env_vars "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0")
        endif()
        foreach(_backend IN ITEMS CUDA ROCm)
            string(TOUPPER "${_backend}" _backend_upper)
            list(FIND _focused_backend_signature "${_backend}" _focused_backend_index)
            if(NOT _focused_backend_index EQUAL -1)
                list(APPEND _test_env_vars "LLAMINAR_SKIP_${_backend_upper}_STARTUP=0")
            else()
                list(APPEND _test_env_vars "LLAMINAR_SKIP_${_backend_upper}_STARTUP=1")
            endif()
        endforeach()
    endif()
    if(_focused_native_exact OR _focused_native_generation)
        string(JOIN "|" _focused_model_manifest ${_focused_model_files})
        list(APPEND _test_env_vars
            "LLAMINAR_PRODUCTION_PARITY=1"
            "LLAMINAR_PRODUCTION_PARITY_PROCESS_CAMPAIGN=0"
            "LLAMINAR_GPU_GRAPHS=1"
            "LLAMINAR_PREFILL_GRAPH_BUCKETS=1"
            "LLAMINAR_PREFILL_GRAPH_REQUIRED=1"
            "LLAMINAR_PERF_STATS_SUMMARY=1"
            "LLAMINAR_PERF_STATS_FILTER=${PRODUCTION_PERF_STATS_FILTER}"
            "LLAMINAR_PRODUCTION_PARITY_DECLARED_MODELS=${_focused_model_manifest}")
    elseif(_focused_active_mtp)
        # Serving-plan evidence is observed from the production controller's
        # forward-graph counters. Off cells keep their original environment.
        list(FILTER _test_env_vars EXCLUDE REGEX "^LLAMINAR_PERF_STATS_(SUMMARY|FILTER)=")
        list(APPEND _test_env_vars
            "LLAMINAR_PERF_STATS_SUMMARY=1"
            "LLAMINAR_PERF_STATS_FILTER=forward_graph")
    endif()
    if("${_full_name}" MATCHES "Profiler")
        list(APPEND _test_env_vars "LLAMINAR_PROFILE_KERNELS=1")
    endif()
    string(JOIN ";" _env_joined ${_test_env_vars})
    v2_parity_escape_literal(_env_joined "${_env_joined}")

    string(APPEND _output "set_tests_properties(\"${_ctest_name}\" PROPERTIES\n")
    string(APPEND _output "    TIMEOUT_SIGNAL_NAME SIGTERM\n")
    string(APPEND _output "    TIMEOUT_SIGNAL_GRACE_PERIOD 36\n")
    # Exact functional replay consumes only its declared originals and never fetches a reference/model suite.
    if(NOT _focused_native_exact AND NOT _focused_native_generation)
        string(APPEND _output "    FIXTURES_REQUIRED \"V2_Models\"\n")
    endif()
    if(_focused_explicit_inputs)
        string(JOIN ";" _focused_model_files_joined ${_focused_model_files})
        string(APPEND _output "    REQUIRED_FILES \"${_focused_model_files_joined}\"\n")
    endif()
    string(APPEND _output "    LABELS \"${_labels_joined}\"\n")
    string(APPEND _output "    ENVIRONMENT \"${_env_joined}\"\n")
    if("${_labels_joined}" MATCHES "ROCm")
        string(APPEND _output "    ENVIRONMENT_MODIFICATION \"HSA_OVERRIDE_GFX_VERSION=unset:\"\n")
    endif()
    string(APPEND _output "    WORKING_DIRECTORY \"${WORKING_DIR}\"\n")
    string(APPEND _output "    PROCESSORS 4\n")
    set(_focused_timeout "${TIMEOUT}")
    if(_focused_explicit_inputs)
        if(DEFINED SOURCE_ADMISSION_TIMEOUT AND NOT "${SOURCE_ADMISSION_TIMEOUT}" STREQUAL "")
            set(_focused_timeout "${SOURCE_ADMISSION_TIMEOUT}")
        endif()
        if(NOT "${_focused_timeout}" MATCHES "^[0-9]+([.][0-9]+)?$" OR
           NOT _focused_timeout GREATER 0)
            message(FATAL_ERROR "Source-admission case requires a positive TIMEOUT or SOURCE_ADMISSION_TIMEOUT: ${_full_name}")
        endif()
    endif()
    if(NOT "${_focused_timeout}" STREQUAL "")
        string(APPEND _output "    TIMEOUT \"${_focused_timeout}\"\n")
    endif()
    # Serialize with ALL integration tests (same lock as add_v2_mpi_test).
    # Parity tests load large models and consume significant memory/GPU resources.
    # Using the same lock as regular integration tests prevents any concurrent execution.
    string(APPEND _output "    RESOURCE_LOCK \"Integration_Serial\"\n")
    string(APPEND _output "    RUN_SERIAL TRUE\n")
    string(APPEND _output ")\n\n")
endforeach()

get_filename_component(_parity_binary_name "${TEST_EXECUTABLE}" NAME_WE)
if(_production_campaign_keys AND NOT _parity_binary_name MATCHES
        "^v2_integration_parity_[a-z0-9]+(_[a-z0-9]+)+_matrix$")
    message(FATAL_ERROR
        "Production parity binary '${_parity_binary_name}' must use "
        "v2_integration_parity_<model>_<scope>_matrix; "
        "configuration axes belong in generated cell names")
endif()

if(_production_campaign_keys AND NOT _all_production_model_files)
    message(FATAL_ERROR
        "ProductionParity cases in ${TEST_EXECUTABLE} have no declared MODEL_FILES")
endif()

# Register one process-resident production campaign child per backend
# signature. These CTest entries are the aggregate driver's discovery and
# scheduling units, not standalone public entrypoints or independent SLA
# units. `LLAMINAR_PRODUCTION_PARITY_PROCESS_CAMPAIGN=1` makes the C++ fixture
# reject execution unless the driver has also published its authenticated
# tmpfs model directory. scripts/ci/run_production_parity_campaigns.py admits
# every child while measuring one shared 4,500-second target for the complete
# matrix. Crossing the target never prevents a campaign from running.
foreach(_campaign_key IN LISTS _production_campaign_keys)
    string(MAKE_C_IDENTIFIER "${_campaign_key}" _signature_id)
    set(_campaign_tests_var "_production_campaign_tests_${_signature_id}")
    set(_campaign_backend_var "_production_campaign_backend_${_signature_id}")
    set(_campaign_mpi_var "_production_campaign_mpi_${_signature_id}")
    set(_campaign_policy_var
        "_production_campaign_policy_${_signature_id}")
    set(_campaign_variant_var "_production_campaign_variant_${_signature_id}")
    set(_backend_signature "${${_campaign_backend_var}}")
    set(_campaign_mpi_procs "${${_campaign_mpi_var}}")
    set(_campaign_policy_slice "${${_campaign_policy_var}}")
    set(_campaign_variant "${${_campaign_variant_var}}")
    set(_campaign_model_files ${_production_model_files_COMMON})
    foreach(_backend IN ITEMS CPU CUDA ROCm)
        if("${_backend_signature}" MATCHES "${_backend}")
            string(TOUPPER "${_backend}" _backend_upper)
            list(APPEND _campaign_model_files
                ${_production_model_files_${_backend_upper}})
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _campaign_model_files)
    if(NOT _campaign_model_files)
        message(FATAL_ERROR
            "Production campaign ${_campaign_key} has no declared MODEL_FILES")
    endif()
    string(JOIN "|" _campaign_model_manifest ${_campaign_model_files})
    string(REPLACE ";" ":" _gtest_filter "${${_campaign_tests_var}}")
    set(_campaign_test_prefix "${TEST_PREFIX}")
    if(_campaign_policy_slice)
        string(APPEND _campaign_test_prefix
            "_${_campaign_policy_slice}")
    endif()
    if(_campaign_variant)
        string(APPEND _campaign_test_prefix "_${_campaign_variant}")
    endif()
    if(_campaign_policy_slice STREQUAL "LLEP")
        # LLEP remains an explicit, process-amortized production-path proof,
        # but the implementation is unfinished and therefore must not
        # advertise itself to the aggregate correctness/economy campaign.
        # Its identity and labels make opt-in execution unambiguous.
        if(_campaign_mpi_procs EQUAL MPI_PROCS)
            set(_ctest_name
                "${_campaign_test_prefix}_FocusedPolicySlice_${_backend_signature}_ALL_PRECISIONS")
        else()
            set(_ctest_name
                "${_campaign_test_prefix}_FocusedPolicySlice_${_backend_signature}_MPI_${_campaign_mpi_procs}_ALL_PRECISIONS")
        endif()
    elseif(_campaign_mpi_procs EQUAL MPI_PROCS)
        set(_ctest_name
            "${_campaign_test_prefix}_ProductionCampaign_${_backend_signature}_ALL_PRECISIONS")
    else()
        set(_ctest_name
            "${_campaign_test_prefix}_ProductionCampaign_${_backend_signature}_MPI_${_campaign_mpi_procs}_ALL_PRECISIONS")
    endif()

    # A campaign's backend signature is also its physical device claim.  Do
    # not let a CPU-only process create CUDA/HIP driver contexts, or let one
    # homogeneous GPU campaign enumerate the other vendor while the aggregate
    # scheduler is running that backend concurrently.  Hybrid signatures keep
    # every backend they name, so topology discovery remains production-real.
    set(_campaign_runtime_env
        # One process amortizes immutable model preparation across several
        # exact cells. A red cell must nevertheless end that aggregate so the
        # outer campaign authority can cancel disjoint backend siblings before
        # admitting any more work.
        "GTEST_FAIL_FAST=1"
        "LLAMINAR_LOG_LEVEL=INFO"
        "LLAMINAR_PRODUCTION_PARITY=1"
        "LLAMINAR_PRODUCTION_PARITY_PROCESS_CAMPAIGN=1"
        "LLAMINAR_PRODUCTION_PARITY_TARGET_SECONDS=4500"
        "LLAMINAR_GPU_GRAPHS=1"
        "LLAMINAR_PREFILL_GRAPH_BUCKETS=1"
        "LLAMINAR_PREFILL_GRAPH_REQUIRED=1"
        "LLAMINAR_PERF_STATS_SUMMARY=1"
        "LLAMINAR_PERF_STATS_FILTER=${PRODUCTION_PERF_STATS_FILTER}"
        "LLAMINAR_PRODUCTION_PARITY_DECLARED_MODELS=${_campaign_model_manifest}")
    if(_backend_signature STREQUAL "CPU")
        list(APPEND _campaign_runtime_env
            "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1")
    else()
        if(NOT "${_backend_signature}" MATCHES "CUDA")
            list(APPEND _campaign_runtime_env
                "LLAMINAR_SKIP_CUDA_STARTUP=1")
        endif()
        if(NOT "${_backend_signature}" MATCHES "ROCm")
            list(APPEND _campaign_runtime_env
                "LLAMINAR_SKIP_ROCM_STARTUP=1")
        endif()
    endif()

    set(_campaign_mpi_cmd
        "mpirun"
        "-np" "${_campaign_mpi_procs}"
        "--bind-to" "socket"
        "--map-by" "socket"
        "--mca" "mpi_leave_pinned" "1"
        "--mca" "orte_allowed_exit_without_sync" "1")
    if(NUM_SOCKETS AND _campaign_mpi_procs GREATER NUM_SOCKETS)
        list(APPEND _campaign_mpi_cmd "--oversubscribe")
    endif()
    foreach(_export IN LISTS _explicit_environment)
        list(APPEND _campaign_mpi_cmd "-x" "${_export}")
    endforeach()
    foreach(_export IN LISTS _campaign_runtime_env)
        list(APPEND _campaign_mpi_cmd "-x" "${_export}")
    endforeach()
    string(SHA256 _session_component "${TEST_EXECUTABLE}\n${_ctest_name}")
    set(_session_base "${MPI_SESSION_ROOT}/${_session_component}")
    file(MAKE_DIRECTORY "${_session_base}")
    set(_cmd "${MPI_SESSION_HELPER}" --session-base "${_session_base}" --
        ${_campaign_mpi_cmd} -- "${TEST_EXECUTABLE}"
        "--gtest_filter=${_gtest_filter}")

    set(_cmd_str "")
    foreach(_arg IN LISTS _cmd)
        v2_parity_escape_literal(_arg "${_arg}")
        if(_cmd_str)
            string(APPEND _cmd_str " \"${_arg}\"")
        else()
            set(_cmd_str "\"${_arg}\"")
        endif()
    endforeach()
    string(APPEND _output "add_test(\"${_ctest_name}\" ${_cmd_str})\n")

    set(_campaign_labels ${LABELS} ProcessOwned)
    # Target-level labels describe every parameter in a binary. Policy labels
    # must instead describe this exact process campaign.
    list(REMOVE_ITEM _campaign_labels
        "CPU" "CUDA" "ROCm" "NCCL" "RCCL" "LLEP")
    foreach(_backend IN ITEMS CPU CUDA ROCm)
        if("${_backend_signature}" MATCHES "${_backend}")
            list(APPEND _campaign_labels "${_backend}")
        endif()
    endforeach()
    # Collective labels are target-level capabilities, but a generated
    # process campaign must advertise only the libraries its selected backend
    # set can execute. This matters when one typed binary contains CUDA+CPU,
    # ROCm+CPU, and mixed-vendor cells.
    if("${_backend_signature}" MATCHES "CUDA" AND
       ";${LABELS};" MATCHES ";NCCL;")
        list(APPEND _campaign_labels "NCCL")
    endif()
    if("${_backend_signature}" MATCHES "ROCm" AND
       ";${LABELS};" MATCHES ";RCCL;")
        list(APPEND _campaign_labels "RCCL")
    endif()
    if(_campaign_policy_slice)
        list(APPEND _campaign_labels
            "${_campaign_policy_slice}"
            "PolicySlice")
    endif()
    list(APPEND _campaign_labels
        "ProductionPath"
        "FullModel"
        "AllPrecisions"
        "MPI${_campaign_mpi_procs}")
    if(_campaign_policy_slice STREQUAL "LLEP")
        list(APPEND _campaign_labels
            "Focused"
            "UnfinishedPolicy")
    else()
        list(APPEND _campaign_labels
            "Campaign"
            "WholeMatrix75MinuteTarget")
    endif()
    if(_campaign_variant)
        list(APPEND _campaign_labels "FreshMPIWorld")
    endif()
    list(REMOVE_DUPLICATES _campaign_labels)
    string(JOIN ";" _labels_joined ${_campaign_labels})

    set(_campaign_env_vars ${_env_vars})
    # Integration tests default to DEBUG, but a complete real-weight campaign
    # emits canonical CSV/PerfStats evidence and must not benchmark synchronous
    # debug-log traffic.  A focused reproduction can still run at DEBUG.
    list(FILTER _campaign_env_vars EXCLUDE REGEX "^LLAMINAR_LOG_LEVEL=")
    list(APPEND _campaign_env_vars ${_campaign_runtime_env})
    string(JOIN ";" _env_joined ${_campaign_env_vars})
    v2_parity_escape_literal(_env_joined "${_env_joined}")

    string(APPEND _output "set_tests_properties(\"${_ctest_name}\" PROPERTIES\n")
    string(APPEND _output "    TIMEOUT_SIGNAL_NAME SIGTERM\n")
    string(APPEND _output "    TIMEOUT_SIGNAL_GRACE_PERIOD 36\n")
    string(APPEND _output "    FIXTURES_REQUIRED \"V2_Models\"\n")
    string(APPEND _output "    LABELS \"${_labels_joined}\"\n")
    string(APPEND _output "    ENVIRONMENT \"${_env_joined}\"\n")
    if("${_labels_joined}" MATCHES "ROCm")
        string(APPEND _output "    ENVIRONMENT_MODIFICATION \"HSA_OVERRIDE_GFX_VERSION=unset:\"\n")
    endif()
    string(APPEND _output "    REQUIRED_FILES \"${_campaign_model_files}\"\n")
    string(APPEND _output "    WORKING_DIRECTORY \"${WORKING_DIR}\"\n")
    string(APPEND _output "    PROCESSORS 4\n")
    string(APPEND _output
        "    TIMEOUT \"${_production_campaign_completion_timeout_seconds}\"\n")
    string(APPEND _output "    RESOURCE_LOCK \"Integration_Serial\"\n")
    string(APPEND _output "    RUN_SERIAL TRUE\n")
    string(APPEND _output ")\n\n")
endforeach()

file(WRITE "${CTEST_FILE}" "${_output}")
message(STATUS "V2ParityTestDiscovery: ${_test_count} tests from ${TEST_PREFIX}")
