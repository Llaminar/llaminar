#!/usr/bin/env bash
# @file check_no_default_stream_in_gpu_code.sh
# @brief Preserve all explicit-stream checks while batching lexical candidate discovery.
# ===========================================================================
# Hygiene check: no usage of the default (nullptr/0) CUDA/HIP stream in
# production GPU kernels and stages.
#
# The default stream serializes all GPU work across the device. Every kernel
# and async memcpy MUST use an explicit stream for correctness and overlap.
#
# Scanned directories:
#   src/v2/kernels/cuda/    src/v2/kernels/rocm/
#   src/v2/execution/       src/v2/backends/rocm/
#   src/v2/backends/cuda/
#
# Detected patterns:
#   1. CUDA kernel launch with 3 args (missing stream): <<<grid, block, smem>>>
#   2. hipLaunchKernelGGL with literal 0/nullptr as stream (5th positional arg)
#   3. hipMemcpyAsync / cudaMemcpyAsync / hipMemsetAsync / cudaMemsetAsync
#      with nullptr or literal 0 as stream argument
#   4. Default parameter "hipStream_t ... = 0" or "cudaStream_t ... = nullptr"
#      in function/method signatures (allows callers to accidentally omit stream)
#   5. Backend/context API parameters such as "void *stream = nullptr"
#      which erase producer ownership at the public interface boundary
#   6. Calling setGPUStream(nullptr) instead of the explicit teardown API
#   7. Kernel implementations overriding the raw setGPUStream(void*) gateway
#      instead of receiving an already validated ExplicitGPUStream
#
# Files with known violations are tracked in the allowlist below. The goal is
# to shrink this list over time — never add to it without a strong reason.
# ===========================================================================
set -euo pipefail

if [[ $# -gt 0 ]]; then
    repo_root="$1"
else
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    repo_root="$(cd "${script_dir}/.." && pwd)"
fi

# Directories to scan (relative to repo_root)
scan_dirs=(
    "src/v2/kernels/cuda"
    "src/v2/kernels/rocm"
    "src/v2/execution"
    "src/v2/backends/cuda"
    "src/v2/backends/rocm"
)

# Public GPU API contracts where a nullable stream default is never valid.
# Nullable stream *state* remains legitimate before binding, so Pattern 5
# parses parameter context rather than blindly matching member initializers.
explicit_stream_contract_files=(
    "src/v2/backends/IBackend.h"
    "src/v2/backends/IWorkerGPUContext.h"
    "src/v2/backends/cuda/CUDABackend.h"
    "src/v2/backends/cuda/NvidiaDeviceContext.h"
    "src/v2/backends/rocm/ROCmBackend.h"
    "src/v2/backends/rocm/AMDDeviceContext.h"
    "src/v2/utils/CUDAKernelProfiler.h"
    "src/v2/utils/ROCmKernelProfiler.h"
)

# --- Known violations (legacy code to be fixed) ---
# Each entry is a relative path from repo_root.
# These files are SKIPPED during scanning. Remove once fixed.
allowed_exception_files=(
    # Tensor validation utilities (debug-only) use default stream.
    "src/v2/backends/rocm/ROCmTensorValidation.cpp"
    "src/v2/backends/cuda/CUDATensorValidation.cu"
)

is_allowed_file()
{
    local rel_path="$1"
    for allowed in "${allowed_exception_files[@]}"; do
        if [[ "${rel_path}" == "${allowed}" ]]; then
            return 0
        fi
    done
    return 1
}

# ==========================================================================
# Pattern 1: CUDA/HIP triple-chevron launch with < 4 args OR default stream
#   Matches single- and multi-line launches (after stripping comments):
#   Bad:  <<<grid, block, smem>>>
#   Bad:  <<<grid, block, smem, 0>>>  /  nullptr / hipStreamDefault / cudaStreamDefault
#   Good: <<<grid, block, smem, stream>>>
# ==========================================================================
check_cuda_launch_no_stream()
{
    local file="$1"
    LC_ALL=C perl -0777 -e '
        use strict;
        use warnings;
        my $file = shift @ARGV;
        open my $fh, "<", $file or die "cannot open $file: $!";
        local $/;
        my $src = <$fh>;
        close $fh;
        $src =~ s{/\*.*?\*/}{ my $c = $&; $c =~ s/[^\n]/ /g; $c }gsex;
        $src =~ s{//[^\n]*}{ }g;
        my @lines = split(/\n/, $src, -1);
        while ($src =~ /<<<(.*?)>>>/gs) {
            my $pos = $-[0];
            my $body = $1;
            my $line_no = 1 + (() = substr($src, 0, $pos) =~ /\n/g);
            my $dp = 0;
            my @args = ();
            my $cur = "";
            for my $ch (split //, $body) {
                if ($ch =~ /[\(\[\{]/) { $dp++; $cur .= $ch; }
                elsif ($ch =~ /[\)\]\}]/) { $dp--; $cur .= $ch; }
                elsif ($ch eq "," && $dp == 0) { push @args, $cur; $cur = ""; }
                else { $cur .= $ch; }
            }
            push @args, $cur;
            my $bad = 0;
            if (scalar(@args) < 4) {
                $bad = 1;
            } else {
                my $s = $args[3];
                $s =~ s/^\s+|\s+$//g;
                if ($s =~ /^(0|nullptr|NULL|hipStreamDefault|cudaStreamDefault|hipStreamLegacy|cudaStreamLegacy)$/) {
                    $bad = 1;
                }
            }
            if ($bad) {
                my $snip = $lines[$line_no - 1] // "";
                print "${line_no}:${snip}\n";
            }
        }
    ' "$file"
}

# ==========================================================================
# Pattern 2: hipLaunchKernelGGL with 0/nullptr/default stream (single or multi-line)
#   Format: hipLaunchKernelGGL(kernel, grid, block, smem, stream, ...)
# ==========================================================================
check_hip_launch_default_stream()
{
    local file="$1"
    LC_ALL=C perl -0777 -e '
        use strict;
        use warnings;
        my $file = shift @ARGV;
        open my $fh, "<", $file or die "cannot open $file: $!";
        local $/;
        my $src = <$fh>;
        close $fh;
        $src =~ s{/\*.*?\*/}{ my $c = $&; $c =~ s/[^\n]/ /g; $c }gsex;
        $src =~ s{//[^\n]*}{ }g;
        my @lines = split(/\n/, $src, -1);
        while ($src =~ /\bhipLaunchKernelGGL\s*\(/g) {
            my $match_start = $-[0];
            my $idx = $+[0];
            my $len = length($src);
            my $dp = 1;
            my $da = 0;
            my @args = ();
            my $cur = "";
            while ($idx < $len && $dp > 0) {
                my $ch = substr($src, $idx, 1);
                if ($ch eq "(") { $dp++; $cur .= $ch; }
                elsif ($ch eq ")") {
                    $dp--;
                    if ($dp == 0) { push @args, $cur; last; }
                    $cur .= $ch;
                }
                elsif ($ch eq "<") { $da++; $cur .= $ch; }
                elsif ($ch eq ">") { $da-- if $da > 0; $cur .= $ch; }
                elsif ($ch eq "," && $dp == 1 && $da == 0) { push @args, $cur; $cur = ""; }
                else { $cur .= $ch; }
                $idx++;
            }
            if (scalar(@args) >= 5) {
                my $stream = $args[4];
                $stream =~ s/^\s+|\s+$//g;
                if ($stream =~ /^(0|nullptr|NULL|hipStreamDefault|hipStreamLegacy)$/) {
                    my $line_no = 1 + (() = substr($src, 0, $match_start) =~ /\n/g);
                    my $snip = $lines[$line_no - 1] // "";
                    print "${line_no}:${snip}\n";
                }
            }
        }
    ' "$file"
}

# ==========================================================================
# Pattern 3: Async API with nullptr/0/default stream (single or multi-line)
#   hipMemcpyAsync(..., nullptr)  hipMemcpyAsync(..., 0)
#   cudaMemcpyAsync(..., nullptr) cudaMemsetAsync(..., cudaStreamDefault)
# ==========================================================================
pattern_async_nullptr='(hip|cuda)(Memcpy|Memset|Memcpy2D|MemcpyPeer|MemcpyDtoH|MemcpyHtoD)Async\s*\('
check_async_api_default_stream()
{
    local file="$1"
    LC_ALL=C perl -0777 -e '
        use strict;
        use warnings;
        my $file = shift @ARGV;
        open my $fh, "<", $file or die "cannot open $file: $!";
        local $/;
        my $src = <$fh>;
        close $fh;
        $src =~ s{/\*.*?\*/}{ my $c = $&; $c =~ s/[^\n]/ /g; $c }gsex;
        $src =~ s{//[^\n]*}{ }g;
        my @lines = split(/\n/, $src, -1);
        while ($src =~ /\b(hip|cuda)(Memcpy|Memset|Memcpy2D|MemcpyPeer|MemcpyDtoH|MemcpyHtoD)Async\s*\(/g) {
            my $match_start = $-[0];
            my $idx = $+[0];
            my $len = length($src);
            my $dp = 1;
            my @args = ();
            my $cur = "";
            while ($idx < $len && $dp > 0) {
                my $ch = substr($src, $idx, 1);
                if ($ch eq "(") { $dp++; $cur .= $ch; }
                elsif ($ch eq ")") {
                    $dp--;
                    if ($dp == 0) { push @args, $cur; last; }
                    $cur .= $ch;
                }
                elsif ($ch eq "," && $dp == 1) { push @args, $cur; $cur = ""; }
                else { $cur .= $ch; }
                $idx++;
            }
            if (@args) {
                my $stream = $args[-1];
                $stream =~ s/^\s+|\s+$//g;
                if ($stream =~ /^(0|nullptr|NULL|hipStreamDefault|cudaStreamDefault|hipStreamLegacy|cudaStreamLegacy)$/) {
                    my $line_no = 1 + (() = substr($src, 0, $match_start) =~ /\n/g);
                    my $snip = $lines[$line_no - 1] // "";
                    print "${line_no}:${snip}\n";
                }
            }
        }
    ' "$file"
}

# ==========================================================================
# Pattern 4: Default stream parameter in function signatures
#   hipStream_t stream = 0    hipStream_t stream = nullptr
#   cudaStream_t stream = 0   cudaStream_t stream = nullptr
#
#   Excludes:
#   - Member variable initializers (name ends with _)
#   - Local variable declarations (line ends with ;)
#   - Comments
# ==========================================================================
pattern_default_param='(hip|cuda)Stream_t\s+\w+\s*=\s*(0|nullptr)'

# ==========================================================================
# Pattern 6: Null stream assignment disguised as kernel lifecycle teardown
#   Bad:  kernel->setGPUStream(nullptr)
#   Good: kernel->clearGPUStreamBinding()
# ==========================================================================
pattern_null_kernel_stream_binding='setGPUStream\s*\(\s*nullptr\s*\)'

# ==========================================================================
# Pattern 7: Kernel implementation bypasses the validating stream gateway
#   Bad:  void setGPUStream(void *stream) override
#   Good: void bindGPUStream(ExplicitGPUStream stream) override
#
# IComputeStage owns a separate raw-handle gateway and does not use override,
# so this pattern only rejects implementation-level virtual overrides.
# ==========================================================================
pattern_raw_kernel_stream_override='setGPUStream\s*\([^)]*\)\s*(const\s*)?override'

is_default_param_violation()
{
    local line="$1"
    # Skip member variable initializers (variable name ending with _)
    if echo "$line" | grep -qE '(hip|cuda)Stream_t\s+\w+_\s*='; then
        return 1
    fi
    # Skip comments
    if echo "$line" | grep -qE '^\s*(//|/\*|\*)'; then
        return 1
    fi
    # Skip local variable declarations: line ends with "= 0;" or "= nullptr;"
    # (these are assigned before use, not default parameters)
    if echo "$line" | grep -qE '(hip|cuda)Stream_t\s+\w+\s*=\s*(0|nullptr)\s*;'; then
        return 1
    fi
    return 0
}

# ==========================================================================
# Pattern 5: Opaque public stream parameter with a nullptr default
#   Bad:  bool copy(..., void *stream = nullptr);
#   Good: bool copy(..., void *stream);
#   Good: void *producer_stream_ = nullptr;  (unbound lifecycle state)
#
# The parser locates each candidate and checks whether it sits inside an open
# parameter list since the preceding declaration/body delimiter. This keeps
# nullable lifecycle state legal while making omission impossible at API call
# sites.
# ==========================================================================
check_void_stream_default_parameter()
{
    local file="$1"
    LC_ALL=C perl -0777 -e '
        use strict;
        use warnings;

        my $file = shift @ARGV;
        open my $fh, "<", $file or die "cannot open $file: $!";
        local $/;
        my $source = <$fh>;
        close $fh;

        # Preserve newlines while erasing comments so diagnostics retain the
        # original source line and commented examples cannot trigger the gate.
        $source =~ s{
            /\*.*?\*/
        }{
            my $comment = $&;
            $comment =~ s/[^\n]/ /g;
            $comment;
        }gsex;
        $source =~ s{//[^\n]*}{ }g;

        while ($source =~ /\bvoid\s*\*\s*\w*stream\w*\s*=\s*nullptr/g)
        {
            my $match_start = $-[0];
            my $prefix = substr($source, 0, $match_start);
            my $boundary = -1;
            for my $delimiter (";", "{", "}")
            {
                my $candidate = rindex($prefix, $delimiter);
                $boundary = $candidate if $candidate > $boundary;
            }

            my $context = substr(
                $source,
                $boundary + 1,
                $match_start - $boundary - 1);
            my $open_count = ($context =~ tr/(//);
            my $close_count = ($context =~ tr/)//);
            next unless $open_count > $close_count;

            my $line = 1 + (substr($source, 0, $match_start) =~ tr/\n//);
            my $matched = substr($source, $match_start, $+[0] - $match_start);
            $matched =~ s/\s+/ /g;
            print "${line}:${matched}\n";
        }
    ' "$file"
}

verify_void_stream_parameter_parser()
{
    local fixture
    fixture="$(mktemp)"
    trap 'rm -f "${fixture}"' RETURN

    cat >"${fixture}" <<'EOF'
struct ContractProbe
{
    void *producer_stream_ = nullptr;
    virtual bool good(void *stream) = 0;
    virtual bool bad(
        int device,
        void *producer_stream = nullptr) = 0;
};
EOF

    local hits
    hits="$(check_void_stream_default_parameter "${fixture}")"
    if [[ "$(printf '%s\n' "${hits}" | grep -c 'producer_stream = nullptr')" -ne 1 ]]; then
        echo "Internal error: opaque stream-parameter parser self-test failed." >&2
        echo "Observed: ${hits:-<none>}" >&2
        exit 2
    fi

    rm -f "${fixture}"
    trap - RETURN
}

# @brief Collect exact original pattern candidates once for a complete directory.
# @param $1 Existing associative membership array, receiving only matching original paths.
# @param $2 Unchanged original grep pattern or conservative literal candidate expression.
# @param $@ Complete original source file inventory after the first two arguments.
# @return Zero for a matching or proved-empty set; original grep errors fail closed.
# A nameref keeps NUL-safe file membership; no candidate parser or diagnostic changes.
collect_pattern_candidates()
{
    local -n output="$1"
    local pattern="$2"
    shift 2
    local candidate_status file
    local -a found=()
    # The status of grep is the last record. bash 5.2 sometimes returns -1 when it waits for a process substitution.
    mapfile -d '' found < <(status=0; grep -lZE "$pattern" -- "$@" || status=$?; printf '%s\0' "$status")
    (( ${#found[@]} )) || return 2
    candidate_status="${found[-1]}"
    unset 'found[-1]'
    if (( candidate_status > 1 )); then return "$candidate_status"; fi
    for file in "${found[@]}"; do output["$file"]=1; done
}

# ==========================================================================
# Scan
# ==========================================================================
violations=()
declare -A seen_exception_files=()

verify_void_stream_parameter_parser

for dir in "${scan_dirs[@]}"; do
    abs_dir="${repo_root}/${dir}"
    if [[ ! -d "$abs_dir" ]]; then
        continue
    fi

    # Enumerate exactly the original inventory, including allowlist bookkeeping.
    # One directory-wide lexical candidate pass avoids spawning all seven
    # parsers for files that cannot contain any original pattern. Candidate
    # files still execute the unchanged parsers and diagnostics below.
    # Physical-shard implementation bodies (*.cu.inc) are CUDA translation-unit
    # code included by the shard .cu files; they receive every CUDA rule.
    mapfile -d '' source_files < <(find "$abs_dir" -type f \( -name '*.cu' -o -name '*.cu.inc' -o -name '*.cuh' -o -name '*.hip' -o -name '*.hip.inc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) -print0)
    (( ${#source_files[@]} )) || continue
    declare -A candidates=() cuda_candidates=() hip_candidates=()
    declare -A async_candidates=() default_candidates=() null_candidates=() override_candidates=()
    collect_pattern_candidates candidates '<<<|hipLaunchKernelGGL|hipMemcpy|cudaMemcpy|hipMemset|cudaMemset|hipStream_t|cudaStream_t|setGPUStream' "${source_files[@]}"
    collect_pattern_candidates cuda_candidates '<<<' "${source_files[@]}"
    collect_pattern_candidates hip_candidates 'hipLaunchKernelGGL' "${source_files[@]}"
    collect_pattern_candidates async_candidates "$pattern_async_nullptr" "${source_files[@]}"
    collect_pattern_candidates default_candidates "$pattern_default_param" "${source_files[@]}"
    collect_pattern_candidates null_candidates "$pattern_null_kernel_stream_binding" "${source_files[@]}"
    collect_pattern_candidates override_candidates "$pattern_raw_kernel_stream_override" "${source_files[@]}"
    for file in "${source_files[@]}"; do
        rel_path="${file#"${repo_root}/"}"

        if is_allowed_file "${rel_path}"; then
            seen_exception_files["${rel_path}"]=1
            continue
        fi

        # Skip test files that end up in these dirs
        if [[ "$rel_path" == *"/test/"* || "$rel_path" == *"/tests/"* || "$rel_path" == *"Test__"* ]]; then
            continue
        fi

        [[ -n "${candidates[$file]:-}" ]] || continue

        file_violations=""

        # Check Pattern 1: CUDA/HIP triple-chevron launch missing stream or using default stream
        if [[ ( "$file" == *.cu || "$file" == *.cu.inc || "$file" == *.cuh || "$file" == *.hip || "$file" == *.hip.inc ) && -n "${cuda_candidates[$file]:-}" ]]; then
            p1_hits=$(check_cuda_launch_no_stream "$file" || true)
            if [[ -n "$p1_hits" ]]; then
                file_violations+="$p1_hits"$'\n'
            fi
        fi

        # Check Pattern 2: hipLaunchKernelGGL with 0/nullptr/default stream
        if [[ ( "$file" == *.hip || "$file" == *.hip.inc || "$file" == *.cuh || "$file" == *.cpp || "$file" == *.h ) && -n "${hip_candidates[$file]:-}" ]]; then
            p2_hits=$(check_hip_launch_default_stream "$file" || true)
            if [[ -n "$p2_hits" ]]; then
                file_violations+="$p2_hits"$'\n'
            fi
        fi

        # Check Pattern 3: Async API with nullptr/0/default stream (single or multi-line)
        p3_hits=""
        if [[ -n "${async_candidates[$file]:-}" ]]; then
            p3_hits=$(check_async_api_default_stream "$file" || true)
        fi
        if [[ -n "$p3_hits" ]]; then
            file_violations+="$p3_hits"$'\n'
        fi

        # Check Pattern 4: Default stream parameter in function signatures
        p4_hits=""
        if [[ -n "${default_candidates[$file]:-}" ]]; then
            p4_hits=$(grep -n -E "$pattern_default_param" "$file" 2>/dev/null || true)
        fi
        if [[ -n "$p4_hits" ]]; then
            while IFS= read -r hit; do
                if is_default_param_violation "$hit"; then
                    file_violations+="$hit"$'\n'
                fi
            done <<< "$p4_hits"
        fi

        # Check Pattern 6: setGPUStream(nullptr) used as teardown.
        p6_hits=""
        if [[ -n "${null_candidates[$file]:-}" ]]; then
            p6_hits=$(grep -n -E "$pattern_null_kernel_stream_binding" "$file" 2>/dev/null || true)
        fi
        if [[ -n "$p6_hits" ]]; then
            file_violations+="$p6_hits"$'\n'
        fi

        # Check Pattern 7: a kernel bypasses the validated binding callback.
        p7_hits=""
        if [[ -n "${override_candidates[$file]:-}" ]]; then
            p7_hits=$(grep -n -E "$pattern_raw_kernel_stream_override" "$file" 2>/dev/null || true)
        fi
        if [[ -n "$p7_hits" ]]; then
            file_violations+="$p7_hits"$'\n'
        fi

        if [[ -n "$file_violations" ]]; then
            while IFS= read -r v; do
                [[ -z "$v" ]] && continue
                violations+=("${rel_path}:${v}")
            done <<< "$file_violations"
        fi
    done
done

# Public API contracts must not let callers omit a GPU stream.
for rel_path in "${explicit_stream_contract_files[@]}"; do
    file="${repo_root}/${rel_path}"
    if [[ ! -f "${file}" ]]; then
        echo "Explicit-stream contract file is missing: ${rel_path}" >&2
        exit 2
    fi

    p5_hits="$(check_void_stream_default_parameter "${file}" || true)"
    if [[ -n "${p5_hits}" ]]; then
        while IFS= read -r hit; do
            [[ -z "${hit}" ]] && continue
            violations+=("${rel_path}:${hit}")
        done <<< "${p5_hits}"
    fi
done

# Check for stale exception entries
stale_exceptions=()
for allowed in "${allowed_exception_files[@]}"; do
    if [[ -z "${seen_exception_files[${allowed}]:-}" ]]; then
        # Only flag as stale if the file still exists (could have been deleted)
        if [[ -f "${repo_root}/${allowed}" ]]; then
            stale_exceptions+=("${allowed}")
        fi
    fi
done

# ==========================================================================
# Report
# ==========================================================================
if (( ${#violations[@]} > 0 )); then
    echo "╔══════════════════════════════════════════════════════════════════╗" >&2
    echo "║  DEFAULT STREAM USAGE DETECTED IN GPU CODE                     ║" >&2
    echo "╚══════════════════════════════════════════════════════════════════╝" >&2
    echo "" >&2
    echo "All CUDA/HIP kernel launches and async API calls MUST use an" >&2
    echo "explicit stream. The default stream (nullptr/0) serializes all" >&2
    echo "GPU work and prevents overlap with compute." >&2
    echo "" >&2
    echo "Violations:" >&2
    printf '  %s\n' "${violations[@]}" >&2
    echo "" >&2
    echo "Fix: Pass the stage/kernel stream explicitly to all GPU calls." >&2
    echo "If this is intentional legacy code, add to the allowlist in:" >&2
    echo "  scripts/check_no_default_stream_in_gpu_code.sh" >&2
    exit 1
fi

if (( ${#stale_exceptions[@]} > 0 )); then
    echo "Default-stream allowlist contains files that no longer have violations." >&2
    echo "Remove these fixed files from scripts/check_no_default_stream_in_gpu_code.sh:" >&2
    echo "" >&2
    printf '  %s\n' "${stale_exceptions[@]}" >&2
    exit 1
fi

echo "✓ No default-stream usage in GPU code (checked ${#scan_dirs[@]} directories and ${#explicit_stream_contract_files[@]} API contracts)"
exit 0
