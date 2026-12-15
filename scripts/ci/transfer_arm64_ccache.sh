#!/usr/bin/env bash
# @file transfer_arm64_ccache.sh
# @brief Transfer the existing Dockerfile ccache mount between hosted ARM runners.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cache_dir="${RUNNER_TEMP:?GitHub runner temporary directory is required}/llaminar-neon-ccache"
exec bash "${script_dir}/transfer_buildkit_ccache.sh" "${1:-}" "${cache_dir}"
