#!/usr/bin/env bash
# install-cutlass.sh
#
# Install the pinned NVIDIA CUTLASS release (header-only Tensor Core
# templates). Used by the CUDA kernels for GEMM and attention. CMake discovers
# it via CUTLASS_DIR and rejects an sm_90 target with CUTLASS < 3.6, which the
# DeepSeek-V4 sm_90a members need (Ubuntu 24.04's libcutlass-dev is 3.1.0).
set -euo pipefail

CUTLASS_VERSION="${CUTLASS_VERSION:-v4.2.1}"
CUTLASS_DIR="${CUTLASS_DIR:-/opt/cutlass}"

if [[ -d "${CUTLASS_DIR}/include/cutlass" ]]; then
    echo "CUTLASS already present at ${CUTLASS_DIR}, skipping."
    exit 0
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir}"' EXIT

echo "==> [cutlass] downloading ${CUTLASS_VERSION} tarball"
curl -fsSL \
    --connect-timeout 30 \
    --max-time 300 \
    --retry 8 \
    --retry-all-errors \
    --retry-delay 5 \
    --retry-max-time 900 \
    -o "${tmpdir}/cutlass.tar.gz" \
    "https://github.com/NVIDIA/cutlass/archive/refs/tags/${CUTLASS_VERSION}.tar.gz"

mkdir -p "${CUTLASS_DIR}"
tar -xzf "${tmpdir}/cutlass.tar.gz" \
    --strip-components=1 \
    -C "${CUTLASS_DIR}"
