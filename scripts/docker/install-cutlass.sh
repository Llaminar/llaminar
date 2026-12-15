#!/usr/bin/env bash
# install-cutlass.sh
#
# Clone NVIDIA CUTLASS (header-only Tensor Core templates). Used by the
# CUDA kernels for GEMM and attention. CMake discovers it via CUTLASS_DIR.
#
# The packaged Ubuntu headers are preferred (download reliability), but only
# when they meet CUTLASS_MINIMUM: an sm_90 CUDA build needs CuTe SM90::GMMA
# (CUTLASS >= 3.6) for the DeepSeek-V4 sm_90a members, and src/v2 CMake
# rejects an sm_90 target with older headers. Ubuntu 24.04 ships 3.1.0, so
# that image takes the pinned tarball.
set -euo pipefail

CUTLASS_VERSION="${CUTLASS_VERSION:-v4.2.1}"
CUTLASS_MINIMUM="${CUTLASS_MINIMUM:-3.6.0}"
CUTLASS_DIR="${CUTLASS_DIR:-/opt/cutlass}"

# Print MAJOR.MINOR.PATCH from a CUTLASS include tree's cutlass/version.h.
header_version() {
    local header="$1/cutlass/version.h" part value version=""
    [[ -f "${header}" ]] || return 1
    for part in MAJOR MINOR PATCH; do
        value="$(sed -nE "s/^[[:space:]]*#[[:space:]]*define[[:space:]]+CUTLASS_${part}[[:space:]]+([0-9]+).*/\\1/p" "${header}" | head -n1)"
        [[ -n "${value}" ]] || return 1
        version="${version:+${version}.}${value}"
    done
    echo "${version}"
}

# Whether the apt candidate's upstream version meets CUTLASS_MINIMUM.
apt_candidate_sufficient() {
    local candidate upstream
    candidate="$(apt-cache policy libcutlass-dev 2>/dev/null | sed -nE 's/^[[:space:]]*Candidate:[[:space:]]*//p' | head -n1)"
    [[ -n "${candidate}" && "${candidate}" != "(none)" ]] || return 1
    upstream="${candidate#*:}"
    upstream="${upstream%%[+~-]*}"
    if dpkg --compare-versions "${upstream}" ge "${CUTLASS_MINIMUM}"; then
        return 0
    fi
    echo "==> [cutlass] libcutlass-dev ${candidate} is older than ${CUTLASS_MINIMUM}; not using it"
    return 1
}


APT_OPTS=(
    -o Acquire::Retries=5
    -o Acquire::http::Timeout=30
    -o Acquire::https::Timeout=30
)

install_from_apt() {
    echo "==> [cutlass] installing Ubuntu libcutlass-dev package"
    apt-get "${APT_OPTS[@]}" update
    apt-get "${APT_OPTS[@]}" install -y --no-install-recommends \
        --allow-change-held-packages \
        libcutlass-dev

    if [[ ! -d /usr/include/cutlass || ! -d /usr/include/cute ]]; then
        echo "libcutlass-dev installed, but expected /usr/include/cutlass and /usr/include/cute" >&2
        return 1
    fi

    mkdir -p "${CUTLASS_DIR}/include"
    ln -sfn /usr/include/cutlass "${CUTLASS_DIR}/include/cutlass"
    ln -sfn /usr/include/cute "${CUTLASS_DIR}/include/cute"
    rm -rf /var/lib/apt/lists/*
    echo "==> [cutlass] headers linked at ${CUTLASS_DIR}/include"
}

require_minimum() {
    local version
    version="$(header_version "${CUTLASS_DIR}/include")" || {
        echo "CUTLASS at ${CUTLASS_DIR} has no readable cutlass/version.h" >&2
        exit 1
    }
    if ! dpkg --compare-versions "${version}" ge "${CUTLASS_MINIMUM}"; then
        echo "CUTLASS ${version} at ${CUTLASS_DIR} is older than ${CUTLASS_MINIMUM}" >&2
        exit 1
    fi
    echo "==> [cutlass] CUTLASS ${version} at ${CUTLASS_DIR}"
}

if [[ -d "${CUTLASS_DIR}/include/cutlass" ]]; then
    echo "CUTLASS already present at ${CUTLASS_DIR}, skipping installation."
    require_minimum
    exit 0
fi

if apt_candidate_sufficient; then
    install_from_apt
    require_minimum
    exit 0
fi

if command -v add-apt-repository >/dev/null 2>&1; then
    add-apt-repository -y multiverse
    apt-get "${APT_OPTS[@]}" update
    if apt_candidate_sufficient; then
        install_from_apt
        require_minimum
        exit 0
    fi
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir}"' EXIT

echo "==> [cutlass] no libcutlass-dev >= ${CUTLASS_MINIMUM}; downloading ${CUTLASS_VERSION} tarball"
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
require_minimum
