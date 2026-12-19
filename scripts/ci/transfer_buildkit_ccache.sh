#!/usr/bin/env bash
# @file transfer_buildkit_ccache.sh
# @brief Transfer the Dockerfile llaminar-ccache BuildKit mount between hosted CI runners.
# The BuildKit registry cache exporter omits mutable cache mounts. Use the workflow's
# active builder and its exact mount ID (llaminar-ccache) so hosted AVX512, AVX2, and
# ARM64 runtime builds reuse compiled objects and content-addressed GPU guard receipts.
set -euo pipefail

action="${1:-}"
cache_dir="${2:-${RUNNER_TEMP:?GitHub runner temporary directory is required}/llaminar-neon-ccache}"
transfer_dir=$(mktemp -d "${RUNNER_TEMP:?GitHub runner temporary directory is required}/llaminar-ccache-transfer.XXXXXXXX")
trap 'rm -rf -- "$transfer_dir"' EXIT
nonce=$(cat /proc/sys/kernel/random/uuid)
# Each transfer needs to observe the live mount even on a reused builder.
build=(docker buildx build --progress=plain --build-arg "TRANSFER_NONCE=$nonce" --file -)

case "$action" in
    restore)
        if [[ ! -d "$cache_dir" ]]; then
            echo "transfer_buildkit_ccache: cache directory not present, skipping restore: $cache_dir" >&2
            exit 0
        fi
        # Drop the downloaded archive once BuildKit has consumed it to reclaim runner disk.
        mv -- "$cache_dir" "$transfer_dir/seed"
        "${build[@]}" --build-context "seed=$transfer_dir/seed" --output type=cacheonly "$transfer_dir" <<'DOCKERFILE'
FROM ghcr.io/containerd/busybox@sha256:52f73a0a43a16cf37cd0720c90887ce972fe60ee06a687ee71fb93a7ca601df7
ARG TRANSFER_NONCE
RUN --mount=type=bind,from=seed,target=/seed \
    --mount=type=cache,id=llaminar-ccache,target=/root/.ccache,sharing=locked \
    cp -a /seed/. /root/.ccache/
DOCKERFILE
        ;;
    save)
        # Reclaim intermediate BuildKit build layers (keeping exec.cachemount
        # intact!) before exporting the multi-GB ccache mount so large PRs
        # cannot exhaust the GitHub Actions runner root disk during tar export.
        docker buildx prune -f --filter "type!=exec.cachemount" >/dev/null 2>&1 || true
        # Export into a fresh directory so evicted objects from the restored
        # archive cannot sneak back into the new cache or grow it past its cap.
        # Stream a single tar archive instead of BuildKit type=local FileSync,
        # which stalls on large multi-gigabyte ccache trees (tens of thousands
        # of small object files).
        mkdir -p "$transfer_dir/export"
        "${build[@]}" --output "type=tar,dest=-" "$transfer_dir" <<'DOCKERFILE' | tar -xf - -C "$transfer_dir/export"
FROM ghcr.io/containerd/busybox@sha256:52f73a0a43a16cf37cd0720c90887ce972fe60ee06a687ee71fb93a7ca601df7 AS copy
ARG TRANSFER_NONCE
RUN --mount=type=cache,id=llaminar-ccache,target=/root/.ccache,sharing=locked \
    mkdir /export && cp -a /root/.ccache/. /export/
FROM scratch
COPY --from=copy /export/ /
DOCKERFILE
        rm -rf -- "$cache_dir"
        mv -- "$transfer_dir/export" "$cache_dir"
        du -sh -- "$cache_dir"
        ;;
    *)
        echo "Usage: $0 restore|save [cache_dir]" >&2
        exit 2
        ;;
esac
