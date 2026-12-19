# @file Dockerfile
# @brief Development image sharing the production dependency/tool-selection authority.
# Llaminar development container.
#
# Shares its system-deps install logic with the release Dockerfile via
# scripts/docker/install-*.sh — edit those to change installed packages, not
# this file.
FROM ubuntu:24.04

ARG INSTALL_CUDA=false
ARG INSTALL_ROCM=false
ARG NINJA_VERSION=1.13.0
ENV INSTALL_CUDA=${INSTALL_CUDA}
ENV INSTALL_ROCM=${INSTALL_ROCM}

ENV DEBIAN_FRONTEND=noninteractive

# CRITICAL: install sed/grep/coreutils FIRST — VS Code's UID-remap process
# and some later install steps need them available before anything else.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        coreutils \
        findutils \
        gpg \
        gpg-agent \
        grep \
        sed \
        sudo \
        tini \
        wget \
    && rm -rf /var/lib/apt/lists/*

# --- Shared deps scripts ---------------------------------------------------
# Copy the shared installers and run the same ones the release image uses,
# so the dev environment tracks production 1:1.
COPY scripts/docker /tmp/install-scripts
COPY scripts/build/gpu_spill_guard.py /tmp/build/gpu_spill_guard.py
RUN chmod +x /tmp/install-scripts/*.sh
RUN NINJA_VERSION=${NINJA_VERSION} MODE=build \
    /tmp/install-scripts/install-system-deps.sh

# Dev-only extras not in the release image: debuggers, editors, perf tools,
# graphics libs for GPU debug, linux-tools for `perf`.
RUN apt-get update && apt-get install -y --no-install-recommends \
        bc \
        git-lfs \
        ripgrep \
        bsdmainutils \
        htop \
        libcurl4-openssl-dev \
        libdrm-dev \
        libgbm-dev \
        libjson-c-dev \
        libxml2-dev \
        linux-tools-common \
        linux-tools-generic \
        lsb-release \
        nano \
        passwd \
        procps \
        python3.12-venv \
        strace \
        tmux \
        tree \
        unzip \
        util-linux \
        vim \
        xterm \
        zip \
    && rm -rf /var/lib/apt/lists/*

# Register LFS filters system-wide. Repository-specific tracking rules remain
# in .gitattributes so ordinary generated benchmark directories stay ignored.
RUN git lfs install --system

# Fix perf symlink for the Ubuntu 24.04 linux-tools-$(uname -r) bug.
RUN KERNEL_VERSION=$(uname -r) && \
    INSTALLED_VERSION=$(ls -1 /usr/lib/linux-tools/ 2>/dev/null | grep -E '^[0-9]+\.[0-9]+\.[0-9]+-[0-9]+' | head -n1) && \
    if [ -n "$INSTALLED_VERSION" ] && [ -n "$KERNEL_VERSION" ]; then \
        mkdir -p /usr/lib/linux-tools/$KERNEL_VERSION && \
        ln -sf /usr/lib/linux-tools/$INSTALLED_VERSION/perf /usr/lib/linux-tools/$KERNEL_VERSION/perf; \
    fi

# CUTLASS (header-only Tensor Core templates).
RUN /tmp/install-scripts/install-cutlass.sh
ENV CUTLASS_DIR=/opt/cutlass

# Conditional CUDA 13.
RUN if [ "$INSTALL_CUDA" = "true" ]; then \
        INSTALL_CUDA_PROFILERS=1 MODE=full /tmp/install-scripts/install-cuda.sh; \
        command -v ncu >/dev/null; \
        ncu --version; \
        command -v nsys >/dev/null; \
        nsys --version; \
    else \
        echo "Skipping CUDA installation"; \
    fi

# The shared ROCm installer builds matching shipping-target BLAS and the repaired HIP
# runtime from the pinned release sources, exactly like the shipping builder.
# Wire the pinned ROCm Core SDK (/opt/rocm/core-X.Y -> /opt/rocm-sdk) as the sole
# system ROCm installation across /opt/rocm, /usr/local/bin, /etc/profile.d, and
# /etc/environment so interactive, non-login, sudo, and SSH shells all resolve it.
RUN if [ "$INSTALL_ROCM" = "true" ]; then \
        MODE=full /tmp/install-scripts/install-rocm.sh && \
        ROCM_SDK_REAL=$(readlink -f /opt/rocm-sdk) && \
        ROCM_SDK_REL=$(basename "$ROCM_SDK_REAL") && \
        for sub in .info amdgcn bin include lib libexec llvm share; do \
            if [ -e "${ROCM_SDK_REAL}/${sub}" ]; then \
                ln -sfn "${ROCM_SDK_REL}/${sub}" "/opt/rocm/${sub}"; \
            fi; \
        done && \
        for tool in /opt/rocm-sdk/bin/*; do \
            if [ -x "$tool" ] && [ ! -d "$tool" ]; then \
                ln -sfn "$tool" "/usr/local/bin/$(basename "$tool")"; \
            fi; \
        done && \
        printf '%s\n' \
            'export ROCM_PATH=/opt/rocm-sdk' \
            'export ROCM_HOME=/opt/rocm-sdk' \
            'export HIP_PATH=/opt/rocm-sdk' \
            'case ":${PATH}:" in *:/opt/rocm-sdk/bin:*) ;; *) export PATH="/opt/rocm-sdk/bin:/opt/rocm-sdk/lib/llvm/bin:${PATH}" ;; esac' \
            'case ":${LD_LIBRARY_PATH:-}:" in *:/opt/rocm-sdk/lib:*) ;; *) export LD_LIBRARY_PATH="/opt/rocm-sdk/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;; esac' \
            > /etc/profile.d/llaminar-rocm-sdk.sh && \
        chmod 644 /etc/profile.d/llaminar-rocm-sdk.sh && \
        { \
            grep -v -E '^(ROCM_PATH|ROCM_HOME|HIP_PATH|LD_LIBRARY_PATH|PATH)=' /etc/environment 2>/dev/null || true; \
            echo 'PATH="/home/vscode/.local/bin:/usr/local/cuda/bin:/opt/rocm-sdk/bin:/opt/rocm-sdk/lib/llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"'; \
            echo 'ROCM_PATH="/opt/rocm-sdk"'; \
            echo 'ROCM_HOME="/opt/rocm-sdk"'; \
            echo 'HIP_PATH="/opt/rocm-sdk"'; \
            echo 'LD_LIBRARY_PATH="/usr/local/cuda/lib64:/opt/rocm-sdk/lib"'; \
        } > /etc/environment.tmp && mv /etc/environment.tmp /etc/environment && \
        command -v rocprofv3 >/dev/null && \
        rocprofv3 --version && \
        command -v hipcc >/dev/null && \
        hipcc --version && \
        command -v amd-smi >/dev/null; \
    else \
        echo "Skipping ROCm installation"; \
    fi

# Done with install scripts.
RUN rm -rf /tmp/install-scripts

# --- Dev user --------------------------------------------------------------
RUN if id -u ubuntu >/dev/null 2>&1; then userdel -r ubuntu 2>/dev/null || userdel ubuntu; fi && \
    if getent group ubuntu >/dev/null 2>&1; then groupdel ubuntu; fi && \
    groupadd -f render && \
    groupadd -f video && \
    useradd -m -s /bin/bash vscode && \
    usermod -aG sudo vscode && \
    usermod -aG render,video vscode && \
    echo "vscode ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

RUN mkdir -p /workspaces/llaminar && chown -R vscode:vscode /workspaces

USER vscode
WORKDIR /workspaces/llaminar

# Seed the runtime mount point with vscode ownership. Docker copies this
# metadata into a newly created named volume before postCreateCommand runs.
RUN mkdir -p /home/vscode/.codex && chmod 700 /home/vscode/.codex

# MPI, CUDA, ROCm env for vscode shells.
ENV OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    CUDA_HOME=/usr/local/cuda \
    ROCM_PATH=/opt/rocm-sdk \
    ROCM_HOME=/opt/rocm-sdk \
    HIP_PATH=/opt/rocm-sdk \
    PATH=/home/vscode/.local/bin:/usr/local/cuda/bin:/opt/rocm-sdk/bin:/opt/rocm-sdk/lib/llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/rocm-sdk/lib

# vcpkg + uv for convenience in shells.
RUN git clone https://github.com/Microsoft/vcpkg.git ~/vcpkg && \
    ~/vcpkg/bootstrap-vcpkg.sh && \
    echo 'export PATH="$HOME/vcpkg:$PATH"' >> ~/.bashrc
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Keep Codex's executable outside the state volume mounted at ~/.codex.
# CODEX_HOME applies only to the installer, so sessions use the mounted state.
RUN <<'INSTALL'
#!/bin/bash
set -euo pipefail
curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_HOME="$HOME/.local/share/codex-cli" CODEX_NON_INTERACTIVE=1 sh
curl -fsSL https://claude.ai/install.sh | bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
codex --version
claude --version
agy --version
INSTALL

RUN echo 'alias ll="ls -la"' >> ~/.bashrc && \
    echo 'alias la="ls -la"' >> ~/.bashrc && \
    echo 'alias uvx="uv run --with"' >> ~/.bashrc

EXPOSE 8080 3000 5000
ENTRYPOINT ["/usr/bin/tini", "-g", "--"]
CMD ["sleep", "infinity"]
