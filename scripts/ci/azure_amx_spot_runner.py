#!/usr/bin/env python3
## @file azure_amx_spot_runner.py
# @brief Provision an ephemeral Azure AMX Spot VM on demand, execute pre-built staged AMX test images, and guarantee teardown.
"""On-demand ephemeral Azure AMX Spot runner driver for pre-built CI test images.

This driver never compiles Llaminar on the Azure VM. GitHub-hosted `ubuntu-24.04`
runners compile and stage the digest-pinned AMX `test-runner` image to GHCR, then
this script:
  1. Reaps any stale leased AMX CI Spot VMs older than `--max-age-minutes` in the
     dedicated resource group (safety net against interrupted workflows).
  2. Provisions a Spot VM (default `Standard_E2ds_v6`, 2 vCPU, 16 GiB RAM, 110 GiB
     NVMe, `$0.0303/hr` Spot in `eastus2`) locked down to the controller runner's
     exact `/32` IPv4 address with an ephemeral per-run ED25519 SSH key and a
     90-minute cloud-init self-destruct failsafe timer.
  3. Authenticates native `amx_tile`, `amx_int8`, `amx_bf16` + AVX-512 VNNI flags
     on every visible vCPU, pulls the pre-built digest-pinned AMX `test-runner`
     image onto NVMe, and executes `run_image_gate.py --test-staged-image`.
  4. Copies compact test receipts and logs back to the hosted runner.
  5. Always tears down the VM, NIC, OS disk, Public IP, and NSG in Python `finally:`
     AND supports idempotent standalone `teardown` from an `if: always()` CI step.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PURPOSE_TAG = "amx-ci-spot"
ADMIN_USER = "llaminarci"
DEFAULT_LOCATION = "eastus2"
DEFAULT_VM_SIZE = "Standard_E2ds_v6"
DEFAULT_IMAGE = "Canonical:ubuntu-24_04-lts:server:latest"
VNET_NAME = "vnet-llaminar-amx-ci"
SUBNET_NAME = "snet-llaminar-amx-ci"
REQUIRED_AMX_FLAGS = frozenset({
    "sse4_1", "avx", "avx2", "fma", "f16c", "bmi1", "bmi2", "popcnt",
    "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_vnni",
    "amx_tile", "amx_int8", "amx_bf16",
})
STAGED_DIGEST_RE = re.compile(r"^ghcr\.io/[a-z0-9_.-]+/[a-z0-9_.-]+@sha256:[0-9a-f]{64}$")
LEASE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,36}$")


def sanitize_lease_id(raw: str) -> str:
    """Normalize an arbitrary workflow run/attempt identifier to a safe Azure resource suffix."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)[:36].rstrip("-")
    if not LEASE_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid lease identifier after normalization: {raw!r} -> {cleaned!r}")
    return cleaned


def lease_resource_names(lease_id: str) -> dict[str, str]:
    """Return deterministic Azure resource names for one ephemeral AMX Spot lease."""
    lid = sanitize_lease_id(lease_id)
    return {
        "lease_id": lid,
        "vm": f"amx-ci-vm-{lid}",
        "nic": f"amx-ci-nic-{lid}",
        "pip": f"amx-ci-pip-{lid}",
        "nsg": f"amx-ci-nsg-{lid}",
        "osdisk": f"amx-ci-osdisk-{lid}",
    }


def detect_controller_ipv4() -> str:
    """Resolve the hosted runner's canonical public IPv4 /32 for the per-lease SSH NSG rule."""
    override = os.environ.get("LLAMINAR_AMX_CONTROLLER_IP", "").strip()
    if override:
        addr = ipaddress.IPv4Address(override)
        if not addr.is_global:
            raise ValueError(f"Controller IP must be a global IPv4 address: {override}")
        return f"{addr}/32"
    errors = []
    for url in ("https://api.ipify.org", "https://ifconfig.me/ip", "https://checkip.amazonaws.com"):
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                candidate = resp.read().decode("utf-8").strip()
            addr = ipaddress.IPv4Address(candidate)
            if addr.is_global:
                return f"{addr}/32"
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(f"Failed to determine public IPv4 address of CI controller: {'; '.join(errors)}")


def build_cloud_init(self_destruct_minutes: int) -> str:
    """Build cloud-init user-data that mounts NVMe, installs Docker, and arms a hard self-destruct timer."""
    if self_destruct_minutes <= 0 or self_destruct_minutes > 360:
        raise ValueError("self_destruct_minutes must be in [1, 360]")
    return f"""#cloud-config
package_update: true
packages:
  - docker.io
  - git
  - python3
write_files:
  - path: /usr/local/sbin/llaminar-amx-init.sh
    permissions: "0755"
    owner: root:root
    content: |
      #!/usr/bin/env bash
      set -euxo pipefail
      systemd-run --unit=llaminar-amx-self-destruct --on-active={self_destruct_minutes}m /sbin/poweroff || true
      sysctl -w kernel.core_pattern=/proc/llaminar-core-disabled || true
      mkdir -p /mnt/nvme
      NVME_DEV=""
      for candidate in /dev/disk/azure/local/by-serial/* /dev/nvme*n1; do
        [[ -e "$candidate" ]] || continue
        dev=$(readlink -f "$candidate")
        [[ -b "$dev" ]] || continue
        if ! lsblk -no MOUNTPOINT "$dev" 2>/dev/null | grep -q '/'; then
          NVME_DEV="$dev"
          break
        fi
      done
      if [[ -n "$NVME_DEV" ]]; then
        mkfs.ext4 -F "$NVME_DEV"
        mount -o discard,noatime "$NVME_DEV" /mnt/nvme
      fi
      mkdir -p /mnt/nvme/docker /mnt/nvme/work
      chown -R {ADMIN_USER}:{ADMIN_USER} /mnt/nvme/work
      systemctl stop docker.service docker.socket || true
      mkdir -p /etc/docker
      printf '{{"data-root":"/mnt/nvme/docker"}}\\n' > /etc/docker/daemon.json
      systemctl enable --now docker.socket docker.service
      usermod -aG docker {ADMIN_USER}
      touch /var/lib/llaminar-amx-ready
runcmd:
  - ["/usr/bin/bash", "/usr/local/sbin/llaminar-amx-init.sh"]
"""


def run_az(args: list[str], *, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess[str]:
    """Execute one Azure CLI command without leaking credentials."""
    cmd = ["az", *args]
    proc = subprocess.run(
        cmd,
        check=False,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if check and proc.returncode != 0:
        if proc.stderr:
            print(f"[amx-spot] az {' '.join(args[:3])} stderr:\n{proc.stderr.strip()}",
                  file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    return proc


def list_rg_resources(resource_group: str) -> list[dict]:
    """List all resources in the dedicated AMX CI RG without combining -g and --tag."""
    listed = run_az(["resource", "list", "-g", resource_group, "-o", "json"], check=True)
    return json.loads(listed.stdout or "[]")


def ensure_network(resource_group: str, location: str) -> None:
    """Idempotently ensure the shared private VNet/Subnet exists inside the dedicated AMX CI RG."""
    probe = run_az(["network", "vnet", "show", "-g", resource_group, "-n", VNET_NAME], check=False)
    if probe.returncode == 0:
        return
    run_az([
        "network", "vnet", "create",
        "-g", resource_group,
        "-l", location,
        "-n", VNET_NAME,
        "--address-prefixes", "10.214.0.0/16",
        "--subnet-name", SUBNET_NAME,
        "--subnet-prefixes", "10.214.1.0/24",
        "--tags", f"llaminar-purpose={PURPOSE_TAG}", "llaminar-shared=true",
        "-o", "none",
    ])


def build_spot_vm_create_command(
    *,
    resource_group: str,
    location: str,
    vm_size: str,
    image: str,
    names: dict[str, str],
    ssh_pub_key_path: Path,
    cloud_init_path: Path,
    created_utc: str,
) -> list[str]:
    """Construct the exact Spot VM creation command with guaranteed Delete eviction and disk/NIC cleanup."""
    if not re.fullmatch(r"Standard_[A-Za-z0-9_]+", vm_size):
        raise ValueError(f"Unsupported Azure VM size: {vm_size!r}")
    return [
        "vm", "create",
        "--resource-group", resource_group,
        "--location", location,
        "--name", names["vm"],
        "--size", vm_size,
        "--image", image,
        "--security-type", "Standard",
        "--priority", "Spot",
        "--eviction-policy", "Delete",
        "--max-price", "-1",
        "--admin-username", ADMIN_USER,
        "--ssh-key-values", str(ssh_pub_key_path),
        "--nics", names["nic"],
        "--os-disk-name", names["osdisk"],
        "--os-disk-delete-option", "Delete",
        "--nic-delete-option", "Delete",
        "--custom-data", str(cloud_init_path),
        "--tags",
        f"llaminar-purpose={PURPOSE_TAG}",
        f"llaminar-lease={names['lease_id']}",
        f"llaminar-created-utc={created_utc}",
        "-o", "json",
    ]


def teardown_lease(resource_group: str, lease_id: str) -> None:
    """Idempotently delete every Azure resource owned by one ephemeral AMX Spot lease and verify deletion."""
    names = lease_resource_names(lease_id)
    print(f"[amx-spot] tearing down lease={names['lease_id']} in rg={resource_group}", flush=True)

    # 1. Delete VM first (deleteOption=Delete automatically removes attached NIC & OS disk).
    run_az(["vm", "delete", "-g", resource_group, "-n", names["vm"], "--yes", "--force-deletion", "true"],
           check=False)

    # 2. Explicitly delete NIC, OS disk, Public IP, and NSG in case creation was interrupted mid-flight.
    for subcmd, res_name in (
        (["network", "nic", "delete"], names["nic"]),
        (["disk", "delete", "--yes"], names["osdisk"]),
        (["network", "public-ip", "delete"], names["pip"]),
        (["network", "nsg", "delete"], names["nsg"]),
    ):
        run_az([*subcmd, "-g", resource_group, "-n", res_name], check=False)

    # 3. Verify zero resources remain for this lease tag (filter in Python; az forbids -g with --tag).
    def lease_resource_ids() -> list[str]:
        return [
            res["id"]
            for res in list_rg_resources(resource_group)
            if (res.get("tags") or {}).get("llaminar-lease") == names["lease_id"] and res.get("id")
        ]

    remaining = lease_resource_ids()
    if remaining:
        print(f"[amx-spot] retrying deletion of {len(remaining)} leftover resource(s): {remaining}", flush=True)
        run_az(["resource", "delete", "--ids", *remaining], check=False)
        still = lease_resource_ids()
        if still:
            raise RuntimeError(f"Failed to retire all Azure resources for lease {names['lease_id']}: {still}")
    print(f"[amx-spot] lease={names['lease_id']} cleanly retired (0 remaining resources)", flush=True)


def reap_stale_leases(resource_group: str, max_age_minutes: int, *, now_utc: datetime | None = None) -> list[str]:
    """Delete any stale AMX CI Spot leases older than max_age_minutes in the dedicated RG."""
    now = now_utc or datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=max_age_minutes)
    try:
        resources = list_rg_resources(resource_group)
    except Exception as exc:
        print(f"[amx-spot] reap skipped (list failed): {exc}", file=sys.stderr, flush=True)
        return []
    stale_leases: set[str] = set()
    for res in resources:
        tags = res.get("tags") or {}
        if tags.get("llaminar-purpose") != PURPOSE_TAG:
            continue
        if tags.get("llaminar-shared") == "true":
            continue
        lid = tags.get("llaminar-lease")
        created_raw = tags.get("llaminar-created-utc")
        if not lid or not created_raw:
            continue
        try:
            created = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if created < cutoff:
            stale_leases.add(lid)
    retired = []
    for lid in sorted(stale_leases):
        try:
            teardown_lease(resource_group, lid)
            retired.append(lid)
        except Exception as exc:
            print(f"[amx-spot] warning: failed to reap stale lease {lid}: {exc}", file=sys.stderr, flush=True)
    return retired


def ssh_base_args(key_path: Path, host: str) -> list[str]:
    """Return strict ephemeral-host SSH arguments without polluting ~/.ssh/known_hosts."""
    return [
        "ssh",
        "-i", str(key_path),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=6",
        f"{ADMIN_USER}@{host}",
    ]


def _fetch_cloud_init_diagnostics(key_path: Path, host: str) -> str:
    """Capture concise cloud-init and Docker diagnostics from a Spot VM before tearing it down."""
    diag_cmd = (
        "cloud-init status --long 2>&1 || true; "
        "echo '--- cloud-init-output.log tail ---'; "
        "sudo tail -n 80 /var/log/cloud-init-output.log 2>&1 || tail -n 80 /var/log/cloud-init-output.log 2>&1 || true; "
        "echo '--- docker/ready ---'; "
        "ls -la /var/lib/llaminar-amx-ready 2>&1 || true; "
        "id; docker info 2>&1 | head -n 20 || true"
    )
    res = subprocess.run([*ssh_base_args(key_path, host), diag_cmd],
                         text=True, capture_output=True, check=False)
    return (res.stdout + "\n" + res.stderr).strip()


def wait_for_vm_ready(key_path: Path, host: str, timeout_seconds: int = 420) -> None:
    """Wait until SSH responds, cloud-init finishes Docker+NVMe setup, and AMX flags are present."""
    deadline = time.monotonic() + timeout_seconds
    probe_cmd = (
        "if [ -f /var/lib/llaminar-amx-ready ]; then "
        "docker info --format '{{.DockerRootDir}}' && grep -m1 '^flags' /proc/cpuinfo; "
        "else "
        "printf 'CLOUD_INIT_STATUS:%s\\n' \"$(cloud-init status 2>/dev/null || echo unknown)\"; "
        "exit 2; "
        "fi"
    )
    last_err = ""
    while time.monotonic() < deadline:
        res = subprocess.run(
            [*ssh_base_args(key_path, host), probe_cmd],
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and "flags" in res.stdout:
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            docker_root = lines[0] if lines else "unknown"
            flags_line = next((ln for ln in lines if ln.startswith("flags")), "")
            flags = set(flags_line.split(":", 1)[1].split())
            missing = sorted(REQUIRED_AMX_FLAGS - flags)
            if missing:
                raise RuntimeError(f"Provisioned Spot VM {host} lacks required AMX/AVX-512 flags: {', '.join(missing)}")
            print(
                f"[amx-spot] VM {host} ready with verified AMX + AVX-512 flags (DockerRootDir={docker_root})",
                flush=True,
            )
            return
        combined = (res.stdout + "\n" + res.stderr).strip()
        if "CLOUD_INIT_STATUS:" in res.stdout:
            status_line = res.stdout.split("CLOUD_INIT_STATUS:", 1)[1].strip().lower()
            if any(term in status_line for term in ("error", "degraded", "done")):
                diag = _fetch_cloud_init_diagnostics(key_path, host)
                raise RuntimeError(
                    f"AMX Spot VM {host} cloud-init reached terminal state ({status_line}) "
                    f"without /var/lib/llaminar-amx-ready:\n{diag}"
                )
        last_err = combined.splitlines()[-1:] if combined else [""]
        time.sleep(10)
    diag = _fetch_cloud_init_diagnostics(key_path, host)
    raise TimeoutError(f"Timed out waiting for AMX Spot VM {host} readiness ({last_err}):\n{diag}")


def run_amx_spot_test(args: argparse.Namespace) -> int:
    """Provision the Spot VM, run pre-built staged AMX tests, retrieve artifacts, and always tear down."""
    if not STAGED_DIGEST_RE.fullmatch(args.staged_image):
        raise ValueError(f"--staged-image must be a digest-pinned GHCR reference: {args.staged_image!r}")
    names = lease_resource_names(args.lease_id)
    output_dir = args.output.resolve()
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    reap_stale_leases(args.resource_group, args.reap_age_minutes)
    controller_cidr = detect_controller_ipv4()
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(
        f"[amx-spot] provisioning lease={names['lease_id']} sku={args.vm_size} "
        f"region={args.location} rg={args.resource_group} ssh_source={controller_cidr}",
        flush=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="llaminar-amx-spot-"))
    os.chmod(tmp_dir, 0o700)
    try:
        key_path = tmp_dir / "id_ed25519"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key_path)], check=True)
        cloud_init_path = tmp_dir / "cloud-init.yaml"
        cloud_init_path.write_text(build_cloud_init(args.self_destruct_minutes), encoding="utf-8")

        ensure_network(args.resource_group, args.location)

        tags = [
            f"llaminar-purpose={PURPOSE_TAG}",
            f"llaminar-lease={names['lease_id']}",
            f"llaminar-created-utc={created_utc}",
        ]
        # Per-lease locked-down NSG: inbound TCP/22 strictly from controller /32.
        run_az(["network", "nsg", "create", "-g", args.resource_group, "-l", args.location,
                "-n", names["nsg"], "--tags", *tags, "-o", "none"])
        run_az([
            "network", "nsg", "rule", "create",
            "-g", args.resource_group, "--nsg-name", names["nsg"],
            "-n", "allow-controller-ssh", "--priority", "100",
            "--access", "Allow", "--protocol", "Tcp", "--direction", "Inbound",
            "--source-address-prefixes", controller_cidr, "--source-port-ranges", "*",
            "--destination-address-prefixes", "*", "--destination-port-ranges", "22",
            "-o", "none",
        ])
        run_az([
            "network", "public-ip", "create",
            "-g", args.resource_group, "-l", args.location,
            "-n", names["pip"], "--sku", "Standard", "--allocation-method", "Static",
            "--tags", *tags, "-o", "none",
        ])
        run_az([
            "network", "nic", "create",
            "-g", args.resource_group, "-l", args.location,
            "-n", names["nic"], "--vnet-name", VNET_NAME, "--subnet", SUBNET_NAME,
            "--network-security-group", names["nsg"], "--public-ip-address", names["pip"],
            "--tags", *tags, "-o", "none",
        ])
        vm_cmd = build_spot_vm_create_command(
            resource_group=args.resource_group,
            location=args.location,
            vm_size=args.vm_size,
            image=args.image,
            names=names,
            ssh_pub_key_path=key_path.with_suffix(".pub"),
            cloud_init_path=cloud_init_path,
            created_utc=created_utc,
        )
        vm_info = None
        for attempt in range(1, 21):
            proc = run_az(vm_cmd, check=False)
            if proc.returncode == 0:
                vm_info = json.loads(proc.stdout)
                break
            err_text = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if "LowPriorityCores" in err_text and attempt < 20:
                print(
                    f"[amx-spot] Spot vCPU quota busy (attempt {attempt}/20); waiting 30s for active lease to finish",
                    flush=True,
                )
                time.sleep(30)
                reap_stale_leases(args.resource_group, args.reap_age_minutes)
                continue
            if proc.stderr:
                print(f"[amx-spot] az vm create stderr:\n{proc.stderr.strip()}", file=sys.stderr, flush=True)
            raise subprocess.CalledProcessError(proc.returncode, ["az", *vm_cmd],
                                                output=proc.stdout, stderr=proc.stderr)
        assert vm_info is not None
        public_ip = vm_info.get("publicIpAddress") or run_az([
            "network", "public-ip", "show", "-g", args.resource_group, "-n", names["pip"],
            "--query", "ipAddress", "-o", "tsv",
        ]).stdout.strip()
        if not public_ip:
            raise RuntimeError("Failed to obtain public IP address of provisioned Spot VM")

        wait_for_vm_ready(key_path, public_ip)

        # Ship a minimal git bundle of HEAD so run_image_gate.py authenticates exact source revision/tree
        # without ever compiling anything on the Spot VM.
        head_sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        bundle_path = tmp_dir / "head.bundle"
        subprocess.run(["git", "-C", str(ROOT), "bundle", "create", str(bundle_path), "HEAD"], check=True)
        subprocess.run([
            "scp", "-i", str(key_path),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            str(bundle_path), f"{ADMIN_USER}@{public_ip}:/mnt/nvme/work/head.bundle",
        ], check=True)

        # Authenticate Docker on the Spot VM to pull the pre-built GHCR image using GITHUB_TOKEN over stdin.
        gh_token = os.environ.get("GITHUB_TOKEN", "")
        gh_actor = os.environ.get("GITHUB_ACTOR", "x-access-token")
        if gh_token:
            subprocess.run(
                [*ssh_base_args(key_path, public_ip),
                 f"docker login ghcr.io -u {shlex.quote(gh_actor)} --password-stdin"],
                input=gh_token + "\n",
                text=True,
                check=True,
            )

        remote_gate_cmd = [
            "python3", "scripts/ci/run_image_gate.py",
            "--test-staged-image", args.staged_image,
            "--cpu-isa", "AMX",
            "--pr-scope", "host",
            "--pr-gpus", "none",
            "--shard-index", str(args.shard_index),
            "--shard-count", str(args.shard_count),
            "--output", "/mnt/nvme/work/image-gate",
        ]
        remote_script = (
            "bash --norc --noprofile -euo pipefail -c "
            + shlex.quote(
                "rm -rf /mnt/nvme/work/repo /mnt/nvme/work/image-gate; "
                "git clone -q /mnt/nvme/work/head.bundle /mnt/nvme/work/repo; "
                "rm -f /mnt/nvme/work/head.bundle; "
                f"git -C /mnt/nvme/work/repo checkout -q {shlex.quote(head_sha)}; "
                f"test \"$(git -C /mnt/nvme/work/repo rev-parse HEAD)\" = {shlex.quote(head_sha)}; "
                "cd /mnt/nvme/work/repo; "
                + " ".join(shlex.quote(part) for part in remote_gate_cmd)
            )
        )
        print(f"[amx-spot] executing pre-built AMX test container on {public_ip}", flush=True)
        exec_res = subprocess.run([*ssh_base_args(key_path, public_ip), remote_script], check=False)

        # Always pull back compact gate evidence & logs before tearing down the VM.
        tar_fetch = subprocess.run(
            [*ssh_base_args(key_path, public_ip),
             "test -d /mnt/nvme/work/image-gate && "
             "tar -C /mnt/nvme/work/image-gate --exclude='*/pr-tests-home' -czf - ."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if tar_fetch.returncode == 0 and tar_fetch.stdout:
            subprocess.run(["tar", "-C", str(output_dir), "-xzf", "-"],
                           input=tar_fetch.stdout, check=False)

        if exec_res.returncode != 0:
            print(f"[amx-spot] AMX staged test execution failed with exit code {exec_res.returncode}",
                  file=sys.stderr, flush=True)
            return exec_res.returncode
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        teardown_lease(args.resource_group, names["lease_id"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Spin up an AMX Spot VM, execute staged AMX tests, and tear down")
    p_run.add_argument("--resource-group", required=True)
    p_run.add_argument("--location", default=DEFAULT_LOCATION)
    p_run.add_argument("--vm-size", default=DEFAULT_VM_SIZE)
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--lease-id", required=True)
    p_run.add_argument("--staged-image", required=True, help="Digest-pinned GHCR AMX test-runner reference")
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--shard-index", type=int, default=0)
    p_run.add_argument("--shard-count", type=int, default=1)
    p_run.add_argument("--self-destruct-minutes", type=int, default=90)
    p_run.add_argument("--reap-age-minutes", type=int, default=120)

    p_down = sub.add_parser("teardown", help="Idempotently delete all Azure resources for a lease")
    p_down.add_argument("--resource-group", required=True)
    p_down.add_argument("--lease-id", required=True)

    p_reap = sub.add_parser("reap", help="Delete stale leased AMX Spot resources older than max-age-minutes")
    p_reap.add_argument("--resource-group", required=True)
    p_reap.add_argument("--max-age-minutes", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return run_amx_spot_test(args)
    if args.command == "teardown":
        teardown_lease(args.resource_group, args.lease_id)
        return 0
    if args.command == "reap":
        retired = reap_stale_leases(args.resource_group, args.max_age_minutes)
        print(f"[amx-spot] reaped {len(retired)} stale lease(s): {retired}", flush=True)
        return 0
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[amx-spot] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
