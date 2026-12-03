# Production image certification

The release path is **feature → develop → rc/* → master**. Feature PRs run
Unit/host checks on both ISAs and hardware-qualified production preflight on AVX2;
develop publishes build-only images. A non-draft
RC-to-master PR qualifies that frozen published pair through complete
preflight, numerical panels, six five-phase OpenCode sessions and benchmarks.
All RC jobs run on the Xeon runner. Only a certified RC merge publishes a
GitHub release and its retained evidence.

The shared [Llaminar testing workflow](../.agents/llaminar-testing/SKILL.md)
routes these gates and focused diagnostics. The standalone
`scripts/ci/run_production_pipeline.py` retains its broader local image
qualification sequence, including generation and HTTP/cross-host tests.
Those optional tools do not add phases to RC certification.

## Feature PRs into develop

Ordinary work starts from current `develop` on a branch named
`feat/short-feature-description`. Commit messages and PR titles use
Conventional Commits. The AVX2, AVX512 and ARM64 checks must pass on the
up-to-date feature PR before it can squash-merge into `develop`. PRs by
another contributor also require the owner’s review. Only explicit user
direction starts the separate
`rc/*`-to-`master` release PR and its full certification/release workflow.

Documentation and CI/CD workflow maintenance may be committed and pushed
directly to `develop` with `[skip ci]` and `git commit --no-verify`. Keep this
exception limited to those changes; production code still uses the feature PR
and its required gates. Restore any temporary maintenance exception in the
develop ruleset immediately after the push.

`.github/workflows/develop-pr.yml` tests same-repository feature PRs targeting
`develop` only when they are not drafts. Both its caller and protected reusable
gate skip drafts before allocating runners. Marking a draft ready for review
triggers the required checks through `ready_for_review`. The master PR jobs,
branch-policy check and PR-triggered Copilot setup use the same draft policy.
GitHub can still show a skipped workflow entry for a draft event; no PR job runs.

The `ARM64 build and Unit + host` check builds the shared Dockerfile
`test-runner` and `runtime` targets on GitHub's standard `ubuntu-24.04-arm`
runner for ready PRs into `develop`. Both images enable baseline NEON and
CUDA for GB10 (`sm_121`). The `arm64-pr` test inventory builds Integration
executables and seals them in the test-runner alongside the Release runtime
closure. CMake derives the `ARM64PR` scope from the ARM and NEON
registrations in Unit and production preflight. These cover NEON arithmetic
and code generation, native grouped projections and GDN, quantized KV and
sparse attention, and Linux OpenMP/MPI placement and loader behavior. The
shared PR driver verifies the installed receipt, runs both subsets without
GPU devices or models, and retains JUnit logs. The check also starts the
sibling Release application with `--help`.
The ARM PR exports compact diagnostics from the original Integration build
attempt before enforcing its status at the shared builder boundary. Failed
attempts cannot produce runtime or test-runner images. Other inventories retain
ordinary build-failure cache semantics. BuildKit progress records distinguish
cached attempts by their retained nonce. The workflow exposes GitHub's runtime
cache credentials to subsequent build steps through
`crazy-max/ghaction-github-runtime`; these credentials are not build arguments
or evidence artifacts.
Optional-ISA register proofs cover DotProd and I8MM in Release and Integration
inside one cached BuildKit operation, exporting evidence directly without
loading another test image. Failed proofs still export diagnostics, but their
recorded exit status fails the job; cache hits are reused evidence, not fresh
compiler execution. These probes do not replace the canonical NEON gates.
See [GitHub's standard ARM64 runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).

The ARM host scope generates deterministic QFN fixture weights for bounded
prefill and decode projection replay, sparse attention and per-layer embedding
execution. These component tests check native arithmetic and retained state.
End-to-end QFN inference still requires the full published checkpoint geometry
and its real-model qualification.

The `CI` workflow runs the same runtime build on pushes to `develop` and
publishes `develop-arm64` and `sha-<commit>-arm64` after the startup smoke
test. The ARM64 image contains CPU kernels and CUDA code for `sm_121`.
It shares the canonical CUDA/NCCL installer and serves on DGX Spark with
the NVIDIA Container Toolkit. GPU execution requires a separate hardware
qualification. The pinned ROCm SDK remains on the x86-64 images.

Separate self-hosted runners build AVX2 and AVX512 full-backend
`model-free` test images in parallel. Each image executes complete device-free
`Unit` plus the
production-preflight `host` lane. The canonical production scheduler owns
host selection. That container receives no GPU devices or model mounts.
AVX2 then runs the complete hardware-qualified production preflight inventory
in a separate container exposing both GPUs. This includes the CUDA, ROCm and
exclusive lanes, mixed vendors and multi-rank fixtures. Maximum-context
allocation is priced independently for dense and MoE models with MTP on and
off. The shared runner uses observed free bytes on the original GPU. Dedicated
production preflight uses its total capacity and requires capable cards to be
available for the test. Each selected cell must physically materialize every
applicable depth policy at the full model context. Canonical hardware
qualification records unavailable declared geometries as unqualified; it never
turns a selected-test failure or skip into a pass. This is PR validation, not
release certification. The checkout is the PR merge ref, so the tests
include the proposed integration with `develop`.

The `develop` ruleset requires an up-to-date PR, squash merge, and these
GitHub Actions checks.

- `Develop PR / Unit + hardware preflight (AVX2)`
- `Develop PR / Unit + host (AVX512)`
- `ARM64 build and Unit + host`

Repository administrators can preview the CI ruleset with
`python3 scripts/ci/apply_master_ruleset.py --develop-only` and install it
with `--develop-only --apply`. Verify that the ARM64 job appears on a ready PR
before activating the required context. Open PRs whose branches lack the
ARM64 workflow must bring in a `develop` revision that contains it.
The AVX2 check requires the hardware-qualified production preflight scope.
Repository administrators have an explicit PR-only bypass for authorized
manual merges. Direct human pushes, force pushes and deletion remain rejected.
`.github/workflows/develop-auto-merge.yml` arms GitHub's native
auto-merge for same-repository, non-draft PRs. GitHub loads this
`pull_request_target` policy from the trusted default branch, `master`, even
when the PR targets `develop`. Install workflow updates on the default branch
before expecting them to arm new PRs. The workflow authenticates the event's
head SHA and arms GitHub's native squash auto-merge.

For original PR author `dbsanfte` (GitHub user ID `3513358`), the workflow
uses a short-lived installation token for the private `Llaminar/llaminar-bot`
app. GitHub enforces all three required checks and strict branch freshness for the
app. Other authors use the existing `DEVELOP_AUTOMERGE_TOKEN` and require the
owner's review. Re-running a job as the owner does not change the PR author.
Editing an existing owner PR description migrates a request armed by the old
maintainer token to the app at the same head. An edit leaves an explicitly
disabled request alone and does not trigger either ISA test job.

Create the token in GitHub's fine-grained token settings with resource owner
`Llaminar` and only repository `llaminar`, then install or rotate it through
`gh secret set DEVELOP_AUTOMERGE_TOKEN --repo Llaminar/llaminar`. This command
prompts for the value; credential values do not belong in source or evidence
files. Replace the secret before its configured expiration.

The PR workflow calls `.github/workflows/develop-pr-tests.yml@develop`, a reusable
workflow pinned to the protected branch. The runner group admits that stable
workflow reference while the default checkout still tests the caller's PR
merge ref. Both workflows grant only Contents read access and pass no secrets.
The called job admits only same-repository pull requests targeting `develop`.

The AVX2 job targets `llaminar-develop-avx2` on the organization development
host; the AVX512 job targets the repository runner label `llaminar-avx512`.
Custom-label routing accommodates both runner scopes. The AVX2 host retains
its `Develop CI` group restrictions on the protected reusable workflow.
The matrix allows two parallel jobs and disables fail-fast, so one ISA failure
does not cancel the other. Each PR/ISA job has its own
`llaminar-develop-pr-<number>-<ISA>` concurrency group with
`cancel-in-progress: true`, so a new commit cancels obsolete work for that
same PR and ISA without serializing its two hosts.
Each host serializes its own PR jobs.
Each job calls `run_develop_image_gate.py --cpu-isa <ISA>` without publication.
An AVX2-only test job defaults to `--pr-gpus CUDA+ROCm`, including when the protected caller supplies only the ISA. AVX512 defaults to `none`.
Before toolchain preparation, CPU admission checks every visible CPU against
the requested shipped ISA contract, including AVX512-VNNI for AVX512. Missing
flags fail explicitly instead of changing the ISA; a runner label alone is
not hardware qualification.
Build-only publication does not require native ISA support.

PR registry cache access is `import-only`, with no registry credentials or
cache export. The `cache-develop-toolchain` action restores or builds complete,
dependency-bound OCI images before source compilation. No registry-write
permission is granted. The model-free image compiles Unit and preflight
executables. For CUDA builds, CMake uses the smaller of physical memory and
the visible cgroup v2 limit to budget native jobs. When Ninja's default
concurrency exceeds that budget, compilers and linkers share a Ninja pool
sized at 4 GiB per job after 4 GiB of host headroom. On hosts with less than
2 GiB of usable memory per default Ninja job, each nvcc invocation compiles
the requested SMs in sequence. The build
still uses unrestricted `--parallel` and the complete GPU architecture list.

`run_develop_pr_tests.py --scope unit-and-host` executes complete
Unit and host inventories. Unit retains unrestricted parallelism; host uses
canonical serial scheduling. PR test containers set the core-file limit to zero
so intentional death tests exercise their fatal signal within the replay deadline.
The subsequent AVX2 `--scope hardware-preflight`
transaction observes native hardware and qualifies the complete CMake inventory.
All selected CUDA, ROCm and exclusive entries run sequentially on this host's
one CPU package. MPI process count does not determine physical GPU count.
`GPU_DEVICES` or the paired `CUDA_DEVICES`/`ROCM_DEVICES` declarations represent
local physical cardinality (`LocalHostDevices`); original NUMA ownership,
ISA cohorts and directed peer access retain their stricter requirements. PCI
NUMA `-1` is valid unknown locality, never evidence for an original NUMA cohort.
The HIP hostcall listener and pooled lookup graphs that issue a system-scope
compare/exchange on mapped host memory require the original ROCm device to
report native host atomics. Stream wait/write, finite-join and ordinary GPU
compute tests retain their own hardware requirements.
Both vendors are mandatory, and selected-test failures and skips fail the gate.
Logs and JUnit evidence are retained in `pr-tests/` and `pr-tests/gpu/`;
`pr-tests/pr-validation.json` binds both receipts as `unit-and-hardware-preflight`
evidence and proves their union exactly matches the qualified inventory.
The receipt retains all registered, selected and unqualified tests with reasons.
`pr-tests/gpu/hardware-skips.xml` lists each hardware skip separately in JUnit.
For a missing GPU it gives the required and observed counts by vendor. A test
requiring one CUDA and one ROCm GPU still runs when both are present.
Model staging, generation, HF parity, E2E and benchmarks remain separate gates.
The workflow run's **Artifacts** section contains build logs, image/test receipts
and CTest/JUnit evidence under each ISA's name. After a PR check or develop
image publication fails or times out, the run summary also links `failed-job-logs-<run>-<attempt>`.
Each file contains GitHub's transcript for one failed or interrupted job, including setup,
the runner's exit status and cleanup. A separate runner collects these logs
so they survive a killed build process. Logs are retained for 30 days.

Run the same AVX2 PR transaction locally with:

```bash
python3 scripts/ci/run_develop_image_gate.py --cpu-isa AVX2 --pr-gpus CUDA+ROCm \
  --output parity-results/develop-pr-gate
```

After merge, the ordinary develop push workflow below builds and publishes
**both** shipping ISA runtime images without running tests. Master PR certification remains a
separate, broader gate.

Real-model source admission in the RC gate runs inside the six blessed cells'
numerical fixtures on both ISAs. There is no separate broad QFN admission
matrix or standalone HTTP gate. Every selected native cell must execute with
its complete source, stage and lifecycle obligations; missing required hardware
fails qualification. PR receipts do not satisfy full production
preflight or numerical acceptance.

## Develop branch image publication

`.github/workflows/ci.yml` runs on pushes to `develop` and explicit manual
dispatches on `develop`. Its AVX512 and AVX2 lanes run in parallel on standard
GitHub-hosted `ubuntu-24.04` x64 runners. Each ISA's reusable workflow gives
toolchain preparation and Release compilation separate VMs and a four-hour
limit each. The jobs reclaim disk used by the runner's preinstalled Android
and language SDKs. Image publication has its own
`llaminar-develop-images` concurrency group with `cancel-in-progress: true`:
at most one develop publication runs, and a newer merge cancels its predecessor.
The x86 PR checks use the separate self-hosted queues.

The preparation job checks for the exact OCI cache entry and builds and saves
it on a miss. The dependent build job restores that entry, verifies the OCI
image against the committed dependencies and ISA, and fails early if the
handoff is missing. The build job runs `scripts/ci/run_develop_image_gate.py --build-only --stage`
with its own `--cpu-isa`. It builds the full CPU/CUDA/ROCm Release runtime for
that ISA, with Integration compilation disabled. The workflow runs no Unit, integration,
production-preflight, model, E2E or benchmark tests and attaches no certificate.
Compiler resource/spill checks remain part of building production code.

Each job uploads the verified image to its rolling GHCR staging tag and records
the immutable registry manifest digest. The `--publish-staged` job downloads
both staging receipts from the same workflow run. It verifies their source,
ISA and registry image labels before writing `ghcr.io/llaminar/llaminar:develop`
and `:develop-avx2`. Matching
`develop-<40-character SHA>` and `develop-<40-character SHA>-avx2` tags identify
the same bytes. A conflicting source-pinned tag is fatal; branch tags are
movable. The build receipt explicitly records `validation: build-only` and
contains no invented test result. These are development images, not certified
release artifacts.

The ARM64 PR check and ARM64 publication job use the same OCI toolchain
cache action and bind the verified NEON manifest to each source build. A
cold ARM64 job checkpoints the CUDA SDK in the Actions cache under
`llaminar-gpu-sdk-neon` and saves the complete OCI toolchain before compiling
Llaminar. The ARM64 PR job also imports and exports its test-runner layers
under `llaminar-build-neon-pr` on the PR merge ref. A separate Actions
cache transfers the shared 5 GB ccache mount across revisions of the
same PR with the same verified NEON toolchain. The cache key identifies
the source tree and its restore prefix identifies the toolchain manifest.
The runtime export reuses
that job's local BuildKit layers. The ARM64 publication job imports and
exports `ghcr.io/llaminar/llaminar:build-cache-develop-neon`. ARM64 PRs read
that registry cache without writing to it.

The publication worker imports and exports registry-backed BuildKit caches selected by
`LLAMINAR_DOCKER_BUILD_CACHE_IMAGE`, with separate `-avx512` and `-avx2` tags.
The workflow stores these under `ghcr.io/llaminar/llaminar:build-cache-develop`.
Registry access defaults to `read-write` for publication; PRs explicitly select
`import-only`, with no registry cache export. Local host-path and registry cache
authorities are mutually exclusive.

PR checks, cold x86 publication toolchain jobs, and the ARM64 publication job use
`.github/actions/cache-develop-toolchain`.
Llaminar test builds require CMake and CTest 4.0 or later. The toolchain and
installed runner share the Kitware package pinned in `requirements.txt` so
CTest reports each MPI owner’s timeout signal and grace period in its inventory.
`toolchain_cache.py` constructs a restricted committed dependency context and
keys a complete OCI toolchain image by those Git objects, policy version and
CPU ISA. Source-only commits retain the key. SDK/installer, dependency-pin,
Dockerfile and packaging-policy changes invalidate it. An undeclared dependency
is absent from that build context and fails explicitly.

An exact Actions cache hit restores the complete image. OCI descriptor hashes,
layer bytes, platform and input/ISA labels must authenticate before admission;
an invalid artifact fails instead of silently rebuilding. The source-bound
image driver independently admits its dependency identity and passes the
digest-pinned `toolchain=oci-layout://...` named context to Buildx. This replaces
the toolchain stage directly, without depending on intermediate solver-cache
hits. The builder declares its build arguments explicitly because an external
image does not inherit in-file ARG state. The development workflows pin Buildx and BuildKit to the same versions.

On a complete OCI cache miss, the shared action checkpoints `gpu-sdk` through
the GitHub Actions cache v2 backend in `mode=max` under `llaminar-gpu-sdk` when
the AVX2 toolchain must be built or a both-ISA publication needs either
toolchain. It also imports the ISA-specific registry layers. A cache upload
failure leaves the successfully built SDK available to the job's BuildKit
worker. The complete toolchain then builds, exports as OCI and authenticates.
It is saved before Llaminar compilation, so a later build or test failure
retains the dependency image.
Old mutable ISA toolchain layer-cache indexes are no longer used. PR entries
belong to their merge ref and cannot be
restored by develop publication or another PR. They remain reusable across
updates to that PR. Develop populates the same dependency keys for inbound PRs to read.
The repository's cache storage limit is configured in GitHub Actions settings;
GitHub owns eviction. GitHub Actions caches contain dependency images, SDK
layers and ARM64 PR image layers. GHCR carries reusable BuildKit layers between
publication runs. The
cloud jobs keep local layers and compiler-object mounts for their own build.
The named `llaminar-develop` BuildKit worker on each self-hosted PR
runner keeps its local layers and compiler-object caches across jobs. Per-ISA
`*-toolchain.json` receipts record restore/build status,
dependency fingerprint, image manifest, size and validation time. The canonical
image driver still admits and builds the exact source snapshot. See
[Docker's cache backend reference](https://docs.docker.com/build/cache/backends/gha/)
and [GitHub's cache scope rules](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching#restrictions-for-accessing-a-cache).
Artifacts retain build/publication logs, timelines and identity
receipts, never source snapshots or compiler caches.

Run the same publication locally with:

```bash
python3 scripts/ci/run_develop_image_gate.py \
  --build-only \
  --output parity-results/develop-image-gate \
  --image ghcr.io/llaminar/llaminar:develop \
  --publish
```

`--publish` requires `--build-only`, an image tag and both ISA lanes. Without
`--build-only`, the driver runs the complete device-free Unit suite and the
host preflight lane in a `model-free` test companion and cannot publish. `--cpu-isa` can narrow a local
build or PR diagnostic, never a published pair. Full production prerequisites
remain owned by `run_production_prerequisites.py` and the production pipeline.

### Dedicated development host

`192.168.68.108` (`david-stealth`) runs Ubuntu 24.04 with an i7-11800H,
8 physical cores / 16 threads, 64 GB RAM and a 1 TB system volume. Its
`llaminar-ci` system account owns `/opt/llaminar-actions-runner` and
`/home/runner/work`, with its home at `/var/lib/llaminar-ci`. The workspace
preserves the prior runner's absolute cache paths: Actions cache versions hash
the cached paths as well as compression, so moving them causes a miss even
with the same dependency key. Docker access is granted only through the Docker
group, with no passwordless sudo rule for workflow jobs. The systemd service
`actions.runner.Llaminar.llaminar-develop-108.service` starts at boot.
The release archive is verified against GitHub's declared SHA256 before
registration. Registration credentials are temporary and never belong in Git.

The AVX2 host supplies an MI50 and an NVIDIA RTX 3080 Laptop GPU. Docker's
canonical `device_args` authority exposes the NVIDIA runtime, `/dev/kfd`, DRM
nodes and their supplemental groups only to the GPU test container. The runner
does not need passwordless sudo or broad host device permissions.
An administrator-owned udev rule in
`/etc/udev/rules.d/80-llaminar-mi50-runtime-power.rules` keeps the inspected MI50's
PCI `power/control` set to `on` at add/bind. This avoids runtime-suspended UMC
telemetry reads on this host; it does not force maximum clocks. Match the
actual PCI address and vendor/device IDs when provisioning another machine.
The host's `/etc/default/grub.d/80-llaminar-iommu.cfg` appends `iommu=pt` to
`GRUB_CMDLINE_LINUX_DEFAULT`. Run `update-grub` after changing it and reboot
before qualifying hardware. Verify the MI50's IOMMU group reports `identity`
and interrupt remapping remains enabled. Passthrough removes DMA address
isolation for devices using identity domains; keep this a host-administrator
choice, never a mutation performed by PR jobs.

The host's `/etc/sysctl.d/70-llaminar-ci.conf` sets
`kernel.core_pattern=/proc/llaminar-core-disabled`. Procfs cannot create that
file, so expected-fatal native proofs retain their signals and watchdogs
without invoking the piped crash collector. `RLIMIT_CORE=0` alone does not
suppress piped collectors. Never use `/dev/null` as a core-output filename:
core dumping can replace that device in a container, contaminating tools that
use it as an empty input. Workflow jobs do not change host kernel settings.

### Protected-branch approval

The owner review rules require `@Llaminar/repository-approvers` (sole member
`dbsanfte`) for all changed files. New reviewable commits dismiss stale
approvals. The separate develop review rule grants `llaminar-bot` a review
exception. The CI ruleset still enforces its required checks, and the original
owner rule continues to cover `master` and `rc/*`.

To provision the owner auto-merge app:

1. Register the private `llaminar-bot` GitHub App under the Llaminar organization.
   Disable its webhook, grant Contents and Pull requests write plus implicit
   Metadata read, and install it on `Llaminar/llaminar` only. Upload the
   [robot avatar](assets/llaminar-bot.png) in the app's display settings.
2. Restrict the `llaminar-bot` Actions environment to a selected **branch**
   named `master`. The trusted `pull_request_target` workflow runs from that
   ref. Put the app client ID in the environment variable
   `LLAMINAR_BOT_CLIENT_ID`. Generate a private key in GitHub and import it
   into the environment secret through standard input:
   `gh secret set LLAMINAR_BOT_PRIVATE_KEY --env llaminar-bot --repo Llaminar/llaminar < /path/to/app.pem`.
3. Preview `python3 scripts/ci/apply_master_ruleset.py --owner-auto-merge-only`,
   then apply the same command with `--apply`. It copies the current review
   requirements into the develop rule and verifies them before it narrows the
   original rule to release branches. It leaves the CI rulesets in place.
4. On a same-repository owner PR, confirm that the native auto-merge enabler
   is `llaminar-bot[bot]` and the merge waits for both image checks. On another
   author's PR confirm that owner review remains required.

### ARC runner on the production host

Production-host image builds, tests and toolchain preparation share
`llaminar-develop-image-gate` with `queue: max` and
`cancel-in-progress: false`. The ARC scale set has `maxRunners: 1`, so those jobs
cannot overlap GPU work or replace an older pending run. This queue is separate
from the develop PR hosts and the cloud image publication runner.

The `llaminar-xeon` ARC scale set runs inside the host's Kubernetes cluster,
but it deliberately uses the host's Docker Unix socket rather than a DIND
sidecar. Docker's graph store is single-writer state: two daemons must never
share a writable `data-root`. Socket ownership gives the runner the host
daemon's one existing image and layer store. The workflow creates one named,
persistent `docker-container` BuildKit worker (`llaminar-ci`) within that
daemon; it is not a second Docker graph store and is retained across ephemeral
runner-pod replacement.

The checked-in deployment values are
`scripts/ci/arc/llaminar-xeon-host-docker-values.yaml`. They mount the host
workspace at the same `/home/runner/_work` spelling in the pod and on the
host, mount `/var/run/docker.sock`, and declare those paths through
`LLAMINAR_DOCKER_SHARED_ROOTS`. `docker_paths.py` accepts only those exact
same-path roots; an undeclared Kubernetes path is a fatal configuration error.
The scale set is repository-scoped (`https://github.com/Llaminar/llaminar`),
so its `github_token` needs repository runner administration rather than an
organization-owner credential.  Workflows target the unique
`llaminar-xeon-host` scale-set name, not a shared label: an old organization
scale set can otherwise retain the old `llaminar-bench` label after a control
plane loss and receive jobs under dead runner identities.  An organization URL
requires a different GitHub App or org-admin token and will leave this
repository-scoped scale set unable to create runner pods.
The scale set also mounts the existing canonical model tmpfs read-only and a
persistent host ccache root at `/var/cache/llaminar/ccache`. Before applying
the scale set, prepare the host once:

```bash
# Run on the host that owns the Kubernetes node and Docker daemon.
sudo install -d -o 1001 -g 1001 -m 0750 /home/runner/_work
sudo install -d -o 1001 -g 1001 -m 0750 /var/cache/llaminar/ccache
sudo install -d -o 1001 -g 1001 -m 0750 /var/cache/llaminar/ccache/buildkit
bash scripts/ci/setup_production_parity_tmpfs.sh --share-uid 1001
```

The cache root is an explicit `hostPath`, so it survives ARC pod recreation
and node-local runner restarts. `run_production_pipeline.py` partitions the
external Buildx OCI cache only by ISA and imports it only after a complete
prior export exists. It resets each slot on export, preventing stale manifest
blobs from growing without bound. For a test-runner/runtime pair, both targets
import the snapshot so the runtime can reuse pinned dependency layers even if
the live BuildKit worker has reclaimed them. Only the test-runner exports it;
the subsequent runtime target does not transfer the large snapshot a second
time. A runtime-only build owns its snapshot.
The Dockerfile's `ccache` mounts are one
shared `llaminar-ccache` cache in the host Docker daemon's retained
`llaminar-ci` BuildKit worker; ccache hashes compiler identity and flags, so
the two ISA lanes cannot collide. `CCACHE_MAXSIZE=50G` is the hard
compiler-cache cap. The post-job BuildKit prune is best-effort 200 GB
layer-cache housekeeping and deliberately cannot fail an otherwise valid image
gate. BuildKit
intentionally does not export writable cache-mount contents; keeping that
worker and its bounded cache is what preserves compiler objects across runner
replacement. Do not replace either path with DIND, an `emptyDir`, or a second
Docker graph store.

The same retained BuildKit graph is the dependency cache. Its keyed immutable
layers retain the pinned CUDA, ROCm, NCCL/RCCL, oneDNN, CUTLASS, Python, and
vendored-dependency builds whenever their declared inputs match. Do not bind a
mutable host directory over compiled dependency output: that would allow a
library built for another compiler, ISA, ROCm version, or source revision to
masquerade as a valid layer hit. Ccache accelerates recompilation inside a
missed layer; BuildKit authenticates whether the layer may be reused at all.

The runner pod has explicit CPU/memory **requests** for stable scheduling but
intentionally no CPU or memory limits. A Kubernetes CPU limit is a CFS quota
and would throttle the action process. The expensive BuildKit and test
containers are created through the host Docker socket, so they are host-daemon
workloads with their own cgroups rather than descendants of the runner pod.
The single-runner scale set and host-level cache discipline remain the resource
isolation boundary; do not reintroduce per-pod limits as a workaround for a
node-capacity problem.

Each CI image target writes its complete Buildx output to
`build-<target>.log` and appends start/terminal timing transitions to
`build-timeline.jsonl` in the per-ISA gate evidence directory. The develop
workflow uploads this evidence after every run, including a failure. The
timeline measures the whole target transaction—compile, filesystem assembly
and `--load` import—so local Docker import time is not misreported as compiler
time. The non-published test-runner target is deliberately runtime-derived: it
contains the sealed test closure but not the compiler toolchain, SDKs, object
archives, or duplicate Release build. Building it first imports the runtime
layers which the later publication target reuses. These are compact diagnostics,
not a cache upload; no BuildKit or ccache payload is sent to GitHub.

Native kernel harnesses also need the lightweight ROCTX annotation ABI even
when preflight selects only functional checks. The builder and test runner
use `scripts/docker/install-rocm-test-deps.sh` for that same small package
closure. Its layer follows the expensive toolchain cache boundary; neither the
serving image nor its inference dependency set acquires a profiler. CMake
validates the imported package before compilation, and the annotation runtime
preflight test calls the actual installed shared library without a GPU.

Adversarial spill-compiler probes execute as dependencies of the preflight
build target in the compiler stage. Their source-bound JSON proofs retain all
Release, Integration, Debug, and rebuild outcomes. The installed preflight
revalidates that complete evidence against its own source, configured compiler
identity and architecture set; it never attempts to invoke stripped SDK tools
or treats missing evidence as a skipped test. These small proofs are part of
the same sealed test-workspace inventory as the executable regressions.

The workflow deliberately selects Buildx's `docker-container` driver rather
than the default Docker driver: the latter cannot export the local cache
backend at all. `llaminar-ci` is the only CI BuildKit worker and remains on the
host Docker daemon after the action exits; action concurrency permits one
writer. Its `cache-binary` action feature is disabled, and the pipeline uses
only `type=local` cache import/export under the mounted host path: no compiler
or Buildx cache payload is sent to GitHub. Do not turn on automatic builder
cleanup or create per-run builders.

When the Kubernetes node is itself a k3d container, Kubernetes `hostPath`
alone reaches only that node container's filesystem. Bind the same physical
host directory into every node eligible to run `llaminar-xeon` when creating
or recreating the cluster, for example:

```bash
k3d cluster create llaminar \
  --volume '/var/cache/llaminar/ccache:/var/cache/llaminar/ccache@server:*;agent:*'
```

Verify the k3d node container has that bind before applying the Helm values.
The scale-set volume deliberately uses `type: Directory`, so a missing k3d
bind fails admission instead of creating a non-persistent node-local cache.

`setup_production_parity_tmpfs.sh` adopts the single pre-existing named tmpfs
with a bind mount when one is already exported; it never copies GGUFs or
allocates a second RAM disk. `--share-uid` grants the ARC identity read access
to sealed cached models while retaining the cache lifecycle's one owner. A
future full model-staging job must run under that cache owner or use an
explicitly delegated cache-owner transition; it must not bypass the lock and
directory-sealing protocol.

Apply the values to the existing release from a checkout visible to the host:

```bash
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
helm upgrade --reuse-values --namespace arc-runners llaminar-xeon \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set \
  --version 0.14.2 \
  --values scripts/ci/arc/llaminar-xeon-host-docker-values.yaml
```

The host Docker socket group is intentionally a deployment-specific numeric
supplemental group in that values file. Validate it before an upgrade with
`stat -c '%g' /var/run/docker.sock`; do not guess, chmod the socket, or make
two daemons share a cache directory. The legacy DIND cache directory is left
untouched for manual retirement, but no live runner consumes it.

```mermaid
flowchart TD
    D[Protected develop source and published AVX512/AVX2 pair] --> RC[Frozen rc/candidate]
    RC --> P[Complete Unit and production preflight on both ISAs]
    P --> A[Six blessed numerical panels on both ISAs]
    A --> O[Six five-phase OpenCode sessions on AVX512]
    O --> B[Benchmark gates on both ISAs]
    B --> E[Independent RC release eligibility]
    E --> M[Owner-approved RC squash merge to master]
    M --> R[Dated release: same image digests and retained evidence]
    R --> H[Upward-only high-water evidence and ancestry join on develop]
```

## Master PR certification and release

The release path is **develop → rc/* → master**. Master accepts only
same-repository release candidate branches, for example `rc/2026-11-13.1`.
Direct develop-to-master PRs fail the required branch-lineage check. Owner
approval covers all three branch classes; ordinary write access cannot merge
an RC or master PR without the owner's approval.

Upon explicit direction to release, wait for both source-pinned develop images
before cutting the RC. Documentation/CI maintenance may have used `[skip ci]`;
in that case run
`gh workflow run ci.yml --ref develop --repo Llaminar/llaminar` and wait for
publication first. An RC starts at that protected-develop source. Further RC
changes must come through a same-repository develop PR and preserve its exact
source tree. Fix code on develop and prefer a fresh candidate when replacing
a frozen RC. Never add candidate-only code or conflict resolutions to an RC.

`release_candidate.py` admits either that initial develop snapshot or one exact
merged develop-to-RC PR. Its immutable source receipt distinguishes the RC head
from the develop image source, verifies their equal trees and retains ancestry
in protected develop. Develop may advance while the RC is being certified.
`wait_for_develop_image_gate.py --frozen-rc` accepts only successful publication
of the admitted source on the canonical develop CI workflow. Mutable develop
tags and manual diagnostic phase runs cannot satisfy release certification.

A non-draft RC-to-master PR runs these dependent phases in
`.github/workflows/master-pr-certification.yml`:

1. **Source admission** pins the RC lineage and exact develop image source.
2. **Production preflight** runs complete Unit and `ProductionTestPreflight`
   in full-matrix source/ISA-bound test companions on AVX512 and AVX2.
3. **PyTorch numerical panels** run the six blessed configurations' canonical
   MTP-off controls on both images. Real-source admission and every native
   full-stage, capture, precision and prefix/reset obligation remain active.
4. **OpenCode stress** runs exactly six sessions, one five-phase AVX512 session
   per blessed configuration, then independently replays their aggregate proof.
5. **Benchmarks** consume the completed preflight, numerical and OpenCode proof.
   Both ISA lanes finish and report prefill/decode numbers and red/amber/green
   comparisons. Any red phase fails the gate.
6. **RC release eligibility** independently revalidates every phase artifact,
   source/image identity and complete coverage. Missing or skipped prerequisites
   cannot become an eligible release.

The entire blessed scope is **dense Qwen3.8 and QFN**, each on **4×ROCm TP,
2×CUDA TP, and 2×CUDA+4×ROCm+CPU TP-over-PP**. There are no additional blessed
cells. `ModelParityReleaseTopologies.h` owns those three topology requests;
the model definitions select their exact native policies. QFN uses MTP off and
RAM ngram storage; dense Qwen3.8 serves with dynamic MTP. Numerical panels use
the matching serial controls. Broader model/storage/placement matrices retain
numerical diagnostic registration without release eligibility.

The RC workflow launches no standalone HTTP, needle, token-regression or
cross-host suite and requires no HTTP pass receipt. The six OpenCode sessions
exercise the actual HTTP/native serving lifecycle. Model-free production
preflight remains complete; it is not narrowed to these six real-model cells.

All RC workflow jobs run on `llaminar-xeon-host`, including metadata admission
and final aggregation; they never select the AVX2/AVX512 development runners.
All RC jobs share the host queue so metadata checkouts cannot race running
production work. A superseded RC head cancels
that PR's older certification run; other candidates retain separate workflow
identities. Draft PRs allocate no test runners, and marking ready starts checks.
The master ruleset requires each named phase and final eligibility, with strict
up-to-date master semantics and squash-only merge. `apply_master_ruleset.py`
projects those requirements, protects RC updates and extends the existing sole-
owner approval ruleset without changing approver membership or exceptions.
Develop requires its AVX2 hardware preflight and AVX512 host checks and
enforces deletion and force-push guards. The general GitHub Actions app receives no bypass.

`release_accuracy_panels.py` reuses the canonical parity inventory and its
registered CPU/FP32 PyTorch reference implementations. It reads the original
GGUF, including its quantization, and uses the existing cached incremental
reference forward. `release_accuracy_prompts.json` owns the multi-prompt text,
continuation counts and both sides of the 128/512-token boundaries. Each model's
original tokenizer freezes the exact prompt IDs and D+1 teacher history before
native execution. The candidate never supplies replacement greedy tokens.
Reference packs persist locally in a sibling of the staged models under the
existing cache-owner lease;
reference code, Torch version and every GGUF split's stat identity key reuse.
No model payload is hashed for cache identity, and no corpus submodule is
initialized by this panel gate.

The shared `AccuracyPanelHistory` adapter changes only request inputs and the
matching full-stage reference location. Existing model, topology, precision,
capture, stage, movement and prefix/reset gates remain active. The complete
vocabulary's original FP32 observations are scored in FP64 by
`full_vocabulary_metrics.py`. CSVs retain every row identity and phase. Summaries
give every prompt equal weight and separate model, topology, context group,
prefill/decode phase and decode offset; they report mean KL in nats, top-1
agreement and top-5 overlap. Initial absolute acceptance retains each canonical
model's native numerical limits and is explicitly uncalibrated. It does not
claim an approved paired baseline or coverage of unselected topologies.
Missing, duplicated, reordered, trimmed or nonfinite observations fail.
Original full-stage CSVs and reference metadata accompany the compact panel
proof; large reference tensors and raw candidate logits remain local.

OpenCode retains its existing PMA-admitted maximum context, full reasoning and
output budget, cache contracts and absence of generation/session deadlines.
All five phases, native response/call coverage, engine/protocol checks, captured
runtime policies, continuous driver/resource observations and process/cache
retirement must pass. Model-authored app quality is reported independently;
unique tool errors remain strictly below 5%. Cancellation is a failed cell.
The final coding aggregate requires every selected AVX512 cell, with matrix
fail-fast disabled and no missing, duplicate or stale per-cell proof.

After the certified RC squash merge, the trusted `pull_request_target: closed`
event starts `.github/workflows/release.yml`. An explicit manual dispatch on
master may recover a missed merge event; it still requires the same merged RC
and successful PR evidence. The publisher finds the exact merged RC by
`merge_commit_sha`, replays its source admission and all phase evidence, and
requires the resulting master tree to equal the tested image source tree.
It also compares the PR's saved eligibility certificate with its independently
recomputed certificate before changing registry or release state.

The publisher creates a dated GitHub release (`YYYY-MM-DD.N`) and attaches:

- Test-run identity/link, RC source receipt, final eligibility certificate,
  image pair, matrix and complete prerequisite receipts.
- `accuracy-rows-<isa>.csv` and `accuracy-summary-<isa>.csv`, numerical JSON,
  and compact full-stage parity/reference evidence archives for both ISAs.
- Complete benchmark JSON, result numbers and SVG chart,
  and the full `opencode.json` stress proof.

Those attachments persist on the GitHub release page; the PR artifacts retain
90 days of diagnostic evidence before publication. The publisher promotes the
same tested image digests to dated tags, full master-SHA tags, and finally
`master` / `master-avx2`. No image is rebuilt after merge. The first dated
release has bootstrap notes; later notes list commits since the prior release
and link directly to the test, accuracy, stress and benchmark evidence.

Only after release publication does the dedicated release-evidence deploy key
publish upward-only high-water marks, benchmark result/chart and the README
block to develop with `[skip ci]`. Its first parent is the current develop head;
its second parent is the certified master commit. Concurrent develop source and
README changes survive, and higher marks never decrease. The ordinary push is
fast-forward-only: a new concurrent push fails rather than rewriting history.
Never put a skip-CI evidence commit on an open RC head. A maintenance/evidence
commit itself needs exact-source image publication before it can seed another
candidate.

## Public documentation and release archive

Author general documentation as Markdown under `docs/public/`; the root page
is deliberately a small landing page while the user guides grow. Add authored
pages to `mkdocs.public.yml`. Do not put private project notes or generated
results in that directory. `releases/` is reserved for generated pages.

`.github/workflows/docs.yml` builds and deploys the site at
`https://llaminar.github.io/llaminar/` using GitHub Pages' Actions deployment
mode. It runs on a GitHub-hosted CPU runner, without the inference host,
Docker, model files, or a `gh-pages` branch. Public documentation changes on
master trigger it; `workflow_dispatch` also supports rebuilding the site alone.
The release workflow calls it as a dependent reusable workflow after successful
image/release publication. This explicit call matters: a release created by
`GITHUB_TOKEN` does not trigger another release-event workflow.

`scripts/ci/build_public_docs.py` reads every published dated GitHub release,
downloads only the canonical compact assets named by the release publisher,
and validates their image identities, matrix coverage, receipt digests, and
per-ISA report relationships. It presents the recorded certificates; it does
not rerun certification or compare historical results against today's
high-water marks. A missing, incomplete, or mismatched report fails the site
build, leaving the previous deployment available.

Each `releases/YYYY-MM-DD.N/` page includes release notes, test evidence,
numerical accuracy CSVs, OpenCode proof and benchmark SVG/JSON downloads.
Historical releases retain their original E2E certificates; new RC releases
use their actual preflight/numerical/serving evidence. Every rebuild
includes the complete archive, so publishing a new release retains older
pages. `releases/latest/` is a copy of the release selected by GitHub's latest
pointer. Drafts, prereleases, and standalone benchmark runs cannot advance it.
The README embeds `releases/latest/assets/benchmarks.svg` and uses stable
release-page links; it needs no source commit when new results are released.

Build the same site locally with GitHub CLI authenticated for read access:

```bash
python3 -m venv /tmp/llaminar-docs-venv
/tmp/llaminar-docs-venv/bin/pip install -r scripts/ci/requirements-public-docs.txt
/tmp/llaminar-docs-venv/bin/python scripts/ci/build_public_docs.py \
  --output /tmp/llaminar-public-docs --site-url http://127.0.0.1:8000/
python3 -m http.server 8000 --directory /tmp/llaminar-public-docs/site
```

Use a fresh output directory for each build. Generated content and downloads
stay outside the source tree. The site-tool dependencies are pinned separately
from inference dependencies. Documentation proof/archival regressions are in
`test_published_image_suite.py`, already registered in both the canonical Unit
and `ProductionTestPreflight` gates. A site update needs these device-free
checks and a strict MkDocs build, not another multi-hour image certification.

## Manual published-image workflows

Two separate **manual-dispatch-only** workflows consume the branch's existing
GHCR runtime images. They never replace a missing published image with a local
build. They are optional diagnostics, separate from develop publication and
the required RC checks:

- **Published images — HTTP E2E** (`production-e2e.yml`) runs every canonical
  E2E-tagged cell through the full HTTP/long-context needle harness, first on
  AVX512, then on AVX2. It retains the image identities, canonical manifest,
  per-cell evidence and completed pair receipt as an Actions artifact. Ordinary
  failed or timed-out cells do not stop independent cells or the other ISA:
  the report records the complete failure map, then the workflow fails. A
  missing or incomplete report is an infrastructure failure and stops immediately.
- **Published images — Benchmarks** (`production-benchmarks.yml`) requires that
  completed E2E pair before starting either ISA's production benchmark suite.
  It accepts an E2E run ID, or selects the latest successful manual E2E run on
  the same branch. A newer image tag invalidates the old E2E receipt. It commits
  compact JSON, an SVG chart and the owned README block only after every
  benchmark passes.

HTTP profiles use automatic selection with canonical backend/strategy/count
constraints. Every cell retains the resolved physical-participant proof and
streaming/non-streaming tool-call round trips, in addition to all long-context
checks. Auto still owns GPU ordinals, rank placement and PP layer boundaries.
Mathematical/saved-token projections keep their declared placement; the HTTP
constraint projection does not redefine their reviewed control streams.

For `develop`, the images are `ghcr.io/llaminar/llaminar:develop` and
`:develop-avx2`. Both must exist, be full-backend Release images, and name the
same committed Git source tree. The workflow pins their registry digests and
Docker IDs before inference. The chart identifies the **tested image's source
SHA**, which may precede the workflow or result-publication commit.

```bash
gh workflow run production-e2e.yml --ref develop
gh run list --workflow production-e2e.yml --branch develop
gh run watch E2E_RUN_ID --exit-status

gh workflow run production-benchmarks.yml --ref develop -f e2e_run=E2E_RUN_ID
```

New workflows must be registered on the repository's default branch before
GitHub exposes their manual-run UI. Select `develop` when dispatching; the
selected branch owns both the image tags and the published result commit.
The workflows share the develop gate's accelerator concurrency group and use
the same host Docker/BuildKit cache. No build cache is uploaded to GitHub.

The stock ARC runner is not a GitHub-hosted tools image. The benchmark workflow
explicitly installs and verifies GitHub CLI before downloading the authenticated
E2E artifact; local remote-evidence runs also require `gh` on `PATH` and an
appropriate login or `GH_TOKEN`. An explicitly supplied local `--e2e-bundle`
does not require GitHub CLI. These control-plane tools are not dependencies of
the tested inference image.

Runtime images do not contain model-parity executables. Discovery therefore
builds a full-matrix **test companion from the tested image's exact committed
source**, using the existing installed-inventory exporter. One full-backend
AVX2 companion describes the ISA-independent matrix; it performs metadata
discovery only. Its typed HTTP profiles carry both ISA deadlines; the tested
runtime's immutable ISA label selects the applicable budget, not the companion's
compile options. All model inference uses the pulled runtime image IDs. No
model/topology list is copied into workflow YAML or the new driver.

The ARC pod's model/cache mounts remain read-only. Canonical HTTP and benchmark
drivers execute in a small, local `suite-driver` tools container, using the
existing tmpfs owner's UID and the same physical cache/lock. Only that control
container receives writable cache access; the server still runs in a separate
unchanged published runtime. This avoids a duplicate ramdisk or changing cache
ownership merely because the GitHub runner has a different UID. The driver
also supplies GPU memory-telemetry tools missing from the runner pod. Its
distinct image role cannot be mistaken for a tested runtime or a release.

Every HTTP/token-generation server lifecycle also brackets the serving host's
kernel log. New AMDGPU/NVIDIA warnings, Xid errors, IH-ring overflows, GPU
faults/resets and driver workqueue warnings fail the cell even when all HTTP
checks pass. Each `*.driver-diagnostics.json` retains the new records and
offending messages. Older warnings are excluded by a boot-qualified log
cursor; a reboot, cleared/wrapped log, missing permissions or incomplete
observation fails closed. Direct local runs require readable `dmesg --json
--decode` or noninteractive sudo for that read-only command. Published-image
runs grant `SYSLOG` and read-only `/dev/kmsg` access only to the existing
suite-driver tools container; the cache-owning user delegates the read to a
root exec in that same container. The device mount also avoids the legacy
`dmesg` syslog reader's expensive JSON expansion on the tools image.
The read authenticates the shared kernel boot. No inference-image privileges,
kernel settings, driver settings or test precision are changed. Run GPU cells
without unrelated accelerator workloads: a shared kernel warning is unsafe
certification evidence even when its originating process is unclear. Current
cross-host cells use remote CPU workers; a future remote GPU cell must obtain
equivalent driver-health evidence on that physical host as well.

The same orchestration is available locally:

```bash
python3 scripts/ci/run_published_image_suite.py e2e \
  --branch develop --output parity-results/published-e2e

python3 scripts/ci/run_published_image_suite.py benchmarks \
  --branch develop --e2e-bundle parity-results/published-e2e \
  --output parity-results/published-benchmarks
```

Use a new output directory for each attempt; partial evidence is retained, not
silently promoted or overwritten. `--models` and `--model-ramdisk-root` use the
same model staging authority as the full pipeline. There is no reduced-suite,
CLI timeout override or diagnostic bypass in these publishing workflows. Whole-cell
deadlines come from the canonical typed profiles, including explicitly approved
ISA-specific budgets. For a
failing cell, use the existing E2E/benchmark runner's explicit diagnostic
selection, then rerun the complete suite on the corrected published pair.
Unit/preflight are not rerun per model cell. Develop image publication itself
is build-only; full prerequisite evidence comes from source/ISA-bound test
companions, never from the existence of a develop tag.

Local runs do not commit implicitly; `--publish` explicitly enables the same
branch publication as Actions. Publication uses a private index and a normal
fast-forward push, retaining concurrent source changes and leaving the user's
checkout/index untouched. The bookkeeping commit also receives a develop
source-pinned image pair through the ordinary CI gate; skipping CI would leave
the next RC without images for its frozen source SHA. Full logs stay in Actions
artifacts; `benchmarks/production/published/results.json` and `benchmarks.svg`
are the compact checked-in evidence. These workflows do **not** run saved-token
or remote-MPI regression, mint a full production-image certificate, modify
runtime layers/tags, or advance the full-certification high-water file. The
benchmark runner still checks the existing high-water policy for regressions.

The published chart groups cells by model size and normalizes each cell/phase
to its own AVX512 median (100%). AVX2 bars and percentages use that same local
reference, including values above 100% when AVX2 is faster. Exact tok/s labels
remain comparable across cells; normalized bar lengths are not. The renderer
only changes presentation and never alters samples or high-water marks.

## Run locally

The following commands describe the explicit local
`run_production_pipeline.py` workflow. Its broader HTTP and cross-host evidence
does not replace the RC workflow's numerical/OpenCode proof or authorize a
master merge. Use the master PR workflow for release certification.

The node needs Docker/Buildx, Python 3, Git, `lscpu`, `lspci`, the complete
canonical model inventory, and sufficient CPU/CUDA/ROCm hardware. Missing
models or devices fail; they do not silently reduce certification coverage.
The Dockerfile installs the test/reference dependencies. Corpus submodules
are neither initialized nor included in the image. Explicitly materialize the
approved token corpus in `corpora/` (or pass `--corpus-root`); the host driver
loads only the ISA payload approved by the frozen source's catalog. Missing
answers fail rather than being generated during certification.
The devcontainer sets `DOCKER_HOST=unix:///var/run/docker-host.sock` to use
the mounted daemon socket directly. Its socket proxy can truncate Docker's
half-closed exec/attach connection, returning success while the child is still
running. HTTP and remote certification check delayed child output and exact
exit status before admission. A failed check is fatal; fix socket access
instead of retrying inference or trusting the detached client's exit code.
For a container created before this setting was installed, explicitly export
that `DOCKER_HOST` value in the invoking shell.
The full-backend shared core defers NVIDIA Driver API binding until CUDA
preparation. CPU-only cluster ranks and ROCm-selected cells use the same image
without a host NVIDIA driver. HTTP and benchmark launchers inject NVIDIA
drivers/devices only for CUDA request intent. Missing required CUDA driver
symbols fail before capture; toolkit stubs are never used for test discovery
or shipped as a substitute.

`--reference-cache-root` names the parent of authenticated Hugging Face packs.
Locally it defaults to the existing workspace packs; a separately provisioned
full-certification runner uses a
persistent `/opt/llaminar-parity-references` directory. The test image mounts
it at `/reference-cache` and sets `LLAMINAR_PARITY_REFERENCE_CACHE_ROOT`.
Model-owned pack names, generation leases and authentication are unchanged.
Cold caches generate normally; exiting a test container does not erase them.
The test runner runs tests with the invoking UID/GID, keeping newly generated packs
and read-only staged GGUFs usable by later local runs. Bind-mount path spelling
does not invalidate a cache hit when the complete file stat identity agrees.
ROCm supplementary groups come from the Docker daemon's actual device nodes,
not a devcontainer's possibly different group names, GIDs or local chmods.
ROCm group IDs and NVIDIA passthrough paths use one metadata-probe lifecycle:
create an owned container with read-only daemon `/dev`, execute once, wait for
successful completion, copy its result file, then remove the helper. Attached
stdout is not a metadata authority: short-lived Docker attach can lose output
even when the process succeeds. Probe failures are fatal, with no retries or
permission changes; an empty NVIDIA inventory remains distinct from failure.
The ROCm compiler builder also installs the pinned parallel-LTO remark repair.
Its linker stays outside the SDK and serving image. Actual two/eight-partition
compiler controls prove complete final stack records and unchanged device code;
the original compiler body is the negative control. RCCL selects that exact
linker through its dependency-owned configuration, names separate per-ISA
object-record files, and runs the canonical allocation parser before installation.
RCCL is a pinned external dependency: this resource evidence reports every physical
spill without claiming zero-spill, native-runtime or performance qualification.
Project kernel targets retain their independent absolute zero-spill guard.
Missing, malformed or incomplete records still reject; dependency protocol,
correctness and performance remain separate qualification gates.
The compact final allocation proof includes the compiler observations and binds
the selected DSO and build receipt. Installed production preflight revalidates
this proof without compiler tools or accelerator access. Missing partitions,
foreign outputs and stale receipts fail the build. Physical spills in the
external dependency remain reported; project-owned kernels retain their fatal
zero-spill guard. Ordinary host dependency links do not participate in the
collective's native proof.

The builder, test runner and serving image use the same patched RCCL and NCCL
artifacts. In a source checkout, configure against the canonical installations
with their build evidence. For a benchmark or OpenCode run using files
extracted from a published runtime, set
`-DLLAMINAR_PUBLISHED_COLLECTIVE_IMAGE=ghcr.io/llaminar/llaminar@sha256:<manifest>`
alongside the selected library and header locations. The image must be present
in local Docker storage and its source commit accessible in Git. Configuration
checks both the dependency inputs and the extracted bytes. The immutable-image
OpenCode harness records the actual collective mappings for every rank that
used a native communicator.

```bash
bash scripts/ci/setup_production_parity_tmpfs.sh
python3 scripts/ci/run_production_pipeline.py \
  --models /opt/llaminar-models \
  --output parity-results/production-ci
```

Use `--through build`, `--through prerequisites`, `--through generation`, `--through e2e`, or
`--through benchmarks` to exercise a prefix. Continue with the same arguments
and `--resume`. A source change, changed evidence, missing image, or changed
model-file identity invalidates reuse. Partial runs never issue a certificate.
Both the test runner and runtime must match the requested source tree and ISA,
declare their distinct image roles, and include CUDA and ROCm. The test runner
must also carry the sealed receipt that attests its Integration build was not
skipped. These checks reject a
wrong image before expensive gates; they do not replace executing the installed
tests. Resume re-inspects each immutable image and checks its recorded labels
and layer ancestry as well as its ID. Certification uses the requested ISA slot,
never an ISA inferred from the candidate's own label.
The prerequisites phase runs Unit and preflight once per ISA; the generation
phase consumes that test-runner-bound receipt rather than repeating gates for each
model cell. Unit retains CTest's unrestricted parallelism. Preflight separates
its typed, resource-validated inventory into a serial host lane, a CUDA socket
lane, a ROCm socket lane, and a serial exclusive lane. CUDA and ROCm execute
concurrently only when they are single-rank, backend-exclusive cases and the
host exposes disjoint physical-package CPU sets; mixed-backend and multi-rank
cases remain exclusive. Each lane has its own `integration-<lane>.log` and
JUnit XML evidence. ISA runs are sequential on the same node. Both E2E suites
must finish successfully before either benchmark suite
starts. A passing AVX512 report never certifies AVX2 (or vice versa).

Multi-device preflight includes explicit four- and eight-device topology and
aggregate memory-admission cases without opening GPU contexts. These exercise
middle PP stages, uneven TP groups, retained MTP policies, independent RAM cache
budgets and shared archive ownership.
GGUF-to-admission coverage composes the real metadata loader with the topology,
fixed-owner and expert-capacity planners. Four/eight-device cases cover every
loadable source format, disabled/fixed/dynamic MTP and both vendor orders; phase
costs consume each stage's own global-layer authority. Capacity exhaustion must
reject the complete pipeline, while malformed inputs remain distinct errors.
Runtime-owner setup uses those same admissions to construct compact histograms,
residency authorities and prepared endpoints, then seals the pipeline handoff.
The device-free four/eight-participant sweep covers every source format,
Off/Observe/Dynamic maintenance and terminal-only MTP banks. A model-wide
CPU/CUDA/ROCm control also checks that host demand allocations retire on both
normal destruction and failed construction. Foreign stage intervals, capacity
certificates and incomplete quotas must fail before publishing runtime owners.
Prepared-context handoff uses the same model-aware placement resolver as startup
and binds every stage to its original source directory and aggregate certificate.
Four/eight-device regressions prove fresh runtime owners across reuse, retained
capacity across active MTP depths, and rejection of changed source formats,
participants, cache budgets or controller capacity before publication.
Four/eight-device movement-publication regressions exercise actual rank composition
with device-free receipt owners. Independent stages retain their global layer
intervals, participant domains, transaction IDs, demand windows and progress
generations. The parent sums completed work only. Missing stage receipts, one
stage regressing while another advances, and duplicate TP publishers must fail.
The native archive translates compact journal rows to global layers at export;
bounded PerfStats keys include the frozen layer interval even when stages reuse
one device. A separate preflight sends production C++ HTTP/terminal JSON and
counter records through the Python movement observer. These checks certify
publication contracts and do not claim GPU execution or captured maintenance.
Pipeline prefix observations preserve each stage's actual admission interval and
completion epoch. A large sibling epoch must neither invent movement on a stable
request nor hide movement in another stage. Four/eight-participant tests exercise
real nested rank lookups, repeated admissions and stale completion rejection.
The prefix preflight validates the C++ wire metadata with the HTTP consumer,
including missing/foreign scopes, integer precision and stage-local ordering.
Pipeline summaries use schema 2 and publish scoped epochs; scalar epoch fields
are null because independent stage epochs have no model-wide ordering.
Prepared-context retirement uses the admitted migration storage contract.
Mutable physical residency restores through its live fabric; native transfer
directories retain immutable source weights and seal only after participant
retirement. Four/eight-participant, CPU/CUDA/ROCm metadata tests reject missing,
replaced or retired prepared source handles without reading weight bytes.
A failed terminal request reset is fatal and cannot publish a reusable context.
These ownership and reset cases have explicit production-preflight entries.
The native hybrid generation cases require
two CUDA and two ROCm devices for their four-GPU baseline. Their eight-GPU
extensions use four devices of each vendor and report missing hardware as
**skipped** in CTest/JUnit; that status is not evidence of eight-GPU execution.
Both vendor orders cover ordinary, fixed-depth and dynamic-depth MTP at two
admitted row capacities. Fixed execution uses a shallower depth than the retained
family. The cases assert complete verifier setup, main-forward capture reuse and
generation-helper reuse after request reset, alongside exact tokens and KV state.
Each native case retains the 120-second preflight limit and loads no model.
Unused RCCL communicator retirement also runs on two and four ROCm devices,
with an optional eight-device extension. It covers twenty native setup/teardown
cycles and process exit with a pooled owner that never submitted a collective;
the process exit code is part of the regression result.

For a model-free prerequisite transaction only:

```bash
python3 scripts/ci/run_production_prerequisites.py \
  --build-dir build_v2_integration \
  --output parity-results/prerequisite-check
```

Inside a matching installed test runner, add `--installed-build-receipt
/src/installed-tests.json`. The command delegates to the same canonical
Unit/preflight authority and writes its receipt, CTest logs and JUnit files.
The installed receipt replaces incremental build preparation, not either test
gate. There are no model, backend or cell selectors, and an existing output
directory is rejected. This command never stages models or launches a runtime
container. Its receipt alone is not image certification; the outer pipeline
must bind it to the exact test-runner/source/ISA before admitting runtime tests.

Evidence lives in `avx512/` and `avx2/` beneath the output directory, with one
collection receipt at the root. A local piecewise run may specify `--cpu-isa
AVX2` or `--cpu-isa AVX512`, but official publication requires both. The optional
`--image registry/repository:tag` names the AVX512 artifact; AVX2 uses
`registry/repository:tag-avx2`. Release aliases preserve that same convention.

Local edits are captured using a private Git index and source-tree identity;
the working branch/index are not changed. A local certificate explicitly
records whether that tree differs from HEAD. Official publication requires a
clean protected-branch source revision. Output directories must remain outside
tracked source (the default examples use ignored `parity-results/`).

The existing per-cell watchdogs remain owned by the generation/E2E drivers.
Routine generation selects only serial controls and dynamic-depth MTP from the
full canonical inventory; both must match reviewed serial answers exactly,
including token 384, and still prove prefix restore, movement and graph capture.
Fixed-depth MTP and mathematical HF parity are diagnostic-only. Explicit
`--diagnostic-mathematical-parity` adds the full mathematical matrix and its CSV
and economy checks; `--through parity` requires that flag. For token drift or
suspected accuracy errors, run the matching individual HF cell first and use
its checkpoint CSVs to identify the earliest divergence. Never regenerate a
golden stream to hide drift.

When JSON PerfStats includes the movement domains, a clean server shutdown also
writes `<ranked-perf-path>.movement.json`. This metadata-only sidecar retains the
drained owner's canonical movement history and actual per-wave payload counts.
It uses the same MPI-rank path authority as the counter file. The ranked collector
requires a complete matching set once any participant publishes a sidecar.
Native and topology-wide controller movement certification join bounded counter
witnesses to that complete history. Controller receipts also preserve the
physical capacity proof and both policy and physical-cycle counts; follower
receipts cannot replace the sole leader's admitting economics. Generation
additionally proves that the last HTTP journal is its exact
earlier prefix. Later legitimate maintenance cannot replace an earlier missing
wave, and estimated expert sizes cannot stand in for copied bytes. These exports
do not read or checksum model or prefix-cache payloads.

### Devcontainer model staging

Bind sources are resolved in the Docker daemon's namespace. Ordinary workspace
and model bind mounts use Docker's recorded mappings. A private, owned model
tmpfs is published once using a short-lived privileged helper and Linux's
descriptor-based mount API. This creates a second mount of **the same pages**;
it does not recopy GGUFs, change NUMA placement or clear the cache. The helper
requires Python 3.12+ and glibc mount wrappers on the daemon host.

The exported mount lives under `/mnt/llaminar-docker-tmpfs/<container-id>/`
on the host until explicit manual unmount or reboot. Its exact path is printed
at setup. Unmount that exact export when retiring the cache; unmounting only
the devcontainer's original path does not free pages still pinned by its
export. Setup checks the source/export device and inode and refuses a stale
or occupied destination. Remote Docker daemons are not supported by this
node-local device-certification workflow.

## One cell inventory

C++ `ModelParityDefinition::e2e_certifiable` remains the eligibility authority.
Its optional `remote_cpu_overlays` declarations expand into distinct cross-host
E2E cases, each with both default-auto plan/apply and direct default-auto serve.
The source cell still owns the model, precision, MTP, prefix and economics;
remote scenarios declare one continuation GPU plus CPU hosts, not local CPU
socket indices. Fine-tunes must opt in independently. Discover these declarations
without provisioning resources or running inference:

```bash
python3 scripts/ci/model_parity_inventory.py \
  --build-dir build_v2_integration --scope cross-host-e2e
```

Rebuild the canonical matrix executables before discovery. A remote-only export
cannot substitute for the full inventory. These are eligibility declarations,
not completed certificates. The production driver runs full HTTP needle suites,
then remote MPI E2E plus verified resource retirement, and only then benchmarks.
Passing the existing HTTP suite does not prove the new cross-host obligations.
The long-context helper atomically publishes progress before and after each
check, including monotonic elapsed time and the active check. Interrupted
reports preserve completed evidence but remain incomplete; only normal
completion of all eight successful checks passes certificate admission.
The public MPI bootstrap propagates explicitly requested diagnostic settings
to remote ranks. Use rank-qualified PerfStats output paths (`{rank}`) available
on each host; plain output paths remain authority-rank-only. This propagation
does not export provider credentials or launcher-local device/CPU placement.
Production entrypoints and canonical process-owned test children share the CPU-only
`llaminar_mpi_session` process owner. It keeps each run's private temporary and
shared-memory directories until its actual launcher, ranks and local daemon
descendants retire. CTest sends TERM on timeout and grants the native owner's
30-second retirement plus five-second forced-exit drain; the timeout remains a
failed test. Campaign transitions passively require the declared owned roots to
be absent, including after cancellation. They never clean another job's files
or replace a missing retirement witness with a process-group check. The
installed image contains the matching helper and native component beside each executable. External
MPI launchers and remote infrastructure retain their own outer ownership.
Model and image staging uses an atomic SSH/rsync upload to one owned
CPU peer, then distributes it concurrently to other peers over the leased
private network. A short-lived, SSH-owned source serves only that artifact to
the declared peer addresses with a lease capability; it closes before model
admission. No SSH private key is copied to a VM and no public listener rule is
added. Receivers publish only complete files, and every Docker import still
checks the exact image configuration and ordered filesystem layers. Image
imports on independent Docker stores launch concurrently under one shared
deadline. Every SSH import client is joined on success, failure or cancellation;
an unretired client is a hard error, not permission to admit an image. Import
logs survive staging cleanup. Remote daemon retirement remains owned by the
Azure lease rather than being inferred from an SSH exit. Model
staging uses byte counts and preserved source timestamps, not another
whole-GGUF hash gate. Unchanged owned replicas require no transfer. Changed
archives reuse matching blocks over the WAN; private receivers replace only
their explicitly observed cache file, and only after complete transfer. Every
run authenticates the full runtime image on each peer. An exact already-imported
configuration/layer match reuses the daemon's immutable image ID and avoids
export, transfer and import entirely; a transport tag alone is never sufficient.
Archive transfer caches live under the owned user's persistent cache directory,
not `/tmp` (which Ubuntu may clear at boot), and outside the model mount.
Remote declarations emit the public `--auto-hosts all` hard constraint so a
cheaper all-local or partial-host proposal cannot satisfy the fixture. This
does not bypass automatic placement or prove computation by itself: the HTTP
observer still requires completed expert work on every declared remote host.

The builder exports its **full** existing GoogleTest/CTest inventory through
`model_parity_inventory.py --scope all`, with no selectors. The retained
`container-all-cells.json` uses the image's paths; `all-cells.json` carries the
same records at the host's model mount. `manifest.json` is only the exact tagged
projection for E2E and benchmarks, not a second discovered matrix.
`cross-host-manifest.json` preserves the remote-tagged source records from that
same export, including their already-expanded frontend scenarios. Missing
remote eligibility and duplicated scenario IDs fail discovery rather than
silently removing cloud coverage. All four documents belong to the build
receipt. Final certification checks the installed HTTP/benchmark projection and
the remote report against their full-inventory parent. A pipeline-owned remote
manifest always requires `cross-host-e2e.json`; an empty projection produces an
explicit not-applicable report, never an implicit skip.

Model identity pins cover the full inventory, including models used only by
untagged numerical/generation cells. A change to any declared shard invalidates
resume. Numerical evidence must name every exact campaign/cell pair in that
inventory; a positive count or a passing E2E subset is insufficient. The final
certificate binds both full-inventory and tagged-projection metadata identities.
The manifests include complete model-file declarations, including split GGUF shards.
Path translation across the container boundary does not change the typed
execution arguments. Source paths must be canonical shard paths inside the
installed `/src/models` mount; traversal, ambiguous aliases and mount-only
declarations fail before model admission. Translation uses the caller's
resolved absolute mount and does not resolve container paths against the host
filesystem or replace shard identity checks. Benchmarks reuse those arguments verbatim; no model,
topology, precision, placement, movement or MTP matrix lives in Python/YAML.

For read-only native acquisition progress, use
`scripts/ci/audit_generation_acquisition.py --manifest <all-cell-manifest>
--reports <oldest-report> <next-report> ...`. It uses the existing canonical
reader, revalidates original HTTP responses and exact Off-control tokens, and
reports unseen cells and unresolved failed attempts. Supply original reports,
not the convenience symlink index of controls. Duplicate passes are rejected;
a later failed attempt cannot be hidden by an older green result. Different
source revisions remain explicit acquisition provenance when their complete
configurations agree. This audit neither approves a corpus nor certifies the
current build or either shipping image; it performs no inference or downloads.

For a diagnostic benchmark selection after exporting a manifest:

```bash
python3 scripts/ci/run_model_parity_benchmarks.py \
  --manifest parity-results/production-ci/avx512/manifest.json \
  --source-revision "$(git rev-parse HEAD)" \
  --image <candidate-image-id> \
  --diagnostic \
  --report parity-results/benchmark-diagnostic.json --list
```

Remove `--list` to execute that one-off experiment; `--cell` can narrow it.
Without `--diagnostic`, the runner requires `--e2e-report <full-e2e-report.json>`
proving every canonical E2E server cell passed on the exact same immutable image
and manifest. A partial E2E report cannot authorize benchmarks, even a narrowed
benchmark selection. The pipeline supplies its full report automatically and
never interleaves benchmarks with unfinished E2E tests. Diagnostic benchmark
reports cannot certify an image even if they happen to cover every cell.
The certifying pipeline deliberately has no cell/backend skip switches.
Local Release runs use `--diagnostic --diagnostic-binary PATH` instead of
`--image`. They authenticate the build type and actual AVX2/AVX512 ISA through
the same build-cache contract as local HTTP E2E. Diagnostic status remains
separate provenance, so the correct hardware/workload/ISA high-water comparison
still detects regressions; it must not manufacture a new "diagnostic" ISA key.

### Azure resources for cross-host E2E

The cross-host runner is `scripts/ci/run_production_cross_host_e2e.py` and its
cloud resource helper is `scripts/ci/azure_cross_host_resources.py`. The runner
consumes only `cross-host-manifest.json`, stages the immutable runtime image and
complete model shards, provisions one fresh CPU pool per image, and
invokes the existing HTTP/long-context harness through the public frontend.
The frontend consumes the hostfile and owns MPI bootstrap. Controller, remote
MPI daemons and inference children all run inside source-tree-identical
immutable Release images; a controller may use AVX512 while a CPU-only Azure
peer uses its authenticated AVX2 sibling. Before image/model transfer, the
runner reads the peer's host CPU flags and rejects an ISA-incompatible runtime
instead of discovering that mismatch as an MPI `SIGILL`. Native host MPI
processes never launch isolated container ranks. Each pinned Ubuntu peer
receives a secret-free Docker/SSH/TUN bootstrap. The runner waits for it over a
fresh SSH connection before transferring image/model bytes.
No pre-baked mutable VM image or host-side MPI installation is assumed.
The helper does not select models, execute inference or issue certificates;
only a complete public-frontend E2E run can provide that evidence.
Pool size is the maximum canonical remote-host requirement. Each case gets
only its declared subset in a fresh container fleet and hostfile; unused VMs
cannot join discovery or satisfy remote execution evidence. Image/model upload
and cloud startup/retirement are amortized across both frontend routes and
host counts.

The normal pipeline forwards `--azure-subscription`, `--azure-location`,
`--azure-vm-size`, `--azure-pricing`, `--azure-image`, `--azure-ssh-source`,
`--azure-ssh-public-key`, `--ssh-private-key`, `--azure-private-subnet`,
`--azure-tunnel-subnet`, and
`--azure-disposal` to this runner. The subscription is checked through the
already-authenticated `az` process before a lease is prepared. The standalone
runner is useful for an explicitly selected projection, but it still requires
the complete manifest and never accepts a hand-written host count.
`--remote-cpu-image` names the exact Release AVX2 sibling for remote CPU
ranks; omitting it requests the controller image and succeeds only when that
image's ISA is physically supported by every peer. The full dual-ISA pipeline
selects its built AVX2 sibling automatically. This is a typed image-selection
contract, not an execution fallback.
`--azure-pricing spot` is the default: each VM is deployed with Azure Spot
priority, deallocate-on-eviction, and the current-price cap. A Spot capacity
shortage or eviction fails the selected E2E run and retires its owned lease;
the runner never silently substitutes an on-demand VM. `on-demand` remains an
explicit operator choice for a separately requested diagnostic run.
`--planning-only` is also an explicit non-certifying diagnostic: it selects
only canonical plan/apply routes. The discovery root reads the real GGUF and
publishes its typed planning metadata through MPI; follower ranks must not
open or receive model payloads. Therefore this mode transfers the immutable
runtime image but no GGUF bytes to remote peers. A complete E2E run always
stages every declared model shard before serving and remains the only remote
inference certificate.
Its repeatable `--first-case <canonical-scenario-id>` option prioritizes failing
or unseen scenarios without removing any required cases. Remaining scenarios
keep their canonical order; unknown and repeated IDs fail before provisioning.
The report records this scheduling order, and progress includes each case's
start, outcome and elapsed time. Peer evidence downloads run concurrently with
SSH compression; all original JSON records and collision checks are preserved.
Plan/apply first runs the public `plan` command and distributes its completed
document, then starts `serve --config`. Only serving spends the cell's
server-readiness window; planning and the complete HTTP phase share one
immutable profile-owned frontend budget (fifteen minutes by default), selected
by the controller runtime ISA. Planning failure or cancellation never
starts the server, and changing phases cannot reset that budget. Direct
auto-serve keeps its ordinary in-process planning inside server readiness.

The existing HTTP harness accepts `--cross-host-configuration` and
`--cross-host-case` for an exact emitted scenario. They add post-shutdown checks;
they neither launch Azure resources nor replace the usual HTTP, graph, MTP,
prefix or movement checks. The runner requires canonical server arguments and
PerfStats, and rejects an absent or incomplete frontend selection before server
startup. Its compact `*.cross-host.json` report is diagnostic evidence; the
outer runner additionally requires the long-context report, exact image/revision
binding and verified Azure retirement before the phase can pass.

Server membership records project physical node/local-rank identity from the
execution context's canonical cluster inventory. Hostnames remain diagnostic
labels: two different labels on one MPI physical group do not prove two hosts.
The remote observer requires positive **completed CPU expert work in both
prefill and decode/verifier phases on every remote rank**, and pairs the actual
MPI source/target counters, bytes and ordered transaction digests. A rank that
only joined MPI or executed only empty routes cannot pass. An authenticated
empty numerical outcome has its own paired sequence and counts as no physical
MPI return traffic. Every dispatch must reconcile with a real return or an
explicit empty outcome, and graph-completion receipts must independently match
between continuation and follower before retirement is certified. Main prefill
and serial decode use depth marker `-1`; grouped-verifier depths are nonnegative.
Missing outcomes/receipts and node-local shared activation traffic across hosts
fail. No inference decision or placement state
is reconstructed from PerfStats. Exact image/ISA, resolved frontend policy and
cloud-retirement binding remain obligations of the outer remote runner.

Use the existing Azure CLI login locally. CI should establish an
[Azure federated login](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect)
before invoking the same driver. Do not put tokens, private SSH keys or the
Azure CLI credential directory in Docker images or result artifacts. Keep
cloud credentials unavailable to untrusted pull-request code; provision only
from an explicitly trusted certification environment. The enabled develop
image gate has no Azure credentials and never invokes this remote phase.

Every campaign owns a fresh, uniquely named resource group and a durable
`lease.json`. Infrastructure inputs select the subscription, region, pinned OS
image, VM size, disk size, private subnet and one allowed public SSH source.
They must not become a second model/topology matrix. VM size is not CPU ISA
attestation: each shipping image must execute on compatible, observed remote
hardware. MPI traffic must use private connectivity or authenticated tunnels,
never publicly exposed MPI ports. Before preparing a lease, the runner checks
TUN permissions and rejects conflicting local routes. It owns an authenticated
SSH tunnel to the first CPU peer and a specific route to the new private VNet.
That peer forwards to the other CPU peers; an Azure return route points the
tunnel subnet back through its forwarding-enabled NIC. No pre-existing VPN or
controller-wide forwarding change is required. Containers on the controller
share its actual network namespace, including when CI runs in a devcontainer.
Narrow guest forwarding rules admit only the owned tunnel/VNet edges through
Docker's default forwarding policy. Readiness probes every private CPU peer,
not only the tunnel gateway.

Before launching containers, the runner resolves each admitted MPI address to
exactly one active interface in that host's network namespace. Per-host MCA
files select that interface by name for control and payload traffic. Missing or
ambiguous addresses are fatal. Do not replace this with a global subnet union
or `/32` filter: the installed OpenMPI 4.1 mask calculation can turn `/32` into
a zero mask and accidentally advertise loopback/unreachable interfaces.

Each frontend invocation owns its containers until MPI shutdown and collection
of every remote rank's PerfStats. Plans, HTTP logs, transport evidence and
cleanup receipts persist beside the report; only staged weights and image
archives are temporary. The SSH key is copied only into the ephemeral
controller container, outside all output mounts; cloud credentials never enter
any test container.

Docker's classic and containerd stores may assign different local image IDs to
the same runnable content. The transfer uses an owned named archive, verifies
the entire runtime configuration and ordered filesystem-layer digests against
the controller image, and records each peer's immutable image ID in
`runtime-import.json`. Containers use those verified IDs, never a mutable
transport tag. Differing runtime bytes/configuration fail admission.

The lease seals its disposal policy before creating resources. Disposable
campaign groups are deleted only after their exact subscription, group ID and
ownership tags are checked. A retained debugging lease deallocates its own
VMs and preserves disks. Existing development VMs cannot be adopted by this
helper. The standalone runner accepts `--reuse-azure-lease <original-receipt>`
for explicit local iteration on that same retired retain-disks pool. All
capacity, network, SSH-key and disposal arguments must match its original
deployment. It verifies exact live VM ownership and deallocation, renews every
shutdown schedule, submits starts together, and retires the pool again on
success or failure. The original receipt remains the sole mutable owner; an
exclusive local lock prevents concurrent reuse or cleanup. Do not copy a
receipt to another controller to run concurrent campaigns. The guest tunnel
endpoint belongs to each network lease, not first-boot initialization, so VM
restarts cannot strand readiness. Reports preserve a retirement snapshot and
reference the original receipt; cached infrastructure never reuses test results.
Provider-side daily shutdown is a crash backstop, not a precise TTL;
cleanup still must run on normal exit and CI cancellation. Retire MPI workers
and tunnels before the enclosing cloud-resource scope exits.

After an interrupted run, use its exact recorded receipt:

```bash
python3 scripts/ci/azure_cross_host_resources.py \
  --cleanup-receipt parity-results/<campaign>/lease.json
```

Cleanup cannot override the recorded target or disposal policy. It verifies
Azure deletion or actual `PowerState/deallocated`, not merely guest shutdown
or acceptance of an asynchronous stop request. Failure leaves a recoverable
non-retired receipt and must prevent certification. Never bulk-delete resources
by a loose prefix or apply campaign cleanup to an unrelated resource group.

## Repair feedback before another full run

Preserve the first failing exact cell and its fresh CSVs. Reproduce it through
the canonical registered model-parity invocation and add a focused regression
for the failing invariant. Verify that cell before restarting the full Docker
pipeline. If the failure occurs only after another cell, verify the shortest
ordered predecessor/failure sequence in one process as well; a standalone pass
does not prove retained-runner reset, arena reuse, or teardown correctness.
Include the corresponding backend case when the changed mechanism is shared.

Keep these reduced runs explicitly diagnostic. They use the registered
arguments, environment, model paths and artifact validator, but cannot supply
a full-image certificate. Run the relevant focused preflight tests while
iterating; rerun the complete Unit/preflight gates for the finished code slice,
not before every unchanged cell. Only then launch a new source-frozen pipeline
for both ISAs. Do not treat a fixed-source diagnostic pass as reusable evidence
for an older image, or resume an old image's certification after source changes.

## Reviewed generation corpus boundary

`scripts/ci/generation_corpus.py` provides read-only admission for explicitly
reviewed serial-token baselines. `ApprovedGenerationCorpus.load_reviewed`
selects the requested shipping ISA from `scripts/ci/approved_generation_corpora.json`
in the admitted source snapshot. Each catalog entry contains only a
corpus-relative `path` and reviewed `document_digest`, under
`{"schema": 1, "corpora": {"AVX512": {...}, "AVX2": {...}}}`; it does not
define another test matrix. The corpus root may be mounted elsewhere, but a
candidate-side catalog or digest cannot select its own expected answers.
The typed `ApprovedCorpusPin` binds the corpus document and expected CPU ISA.
Missing approvals, payloads and unmaterialized LFS pointers fail, as do paths
escaping their admitted roots. Only the requested ISA's payload needs to be
materialized. The reader neither downloads corpora nor creates, approves or
repairs expected answers. The real catalog is installed only after explicit
acquisition review, not automatically during a candidate run.

`scripts/ci/export_generation_controls.py --manifest ALL_CELLS --cpu-isa ISA
--reports REPORT... --output NEW_PAYLOAD` archives previously acquired controls
after revalidating their full original acquisition. It preserves exact prompts,
seeds, mappings and tokens in an explicitly unapproved document, without running
inference or changing the catalog. Publish payloads through `Llaminar/corpora`
and its source gitlink; do not commit local result directories. Review the
original configuration and independent numerical/ISA provenance before approving
a baseline. Missing approval is a hard error, never an invitation to acquire
new answers during CI.

Compatibility covers the full canonical inventory, every declared model shard,
runtime arguments and request bytes. Mount paths and the tested source revision
are not compatibility keys: changing a source implementation must still compare
against its existing regression baseline. Shard filename/length descriptors
consume the pipeline's existing stat pins without rereading model payloads.
Those descriptors are not a content hash; the reviewed independent HF proof
establishes numerical weight equivalence during baseline acquisition.

Only canonical MTP-off controls supply expected token streams. Each speculative
cell selects its declared serial control; it cannot carry a depth-specific
expected answer. `expected(record)` authenticates the complete current
configuration retained at admission, not just a cell ID. Mount translation is
an inventory-admission operation, never an implicit per-request alias.
Admission checks complete ordered requests, continuous token
horizons, repeated-request identity and exact prompt prefixes. Stored token
traces are immutable and contain no substitute for the candidate's own graph,
MTP, prefix, movement or shutdown proof. Acquisition-time numerical, serial and
MTP evidence references remain part of the explicitly reviewed document.
The routine generation phase uses this reader; its report binds the complete
Off/dynamic selection, source inventory, corpus pin, prerequisite receipt and
immutable Release image. Final certification reauthenticates those bindings.
Neither control acquisition nor a one-off comparison can certify an image.

## Benchmark workload and ratchet

Benchmarks select the same model/topology candidates as HTTP E2E, but **do not
inherit its stress policy**. The typed matrix exports a separate `benchmark`
projection with `policy: production_defaults`. It preserves context, activation
and KV precision, automatic topology constraints, and the selected MTP/movement
mode. The production runtime chooses depth initialization/adaptation, movement
economics, transfer slots, graph capacity, prefill buckets and cache defaults.
In particular, correctness-test settings that start at depth 15 or force frequent
expert movement belong only in the correctness projection. No runner strips
flags from HTTP arguments or recreates a topology; stale exports missing the
benchmark projection must be rebuilt.

`benchmarks/production/workload.json` owns the shared workload: fixed prompt
bytes, output length, sampling seed/policy, one warmup and three measured
requests. The prompt is 512 repetitions of ` test`; the actual tokenizer's
prompt count is authenticated and retained, not assumed from the text length.
All iterations must complete. The score is the median of each phase, with
decode measured after the prefill-produced first output. There is no
best-of-retry selection. No profiler/PerfStats switches are passed into the
timing container; the separate E2E gate proves production-path behavior.

The high-water key includes hardware topology, CPU ISA, model filenames/sizes,
the full canonical cell policy, authenticated prompt token count and workload.
It excludes source/image revision so future implementations compare against
the same workload. Scores may only increase. A result below the configured
tolerance fails and cannot update any marks. New keys are explicitly recorded
as `new_baseline`, not claimed as improvements. Old unrelated workloads are
preserved in `legacy_high_water.json`; they are never relabeled as comparable
measurements. Tolerance/workload changes are ordinary reviewed source changes.
Changing from legacy E2E-stress timing to production-default timing therefore
creates a distinct series. Preserve published stress measurements as historical
evidence; do not label a policy change as a measured implementation improvement
or silently copy those marks onto the new identities. A regression claim across
that boundary requires remeasuring the old implementation with the same new
production-default intent.
An explicit image `--diagnostic` can retime an older immutable Release image
against the current manifest; its report records the manifest's `source_revision`
and the image's separate `runtime_source_revision`. That cross-revision run is
non-certifying. The standalone HTTP-based route requires matching source and
full same-image E2E evidence. RC benchmark admission instead authenticates its
preflight, numerical-panel and OpenCode predecessors for the exact image pair.

## Evidence, commits and image identity

Each standalone qualification phase writes logs and JSON into the output
directory. Its optional certificate layer contains:

```text
/usr/local/share/llaminar/certificates/
  production.json
  e2e.json
  benchmarks.json
```

The certificate layer adds evidence only, using an unstarted container from
the candidate ID. The driver checks Docker's actual filesystem delta against
the three certificate files and parent directories before committing that
layer. It also checks candidate-layer ancestry and reads back the installed
certificate. The certificate names the **tested candidate image ID**; the
pipeline receipt additionally names the final certificate-bearing image ID.
This avoids a circular claim that an image embeds its own digest.

This local certificate format is separate from release evidence. The active
release workflow promotes the already tested image digests without adding a
layer or rebuilding; it retains test receipts, accuracy CSVs and benchmark/
OpenCode proof as GitHub release assets. Its dependent high-water job owns the
certified ancestry/evidence commit on develop. The standalone driver's retained
`--publish` capability is not the repository release procedure and is not
authorized by an ordinary local qualification request.

The source pre-commit hook runs the complete Unit suite. The feature PR and
release workflows run production preflight. See [the hook guide](../.githooks/README.md).
