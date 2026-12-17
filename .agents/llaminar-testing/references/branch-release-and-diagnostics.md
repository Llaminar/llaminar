# Branch, Release, CTest & Diagnostic Reference

This reference captures the trunk-based `master` branch/PR/release workflow rules, `ctest` quick commands, test naming conventions, and runtime diagnostic boundaries formerly housed in `AGENTS.md`.

## Branch and Release Workflow

- Llaminar uses **trunk-based development on `master`**. Start ordinary development from current `master` on `feat/short-feature-description` (use a separate worktree if preserving unrelated edits). Use Conventional Commits: `<type>(<optional-scope>): <description>`.
- Protected `master` workflow definitions and live repository rulesets are authoritative; an older feature branch's workflow files do not define current release policy.
- Push feature branches and open a PR into `master`. Draft PRs skip PR jobs; marking ready starts required checks (`PR / Unit + hardware preflight (AVX2)`, `PR / Unit + host (AVX512)`, and `ARM64 build and Unit + host`). x86 PR builds fan out compilation (`Integration+Release` shards) and `AVX2` `Unit + host` execution across GitHub-hosted `ubuntu-24.04` runners, while `llaminar-develop-avx2` pulls the staged images (zero local compile) for parallel `CUDA || ROCm` GPU preflight and native `AVX512` `Unit + host` execution. Non-draft same-repo PRs enable native squash auto-merge (only `dbsanfte` may auto-merge into `master` without owner review).
- Every push to `master` triggers `.github/workflows/ci.yml`, which builds and publishes `AVX512`, `AVX2`, and `ARM64` CUDA+CPU runtime images (`master`, `master-avx2`, `master-arm64`, `master-<sha>`, `master-<sha>-avx2`, `sha-<sha>`, `sha-<sha>-avx2`, `sha-<sha>-arm64`). OCI labels and the `sha-<sha>` aliases come from `docker/metadata-action`; staging jobs never write public aliases. This does not certify a release.
- **RC-Tag Release Certification & Auto-Promotion**: Upon explicit user direction, tag a protected `master` commit with an RC tag (`YYYY-MM-DD.N-rc.M` or `vX.Y.Z-rc.M`) and push the tag. Pushing an RC tag automatically triggers `.github/workflows/release-certification.yml` (`release.yml` excludes `*-rc.*`):
  1. `source` verifies protected `master` ancestry and waits for exact `ci.yml` publication of all three GHCR runtime images (`AVX512`, `AVX2`, `ARM64`).
  2. `certify` runs `scripts/ci/run_rc_qfn_certification.py certify` on `llaminar-xeon` against the exact immutable GHCR `AVX512` runtime image in **parallel** across `4xMI50` (NUMA 1, ROCm TP=4, `UD-Q4_K_XL`) and `2xRTX 3090` (NUMA 0, CUDA TP=2, `UD-IQ1_M`, `--kv-cache-precision q8_1`), running full-vocabulary PyTorch/HF KLD panels (with reset-replay proof), production benchmarks, and 5-phase OpenCode stress on both lanes.
  3. `promote` runs `scripts/ci/promote_rc_release.py` to revalidate `rc-certificate.json` and all lane evidence, tag all three vetted GHCR images (`<tag>`, `<tag>-avx2`, `<tag>-arm64`) without rebuilding, publish the full GitHub release + final tag (`<tag>`), and untag `refs/tags/<rc_tag>` only after the full release and image tags are live.
  4. `documentation` runs `docs.yml` (`build_public_docs.py`) to publish the updated release archive.
  5. `readme` runs `scripts/ci/publish_release_readme.py` via the dedicated `llaminar-release-evidence` deploy key to fast-forward `master` (`[skip ci]`) so `README.md` automatically advertises the latest release tag, all three Docker image tags (`<tag>`, `<tag>-avx2`, `<tag>-arm64`), and certified QFN metrics.
- **Docs/CI-only shortcut**: Documentation and CI/CD workflow changes may be committed and pushed directly to `master` with `[skip ci]` and `git commit --no-verify` (restore any temporary ruleset maintenance exception immediately). All other protected-branch pushes, force pushes, or skipped gates require explicit user authorization. See `docs/production-ci.md` for workflow ownership.

## CTest Quick Commands & Naming Conventions

Tests are registered in `tests/v2/CMakeLists.txt`. Discover exact names with `ctest -N` before selecting a regex.

```bash
# List registered tests
ctest --test-dir build_v2_integration -N

# Complete Unit gate (build CMake-owned inventory, then run all V2_Unit_*)
cmake --build build_v2_integration --parallel --target v2_unit_gate
ctest --test-dir build_v2_integration -R '^V2_Unit_' --output-on-failure --parallel

# Complete configured suite / integration parity family / single test
ctest --test-dir build_v2_integration --output-on-failure --parallel
ctest --test-dir build_v2_integration -R '^V2_Integration_Parity_' --output-on-failure --parallel
ctest --test-dir build_v2_integration -R '^V2_Integration_StageDumpIntegrity$' --output-on-failure
```

- Pre-commit hook: `git config --local core.hooksPath .githooks` (builds `v2_unit_gate` and runs `V2_Unit_*`; see `.githooks/README.md`).
- Naming conventions:
  - `V2_Unit_*`: fast and device-free.
  - `V2_Integration_*`: may require models, MPI, CUDA, or ROCm.
  - `V2_Perf_*` / standalone perf binaries: prove economy, not only correctness.
  - Source-policy tests: architecture gates; never weaken allowlists to silence violations.
- Shared fixtures: `tests/v2/utils/TestTensorFactory.h`. Every discovered defect needs a focused regression registered in `ProductionTestPreflight` and folded into broader sweeps.

## Runtime Diagnostics, Stage Dumps & Debuggers

- Runtime diagnostics live in `src/v2/utils/DebugEnv.h`; production code reads `debugEnv()` rather than scattering `getenv()` calls. Update typed config, parser, tests, and help together when adding/renaming settings.
- Stage dumps are diagnostic-only (may copy device data or synchronize): `src/v2/execution/debug/StageDumper.h`, `AsyncStageDumper.h`, guarded by `tests/v2/integration/execution/debug/Test__StageDumpIntegrity.cpp`.
- For model parity failures, run the golden **PyTorch/HF frozen-history KLD panel** (`scripts/ci/release_accuracy_panels.py`, `.agents/llaminar-testing/references/accuracy-panels.md`) and replay the divergent history through per-stage CSVs (`tests/v2/integration/parity/README.md`) to locate the first divergent stage; never rebaseline a failing stream.
- Optional HTTP needle / long-context diagnostics derive from `ModelParityDefinition::e2e_certifiable` (`v2_model_parity_matrices`, `scripts/ci/run_model_parity_e2e.py --list`).
- Attaching a debugger directly to `llaminar2`: pass `--no-mpi-bootstrap` and record any manual affinity needed (direct launch does not reproduce normal MPI/NUMA bootstrap).
