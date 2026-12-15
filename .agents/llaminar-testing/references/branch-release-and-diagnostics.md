# Branch, Release, CTest & Diagnostic Reference

This reference captures the trunk-based `master` branch/PR/release workflow rules, `ctest` quick commands, test naming conventions, and runtime diagnostic boundaries formerly housed in `AGENTS.md`.

## Branch and Release Workflow

- Llaminar uses **trunk-based development on `master`**. Start ordinary development from current `master` on `feat/short-feature-description` (use a separate worktree if preserving unrelated edits). Use Conventional Commits: `<type>(<optional-scope>): <description>`.
- Protected `master` workflow definitions and live repository rulesets are authoritative; an older feature branch's workflow files do not define current release policy.
- Push feature branches and open a PR into `master`. Draft PRs skip PR jobs; marking ready starts required checks (`AVX2`, `AVX512`, and native `ARM64`). Non-draft same-repo PRs enable native squash auto-merge (only `dbsanfte` may auto-merge into `master` without owner review).
- Every push to `master` triggers `.github/workflows/ci.yml`, which builds and publishes `AVX512`, `AVX2`, and `ARM64` CUDA+CPU runtime images (`master`, `master-avx2`, `master-arm64`, `master-<sha>`, `master-<sha>-avx2`, `sha-<sha>-arm64`). This does not certify a release.
- **Release Certification**: Upon explicit user direction, run `.github/workflows/release-certification.yml` on a `master` revision whose AVX512 and AVX2 images have both published (if CI skipped publication, run `gh workflow run ci.yml --ref master --repo Llaminar/llaminar` first). Certification runs on `llaminar-xeon-host` over the pinned `master` source + published image pair: complete Unit + production preflight (`AVX512` + `AVX2`) -> frozen-history PyTorch KLD panels on blessed serial controls -> six five-phase OpenCode sessions (`AVX512`) -> benchmark gates (`AVX512` + `AVX2`) -> independent release-eligibility check. Blessed scope: dense Qwen3.8 and QFN on `4xROCm TP`, `2xCUDA TP`, and `2xCUDA+4xROCm+CPU TP-over-PP`.
- **Vetted Release Tags**: After `release-certification.yml` produces an eligible release certificate for a `master` commit, tag that certified commit (`v*` or `YYYY-MM-DD.N`) and push the tag (or dispatch `.github/workflows/release.yml` on `master`). `release.yml` revalidates the certificate and image pair, promotes the exact tested image digests to the release tags (`<tag>`, `<tag>-avx2`, `master-<sha>`, `master-<sha>-avx2`, `master`, `master-avx2`) without rebuilding, publishes the GitHub release with retained receipts/CSVs/evidence, rebuilds the public docs archive, and fast-forwards upward-only high-water marks directly on `master`.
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
