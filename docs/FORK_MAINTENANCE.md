# Fork Maintenance, Upstream Integration & CI Strategy

This document defines the recurring maintenance workflow, release versioning, hardened qualification procedure, CI strategy, and upstream PR policy for **`kaichri/project-maya`**.

> **Testing and qualification** follow the binding, adaptive **[docs/TEST_STRATEGY.md](TEST_STRATEGY.md)**
> (Fail Fast — Test the Change First — Expand Incrementally): impact analysis first, one
> reference quantization (Maya-M) until the early gates pass, Phase 5 plus the mandatory
> checks below only for a release. This document keeps the branch/tag/release/CI policy; the
> test *procedure* lives in `TEST_STRATEGY.md`.

---

## 1. Repository, Remotes & Branch Structure

### Remotes
- `origin`: `https://github.com/kaichri/project-maya.git` (maintained fork)
- `upstream`: `https://github.com/mw00/project-maya.git` (official Project Maya repository)

### Branches
| Branch | Role | Policy |
|---|---|---|
| `main` | Unmodified official upstream base | Fast-forward only from `upstream/main` or official upstream release tags (currently `v1.2.11`, `fd5ebf62`). Never commit fork-only patches here. |
| `glm-optimized` | Primary fork branch & default branch on GitHub | **The only permanently maintained custom branch.** Carries every fork optimization and fix, merged with the latest official upstream release (`v1.2.11`). |
| `feat/*`, `int/*` | Temporary work branches (feature, integration) | Short-lived. Created for one change or one upstream merge, used for build/qualification, then removed after the change has landed on `glm-optimized`. Not kept as long-term branches. |
| `develop` | Local experimental development branch | Maintained locally for exploratory work before promotion (not published to GitHub unless needed). |
| `pr/*` | Archived or optional future upstream contributions | `pr/glm-bounded-layer-graphs` (`49025e15`, PR1) is preserved unchanged. |

**Milestone security = immutable reference tags, not branches.** Every qualified release candidate
(RC1, RC2, RC3, …) is pinned by an immutable annotated `ref/` tag on its exact commit
(e.g. `ref/rc2-qualified-20261210` on `b12d0a99`, `ref/rc3-qualified-20261211` on `54cf4b7b`).
The `ref/` tag — not a lingering `feat/*`/`int/*` branch — is the durable record of what was
qualified and how to roll back. A temporary branch may be deleted once its commits are on
`glm-optimized` and the corresponding `ref/` tag exists.

### Versioning & Tagging Scheme
Fork releases encode the exact official upstream base version:

```text
v<upstream-version>-glm-opt.<fork-revision>
```

Example: **`v1.2.11-glm-opt.1`** (first fork release built on official Project Maya `v1.2.11`).

- Existing qualified reference tags (e.g. `ref/rc2-qualified-20261210` on `b12d0a99`) remain immutable.
- A small fix that was qualified on an earlier base (e.g. RC3 on the RC2/v1.2.9 base) is carried to
  `glm-optimized` as a forward cherry-pick after verifying it applies cleanly to the current tree;
  the fix keeps its own `ref/` tag on its original commit. No history rewrite, no force-push.
- Never publish model weights or large binary model files in git history or GitHub releases.

---

## 2. Reusable Upstream Release Integration Workflow

Do **not** re-port the optimization stack from scratch on each upstream release, and do **not** run full rebuilds or full 150-task quality suites when the upstream diff does not touch GLM paths and comparable results already exist. The phase order and gates come from [TEST_STRATEGY.md](TEST_STRATEGY.md); the checks in step 7 below are its Phase 5 / mandatory layer.

1. **Fetch the new official release:**
   ```sh
   git fetch upstream --tags
   ```
2. **Analyze changes since the previous upstream base:**
   ```sh
   git log --oneline v1.2.9..v<new>
   git diff --stat v1.2.9..v<new> -- CMakeLists.txt include/maya/core/ include/maya/kernels/ src/core/glm_* src/kernels/cuda/glm_* src/kernels/cuda/exl3* tests/glm_*
   ```
   Classify the upstream delta:
   - **GLM-empty diff:** Upstream did not modify GLM engine/kernel files.
   - **GLM-touching diff:** Upstream modified GLM paths or shared graph/server code.
3. **Merge the new release into an isolated integration branch from `glm-optimized`:**
   ```sh
   git checkout -b int/v<new>-merge glm-optimized
   git merge --no-ff v<new>
   ```
4. **Verify completeness of GLM optimizations and adaptive policy:**
   Confirm all 16 fork-modified files retain Full RAM Mirror, Soft-Spare/Dual-EMA, Fork-Overlap/Split-Fetch, APF, Segment/DSA Graphs, `BoundedGraphCache` (`single=8 / seg=4`), and `glm_adaptive_policy.hpp`.
5. **Resolve semantic conflicts (if any):**
   Check not only textual git conflicts but also subtle behavioral interactions (e.g., new env flags, graph key fields, VRAM reserve accounting, or `serve/` protocol changes).
6. **Create an optimized Release build (in a fresh build directory):**
   Record the exact CMake configure/build flags and the resulting `maya.exe` SHA-256 hash. If `cicc` crashes during CUDA compilation, perform a clean rebuild rather than trusting an incremental resume.
7. **Run targeted qualification tests proportional to the actual change scope:**
   - **Always:** CPU unit tests (`glm_adaptive_policy_test`, `glm_memory_test`, `glm_no_reuse_test`, `glm_numa_diag_test`, `glm_verify_commit_test`), CUDA graph/regression tests (`glm_layer_graph_test`, `glm_stabilize_test`), `tools/check_hip_compat.py`, and **mandatory Intel source-pass & portability checks** (`python -m unittest tools.test_intel_src_pass tools.test_port_portability` — auditing all `LINE_PATCH` and `KEEP_AMD` entries in `tools/intel_src_pass.py` after every merge).
   - **If GLM diff is empty:** Compact 8K/512 decode comparison + sanity check using the hardened test harness.
   - **If GLM diff is non-empty:** Full qualification across all four supported GLM quantizations (Maya-M, Maya-L, EXL3 3.05, EXL3 4.05), including double-run reproducibility and Compute Sanitizer (`memcheck`/`racecheck`) if graph/kernel code changed.
8. **Promote & tag the new fork version:**
   Fast-forward or merge `int/v<new>-merge` into `glm-optimized`, update `main` to `v<new>`, draft `docs/releases/v<new>-glm-opt.1.md`, run the release security audit, and tag `v<new>-glm-opt.1`.

---

## 3. Hardened Qualification Infrastructure (Mandatory)

All performance and quality qualification runs must use the hardened test procedure — never ad-hoc TCP checks or reused server instances:

1. **Fresh server process** per run (never reuse a warm server across comparison runs).
2. **Explicit `--engine maya`** (prevents silent fallback to the mock server engine).
3. **`/health` readiness gate** before sending any request.
4. **Binary SHA-256 hash and PID** logged and verified against the intended build artifact.
5. **Model verification** confirming the exact loaded quantization pack and context length.
6. **Real GPU probe inference** verifying active CUDA execution and VRAM allocation before starting a benchmark or quality suite.
7. **Post-run mock scan** verifying zero mock/stub responses in all collected outputs.
8. **Controlled sampling and reasoning settings** held identical across baseline and candidate runs.
9. **Reproducible comparison runs:** Run each quantization twice; treat a quality score as a binary property only when both runs match per task. If a discrepancy appears, investigate session/cache/parameter comparability first before assuming an engine regression.

---

## 4. CI Strategy

### Upstream CI vs. Fork-Specific Validation
Official upstream workflows in `.github/workflows/` are preserved **unmodified** so no tests are ever disabled or masked, and future upstream merges stay conflict-free:

| Workflow | Scope | Runner Cost / Notes |
|---|---|---|
| `tests.yml` (upstream, unchanged) | Full upstream Python/server/tools suite + CPU C++ tests + `qwen4moe` CPU build (`25m` with `ccache`) + path-gated `qwen4moe-emu` | Free `ubuntu-latest`. Note: upstream `v1.2.10` mitigated the earlier 60-minute `qwen4moe` CI bottleneck by splitting and gating `qwen4moe-emu`; Qwen4 jobs remain unrelated to GLM. |
| `macos.yml` (upstream, unchanged) | Experimental Metal engine build/tests | Free `macos-latest` (public repos). Unrelated to CUDA GLM optimizations. |
| `qwen4moe-gpu-build.yml` & `qwen4moe-windows-build.yml` (upstream, unchanged) | Multi-backend Qwen4MoE compile checks | Gated by PR labels / commit markers / manual dispatch; **0 runner minutes** on normal pushes. |
| **`glm-fork-ci.yml` (fork-specific)** | Fast, targeted GLM fork regression gate on `glm-optimized` & `develop` | Free `ubuntu-latest` (~2–3 minutes). |

### What `glm-fork-ci.yml` Validates (Free Runners Only)
- Compiles and executes **`tests/glm_adaptive_policy_test.cpp`** (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror`) — 7-group adaptive policy and resource budget matrix.
- Compiles and executes upstream GLM CPU unit tests (`glm_memory_test`, `glm_no_reuse_test`, `glm_numa_diag_test`, `glm_verify_commit_test`).
- Runs `tools/check_hip_compat.py` (ensures CUDA-to-HIP symbol mapping hygiene).
- Runs targeted Python unit tests permanently enabled in fork CI: `tools.test_tokenizer_glm`, `tools.test_intel_src_pass` (verifying all `LINE_PATCH` / `KEEP_AMD` tables on the tree), and `tools.test_port_portability`.

### What Remains Local GPU Qualification
GitHub's free runners do not have NVIDIA GPUs. Therefore, the following validations run locally on the test workstation before tagging a fork release (no paid runners or cloud GPUs):
- CUDA compilation & `BoundedGraphCache` tests (`glm_layer_graph_test`, `glm_stabilize_test`).
- Compute Sanitizer `memcheck` and `racecheck`.
- Hardened 8K/512 decode, 150-task quality, 128K long-context, and soak tests (proportional to change scope).

---

## 5. Upstream PR Policy (Optional)

- Maintaining the complete optimized fork (`glm-optimized`) has priority over splitting the optimization stack into artificial micro-PRs.
- **PR1 (`pr/glm-bounded-layer-graphs`, commit `49025e15`)** remains archived as-is.
- Individual upstream PRs may still be submitted selectively in the future when there is clear upstream benefit and upstream CI stability permits, without blocking fork releases.
