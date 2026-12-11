# Agent rules for this fork

`kaichri/project-maya` — custom branch **`glm-optimized`** (the only permanently
maintained custom branch; `main` is unmodified upstream).

## Before you code, test or qualify — read this first

1. **[docs/TEST_STRATEGY.md](docs/TEST_STRATEGY.md)** — the binding, adaptive testing and
   qualification procedure. **Mandatory for every implementation, test run and release
   qualification.** Fail Fast — Test the Change First — Expand Incrementally.
   - Phase 0 impact analysis before any code or qualification.
   - One reference quantization (Maya-M; EXL3-305 for EXL3 changes) until the early gates pass.
   - For an optimization, A/B its benefit in Phase 1 — not after the full suite.
   - Phase 5 (full suite) and the mandatory checks only for a release, and only after the earlier gates pass.
2. **[docs/FORK_MAINTENANCE.md](docs/FORK_MAINTENANCE.md)** — branch/tag/release/CI policy:
   - `main` = unmodified upstream base (fast-forward only, no fork patches).
   - `glm-optimized` = the one durable custom branch.
   - Milestones are secured by immutable `ref/<name>-qualified-<date>` annotated tags, not by
     lingering `feat/*`/`int/*` branches (those are temporary and removed after integration).
   - Hardened qualification infrastructure (§3) is binding: fresh server per run, explicit
     `--engine maya`, `/health` gate, binary SHA-256 + PID, real GPU probe, post-run mock scan,
     identical sampling, double runs where a binary property is claimed.

## Hard rules

- **Never** commit or push without explicit approval; commit+push scope is literal.
- **No** production migration, force-push, release or upstream change without explicit approval.
- **Never** run benchmark runners or builds in parallel on the GPU.
- **Only measured numbers**; verify the real engine answered (hash / PID / probe / mock scan)
  before trusting a run; retract contaminated conclusions explicitly.
- Do not touch `main`, `glm-optimized` history, existing tags or the `pr/*` branch except as a
  task explicitly directs.
- Preserve upstream files: `docs/RELEASE-CHECKS.md`, `docs/AGENT_BENCH.md` and the
  `.github/workflows/*` upstream workflows are untouchable (a fork workflow may be added, an
  upstream one is never edited to mask tests).
- Never publish model weights, large binaries or secrets to git history or releases.

The existing branch, tag, release and CI strategy is unchanged by this file.
