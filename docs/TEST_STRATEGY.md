# Adaptive test and qualification strategy (binding)

**Fail fast — test the change first — expand incrementally.**

Applies to every change on this fork: features, optimizations, bug fixes and upstream
integrations. The goal is to catch a broken change or a failed optimization after
minutes, not after hours of matrices. The final release qualification does not get
weaker — broad tests simply start only once the basic function and the benefit of the
change are proven.

See also: [FORK_MAINTENANCE.md](FORK_MAINTENANCE.md) (branch/tag/release/CI policy —
unchanged and still binding), [GLM_FORK.md](GLM_FORK.md) (what the fork optimizes).

---

## 1. Phases

### Phase 0 — Impact analysis (before any code or qualification)

- Identify the changed files, functions and code paths; direct and indirect effects.
- Name the regressions and the invariants that could break.
- Fix the **reference state** (commit/tag/binary) you compare against.
- Write down the expected benefit and the concrete success criteria.
- Pick **one representative quantization** and the smallest meaningful test set.
- Classify the change: **bug fix**, **performance optimization**, or **upstream integration**.

Reference quantization defaults:

| Change | Reference quantization |
|---|---|
| GLM default | **Maya-M** |
| EXL3-specific | **EXL3-305** first |
| other quantization-specific | the actually affected quantization |

### Phase 1 — Targeted feature test (one quantization)

Test only the changed function, with small, fast, reproducible runs. Check functional
correctness, output quality, stability, that the changed path is actually used, the
performance benefit (for optimizations) and the memory/resource effect. For a
performance optimization, the **A/B comparison happens here** — do not run the whole
quality/compatibility suite before the benefit is known.

**Gate:** on an error or a missed optimization goal, stop. No further quantizations,
no large matrices.

### Phase 2 — Regression smoke tests (same quantization)

Exercise the important other paths: single-sequence decode, multi-sequence decode,
prefill, prompt cache, CUDA graph capture/replay, short/medium context, streaming and
multi-turn, API compatibility, output quality and session isolation, memory and
synchronization correctness. Deliberately short and targeted. **No** full 150-task
suite, **no** full context matrix, **no** full quantization matrix here.

**Gate:** the change must not regress another important path.

### Phase 3 — Performance and stability confirmation (same quantization)

- Confirm the Phase-1 numbers with the established runners; repeat decisive runs.
- On a suspicious deviation, run a **same-session A/B** against the reference.
- Check the relevant longer contexts or load situations.
- Small quality suite with representative tasks.
- For changes to CUDA kernels, synchronization or memory management: targeted sanitizer
  runs (Compute Sanitizer `memcheck`/`racecheck`).

Leave out dimensions that add nothing. **Gate:** only when correct, stable and
performance-acceptable may the test set grow to more quantizations.

### Phase 4 — Expand to further quantizations

Per additional quantization (Maya-M, Maya-L, EXL3-305, EXL3-405): feature smoke test →
regression smoke test → relevant performance comparison → small quality test. Stop on
a failure and fix the cause. Mind shared vs. quantization-specific code paths. Do not
test every combination of quantization × context × parallelism × sampling × env switch.

### Phase 5 — Full release qualification

Only after the relevant earlier phases pass. Depending on change scope and the existing
release requirements: full 150-task quality suite, long-context stability, performance
matrix, concurrency matrix, streaming and multi-turn, cache/session isolation, memory
footprint, CUDA memcheck/racecheck, existing unit/regression tests, platform and build
compatibility, HIP/Intel/portability checks, long-run stability.

The binding release and CI requirements in [FORK_MAINTENANCE.md](FORK_MAINTENANCE.md)
stay in force. **Smoke tests do not replace the final release qualification.**

---

## 2. Test order by change scope (orientation, not a fixed matrix)

| Change | Test first | Secure afterwards |
|---|---|---|
| Parallel decode | C2/C4 correctness and throughput | C1, prefill, cache |
| Native decode | C1 correctness and performance | C2/C4, prefill |
| Prefill kernel | prefill correctness and performance | decode, long context |
| EXL3 kernel | EXL3-305 | EXL3-405, other quants |
| Expert fetch | fetch correctness and decode | prefill, parallelism |
| KV cache | cache correctness and memory | long context, parallelism |
| CUDA graphs | capture and replay | dynamic shapes, other paths |
| Speculative decoding | active drafting, acceptance, net speedup | native decode, quality |
| API/scheduler | request handling | inference correctness, session isolation |
| Upstream merge | the actually affected paths | the relevant existing optimizations |

The order follows from the Phase-0 impact analysis, not from this table.

---

## 3. Success criteria per change type

**Bug fix** — the original bug must be reproducibly gone; existing functions must not
regress; performance stays within the agreed tolerance; a further speedup is *not*
required.

**Performance optimization** — correctness preserved; a reproducible gain is proven;
extra memory and other trade-offs are assessed; without a relevant benefit, do not start
a broad release qualification.

**Upstream integration** — the existing custom optimizations stay intact; new/changed
upstream functions work; the test scope follows the actual upstream diff; the existing
mandatory checks stay binding.

A working change is not automatically a successful optimization. *Example (RC3): the
parallel-decode deadlock was fixed correctly; the missing throughput scaling is a
separate optimization problem and is no reason to reject the correctness fix.*

---

## 4. Benchmark and measurement rules

The hardened infrastructure in [FORK_MAINTENANCE.md §3](FORK_MAINTENANCE.md) is binding:
fresh server per run, explicit `--engine maya`, `/health` gate, binary SHA-256 + PID,
model/path verification, real GPU probe, post-run mock scan, identical sampling, and
double runs for quality where a binary property is claimed.

Additionally:

- Identical model, engine and sampling configuration; document binary hash and commit.
- No mock/stub results; no competing GPU test runs.
- Account for warm-up, model-load time and prompt cache.
- Confirm historical references with a same-session A/B on a suspicious deviation.
- Report median, spread and the individual measurements.

**Concurrency tests:** verify real decode overlap; compute the aggregated decode
throughput from the *common* measurement window; report per-worker throughput
separately; measure prefill, TTFT, pure decode and end-to-end separately. Treat
incomplete requests, timeouts and workers with zero output tokens as **errors** — never
derive misleading aggregate numbers from incompatible intervals.

**Quality tests:** compare per-task results; document audit overrides and aggregation
differences separately; small score shifts are not automatically a model/engine
regression.

---

## 5. Fail fast and resume

On a failure: stop the affected phase at once; start no further broad tests; keep a
minimal reproducer; find the root cause; implement the smallest fix; rerun the failed
test; repeat the earlier tests that the fix could affect; only then continue.

Finished tests need not be repeated wholesale. Reusing results is allowed when it is
demonstrably shown that the code path and its relevant dependencies were not touched by
the new change — **not** merely because a file name is unchanged or the diff is small.

---

## 6. Efficiency rules

- No full Cartesian matrix without a traceable benefit.
- No unnecessary model loads, no unnecessary builds.
- Reuse existing runners, test data and references.
- Independent CPU checks may run in parallel **if** they do not disturb GPU measurements.
- Start long runs only after the early gates pass.
- Without a performance benefit, test no further performance variants unless more insight is expected.
- For every expansion of scope, justify which uncertainty it removes.

---

## 7. Recording each test run

Document compactly: commit, branch and binary hash; changed function and impact
analysis; change type (bug fix / optimization / upstream integration); reference state;
chosen reference quantization; current phase; success criteria; measurements;
PASS/FAIL; reused results; deliberately skipped tests and why; open release criteria.

---

## 8. Binding summary

1. Phase 0 before every implementation or qualification.
2. One reference quantization until Phase 3 passes.
3. A/B the benefit in Phase 1 for optimizations — not after the full suite.
4. Gates are stop signs, not suggestions.
5. Phase 5 and the FORK_MAINTENANCE release/CI requirements remain mandatory for a release.
6. Reuse test results only with a demonstrated unchanged code path.
