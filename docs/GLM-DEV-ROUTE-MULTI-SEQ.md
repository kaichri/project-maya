# Zero-fence device routing is single-sequence only

`MAYA_GLM_DEV_ROUTE=1` (auto-enabled in the FullMirror adaptive profile) lets the
MoE router skip its host ring: the route kernel (`moe_route`) writes a 112-byte
`DevRouteRec` into VRAM and returns early, and the token path's `fast_boundary`
books the route after a device-to-host copy. That path is **only valid with one
conversation**.

## Why it is gated

Several conversations at once (`--parallel N`, N >= 2, i.e. `MAYA_GLM_SEQS >= 2`)
decode through the batched rows (`multi_rows`). Each row routes through the token
path's own kernels but is booked with `++expected` **and** a host ring entry. Both
paths advance the **same** device sequence counter `*a.d.seq`, which the kernel
increments before it branches:

- a device route consumes a sequence number **without** posting it (VRAM record only),
- the next batched row posts its ring entry at `seq + 1`.

`fast_service` matches ring entries by sequence number. At the skipped number it
never matches, so `F->processed` stalls below `F->expected` and the next
`fast_boundary` spins forever (`while (processed < expected)`). The serve watchdog
then stops the engine with `decode: after token 2` — the reproducible C2 hang of
commit `ece9c1f7` (+ the `e115f96d` fork gate).

## The fix

`glmfast::dev_route_allowed(seq_count)` (`src/core/glm_memory.hpp`) returns true
only for `seq_count == 1`. `fast_setup` sets `F->dev_route_on` through it, so:

- single sequence: the zero-fence device route stays on (unchanged speed),
- several sequences: the device route is off, every route goes through the host
  ring exactly as upstream does, and `fork_overlap` stays on where safe (it falls
  back to the ring). A diagnostic line is printed:
  `the zero-fence device route path is off with N sequences at once (--parallel N) - every route goes through the ring`.

Graph caches are not involved: the batched rows capture no graphs. The further
optimization of teaching the rows path the device-route bookkeeping is left for a
later change.

## Regression test

`tests/glm_devroute_policy_test.cu` (GPU, no model, registered as
`glm_devroute_policy_test` when `MAYA_BUILD_TESTS=ON`):

- policy: `dev_route_allowed(1)=1`, `(2/3/4/8)=0` (on the pre-fix tree the helper is
  absent, so the test fails — that is the regression),
- a CPU simulation of `fast_service`'s ring match: the device+ring mix hangs, the
  ring-only path drains for C2/C4/interleaved/repeated requests,
- the kernel contract on the GPU: an armed device route advances the shared
  sequence counter without posting a ring entry; the ring path posts it.
