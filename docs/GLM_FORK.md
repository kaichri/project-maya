# Project Maya — GLM-Optimized Fork

This document describes the local extensions, validated benchmarks, hardware requirements, and configuration options of the **`kaichri/project-maya`** fork (`glm-optimized` branch), maintained on top of official **[Project Maya (`mw00/project-maya`)](https://github.com/mw00/project-maya)**.

- **Current upstream base:** `v1.2.11` (`fd5ebf62`)
- **Qualified RC2 baseline commit:** `b12d0a99` (immutable tag `ref/rc2-qualified-20261210`, based on `v1.2.9`)
- **Fork release line:** `v1.2.11-glm-opt.2` (see [docs/releases/v1.2.11-glm-opt.2.md](releases/v1.2.11-glm-opt.2.md))
- **Maintenance & upstream integration:** [docs/FORK_MAINTENANCE.md](FORK_MAINTENANCE.md)
- **Testing & qualification strategy:** [docs/TEST_STRATEGY.md](TEST_STRATEGY.md) (binding, adaptive)

---

## Scope & Upstream Relationship

The primary focus of this fork is **optimized single-GPU GLM-5.3-Flash inference** (both Maya GGUF and EXL3 quantizations) with hardware-adaptive memory management and hardened CUDA Graph lifecycles.

- **Other model architectures** (DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash, Ling-3.2-air, Inkling 2 Mini/Small, Qwen4-35B-A3B including upstream `v1.2.10`/`v1.2.11` FITQ updates) remain aligned with official upstream Project Maya, except where shared infrastructure (such as `BoundedGraphCache` in `include/maya/core/graph.hpp`) is present.
- **Default compatibility:** The GLM optimization stack is controlled via `MAYA_GLM_POLICY` / `MAYA_GLM_AUTO_PROFILE`. Setting `MAYA_GLM_POLICY=off` (or leaving it unset) keeps stock upstream GLM execution behavior, while retaining the `BoundedGraphCache` lifecycle hardening (configurable via `MAYA_GLM_GRAPH_CACHE_MAX`).
- **Licensing & Attribution:** All original upstream licenses and copyright notices are preserved verbatim. Code modified by this fork resides exclusively in MIT-licensed paths ([LICENSE](../LICENSE)). The Qwen4 engine (`src/qwen4moe/`) is untouched and remains under the Project Maya Attribution License 1.0 ([LICENSES.md](../LICENSES.md)):
  > Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

---

## Local GLM Optimizations

All local extensions are confined to 16 files across `CMakeLists.txt`, `include/maya/core/`, `include/maya/kernels/`, `src/core/`, `src/kernels/cuda/`, and `tests/`.

### 1. Full RAM Mirror
- **Controls:** `MAYA_GLM_RAM_MIRROR`, `MAYA_GLM_RAM_RESIDENT`, `MAYA_GLM_RAM_BALANCED`, `MAYA_GLM_PIN_PIECE_MB`
- Keeps pinned host-RAM mirrors of all MoE experts when the effective pinnable host memory budget covers `total_expert_bytes + 4 GiB` headroom.
- Eliminates device-to-host (D2H) eviction writes and NVMe disk reads during decode.
- In historical 8K/256 ablation benchmarks on Maya-M, Full RAM Mirror is the single largest throughput contributor (disabling it dropped decode from 42.28 to 25.62 tok/s, −39.4%).

### 2. Soft-Spare & Dual-EMA
- **Controls:** `MAYA_GLM_SOFT_SPARE`, `MAYA_GLM_SOFT_UNCOND`, `MAYA_GLM_DUAL_EMA`, `MAYA_GLM_EMA_GFAST`, `MAYA_GLM_EMA_GSLOW`, `MAYA_GLM_EMA_WFAST`, `MAYA_GLM_GHOST_WIN`
- **Soft-Spare:** Promotes cache-miss experts directly into live VRAM spare slots with zero D2H traffic in `FullMirror` mode, reclaiming unused decode scratch slots under `MAYA_GLM_SOFT_UNCOND=1`.
- **Dual-EMA & Ghost Window:** Combines fast (`0.70`, weight `0.75`) and slow (`0.97`) exponential moving averages with a ghost window (`16`) to track both bursty local expert reuse and long-horizon popularity.

### 3. Expert Caching & Predictive Scoring
- **Controls:** `MAYA_GLM_QUOTA_BUILTIN`, `MAYA_GLM_NEAR_K`, `MAYA_GLM_NEAR_WF`, `MAYA_GLM_NEAR_WS`, `MAYA_GLM_MARKOV_W`, `MAYA_GLM_COOC_W`, `MAYA_GLM_MARKOV_DECAY`
- **Per-Layer Quotas:** Built-in `maya-m` and `maya-l` per-layer VRAM quota tables apply across **all** memory tiers, including `StandardOffload` and `SsdOffload`.
- **Near-Miss & Predictive Caching:** Uses Top-24 near-miss router signals (`MAYA_GLM_NEAR_K=16`) and online Markov / co-occurrence scoring. Markov/co-occurrence is automatically gated on **CPU L3 cache ≥ 48 MiB** (and `FullMirror`) to avoid L3 thrashing on smaller-cache CPUs.

### 4. Fork-Overlap & Split-Fetch
- **Controls:** `MAYA_GLM_FORK_OVERLAP`, `MAYA_GLM_SPLIT_FETCH`, `MAYA_GLM_DEV_ROUTE`, `MAYA_GLM_BND_OVERLAP`, `MAYA_GLM_FETCH_BLOCKS`
- **Fork-Overlap:** GPU-native Fork-Join SM/copy-engine overlap that runs resident expert compute concurrently with host-to-device fetches of missed experts.
- **Split-Fetch:** Component-wise split fetch (Gate+Up followed by overlapped Down) reducing stall latency, particularly effective on larger expert blobs (Maya-L, EXL3 4.05).
- **Decoupled from Full Mirror:** `FORK_OVERLAP` and `SPLIT_FETCH` are enabled in both `FullMirror` and `StandardOffload` (exclusive RAM-resident) tiers.

### 5. Attention-Prefetch (APF)
- **Controls:** `MAYA_GLM_ATTN_PF_N`, `MAYA_GLM_ATTN_PF_FUSED=2`, `MAYA_GLM_ATTN_PF_HC=2`, `MAYA_GLM_APF_PLAN_BLOCKS`, `MAYA_GLM_ATTN_PF_BLOCKS`, `MAYA_GLM_ATTN_PF_GU_MASK`, `MAYA_GLM_ATTN_PF_GU_MARGIN`, `MAYA_GLM_DEFER_D2D`
- Barrier-free split attention-overlapped self-layer expert prefetch: predicts likely expert misses early during attention, plans transfers asynchronously, and defers D2D promotions inside CUDA Graphs.
- Includes hardened spin-barrier guards, dynamic SM-count scaling, timeout error propagation, and FP32 norm-ratio precision fixes.

### 6. CUDA Graph Optimizations
- **Controls:** `MAYA_GLM_SEG_GRAPH`, `MAYA_GLM_DSA_GRAPH`
- Contiguous KDA/Dense segment CUDA Graphs (`SEG_GRAPH`) and unified 42-layer DSA+KDA graphs (`DSA_GRAPH`).
- `DSA_GRAPH` is gated on CUDA Compute Capability ≥ 8.0 (`mla_rows_ok`) and disabled automatically in `conservative` policy mode.

### 7. BoundedGraphCache & Lifecycle Hardening
- **Files:** `include/maya/core/graph.hpp`, `src/core/glm_layer_graphs.hpp`, `tests/glm_layer_graph_test.cu`
- **Control:** `MAYA_GLM_GRAPH_CACHE_MAX`
- Generic move-only `BoundedGraphCache<Key>` with strict LRU eviction and stream-safe lifecycle management:
  - Drains the active CUDA stream (`cudaStreamSynchronize`) before destroying any evicted or replaced `cudaGraphExec_t`, preventing use-after-free hazards on in-flight launches without calling global `cudaDeviceSynchronize()`.
  - Uses **insert-before-launch** ordering so eviction drains only prior work and synchronization errors fall back cleanly to direct execution instead of hard-failing the request.
- **Qualified hybrid defaults:** `single = 8` entries per single-layer cache, `seg = 4` entries per multi-layer segment cache (`layer >= 200`). Setting `MAYA_GLM_GRAPH_CACHE_MAX=0` restores unbounded compatibility mode; any positive integer overrides both classes.

### 8. Adaptive Hardware & Resource Management
- **Files:** `include/maya/core/glm_adaptive_policy.hpp`, `tests/glm_adaptive_policy_test.cpp`
- **Controls:** `MAYA_GLM_POLICY=auto|performance|conservative|off` (backward-compatible with `MAYA_GLM_AUTO_PROFILE=1`)
- Four-layer runtime decision engine:
  1. **`HardwareCapabilities`**: Detects GPU name, Compute Capability, SM count, free/total VRAM (`cudaGetDeviceProperties`), host RAM and pinnable commit/WDDM budget (`GlobalMemoryStatusEx` on Windows / `/proc/meminfo` on Linux), and CPU L3 cache size.
  2. **`ModelCapabilities`**: Inspects the loaded model pack (`native_experts.txt` / `exl3.txt`) to classify `Maya-M`, `Maya-L`, `EXL3-3.05bpw`, `EXL3-4.05bpw`, or `Generic-GLM`.
  3. **`ResourceBudget`**: Computes `vram_pool_est`, OS/KV pin headroom (4 GiB for ≥ 64 GiB RAM, 2 GiB below), `effective_pin`, `full_mirror_required = total_expert_bytes + 4 GiB`, and `exclusive_ram_required`.
  4. **`OptimizationPolicy`**: Selects memory tier, feature flags, and SM-scaled block counts (`scale_blocks_for_sm`, preserving exact validated values at 170 SMs).
- **Manual override precedence:** Every policy variable is applied via `set_env_if_unset`, so explicit user environment variables always take precedence.
- **Transparent diagnostics:** Prints the detected hardware, resource budget, selected tier, and active feature flags to `stderr` at startup (`glm adaptive-policy: ...`).

### 9. Automatic Fallbacks for Smaller RAM & VRAM Budgets
The adaptive policy automatically selects one of three memory tiers without hardcoded 256 GB assumptions:

| Memory Tier | Selection Condition | Active Optimizations |
|---|---|---|
| **`FullMirror`** | `effective_pin >= total_expert_bytes + 4 GiB` | Full RAM Mirror, Soft-Spare, Dual-EMA, Ghost Window, Fork-Overlap, Split-Fetch, APF, Dev-Route, Segment + DSA Graphs, L3-gated Markov/Co-Occ (`L3 >= 48 MiB`), per-layer quotas. |
| **`StandardOffload`** | `effective_pin + vram_pool_est >= total_expert_bytes` | Exclusive RAM-resident (0 disk reads), Fork-Overlap, Split-Fetch, Segment + DSA Graphs, per-layer quotas; background VRAM promotion and CPU lane remain active. |
| **`SsdOffload`** | `effective_pin + vram_pool_est < total_expert_bytes` | Streaming SSD offload with per-layer quotas and Segment + DSA Graphs; mirror/soft-spare/fork/APF/Markov automatically disabled; background VRAM promotion and CPU lane remain active to avoid VRAM-hit collapse. |

Additional automatic guardrails:
- **CPU L3 < 48 MiB:** Automatically disables Markov/co-occurrence tables.
- **GPU SM < 8.0:** Automatically disables `DSA_GRAPH`.
- **`MAYA_GLM_POLICY=conservative`:** Keeps safe memory tiering (`FullMirror`/`StandardOffload`/`SsdOffload`) and Dual-EMA/Soft-Spare while disabling aggressive overlap kernels (`FORK_OVERLAP`, `SPLIT_FETCH`, `ATTN_PF`, `DEV_ROUTE`, `SEG_GRAPH`, `DSA_GRAPH`).

### 10. Supported GLM Quantizations
- **Validated & auto-classified (`GO`):**
  - `GLM-5.3-Flash` **Maya-M** (GGUF)
  - `GLM-5.3-Flash` **Maya-L** (GGUF)
  - `GLM-5.3-Flash` **EXL3 3.05 bpw**
  - `GLM-5.3-Flash` **EXL3 4.05 bpw**
- **Fallback classification:** Other GLM-5.3-Flash quantizations (e.g. Maya-S, Maya-XS, other EXL3 bpw) fall back cleanly to `Generic-GLM` budget calculation and SM-scaled block sizing without hardcoded assumptions (not individually benchmarked in RC2).

---

## Validated Benchmarks & Quality Results

### Reference Test System (Actually Tested Hardware)
- **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM, SM 12.0, 170 SMs)
- **CPU:** AMD Ryzen 7 9800X3D (96 MiB L3 cache)
- **RAM:** 256 GB DDR5-5400
- **OS:** Windows 11
- **Toolchain:** CUDA 13.3 (`sm_120`), MSVC 14.44, Ninja, Release (`/O2 /Ob2 /DNDEBUG`)

### Qualified RC2 Results (`b12d0a99`, `ref/rc2-qualified-20261210`)
Measured with the hardened evaluation methodology (fresh server per run, `--engine maya`, `/health` gate, verified binary SHA-256, real GPU probe inference, post-run mock scan, controlled sampling, 150-task suite). Per [TEST_STRATEGY.md](TEST_STRATEGY.md) Phase 5:

| Quantization | Decode 8K/512 | Functional | Strict | Status |
|---|---:|---:|---:|---|
| **Maya-M** | 44.19 tok/s | 134/150 | 101/150 | **GO** |
| **Maya-L** | 29.53 tok/s | 136/150 | 111/150 | **GO** |
| **EXL3 3.05** | 41.95 tok/s | 135/150 | 105/150 | **GO** |
| **EXL3 4.05** | 28.13 tok/s | 141/150 | 111/150 | **GO** |

### `v1.2.11` Integration Regression Verification
Upstream `v1.2.9 → v1.2.11` introduced two GLM-relevant changes: C++17 `popcount32` compatibility (`e812ca13`) and cooperative-launch spin-barrier guarding for `hc2`/`hc3` (`e9e838ae`, `be78325f`). After merging `v1.2.11` cleanly into `glm-optimized`, a fresh Release build (`sm_120`, CUDA 13.3, MSVC 14.44) passed targeted regression checks:
- **Unit & CUDA Graph tests:** `glm_adaptive_policy_test` (7/7 PASS), `glm_layer_graph_test` (PASS: 96 steps, 92 captures, 116 replays, 22 evictions, 0 invalidations), `glm_stabilize_test` (5/5 PASS), `tools/check_hip_compat.py` (PASS), `tools.test_tokenizer_glm` (11/11 PASS).
- **Hardened Maya-M decode check (~9.8K prompt / 512 decode, `n=2`, `--engine maya`, `/health` gate, GPU probe `17*23=391`, post-run mock scan clean):** **44.50 tok/s** and **45.80 tok/s** decode (`FullMirror` active, 12,096 experts mirrored in pinned RAM, 0 cooperative-launch refusals, 0 errors).

### Additional Validated Findings
- **Speedup vs. Stock:** ~**47.1% decode throughput gain** over stock upstream in the historical 8K/256 ablation benchmark on Maya-M (`28.74 -> 42.28 tok/s`).
- **Long-Context (up to 128K):**
  - Needle-in-a-Haystack: **3/3 pass** at 8K, 32K, 64K, and 128K across all four quantizations.
  - Maya-M long-context decode (`n=3`): **39.55 tok/s** (32K), **40.51 tok/s** (64K), **39.39 tok/s** (128K).
- **Stability & Memory Safety:**
  - **60-minute soak test:** 24/24 valid requests, 0 errors, flat VRAM plateau (31,156 MiB across all 12 rounds), stable RSS (~110 GB) — no memory leak or drift detected.
  - **Compute Sanitizer:** `memcheck` (0 errors) and `racecheck` (0 hazards) on `glm_layer_graph_test`.
  - **Regression tests:** `glm_layer_graph_test` PASS, `glm_stabilize_test` 6/6 PASS (including BUG-5A), `glm_adaptive_policy_test` 7/7 PASS; streaming vs. non-streaming outputs identical; multi-turn + prefix reuse passed across all four quantizations.
  - **Graph cache cap neutrality:** Cap 8 vs. cap 24 measured decode-neutral (`±0.1%`).

---

## Simulated Smaller RAM & VRAM Budgets

To verify graceful degradation and OOM avoidance below 256 GB RAM / 32 GB VRAM, the adaptive policy was evaluated using its built-in simulation overrides (`MAYA_GLM_SIM_RAM_GB`, `MAYA_GLM_SIM_VRAM_GB`, `MAYA_GLM_SIM_L3_MB`) on the reference test machine (RTX 5090 + Ryzen 7 9800X3D, DDR5-5400, **Maya-M**, 8K/256 `n=2`, `32 GB / 12 GB` cold-short 512 tokens, baseline: Stock `v1.2.7` with `policy=off`):

| Simulated Budget (RAM / VRAM / L3) | Selected Tier | Stock `v1.2.7` (`policy=off`) | Adaptive (`policy=auto`) | Relative vs. Stock | Notes (Adaptive) |
|---|---|---:|---:|---:|---|
| 256 GB / 32 GB / 96 MiB | `FullMirror` | 29.04 tok/s | 43.67 tok/s | +50.4% | 69.09% VRAM hit, 0.00 disk reads/tok |
| 256 GB / 32 GB (`conservative`) | `FullMirror` | 29.04 tok/s | 35.92 tok/s | +23.7% | 69.89% VRAM hit, 0.00 disk reads/tok |
| 256 GB / 32 GB / 32 MiB (non-X3D) | `FullMirror` (`markov=0`) | 29.04 tok/s | 42.66 tok/s | +46.9% | 70.47% VRAM hit, 0.00 disk reads/tok |
| 192 GB / 32 GB / 96 MiB | `FullMirror` | ~29.0 tok/s | 42.66 tok/s | +46.9% | 68.34% VRAM hit, 0.00 disk reads/tok |
| 128 GB / 32 GB / 96 MiB | `StandardOffload` | 28.00 tok/s | 28.93 tok/s | +3.3% | 61.91% VRAM hit, 0.00 disk reads/tok |
| 96 GB / 32 GB / 32 MiB | `SsdOffload` | 25.18 tok/s | 26.77 tok/s | +6.3% | 56.90% VRAM hit, 1.80 disk reads/tok |
| 64 GB / 32 GB / 32 MiB | `SsdOffload` | 13.00 tok/s | 16.48 tok/s | +26.8% | 58.86% VRAM hit, 28.69 disk reads/tok |
| 64 GB / 16 GB / 32 MiB | `SsdOffload` | 6.39 tok/s | 8.80 tok/s | +37.7% | 32.82% VRAM hit, 72.52 disk reads/tok |
| 32 GB / 12 GB / 32 MiB (`cold-short 512`) | `SsdOffload` | 2.84 tok/s | 4.42 tok/s | +55.6% | 0 OOM, 0 crashes |

> **Important interpretation note:** These rows were measured with **simulated** memory/L3 limits on an RTX 5090 + 9800X3D + NVMe host. They validate that the adaptive policy selects safe tiers, avoids OOM, and outperforms stock offload under constrained budgets. Real mainstream GPUs (e.g., 12–16 GB cards with fewer SMs and lower memory bandwidth) and lower-RAM hosts will exhibit different absolute `tok/s` depending on GPU bandwidth, PCIe generation, RAM speed, and NVMe latency.

---

## Hardware Support Matrix

| Category | Configurations | Evidence / Status |
|---|---|---|
| **Actually Tested Hardware** | Single NVIDIA RTX 5090 (32 GB VRAM), Ryzen 7 9800X3D (96 MiB L3), 256 GB DDR5-5400, Windows 11, CUDA 13.3 | Full RC2 qualification (`GO` on Maya-M, Maya-L, EXL3 3.05, EXL3 4.05), 128K long-context, 60-min soak, Compute Sanitizer clean. |
| **Simulated Resource Budgets** | 32–192 GB RAM, 12–32 GB VRAM, 32–96 MiB L3 (`MAYA_GLM_SIM_*` on test system) | Verified tier selection, OOM-free execution, and +3.3% to +55.6% speedup over stock `v1.2.7` on Maya-M. |
| **Theoretically Supported** | Single NVIDIA SM 8.0+ GPU (Windows or Linux), 32–256+ GB RAM, 12–32+ GB VRAM | Adaptive policy computes budgets dynamically from OS/CUDA APIs, scales block counts by SM count, and falls back to `StandardOffload` / `SsdOffload` or `MAYA_GLM_POLICY=off`. Not yet independently benchmarked on physical hardware outside the test system. |
| **Not Yet Validated** | Linux end-to-end GLM benchmarks; multi-GPU GLM setups; NVIDIA SM < 8.0 (Volta/Turing); AMD ROCm, Intel Arc, or Apple Metal with fork extensions; 256K+ context full qualification; DFlash2 speculative decoding migration | Do not assume validated parity or speedups on these configurations without dedicated testing. |

---

## Configuration Quick Reference

Enable the adaptive optimization stack by setting:

```bat
set MAYA_GLM_POLICY=auto
```

(Legacy alias `MAYA_GLM_AUTO_PROFILE=1` maps to `MAYA_GLM_POLICY=auto`.)

| Environment Variable | Values / Default | Purpose |
|---|---|---|
| `MAYA_GLM_POLICY` | `off` (default), `auto`, `performance`, `conservative` | Master switch for hardware-adaptive GLM optimization policy. |
| `MAYA_GLM_AUTO_PROFILE` | `0` / `1` | Backward-compatible alias for `MAYA_GLM_POLICY=auto`. |
| `MAYA_GLM_GRAPH_CACHE_MAX` | Unset (defaults: `single=8`, `seg=4`), `0` (unbounded), or positive integer | Bounds per-layer CUDA Graph cache entries via `BoundedGraphCache`. |
| `MAYA_GLM_SIM_RAM_GB` | Optional float (e.g. `64`) | Simulation override for testing smaller host RAM budgets. |
| `MAYA_GLM_SIM_VRAM_GB` | Optional float (e.g. `16`) | Simulation override for testing smaller VRAM budgets. |
| `MAYA_GLM_SIM_L3_MB` | Optional int (e.g. `32`) | Simulation override for testing smaller CPU L3 caches. |
| `MAYA_GLM_SIM_SMS` | Optional int (e.g. `64`) | Simulation override for testing SM-count block scaling. |

Any individual feature variable (`MAYA_GLM_RAM_MIRROR`, `MAYA_GLM_FORK_OVERLAP`, `MAYA_GLM_DSA_GRAPH`, etc.) set explicitly in the environment overrides the adaptive policy's default for that parameter.

---

## Building from Source (Windows / CUDA Example)

The qualified RC2 binary was built with CMake + Ninja + MSVC + CUDA:

```bat
cmake -S . -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DMAYA_ENABLE_CUDA=ON ^
  -DMAYA_BUILD_TESTS=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=120 ^
  -DMAYA_GGML_DIR=<path-to-llama.cpp>
cmake --build build --target maya glm_layer_graph_test glm_stabilize_test glm_adaptive_policy_test
```

Adjust `-DCMAKE_CUDA_ARCHITECTURES` to match your GPU (e.g. `80`, `86`, `89`, `90`, `120`). Refer to upstream [docs/WINDOWS.md](WINDOWS.md) and [docs/SETUP.md](SETUP.md) for general toolchain prerequisites.

> **Note:** No model weights or large model files are distributed in this repository. Download official model packs separately as documented in [docs/MODELS.md](MODELS.md).
