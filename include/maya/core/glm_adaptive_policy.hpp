#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fstream>
#include <sstream>
#include <unistd.h>
#endif

namespace maya::core::glmadapt {

enum class PolicyMode {
    Off = 0,
    Auto = 1,
    Performance = 2,
    Conservative = 3,
};

enum class MemoryTierMode {
    SsdOffload = 0,
    StandardOffload = 1,   // Exclusive RAM-resident (VRAM + pinned RAM >= model, 0 disk reads)
    FullMirror = 2,        // Full pinned RAM mirror (all experts mirrored in RAM, 0 D2H evictions)
};

enum class QuantClass {
    GenericGlm = 0,
    MayaM = 1,
    MayaL = 2,
    Exl3_305 = 3,
    Exl3_405 = 4,
};

struct HardwareCapabilities {
    int device_index = 0;
    std::string gpu_name = "unknown";
    int cc_major = 8;
    int cc_minor = 0;
    int sm_count = 64;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    uint64_t ram_total_bytes = 0;
    uint64_t ram_avail_bytes = 0;
    uint64_t pin_budget_bytes = 0;
    uint64_t cpu_l3_bytes = 32ull << 20;   // conservative 32 MiB fallback
    bool simulated = false;
    double sim_ram_gb = 0.0;
    double sim_vram_gb = 0.0;
    int sim_l3_mb = 0;
    int sim_sms = 0;
};

struct ModelCapabilities {
    int n_moe_layers = 0;
    int n_experts = 0;
    uint64_t total_expert_bytes = 0;
    uint64_t blob_max_bytes = 0;
    uint64_t dense_and_kv_est_bytes = 10ull << 30;
    uint64_t vram_reserve_bytes = 440ull << 20;
    bool is_exl3 = false;
    int exl3_k2_ref = -1;
    int gu7 = 0;
    int d7 = 0;
    int d3 = 0;
    QuantClass quant_class = QuantClass::GenericGlm;
};

struct ResourceBudget {
    uint64_t vram_pool_est_bytes = 0;
    uint64_t pin_headroom_bytes = 4ull << 30;
    uint64_t effective_pin_bytes = 0;
    uint64_t full_mirror_required_bytes = 0;
    uint64_t exclusive_ram_required_bytes = 0;
    int64_t ram_surplus_over_exclusive_bytes = 0;
};

struct OptimizationPolicy {
    PolicyMode mode = PolicyMode::Off;
    MemoryTierMode tier_mode = MemoryTierMode::SsdOffload;
    QuantClass quant_class = QuantClass::GenericGlm;

    // Memory tier & residency
    bool ram_resident = false;
    bool ram_balanced = false;
    bool ram_mirror = false;
    bool soft_spare = false;
    bool soft_uncond = false;

    // Cache scoring & eviction
    bool dual_ema = false;
    bool markov_cooc = false;
    int ghost_win = 0;
    std::string quota_builtin;

    // Compute/PCIe overlap & device routing
    bool fork_overlap = false;
    bool split_fetch = false;
    bool dev_route = false;
    bool bnd_overlap = false;
    bool attn_pf = false;
    bool defer_d2d = false;
    bool seg_graph = false;
    bool dsa_graph = false;

    // Tuned block & APF parameters (scaled to SM count)
    int fetch_blocks = 16;
    int apf_blocks = 16;
    int apf_plan_blocks = 24;
    std::string apf_gu_mask = "0x0";
    std::string apf_gu_margin = "0.0";

    // Human-readable rationale for transparent diagnostics
    std::string tier_reason;
    std::string markov_reason;
    std::string graph_reason;
};

inline const char* policy_mode_name(PolicyMode m) {
    switch (m) {
        case PolicyMode::Off: return "off";
        case PolicyMode::Auto: return "auto";
        case PolicyMode::Performance: return "performance";
        case PolicyMode::Conservative: return "conservative";
    }
    return "unknown";
}

inline const char* tier_mode_name(MemoryTierMode m) {
    switch (m) {
        case MemoryTierMode::SsdOffload: return "SsdOffload";
        case MemoryTierMode::StandardOffload: return "StandardOffload";
        case MemoryTierMode::FullMirror: return "FullMirror";
    }
    return "unknown";
}

inline const char* quant_class_name(QuantClass q) {
    switch (q) {
        case QuantClass::GenericGlm: return "Generic-GLM";
        case QuantClass::MayaM: return "Maya-M";
        case QuantClass::MayaL: return "Maya-L";
        case QuantClass::Exl3_305: return "EXL3-3.05bpw";
        case QuantClass::Exl3_405: return "EXL3-4.05bpw";
    }
    return "unknown";
}

inline PolicyMode parse_policy_mode(const char* policy_env, const char* auto_profile_env) {
    if (policy_env != nullptr && policy_env[0] != '\0') {
        std::string s(policy_env);
        for (char& c : s) {
            if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        }
        if (s == "off" || s == "0" || s == "none") return PolicyMode::Off;
        if (s == "conservative" || s == "safe") return PolicyMode::Conservative;
        if (s == "performance" || s == "perf") return PolicyMode::Performance;
        if (s == "auto" || s == "1") return PolicyMode::Auto;
    }
    if (auto_profile_env != nullptr && std::atoi(auto_profile_env) != 0) {
        return PolicyMode::Auto;
    }
    return PolicyMode::Off;
}

inline uint64_t detect_cpu_l3_bytes() {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    if (len == 0) return 32ull << 20;
    std::string buf(len, '\0');
    if (!GetLogicalProcessorInformationEx(
            RelationCache, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        return 32ull << 20;
    }
    uint64_t max_l3 = 0;
    DWORD off = 0;
    while (off < len) {
        const auto* info =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationCache && info->Cache.Level == 3) {
            if (info->Cache.CacheSize > max_l3) max_l3 = info->Cache.CacheSize;
        }
        if (info->Size == 0) break;
        off += info->Size;
    }
    return max_l3 > 0 ? max_l3 : (32ull << 20);
#else
    for (int idx = 0; idx < 8; ++idx) {
        std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        std::ifstream fl(base + "/level");
        int lvl = 0;
        if (!(fl >> lvl) || lvl != 3) continue;
        std::ifstream fs(base + "/size");
        std::string sz;
        if (fs >> sz && !sz.empty()) {
            uint64_t val = std::strtoull(sz.c_str(), nullptr, 10);
            char suf = sz.back();
            if (suf == 'K' || suf == 'k') val <<= 10;
            else if (suf == 'M' || suf == 'm') val <<= 20;
            else if (suf == 'G' || suf == 'g') val <<= 30;
            if (val > 0) return val;
        }
    }
    return 32ull << 20;
#endif
}

inline void detect_host_memory(uint64_t& ram_total, uint64_t& ram_avail, uint64_t& pin_budget) {
    ram_total = 0;
    ram_avail = 0;
    pin_budget = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        ram_total = (uint64_t) ms.ullTotalPhys;
        ram_avail = (uint64_t) ms.ullAvailPhys;
        const uint64_t commit_avail = (uint64_t) ms.ullAvailPageFile;
        const uint64_t wddm_cap = (uint64_t) ((double) ram_total * 0.85);
        pin_budget = std::min({ram_avail, commit_avail, wddm_cap});
    }
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val = 0;
    std::string unit;
    while (f >> key >> val >> unit) {
        if (key == "MemTotal:") ram_total = val << 10;
        else if (key == "MemAvailable:") ram_avail = val << 10;
    }
    const uint64_t cap = (uint64_t) ((double) ram_total * 0.85);
    pin_budget = std::min(ram_avail, cap);
#endif
}

// Compute simulated pin budget from a simulated RAM size in GiB (models Windows WDDM ~80% pinnable ceiling).
inline uint64_t simulated_pin_budget_bytes(double sim_ram_gb) {
    if (sim_ram_gb <= 0.0) return 0;
    const uint64_t total_b = (uint64_t) (sim_ram_gb * 1073741824.0);
    // Reserve ~4 GiB for OS + ~78% WDDM/working-set pinnable ceiling
    const uint64_t os_reserve = 4ull << 30;
    const uint64_t avail = total_b > os_reserve ? total_b - os_reserve : 0;
    const uint64_t wddm_cap = (uint64_t) ((double) total_b * 0.78);
    return std::min(avail, wddm_cap);
}

inline void apply_simulation_overrides(HardwareCapabilities& hw) {
    if (const char* v = std::getenv("MAYA_GLM_SIM_RAM_GB"); v != nullptr && v[0] != '\0') {
        const double gb = std::atof(v);
        if (gb > 0.0) {
            hw.simulated = true;
            hw.sim_ram_gb = gb;
            hw.ram_total_bytes = (uint64_t) (gb * 1073741824.0);
            hw.pin_budget_bytes = simulated_pin_budget_bytes(gb);
            hw.ram_avail_bytes = hw.pin_budget_bytes;
        }
    }
    if (const char* v = std::getenv("MAYA_GLM_SIM_VRAM_GB"); v != nullptr && v[0] != '\0') {
        const double gb = std::atof(v);
        if (gb > 0.0) {
            hw.simulated = true;
            hw.sim_vram_gb = gb;
            const uint64_t sim_v = (uint64_t) (gb * 1073741824.0);
            const uint64_t used_v = hw.vram_total_bytes > hw.vram_free_bytes
                                        ? (hw.vram_total_bytes - hw.vram_free_bytes)
                                        : 0;
            hw.vram_total_bytes = std::min(hw.vram_total_bytes > 0 ? hw.vram_total_bytes : sim_v, sim_v);
            const uint64_t sim_free = sim_v > used_v ? (sim_v - used_v) : 0;
            hw.vram_free_bytes = std::min(hw.vram_free_bytes > 0 ? hw.vram_free_bytes : sim_free, sim_free);
        }
    }
    if (const char* v = std::getenv("MAYA_GLM_SIM_L3_MB"); v != nullptr && v[0] != '\0') {
        const int mb = std::atoi(v);
        if (mb > 0) {
            hw.simulated = true;
            hw.sim_l3_mb = mb;
            hw.cpu_l3_bytes = (uint64_t) mb << 20;
        }
    }
    if (const char* v = std::getenv("MAYA_GLM_SIM_SMS"); v != nullptr && v[0] != '\0') {
        const int sms = std::atoi(v);
        if (sms > 0) {
            hw.simulated = true;
            hw.sim_sms = sms;
            hw.sm_count = sms;
        }
    }
}

inline QuantClass classify_quant(const ModelCapabilities& m) {
    if (m.is_exl3) {
        if (m.n_experts == 288 && m.n_moe_layers >= 42) {
            if (m.exl3_k2_ref == 6) return QuantClass::Exl3_305;
            if (m.exl3_k2_ref == 8) return QuantClass::Exl3_405;
        }
        return QuantClass::GenericGlm;
    }
    if (m.n_moe_layers == 42 && m.n_experts == 288 && m.blob_max_bytes == 8978432ull &&
        m.gu7 == 22 && m.d7 == 18 && m.d3 == 21) {
        return QuantClass::MayaM;
    }
    if (m.n_moe_layers == 42 && m.n_experts == 288 && m.blob_max_bytes == 12976128ull &&
        m.gu7 == 21 && m.d7 == 23 && m.d3 == 13) {
        return QuantClass::MayaL;
    }
    return QuantClass::GenericGlm;
}

inline ResourceBudget compute_resource_budget(const HardwareCapabilities& hw, const ModelCapabilities& m) {
    ResourceBudget b;
    const uint64_t vram_base = hw.vram_free_bytes > 0 ? hw.vram_free_bytes : hw.vram_total_bytes;
    const uint64_t vram_overhead = m.dense_and_kv_est_bytes + m.vram_reserve_bytes;
    b.vram_pool_est_bytes = vram_base > vram_overhead ? (vram_base - vram_overhead) : 0;

    // Headroom for KV latent cache, landing ring, and OS stability
    b.pin_headroom_bytes = (hw.ram_total_bytes >= (64ull << 30)) ? (4ull << 30) : (2ull << 30);
    b.effective_pin_bytes = hw.pin_budget_bytes > b.pin_headroom_bytes
                                ? (hw.pin_budget_bytes - b.pin_headroom_bytes)
                                : 0;

    // Require 4 GiB extra slack before opting into FullMirror so OS/apps are never starved
    b.full_mirror_required_bytes = m.total_expert_bytes + (4ull << 30);
    b.exclusive_ram_required_bytes = m.total_expert_bytes > b.vram_pool_est_bytes
                                         ? (m.total_expert_bytes - b.vram_pool_est_bytes)
                                         : 0;
    b.ram_surplus_over_exclusive_bytes =
        (int64_t) b.effective_pin_bytes - (int64_t) b.exclusive_ram_required_bytes;
    return b;
}

inline int scale_blocks_for_sm(int ref_170, int sm_count, int min_b, int max_b) {
    if (sm_count <= 0) return std::clamp(ref_170, min_b, max_b);
    if (sm_count == 170) return ref_170;   // Exact preservation on RTX 5090
    const int scaled = (int) std::lround((double) ref_170 * (double) sm_count / 170.0);
    return std::clamp(scaled, min_b, max_b);
}

inline OptimizationPolicy build_policy(PolicyMode mode,
                                       const HardwareCapabilities& hw,
                                       const ModelCapabilities& m,
                                       const ResourceBudget& b) {
    OptimizationPolicy p;
    p.mode = mode;
    p.quant_class = m.quant_class;
    if (mode == PolicyMode::Off) {
        p.tier_reason = "policy=off";
        return p;
    }

    // 1. Memory tier selection from actual ResourceBudget (no hardcoded 256 GB assumption)
    if (m.total_expert_bytes > 0 && b.effective_pin_bytes >= b.full_mirror_required_bytes) {
        p.tier_mode = MemoryTierMode::FullMirror;
        p.ram_resident = true;
        p.ram_balanced = true;
        p.ram_mirror = true;
        p.tier_reason = "effective_pin >= total_experts (0 D2H evictions, 0 disk reads)";
    } else if (m.total_expert_bytes > 0 && b.effective_pin_bytes >= b.exclusive_ram_required_bytes) {
        p.tier_mode = MemoryTierMode::StandardOffload;
        p.ram_resident = true;
        p.ram_balanced = true;
        p.ram_mirror = false;
        p.tier_reason = "effective_pin + vram_pool >= total_experts (exclusive RAM-resident, 0 disk reads)";
    } else {
        p.tier_mode = MemoryTierMode::SsdOffload;
        p.ram_resident = false;
        p.ram_balanced = false;
        p.ram_mirror = false;
        p.tier_reason = "effective_pin + vram_pool < total_experts (SSD offload active)";
    }

    // 2. Per-layer quotas (beneficial across ALL memory tiers, including SSD offload)
    if (m.quant_class == QuantClass::MayaM || m.quant_class == QuantClass::Exl3_305) {
        p.quota_builtin = "maya-m";
    } else if (m.quant_class == QuantClass::MayaL || m.quant_class == QuantClass::Exl3_405) {
        p.quota_builtin = "maya-l";
    }

    const bool conservative = (mode == PolicyMode::Conservative);

    // 3. FullMirror-gated features (Dual-EMA, Ghost-Win, L3-gated Markov/Co-Occ, Soft-Spare, DevRoute, BndOvl, APF)
    // REV-6: glm_fast_path.cu parses Dual-EMA/Markov/Co-Occ/Ghost only under F->ram_mirror, and gates APF on
    // cpu_plan == 0 (which is only disabled in FullMirror+SoftSpare). Align policy strictly with runtime gates.
    constexpr uint64_t kMarkovMinL3 = 48ull << 20;
    if (p.tier_mode == MemoryTierMode::FullMirror) {
        p.dual_ema = true;
        p.ghost_win = 16;
        p.soft_spare = true;
        p.soft_uncond = true;
        if (hw.cpu_l3_bytes >= kMarkovMinL3) {
            p.markov_cooc = true;
            p.markov_reason = "cpu_l3 >= 48 MiB";
        } else {
            p.markov_cooc = false;
            p.markov_reason = "disabled: cpu_l3 < 48 MiB (avoids L3 thrashing)";
        }
        if (!conservative) {
            p.dev_route = true;
            p.bnd_overlap = true;
            p.attn_pf = true;
            p.defer_d2d = true;
        }
    } else {
        p.dual_ema = false;
        p.ghost_win = 0;
        p.markov_cooc = false;
        p.markov_reason = "disabled: requires FullMirror";
    }

    // 4. RAM-resident overlap features (decoupled from FullMirror: work in BOTH FullMirror & StandardOffload!)
    if ((p.tier_mode == MemoryTierMode::FullMirror || p.tier_mode == MemoryTierMode::StandardOffload) &&
        !conservative) {
        p.fork_overlap = true;
        p.split_fetch = true;
    }

    // 6. CUDA Graph features (SM 8.0+ / mla_rows_ok)
    if (!conservative) {
        p.seg_graph = true;
        if (hw.cc_major >= 8) {
            p.dsa_graph = true;
            p.graph_reason = "SM >= 8.0";
        } else {
            p.dsa_graph = false;
            p.graph_reason = "disabled: SM < 8.0";
        }
    } else {
        p.graph_reason = "disabled: conservative policy";
    }

    // 7. SM-count-scaled block counts & quant-specific APF parameters
    const bool large_blob =
        (m.quant_class == QuantClass::MayaL || m.quant_class == QuantClass::Exl3_405 ||
         (m.quant_class == QuantClass::GenericGlm && m.blob_max_bytes > 10500000ull));
    const int ref_fetch = large_blob ? 20 : 24;
    const int ref_apf = large_blob ? 20 : 16;
    const int ref_plan = 36;

    p.fetch_blocks = scale_blocks_for_sm(ref_fetch, hw.sm_count, 8, 32);
    p.apf_blocks = scale_blocks_for_sm(ref_apf, hw.sm_count, 8, 32);
    p.apf_plan_blocks = scale_blocks_for_sm(ref_plan, hw.sm_count, 12, 48);

    if (m.quant_class == QuantClass::MayaM) {
        p.apf_gu_mask = "0x0";
        p.apf_gu_margin = "0.0";
    } else if (m.quant_class == QuantClass::MayaL || m.quant_class == QuantClass::Exl3_305 ||
               m.quant_class == QuantClass::Exl3_405) {
        p.apf_gu_mask = "0x40613767010";
        p.apf_gu_margin = "0.04";
    } else {
        p.apf_gu_mask = "0x0";
        p.apf_gu_margin = "0.0";
    }

    return p;
}

inline void set_env_if_unset(const char* k, const char* v) {
    const char* cur = std::getenv(k);
    if (cur != nullptr && cur[0] != '\0') return;
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 0);
#endif
}

inline void apply_policy_to_env(const OptimizationPolicy& p) {
    if (p.mode == PolicyMode::Off) return;
    set_env_if_unset("MAYA_GLM_PIN_PIECE_MB", "256");
    set_env_if_unset("MAYA_GLM_MTP_DECODE", "0");
    set_env_if_unset("MAYA_GLM_AHEAD", "0");
    set_env_if_unset("MAYA_GLM_NO_SPEC", "1");
    set_env_if_unset("MAYA_VRAM_LATE_MB", "0");
    const char* manual_mirror = std::getenv("MAYA_GLM_RAM_MIRROR");
    const bool mirror_forced_off = (manual_mirror != nullptr && manual_mirror[0] != '\0' && std::atoi(manual_mirror) == 0);
    if (p.soft_spare && !mirror_forced_off) {
        // Soft-Spare promotes misses directly into live VRAM slots with 0 D2H; disable redundant background promoter
        // and CPU lane only in FullMirror+SoftSpare mode (and only if user didn't manually disable RAM_MIRROR).
        set_env_if_unset("MAYA_GLM_CPU_PLAN", "000000000");
        set_env_if_unset("MAYA_GLM_PROMOTE_MIN", "4");
        set_env_if_unset("MAYA_GLM_PROMOTE", "0");
    }

    set_env_if_unset("MAYA_GLM_RAM_RESIDENT", p.ram_resident ? "1" : "0");
    set_env_if_unset("MAYA_GLM_RAM_BALANCED", p.ram_balanced ? "1" : "0");
    set_env_if_unset("MAYA_GLM_RAM_MIRROR", p.ram_mirror ? "1" : "0");

    set_env_if_unset("MAYA_GLM_DUAL_EMA", p.dual_ema ? "1" : "0");
    set_env_if_unset("MAYA_GLM_EMA_GFAST", "0.70");
    set_env_if_unset("MAYA_GLM_EMA_GSLOW", "0.97");
    set_env_if_unset("MAYA_GLM_EMA_WFAST", "0.75");
    set_env_if_unset("MAYA_GLM_NEAR_WF", "0.50");
    set_env_if_unset("MAYA_GLM_NEAR_WS", "0.25");
    set_env_if_unset("MAYA_GLM_NEAR_K", "16");
    set_env_if_unset("MAYA_GLM_GHOST_WIN", std::to_string(p.ghost_win).c_str());

    set_env_if_unset("MAYA_GLM_MARKOV_W", p.markov_cooc ? "0.35" : "0.0");
    set_env_if_unset("MAYA_GLM_COOC_W", p.markov_cooc ? "0.25" : "0.0");
    set_env_if_unset("MAYA_GLM_MARKOV_DECAY", "0.96");

    set_env_if_unset("MAYA_GLM_SOFT_SPARE", p.soft_spare ? "1" : "0");
    set_env_if_unset("MAYA_GLM_SOFT_UNCOND", p.soft_uncond ? "1" : "0");

    set_env_if_unset("MAYA_GLM_FORK_OVERLAP", p.fork_overlap ? "1" : "0");
    set_env_if_unset("MAYA_GLM_SPLIT_FETCH", p.split_fetch ? "1" : "0");
    set_env_if_unset("MAYA_GLM_DEV_ROUTE", p.dev_route ? "1" : "0");
    set_env_if_unset("MAYA_GLM_BND_OVERLAP", p.bnd_overlap ? "1" : "0");

    if (p.attn_pf) {
        set_env_if_unset("MAYA_GLM_ATTN_PF_N", "1");
        set_env_if_unset("MAYA_GLM_ATTN_PF_RANK", "8");
        set_env_if_unset("MAYA_GLM_ATTN_PF_RESCALE", "1");
        set_env_if_unset("MAYA_GLM_ATTN_PF_FUSED", "2");
        set_env_if_unset("MAYA_GLM_ATTN_PF_HC", "2");
        set_env_if_unset("MAYA_GLM_APF_PLAN_BLOCKS", std::to_string(p.apf_plan_blocks).c_str());
        set_env_if_unset("MAYA_GLM_ATTN_PF_BLOCKS", std::to_string(p.apf_blocks).c_str());
        set_env_if_unset("MAYA_GLM_ATTN_PF_GU_MASK", p.apf_gu_mask.c_str());
        set_env_if_unset("MAYA_GLM_ATTN_PF_GU_MARGIN", p.apf_gu_margin.c_str());
    } else {
        set_env_if_unset("MAYA_GLM_ATTN_PF_N", "0");
    }
    set_env_if_unset("MAYA_GLM_DEFER_D2D", p.defer_d2d ? "1" : "0");
    set_env_if_unset("MAYA_GLM_SEG_GRAPH", p.seg_graph ? "1" : "0");
    set_env_if_unset("MAYA_GLM_DSA_GRAPH", p.dsa_graph ? "1" : "0");
    set_env_if_unset("MAYA_GLM_FETCH_BLOCKS", std::to_string(p.fetch_blocks).c_str());
    if (!p.quota_builtin.empty()) {
        set_env_if_unset("MAYA_GLM_QUOTA_BUILTIN", p.quota_builtin.c_str());
    }
}

inline void log_policy_diagnostics(const HardwareCapabilities& hw,
                                   const ModelCapabilities& m,
                                   const ResourceBudget& b,
                                   const OptimizationPolicy& p) {
    constexpr double G = 1073741824.0;
    constexpr double M = 1048576.0;
    std::fprintf(stderr,
                 "glm adaptive-policy: CUDA%d (%s, SM %d.%d, %d SMs, VRAM %.1f/%.1f GB) | "
                 "RAM %.1f GB (pin_eff %.1f GB, L3 %.0f MiB)%s\n",
                 hw.device_index, hw.gpu_name.c_str(), hw.cc_major, hw.cc_minor, hw.sm_count,
                 (double) hw.vram_free_bytes / G, (double) hw.vram_total_bytes / G,
                 (double) hw.ram_total_bytes / G, (double) b.effective_pin_bytes / G,
                 (double) hw.cpu_l3_bytes / M, hw.simulated ? " [SIMULATED]" : "");
    std::fprintf(stderr,
                 "glm adaptive-policy: model=%s (MoE=%d, exp=%d, experts=%.1f GB, blob_max=%llu) | "
                 "budget: vram_pool_est=%.1f GB, excl_ram_req=%.1f GB, mirror_req=%.1f GB\n",
                 quant_class_name(m.quant_class), m.n_moe_layers, m.n_experts,
                 (double) m.total_expert_bytes / G, (unsigned long long) m.blob_max_bytes,
                 (double) b.vram_pool_est_bytes / G, (double) b.exclusive_ram_required_bytes / G,
                 (double) b.full_mirror_required_bytes / G);
    std::fprintf(stderr,
                 "glm adaptive-policy: policy=%s tier=%s (%s) | "
                 "mirror=%d soft_spare=%d dev_route=%d bnd_ovl=%d fork_ovl=%d split=%d apf=%d defer_d2d=%d "
                 "dual_ema=%d ghost=%d markov=%d (%s) seg_g=%d dsa_g=%d (%s) | "
                 "blk(fetch=%d,apf=%d,plan=%d) gu_mask=%s gu_margin=%s quota=%s\n",
                 policy_mode_name(p.mode), tier_mode_name(p.tier_mode), p.tier_reason.c_str(),
                 p.ram_mirror ? 1 : 0, p.soft_spare ? 1 : 0, p.dev_route ? 1 : 0, p.bnd_overlap ? 1 : 0,
                 p.fork_overlap ? 1 : 0, p.split_fetch ? 1 : 0, p.attn_pf ? 1 : 0, p.defer_d2d ? 1 : 0,
                 p.dual_ema ? 1 : 0, p.ghost_win, p.markov_cooc ? 1 : 0, p.markov_reason.c_str(),
                 p.seg_graph ? 1 : 0, p.dsa_graph ? 1 : 0, p.graph_reason.c_str(),
                 p.fetch_blocks, p.apf_blocks, p.apf_plan_blocks, p.apf_gu_mask.c_str(), p.apf_gu_margin.c_str(),
                 p.quota_builtin.empty() ? "none" : p.quota_builtin.c_str());
}

}   // namespace maya::core::glmadapt
