// GLM decode layer capture (MAYA_GLM_KDA_GRAPH): no per-layer wait, explicit host request accounting.
#pragma once

#include "maya/core/graph.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>

namespace maya::core::glmfast {

class LayerGraphs {
public:
    // RC1-validated defaults (every RC1 benchmark run used them implicitly; the env override was never
    // exercised there). Seg ids (>= 200) hold multi-layer DSA graphs with unbounded bucket cardinality,
    // so seg stays small; the Cap-Sweep in the RC1 integration decides 8 vs PR1's 24 from measurements.
    static constexpr size_t kDefaultMaxSingle = 8u;
    static constexpr size_t kDefaultMaxSeg = 4u;

    struct Key {
        unsigned long long cpu_plan = 0;
        const float* residual = nullptr;
        const float* other = nullptr;
        bool all_resident = false;   // fast_moe leaves its wait / fetch launches out then: another graph
        int pipe_t = -1;
        bool abl = false;            // --ablate: the projecting conversation's layers carry its launches
        // the route kernel's per-request arguments (a captured graph holds them): GEN promote_min= (-1: not named)
        // and miss_skip_w= / miss_skip_from= (-1: not set) - a request that names one gets graphs of its own
        int promote_min = -1;
        float miss_w = -1.0f;
        int miss_from = -1;
        int dsa_bucket = -1;
        bool operator==(const Key& b) const {
            return cpu_plan == b.cpu_plan && residual == b.residual && other == b.other &&
                   all_resident == b.all_resident && pipe_t == b.pipe_t && abl == b.abl &&
                   promote_min == b.promote_min && miss_w == b.miss_w && miss_from == b.miss_from &&
                   dsa_bucket == b.dsa_bucket;
        }
        // Order mirrors the old GraphId ordering (layer is the outer map key here).
        bool operator<(const Key& b) const {
            if (abl != b.abl) return b.abl;
            if (pipe_t != b.pipe_t) return pipe_t < b.pipe_t;
            if (cpu_plan != b.cpu_plan) return cpu_plan < b.cpu_plan;
            if (residual != b.residual) return residual < b.residual;
            if (other != b.other) return other < b.other;
            if (promote_min != b.promote_min) return promote_min < b.promote_min;
            if (miss_w != b.miss_w) return miss_w < b.miss_w;
            if (miss_from != b.miss_from) return miss_from < b.miss_from;
            if (dsa_bucket != b.dsa_bucket) return dsa_bucket < b.dsa_bucket;
            return all_resident < b.all_resident;
        }
    };

    // The body retains direct-enqueue request accounting. Capture invokes it once;
    // replay does not invoke host code and must account for the requests itself.
    // A capture that fails executes nothing on the device and leaves `expected` as it was: capture_failed is then
    // set, and the caller may run the body directly instead (a replay that fails is an error, not a capture failure).
    bool enqueue(int layer, Key key, cudaStream_t stream, uint64_t& expected, uint64_t requests,
                 const std::function<bool()>& body, bool& replayed, std::string& err) {
        replayed = false;
        capture_failed = false;
        auto& cache = layers_[layer];
        cache.set_max_entries(effective_max_per_layer(layer));

        if (const CapturedGraph* hit = cache.find(key)) {
            if (!hit->launch(stream, err)) return false;
            expected += requests;
            replayed = true;
            ++replays;
            return true;
        }

        const uint64_t before = expected;
        CapturedGraph graph;
        if (!graph.begin(stream, err)) {
            (void) cudaGetLastError();
            capture_failed = true;
            return false;
        }
        const bool ok = body();
        const cudaError_t launch_error = cudaGetLastError();
        if (!ok || launch_error != cudaSuccess || expected != before + requests) {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
            (void) cudaGetLastError();
            expected = before;   // none of the captured work was executed
            if (err.empty()) err = launch_error != cudaSuccess
                ? std::string("GLM graph capture: ") + cudaGetErrorString(launch_error)
                : "GLM graph capture: body/request accounting failed";
            capture_failed = true;
            return false;
        }
        if (!graph.end(stream, err)) {
            (void) cudaGetLastError();
            expected = before;
            capture_failed = true;
            return false;
        }
        // Insert before launching so that if eviction needs to drain `stream`, it waits only for
        // prior work (not the newly captured graph) and a sync error cannot destroy an
        // already-launched handle. (PR1 lifecycle hardening, ported.)
        const uint64_t ev_before = cache.evictions();
        const CapturedGraph* stored = nullptr;
        if (!cache.insert(key, std::move(graph), stream, err, nullptr, &stored)) {
            expected = before;
            // Deviation from PR1 (deliberate): mark capture_failed so RC1's graph_fallback can run
            // the body directly instead of hard-failing the request on an eviction-sync error.
            capture_failed = true;
            return false;
        }
        evictions += cache.evictions() - ev_before;
        if (!stored->launch(stream, err)) {
            expected = before;
            return false;
        }
        ++captures;
        return true;
    }

    void clear() { layers_.clear(); }
    size_t size() const {
        size_t n = 0;
        for (const auto& kv : layers_) n += kv.second.size();
        return n;
    }
    size_t layer_size(int layer) const {
        const auto it = layers_.find(layer);
        return it == layers_.end() ? 0u : it->second.size();
    }
    // RC1 two-class override (seg ids >= 200 vs single): kept verbatim so existing tests/callers compile.
    void set_max_per_layer(size_t seg_max, size_t single_max) {
        cap_override_ = true;
        cap_override_seg_ = seg_max;
        cap_override_single_ = single_max;
    }
    size_t max_per_layer(int layer) const { return effective_max_per_layer(layer); }
    uint64_t captures = 0, replays = 0, invalidations = 0, evictions = 0;
    bool capture_failed = false;   // set by a failed capture (see enqueue); the caller clears it

private:
    static size_t parse_env_cap() {
        const char* v = std::getenv("MAYA_GLM_GRAPH_CACHE_MAX");
        if (v == nullptr || v[0] == '\0') return kDefaultMaxSingle;
        errno = 0;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (errno != 0 || end == v || *end != '\0' || n < 0) return kDefaultMaxSingle;
        return (size_t) n;   // 0 = unbounded compatibility mode (new vs RC1's atoi>0-only branch)
    }

    size_t effective_max_per_layer(int layer) const {
        if (cap_override_) return layer >= 200 ? cap_override_seg_ : cap_override_single_;
        static const size_t env_cap = parse_env_cap();
        // An explicit env value applies to both classes (as in RC1); invalid/unset falls back class-wise.
        const bool env_set = std::getenv("MAYA_GLM_GRAPH_CACHE_MAX") != nullptr;
        if (env_set) return env_cap;
        return layer >= 200 ? kDefaultMaxSeg : kDefaultMaxSingle;
    }

    bool cap_override_ = false;
    size_t cap_override_seg_ = 0;
    size_t cap_override_single_ = 0;
    std::map<int, BoundedGraphCache<Key>> layers_;
};

}  // namespace maya::core::glmfast
