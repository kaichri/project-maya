// include/maya/core/graph.hpp - P2.S5: the GraphRegistry.
//
// `GraphRegistry`: capture/replay wrappers keyed by `(layer_type, n_tokens)`, with static input/output
// buffers at fixed addresses.
//
// THREE THINGS ARE BAKED INTO THIS INTERFACE, and each one is a measurement rather than a preference.  All
// three come from `bench/micro/graph_capture.cu`, which was written to answer the phase's own instruction -
// "verify on the installed CUDA version with a minimal test before building on it".
//
// 1. **THE WAIT MUST POLL THE DRIVER, NOT MEMORY.**  The phase's host loop says "spin on
//    doorbell_seq == expected ... no cudaStreamSynchronize anywhere".  A spin that only reads memory NEVER
//    RUNS THE KERNEL: 5,907,703 spins over 500 ms, and the datum flips to 1 the instant anything calls into
//    the driver and never before.  On Windows the display driver model BATCHES command submission, and a
//    thread that only reads memory gives it no reason to flush.  Hence `wait_ms`, which polls an event -
//    a QUERY and not a blocking sync, so P2.X3's "zero synchronization calls in the layer loop" still holds,
//    and it costs 0.021 ms.
//
// 2. **A GRAPH RE-READS ITS INPUT BUFFERS AT REPLAY, BUT NOT ITS KERNEL ARGUMENTS.**  Verified: eight
//    replays with a different pinned input each time all tracked correctly, so the data path is live; but a
//    kernel argument is copied into the node at capture and is never re-read.  **Anything that changes per
//    step - a position, a page-table base, a token id - must be DATA in a device buffer, never an argument.**
//    This is the phase's "graph capture with pointers that change between steps silently replays stale
//    addresses" hazard, and it now has a measurement behind it.
//
// 3. **FIXED ADDRESSES ARE THE CALLER'S OBLIGATION.**  The registry cannot check them.  Every buffer a
//    captured body touches must be allocated before `record` and never reallocated; the registry holds the
//    graph, not the memory.
//
// What the registry is FOR: a layer's ops are the same every token, so recording them once and replaying
// removes the per-call host cost of submitting them individually.  Measured, that cost is 10-22 us PER CALL
// into the driver on this machine, and a layer with 8 submissions is ~0.1 ms of round trip.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace maya::core {

/// The two attention families.  `docs/semantics.md`: 36 GDN layers and 12 QSA, at indices 3, 7, ... 47.
enum class LayerType : int { GDN = 0, QSA = 1 };
inline const char* to_string(LayerType t) { return t == LayerType::GDN ? "GDN" : "QSA"; }

/// One recorded graph.  Move-only: it owns a `cudaGraphExec_t` and an event, and two owners would
/// double-destroy.
class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept;

    /// Start recording everything the caller launches into `stream`.
    bool begin(void* stream, std::string& err);

    /// Stop recording, instantiate, and record the completion event.  A capture that produced ZERO nodes is
    /// reported as an error: it means the body did nothing, which is a wiring mistake and NOT an empty graph
    /// to be replayed happily forever.
    bool end(void* stream, std::string& err);

    /// Replay.  Does not synchronise.
    bool launch(void* stream, std::string& err) const;

    /// The host loop's wait: poll `done_` until it completes or `timeout_ms` elapses.  Returns false on
    /// timeout, which the caller must treat as a hang and not as "probably fine".  See NOTE 1 above for why
    /// this exists instead of a memory spin.
    bool wait_ms(int timeout_ms) const;

    size_t nodes() const { return nodes_; }
    bool valid() const { return exec_ != nullptr; }

private:
    void reset();
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    cudaEvent_t done_ = nullptr;
    size_t nodes_ = 0;
};

/// Generic LRU-bounded cache mapping `Key` -> `CapturedGraph`.
///
/// Ownership and stream-lifetime contract:
/// - Move-only (mirrors `CapturedGraph`).
/// - `max_entries == 0` disables eviction (unbounded compatibility mode).
/// - All cached graphs in one cache instance are assumed to execute on the same
///   `stream` passed to `insert()`. Callers that launch cached graphs across
///   multiple streams must synchronize those streams externally or maintain one
///   cache per stream.
/// - Before destroying an evicted or replaced `CapturedGraph`, `insert()` drains
///   `stream` via `cudaStreamSynchronize` (when `stream != nullptr`) so that no
///   in-flight launch on `stream` can reference the destroyed `cudaGraphExec_t`.
///   Synchronization errors are propagated via `err` without performing a global
///   `cudaDeviceSynchronize()`, leaving existing entries untouched.
/// - The destructor, `clear()`, and move-assignment into a non-empty cache do not
///   know the caller's stream; the caller must synchronize the stream first (or
///   call `clear(stream, err)`).
template <typename Key>
class BoundedGraphCache {
public:
    explicit BoundedGraphCache(size_t max_entries = 0) : max_entries_(max_entries) {}
    ~BoundedGraphCache() = default;
    BoundedGraphCache(const BoundedGraphCache&) = delete;
    BoundedGraphCache& operator=(const BoundedGraphCache&) = delete;
    BoundedGraphCache(BoundedGraphCache&&) noexcept = default;
    BoundedGraphCache& operator=(BoundedGraphCache&&) noexcept = default;

    /// Look up `key`; on hit, refreshes its LRU timestamp and returns a pointer
    /// to the cached `CapturedGraph` (`nullptr` on miss).
    const CapturedGraph* find(const Key& key) {
        auto it = entries_.find(key);
        if (it == entries_.end()) return nullptr;
        it->second.last_use = ++clock_;
        return &it->second.graph;
    }

    /// Insert or replace `key` with `graph`. When replacing an existing key, or
    /// when `max_entries_ > 0` and inserting a new key would exceed `max_entries_`,
    /// synchronizes `stream` (if non-null) before destroying any displaced graph.
    /// Returns false (populating `err`) only if stream synchronization fails, in
    /// which case existing entries are preserved and `graph` is not moved-from.
    bool insert(const Key& key, CapturedGraph&& graph, void* stream, std::string& err,
                bool* evicted_out = nullptr, const CapturedGraph** inserted_out = nullptr) {
        if (evicted_out) *evicted_out = false;
        if (inserted_out) *inserted_out = nullptr;
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            if (stream != nullptr) {
                const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream);
                if (se != cudaSuccess) {
                    err = std::string("BoundedGraphCache: cudaStreamSynchronize before replace: ") +
                          cudaGetErrorString(se);
                    return false;
                }
            }
            it->second.graph = std::move(graph);
            it->second.last_use = ++clock_;
            if (inserted_out) *inserted_out = &it->second.graph;
            return true;
        }
        if (max_entries_ > 0 && entries_.size() >= max_entries_) {
            if (stream != nullptr) {
                const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream);
                if (se != cudaSuccess) {
                    err = std::string("BoundedGraphCache: cudaStreamSynchronize before eviction: ") +
                          cudaGetErrorString(se);
                    return false;
                }
            }
            while (entries_.size() >= max_entries_) {
                auto oldest = entries_.end();
                for (auto iter = entries_.begin(); iter != entries_.end(); ++iter) {
                    if (oldest == entries_.end() || iter->second.last_use < oldest->second.last_use) {
                        oldest = iter;
                    }
                }
                if (oldest == entries_.end()) break;
                entries_.erase(oldest);
                ++evictions_;
                if (evicted_out) *evicted_out = true;
            }
        }
        Entry e;
        e.graph = std::move(graph);
        e.last_use = ++clock_;
        auto [pos, _] = entries_.emplace(key, std::move(e));
        if (inserted_out) *inserted_out = &pos->second.graph;
        return true;
    }

    void set_max_entries(size_t max_entries) { max_entries_ = max_entries; }
    size_t max_entries() const { return max_entries_; }
    size_t size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }
    uint64_t evictions() const { return evictions_; }

    /// Clear all cached graphs after draining `stream` (when non-null and non-empty).
    /// Returns false (populating `err`) if synchronization fails, leaving entries intact.
    bool clear(void* stream, std::string& err) {
        if (stream != nullptr && !entries_.empty()) {
            const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream);
            if (se != cudaSuccess) {
                err = std::string("BoundedGraphCache: cudaStreamSynchronize before clear: ") +
                      cudaGetErrorString(se);
                return false;
            }
        }
        entries_.clear();
        clock_ = 0;
        return true;
    }

    /// Clear all cached graphs without synchronizing. Caller must ensure the stream
    /// is idle first (same precondition as the destructor).
    void clear() { entries_.clear(); clock_ = 0; }

private:
    struct Entry {
        CapturedGraph graph;
        uint64_t last_use = 0;
    };
    size_t max_entries_ = 0;
    uint64_t clock_ = 0;
    uint64_t evictions_ = 0;
    std::map<Key, Entry> entries_;
};


/// Capture-once, replay-many, keyed by `(layer_type, n_tokens)`.
///
/// `record` is given a CALLABLE that launches the layer's ops.  On the first call for a key it captures;
/// afterwards it returns the cached graph and does NOT run the callable - so a caller that mutates state
/// inside the body will be surprised, which is why the body must only launch.
class GraphRegistry {
public:
    explicit GraphRegistry(void* stream) : stream_(stream) {}

    /// Capture `body` for `key` if it is not already recorded.  Returns false and fills `err` on failure.
    /// Recording the same key twice is a no-op and is NOT an error - that is the point of a registry, and a
    /// regression test asserts that the body runs exactly once across many calls.
    bool record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err);

    const CapturedGraph* find(LayerType type, int n_tokens) const;

    /// Launch and wait, in that order, the two things the host loop does per layer.
    bool launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const;

    size_t size() const { return graphs_.size(); }
    /// How many times a BODY was actually captured.  With a working cache this equals `size()`.
    size_t captures() const { return captures_; }

private:
    using Key = std::pair<int, int>;
    void* stream_ = nullptr;
    std::map<Key, CapturedGraph> graphs_;
    size_t captures_ = 0;
};

}  // namespace maya::core
