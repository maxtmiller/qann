#include "vecengine/refine_index.hpp"
#include "vecengine/distance.hpp"
#include "vecengine/flat_index.hpp"
#include "vecengine/ivf_index.hpp"
#include "vecengine/hnsw_index.hpp"
#include "parallel.hpp"
#include "profile.hpp"
#include "topk.hpp"
#include "serialize.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>
#include <span>
#include <cassert>
#include <stdexcept>
#include <utility>
#include <algorithm>

namespace vecengine {

using std::size_t;
using std::vector;
using std::span;
using std::pair;

RefineIndex::RefineIndex(DenseIndex& base, size_t k_factor, bool custom_ids) : DenseIndex(base.metric()), base_(base), k_factor_(k_factor), data_(base.dim()), id_map_(custom_ids) {
    if (base.slots() != 0) throw std::invalid_argument("base index must be empty");
    if (k_factor == 0) throw std::invalid_argument("k_factor must be >= 1");
    if (!base.ids_are_slots()) throw std::invalid_argument("base index must not use custom ids or have been compacted");
    if (base.wrapped()) throw std::invalid_argument("base index is already wrapped by another index");
    if (base.journal()) throw std::invalid_argument("base index is persisted; wrap an index that isn't, then persist the RefineIndex");
    // load_body() accepts only Flat, IVF and HNSW bases (so a crafted file can't nest without end); a
    // RefineIndex over a RefineIndex would save a file that never loads, and re-ranks the same vectors twice
    if (dynamic_cast<const RefineIndex*>(&base))
        throw std::invalid_argument("a RefineIndex's base must not be a RefineIndex; wrap the approximate index directly");
    base.wrapped_ = true;
}

RefineIndex::~RefineIndex() {
    base_.wrapped_ = false;
}

void RefineIndex::set_k_factor(size_t k_factor) {
    if (k_factor == 0) throw std::invalid_argument("k_factor must be >= 1");
    k_factor_ = k_factor;
}

void RefineIndex::add_batch_impl(span<const float> vecs, size_t n, const int64_t* ids) {
    id_map_.check(n, ids);
    base_.add_batch_impl(vecs, n, nullptr);
    id_map_.add(n, ids);
    data_.append(vecs);
}

size_t RefineIndex::candidates(size_t k, const detail::SlotFilter* filter) const {
    return std::min(k * k_factor_, filter ? filter->count : id_map_.live());
}

bool RefineIndex::use_direct(const detail::SlotFilter* filter) const {
    // Scoring every allowed vector from the raw copies here is exact, and while
    // few are allowed it is faster than the IVF base's filtered probing: on
    // SIFT1M fast-scan + re-rank 4 (nlist 1000, nprobe 16) it ran at 110k QPS
    // against 36k at 2,000 allowed, 49k against 37k at 5,000 and 23k against
    // 36k at 10,000, a crossover near 6,400, so this switches at 6 * nlist.
    // HNSW bases make the same switch themselves.
    if (!filter) return false;
    const auto* ivf = dynamic_cast<const IVFIndex*>(&base_);
    return ivf && filter->count <= 6 * ivf->nlist();
}

vector<Neighbor> RefineIndex::direct_scan(span<const float> vec, size_t k, const detail::SlotFilter& filter) const {
    VECENGINE_PROF_START(t_rerank);
    detail::TopK top(k);
    const size_t d = dim();
    filter.for_each([&](uint32_t slot) {
        const float dist = exact_score(vec.data(), data_.row(slot), d);
        if (dist < top.threshold()) top.push(dist, id_map_.label(slot));
    });
    vector<Neighbor> results = top.take_sorted();
    VECENGINE_PROF_STOP(t_rerank, kProfRerank);
    return results;
}

vector<Neighbor> RefineIndex::query_impl(span<const float> vec, size_t k, const detail::SlotFilter* filter) const {
    assert(vec.size() == dim());
    if (id_map_.live() == 0 || k == 0) return {};
    if (use_direct(filter)) return direct_scan(vec, k, *filter);

    const vector<Neighbor> fetched = base_.query_impl(vec, candidates(k, filter), filter);
    if (!data_.mapped() || fetched.empty()) return rerank(vec, fetched, k);

    // A mapped store reads each candidate row that isn't in memory from disk, one after another
    // while scoring. Once a query shows rows coming from disk, the next kColdQueries fault their
    // rows in together first (fault_in), so a disk that serves many reads at once returns them in
    // about one read's time. Warm queries only read the clock (MADV_WILLNEED, a system call per
    // row, slowed them 24-74%, #121).
    uint32_t left = cold_left_.load(std::memory_order_relaxed);
    if (left > 0) {
        const double per_row = fault_in(fetched);
        cold_left_.store(per_row < kColdRowSeconds ? 0 : left - 1, std::memory_order_relaxed);
        return rerank(vec, fetched, k);
    }
    const auto start = std::chrono::steady_clock::now();
    vector<Neighbor> results = rerank(vec, fetched, k);
    const double per_row = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / double(fetched.size());
    if (per_row >= kColdRowSeconds) cold_left_.store(kColdQueries, std::memory_order_relaxed);
    return results;
}

double RefineIndex::fault_in(const vector<Neighbor>& candidates) const {
    const size_t n = candidates.size();
    const size_t bytes = dim() * sizeof(float);
    std::atomic<size_t> next{0};
    std::atomic<int64_t> waited_ns{0};
    // reads one byte per 4 KB of each row (and its last byte), so every page it spans is faulted in
    auto work = [&] {
        int64_t local = 0;
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) {
            const auto t = std::chrono::steady_clock::now();
            const volatile char* p = reinterpret_cast<const char*>(data_.row(static_cast<uint32_t>(candidates[i].index)));
            for (size_t off = 0; off < bytes; off += 4096) (void)p[off];
            (void)p[bytes - 1];
            local += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
        }
        waited_ns.fetch_add(local, std::memory_order_relaxed);
    };
    // I/O threads wait on the disk rather than use a core, so they don't follow set_num_threads
    const size_t threads = std::min(n, kIoThreads);
    vector<std::thread> workers;
    workers.reserve(threads - 1);
    for (size_t t = 0; t + 1 < threads; ++t) workers.emplace_back(work);
    work();
    for (auto& w : workers) w.join();
    return double(waited_ns.load()) * 1e-9 / double(n);
}

vector<vector<Neighbor>> RefineIndex::query_batch_impl(span<const float> queries, size_t num_queries, size_t k,
                                                       const detail::SlotFilter* filter) const {
    assert(queries.size() == num_queries * dim());
    if (id_map_.live() == 0 || k == 0) return vector<vector<Neighbor>>(num_queries);
    if (use_direct(filter)) {
        vector<vector<Neighbor>> results(num_queries);
        detail::parallel_for(num_queries, [&](size_t i) {
            results[i] = direct_scan({queries.data() + i * dim(), dim()}, k, *filter);
        });
        return results;
    }

    auto fetched = base_.query_batch_impl(queries, num_queries, candidates(k, filter), filter);
    vector<vector<Neighbor>> results(num_queries);
    detail::parallel_for(num_queries, [&](size_t i) {
        results[i] = rerank({queries.data() + i * dim(), dim()}, fetched[i], k);
    });
    return results;
}

vector<Neighbor> RefineIndex::rerank(span<const float> vec, const vector<Neighbor>& candidatesRaw, size_t k) const {
    VECENGINE_PROF_START(t_rerank);
    vector<pair<float, size_t>> candidates;
    candidates.reserve(candidatesRaw.size());
    const size_t d = dim();

    for (size_t i = 0; i < candidatesRaw.size(); ++i) {
        constexpr size_t kAhead = 8;   // how many candidates ahead to prefetch
        if (i + kAhead < candidatesRaw.size()) {
            const char* p = reinterpret_cast<const char*>(data_.row(static_cast<uint32_t>(candidatesRaw[i + kAhead].index)));
            for (size_t b = 0; b < d * sizeof(float); b += 64) __builtin_prefetch(p + b);
        }
        float dst = exact_score(vec.data(), data_.row(static_cast<uint32_t>(candidatesRaw[i].index)), d);
        candidates.emplace_back(dst, candidatesRaw[i].index);
    }

    const size_t keep = std::min(k, candidates.size());
    std::nth_element(candidates.begin(), candidates.begin() + keep, candidates.end());
    std::sort(candidates.begin(), candidates.begin() + keep);

    vector<Neighbor> results(keep);
    for (size_t i = 0; i < keep; ++i) {
        auto [distance, index] = candidates[i];
        results[i] = {static_cast<size_t>(id_map_.label(static_cast<uint32_t>(index))), distance};
    }

    VECENGINE_PROF_STOP(t_rerank, kProfRerank);
    return results;
}

size_t RefineIndex::remove(span<const int64_t> ids) {
    vector<uint32_t> slots;
    const size_t removed = id_map_.remove(ids, &slots);
    const vector<int64_t> base_ids(slots.begin(), slots.end());
    base_.remove(base_ids);
    return removed;
}

size_t RefineIndex::compact() { return compact_impl(true); }

size_t RefineIndex::compact_as_base() { return compact_impl(false); }

size_t RefineIndex::compact_impl(bool keep_ids) {
    auto remap = id_map_.compact(keep_ids);
    if (remap.empty()) {
        metadata_.drop_unused_strings();
        return 0;
    }

    base_.compact_as_base();
    metadata_.compact(remap);
    data_.compact(remap, id_map_.slots());

    return remap.size() - id_map_.slots();
}

void RefineIndex::save(std::ostream& out) const {
    using namespace detail;

    write_header(out, IndexKind::Refine);
    write_pod(out, static_cast<uint64_t>(k_factor_));
    write_pod(out, static_cast<uint64_t>(id_map_.slots()));
    base_.save(out);
    data_.save(out);
    id_map_.save(out);
    metadata_.save(out);
}

std::unique_ptr<RefineIndex> RefineIndex::load_body(std::istream& in, uint32_t version, const detail::LoadContext* ctx) {
    using namespace detail;

    const auto k_factor = read_pod<uint64_t>(in);
    const auto count = read_pod<uint64_t>(in);
    if (k_factor == 0) throw std::runtime_error("corrupt file: invalid RefineIndex shape");

    std::unique_ptr<DenseIndex> base;

    const Header header = read_header(in);
    if (header.version != version)
        throw std::runtime_error("corrupt file: RefineIndex base has a different format version");
    switch (header.kind) {
        case IndexKind::Flat: base = FlatIndex::load_body(in, header.version); break;
        case IndexKind::IVF:  base = IVFIndex::load_body(in, header.version, ctx); break;
        case IndexKind::HNSW: base = HNSWIndex::load_body(in, header.version); break;
        default: throw std::runtime_error("corrupt file: RefineIndex base must be Flat, IVF or HNSW");
    }
    if (!base->ids_are_slots())
        throw std::runtime_error("corrupt file: RefineIndex base ids must equal its slots");

    const uint64_t dim = base->dim();
    if (count != base->slots() || count > UINT64_MAX / dim) throw std::runtime_error("corrupt file: invalid RefineIndex shape");

    auto data = VectorStore::load(in, version, count, dim, ctx);
    auto index = std::unique_ptr<RefineIndex>(new RefineIndex(std::move(base), k_factor));
    index->data_ = std::move(data);

    if (version >= 2) index->id_map_ = detail::IdMap::load(in, count, version);
    else index->id_map_.add(count, nullptr);
    if (version >= 9) index->metadata_ = detail::MetadataStore::load(in, count);

    return index;
}

} // namespace vecengine
