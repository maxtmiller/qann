#include "vecengine/hnsw_index.hpp"
#include "vecengine/distance.hpp"
#include "serialize.hpp"
#include "parallel.hpp"
#include "topk.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <queue>

namespace vecengine {

namespace {

// Tracks which nodes the current search has visited without clearing between
// searches: a node is visited when its tag equals the current generation.
// One per thread, since query_batch runs searches in parallel. Tags are 16-bit,
// so the array a search reads at random is half as large (2 MB at 1M nodes);
// the price is clearing it once every 65,535 searches.
struct VisitedTags {
    vector<uint16_t> tags;
    uint16_t gen = 0;

    // Starts a new search over n nodes.
    void begin(size_t n) {
        if (tags.size() < n) tags.resize(n, 0);
        if (++gen == 0) {   // wrapped: old tags could match again
            std::fill(tags.begin(), tags.end(), 0);
            gen = 1;
        }
    }

    // Marks slot visited; returns false if it already was.
    bool visit(uint32_t slot) {
        if (tags[slot] == gen) return false;
        tags[slot] = gen;
        return true;
    }
};

thread_local VisitedTags t_visited;

} // namespace


HNSWIndex::HNSWIndex(size_t dim, size_t M, size_t ef_construction, bool custom_ids, std::optional<uint32_t> seed, Metric metric)
    : DenseIndex(metric), dim_(dim), M_(M), M0_(2 * M), ef_construction_(ef_construction),
      rng_state_(seed ? *seed : std::random_device{}()), id_map_(custom_ids) {
    if (dim == 0) throw std::invalid_argument("dim must be >= 1");
    if (M < 2) throw std::invalid_argument("M must be >= 2");
    if (ef_construction == 0) throw std::invalid_argument("ef_construction must be >= 1");
    level_mult_ = 1.0 / std::log(static_cast<double>(M));
}

void HNSWIndex::set_ef_search(size_t ef) {
    if (ef == 0) throw std::invalid_argument("ef_search must be >= 1");
    ef_search_ = ef;
}

void HNSWIndex::enable_sq(int bits) {
    if (bits != 4 && bits != 8) throw std::invalid_argument("bits must be 4 or 8");
    if (id_map_.slots() > 0 || trained()) throw std::logic_error("enable_sq must be called before train()/add()");
    sq_bits_ = bits;
    quant_.bits = bits;
    code_bytes_ = bits == 8 ? dim_ : (dim_ + 1) / 2;
}

void HNSWIndex::train(span<const float> vectors, size_t num_vectors) {
    if (!sq_bits_) throw std::logic_error("train() is only needed with enable_sq()");
    if (id_map_.slots() > 0) throw std::logic_error("train() cannot be called after add()");
    if (trained()) throw std::logic_error("train() has already been called");
    if (num_vectors == 0) throw std::invalid_argument("training set must not be empty");
    assert(vectors.size() == num_vectors * dim_);

    // learn the ranges of the same unit vectors that adds and queries will use
    if (metric_ == Metric::Cosine) {
        const detail::FloatRows unit = normalize_rows(vectors, num_vectors);
        quant_.train(unit, num_vectors, dim_);
    } else {
        quant_.train(vectors, num_vectors, dim_);
    }
}

void HNSWIndex::add_batch_impl(span<const float> vecs, size_t n, const int64_t* ids) {
    assert(vecs.size() == n * dim_);
    if (sq_bits_ && !trained()) throw std::logic_error("train() has not been run yet");
    const uint32_t first = static_cast<uint32_t>(id_map_.slots());
    id_map_.add(n, ids);
    // A large add (at least doubling the index, as a first build does) is built off huge pages
    // and moved there afterwards (see RowArray). A smaller one grows the arrays onto huge pages
    // directly: moving them afterwards copies the whole array again (single adds into 300k x 512:
    // 713-783 us against 544-558 us).
    const bool large = n >= first;
    if (!large) {
        const size_t slots = id_map_.slots();
        if (sq_bits_) detail::reserve_huge(codes_, slots * code_bytes_);
        else detail::reserve_huge(data_, slots * dim_);
        detail::reserve_huge(level0_, slots * (M0_ + 1));
    }

    if (sq_bits_) {
        codes_.resize(id_map_.slots() * code_bytes_);
        detail::parallel_for(n, [&](size_t i) {
            quant_.encode(vecs.data() + i * dim_, codes_.data() + (first + i) * code_bytes_);
        });
    } else {
        data_.insert(data_.end(), vecs.begin(), vecs.end());
    }
    level0_.resize(id_map_.slots() * (M0_ + 1), 0);
    upper_.resize(id_map_.slots());
    levels_.resize(id_map_.slots(), 0);
    update_norms(first);

    build(first, n);
    if (large) move_to_huge_pages();
}

void HNSWIndex::move_to_huge_pages() {
    detail::use_huge_pages(data_.data(), data_.capacity() * sizeof(float));
    detail::use_huge_pages(codes_.data(), codes_.capacity());
    detail::use_huge_pages(level0_.data(), level0_.capacity() * sizeof(uint32_t));
}

void HNSWIndex::update_norms(uint32_t first) {
    if (metric_ != Metric::InnerProduct) return;
    sqnorm_.resize(id_map_.slots());
    vector<float> buf;
    for (uint32_t slot = first; slot < id_map_.slots(); ++slot) {
        const float* v = vector_of(slot, buf);
        sqnorm_[slot] = inner_product(v, v, dim_);
        max_sqnorm_ = std::max(max_sqnorm_, sqnorm_[slot]);
    }
}

vector<Neighbor> HNSWIndex::query_impl(span<const float> vec, size_t k, const detail::SlotFilter* filter) const {
    assert(vec.size() == dim_);
    if (max_level_ < 0 || k == 0) return {};

    // A filtered beam of ef keeps only allowed nodes, so it ends up nearer the
    // true neighbors than an unfiltered one: on SIFT1M at ef 64, recall 0.998
    // with 10% allowed against 0.953 unfiltered, at 6x the cost. Scaling the
    // beam by cbrt(s) for a fraction s allowed keeps recall at about the
    // unfiltered level (#153). sqrt(s), the first choice (#89), was enough on
    // SIFT1M but not on 768-d arxiv-nomic, where at ef 32 it cut the beam to k
    // at 10% allowed and recall fell to 0.94 (0.958 unfiltered); cbrt(s) gave
    // 0.958-0.965 there for 5-10%, and on SIFT1M costs up to 1.4x sqrt's time.
    size_t ef = std::max(ef_search_, k);
    const bool scaled = filter && filter_ef_scaling_ && slots() > 0;
    if (scaled)
        ef = std::max(k, static_cast<size_t>(std::lround(double(ef) * std::cbrt(double(filter->count) / double(slots())))));

    // With a fraction s of the vectors allowed, the beam passes about 1/s nodes
    // per result it keeps, so a search costs about D / s distances (D: the
    // unfiltered cost, ~ef * M), while scoring the allowed vectors directly
    // costs s * slots. The two meet at count^2 = D * slots; below that, score
    // the allowed vectors directly, which is also exact. Unscaled, the measured
    // crossover on SIFT1M (ef 64, M 16) was 3-5% and the rule puts it at 3.2%.
    // With the beam scaled as above, a filtered search costs about twice this
    // model at small s (the beam can't shrink below k), so the cutoff doubles
    // D: the measured crossovers were ~1.8% at ef 32, ~2% at ef 64 and ~2.5% at
    // ef 128, where count^2 <= 2 * D * slots puts them at 1.8%, 1.8% and 2.5%.
    const double graph_cost = (scaled ? 2.0 : 1.0) * double(ef) * double(M_);
    if (filter && double(filter->count) * double(filter->count) <= graph_cost * double(slots())) {
        detail::TopK top(k);
        filter->for_each([&](uint32_t slot) {
            const float dist = distance(vec.data(), slot);
            if (dist < top.threshold()) top.push(dist, id_map_.label(slot));
        });
        return top.take_sorted();
    }

    // greedy descent: the nearest node on each upper level enters the next
    uint32_t ep = entry_;
    for (int level = max_level_; level > 0; --level) ep = greedy_closest(vec.data(), ep, level, false);

    vector<Neighbor> results;
    results.reserve(k);
    for (auto [dist, slot] : search_layer(vec.data(), {&ep, 1}, ef, 0, true, false, filter)) {
        results.push_back({static_cast<size_t>(id_map_.label(slot)), dist});
        if (results.size() == k) break;
    }
    return results;
}

size_t HNSWIndex::remove(span<const int64_t> ids) { return id_map_.remove(ids); }

size_t HNSWIndex::compact() { return compact_impl(true); }

size_t HNSWIndex::compact_as_base() { return compact_impl(false); }

size_t HNSWIndex::compact_impl(bool keep_ids) {
    auto remap = id_map_.compact(keep_ids);
    if (remap.size() == 0) {
        metadata_.drop_unused_strings();
        return 0;
    }
    metadata_.compact(remap);

    size_t write_slot = 0;
    for (size_t i = 0; i < remap.size(); ++i) {
        uint32_t new_slot = remap[i];
        if (remap[i] == detail::IdMap::kRemoved) continue;

        if (new_slot != i) {
            if (sq_bits_) std::copy_n(codes_.data() + i * code_bytes_, code_bytes_, codes_.data() + new_slot * code_bytes_);
            else std::copy_n(data_.data() + i * dim(), dim(), data_.data() + new_slot * dim());
        }
        ++write_slot;
    }
    if (sq_bits_) {
        codes_.resize(write_slot * code_bytes_);
        codes_.shrink_to_fit();
    } else {
        data_.resize(write_slot * dim());
        data_.shrink_to_fit();
    }

    level0_.assign(write_slot * (M0_ + 1), 0);
    upper_.assign(write_slot, {});
    levels_.assign(write_slot, 0);
    max_level_ = -1;
    entry_ = 0;
    // M from the remaining vectors, as a load of the compacted index would have it
    sqnorm_.clear();
    max_sqnorm_ = 0.0f;
    update_norms(0);

    build(0, write_slot);
    move_to_huge_pages();

    return remap.size() - id_map_.slots();
}

void HNSWIndex::save(std::ostream& out) const {
    using namespace detail;

    write_header(out, IndexKind::HNSW);
    write_pod(out, static_cast<uint64_t>(dim_));
    write_pod(out, static_cast<uint64_t>(M_));
    write_pod(out, static_cast<uint64_t>(ef_construction_));
    write_pod(out, static_cast<uint64_t>(ef_search_));
    write_pod(out, static_cast<uint64_t>(id_map_.slots()));
    write_pod(out, static_cast<int32_t>(max_level_));
    write_pod(out, entry_);

    // the generator's state, so adds after a load draw the same levels as
    // adds without the save
    write_pod(out, rng_state_);

    // storage (version 6): bits per dimension (0 = floats); with SQ, the
    // ranges (empty until trained) and codes, and data_ is then empty
    write_pod(out, static_cast<uint8_t>(sq_bits_));
    if (sq_bits_) {
        write_vec(out, quant_.vmin);
        write_vec(out, quant_.step);
        write_vec(out, codes_);
    }

    write_vec(out, data_);
    write_vec(out, levels_);
    write_vec(out, level0_);
    for (size_t slot = 0; slot < upper_.size(); ++slot)
        for (const auto& list : upper_[slot]) write_vec(out, list);
    id_map_.save(out);
    write_pod(out, static_cast<uint8_t>(metric_));
    metadata_.save(out);
}

std::unique_ptr<HNSWIndex> HNSWIndex::load_body(std::istream& in, uint32_t version) {
    using namespace detail;

    const auto dim = read_pod<uint64_t>(in);
    const auto M = read_pod<uint64_t>(in);
    const auto ef_construction = read_pod<uint64_t>(in);
    const auto ef_search = read_pod<uint64_t>(in);
    const auto slots = read_pod<uint64_t>(in);
    const auto max_level = read_pod<int32_t>(in);
    const auto entry = read_pod<uint32_t>(in);

    const auto corrupt = [](const char* what) { return std::runtime_error(std::string("corrupt file: ") + what); };
    if (dim == 0 || M < 2 || M > 4096 || ef_construction == 0 || ef_search == 0 || slots > UINT32_MAX ||
        slots > UINT64_MAX / dim)
        throw corrupt("invalid HNSWIndex shape");

    auto index = std::make_unique<HNSWIndex>(dim, M, ef_construction);
    index->set_ef_search(ef_search);

    if (version >= 5) {
        index->rng_state_ = read_pod<uint64_t>(in);
    } else {
        // version 4 stored std::mt19937's text form, which isn't portable;
        // continue from a hash of it (FNV-1a) so loading works everywhere
        const auto text = read_vec<char>(in, 1 << 16);
        uint64_t h = 0xCBF29CE484222325ull;
        for (char c : text) h = (h ^ static_cast<unsigned char>(c)) * 0x100000001B3ull;
        index->rng_state_ = h;
    }

    if (version >= 6) {
        const auto bits = read_pod<uint8_t>(in);
        if (bits != 0 && bits != 4 && bits != 8) throw corrupt("invalid HNSWIndex storage");
        if (bits) index->enable_sq(bits);
    }
    const bool sq = index->sq_bits_ != 0;
    if (sq) {
        index->quant_.vmin = read_vec<float>(in, dim);
        index->quant_.step = read_vec<float>(in, dim);
        index->codes_ = read_vec<uint8_t, detail::HugePageAllocator<uint8_t, false>>(in, slots * index->code_bytes_);
        const size_t ranges = index->quant_.vmin.size();
        if ((ranges != 0 && ranges != dim) || index->quant_.step.size() != ranges || (ranges == 0 && slots > 0) ||
            index->codes_.size() != slots * index->code_bytes_)
            throw corrupt("HNSWIndex SQ length mismatch");
    }

    index->data_ = read_vec<float, detail::HugePageAllocator<float, false>>(in, sq ? 0 : slots * dim);
    index->levels_ = read_vec<uint8_t>(in, slots);
    index->level0_ = read_vec<uint32_t, detail::HugePageAllocator<uint32_t, false>>(in, slots * (index->M0_ + 1));
    if (index->data_.size() != (sq ? 0 : slots * dim) || index->levels_.size() != slots ||
        index->level0_.size() != slots * (index->M0_ + 1))
        throw corrupt("HNSWIndex length mismatch");

    // every neighbor list: within capacity and pointing at real slots
    const auto check_list = [&](span<const uint32_t> list, size_t cap) {
        if (list.size() > cap) throw corrupt("HNSWIndex neighbor list too long");
        for (uint32_t nb : list)
            if (nb >= slots) throw corrupt("HNSWIndex neighbor out of range");
    };
    int top = -1;
    index->upper_.resize(slots);
    for (uint32_t slot = 0; slot < slots; ++slot) {
        if (index->level0_[size_t{slot} * (index->M0_ + 1)] > index->M0_) throw corrupt("HNSWIndex neighbor list too long");
        check_list(index->neighbors(slot, 0), index->M0_);
        const int level = index->levels_[slot];
        top = std::max(top, level);
        index->upper_[slot].resize(static_cast<size_t>(level));
        for (auto& list : index->upper_[slot]) {
            list = read_vec<uint32_t>(in, M);
            check_list(list, M);
        }
    }
    if (max_level != top || (slots > 0 && (entry >= slots || index->levels_[entry] != top)))
        throw corrupt("invalid HNSWIndex entry point");
    index->max_level_ = max_level;
    index->entry_ = entry;

    index->id_map_ = IdMap::load(in, slots, version);
    if (version >= 5) index->metric_ = read_metric(in);
    if (version >= 9) index->metadata_ = MetadataStore::load(in, slots);
    index->update_norms(0);
    index->move_to_huge_pages();
    return index;
}

vector<HNSWIndex::Candidate> HNSWIndex::search_layer(Probe q, span<const uint32_t> entry_points, size_t ef, int level, bool skip_deleted, bool locked,
                                                    const detail::SlotFilter* filter) const {
    // one thread-local lookup per search: through a shared library each access costs a __tls_get_addr call
    VisitedTags& visited = t_visited;
    visited.begin(slots());
    vector<uint32_t> copy;   // a locked search's snapshot of the list being expanded
    if (locked) copy.reserve(capacity(level));
    vector<uint32_t> fresh;  // the expanded node's neighbors not visited yet
    fresh.reserve(capacity(level));

    std::priority_queue<Candidate, vector<Candidate>> maxHeap;
    std::priority_queue<Candidate, vector<Candidate>, std::greater<Candidate>> minHeap;

    // a node always joins minHeap to be expanded; it joins the results
    // (maxHeap) unless it is deleted (or outside the filter) and the caller
    // skips deleted nodes. With nothing deleted and no filter there is nothing
    // to check: the deleted bits are a random read, a cache miss per node.
    const bool check = skip_deleted && (filter || id_map_.live() != id_map_.slots());
    auto admit = [&](float dist, uint32_t slot) {
        minHeap.emplace(dist, slot);
        if (check && (filter ? !filter->test(slot) : id_map_.is_deleted(slot))) return;
        maxHeap.emplace(dist, slot);
        if (maxHeap.size() > ef) maxHeap.pop();
    };

    for (uint32_t p : entry_points) {
        if (visited.visit(p)) admit(distance(q, p), p);
    }

    while (!minHeap.empty()) {
        const Candidate current = minHeap.top();
        if (maxHeap.size() >= ef && current.first > maxHeap.top().first) break;
        minHeap.pop();

        // the node expanded after this one is likely the new top: start loading its list now
        if (level == 0 && !minHeap.empty()) __builtin_prefetch(level0_.data() + size_t{minHeap.top().second} * (M0_ + 1));

        span<const uint32_t> list;
        if (locked) {
            // another thread may rewrite the list: copy it under its lock, then
            // compute distances with the lock released
            std::lock_guard<std::mutex> guard(lock_for(current.second));
            const span<const uint32_t> shared = neighbors(current.second, level);
            copy.assign(shared.begin(), shared.end());
            list = copy;
        } else {
            list = neighbors(current.second, level);
        }

        // first pass: find the unvisited neighbors; second pass: compute distances, add
        // those that beat the worst result (or fill the results). How to prefetch their
        // vectors depends on the CPU (SIFT1M, M=16, ef 40 / 200, one thread). An Apple M3
        // keeps many misses in flight, so every line of every neighbor is requested up
        // front: 41 / 150 us, against 75 / 284 us for the x86 way. An AMD EPYC (Zen 4)
        // drops part of that burst; requesting only the first line of the next neighbor
        // while computing this one, as hnswlib does, took 121 / 454 us to 108 / 405 us.
#if defined(__x86_64__) || defined(_M_X64)
        constexpr bool burst = false;
#else
        constexpr bool burst = true;
#endif
        fresh.clear();
        for (uint32_t n : list) {
            if (visited.visit(n)) {
                fresh.push_back(n);
                if (burst) prefetch_vector(n);
            }
        }
        for (size_t i = 0; i < fresh.size(); ++i) {
            const uint32_t n = fresh[i];
            if (!burst && i + 1 < fresh.size()) __builtin_prefetch(stored(fresh[i + 1]));
            const float dist = distance(q, n);
            if (maxHeap.size() >= ef && dist >= maxHeap.top().first) continue;
            // admit() written out: on this, the hottest path, the compiler kept the lambda as a call
            minHeap.emplace(dist, n);
            if (check && (filter ? !filter->test(n) : id_map_.is_deleted(n))) continue;
            maxHeap.emplace(dist, n);
            if (maxHeap.size() > ef) maxHeap.pop();
        }
    }

    // maxHeap pops worst first, so fill from the back
    vector<Candidate> res(maxHeap.size());
    for (size_t i = res.size(); i-- > 0;) {
        res[i] = maxHeap.top();
        maxHeap.pop();
    }

    return res;
}

uint32_t HNSWIndex::greedy_closest(Probe q, uint32_t ep, int level, bool locked) const {
    float best = distance(q, ep);
    vector<uint32_t> copy;
    for (bool moved = true; moved;) {
        moved = false;
        span<const uint32_t> list;
        if (locked) {
            std::lock_guard<std::mutex> guard(lock_for(ep));
            const span<const uint32_t> shared = neighbors(ep, level);
            copy.assign(shared.begin(), shared.end());
            list = copy;
        } else {
            list = neighbors(ep, level);
        }

        for (uint32_t n : list) prefetch_vector(n);
        const uint32_t from = ep;
        for (uint32_t n : list) {
            const float d = distance(q, n);
            if (d < best) {
                best = d;
                ep = n;
            }
        }
        moved = ep != from;
    }
    return ep;
}

vector<uint32_t> HNSWIndex::select_neighbors(vector<Candidate> candidates, size_t max_neighbors) const {
    std::sort(candidates.begin(), candidates.end());

    vector<uint32_t> res;
    res.reserve(max_neighbors);
    vector<float> buf;
    for (auto& c : candidates) { 
        if (res.size() == max_neighbors) break;
        const Probe cv = probe_of(c.second, buf);
        bool keep = true;
        // strictly closer, as in the HNSW paper and hnswlib: with <=, a node
        // whose exact duplicate was kept would drop every other candidate (each
        // is exactly as far from the duplicate as from the node) and keep only
        // that one link (nytimes-256: 23% duplicates, recall@10 0.958 -> 0.972
        // at M 32, ef 800)
        for (uint32_t r : res) {
            if (distance(cv, r) < c.first) { keep = false; break; }
        }
        if (keep) res.emplace_back(c.second);
    }

    return res;
}

void HNSWIndex::build(uint32_t first, size_t n) {
    // levels are drawn here, in slot order, so a seed fixes them however the
    // inserts below are spread over threads
    for (size_t i = 0; i < n; ++i) {
        const int level = random_level();
        levels_[first + i] = static_cast<uint8_t>(level);
        upper_[first + i].resize(static_cast<size_t>(level));
    }

    // a small graph is built serially: vectors inserted at the same moment
    // cannot see each other, which costs recall while there are few nodes
    size_t done = 0;
    for (; done < n && first + done < kSerialBuild; ++done) insert(first + static_cast<uint32_t>(done));
    detail::parallel_for(n - done, [&](size_t i) { insert(first + static_cast<uint32_t>(done + i)); });
}

void HNSWIndex::insert(uint32_t slot) {
    const int level = levels_[slot];

    // read the entry point; a node that raises the top level keeps the lock for
    // its whole insert, so two threads never raise it at once (rare: ~1 in M^level)
    std::unique_lock<std::mutex> top(top_lock_);
    const int top_level = max_level_;
    uint32_t ep = entry_;
    if (top_level < 0) {   // first node
        entry_ = slot;
        max_level_ = level;
        return;
    }
    if (level <= top_level) top.unlock();

    // descend greedily to the new node's top level, then pick its neighbors on
    // each level from there down, searching with ef_construction
    vector<float> buf;
    const Probe q = probe_of(slot, buf);
    for (int l = top_level; l > level; --l) ep = greedy_closest(q, ep, l, true);

    const int link_top = std::min(level, top_level);
    vector<vector<uint32_t>> chosen(static_cast<size_t>(link_top) + 1);
    vector<uint32_t> entry_points{ep};
    for (int l = link_top; l >= 0; --l) {
        const vector<Candidate> found = search_layer(q, entry_points, ef_construction_, l, false, true);
        chosen[static_cast<size_t>(l)] = select_neighbors(found, M_);
        entry_points.clear();
        for (const Candidate& c : found) entry_points.push_back(c.second);
    }

    // Link bottom-up. Another insert can reach this node on a level only once
    // that level is linked, and then descends from it to the levels below: linked
    // top-down, a thread paused between levels left nodes whose level-0 search
    // started here with no neighbors and linked them to this node alone.
    // Each level's search reads only that level's lists, so a serial build is
    // unchanged.
    for (int l = 0; l <= link_top; ++l) {
        const vector<uint32_t>& nbs = chosen[static_cast<size_t>(l)];
        set_own_neighbors(slot, l, nbs);
        for (uint32_t nb : nbs) add_link(nb, slot, l);
    }

    if (level > top_level) {   // still holding top_lock_
        max_level_ = level;
        entry_ = slot;
    }
}

void HNSWIndex::add_link(uint32_t node, uint32_t new_neighbor, int level) {
    std::lock_guard<std::mutex> guard(lock_for(node));
    const span<const uint32_t> current = neighbors(node, level);
    vector<uint32_t> list(current.begin(), current.end());
    if (list.size() < capacity(level)) {
        list.push_back(new_neighbor);
        set_neighbors(node, level, list);
        return;
    }

    // full: keep the best capacity(level) of the old neighbors plus the new one
    vector<float> buf;
    const Probe base = probe_of(node, buf);
    vector<Candidate> candidates;
    candidates.reserve(list.size() + 1);
    for (uint32_t nb : list) candidates.emplace_back(distance(base, nb), nb);
    candidates.emplace_back(distance(base, new_neighbor), new_neighbor);
    set_neighbors(node, level, select_neighbors(std::move(candidates), capacity(level)));
}

void HNSWIndex::set_own_neighbors(uint32_t slot, int level, const vector<uint32_t>& chosen) {
    std::lock_guard<std::mutex> guard(lock_for(slot));
    const span<const uint32_t> existing = neighbors(slot, level);
    if (existing.empty()) {
        set_neighbors(slot, level, chosen);
        return;
    }

    // other threads already linked into this level (they reached the node
    // through a level above): keep their links, add ours, re-select if over
    vector<uint32_t> merged(existing.begin(), existing.end());
    for (uint32_t nb : chosen)
        if (std::find(merged.begin(), merged.end(), nb) == merged.end()) merged.push_back(nb);
    if (merged.size() <= capacity(level)) {
        set_neighbors(slot, level, merged);
        return;
    }
    vector<float> buf;
    const Probe base = probe_of(slot, buf);
    vector<Candidate> candidates;
    candidates.reserve(merged.size());
    for (uint32_t nb : merged) candidates.emplace_back(distance(base, nb), nb);
    set_neighbors(slot, level, select_neighbors(std::move(candidates), capacity(level)));
}

int HNSWIndex::random_level() {
    // u from the raw 32-bit draw, so the same seed gives the same levels on every platform
    const double u = (static_cast<double>(next_random()) + 1.0) / 4294967296.0;
    return std::min(static_cast<int>(-std::log(u) * level_mult_), 255);
}

span<const uint32_t> HNSWIndex::neighbors(uint32_t slot, int level) const {
    if (level == 0) {
        const uint32_t* row = level0_.data() + size_t{slot} * (M0_ + 1);
        return {row + 1, row[0]};
    }
    return upper_[slot][static_cast<size_t>(level - 1)];
}

void HNSWIndex::set_neighbors(uint32_t slot, int level, span<const uint32_t> list) {
    assert(list.size() <= capacity(level));
    if (level == 0) {
        uint32_t* row = level0_.data() + size_t{slot} * (M0_ + 1);
        row[0] = static_cast<uint32_t>(list.size());
        std::copy(list.begin(), list.end(), row + 1);
        return;
    }
    upper_[slot][static_cast<size_t>(level - 1)].assign(list.begin(), list.end());
}

float HNSWIndex::distance(Probe q, uint32_t slot) const {
    if (metric_ == Metric::InnerProduct) {
        const float dot = sq_bits_ ? quant_.inner_product(q.v, codes_.data() + size_t{slot} * code_bytes_)
                                   : inner_product(q.v, data_.data() + size_t{slot} * dim_, dim_);
        return -(dot + (q.extra != 0.0f ? q.extra * extra(slot) : 0.0f));
    }
    if (sq_bits_) return quant_.distance(q.v, codes_.data() + size_t{slot} * code_bytes_);
    return l2_distance(q.v, data_.data() + size_t{slot} * dim_, dim_);
}

const float* HNSWIndex::vector_of(uint32_t slot, vector<float>& buf) const {
    if (!sq_bits_) return data_.data() + size_t{slot} * dim_;
    buf.resize(dim_);
    quant_.decode(codes_.data() + size_t{slot} * code_bytes_, buf.data());
    return buf.data();
}

} // namespace vecengine
