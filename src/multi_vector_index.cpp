#include "vecengine/multi_vector_index.hpp"
#include "vecengine/distance.hpp"
#include "vecengine/flat_index.hpp"
#include "vecengine/hnsw_index.hpp"
#include "vecengine/ivf_index.hpp"
#include "vecengine/refine_index.hpp"
#include "parallel.hpp"
#include "serialize.hpp"
#include "topk.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace vecengine {

namespace {

// k * factor, saturating instead of overflowing.
size_t times(size_t k, size_t factor) {
    return k > std::numeric_limits<size_t>::max() / factor ? std::numeric_limits<size_t>::max() : k * factor;
}

// Each count >= 1 and their sum * dim == floats; returns the sum.
size_t check_counts(span<const uint32_t> counts, size_t floats, size_t dim, const char* what) {
    size_t total = 0;
    for (uint32_t c : counts) {
        if (c == 0) throw std::invalid_argument(std::string("every ") + what + " needs at least one token vector");
        total += c;
    }
    if (floats != total * dim)
        throw std::invalid_argument(std::string("the token vectors (") + std::to_string(floats / std::max<size_t>(dim, 1)) +
                                    ") don't add up to the " + what + " token counts (" + std::to_string(total) + ")");
    return total;
}

} // namespace

MultiVectorIndex::MultiVectorIndex(DenseIndex& tokens, size_t token_k, size_t k_factor, bool custom_ids)
    : tokens_(tokens), token_k_(token_k), k_factor_(k_factor), store_(tokens.dim()), id_map_(custom_ids) {
    if (tokens.slots() != 0) throw std::invalid_argument("the token index must be empty");
    if (!tokens.ids_are_slots())
        throw std::invalid_argument("the token index must not use custom ids; give the MultiVectorIndex custom_ids instead");
    if (tokens.wrapped()) throw std::invalid_argument("the token index must not already be wrapped by another index");
    if (tokens.journal()) throw std::invalid_argument("the token index must not be persisted; persist the MultiVectorIndex");
    if (dynamic_cast<const RefineIndex*>(&tokens))
        throw std::invalid_argument("the token index must not be a RefineIndex: a MultiVectorIndex already re-scores exactly");
    if (tokens.metric() == Metric::L2)
        throw std::invalid_argument("MaxSim scores by inner product: the token index needs metric InnerProduct or Cosine");
    if (token_k == 0) throw std::invalid_argument("token_k must be >= 1");
    if (k_factor == 0) throw std::invalid_argument("k_factor must be >= 1");
    tokens.wrapped_ = true;
}

MultiVectorIndex::MultiVectorIndex(std::unique_ptr<DenseIndex> tokens, size_t token_k, size_t k_factor)
    : owned_tokens_(std::move(tokens)), tokens_(*owned_tokens_), token_k_(token_k), k_factor_(k_factor),
      store_(tokens_.dim()) {
    tokens_.wrapped_ = true;
}

MultiVectorIndex::~MultiVectorIndex() { tokens_.wrapped_ = false; }

void MultiVectorIndex::set_token_k(size_t token_k) {
    if (token_k == 0) throw std::invalid_argument("token_k must be >= 1");
    token_k_ = token_k;
}

void MultiVectorIndex::set_k_factor(size_t k_factor) {
    if (k_factor == 0) throw std::invalid_argument("k_factor must be >= 1");
    k_factor_ = k_factor;
}

vector<int64_t> MultiVectorIndex::add_batch(span<const float> vecs, span<const uint32_t> counts, const int64_t* ids,
                                            const Metadata& metadata) {
    // check everything before changing anything, so a throw adds nothing
    const size_t n = counts.size();
    const size_t total = check_counts(counts, vecs.size(), dim(), "document");
    if (total > size_t{UINT32_MAX} - first_token_.back())
        throw std::invalid_argument("a MultiVectorIndex holds at most 2^32 - 1 token vectors");
    id_map_.check(n, ids);
    metadata_.check(n, metadata);
    detail::FloatRows unit;
    if (metric() == Metric::Cosine) unit = tokens_.normalize_rows(vecs, total);
    const span<const float> prepared = unit.empty() ? vecs : span<const float>(unit);

    // the token index can still refuse (an untrained IVFIndex), but before it changes anything
    const size_t first = slots();
    tokens_.add_batch_impl(prepared, total, nullptr);
    if (!tokens_.stores_vectors()) store_.append(prepared);
    for (uint32_t c : counts) first_token_.push_back(first_token_.back() + c);
    id_map_.add(n, ids);
    metadata_.append(first, n, metadata);

    vector<int64_t> added(n);
    for (size_t i = 0; i < n; ++i) added[i] = id_map_.label(static_cast<uint32_t>(first + i));
    return added;
}

uint32_t MultiVectorIndex::doc_of(uint32_t token) const noexcept {
    return static_cast<uint32_t>(std::upper_bound(first_token_.begin(), first_token_.end(), token) - first_token_.begin() - 1);
}

float MultiVectorIndex::maxsim(const float* q, size_t nq, uint32_t doc) const noexcept {
    const size_t d = dim();
    thread_local vector<float> best;
    best.assign(nq, -std::numeric_limits<float>::infinity());
    // one token row at a time against every query token, so each row is read from memory once
    for (uint32_t t = first_token_[doc]; t < first_token_[doc + 1]; ++t) {
        const float* row = token_row(t);
        for (size_t i = 0; i < nq; ++i) best[i] = std::max(best[i], inner_product(q + i * d, row, d));
    }
    float sum = 0.0f;
    for (float b : best) sum += b;
    return sum;
}

vector<Neighbor> MultiVectorIndex::score_all(const float* q, size_t nq, size_t k, const detail::SlotFilter& filter) const {
    detail::TopK top(k);
    filter.for_each([&](uint32_t doc) {
        const float dist = -maxsim(q, nq, doc);
        if (dist < top.threshold()) top.push(dist, static_cast<size_t>(id_map_.label(doc)));
    });
    return top.take_sorted();
}

vector<Neighbor> MultiVectorIndex::rerank(const float* q, size_t nq, const vector<Neighbor>* hits, size_t k) const {
    // the token index's *_impl distances: -(a . b), or squared L2 between unit vectors (2 - 2 cos)
    const bool cosine = metric() == Metric::Cosine;
    auto sim = [cosine](float dist) { return cosine ? 1.0f - 0.5f * dist : -dist; };

    // step 2: each candidate document's best fetched similarity per query token, -inf where it had none
    constexpr float kNone = -std::numeric_limits<float>::infinity();
    std::unordered_map<uint32_t, uint32_t> row_of;  // document slot -> row of best
    vector<uint32_t> docs;
    vector<float> best;
    vector<float> floor(nq, 0.0f);
    for (size_t i = 0; i < nq; ++i) {
        for (const Neighbor& h : hits[i]) {
            const uint32_t doc = doc_of(static_cast<uint32_t>(h.index));
            const auto [it, added] = row_of.try_emplace(doc, static_cast<uint32_t>(docs.size()));
            if (added) {
                docs.push_back(doc);
                best.resize(best.size() + nq, kNone);
            }
            float& b = best[size_t{it->second} * nq + i];
            b = std::max(b, sim(h.distance));
        }
        if (!hits[i].empty()) floor[i] = sim(hits[i].back().distance);
    }
    vector<std::pair<float, uint32_t>> estimates(docs.size());
    for (size_t c = 0; c < docs.size(); ++c) {
        float sum = 0.0f;
        for (size_t i = 0; i < nq; ++i) sum += best[c * nq + i] == kNone ? floor[i] : best[c * nq + i];
        estimates[c] = {-sum, docs[c]};
    }

    // step 3: exact MaxSim for the best estimates
    const size_t keep = std::min(times(k, k_factor_), estimates.size());
    std::nth_element(estimates.begin(), estimates.begin() + keep, estimates.end());
    detail::TopK top(k);
    for (size_t c = 0; c < keep; ++c) {
        const uint32_t doc = estimates[c].second;
        const float dist = -maxsim(q, nq, doc);
        if (dist < top.threshold()) top.push(dist, static_cast<size_t>(id_map_.label(doc)));
    }
    return top.take_sorted();
}

vector<vector<Neighbor>> MultiVectorIndex::search(span<const float> queries, span<const uint32_t> counts, size_t k,
                                                  const detail::SlotFilter* filter) const {
    const size_t n = counts.size();
    const size_t total = check_counts(counts, queries.size(), dim(), "query");
    vector<vector<Neighbor>> results(n);
    const size_t allowed = filter ? filter->count : id_map_.live();
    if (k == 0 || n == 0 || allowed == 0) return results;

    detail::FloatRows unit;
    if (metric() == Metric::Cosine) unit = tokens_.normalize_rows(queries, total);
    const float* prepared = unit.empty() ? queries.data() : unit.data();
    vector<size_t> first(n + 1, 0);
    for (size_t q = 0; q < n; ++q) first[q + 1] = first[q] + counts[q];
    const size_t d = dim();

    // few enough allowed documents to score them all exactly, as step 3 would score that many anyway
    if (filter && filter->count <= times(k, k_factor_)) {
        detail::parallel_for(n, [&](size_t q) { results[q] = score_all(prepared + first[q] * d, counts[q], k, *filter); });
        return results;
    }

    // step 1: the allowed documents' tokens, then every query token of the batch in one call
    detail::SlotFilter token_filter;
    if (filter) {
        token_filter.words.assign((first_token_.back() + 63) / 64, 0);
        filter->for_each([&](uint32_t doc) {
            for (uint32_t t = first_token_[doc]; t < first_token_[doc + 1]; ++t)
                token_filter.words[t >> 6] |= uint64_t{1} << (t & 63);
            token_filter.count += first_token_[doc + 1] - first_token_[doc];
        });
    }
    const size_t fetch = std::min(token_k_, filter ? token_filter.count : tokens_.size());
    const auto hits = tokens_.query_batch_impl({prepared, total * d}, total, fetch, filter ? &token_filter : nullptr);

    detail::parallel_for(n, [&](size_t q) { results[q] = rerank(prepared + first[q] * d, counts[q], &hits[first[q]], k); });
    return results;
}

vector<vector<Neighbor>> MultiVectorIndex::query_batch(span<const float> queries, span<const uint32_t> counts, size_t k) const {
    return search(queries, counts, k, nullptr);
}

vector<vector<Neighbor>> MultiVectorIndex::query_batch(span<const float> queries, span<const uint32_t> counts, size_t k,
                                                       span<const int64_t> allowed) const {
    const detail::SlotFilter filter = id_map_.filter(allowed);
    return search(queries, counts, k, &filter);
}

vector<vector<Neighbor>> MultiVectorIndex::query_batch(span<const float> queries, span<const uint32_t> counts, size_t k,
                                                       const Expr& where) const {
    const detail::SlotFilter filter = where_filter(where, nullptr);
    return search(queries, counts, k, &filter);
}

vector<vector<Neighbor>> MultiVectorIndex::query_batch(span<const float> queries, span<const uint32_t> counts, size_t k,
                                                       const Expr& where, span<const int64_t> allowed) const {
    const detail::SlotFilter filter = where_filter(where, &allowed);
    return search(queries, counts, k, &filter);
}

size_t MultiVectorIndex::remove(span<const int64_t> ids) {
    vector<uint32_t> slots;
    const size_t removed = id_map_.remove(ids, &slots);
    vector<int64_t> token_ids;
    for (uint32_t doc : slots)
        for (uint32_t t = first_token_[doc]; t < first_token_[doc + 1]; ++t) token_ids.push_back(t);
    tokens_.remove(token_ids);
    return removed;
}

size_t MultiVectorIndex::compact() {
    const vector<uint32_t> remap = id_map_.compact(true);
    if (remap.empty()) {
        metadata_.drop_unused_strings();
        return 0;
    }
    // the token index drops exactly the deleted documents' tokens, in order, so this is its remap too
    vector<uint32_t> token_remap(first_token_.back(), detail::IdMap::kRemoved);
    vector<uint32_t> first{0};
    uint32_t next = 0;
    for (size_t doc = 0; doc < remap.size(); ++doc) {
        if (remap[doc] == detail::IdMap::kRemoved) continue;
        for (uint32_t t = first_token_[doc]; t < first_token_[doc + 1]; ++t) token_remap[t] = next++;
        first.push_back(next);
    }
    tokens_.compact_as_base();
    if (!tokens_.stores_vectors()) store_.compact(token_remap, next);
    first_token_ = std::move(first);
    metadata_.compact(remap);
    return remap.size() - id_map_.slots();
}

void MultiVectorIndex::save(std::ostream& out) const {
    using namespace detail;
    write_header(out, IndexKind::MultiVector);
    write_pod(out, static_cast<uint64_t>(token_k_));
    write_pod(out, static_cast<uint64_t>(k_factor_));
    write_pod(out, static_cast<uint64_t>(id_map_.slots()));
    tokens_.save(out);
    write_vec(out, first_token_);
    const bool own = !tokens_.stores_vectors();
    write_pod(out, static_cast<uint8_t>(own));
    if (own) store_.save(out);
    id_map_.save(out);
    metadata_.save(out);
}

std::unique_ptr<MultiVectorIndex> MultiVectorIndex::load_body(std::istream& in, uint32_t version,
                                                              const detail::LoadContext* ctx) {
    using namespace detail;
    const auto token_k = read_pod<uint64_t>(in);
    const auto k_factor = read_pod<uint64_t>(in);
    const auto count = read_pod<uint64_t>(in);
    if (token_k == 0 || k_factor == 0 || count >= UINT32_MAX)
        throw std::runtime_error("corrupt file: invalid MultiVectorIndex settings");

    const Header header = read_header(in);
    if (header.version != version)
        throw std::runtime_error("corrupt file: MultiVectorIndex parts have a different format version");
    std::unique_ptr<DenseIndex> tokens;
    switch (header.kind) {
        case IndexKind::Flat: tokens = FlatIndex::load_body(in, version); break;
        case IndexKind::IVF: tokens = IVFIndex::load_body(in, version, ctx); break;
        case IndexKind::HNSW: tokens = HNSWIndex::load_body(in, version); break;
        default: throw std::runtime_error("corrupt file: a MultiVectorIndex's token index must be Flat, IVF or HNSW");
    }
    if (!tokens->ids_are_slots() || tokens->metric() == Metric::L2)
        throw std::runtime_error("corrupt file: invalid MultiVectorIndex token index");

    vector<uint32_t> first = read_vec<uint32_t>(in, count + 1);
    bool ordered = first.size() == count + 1 && first[0] == 0 && first.back() == tokens->slots();
    for (size_t d = 0; ordered && d < count; ++d) ordered = first[d] < first[d + 1];
    if (!ordered) throw std::runtime_error("corrupt file: invalid MultiVectorIndex token ranges");

    const auto own = read_pod<uint8_t>(in);
    if (own != static_cast<uint8_t>(!tokens->stores_vectors()))
        throw std::runtime_error("corrupt file: MultiVectorIndex token storage doesn't match its token index");
    const size_t token_k_value = token_k, k_factor_value = k_factor;
    auto index = std::unique_ptr<MultiVectorIndex>(new MultiVectorIndex(std::move(tokens), token_k_value, k_factor_value));
    if (own) index->store_ = VectorStore::load(in, version, first.back(), index->dim(), ctx);
    index->first_token_ = std::move(first);
    index->id_map_ = IdMap::load(in, count, version);
    index->metadata_ = MetadataStore::load(in, count);
    return index;
}

} // namespace vecengine
