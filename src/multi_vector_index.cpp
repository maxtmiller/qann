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

#ifdef VECENGINE_USE_BLAS
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

namespace vecengine {

namespace {

// k * factor, saturating instead of overflowing.
size_t times(size_t k, size_t factor) {
    return k > std::numeric_limits<size_t>::max() / factor ? std::numeric_limits<size_t>::max() : k * factor;
}

// Whether exact scoring may call sgemm from parallel_for workers: not with a multi-threaded
// OpenBLAS, which can't be told to stay on the calling thread for one call. Accelerate and
// single-threaded BLAS builds may.
bool sgemm_in_workers() {
#if defined(VECENGINE_USE_BLAS) && defined(OPENBLAS_VERSION)
    return openblas_get_num_threads() == 1;
#else
    return true;
#endif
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
    : tokens_(tokens), ivf_(dynamic_cast<IVFIndex*>(&tokens)), token_k_(token_k), k_factor_(k_factor), store_(tokens.dim()),
      id_map_(custom_ids) {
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
    : owned_tokens_(std::move(tokens)), tokens_(*owned_tokens_), ivf_(dynamic_cast<IVFIndex*>(&tokens_)), token_k_(token_k),
      k_factor_(k_factor),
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

void MultiVectorIndex::enable_sq(int bits) {
    if (bits != 4 && bits != 8) throw std::invalid_argument("bits must be 4 or 8");
    if (slots() > 0 || trained()) throw std::logic_error("enable_sq must be called before train() and any add");
    if (tokens_.stores_vectors())
        throw std::invalid_argument("the token index stores the token vectors as floats already; enable PQ or SQ on it "
                                    "first, or leave the MultiVectorIndex reading them from it");
    sq_bits_ = bits;
    sq_.bits = bits;
}

void MultiVectorIndex::train(span<const float> vectors, size_t num_vectors) {
    if (!sq_bits_) throw std::logic_error("train() is only needed with enable_sq()");
    if (slots() > 0) throw std::logic_error("train() cannot be called after add()");
    if (trained()) throw std::logic_error("train() has already been called");
    if (num_vectors == 0) throw std::invalid_argument("training set must not be empty");
    if (vectors.size() != num_vectors * dim()) throw std::invalid_argument("training vectors must be num_vectors * dim floats");
    // learn the ranges of the same unit vectors that adds will store
    if (metric() == Metric::Cosine) sq_.train(tokens_.normalize_rows(vectors, num_vectors), num_vectors, dim());
    else sq_.train(vectors, num_vectors, dim());
}

vector<int64_t> MultiVectorIndex::add_batch(span<const float> vecs, span<const uint32_t> counts, const int64_t* ids,
                                            const Metadata& metadata) {
    // check everything before changing anything, so a throw adds nothing
    const size_t n = counts.size();
    const size_t total = check_counts(counts, vecs.size(), dim(), "document");
    if (total > size_t{UINT32_MAX} - first_token_.back())
        throw std::invalid_argument("a MultiVectorIndex holds at most 2^32 - 1 token vectors");
    if (sq_bits_ && !trained()) throw std::logic_error("enable_sq() needs train() before the first add");
    id_map_.check(n, ids);
    metadata_.check(n, metadata);
    detail::FloatRows unit;
    if (metric() == Metric::Cosine) unit = tokens_.normalize_rows(vecs, total);
    const span<const float> prepared = unit.empty() ? vecs : span<const float>(unit);

    // the token index can still refuse (an untrained IVFIndex), but before it changes anything
    const size_t first = slots();
    if (ivf_) {
        vector<uint32_t> lists(total);
        ivf_->add_batch_impl(prepared, total, nullptr, lists.data());
        token_list_.insert(token_list_.end(), lists.begin(), lists.end());   // nlist <= 65535, so they fit
    } else {
        tokens_.add_batch_impl(prepared, total, nullptr);
    }
    if (sq_bits_) {
        const size_t bytes = sq_.code_bytes(), before = codes_.size();
        codes_.resize(before + total * bytes);
        detail::parallel_for(total, [&](size_t t) { sq_.encode(prepared.data() + t * dim(), codes_.data() + before + t * bytes); });
    } else if (!tokens_.stores_vectors()) {
        store_.append(prepared);
    }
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

float MultiVectorIndex::maxsim(const float* q, size_t nq, uint32_t doc, bool blas) const noexcept {
    const size_t d = dim();
#ifdef VECENGINE_USE_BLAS
    // every query token against every document token in one sgemm, then a max per query token.
    // The rows are used in place when they are consecutive in memory, else decoded or copied
    // into one block first.
    if (blas) {
    const uint32_t first = first_token_[doc];
    const size_t nt = first_token_[doc + 1] - first;
    thread_local vector<float> rows, sims;
    const float* block;
    if (sq_bits_) {
        rows.resize(nt * d);
        for (size_t t = 0; t < nt; ++t) sq_.decode(codes_.data() + (first + t) * sq_.code_bytes(), rows.data() + t * d);
        block = rows.data();
    } else {
        block = token_row(first);
        bool consecutive = true;
        for (size_t t = 1; t < nt && consecutive; ++t) consecutive = token_row(static_cast<uint32_t>(first + t)) == block + t * d;
        if (!consecutive) {
            rows.resize(nt * d);
            for (size_t t = 0; t < nt; ++t) std::copy_n(token_row(static_cast<uint32_t>(first + t)), d, rows.data() + t * d);
            block = rows.data();
        }
    }
    sims.resize(nq * nt);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(nq), static_cast<int>(nt), static_cast<int>(d),
                1.0f, q, static_cast<int>(d), block, static_cast<int>(d), 0.0f, sims.data(), static_cast<int>(nt));
    float sum = 0.0f;
    for (size_t i = 0; i < nq; ++i) sum += *std::max_element(sims.data() + i * nt, sims.data() + (i + 1) * nt);
    return sum;
    }
#else
    (void)blas;
#endif
    thread_local vector<float> best, decoded;
    best.assign(nq, -std::numeric_limits<float>::infinity());
    if (sq_bits_) decoded.resize(d);
    // one token row at a time against every query token, so each row is read (and decoded) once
    for (uint32_t t = first_token_[doc]; t < first_token_[doc + 1]; ++t) {
        const float* row;
        if (sq_bits_) {
            sq_.decode(codes_.data() + size_t{t} * sq_.code_bytes(), decoded.data());
            row = decoded.data();
        } else {
            row = token_row(t);
        }
        for (size_t i = 0; i < nq; ++i) best[i] = std::max(best[i], inner_product(q + i * d, row, d));
    }
    float sum = 0.0f;
    for (float b : best) sum += b;
    return sum;
}

vector<Neighbor> MultiVectorIndex::score_all(const float* q, size_t nq, size_t k, const detail::SlotFilter& filter,
                                             bool blas) const {
    detail::TopK top(k);
    filter.for_each([&](uint32_t doc) {
        const float dist = -maxsim(q, nq, doc, blas);
        if (dist < top.threshold()) top.push(dist, static_cast<size_t>(id_map_.label(doc)));
    });
    return top.take_sorted();
}

void MultiVectorIndex::centroid_sims(const float* q, size_t ntok, float* out) const {
    const size_t d = dim(), nlist = ivf_->nlist_;
    vector<float> rot;
    if (ivf_->rotate_) {
        rot = ivf_->rotated({q, ntok * d}, ntok);
        q = rot.data();
    }
    const float* centroids = ivf_->coarse_centroids_.data();
#ifdef VECENGINE_USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(nlist), static_cast<int>(ntok), static_cast<int>(d),
                1.0f, centroids, static_cast<int>(d), q, static_cast<int>(d), 0.0f, out, static_cast<int>(ntok));
#else
    detail::parallel_for(nlist, [&](size_t c) {
        for (size_t j = 0; j < ntok; ++j) out[c * ntok + j] = inner_product(centroids + c * d, q + j * d, d);
    });
#endif
}

vector<Neighbor> MultiVectorIndex::rerank(const float* q, size_t nq, const vector<Neighbor>* hits, size_t k,
                                          bool blas, const float* csims, size_t stride) const {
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
    if (csims) {
        // centroid interaction: on FiQA (ColBERTv2, 8.2M tokens) recall@10 at the defaults went from
        // 0.684 with the imputed estimate to 0.915, as the imputed one ranked true documents too low
        // to be re-scored. It reads one centroid row per token instead of one 128-d dot product.
        vector<float> doc_best(nq);
        for (size_t c = 0; c < docs.size(); ++c) {
            std::fill(doc_best.begin(), doc_best.end(), kNone);
            for (uint32_t t = first_token_[docs[c]]; t < first_token_[docs[c] + 1]; ++t) {
                const float* row = csims + size_t{token_list_[t]} * stride;
                for (size_t i = 0; i < nq; ++i) doc_best[i] = std::max(doc_best[i], row[i]);
            }
            float sum = 0.0f;
            for (float b : doc_best) sum += b;
            estimates[c] = {-sum, docs[c]};
        }
    } else {
        for (size_t c = 0; c < docs.size(); ++c) {
            float sum = 0.0f;
            for (size_t i = 0; i < nq; ++i) sum += best[c * nq + i] == kNone ? floor[i] : best[c * nq + i];
            estimates[c] = {-sum, docs[c]};
        }
    }

    // step 3: exact MaxSim for the best estimates
    const size_t keep = std::min(times(k, k_factor_), estimates.size());
    std::nth_element(estimates.begin(), estimates.begin() + keep, estimates.end());
    detail::TopK top(k);
    for (size_t c = 0; c < keep; ++c) {
        const uint32_t doc = estimates[c].second;
        const float dist = -maxsim(q, nq, doc, blas);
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
    // Several queries score in parallel_for workers, where a multi-threaded OpenBLAS would start its
    // own threads inside each worker's sgemm: on a 4-core x86 VM that cut batch throughput 25%
    // below the plain kernel, while single-threaded it was 46% above it. A single query runs on the
    // calling thread, so BLAS threads have the cores to themselves.
    const bool blas = n == 1 || sgemm_in_workers();

    // few enough allowed documents to score them all exactly, as step 3 would score that many anyway
    if (filter && filter->count <= times(k, k_factor_)) {
        detail::parallel_for(n, [&](size_t q) { results[q] = score_all(prepared + first[q] * d, counts[q], k, *filter, blas); });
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

    if (!ivf_) {
        detail::parallel_for(n, [&](size_t q) {
            results[q] = rerank(prepared + first[q] * d, counts[q], &hits[first[q]], k, blas, nullptr, 0);
        });
        return results;
    }
    // Centroid similarities for a block of queries at a time, in one sgemm on this thread (so BLAS
    // threads don't nest inside parallel_for), then the block's queries in parallel.
    constexpr size_t kBlock = 16;
    vector<float> csims;
    for (size_t b = 0; b < n; b += kBlock) {
        const size_t e = std::min(n, b + kBlock), ntok = first[e] - first[b];
        csims.resize(ivf_->nlist_ * ntok);
        centroid_sims(prepared + first[b] * d, ntok, csims.data());
        detail::parallel_for(e - b, [&](size_t j) {
            const size_t q = b + j;
            results[q] = rerank(prepared + first[q] * d, counts[q], &hits[first[q]], k, blas,
                                csims.data() + (first[q] - first[b]), ntok);
        });
    }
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
    if (!token_list_.empty()) {
        for (size_t t = 0; t < token_remap.size(); ++t)
            if (token_remap[t] != detail::IdMap::kRemoved) token_list_[token_remap[t]] = token_list_[t];
        token_list_.resize(next);
        token_list_.shrink_to_fit();
    }
    tokens_.compact_as_base();
    if (sq_bits_) {
        const size_t bytes = sq_.code_bytes();
        for (size_t t = 0; t < token_remap.size(); ++t)   // new slots never pass old ones, so this moves rows down in place
            if (token_remap[t] != detail::IdMap::kRemoved && token_remap[t] != t)
                std::copy_n(codes_.data() + t * bytes, bytes, codes_.data() + size_t{token_remap[t]} * bytes);
        codes_.resize(size_t{next} * bytes);
        codes_.shrink_to_fit();
    } else if (!tokens_.stores_vectors()) {
        store_.compact(token_remap, next);
    }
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
    write_vec(out, token_list_);
    // where step 3's token vectors are: 0 the token index, 1 floats here, 2 SQ codes here
    const uint8_t storage = sq_bits_ ? 2 : tokens_.stores_vectors() ? 0 : 1;
    write_pod(out, storage);
    if (storage == 1) store_.save(out);
    if (storage == 2) {
        write_pod(out, static_cast<uint8_t>(sq_bits_));
        write_vec(out, sq_.vmin);
        write_vec(out, sq_.step);
        write_vec(out, codes_);
    }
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
    vector<uint16_t> lists = read_vec<uint16_t>(in, first.back());
    const auto* ivf = dynamic_cast<const IVFIndex*>(tokens.get());
    if (lists.size() != (ivf ? first.back() : 0) ||
        std::any_of(lists.begin(), lists.end(), [&](uint16_t l) { return l >= ivf->nlist(); }))
        throw std::runtime_error("corrupt file: invalid MultiVectorIndex token lists");

    const auto storage = read_pod<uint8_t>(in);
    if (storage > 2 || (storage == 0) != tokens->stores_vectors())
        throw std::runtime_error("corrupt file: MultiVectorIndex token storage doesn't match its token index");
    const size_t token_k_value = token_k, k_factor_value = k_factor;
    auto index = std::unique_ptr<MultiVectorIndex>(new MultiVectorIndex(std::move(tokens), token_k_value, k_factor_value));
    const size_t dim = index->dim();
    if (storage == 1) index->store_ = VectorStore::load(in, version, first.back(), dim, ctx);
    if (storage == 2) {
        const auto bits = read_pod<uint8_t>(in);
        if (bits != 4 && bits != 8) throw std::runtime_error("corrupt file: invalid MultiVectorIndex SQ bits");
        index->sq_bits_ = bits;
        index->sq_.bits = bits;
        index->sq_.vmin = read_vec<float>(in, dim);
        index->sq_.step = read_vec<float>(in, dim);
        const size_t ranges = index->sq_.vmin.size();
        if (index->sq_.step.size() != ranges || (ranges != dim && !(ranges == 0 && first.back() == 0)))
            throw std::runtime_error("corrupt file: invalid MultiVectorIndex SQ ranges");
        const uint64_t code_bytes = bits == 8 ? dim : (dim + 1) / 2;
        index->codes_ = read_vec<uint8_t>(in, uint64_t{first.back()} * code_bytes);
        if (index->codes_.size() != uint64_t{first.back()} * code_bytes)
            throw std::runtime_error("corrupt file: invalid MultiVectorIndex SQ codes");
    }
    index->first_token_ = std::move(first);
    index->token_list_ = std::move(lists);
    index->id_map_ = IdMap::load(in, count, version);
    index->metadata_ = MetadataStore::load(in, count);
    return index;
}

} // namespace vecengine
