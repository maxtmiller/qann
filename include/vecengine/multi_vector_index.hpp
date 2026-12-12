#pragma once

#include "vecengine/index.hpp"
#include "vecengine/id_map.hpp"
#include "vecengine/sq.hpp"
#include "vecengine/vector_store.hpp"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <span>
#include <vector>

namespace vecengine {

class IVFIndex;

using std::size_t;
using std::span;
using std::vector;

// Multi-vector (late interaction) retrieval, issue #61: a document is a set of
// token vectors, and its score for a query (also a set of token vectors) is
// ColBERT's MaxSim: for each query token, the best inner product with any of
// the document's tokens, summed over the query tokens.
//
// Every token vector goes into a token index (any DenseIndex but a
// RefineIndex, with Metric::InnerProduct or Metric::Cosine), held by
// reference as a HybridIndex holds its parts: the caller keeps it alive,
// trains it if it needs training, and can keep tuning it. A MultiVectorIndex
// returned by load_index() owns it instead. A query runs in three steps:
//  1. each query token fetches its token_k() nearest tokens from the token
//     index, all of a batch's query tokens in one query_batch call;
//  2. each document those tokens belong to gets an estimated MaxSim. With an
//     IVFIndex token index every token is approximated by its coarse
//     centroid, so the estimate is each query token's best centroid
//     similarity among the document's tokens, summed (PLAID's centroid
//     interaction: Santhanam et al., CIKM 2022). Otherwise it comes from the
//     fetched similarities alone, a query token that fetched none of the
//     document's tokens counting its lowest fetched similarity (missing
//     similarity imputation, XTR: Lee et al., NeurIPS 2023);
//  3. the k * k_factor() documents with the best estimates are scored with
//     exact MaxSim from their stored token vectors, and the best k returned.
//
// The token vectors for step 3 are read from the token index when it stores
// them as floats (FlatIndex, HNSWIndex without SQ), and are otherwise stored
// here: as floats, in RAM or mapped from the file it was loaded from, or with
// enable_sq() as 8- or 4-bit codes per dimension (see detail::SQ), 4x or 8x
// smaller, so step 3 scores approximately.
//
// User ids and metadata are per document and live here. The token index gets
// plain slots; a document's tokens take consecutive token slots.
class MultiVectorIndex : public IndexBase {
public:
    // tokens must be empty, use no custom ids, not be wrapped or persisted,
    // not be a RefineIndex (step 3 already re-scores exactly) and use
    // Metric::InnerProduct or Metric::Cosine. token_k and k_factor >= 1.
    // custom_ids makes add_batch() take user ids. Marks tokens wrapped.
    MultiVectorIndex(DenseIndex& tokens, size_t token_k = 128, size_t k_factor = 10, bool custom_ids = false);

    // Clears the wrapped mark, so a caller-owned token index can be used alone again.
    ~MultiVectorIndex() override;

    // Adds n = counts.size() documents: document i is the next counts[i] rows
    // of vecs (sum(counts) * dim() floats, row-major), each count >= 1. ids and
    // metadata as in DenseIndex::add_batch. Throws std::invalid_argument
    // without adding anything on a zero count, a size mismatch, a zero row
    // under Metric::Cosine, bad ids, bad metadata, or more than 2^32 - 1 token
    // slots. Returns the documents' ids.
    vector<int64_t> add_batch(span<const float> vecs, span<const uint32_t> counts, const int64_t* ids = nullptr,
                              const Metadata& metadata = {});

    // The k best documents for each of counts.size() queries, best first:
    // query q is the next counts[q] rows of queries, each count >= 1.
    // Neighbor::distance is -MaxSim, as Metric::InnerProduct reports -(a . b).
    // Filtered overloads restrict results as in DenseIndex; when no more than
    // k * k_factor() documents are allowed, they are all scored exactly
    // without the token index. Throws std::invalid_argument on a zero count or
    // a size mismatch.
    vector<vector<Neighbor>> query_batch(span<const float> queries, span<const uint32_t> counts, size_t k) const;
    vector<vector<Neighbor>> query_batch(span<const float> queries, span<const uint32_t> counts, size_t k,
                                         span<const int64_t> allowed) const;
    vector<vector<Neighbor>> query_batch(span<const float> queries, span<const uint32_t> counts, size_t k,
                                         const Expr& where) const;
    vector<vector<Neighbor>> query_batch(span<const float> queries, span<const uint32_t> counts, size_t k,
                                         const Expr& where, span<const int64_t> allowed) const;

    // IndexBase overrides; see IndexBase for the contract of each. remove()
    // deletes the documents' tokens from the token index, and compact()
    // compacts both.
    size_t remove(span<const int64_t> ids) override;
    size_t compact() override;

    // Writes this index's header and settings with the token index nested inside.
    void save(std::ostream& out) const override;

    // Rebuilds a MultiVectorIndex and the token index nested in it from the
    // body save() wrote; ctx as in RefineIndex::load_body. Throws std::runtime_error on corrupt data.
    static std::unique_ptr<MultiVectorIndex> load_body(std::istream& in, uint32_t version,
                                                       const detail::LoadContext* ctx = nullptr);

    size_t slots() const noexcept override { return id_map_.slots(); }
    bool ids_are_slots() const noexcept override { return id_map_.ids_are_slots(); }
    bool custom_ids() const noexcept override { return id_map_.custom_ids(); }
    size_t size() const noexcept override { return id_map_.live(); }
    size_t dim() const noexcept { return tokens_.dim(); }
    Metric metric() const noexcept { return tokens_.metric(); }

    // Token vectors of the live documents.
    size_t num_tokens() const noexcept { return tokens_.size(); }

    // Whether the token vectors for step 3 are stored here (the token index
    // keeps only codes), and whether they are mapped from the loaded file
    // (only floats are; SQ codes are read in).
    bool stores_tokens() const noexcept { return sq_bits_ != 0 || !tokens_.stores_vectors(); }
    bool mapped() const noexcept { return store_.mapped(); }

    // Stores the token vectors for step 3 as SQ codes of 4 or 8 bits per
    // dimension instead of floats. Call before train() and any add, with a
    // token index that keeps only codes itself (IVF with PQ or SQ, HNSW with
    // SQ: configure it first). Throws std::invalid_argument on other bits or
    // a token index that stores floats, std::logic_error after train() or an add.
    void enable_sq(int bits = 8);

    // Bits per dimension of the stored codes: 4 or 8, or 0 without enable_sq().
    int sq_bits() const noexcept { return sq_bits_; }

    // Learns each dimension's SQ range from num_vectors (>= 1) sample token
    // vectors (num_vectors * dim() floats); later vectors outside it are
    // clamped to its ends. Call once, after enable_sq() and before any add.
    // Throws std::logic_error without SQ, when already trained or after an
    // add, and std::invalid_argument when num_vectors is 0 or, under
    // Metric::Cosine, on a zero row.
    void train(span<const float> vectors, size_t num_vectors);

    // Whether train() has run (always false without SQ).
    bool trained() const noexcept { return sq_.dim() > 0; }

    // The wrapped token index, e.g. to tune nprobe or ef_search on a loaded index.
    DenseIndex& tokens() noexcept { return tokens_; }
    const DenseIndex& tokens() const noexcept { return tokens_; }

    // Tokens fetched per query token (step 1) and documents scored exactly per
    // result (step 3). Saved with the index. The setters throw
    // std::invalid_argument on 0.
    size_t token_k() const noexcept { return token_k_; }
    void set_token_k(size_t token_k);
    size_t k_factor() const noexcept { return k_factor_; }
    void set_k_factor(size_t k_factor);

private:
    const detail::IdMap& id_map() const noexcept override { return id_map_; }

    // The dim() floats of a live token slot.
    const float* token_row(uint32_t token) const noexcept {
        return tokens_.stores_vectors() ? tokens_.stored_vector(token) : store_.row(token);
    }

    // The document slot owning a token slot.
    uint32_t doc_of(uint32_t token) const noexcept;

    // Exact MaxSim of a document slot for nq prepared query tokens; with blas (and a BLAS build) as one sgemm.
    float maxsim(const float* q, size_t nq, uint32_t doc, bool blas) const noexcept;

    // Exact top k among the filter's documents; blas as in maxsim.
    vector<Neighbor> score_all(const float* q, size_t nq, size_t k, const detail::SlotFilter& filter, bool blas) const;

    // Steps 2 and 3 for one query, from its query tokens' fetched hits; blas as in maxsim. With
    // csims (an IVF token index), query token i's similarity to centroid c is csims[c * stride + i].
    vector<Neighbor> rerank(const float* q, size_t nq, const vector<Neighbor>* hits, size_t k, bool blas,
                            const float* csims, size_t stride) const;

    // out[c * ntok + j]: query token j's inner product with the IVF token index's coarse centroid c,
    // for ntok prepared query tokens (rotated first when the IVF rotates).
    void centroid_sims(const float* q, size_t ntok, float* out) const;

    // query_batch() for every overload; filter is nullptr for an unfiltered query.
    vector<vector<Neighbor>> search(span<const float> queries, span<const uint32_t> counts, size_t k,
                                    const detail::SlotFilter* filter) const;

    // Used by load_body(): takes ownership of an already filled token index.
    MultiVectorIndex(std::unique_ptr<DenseIndex> tokens, size_t token_k, size_t k_factor);

    std::unique_ptr<DenseIndex> owned_tokens_;  // set on file load; nullptr when wrapping a caller-owned index
    DenseIndex& tokens_;
    IVFIndex* ivf_;                    // tokens_ when it is an IVFIndex, else nullptr
    size_t token_k_;
    size_t k_factor_;
    vector<uint32_t> first_token_{0};  // document slot d owns token slots [first_token_[d], first_token_[d + 1])
    vector<uint16_t> token_list_;      // with ivf_, each token slot's coarse list (nlist <= 65535); else empty
    // token rows as floats when !tokens_.stores_vectors() and SQ is off, else empty; enable_pq /
    // enable_sq refuse once the token index has vectors, so where rows live never changes after the first add
    detail::VectorStore store_;
    int sq_bits_ = 0;
    detail::SQ sq_;
    vector<uint8_t> codes_;            // sq_.code_bytes() per token slot when sq_bits_ != 0
    detail::IdMap id_map_;
};

} // namespace vecengine
