#pragma once

#include "vecengine/index.hpp"
#include "vecengine/pq.hpp"
#include "vecengine/id_map.hpp"
#include "vecengine/sq.hpp"
#include "vecengine/vector_store.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>
#include <span>
#include <memory>
#include <optional>
#include <unordered_map>
#include <iosfwd>
#include <stdexcept>

namespace vecengine {

using std::size_t;
using std::vector;
using std::span;

// The vectors assigned to one coarse cluster.
// How IVFIndex::train learns the coarse centroids.
enum class Clustering : uint8_t {
    EMeans = 0,  // e-means (arXiv 2611.09501): mini-batch k-means with EMA centroids, in passes
    Lloyd = 1,   // Lloyd's k-means, in iterations
};

struct InvertedList {
    vector<uint32_t> ids; // slot of each vector; id_map_ maps slots to user ids. In a mapped list,
                          // compaction marks removed vectors detail::IdMap::kRemoved instead of moving rows.
    vector<float> vecs; // populated without PQ or SQ
    vector<uint8_t> codes; // with PQ: num_subspaces bytes per vector, encoding (vec - its cluster's coarse centroid);
                           // with SQ: each vector's SQ codes (detail::SQ::code_bytes() per vector)
    // Float or SQ lists loaded with mmap: rows [0, mapped_rows) are in the mapped file
    // here, and vecs / codes hold only the rows added since.
    const char* mapped = nullptr;
    size_t mapped_rows = 0;

    // Row j of a float list (dim floats) or of an SQ list (w bytes), wherever it lives.
    const float* vec(size_t j, size_t dim) const noexcept {
        return j < mapped_rows ? reinterpret_cast<const float*>(mapped) + j * dim : vecs.data() + (j - mapped_rows) * dim;
    }
    const uint8_t* code(size_t j, size_t w) const noexcept {
        return j < mapped_rows ? reinterpret_cast<const uint8_t*>(mapped) + j * w : codes.data() + (j - mapped_rows) * w;
    }
};

// Inverted-file index: k-means splits vectors into nlist clusters, and a
// query scans only the nprobe clusters nearest to it. Optionally stores PQ
// codes of each vector's residual, or SQ codes of each vector, instead of the
// raw floats.
class IVFIndex : public DenseIndex {
public:
    // nlist must be in [100, 65535] and nprobe in [1, nlist]; throws
    // std::invalid_argument otherwise. custom_ids makes add_batch() take user
    // ids.
    explicit IVFIndex(size_t dim, size_t nlist, size_t nprobe = 10, bool custom_ids = false, Metric metric = Metric::L2);

    // Enables PQ compression of residuals (vec - assigned coarse centroid).
    // Must be called before train()/add(). Once enabled, add() stores codes
    // in InvertedList::codes instead of raw floats in InvertedList::vecs.
    // With rotate, train() also learns a PCA-balanced rotation (see
    // src/rotation.hpp) and every vector is rotated by it before the coarse
    // and PQ steps (issue #41). Throws std::logic_error after enable_sq().
    void enable_pq(size_t num_subspaces, size_t centroids_per_subspace = 256, bool fast_scan = false,
                   bool rotate = false);

    // Whether enable_pq(..., rotate = true) was used.
    bool pq_rotate() const noexcept { return rotate_; }

    // Stores each vector as scalar codes of `bits` (4 or 8; std::invalid_argument
    // otherwise) per dimension instead of raw floats: 8x or 4x less list
    // memory, approximate distances. train() then also learns each
    // dimension's range from its sample. Must be called before train()/add(),
    // and not together with enable_pq(); throws std::logic_error otherwise.
    void enable_sq(int bits = 8);

    // Bits per dimension of the SQ codes: 4 or 8, or 0 without enable_sq().
    int sq_bits() const noexcept { return sq_bits_; }

    // Clusters scanned per query. set_nprobe throws std::invalid_argument
    // unless 1 <= nprobe <= nlist; it can change at any time.
    size_t nprobe() const noexcept { return nprobe_; }
    size_t nlist() const noexcept { return nlist_; }
    void set_nprobe(size_t nprobe);

    // How PQ codes are scored: ADC (default, more accurate) or SDC. Has no
    // effect without PQ.
    PQDistance pq_distance() const noexcept { return pq_distance_; }
    void set_pq_distance(PQDistance mode) { 
        if (fast_scan_ && mode == PQDistance::SDC) 
            throw std::invalid_argument("cannot use SDC with fast-scan");
        if (metric_ == Metric::InnerProduct && mode == PQDistance::SDC)
            throw std::invalid_argument("cannot use SDC with Metric::InnerProduct");
        pq_distance_ = mode; 
    }

    // Whether ADC queries use precomputed per-list tables instead of building
    // a full ADC table for every probed list. Enabled by default; the getter
    // is true only once the tables exist (PQ on, trained, and nlist * m * K
    // floats within kPrecomputedMaxBytes). Disabling frees them. Results
    // match the per-list path up to float rounding. Never built for
    // Metric::InnerProduct, or for Metric::Cosine scored by inner product
    // (cosine_inner_product()), whose one table per query serves every list.
    bool precomputed_tables() const noexcept { return !precomputed_.empty(); }
    void set_precomputed_tables(bool enabled);

    // How Metric::Cosine PQ queries (ADC) score codes: by inner product with
    // one table per query (true), or by L2 between unit vectors with each
    // list's table (false). Neither ranks better on all data (#148), so
    // train() scores part of its sample both ways and keeps the better one;
    // set it to override. Files from before format 12 load as true.
    bool cosine_inner_product() const noexcept { return cosine_ip_; }
    void set_cosine_inner_product(bool enabled);

    // Whether a filtered query probes more lists as its filter narrows, about
    // 0.75 * nprobe * s^(-1/3) for a fraction s allowed, so its recall stays
    // near an unfiltered query's. On by default; off, it probes nprobe lists
    // and then only until it has k allowed vectors (faster, lower recall).
    // Not saved: a loaded index has it on.
    bool filter_probe_scaling() const noexcept { return filter_probe_scaling_; }
    void set_filter_probe_scaling(bool enabled) noexcept { filter_probe_scaling_ = enabled; }

    // DenseIndex overrides; see DenseIndex for the contract of each. Adds throw
    // std::logic_error before train(). query_batch picks every query's nprobe
    // lists with one matrix multiply per block of queries (with BLAS), then
    // scans the lists in parallel; results match query() except that a
    // near-tie between coarse centroids can pick a different list.
    size_t remove(span<const int64_t> ids) override;
    size_t compact() override;

    // Learns the nlist coarse centroids (and the PQ codebook or SQ ranges, if enabled) from
    // num_vectors sample vectors (at least nlist). Call once, before any add.
    // clustering picks the coarse algorithm: e-means in `passes` passes over the
    // sample (default), or Lloyd's k-means in max_iters iterations. The PQ
    // codebook always runs 25 Lloyd iterations per subspace.
    // A seed makes training reproducible: coarse clustering uses seed, the PQ
    // codebook (if enabled) uses seed + 1 onward.
    void train(span<const float> vectors, size_t num_vectors, size_t max_iters = 10,
               std::optional<uint32_t> seed = std::nullopt, Clustering clustering = Clustering::EMeans,
               size_t passes = 2);

    void save(std::ostream& out) const override;

    // Rebuilds an IVFIndex from the body save() wrote, after load_index() has
    // read the header. With ctx->file set, float and SQ lists are mapped from that
    // file instead of read (PQ codes are always read). Throws std::runtime_error on corrupt data.
    static std::unique_ptr<IVFIndex> load_body(std::istream& in, uint32_t version,
                                               const detail::LoadContext* ctx = nullptr);

    // Whether some lists are read from the loaded file rather than held in RAM.
    bool mapped() const noexcept { return file_ != nullptr; }

    size_t slots() const noexcept override { return id_map_.slots(); }
    bool custom_ids() const noexcept override { return id_map_.custom_ids(); }
    bool ids_are_slots() const noexcept override { return id_map_.ids_are_slots(); }
    bool fast_scan() const noexcept { return fast_scan_; }

    size_t size() const noexcept override { return id_map_.live(); }
    size_t dim() const noexcept override { return dim_; }
    bool stores_vectors() const noexcept override { return !pq_enabled() && sq_bits_ == 0; }

private:
    // DenseIndex implementations: vectors already prepared for the metric.
    void add_batch_impl(span<const float> vecs, size_t n, const int64_t* ids) override;

    // add_batch_impl that also writes each vector's coarse list to lists (n entries) when it isn't
    // nullptr. MultiVectorIndex keeps them to score documents against the coarse centroids.
    void add_batch_impl(span<const float> vecs, size_t n, const int64_t* ids, uint32_t* lists);
    friend class MultiVectorIndex;
    vector<Neighbor> query_impl(span<const float> vec, size_t k, const detail::SlotFilter* filter) const override;
    // Through slot_list_ / slot_pos_, which float lists always have.
    const float* stored_vector(uint32_t slot) const override {
        return data_.at(slot_list_[slot]).vec(slot_pos_[slot], dim_);
    }
    vector<vector<Neighbor>> query_batch_impl(span<const float> queries, size_t num_queries, size_t k,
                                              const detail::SlotFilter* filter) const override;
    const detail::IdMap& id_map() const noexcept override { return id_map_; }

    size_t compact_as_base() override;

    // Shared by compact() and compact_as_base(): compacts id_map_, then the
    // storage, and returns the slots reclaimed.
    size_t compact_impl(bool keep_ids);

    // Moves every live vector from its old slot to remap[old] (see
    // IdMap::compact) and drops deleted ones, keeping their order.
    void compact_storage(const vector<uint32_t>& remap);

    // Whether enable_pq() was called.
    bool pq_enabled() const noexcept { return pq_ != nullptr; }

    // A copy of the n rows of vecs rotated by rotation_ (requires a trained
    // rotation). Used by train, add_batch_impl and the query paths.
    vector<float> rotated(span<const float> vecs, size_t n) const;

    // Bytes of one vector's SQ codes (with SQ enabled).
    size_t sq_code_bytes() const noexcept { return sq_bits_ == 8 ? dim_ : (dim_ + 1) / 2; }

    // Fills precomputed_ with PQCodebook::compute_list_term for every coarse
    // centroid, or leaves it empty if disabled, untrained, without PQ or over
    // the size cap. Called by train(), load_body() and set_precomputed_tables().
    void build_precomputed();

    // Fills centroid_sqnorms_ from coarse_centroids_. Called by train() and load_body().
    void update_centroid_sqnorms();

    // Whether Cosine PQ ranks the training sample better by inner product than
    // by L2 tables: up to 200 sample rows query up to 10,000 others, scored as
    // queries score them (fast-scan's rounded tables included), and each way's
    // share of the exact top 10 in its own top 20 is compared. assign holds
    // each sample row's coarse list. Called by train().
    bool pick_cosine_inner_product(span<const float> vectors, size_t n, const vector<uint32_t>& assign) const;

    // One probed list: its exact coarse distance ||q - c||^2 (term A of the
    // precomputed tables), or -(q . c) for InnerProduct, and its cluster id.
    // InnerProduct still clusters and assigns vectors by L2 k-means and only
    // probes by -(q . c): measured on lastfm factors and VIBE's yi and
    // llama-128-ip, that beat clustering the L2-transformed vectors (as HNSW
    // links them) or probing by L2 in that space.
    struct Probe {
        float dist;
        uint16_t list;

        // Nearer first; ties by list id, so the order is deterministic.
        bool operator<(const Probe& o) const noexcept { return dist < o.dist || (dist == o.dist && list < o.list); }
    };

    // The nprobe lists nearest to vec, nearest first.
    vector<Probe> coarse(span<const float> vec) const;

    // Every list, for a filtered query: the nprobe nearest to vec first,
    // nearest first, then the rest in any order (scan() sorts them if it
    // needs them). With coarse_all_approx(), dist is ranked from one sgemv and
    // is only approximate; scan() recomputes it exactly for the lists it probes.
    vector<Probe> coarse_all(span<const float> vec) const;

    // Whether coarse_all() ranks with sgemv (Accelerate, dim >= kBlasCoarseMinDim).
    bool coarse_all_approx() const noexcept;

    // Coarse step for n queries (query i at queries + i * dim_): writes each
    // query's nprobe probes to out + i * nprobe_, in any order. dots is
    // scratch for n * nlist_ scores.
    void coarse_batch(const float* queries, size_t n, float* dots, Probe* out) const;

    // Fine step: the top k over the probed lists. Without a filter, probes
    // holds the nprobe lists to scan. With one, it holds coarse_all()'s lists,
    // and lists past the first nprobe are scanned, nearest first, only until
    // min(k, filter->count) allowed vectors have been found.
    vector<Neighbor> scan(span<const float> vec, span<Probe> probes, size_t k, const detail::SlotFilter* filter) const;

    // Whether a filtered query scores the allowed vectors directly instead of
    // probing lists (see direct_scan).
    bool use_direct(size_t k, const detail::SlotFilter* filter) const;

    // Top k among the filter's slots, found through slot_list_ / slot_pos_.
    vector<Neighbor> direct_scan(span<const float> vec, size_t k, const detail::SlotFilter& filter) const;

    // Rebuilds slot_list_ and slot_pos_ from the lists (after compact or load);
    // leaves them empty with PQ.
    void rebuild_slot_lookup();

    static constexpr size_t kPrecomputedMaxBytes = size_t{256} << 20;
    // With Accelerate, a single query's coarse step uses one sgemv from this dimension up;
    // below it the call's fixed cost outweighs the gain (measured on #62).
    static constexpr size_t kBlasCoarseMinDim = 256;

    size_t dim_; // dimension of each vector
    size_t nlist_; // num of coarse centroids
    size_t nprobe_; // num of coarse centroids to pick from during quering
    bool trained_ = false; // was function train run

    vector<float> coarse_centroids_; // coarse centroid vectors
    vector<float> centroid_sqnorms_; // |c|^2 per coarse centroid, for the BLAS coarse steps
    // Cosine with PQ: each list's mean of its training vectors, which PQ residuals are
    // taken against instead of the unit centroid that picks the list; empty otherwise
    vector<float> residual_centers_;
    vector<float> residual_sqnorms_; // |e|^2 per residual center

    // The point a list's PQ residuals are taken against: its residual center for Cosine,
    // else its coarse centroid.
    const float* residual_center(size_t list) const noexcept {
        return (residual_centers_.empty() ? coarse_centroids_.data() : residual_centers_.data()) + list * dim_;
    }
    std::unordered_map<uint16_t,InvertedList> data_; // map of coarse centroid ID to inverted list
    std::unique_ptr<PQCodebook> pq_; // pointer to PQ LUT if using PQ
    int sq_bits_ = 0; // 0 (no SQ), 4 or 8
    detail::SQ sq_; // SQ ranges, learned by train() when SQ is enabled
    PQDistance pq_distance_ = PQDistance::ADC; // type of quantization used
    bool use_precomputed_ = true; // set_precomputed_tables() setting
    bool cosine_ip_ = true; // cosine_inner_product(): Cosine PQ scored by inner product
    bool filter_probe_scaling_ = true; // set_filter_probe_scaling() setting
    vector<float> precomputed_; // term B: nlist * m * K floats, list-major; empty when not in use
    detail::IdMap id_map_;
    bool fast_scan_ = false;
    bool rotate_ = false; // enable_pq(..., rotate) setting
    vector<float> rotation_; // dim_ x dim_, row-major (see src/rotation.hpp); empty until trained
    vector<float> rotation_panels_; // rotation_ in the layout detail::rotate reads
    // list holding each slot and its position there, for direct_scan; plain and
    // SQ only (empty with PQ), not saved but rebuilt on load and compact
    vector<uint16_t> slot_list_;
    vector<uint32_t> slot_pos_;
    std::shared_ptr<const detail::MappedFile> file_; // set when lists were mapped on load
};

} // namespace vecengine
