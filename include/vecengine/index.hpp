#pragma once

#include <cstddef>
#include <vector>
#include <span>
#include <iosfwd>
#include <shared_mutex>
#include <atomic>
#include <cstdint>
#include <string>
#include <utility>
#include <memory>

#include "vecengine/distance.hpp"
#include "vecengine/metadata.hpp"

namespace vecengine {

namespace detail {
class IdMap;
struct SlotFilter;

// Allocator whose value-construction leaves elements uninitialized, for buffers
// that are fully overwritten in parallel right after allocation: a std::vector
// resize zero-fills on one thread, ~1.1 s for 2.3 GB on a 4-core VM (#170).
template <class T>
struct NoInitAllocator : std::allocator<T> {
    using value_type = T;
    NoInitAllocator() noexcept = default;
    template <class U>
    NoInitAllocator(const NoInitAllocator<U>&) noexcept {}
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        if constexpr (sizeof...(Args) == 0) ::new (static_cast<void*>(p)) U;
        else ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};

// Rows of floats from normalize_rows().
using FloatRows = std::vector<float, NoInitAllocator<float>>;
}

using std::size_t;
using std::vector;
using std::span;

class Journal;

// One query result: the vector's id and its distance to the query under the
// index's metric (squared L2, 1 - cosine similarity, or -inner product).
struct Neighbor {
    size_t index;
    float distance;
};

// How an index compares vectors. Values are part of the file format.
enum class Metric : uint8_t {
    L2 = 0,      // squared Euclidean distance
    Cosine = 1,  // 1 - cosine similarity, in [0, 2]: vectors are scaled to unit
                 // length on add and query, so squared L2 / 2 is the cosine distance
    InnerProduct = 2,  // -(a . b), so the largest inner product comes first
};

// What every index has, whatever form its vectors take: ids, slots,
// deletion, metadata, saving and locking.
//
// Every added vector gets a slot: its position in insertion order (0, 1, 2,
// ...), which never changes. Without custom ids a vector's id is its slot;
// with custom ids (set at construction) each add supplies the ids, and
// Neighbor::index reports them. remove() only marks slots deleted, so slots
// stay stable; RefineIndex relies on that to keep its raw vectors aligned
// with its base's slots.
class IndexBase {
public:
    virtual ~IndexBase() = default;

    // Overwrites the given metadata columns of the vectors with these ids; other
    // columns keep their values. Throws std::invalid_argument before changing
    // anything on an unknown, deleted or repeated id, a column the index
    // doesn't have (see add_metadata_column), or metadata an add would reject.
    void update_metadata(span<const int64_t> ids, const Metadata& metadata);

    // The metadata of the vectors with these ids: the columns named in
    // columns, in that order, or every column in creation order when it is
    // nullptr. Each column has one value per id and valid set for every id
    // (0 where the vector's value is null). Throws std::invalid_argument on an
    // unknown, deleted or repeated id, or a column the index doesn't have or
    // that is named twice.
    Metadata get_metadata(span<const int64_t> ids, const vector<std::string>* columns = nullptr) const;

    // Every live vector's id, in ascending order.
    vector<int64_t> ids() const;

    // The ids of the live vectors whose metadata matches where, in ascending
    // order. Throws std::invalid_argument on a column the index doesn't have,
    // as query() does.
    vector<int64_t> ids(const Expr& where) const;

    // Adds a metadata column with value for every vector, or null for every
    // vector without one; fill it further with update_metadata() or later
    // adds. Throws std::invalid_argument if the name is empty or taken, or the
    // value doesn't fit the type (ints fit a Float64 column).
    void add_metadata_column(std::string name, ColumnType type, std::optional<Expr::Value> value = std::nullopt);

    // Adds a metadata column holding values for the vectors with these ids
    // (valid as in MetadataColumn), null for every other vector, in one step.
    // Throws std::invalid_argument before changing anything on update_metadata()'s
    // errors, a taken name, or values that don't fit the type.
    void add_metadata_column(std::string name, ColumnType type, span<const int64_t> ids, MetadataColumn::Values values,
                             vector<uint8_t> valid = {});

    // Removes a metadata column and its values from every vector. Throws
    // std::invalid_argument if the index has no such column.
    void drop_metadata_column(const std::string& name);

    // Each metadata column's name and type, in the order they were created.
    vector<std::pair<std::string, ColumnType>> metadata_schema() const { return metadata_.schema(); }

    // Deletes the vectors with these ids; unknown and already deleted ids are
    // skipped. Returns how many were deleted. Their memory is kept, and
    // queries skip them.
    virtual size_t remove(span<const int64_t> ids) = 0;

    // Frees the storage of deleted vectors and returns how many slots were
    // reclaimed (0 when nothing is deleted). Ids stay the same: results,
    // remove() and later adds behave as before, with new ids continuing after
    // the highest ever assigned. Slots are renumbered, so slots() shrinks.
    virtual size_t compact() = 0;

    // Writes the index (header + body) so load_index() can rebuild it.
    virtual void save(std::ostream& out) const = 0;

    // Current slots: live vectors plus deleted ones not yet compacted away.
    virtual size_t slots() const noexcept = 0;

    // Whether every vector's id is its slot (auto ids, never compacted with
    // stable ids). RefineIndex requires this of its base.
    virtual bool ids_are_slots() const noexcept = 0;

    // Whether adds take user ids (fixed at construction).
    virtual bool custom_ids() const noexcept = 0;

    // Number of live (not deleted) vectors.
    virtual size_t size() const noexcept = 0;

    // Not used by the library itself, which is not thread-safe for writes.
    // Callers sharing an index across threads (the Python bindings) take it
    // shared for queries and exclusive for adds, writes and setters; for a
    // RefineIndex they lock it first, then its base.
    std::shared_mutex& mutex() const noexcept { return mutex_; }

    // Whether a RefineIndex currently wraps this index. While it does, the
    // Python add() and remove() refuse to run on this index directly: changes
    // must go through the RefineIndex to keep its slots aligned with this
    // index's. The C++ API doesn't enforce it, since RefineIndex itself calls
    // add_batch() and remove() here.
    bool wrapped() const noexcept { return wrapped_.load(); }

    // The write-ahead log this index's writes go to, or nullptr (see
    // journal.hpp). Like the mutex, the library doesn't use it itself: the
    // Python bindings log each write here after applying it.
    Journal* journal() const noexcept { return journal_.get(); }

    // Attaches a journal made for this index by Journal::create or
    // Journal::open. Throws std::invalid_argument if the index already has
    // one, or is wrapped (its writes go through the wrapper).
    void attach_journal(std::shared_ptr<Journal> journal);

protected:
    IndexBase() = default;

    // Metadata columns, aligned to slots. Filled by adds; each index compacts,
    // saves and loads it with its own storage. Stays empty in the base of a
    // RefineIndex, whose metadata lives in the RefineIndex.
    detail::MetadataStore metadata_;

    // The filter of a metadata query: where's matching slots, also in allowed
    // when it is given, minus deleted slots.
    detail::SlotFilter where_filter(const Expr& where, const span<const int64_t>* allowed) const;

    // This index's slot <-> id map.
    virtual const detail::IdMap& id_map() const noexcept = 0;

private:
    friend class RefineIndex;  // sets and clears wrapped_; reads its base's id_map()
    friend class HybridIndex;  // the same for the two indexes it wraps
    friend class MultiVectorIndex;  // the same for its token index

    mutable std::shared_mutex mutex_;
    std::atomic<bool> wrapped_{false};
    std::shared_ptr<Journal> journal_;
};

// An index of dense vectors: dim() floats each, compared by a Metric.
class DenseIndex : public IndexBase {
public:
    // add, add_batch, query and query_batch prepare vectors for the metric
    // (scaling them to unit length for Cosine) exactly once, call the index's
    // *_impl, and turn its scores into the metric's distance on the way out.

    // Adds one vector of dim() floats. Throws std::invalid_argument on an
    // index with custom ids, since there is no id to give it.
    void add(span<const float> vec);

    // Adds n vectors (n * dim() floats, row-major). ids must hold n ids (>= 0,
    // unique) when the index uses custom ids and be nullptr otherwise.
    // metadata holds any columns of values for the n vectors (see
    // detail::MetadataStore: new columns start with earlier rows null, left-out
    // columns get null). On a bad id or bad metadata nothing is added. With
    // Metric::Cosine, a zero vector throws std::invalid_argument (it has no
    // direction) and nothing is added. Returns the n vectors' ids, in order:
    // the given ones, or the auto ids they were assigned.
    vector<int64_t> add_batch(span<const float> vecs, size_t n, const int64_t* ids = nullptr, const Metadata& metadata = {});

    // Up to k nearest live vectors to vec, nearest first. Returns fewer than k
    // only when fewer are reachable (too few live vectors, or for IVF too few
    // in the probed lists).
    vector<Neighbor> query(span<const float> vec, size_t k) const;

    // query() for each of num_queries rows of queries, run in parallel.
    vector<vector<Neighbor>> query_batch(span<const float> queries, size_t num_queries, size_t k) const;

    // Filtered search: query() and query_batch() that return only vectors
    // whose id is in `allowed` (one set shared by every query of a batch).
    // Unknown, deleted and repeated ids in `allowed` are ignored; an empty set
    // returns no results. Fewer than k come back only when fewer than k
    // allowed vectors are live, or are reachable (HNSW). IVFIndex probes lists
    // beyond nprobe, nearest first, until it has found k allowed vectors.
    vector<Neighbor> query(span<const float> vec, size_t k, span<const int64_t> allowed) const;
    vector<vector<Neighbor>> query_batch(span<const float> queries, size_t num_queries, size_t k,
                                         span<const int64_t> allowed) const;

    // Metadata filters: only vectors whose metadata matches `where` (and,
    // with allowed, whose id is also in it) can be returned. Evaluating
    // `where` scans the columns it names once per call. Throws
    // std::invalid_argument on an unknown column or a value of the wrong kind.
    vector<Neighbor> query(span<const float> vec, size_t k, const Expr& where) const;
    vector<Neighbor> query(span<const float> vec, size_t k, const Expr& where, span<const int64_t> allowed) const;
    vector<vector<Neighbor>> query_batch(span<const float> queries, size_t num_queries, size_t k,
                                         const Expr& where) const;
    vector<vector<Neighbor>> query_batch(span<const float> queries, size_t num_queries, size_t k,
                                         const Expr& where, span<const int64_t> allowed) const;

    // How this index compares vectors (fixed at construction).
    Metric metric() const noexcept { return metric_; }

    // Floats per vector.
    virtual size_t dim() const noexcept = 0;

    // Whether the index keeps its vectors as floats, so get_vectors() can read
    // them back (not when it holds only PQ or SQ codes).
    virtual bool stores_vectors() const noexcept { return false; }

    // A copy of the stored vectors with these ids, dim() floats each, in the
    // order given: the vectors as added, except that Metric::Cosine stores
    // them scaled to unit length. Throws std::invalid_argument on an unknown,
    // deleted or repeated id, or when stores_vectors() is false.
    vector<float> get_vectors(span<const int64_t> ids) const;

protected:
    explicit DenseIndex(Metric metric = Metric::L2) : metric_(metric) {}

    // A copy of the n rows of vecs (dim() floats each), each scaled to unit
    // length. Throws std::invalid_argument on a zero row. Used for
    // Metric::Cosine, by the public methods and by IVFIndex::train.
    detail::FloatRows normalize_rows(span<const float> vecs, size_t n) const;

    // The exact score *_impl methods rank by, smallest first: squared L2, or
    // -(a . b) for InnerProduct, over n floats.
    float exact_score(const float* a, const float* b, size_t n) const noexcept {
        return metric_ == Metric::InnerProduct ? -inner_product(a, b, n) : l2_distance(a, b, n);
    }

    Metric metric_; // set by the constructor, or by a load_body

    // Default: query_impl() for each row, in parallel. Protected so an
    // override can fall back to it.
    virtual vector<vector<Neighbor>> query_batch_impl(span<const float> queries, size_t num_queries, size_t k,
                                                      const detail::SlotFilter* filter) const;

private:
    friend class RefineIndex;  // calls compact_as_base() and the *_impl methods
    friend class HybridIndex;  // calls compact_as_base(), add_batch_impl(), normalize_rows() and query_prepared()
    friend class MultiVectorIndex;  // the same, and stored_vector()

    // Shared by the public query() and query_batch() overloads: prepares the
    // queries for the metric, calls query_impl() (one query, batch false) or
    // query_batch_impl(), and converts distances. filter is nullptr for an
    // unfiltered query.
    vector<vector<Neighbor>> query_prepared(span<const float> queries, size_t num_queries, size_t k,
                                            const detail::SlotFilter* filter, bool batch) const;

    // What each index implements. Vectors arrive already prepared for the
    // metric, and distances go back as squared L2 between prepared vectors,
    // or as -(a . b) for InnerProduct.
    // A non-null filter holds the live slots that may be returned (count > 0);
    // without one, every live slot may.
    virtual void add_batch_impl(span<const float> vecs, size_t n, const int64_t* ids) = 0;
    virtual vector<Neighbor> query_impl(span<const float> vec, size_t k, const detail::SlotFilter* filter) const = 0;

    // The dim() stored floats of a live slot. Called only when stores_vectors().
    virtual const float* stored_vector(uint32_t) const { return nullptr; }

    // compact() for the base of a RefineIndex: same storage compaction, but
    // ids become the new slots so they keep matching the RefineIndex's slots.
    virtual size_t compact_as_base() = 0;
};

} // namespace vecengine
