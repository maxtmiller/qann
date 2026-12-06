#include "vecengine/index_factory.hpp"
#include "vecengine/flat_index.hpp"
#include "vecengine/ivf_index.hpp"
#include "vecengine/hnsw_index.hpp"
#include "vecengine/refine_index.hpp"
#include "vecengine/inverted_index.hpp"
#include "vecengine/sparse_approx_index.hpp"
#include "vecengine/hybrid_index.hpp"
#include "vecengine/multi_vector_index.hpp"
#include "serialize.hpp"

#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace vecengine {

std::unique_ptr<IndexBase> make_index(IndexType type, size_t dim, const IndexOptions& opts) {
    switch (type) {
        case IndexType::Flat:
            return std::make_unique<FlatIndex>(dim, opts.capacity, opts.custom_ids, opts.metric);
        case IndexType::IVF: {
            auto idx = std::make_unique<IVFIndex>(dim, opts.nlist, opts.nprobe, opts.custom_ids, opts.metric);
            if (opts.pq_subspaces > 0) idx->enable_pq(opts.pq_subspaces, opts.pq_centroids, false, opts.pq_rotate);
            if (opts.ivf_sq_bits) idx->enable_sq(opts.ivf_sq_bits);
            return idx;
        }
        case IndexType::HNSW: {
            auto idx = std::make_unique<HNSWIndex>(dim, opts.hnsw_m, opts.ef_construction, opts.custom_ids, std::nullopt,
                                                    opts.metric);
            idx->set_ef_search(opts.ef_search);
            if (opts.hnsw_sq_bits) idx->enable_sq(opts.hnsw_sq_bits);
            return idx;
        }
        case IndexType::Inverted: {
            auto idx = std::make_unique<InvertedIndex>(opts.custom_ids);
            idx->set_pruning(opts.pruning);
            return idx;
        }
        case IndexType::SparseApprox:
            return std::make_unique<SparseApproxIndex>(opts.custom_ids, opts.query_terms, opts.list_depth, opts.k_factor);
    }
    throw std::invalid_argument("unknown IndexType");
}

namespace {

std::unique_ptr<IndexBase> load_index(std::istream& in, const detail::LoadContext* ctx) {
    const detail::Header header = detail::read_header(in);
    switch (header.kind) {
        case detail::IndexKind::Flat:   return FlatIndex::load_body(in, header.version);
        case detail::IndexKind::IVF:    return IVFIndex::load_body(in, header.version, ctx);
        case detail::IndexKind::Refine: return RefineIndex::load_body(in, header.version, ctx);
        case detail::IndexKind::HNSW:   return HNSWIndex::load_body(in, header.version);
        case detail::IndexKind::Inverted: return InvertedIndex::load_body(in, header.version, ctx);
        case detail::IndexKind::SparseApprox: return SparseApproxIndex::load_body(in, header.version, ctx);
        case detail::IndexKind::Hybrid: return HybridIndex::load_body(in, header.version, ctx);
        case detail::IndexKind::MultiVector: return MultiVectorIndex::load_body(in, header.version, ctx);
        case detail::IndexKind::PQCodebook:
            throw std::runtime_error("this file holds a PQCodebook, not an index; load it with load_codebook "
                                     "(qann.PQCodebook.load)");
    }
    throw std::runtime_error("unknown index kind");
}

} // namespace

std::unique_ptr<IndexBase> load_index(std::istream& in) { return load_index(in, nullptr); }

namespace {

// Calls write(out) on path + ".tmp", then renames it into place, so a failed
// save never leaves a partial file at path.
template <class Write>
void write_atomically(const std::filesystem::path& path, Write&& write) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";

    try {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot open " + tmp.string() + " for writing");
        write(out);
        out.close();
        if (!out) throw std::runtime_error("failed to write " + tmp.string());
        std::filesystem::rename(tmp, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        throw;
    }
}

} // namespace

void save_index(const IndexBase& index, const std::filesystem::path& path) {
    write_atomically(path, [&](std::ostream& out) { index.save(out); });
}

void save_codebook(const PQCodebook& codebook, const std::filesystem::path& path) {
    write_atomically(path, [&](std::ostream& out) {
        detail::write_header(out, detail::IndexKind::PQCodebook);
        codebook.save(out);
    });
}

PQCodebook load_codebook(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string() + " for reading");
    if (detail::read_header(in).kind != detail::IndexKind::PQCodebook)
        throw std::runtime_error("this file holds an index, not a PQCodebook; load it with load_index (qann.load)");
    try {
        PQCodebook codebook = PQCodebook::load(in);
        if (in.peek() != std::ifstream::traits_type::eof())
            throw std::runtime_error("corrupt file: unexpected data after the codebook");
        return codebook;
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("corrupt file: ") + e.what());   // e.g. a shape the constructor refuses
    }
}

std::unique_ptr<IndexBase> load_index(const std::filesystem::path& path, bool mmap) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string() + " for reading");

    detail::LoadContext ctx;
    if (mmap) ctx.file = std::make_shared<const detail::MappedFile>(path);

    std::unique_ptr<IndexBase> index;
    try {
        index = load_index(in, &ctx);
    } catch (const std::invalid_argument& e) {
        // Constructors and setters reject bad sizes (e.g. nlist, nprobe) with
        // invalid_argument; from a file those mean corruption.
        throw std::runtime_error(std::string("corrupt file: ") + e.what());
    }

    if (in.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("corrupt file: unexpected data after the index");
    return index;
}

} // namespace vecengine
