#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "vecengine/flat_index.hpp"
#include "vecengine/hnsw_index.hpp"
#include "vecengine/index_factory.hpp"
#include "vecengine/ivf_index.hpp"
#include "vecengine/multi_vector_index.hpp"
#include "vecengine/refine_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vecengine;

namespace {

constexpr size_t kDim = 16, kDocs = 300, kQueries = 20, kTopics = 400;

// Token vector sets: each set's rows, one block, plus the row counts.
struct Sets {
    std::vector<float> vecs;
    std::vector<uint32_t> counts;
};

// n sets of lo..hi tokens. Tokens cluster around kTopics topics, as real token embeddings share
// directions, so a token index has structure to find.
Sets random_sets(size_t n, uint32_t lo, uint32_t hi, std::mt19937& rng) {
    static const std::vector<float> topics = [] {
        std::mt19937 r(99);
        std::normal_distribution<float> g;
        std::vector<float> t(kTopics * kDim);
        for (float& x : t) x = g(r);
        return t;
    }();
    std::uniform_int_distribution<uint32_t> count(lo, hi);
    std::uniform_int_distribution<size_t> topic(0, kTopics - 1);
    std::normal_distribution<float> noise(0.0f, 0.4f);
    Sets s;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t c = count(rng);
        s.counts.push_back(c);
        for (uint32_t t = 0; t < c; ++t) {
            const size_t tp = topic(rng);
            for (size_t j = 0; j < kDim; ++j) s.vecs.push_back(topics[tp * kDim + j] + noise(rng));
        }
    }
    return s;
}

struct Data {
    std::mt19937 rng{11};
    Sets docs = random_sets(kDocs, 3, 12, rng);
    Sets queries = random_sets(kQueries, 4, 8, rng);
    std::vector<int64_t> ids = [] {
        std::vector<int64_t> v(kDocs);
        for (size_t i = 0; i < kDocs; ++i) v[i] = 500 + 2 * static_cast<int64_t>(i);
        return v;
    }();
    Metadata group() const {
        std::vector<int64_t> g(kDocs);
        for (size_t i = 0; i < kDocs; ++i) g[i] = static_cast<int64_t>(i % 4);
        return {MetadataColumn("group", g)};
    }
};

std::vector<float> unit_rows(std::vector<float> v) {
    for (size_t r = 0; r < v.size() / kDim; ++r) {
        double s = 0;
        for (size_t j = 0; j < kDim; ++j) s += double(v[r * kDim + j]) * v[r * kDim + j];
        for (size_t j = 0; j < kDim; ++j) v[r * kDim + j] = static_cast<float>(v[r * kDim + j] / std::sqrt(s));
    }
    return v;
}

// Exact MaxSim top k of every query over the documents keep() accepts (by row), as (id, score).
template <class Keep>
std::vector<std::vector<std::pair<int64_t, float>>> brute_force(const Data& d, size_t k, bool cosine, Keep keep) {
    const std::vector<float> docs = cosine ? unit_rows(d.docs.vecs) : d.docs.vecs;
    const std::vector<float> qs = cosine ? unit_rows(d.queries.vecs) : d.queries.vecs;
    std::vector<std::vector<std::pair<int64_t, float>>> out;
    size_t qrow = 0;
    for (uint32_t qc : d.queries.counts) {
        std::vector<std::pair<int64_t, float>> scored;
        size_t drow = 0;
        for (size_t doc = 0; doc < kDocs; ++doc) {
            const uint32_t dc = d.docs.counts[doc];
            if (keep(doc)) {
                double total = 0;
                for (uint32_t i = 0; i < qc; ++i) {
                    float best = -std::numeric_limits<float>::infinity();
                    for (uint32_t t = 0; t < dc; ++t) {
                        float dot = 0;
                        for (size_t j = 0; j < kDim; ++j) dot += qs[(qrow + i) * kDim + j] * docs[(drow + t) * kDim + j];
                        best = std::max(best, dot);
                    }
                    total += best;
                }
                scored.emplace_back(d.ids[doc], static_cast<float>(total));
            }
            drow += dc;
        }
        std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.second > b.second; });
        scored.resize(std::min(k, scored.size()));
        out.push_back(scored);
        qrow += qc;
    }
    return out;
}

std::vector<std::vector<std::pair<int64_t, float>>> brute_force(const Data& d, size_t k, bool cosine) {
    return brute_force(d, k, cosine, [](size_t) { return true; });
}

void require_matches(const std::vector<std::vector<Neighbor>>& got,
                     const std::vector<std::vector<std::pair<int64_t, float>>>& want) {
    REQUIRE(got.size() == want.size());
    for (size_t q = 0; q < got.size(); ++q) {
        REQUIRE(got[q].size() == want[q].size());
        for (size_t j = 0; j < got[q].size(); ++j) {
            CHECK(static_cast<int64_t>(got[q][j].index) == want[q][j].first);
            CHECK(std::abs(-got[q][j].distance - want[q][j].second) < 1e-3f * (1.0f + std::abs(want[q][j].second)));
        }
    }
}

double recall(const std::vector<std::vector<Neighbor>>& got, const std::vector<std::vector<std::pair<int64_t, float>>>& want) {
    size_t hit = 0, total = 0;
    for (size_t q = 0; q < got.size(); ++q) {
        for (const auto& [id, score] : want[q])
            hit += std::any_of(got[q].begin(), got[q].end(), [&](const Neighbor& n) { return int64_t(n.index) == id; });
        total += want[q].size();
    }
    return double(hit) / double(total);
}

void require_same(const std::vector<std::vector<Neighbor>>& a, const std::vector<std::vector<Neighbor>>& b) {
    REQUIRE(a.size() == b.size());
    for (size_t q = 0; q < a.size(); ++q) {
        REQUIRE(a[q].size() == b[q].size());
        for (size_t j = 0; j < a[q].size(); ++j) {
            CHECK(a[q][j].index == b[q][j].index);
            CHECK(a[q][j].distance == b[q][j].distance);
        }
    }
}

} // namespace

TEST_CASE("MultiVectorIndex with every token fetched is exact MaxSim", "[multi]") {
    const Data d;
    const bool cosine = GENERATE(false, true);
    FlatIndex flat(kDim, 1024, false, cosine ? Metric::Cosine : Metric::InnerProduct);
    MultiVectorIndex mv(flat, 1'000'000, 1'000, true);
    REQUIRE(mv.add_batch(d.docs.vecs, d.docs.counts, d.ids.data()) == d.ids);
    REQUIRE(mv.size() == kDocs);
    REQUIRE(mv.num_tokens() == d.docs.vecs.size() / kDim);
    REQUIRE_FALSE(mv.stores_tokens());
    require_matches(mv.query_batch(d.queries.vecs, d.queries.counts, 10), brute_force(d, 10, cosine));
}

TEST_CASE("MultiVectorIndex finds the exact top k with approximate token indexes", "[multi]") {
    const Data d;
    // IVF float, IVF fast-scan (floats stored here), HNSW, IVF fast-scan with SQ8 and SQ4 stored here, then
    // rotated IVF fast-scan (centroid scoring rotates the queries) and cosine IVF fast-scan
    const int kind = GENERATE(0, 1, 2, 3, 4, 5, 6);
    const int sq_bits = kind == 3 ? 8 : kind == 4 ? 4 : 0;
    std::unique_ptr<DenseIndex> tokens;
    if (kind == 2) {
        tokens = std::make_unique<HNSWIndex>(kDim, 16, 100, false, 5, Metric::InnerProduct);
    } else {
        auto ivf = std::make_unique<IVFIndex>(kDim, 100, 20, false, kind == 6 ? Metric::Cosine : Metric::InnerProduct);
        if (kind != 0) ivf->enable_pq(8, 16, true, kind == 5);
        ivf->train(d.docs.vecs, d.docs.vecs.size() / kDim, 10, 1);
        tokens = std::move(ivf);
    }
    MultiVectorIndex mv(*tokens, 32, 10);
    if (sq_bits) {
        mv.enable_sq(sq_bits);
        mv.train(d.docs.vecs, d.docs.vecs.size() / kDim);
    }
    mv.add_batch(d.docs.vecs, d.docs.counts);
    const bool cosine = kind == 6;
    const auto want = brute_force(d, 10, cosine);
    CHECK(mv.stores_tokens() == (kind != 0 && kind != 2));
    CHECK(mv.sq_bits() == sq_bits);
    auto got = mv.query_batch(d.queries.vecs, d.queries.counts, 10);
    for (auto& row : got)
        for (Neighbor& n : row) n.index = static_cast<size_t>(500 + 2 * int64_t(n.index));  // auto ids are rows
    INFO("token index kind " << kind);
    CHECK(recall(got, want) >= (sq_bits == 4 ? 0.8 : 0.9));
    // results come from exact MaxSim (of decoded codes with SQ), so each returned score matches brute force
    // for that document (within the codes' rounding)
    const float tolerance = sq_bits == 8 ? 0.02f : sq_bits == 4 ? 0.2f : 1e-3f;
    const auto all = brute_force(d, kDocs, cosine);
    for (size_t q = 0; q < got.size(); ++q)
        for (const Neighbor& n : got[q]) {
            const auto it = std::find_if(all[q].begin(), all[q].end(), [&](auto& p) { return p.first == int64_t(n.index); });
            REQUIRE(it != all[q].end());
            CHECK(std::abs(-n.distance - it->second) < tolerance * (1.0f + std::abs(it->second)));
        }
}

TEST_CASE("MultiVectorIndex SQ token store settings", "[multi][sq]") {
    const Data d;
    FlatIndex flat(kDim, 1024, false, Metric::InnerProduct);
    MultiVectorIndex over_floats(flat);
    CHECK_THROWS_AS(over_floats.enable_sq(8), std::invalid_argument);  // the token index has the floats already

    IVFIndex ivf(kDim, 100, 20, false, Metric::Cosine);
    ivf.enable_sq(8);
    ivf.train(d.docs.vecs, d.docs.vecs.size() / kDim, 10, 1);
    MultiVectorIndex mv(ivf);
    CHECK_THROWS_AS(mv.enable_sq(6), std::invalid_argument);
    CHECK_THROWS_AS(mv.train(d.docs.vecs, d.docs.vecs.size() / kDim), std::logic_error);  // no SQ yet
    mv.enable_sq(8);
    CHECK_THROWS_AS(mv.add_batch(d.docs.vecs, d.docs.counts), std::logic_error);  // not trained
    CHECK(mv.size() == 0);
    CHECK(ivf.slots() == 0);
    CHECK_THROWS_AS(mv.train({}, 0), std::invalid_argument);
    mv.train(d.docs.vecs, d.docs.vecs.size() / kDim);
    CHECK(mv.trained());
    CHECK_THROWS_AS(mv.train(d.docs.vecs, d.docs.vecs.size() / kDim), std::logic_error);
    CHECK_THROWS_AS(mv.enable_sq(4), std::logic_error);
    mv.add_batch(d.docs.vecs, d.docs.counts);
    // cosine: codes are of unit vectors, so scores stay within the query token count
    for (const auto& row : mv.query_batch(d.queries.vecs, d.queries.counts, 5))
        for (const Neighbor& n : row) CHECK(-n.distance <= 8.05f);
}

TEST_CASE("MultiVectorIndex filters by document", "[multi][filter]") {
    const Data d;
    FlatIndex flat(kDim, 1024, false, Metric::InnerProduct);
    MultiVectorIndex mv(flat, 1'000'000, 1'000, true);
    mv.add_batch(d.docs.vecs, d.docs.counts, d.ids.data(), d.group());

    // where: a quarter of the documents, more than k * k_factor when k_factor is small, so the
    // token filter path runs; with the large k_factor every allowed document is scored directly
    const Expr where = Expr::compare("group", Expr::Op::Eq, int64_t{1});
    const auto want = brute_force(d, 10, false, [](size_t doc) { return doc % 4 == 1; });
    require_matches(mv.query_batch(d.queries.vecs, d.queries.counts, 10, where), want);
    mv.set_k_factor(1);
    mv.set_token_k(1'000'000);
    const auto got = mv.query_batch(d.queries.vecs, d.queries.counts, 10, where);
    for (const auto& row : got)
        for (const Neighbor& n : row) CHECK((n.index - 500) / 2 % 4 == 1);
    CHECK(recall(got, want) >= 0.9);

    // allowed ids, with unknown ones ignored
    std::vector<int64_t> allowed = {d.ids[3], d.ids[40], d.ids[41], d.ids[200], 7};
    const auto want_allowed = brute_force(d, 10, false, [](size_t doc) { return doc == 3 || doc == 40 || doc == 41 || doc == 200; });
    require_matches(mv.query_batch(d.queries.vecs, d.queries.counts, 10, allowed), want_allowed);
    require_matches(mv.query_batch(d.queries.vecs, d.queries.counts, 10, where, allowed),
                    brute_force(d, 10, false, [](size_t doc) { return doc == 41; }));
    for (const auto& row : mv.query_batch(d.queries.vecs, d.queries.counts, 10, std::vector<int64_t>{})) CHECK(row.empty());
}

TEST_CASE("MultiVectorIndex adds all or nothing", "[multi]") {
    const Data d;
    FlatIndex flat(kDim, 1024, false, Metric::Cosine);
    MultiVectorIndex mv(flat, 64, 10, true);
    mv.add_batch(d.docs.vecs, d.docs.counts, d.ids.data());
    const size_t tokens = mv.num_tokens();

    const std::vector<float> two(2 * kDim, 1.0f);
    const int64_t id = 1;
    CHECK_THROWS_AS(mv.add_batch(two, std::vector<uint32_t>{2, 0}, std::vector<int64_t>{1, 2}.data()), std::invalid_argument);
    CHECK_THROWS_AS(mv.add_batch(two, std::vector<uint32_t>{3}, &id), std::invalid_argument);
    CHECK_THROWS_AS(mv.add_batch(two, std::vector<uint32_t>{2}, &d.ids[0]), std::invalid_argument);  // taken id
    CHECK_THROWS_AS(mv.add_batch(two, std::vector<uint32_t>{2}, nullptr), std::invalid_argument);    // custom ids needed
    std::vector<float> zero_row = two;
    std::fill(zero_row.begin() + kDim, zero_row.end(), 0.0f);
    CHECK_THROWS_AS(mv.add_batch(zero_row, std::vector<uint32_t>{2}, &id), std::invalid_argument);   // cosine zero vector
    CHECK(mv.size() == kDocs);
    CHECK(mv.num_tokens() == tokens);
    CHECK(flat.slots() == tokens);

    IVFIndex untrained(kDim, 100, 2, false, Metric::InnerProduct);
    MultiVectorIndex mv2(untrained);
    CHECK_THROWS(mv2.add_batch(two, std::vector<uint32_t>{2}));
    CHECK(mv2.size() == 0);
    CHECK(untrained.slots() == 0);
}

TEST_CASE("MultiVectorIndex construction and settings", "[multi]") {
    FlatIndex l2(kDim);
    CHECK_THROWS_AS(MultiVectorIndex(l2), std::invalid_argument);
    FlatIndex ip(kDim, 16, false, Metric::InnerProduct);
    CHECK_THROWS_AS(MultiVectorIndex(ip, 0), std::invalid_argument);
    CHECK_THROWS_AS(MultiVectorIndex(ip, 8, 0), std::invalid_argument);
    FlatIndex custom(kDim, 16, true, Metric::InnerProduct);
    CHECK_THROWS_AS(MultiVectorIndex(custom), std::invalid_argument);
    {
        FlatIndex base(kDim, 16, false, Metric::InnerProduct);
        RefineIndex refine(base);
        CHECK_THROWS_AS(MultiVectorIndex(refine), std::invalid_argument);
    }
    {
        MultiVectorIndex mv(ip);
        CHECK(ip.wrapped());
        CHECK_THROWS_AS(MultiVectorIndex(ip), std::invalid_argument);
        CHECK_THROWS_AS(mv.set_token_k(0), std::invalid_argument);
        CHECK_THROWS_AS(mv.set_k_factor(0), std::invalid_argument);
        const std::vector<float> q(kDim, 1.0f);
        CHECK_THROWS_AS(mv.query_batch(q, std::vector<uint32_t>{0}, 5), std::invalid_argument);
        CHECK_THROWS_AS(mv.query_batch(q, std::vector<uint32_t>{2}, 5), std::invalid_argument);
        const auto empty = mv.query_batch(q, std::vector<uint32_t>{1}, 5);
        CHECK((empty.size() == 1 && empty[0].empty()));
    }
    CHECK_FALSE(ip.wrapped());
    FlatIndex used(kDim, 16, false, Metric::InnerProduct);
    used.add(std::vector<float>(kDim, 1.0f));
    CHECK_THROWS_AS(MultiVectorIndex(used), std::invalid_argument);
}

TEST_CASE("MultiVectorIndex remove, compact and save keep documents and tokens aligned", "[multi][compact][serialize]") {
    const Data d;
    const int kind = GENERATE(0, 1, 2, 3);  // Flat, IVF-PQ (tokens stored here), HNSW, IVF-PQ with SQ4 codes stored here
    std::unique_ptr<DenseIndex> tokens;
    if (kind == 0) tokens = std::make_unique<FlatIndex>(kDim, 1024, false, Metric::InnerProduct);
    if (kind == 1 || kind == 3) {
        auto ivf = std::make_unique<IVFIndex>(kDim, 100, 100, false, Metric::InnerProduct);
        ivf->enable_pq(8, 16, true);
        ivf->train(d.docs.vecs, d.docs.vecs.size() / kDim, 10, 1);
        tokens = std::move(ivf);
    }
    if (kind == 2) tokens = std::make_unique<HNSWIndex>(kDim, 16, 100, false, 5, Metric::InnerProduct);
    MultiVectorIndex mv(*tokens, 1'000'000, 1'000, true);
    if (kind == 3) {
        mv.enable_sq(4);   // odd code width: dim 16 packs into 8 bytes; compaction moves code rows
        mv.train(d.docs.vecs, d.docs.vecs.size() / kDim);
    }
    mv.add_batch(d.docs.vecs, d.docs.counts, d.ids.data(), d.group());

    std::vector<int64_t> gone;
    for (size_t i = 0; i < kDocs; i += 3) gone.push_back(d.ids[i]);
    REQUIRE(mv.remove(gone) == gone.size());
    REQUIRE(mv.remove(gone) == 0);
    const auto want = brute_force(d, 10, false, [](size_t doc) { return doc % 3 != 0; });
    const auto before = mv.query_batch(d.queries.vecs, d.queries.counts, 10);
    if (kind == 0) require_matches(before, want);
    size_t live_tokens = 0;
    for (size_t i = 0; i < kDocs; ++i)
        if (i % 3 != 0) live_tokens += d.docs.counts[i];
    REQUIRE(mv.num_tokens() == live_tokens);

    // an uncompacted save keeps the deleted documents' slots
    std::stringstream uncompacted;
    mv.save(uncompacted);
    auto reloaded = load_index(uncompacted);
    auto* r = dynamic_cast<MultiVectorIndex*>(reloaded.get());
    REQUIRE(r);
    require_same(r->query_batch(d.queries.vecs, d.queries.counts, 10), before);

    REQUIRE(mv.compact() == gone.size());
    REQUIRE(mv.compact() == 0);
    REQUIRE(mv.slots() == kDocs - gone.size());
    REQUIRE(tokens->slots() == live_tokens);
    require_same(mv.query_batch(d.queries.vecs, d.queries.counts, 10), before);
    const Expr where = Expr::compare("group", Expr::Op::Eq, int64_t{2});
    const auto filtered = mv.query_batch(d.queries.vecs, d.queries.counts, 10, where);
    if (kind == 0) require_matches(filtered, brute_force(d, 10, false, [](size_t doc) { return doc % 3 != 0 && doc % 4 == 2; }));

    // a second add after compaction, then save to a file and load read in and mapped
    Data more;
    std::vector<int64_t> new_ids(kDocs);
    for (size_t i = 0; i < kDocs; ++i) new_ids[i] = 100'000 + int64_t(i);
    mv.add_batch(more.docs.vecs, more.docs.counts, new_ids.data());
    const auto after = mv.query_batch(d.queries.vecs, d.queries.counts, 10);
    const auto after_where = mv.query_batch(d.queries.vecs, d.queries.counts, 10, where);
    const auto path = std::filesystem::temp_directory_path() / ("qann_multi_" + std::to_string(kind) + ".qann");
    save_index(mv, path);
    for (bool mmap : {false, true}) {
        auto loaded = load_index(path, mmap);
        auto* m = dynamic_cast<MultiVectorIndex*>(loaded.get());
        REQUIRE(m);
        CHECK(m->mapped() == (mmap && kind == 1));
        CHECK(m->sq_bits() == (kind == 3 ? 4 : 0));
        CHECK(m->token_k() == 1'000'000);
        CHECK(m->k_factor() == 1'000);
        CHECK(m->ids() == mv.ids());
        require_same(m->query_batch(d.queries.vecs, d.queries.counts, 10), after);
        require_same(m->query_batch(d.queries.vecs, d.queries.counts, 10, where), after_where);
        // a mapped store compacts through its slot table
        m->remove(std::vector<int64_t>{new_ids[0], d.ids[1]});
        m->compact();
        auto res = m->query_batch(d.queries.vecs, d.queries.counts, 10);
        for (const auto& row : res)
            for (const Neighbor& n : row) CHECK((n.index != size_t(new_ids[0]) && n.index != size_t(d.ids[1])));
    }
    std::filesystem::remove(path);
}

TEST_CASE("MultiVectorIndex load rejects a token list past nlist", "[multi][serialize]") {
    const Data d;
    IVFIndex ivf(kDim, 100, 20, false, Metric::InnerProduct);
    ivf.train(d.docs.vecs, d.docs.vecs.size() / kDim, 10, 1);
    MultiVectorIndex mv(ivf);
    mv.add_batch(d.docs.vecs, d.docs.counts);
    std::stringstream s;
    mv.save(s);
    std::string bytes = s.str();
    // the token lists follow first_token_ (whose last u32 entry is the token count) as a u64 count and
    // u16 entries; the file loads as saved, and fails once the last entry is set to 100 (= nlist)
    const uint32_t n32 = static_cast<uint32_t>(d.docs.vecs.size() / kDim);
    const uint64_t n64 = n32;
    const std::string marker = std::string(reinterpret_cast<const char*>(&n32), 4) +
                               std::string(reinterpret_cast<const char*>(&n64), 8);
    const size_t at = bytes.find(marker);
    REQUIRE(at != std::string::npos);
    REQUIRE(bytes.find(marker, at + 1) == std::string::npos);
    std::stringstream ok(bytes);
    CHECK_NOTHROW(load_index(ok));
    const size_t last = at + 12 + 2 * (size_t{n32} - 1);
    bytes[last] = 100;
    bytes[last + 1] = 0;
    std::stringstream t(bytes);
    CHECK_THROWS_WITH(load_index(t), Catch::Matchers::ContainsSubstring("token lists"));
}

TEST_CASE("MultiVectorIndex load rejects corrupt files", "[multi][serialize]") {
    const Data d;
    FlatIndex flat(kDim, 1024, false, Metric::InnerProduct);
    MultiVectorIndex mv(flat);
    mv.add_batch(d.docs.vecs, d.docs.counts);
    std::stringstream s;
    mv.save(s);
    const std::string bytes = s.str();

    for (size_t cut : {size_t{10}, size_t{40}, bytes.size() / 2, bytes.size() - 1}) {
        std::stringstream t(bytes.substr(0, cut));
        CHECK_THROWS_AS(load_index(t), std::runtime_error);
    }
    // header (4 magic + 4 version + 1 kind), then token_k, k_factor and the document count
    std::string zero_k = bytes;
    std::fill(zero_k.begin() + 9, zero_k.begin() + 17, '\0');
    std::stringstream t1(zero_k);
    CHECK_THROWS_AS(load_index(t1), std::runtime_error);
    std::string wrong_count = bytes;
    wrong_count[25] = static_cast<char>(wrong_count[25] + 1);
    std::stringstream t2(wrong_count);
    CHECK_THROWS_AS(load_index(t2), std::runtime_error);
}
