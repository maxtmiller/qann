"""Multi-vector (ColBERT) retrieval on BEIR with MultiVectorIndex (issue #61).

Encodes each dataset's corpus and test queries with a late-interaction model
through fastembed (pip install fastembed; cached next to the dataset as float16
token blocks, so later runs skip it), then for each token index and
(token_k, k_factor) setting reports:
  - recall@10 against exact MaxSim over the whole corpus (brute force in NumPy),
  - nDCG@10 against the human relevance labels,
  - single-query latency (median over the test queries, one thread) and
    batch throughput (every query in one batch_query call, all threads),
  - memory of the token index plus the token vectors kept for exact scoring.
A kind ending in +sq8 or +sq4 keeps those token vectors as 8- or 4-bit SQ codes
(MultiVectorIndex.enable_sq) instead of floats.

    python benchmarks/multi_vector_beir.py scifact
    python benchmarks/multi_vector_beir.py fiqa --model answerdotai/answerai-colbert-small-v1
"""
import argparse
import statistics
import time

import numpy as np

import qann
from sparse_bm25 import DATA, load

MODEL = "colbert-ir/colbertv2.0"
IP = qann.Metric.InnerProduct


def token_sets(name, model_name, docs, queries):
    """(doc tokens, doc counts, query tokens, query counts), from the cache or computed with fastembed."""
    tag = model_name.replace("/", "__")
    paths = {p: DATA / name / f"mv_{tag}_{p}.npy" for p in ("docs", "doc_counts", "queries", "query_counts")}
    if all(p.exists() for p in paths.values()):
        return [np.load(paths[p]).astype(np.float32) if p in ("docs", "queries") else np.load(paths[p]) for p in paths]
    from fastembed import LateInteractionTextEmbedding
    model = LateInteractionTextEmbedding(model_name)
    t = time.perf_counter()
    texts = [(d.get("title", "") + " " + d["text"]).strip() for d in docs]
    doc_sets = list(model.passage_embed(texts, batch_size=32))
    query_sets = list(model.query_embed(list(queries.values())))
    print(f"  encoded {len(texts):,} docs and {len(queries):,} queries in {time.perf_counter() - t:.0f} s")
    out = {
        "docs": np.concatenate(doc_sets).astype(np.float16),
        "doc_counts": np.array([len(s) for s in doc_sets], dtype=np.uint32),
        "queries": np.concatenate(query_sets).astype(np.float16),
        "query_counts": np.array([len(s) for s in query_sets], dtype=np.uint32),
    }
    for p, v in out.items():
        np.save(paths[p], v)
    return [out[p].astype(np.float32) if p in ("docs", "queries") else out[p] for p in paths]


def split(tokens, counts):
    return np.split(tokens, np.cumsum(counts)[:-1])


def exact_maxsim(doc_tokens, doc_counts, query_sets, k):
    """Exact top k document rows per query: one matmul against every token, then a max per document."""
    starts = np.concatenate([[0], np.cumsum(doc_counts, dtype=np.int64)[:-1]])
    top = []
    for q in query_sets:
        sims = q @ doc_tokens.T                                    # (query tokens, all tokens)
        scores = np.maximum.reduceat(sims, starts, axis=1).sum(axis=0)
        top.append(np.argsort(-scores, kind="stable")[:k])
    return np.array(top)


def token_index(kind, dim, train):
    kind = kind.split("+")[0]
    if kind == "flat":
        return qann.FlatIndex(dim, metric=IP)
    if kind == "hnsw":
        idx = qann.HNSWIndex(dim, M=16, ef_construction=100, metric=IP)
        idx.ef_search = 64
        return idx
    nlist = int(4 * np.sqrt(len(train)))
    idx = qann.IVFIndex(dim, nlist=nlist, nprobe=16, metric=IP)
    if kind == "ivf-pq-fs":
        idx.enable_pq(dim // 2, 16, fast_scan=True)
    rng = np.random.default_rng(0)
    idx.train(train[rng.choice(len(train), min(len(train), 100 * nlist), replace=False)], seed=0)
    return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--kinds", default="ivf-pq-fs,ivf-pq-fs+sq8,ivf-pq-fs+sq4,hnsw")
    parser.add_argument("--token-k", default="8,16,32,64")
    parser.add_argument("--k-factor", default="4,10")
    args = parser.parse_args()
    for name in args.datasets:
        docs, queries, qrels = load(name)
        doc_tokens, doc_counts, q_tokens, q_counts = token_sets(name, args.model, docs, queries)
        dim = doc_tokens.shape[1]
        doc_sets, query_sets = split(doc_tokens, doc_counts), split(q_tokens, q_counts)
        row = {d["_id"]: i for i, d in enumerate(docs)}
        relevant = [{row[d]: g for d, g in qrels[qid].items() if d in row} for qid in queries]
        print(f"{name} / {args.model}: {len(docs):,} docs, {len(doc_tokens):,} tokens "
              f"({len(doc_tokens) / len(docs):.0f} per doc), {len(query_sets)} queries x {int(q_counts.mean())} tokens, dim {dim}")

        t = time.perf_counter()
        exact = exact_maxsim(doc_tokens, doc_counts, query_sets, 100)
        print(f"  exact MaxSim: nDCG@10 {qann.ndcg(exact, relevant, k=10):.4f}  "
              f"({(time.perf_counter() - t) / len(query_sets) * 1e3:.0f} ms/query brute force)")

        print(f"  {'tokens':<14} {'token_k':>7} {'k_fac':>5} {'recall@10':>9} {'nDCG@10':>8} {'1q ms':>7} {'batch QPS':>9} {'MiB':>7}")
        for kind in args.kinds.split(","):
            tokens = token_index(kind, dim, doc_tokens)
            mv = qann.MultiVectorIndex(tokens)
            t = time.perf_counter()
            if "+sq" in kind:
                mv.enable_sq(int(kind.split("+sq")[1]))
                rng = np.random.default_rng(1)
                mv.train(doc_tokens[rng.choice(len(doc_tokens), min(len(doc_tokens), 200_000), replace=False)])
            mv.add(doc_sets)
            build = time.perf_counter() - t
            path = DATA / name / f"_mv_{kind}.qann"
            mv.save(path)
            mb = path.stat().st_size / 2**20
            path.unlink()
            print(f"  {kind}: built in {build:.1f} s, stores_tokens={mv.stores_tokens}")
            for token_k in map(int, args.token_k.split(",")):
                for k_factor in map(int, args.k_factor.split(",")):
                    mv.token_k, mv.k_factor = token_k, k_factor
                    t = time.perf_counter()
                    ids, _ = mv.batch_query(query_sets, 10)
                    qps = len(query_sets) / (time.perf_counter() - t)
                    qann.set_num_threads(1)
                    times = []
                    for q in query_sets:
                        t = time.perf_counter()
                        mv.query(q, 10)
                        times.append(time.perf_counter() - t)
                    qann.set_num_threads(0)
                    rec = np.mean([len(set(a) & set(b[:10])) / 10 for a, b in zip(ids.tolist(), exact.tolist())])
                    print(f"  {kind:<14} {token_k:>7} {k_factor:>5} {rec:>9.4f} {qann.ndcg(ids, relevant, k=10):>8.4f} "
                          f"{statistics.median(times) * 1e3:>7.2f} {qps:>9.0f} {mb:>7.0f}")


if __name__ == "__main__":
    main()
