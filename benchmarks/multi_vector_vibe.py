"""MultiVectorIndex on VIBE's raw ColBERT dataset (issue #61).

cqadupstack-colbert-128-chamfer is the multi-vector set VIBE's
cqadupstack-muvera-5120-ip and cqadupstack-lemur-2048-ip reduce to single
vectors: 457,149 CQADupStack documents as ColBERT token vectors (48.8M x 128,
float16) and 1,000 queries of 32 tokens, scored by Chamfer similarity (MaxSim).
The file has no neighbors, so exact MaxSim top 100 is computed here once (NumPy
matmuls over the tokens in blocks) and cached next to it.

Download (34 GB):
    https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/cqadupstack-colbert-128-chamfer.hdf5

    python benchmarks/multi_vector_vibe.py path/to/cqadupstack-colbert-128-chamfer.hdf5
"""
import argparse
import pathlib
import statistics
import time

import h5py
import numpy as np

import qann

IP = qann.Metric.InnerProduct


def exact_top(train, starts, queries, k, block=4_000_000):
    """Exact MaxSim top k document rows per query, scanning the tokens in blocks."""
    n_docs = len(starts)
    ends = np.append(starts[1:], len(train))
    top = np.empty((len(queries), k), dtype=np.int64)
    for qi, q in enumerate(queries):
        per_token = np.full((len(q), n_docs), -np.inf, dtype=np.float32)
        for b in range(0, len(train), block):
            e = min(b + block, len(train))
            sims = q @ train[b:e].astype(np.float32).T                     # (query tokens, block tokens)
            d0 = np.searchsorted(ends, b, side="right")                     # first document overlapping the block
            d1 = np.searchsorted(starts, e, side="left")                    # one past the last
            seg = np.clip(starts[d0:d1], b, e) - b
            m = np.maximum.reduceat(sims, seg, axis=1)
            np.maximum(per_token[:, d0:d1], m, out=per_token[:, d0:d1])
        top[qi] = np.argsort(-per_token.sum(axis=0), kind="stable")[:k]
        if qi % 100 == 0:
            print(f"    ground truth {qi}/{len(queries)}", flush=True)
    return top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--nlist", type=int, default=16384)
    parser.add_argument("--nprobe", default="16,32")
    parser.add_argument("--token-k", default="128,512")
    parser.add_argument("--k-factor", default="4,10")
    args = parser.parse_args()

    f = h5py.File(args.path)
    counts = f["train_counts"][:].astype(np.int64)
    q_counts = f["test_counts"][:]
    queries = np.split(f["test"][:].astype(np.float32), np.cumsum(q_counts)[:-1])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_tokens = int(counts.sum())
    print(f"{args.path.name}: {len(counts):,} docs, {n_tokens:,} tokens ({n_tokens / len(counts):.0f} per doc), "
          f"{len(queries)} queries x {int(q_counts.mean())} tokens", flush=True)

    gt_path = args.path.with_suffix(".gt100.npy")
    if gt_path.exists():
        gt = np.load(gt_path)
    else:
        t = time.perf_counter()
        train = f["train"][:]                                               # float16, 12.5 GB
        gt = exact_top(train, starts, queries, 100)
        del train
        np.save(gt_path, gt)
        print(f"  exact MaxSim top 100: {time.perf_counter() - t:.0f} s", flush=True)

    rng = np.random.default_rng(0)
    sample_rows = np.sort(rng.choice(n_tokens, min(n_tokens, 100 * args.nlist), replace=False))
    sample = f["train"][sample_rows].astype(np.float32)
    tokens = qann.IVFIndex(128, nlist=args.nlist, nprobe=16, metric=IP)
    tokens.enable_pq(64, 16, fast_scan=True)
    t = time.perf_counter()
    tokens.train(sample, seed=0)
    mv = qann.MultiVectorIndex(tokens)
    mv.enable_sq(8)
    mv.train(sample[:200_000])
    train_s = time.perf_counter() - t
    t = time.perf_counter()
    step = 20_000
    for d in range(0, len(counts), step):
        e = min(d + step, len(counts))
        block = f["train"][starts[d]:starts[d] + counts[d:e].sum()].astype(np.float32)
        mv.add(np.split(block, np.cumsum(counts[d:e])[:-1]))
    add_s = time.perf_counter() - t
    path = args.path.with_suffix(".mv.qann")
    mv.save(path)
    mib = path.stat().st_size / 2**20
    path.unlink()
    print(f"  IVF fast-scan nlist {args.nlist} + SQ8 token store: train {train_s:.0f} s, add {add_s:.0f} s, "
          f"{mib:,.0f} MiB", flush=True)

    print(f"  {'nprobe':>6} {'token_k':>7} {'k_fac':>5} {'recall@10':>9} {'recall@100':>10} {'1q ms':>7} {'batch QPS':>9}")
    for nprobe in map(int, args.nprobe.split(",")):
        mv.tokens.nprobe = nprobe
        for token_k in map(int, args.token_k.split(",")):
            for k_factor in map(int, args.k_factor.split(",")):
                mv.token_k, mv.k_factor = token_k, k_factor
                t = time.perf_counter()
                ids, _ = mv.batch_query(queries, 100)
                qps = len(queries) / (time.perf_counter() - t)
                qann.set_num_threads(1)
                times = []
                for q in queries[:200]:
                    t = time.perf_counter()
                    mv.query(q, 10)
                    times.append(time.perf_counter() - t)
                qann.set_num_threads(0)
                r10 = np.mean([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(ids.tolist(), gt.tolist())])
                r100 = np.mean([len(set(a) & set(b)) / 100 for a, b in zip(ids.tolist(), gt.tolist())])
                print(f"  {nprobe:>6} {token_k:>7} {k_factor:>5} {r10:>9.4f} {r100:>10.4f} "
                      f"{statistics.median(times) * 1e3:>7.2f} {qps:>9.0f}", flush=True)


if __name__ == "__main__":
    main()
