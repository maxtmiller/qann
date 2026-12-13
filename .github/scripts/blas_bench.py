# Temporary (windows-openblas PR): times the BLAS paths, best of 3.
import time

import numpy as np

import qann

rng = np.random.default_rng(0)
centers = rng.standard_normal((2000, 128)).astype(np.float32)
x = (centers[rng.integers(0, 2000, 200_000)] + 0.3 * rng.standard_normal((200_000, 128))).astype(np.float32)
q = x[rng.integers(0, len(x), 10_000)] + 0.05 * rng.standard_normal((10_000, 128)).astype(np.float32)


def best(fn):
    t = []
    for _ in range(3):
        s = time.perf_counter()
        fn()
        t.append(time.perf_counter() - s)
    return min(t)


for clustering in (qann.Clustering.EMeans, qann.Clustering.Lloyd):
    print(f"train nlist=1024 200k x 128 {clustering}: {best(lambda: qann.IVFIndex(128, 1024).train(x, seed=1, clustering=clustering)):.2f} s")

ivf = qann.IVFIndex(128, nlist=4096, nprobe=8)
ivf.train(x, seed=1)
ivf.add(x)
print(f"batch_query 10k nlist=4096 nprobe=8: {10_000 / best(lambda: ivf.batch_query(q, 10)):.0f} QPS")
print(f"query loop 2k nlist=4096 nprobe=8: {2_000 / best(lambda: [ivf.query(v, 10) for v in q[:2_000]]):.0f} QPS")

def train_pq():
    i = qann.IVFIndex(128, 1024)
    i.enable_pq(16)
    i.train(x[:100_000], seed=1)


print(f"train IVF-PQ nlist=1024 m=16 100k: {best(train_pq):.2f} s")

docs = [(centers[rng.integers(0, 2000, n)] + 0.3 * rng.standard_normal((n, 128))).astype(np.float32) for n in rng.integers(50, 150, 3000)]
queries = [(centers[rng.integers(0, 2000, 32)] + 0.3 * rng.standard_normal((32, 128))).astype(np.float32) for _ in range(200)]
tokens = qann.IVFIndex(128, nlist=1024, nprobe=4, metric=qann.Metric.InnerProduct)
tokens.train(np.concatenate(docs), seed=1)
mv = qann.MultiVectorIndex(tokens, token_k=64, k_factor=10)
mv.add(docs)
print(f"multi-vector query (single): {best(lambda: [mv.query(qq, 10) for qq in queries[:50]]) / 50 * 1000:.2f} ms")
print(f"multi-vector batch_query 200: {200 / best(lambda: mv.batch_query(queries, 10)):.0f} QPS")
