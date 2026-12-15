# Temporary (#209 PR)
# #209: IVF batch_query, BLAS coarse_batch vs per-query coarse, plus raw sgemm. Best of 3.
import sys, time
import numpy as np
import qann

rng = np.random.default_rng(0)
centers = rng.standard_normal((2000, 128)).astype(np.float32)
x = (centers[rng.integers(0, 2000, 200_000)] + 0.3 * rng.standard_normal((200_000, 128))).astype(np.float32)
q = (x[rng.integers(0, len(x), 10_000)] + 0.05 * rng.standard_normal((10_000, 128))).astype(np.float32)

def best(fn):
    t = []
    for _ in range(3):
        s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    return min(t)

for nlist in (1024, 4096):
    ivf = qann.IVFIndex(128, nlist=nlist, nprobe=8)
    ivf.train(x, seed=1)
    ivf.add(x)
    for nprobe in (8, 32):
        ivf.nprobe = nprobe
        print(f"nlist={nlist} nprobe={nprobe}: batch_query {10_000 / best(lambda: ivf.batch_query(q, 10)):.0f} QPS, "
              f"query loop {2_000 / best(lambda: [ivf.query(v, 10) for v in q[:2_000]]):.0f} QPS", flush=True)
    cent = rng.standard_normal((nlist, 128)).astype(np.float32)
    blocks = [q[i:i + 1024] for i in range(0, 10_000, 1024)]
    print(f"nlist={nlist}: numpy sgemm 10k x {nlist} x 128: {best(lambda: [b @ cent.T for b in blocks]) * 1000:.0f} ms", flush=True)
