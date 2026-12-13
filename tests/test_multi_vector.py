import threading

import numpy as np
import pytest

import qann

N, DIM, NQ, TOPICS = 300, 16, 20, 400
IP = qann.Metric.InnerProduct


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    topics = rng.standard_normal((TOPICS, DIM)).astype(np.float32)

    def sets(n, lo, hi):
        out = []
        for _ in range(n):
            t = topics[rng.integers(0, TOPICS, rng.integers(lo, hi + 1))]
            out.append((t + 0.4 * rng.standard_normal(t.shape)).astype(np.float32))
        return out

    return {"docs": sets(N, 3, 12), "queries": sets(NQ, 4, 8), "ids": np.arange(N) * 3 + 10, "group": np.arange(N) % 4}


def maxsim(q, d):
    return float((q @ d.T).max(axis=1).sum())


def brute_force(data, k, keep=None):
    ids, scores = [], []
    for q in data["queries"]:
        s = [(maxsim(q, d), i) for i, d in zip(data["ids"], data["docs"]) if keep is None or keep(i)]
        s.sort(key=lambda p: -p[0])
        ids.append([i for _, i in s[:k]])
        scores.append([v for v, _ in s[:k]])
    return ids, scores


def make(data, tokens=None, **kw):
    mv = qann.MultiVectorIndex(tokens or qann.FlatIndex(DIM, metric=IP), custom_ids=True, **kw)
    mv.add(data["docs"], ids=data["ids"], metadata={"group": data["group"]})
    return mv


def test_exact_with_every_token_fetched(data):
    mv = make(data, token_k=10**6, k_factor=1000)
    assert mv.size() == N and mv.dim() == DIM
    assert mv.num_tokens == sum(len(d) for d in data["docs"])
    ids, scores = mv.batch_query(data["queries"], 10)
    want_ids, want_scores = brute_force(data, 10)
    np.testing.assert_array_equal(ids, want_ids)
    np.testing.assert_allclose(scores, want_scores, rtol=1e-4)
    assert ids.dtype == np.int64 and scores.dtype == np.float32

    one_ids, one_scores = mv.query(data["queries"][2], 10)
    # with a multi-threaded OpenBLAS one query scores with sgemm and a batch with the float kernel,
    # so the two can differ in rounding
    np.testing.assert_array_equal(one_ids, ids[2])
    np.testing.assert_allclose(one_scores, scores[2], rtol=1e-5)


def test_fast_scan_token_index_recall(data):
    tokens = qann.IVFIndex(DIM, nlist=100, nprobe=20, metric=IP)
    tokens.enable_pq(8, 16, fast_scan=True)
    tokens.train(np.concatenate(data["docs"]), seed=1)
    mv = make(data, tokens, token_k=32, k_factor=10)
    assert mv.stores_tokens
    ids, _ = mv.batch_query(data["queries"], 10)
    want, _ = brute_force(data, 10)
    hits = sum(len(set(a) & set(b)) for a, b in zip(ids.tolist(), want))
    assert hits / (10 * NQ) >= 0.9
    mv.tokens.nprobe = 4  # tune the wrapped index directly
    assert mv.tokens.nprobe == 4


def test_filters(data):
    mv = make(data, token_k=10**6, k_factor=1)
    ids, _ = mv.batch_query(data["queries"], 5, where=qann.field("group") == 1)
    pos = {int(i): n for n, i in enumerate(data["ids"])}
    assert all(pos[int(i)] % 4 == 1 for i in ids.ravel() if i >= 0)
    allowed = data["ids"][[4, 9, 30]]
    ids, scores = mv.batch_query(data["queries"], 5, allowed=allowed)
    want_ids, want_scores = brute_force(data, 3, keep=lambda i: i in set(allowed.tolist()))
    np.testing.assert_array_equal(ids[:, :3], want_ids)
    assert (ids[:, 3:] == -1).all() and np.isneginf(scores[:, 3:]).all()


def test_bad_input_adds_nothing(data):
    mv = make(data)
    with pytest.raises(ValueError):
        mv.add([np.ones((2, DIM), np.float32), np.ones((0, DIM), np.float32)], ids=[1, 2])
    with pytest.raises(ValueError):
        mv.add([np.ones((2, DIM + 1), np.float32)], ids=[1])
    with pytest.raises(ValueError):
        mv.add([np.ones((2, DIM), np.float32)], ids=[1, 2])
    with pytest.raises(ValueError):
        mv.add([np.ones((2, DIM), np.float32)], ids=[data["ids"][0]])
    assert mv.size() == N
    with pytest.raises(ValueError):
        qann.MultiVectorIndex(qann.FlatIndex(DIM))  # L2
    with pytest.raises(ValueError, match="wrapped"):
        mv.tokens.add(np.ones((1, DIM), np.float32))


def test_remove_compact_save_load(data, tmp_path):
    mv = make(data, token_k=10**6, k_factor=1000)
    gone = data["ids"][::3]
    assert mv.remove(gone) == len(gone)
    before = mv.batch_query(data["queries"], 10)
    want, _ = brute_force(data, 10, keep=lambda i: i not in set(gone.tolist()))
    np.testing.assert_array_equal(before[0], want)
    assert mv.compact() == len(gone)
    np.testing.assert_array_equal(mv.batch_query(data["queries"], 10)[0], before[0])

    path = tmp_path / "mv.qann"
    mv.save(path)
    for mmap in (False, True):
        loaded = qann.load(path, mmap=mmap)
        assert isinstance(loaded, qann.MultiVectorIndex)
        assert loaded.token_k == 10**6 and loaded.k_factor == 1000
        np.testing.assert_array_equal(loaded.batch_query(data["queries"], 10)[0], before[0])
        np.testing.assert_array_equal(loaded.get_metadata(loaded.ids())["group"], (loaded.ids() - 10) // 3 % 4)


def test_persist_replays_adds_and_removes(data, tmp_path):
    mv = qann.MultiVectorIndex(qann.FlatIndex(DIM, metric=IP), token_k=10**6, k_factor=1000, custom_ids=True)
    mv.persist(tmp_path / "store")
    mv.add(data["docs"][:200], ids=data["ids"][:200], metadata={"group": data["group"][:200]})
    mv.add(data["docs"][200:], ids=data["ids"][200:], metadata={"group": data["group"][200:]})
    mv.remove(data["ids"][:5])
    reopened = qann.open(tmp_path / "store")
    assert isinstance(reopened, qann.MultiVectorIndex)
    assert reopened.size() == N - 5
    np.testing.assert_array_equal(reopened.batch_query(data["queries"], 10)[0], mv.batch_query(data["queries"], 10)[0])


def test_concurrent_queries_and_adds(data):
    mv = make(data)
    want = mv.batch_query(data["queries"], 10)[0]
    errors = []

    def query():
        try:
            for _ in range(20):
                ids, _ = mv.batch_query(data["queries"], 10)
                assert ids.shape == want.shape
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=query) for _ in range(4)]
    for t in threads:
        t.start()
    for i in range(20):
        mv.add([data["docs"][i]], ids=[10**6 + i])
    for t in threads:
        t.join()
    assert not errors
    assert mv.size() == N + 20


def test_sq_token_store(data, tmp_path):
    all_tokens = np.concatenate(data["docs"])
    tokens = qann.IVFIndex(DIM, nlist=100, nprobe=20, metric=IP)
    tokens.enable_pq(8, 16, fast_scan=True)
    tokens.train(all_tokens, seed=1)
    mv = qann.MultiVectorIndex(tokens, token_k=32, custom_ids=True)
    mv.persist(tmp_path / "store")
    mv.enable_sq(8)
    with pytest.raises(RuntimeError):  # logic_error: add before train
        mv.add(data["docs"][:1], ids=[1])
    mv.train(all_tokens)
    assert mv.sq_bits == 8 and mv.trained and mv.stores_tokens
    mv.add(data["docs"], ids=data["ids"])
    ids, scores = mv.batch_query(data["queries"], 10)
    want, want_scores = brute_force(data, 10)
    hits = sum(len(set(a) & set(b)) for a, b in zip(ids.tolist(), want))
    assert hits / (10 * NQ) >= 0.9
    # each returned score is MaxSim of the decoded codes: within rounding of the exact score of that document
    pos = {int(i): n for n, i in enumerate(data["ids"])}
    exact = [maxsim(q, data["docs"][pos[int(i)]]) for q, i in zip(data["queries"], ids[:, 0])]
    np.testing.assert_allclose(scores[:, 0], exact, rtol=0.02)

    path = tmp_path / "sq.qann"
    mv.save(path)
    loaded = qann.load(path, mmap=True)
    assert loaded.sq_bits == 8 and not loaded.mapped
    np.testing.assert_array_equal(loaded.batch_query(data["queries"], 10)[0], ids)
    reopened = qann.open(tmp_path / "store")
    assert reopened.sq_bits == 8
    np.testing.assert_array_equal(reopened.batch_query(data["queries"], 10)[0], ids)

    with pytest.raises(ValueError):
        qann.MultiVectorIndex(qann.FlatIndex(DIM, metric=IP)).enable_sq(8)
