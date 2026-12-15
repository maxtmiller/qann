# QANN: Architecture & File Reference

## Overview

QANN (Quantized Approximate Nearest Neighbors) is a C++20 vector search library with a Python extension module, `qann`, built on nanobind. The C++ API lives in namespace `vecengine` under `include/vecengine/`. It has three layers:

1. **Distance kernels**: squared L2, cosine distance and inner product with scalar, AVX2+FMA, AVX-512 and ARM NEON paths, selected at compile time.
2. **Quantization and clustering**: a shared k-means helper (BLAS-accelerated when a CBLAS is available), a Product Quantization (PQ) codebook and an 8- / 4-bit scalar quantizer (SQ).
3. **Indexes**: `FlatIndex` (exact brute force), `IVFIndex` (inverted file, optionally PQ- or SQ-compressed), `HNSWIndex` (graph, optionally SQ-compressed) and `RefineIndex` (exact re-ranking wrapper), behind a common `DenseIndex` interface; `InvertedIndex` (exact sparse search) and `SparseApproxIndex` (approximate) behind `SparseIndex`; both families share `IndexBase`.

All arithmetic lives in C++. Python gets zero-copy access to NumPy arrays via `nb::ndarray`. `benchmarks/bench_indexes.py` measures recall vs QPS on the SIFT datasets.

---

## Directory Structure

```
qann/
├── .github/workflows/ci.yml        # build + test (Ubuntu, macOS), recall gate
├── .github/workflows/wheels.yml    # cibuildwheel wheels, published to PyPI on v* tags
├── CMakeLists.txt                  # build orchestrator
├── build.sh                        # configure + build + test in one command
├── pyproject.toml                  # PEP 517 packaging (scikit-build-core)
├── include/vecengine/              # public API
│   ├── aligned_allocator.hpp       # std::allocator with 32/64-byte alignment
│   ├── distance.hpp                # distance function declarations
│   ├── distance_inl.hpp            # inline compile-time SIMD dispatch
│   ├── index.hpp                   # IndexBase, DenseIndex + Neighbor
│   ├── metadata.hpp                # Metadata columns, Expr filters, detail::MetadataStore
│   ├── flat_index.hpp              # exact brute-force index
│   ├── ivf_index.hpp               # IVF index, optional PQ
│   ├── hnsw_index.hpp              # HNSW graph index
│   ├── pq.hpp                      # PQCodebook + PQDistance
│   ├── sq.hpp                      # SQ: 8- and 4-bit scalar quantizer used by HNSWIndex
│   ├── refine_index.hpp            # exact re-ranking wrapper
│   ├── journal.hpp                 # Journal: write-ahead log + checkpoints behind persist() / qann.open (#145)
│   ├── vector_store.hpp            # a RefineIndex's raw vectors, in RAM or mapped from its file (issue #58)
│   ├── sparse_index.hpp            # SparseIndex: base of the sparse indexes, SparseRows input
│   ├── inverted_index.hpp          # InvertedIndex: exact search over sparse vectors
│   ├── sparse_approx_index.hpp     # SparseApproxIndex: approximate search over sparse vectors
│   ├── fusion.hpp                  # fuse: reciprocal rank or linear fusion of ranked results (hybrid search)
│   ├── hybrid_index.hpp            # HybridIndex: a dense and a sparse index over the same documents, fused
│   ├── multi_vector_index.hpp      # MultiVectorIndex: token vector sets per document, MaxSim search (issue #61)
│   └── index_factory.hpp           # make_index() + IndexOptions, save_index() / load_index()
├── src/
│   ├── distance.cpp                # scalar / AVX2 / NEON kernels
│   ├── kmeans.hpp / kmeans.cpp     # internal k-means helper (not public API)
│   ├── parallel.hpp                # internal parallel_for (not public API)
│   ├── serialize.hpp               # internal binary I/O helpers + file header (not public API)
│   ├── sparse_lists.hpp            # format-11 posting lists of both sparse indexes: save, load, map
│   ├── fast_scan.hpp / fast_scan.cpp  # 4-bit PQ block layout, uint8 tables, NEON / AVX2 / SSSE3 / scalar kernels
│   ├── rotation.hpp / rotation.cpp    # PCA-balanced rotation for IVF-PQ: Jacobi eigensolver, eigenvalue allocation
│   ├── id_map.cpp                  # IdMap: slots <-> user ids, deletions
│   ├── metadata.cpp                # Expr filters, MetadataStore columns: evaluate to slot bits, compact, save/load
│   ├── index.cpp                   # IndexBase metadata calls, DenseIndex::add_batch / query_batch
│   ├── pq.cpp
│   ├── sq.cpp                      # SQ train / encode / decode, NEON / AVX2 distance
│   ├── flat_index.cpp
│   ├── ivf_index.cpp
│   ├── hnsw_index.cpp
│   ├── refine_index.cpp
│   ├── sparse_index.cpp            # SparseIndex::add_batch / query_batch, canonical rows
│   ├── inverted_index.cpp
│   ├── sparse_approx_index.cpp
│   ├── fusion.cpp
│   ├── hybrid_index.cpp
│   ├── multi_vector_index.cpp
│   ├── vector_store.cpp
│   ├── journal.cpp                 # log records, CRC-32C, group-commit fsync, checkpoints, replay
│   └── index_factory.cpp
├── tests/
│   ├── test_distance.cpp           # Catch2 v3 tests for every layer
│   ├── test_serialize.cpp          # save/load round trips and corrupt-file rejection
│   ├── test_id_map.cpp             # IdMap, custom ids, deletion and compaction per index, format v2/v3
│   ├── test_fast_scan.cpp          # fast-scan packing, kernels, table rounding, IVF fast-scan
│   ├── test_hnsw.cpp               # HNSW recall, determinism, deletion, compaction, save/load, parallel build, SQ
│   ├── test_ivf_sq.cpp             # IVF SQ8/SQ4: recall, API checks, save/load, corrupt files, compaction, cosine
│   ├── test_metadata.cpp           # metadata store, every filter operator, nulls, where == allowed on every index, save/load, corrupt files, SQL parser (fuzzed against three-valued logic)
│   ├── test_rotation.cpp           # eigensolver, PCA-balanced rotation, rotated IVF-PQ recall, save/load, corrupt files
│   ├── test_filter.cpp             # filtered search on every index: recall vs filtered brute force, tiny / empty / full sets, ids, deletes
│   ├── test_metric.cpp             # cosine metric: exact ranking, normalize_rows, zero vectors, save/load, format v4 files
│   ├── test_inner_product.cpp      # inner product: kernels, exact ranking on every index type, HNSW vs explicit L2 transform, PQ, save/load
│   ├── test_python.py              # pytest smoke, save/load, ids and threading tests
│   ├── test_persist.py             # persist / qann.open: replay of every write type, checkpoints, mmap, torn logs, a killed writer
│   ├── test_sparse.cpp / .py       # InvertedIndex and SparseApproxIndex against brute-force dot products, input forms, ids, filters, compaction, save/load, corrupt files
│   ├── test_fusion.cpp / .py       # RRF and linear scores, weights, ties, padding, batches; qann.fuse input forms and a dense + sparse hybrid
│   ├── test_mmap.cpp               # mapped RefineIndex, IVF float / SQ lists and sparse posting lists vs read in: queries, adds, removes, compaction, saving over the mapped file, row alignment
│   ├── test_multi_vector.cpp / .py # MultiVectorIndex vs brute-force MaxSim on every token index kind, filters, all-or-nothing adds, remove / compact / save / mmap, corrupt files, persist, concurrency
│   ├── test_hybrid.cpp / .py       # HybridIndex vs standalone indexes fused by hand, filters, all-or-nothing adds, remove / compact / save for every part kind, corrupt files, concurrency, a macOS-saved file
│   ├── load_dense.hpp              # test helpers: load_index() / make_index() checked to give a DenseIndex
│   └── data/                       # index files saved by 0.1.0a4 (v1), 0.1.0a6 (v2), 0.1.0a7 (v3), 0.1.0a10 (v4), 0.1.0a11 (v5), macOS-made SQ8 / SQ4 files (v6), IVF SQ (v7), rotated IVF (v8), inner product, metadata and sparse files (v9) + their results
├── benchmarks/
│   ├── bench_distance.cpp          # Google Benchmark distance kernels
│   ├── bench_indexes.py            # recall vs QPS on SIFT
│   ├── compare.py                  # ref vs working tree: recall, QPS, build times
│   ├── hnsw_m_sweep.py             # HNSW recall and QPS by M on GloVe-100 and SIFT1M (issue #33)
│   ├── filter_selectivity.py       # filtered search recall and QPS vs selectivity on SIFT1M (issue #37)
│   ├── profile_query.cpp           # per-section query time breakdown on SIFT1M (VECENGINE_PROFILE=ON)
│   ├── profile_fastscan.cpp        # per-section single-query profile of IVF fast-scan under a RefineIndex (VECENGINE_PROFILE=ON)
│   ├── filter_sweep.cpp            # thresholds for choosing how a metadata filter is evaluated (issue #72)
│   ├── where_cost.py               # single-query where= cost: filter evaluation vs search (issue #72)
│   ├── sparse_bm25.py              # InvertedIndex BM25 on BEIR: QPS and nDCG@10, pruning off and on (issue #59)
│   ├── sparse_bigann.py            # InvertedIndex and SparseApproxIndex on the big-ann sparse track (SPLADE, issue #59)
│   ├── hybrid_beir.py              # BM25, dense and HybridIndex nDCG@10 / recall@100 on BEIR (fastembed embeddings, issue #60)
│   ├── multi_vector_beir.py        # MultiVectorIndex on BEIR with ColBERT token vectors: recall vs exact MaxSim, nDCG@10, latency, size (issue #61)
│   ├── multi_vector_vibe.py        # MultiVectorIndex on VIBE's cqadupstack ColBERT token sets (48.8M tokens): exact MaxSim ground truth, recall, latency (issue #61)
│   ├── rag_matrix.py               # RAG matrix: index x compression x filters x hybrid, quality / latency / memory / build (issue #143)
│   ├── fastscan_recall.py          # recall of 4-bit codes and uint8 tables on SIFT1M (fast-scan study)
│   ├── fastscan_bench.cpp          # NEON fast-scan kernel vs the scalar ADC scan (ARM only)
│   ├── baseline_siftsmall.json     # recall baseline for the CI gate
│   ├── data/                       # downloaded datasets (git-ignored)
│   └── results/                    # CSV + PNG output (git-ignored)
└── bindings/python_bindings.cpp    # nanobind module
```

---

## Layer 1: Distance Kernels

### `distance.hpp` / `distance_inl.hpp` / `distance.cpp`

```cpp
float l2_distance(const float* a, const float* b, size_t n);      // squared L2
float cosine_distance(const float* a, const float* b, size_t n);  // 1 - cos(a, b)
```

`l2_distance` returns **squared** L2. It ranks neighbors identically to true L2 and skips the `sqrt`. Every index and PQ distance in this repo is squared L2 internally; `Metric::Cosine` reuses it on unit vectors (see `DenseIndex`). `inner_product` (same three paths) serves `Metric::InnerProduct`.

The unsuffixed functions dispatch at compile time in `distance_inl.hpp`:

| Build | Path |
|---|---|
| x86-64 Release (`-mavx2 -mfma`) | `_avx2`: 8 floats per iteration, `_mm256_fmadd_ps` |
| arm64 (Apple Silicon, Graviton) | `_neon`: 4 floats per iteration |
| anything else | `_scalar` |

The `_scalar`, `_avx2` and `_neon` symbols always exist (non-native paths forward to scalar) so tests and benchmarks can call any of them directly. There is no runtime CPU detection, function pointer or virtual call.

These kernels live in `distance.cpp` and are not inlined into other translation units, so each call has a fixed overhead. That is negligible on full-length vectors (128 floats) but dominates on 4 to 16 float PQ slices, which is why the PQ table builds below avoid calling them per centroid.

Cosine returns `1.0f` for zero-magnitude inputs rather than dividing by zero.

### `aligned_allocator.hpp`

`AlignedAllocator<T, Align>` uses `posix_memalign` (or `_aligned_malloc` on MSVC). Aliases: `AVX2Vector<T>` (32-byte) and `AVX512Vector<T>` (64-byte). Used by the benchmarks; the indexes use plain `std::vector` and unaligned loads.

---

## Layer 2: Clustering and Quantization

### `src/kmeans.hpp` / `kmeans.cpp` (`vecengine::detail`)

Shared by `IVFIndex` and `PQCodebook`, so Lloyd's algorithm exists exactly once.

```cpp
KMeansResult kmeans(const float* data, size_t n, size_t stride, size_t d, size_t k, size_t max_iters);
void assign_nearest(const float* data, size_t n, size_t stride, const float* centroids, size_t k, size_t d, uint32_t* out);
size_t nearest_centroid(const float* point, const float* centroids, size_t k, size_t d);
```

- Point `i` is the `d` floats at `data + i * stride`. `stride` and `d` are separate so PQ can cluster one subspace slice of every row in place: pass `data + s * sub_dim`, `stride = dim`, `d = sub_dim`. IVF passes `stride = d = dim`.
- Returned centroids are packed (`k * d`, centroid `c` at `c * d`), never strided.
- Init picks `k` distinct random points (partial Fisher-Yates). Empty clusters are handled by `reseed_empty_clusters`: one pass keeps the E furthest points (distance to their assigned centroid, skipping points within `1e-6`) in a size-E min-heap, and each of the E empty clusters gets a distinct one. If the heap runs out, the largest cluster is split FAISS-style [4]: its centroid is copied and the two copies are scaled by `1 ± 1/1024`, and its size is halved so the next split picks another cluster.
- A final assignment pass runs after the last update, so `assignments` match the returned `centroids`. IVF relies on this to compute PQ training residuals.

**Assignment is ~99.9% of k-means time**, so it is done in bulk by `assign_nearest`:

- **With BLAS (`VECENGINE_USE_BLAS`)**: `argmin_c ‖x − c‖² = argmin_c (‖c‖² − 2 x·c)`, and the `x·c` terms for a block of 1024 points against all centroids are one `cblas_sgemm` call. On Apple that is Accelerate, which runs on the M-series matrix unit; elsewhere any BLAS that ships `cblas.h` (OpenBLAS, netlib CBLAS). `lda = stride` lets PQ subspaces use strided input without copying. The per-row argmin is branchless (conditional selects).
- **Without BLAS**: falls back to `nearest_centroid` per point.

Measured on SIFT's 100k learn set: IVF assignment (k = 1000) 1.54 s → 0.086 s (18×), PQ subspaces 2.9 to 3.7×, with identical assignments. The `‖c‖² − 2x·c` scores are only used for ranking, never as distances.

`nearest_centroid` is the single-point scan, still used by `IVFIndex::add`. `IVFIndex::add_batch` uses `assign_nearest`.

`kmeans` takes an optional `seed`; without one it seeds from `std::random_device`, so training is non-deterministic run to run. `IVFIndex::train` and `PQCodebook::train` take an optional seed too (Python: `train(x, seed=1)`): coarse k-means uses `seed`, PQ uses `seed + 1` onward, one per subspace. With the same seed and the same BLAS, results are bit-identical, which the recall gate relies on.

### `pq.hpp` / `pq.cpp`: `PQCodebook`

Product quantization [1]: splits a `dim`-vector into `m = num_subspaces` slices of `sub_dim = dim / m` floats and quantizes each slice to one of `K = centroids_per_subspace` (max 256) centroids. A vector becomes `m` bytes: at `dim = 128`, `m = 16` that is 512 bytes down to 16.

| Member | Layout | Used by |
|---|---|---|
| `centroids_` | `m * K * sub_dim`, `[subspace][centroid][dim]` | reading whole centroids |
| `centroids_t_` | `m * sub_dim * K`, `[subspace][dim][centroid]` (transposed copy) | ADC and SDC table builds |
| `sdc_table_` | `m * K * K`: distance between centroids `c1`, `c2` of subspace `s` at `s*K*K + c1*K + c2` | `distance_sdc` |

All three are built in `train()`.

- `train(vectors, n)`: one `kmeans` call per subspace, run in parallel with `parallel_for`, then the transposed copy, then `sdc_table_`.
- `compute_adc_table(query, out)` + `distance_adc(table, code)`: **ADC**. The caller-provided `out` holds `m * K` distances from each query slice to every centroid (`table[s * K + c]`); the distance is `m` lookups. `distance_adc` is defined in the header so it inlines into the IVF scan loop.
- `compute_inner_table(query, out)` and `compute_list_term(c, out)`: the two halves of IVF's precomputed tables (see `IVFIndex`), in the same `[s * K + c]` layout. The first gives `−2⟨q_s, y_sj⟩`, the second `‖y_sj‖² + 2⟨c_s, y_sj⟩` for one coarse centroid `c`. Both use the `centroids_t_` loop shape.
- `encode(vec)`: builds the ADC table for `vec`, then takes the argmin of each subspace's row (a vectorized min pass, then a short search for its position).
- `distance_sdc(query_code, code)`: **SDC**. Both sides are codes; `m` lookups into `sdc_table_`, no float math.

**Why `centroids_t_`:** the table loops compute, for one dimension, `out[c] += (q_d − centroid_c[d])²` over all `K` centroids. In `[dim][centroid]` order those `K` values are contiguous, so the compiler vectorizes across centroids with no function calls or horizontal sums. The previous version made `K * m` separate `l2_distance` calls on 4 to 16 floats each (8,192 calls for m = 32). The change made ADC queries 2.0× (m = 8) to 3.6× (m = 32) faster on siftsmall with identical results.

Both distances work because squared L2 decomposes across disjoint slices: `‖a − b‖² = Σₛ ‖aₛ − bₛ‖²`. ADC keeps the query exact and is more accurate; SDC quantizes both sides.

`PQDistance { ADC, SDC }` lives here and selects the mode in `IVFIndex`.

### `src/fast_scan.hpp` / `fast_scan.cpp` (`vecengine::detail`): PQ fast-scan

With 16 centroids per subspace a code is 4 bits, and a row of the ADC table is 16 entries. Rounded to bytes, a row fits one 128-bit register, so one shuffle instruction (`vqtbl1q_u8` on NEON, `_mm_shuffle_epi8` on SSSE3) does 16 table lookups at once. AVX2's `_mm256_shuffle_epi8` shuffles each 128-bit lane separately, so one instruction does the 16 lookups of two adjacent subspaces (their table rows and codes are adjacent 16-byte runs), which is why fast-scan needs an even `m`. This is the fast-scan technique of André et al. [3]; FAISS implements it as `IndexIVFPQFastScan` [4].

- **Block layout.** `IVFIndex` stores a fast-scan list's codes in blocks of `kFsBlock = 32` vectors, `fs_block_bytes(m) = m * 16` bytes each: per subspace, 16 bytes where byte `j` holds vector `j` in its low nibble and vector `j + 16` in its high nibble. The last block is zero-padded; the list's `ids.size()` says how many entries are real. `fs_set` / `fs_get` write and read one code (used by `add`, `add_batch`, `compact` and tests; never in the scan).
- **`quantize_lut(table, m, lut, scale, offset)`** rounds the `m × 16` float table: each row is shifted by its minimum (rows can be negative with precomputed tables, since `C = −2⟨q, y⟩`), and one scale for all rows makes the widest row span 0..`kLutMax` = 63 (`scale = 1` if every row is flat). A distance is `sum / scale + offset`, where `offset` is the sum of the row minimums, accurate to `m / (2 · scale)`.
- **`fast_scan_block(lut, block, m, out)`** writes the 32 `uint16_t` sums of a block: per subspace, two lookups (low nibbles, high nibbles); the lookups of up to 4 subspaces are added in bytes, then widened into four 8-lane accumulators. `m <= kFsMaxSubspaces` (1024) keeps the sums below 65536 (1024 × 63 = 64,512). The AVX2 version sums 4 subspaces per lane (8 per register) before widening and adds the two lanes at the end. The NEON, AVX2 and SSSE3 versions must equal `fast_scan_block_scalar` exactly (tested, including all-`kLutMax` tables and `m` not a multiple of 8).
- **Why 63, not 255.** The kernel is bound by vector arithmetic, not memory, and with byte-wide entries the four widening adds per subspace were half its work. Capping entries at 63 lets four subspaces share one set of widening adds (4 × 63 = 252 fits a byte), 1.22× faster per block at `m = 64`. Rounding error grows 4× to `m / (2 · scale)` with the smaller scale; on SIFT1M PQ64×4 recall@10 without re-ranking moves 0.638 → 0.635 at `nprobe = 16`, and with `k_factor = 16` it is unchanged (0.931, 0.995 at 64).
- **`fast_scan_block_mask(lut, block, m, limit, out)`** is the same kernel plus the threshold test: it compares the four accumulators with `limit` while they are in registers and returns a 32-bit mask, bit `v` set when `out[v] < limit` (NEON: compare, keep one power-of-two weight per lane, horizontal add; SSSE3: flip the top bit so a signed compare orders unsigned values, pack to bytes, `movemask`). The scan converts the k-th-best distance to `ceil((threshold − offset) · scale)`, drops the padding bits, and visits only set bits with `countr_zero`.
- `quantize_lut` has a NEON version (four floats per instruction for the row min/max and the rounding) that matches `quantize_lut_scalar` byte for byte; it takes ~0.15 µs per list instead of ~0.6 µs at `m = 64`. The SSE and AVX2 versions (4 and 8 floats per instruction) match it the same way. Rounding is half to even (`std::nearbyint`), one instruction everywhere (`vcvtnq_u32_f32`, `_mm256_cvtps_epi32`); half away from zero, as `lround` does, took six on x86. The row minimums go into `offset` through 4 interleaved partial sums rather than one chain of `m` dependent adds, in the same order on every platform. The AVX2 version finds the row minimums and maxima 8 rows at a time: each row's two halves are combined, then a transposing tree of unpacks, shuffles and lane swaps reduces 8 rows' registers to one register of 8 results (14 shuffles and 7 ops per 8 rows, against 24 and 24 reducing each row on its own, with shorter dependency chains and the per-row bookkeeping done in vectors). `build_quantize_lut` takes an IVF list's precomputed parts instead of a finished table: on AVX2 it adds `B + C` (and `A` on the first row) as that first pass reads each row, saving a pass over the table; elsewhere it sums, then calls `quantize_lut`. Both are bit-identical to the scalar version. On the x86 VM (fashion-mnist, `nlist` 256, `m` 392, `nprobe` 32, `k_factor` 8), building and rounding the tables went from 74.4 to 51.0 µs per query and the query from 215.9 to 187.5 µs, at recall 0.9999 either way (#62). Fusing the sum this way had been slower on the M3, so NEON keeps the two steps.

Measured on SIFT1M (`benchmarks/fastscan_recall.py`, with 8-bit tables): rounding the tables to bytes costs no recall (0.482 vs 0.482 for PQ32×4, 0.672 vs 0.673 for PQ64×4, flat PQ over 100k vectors). The 4-bit codes do cost recall before re-ranking (PQ64×4 0.638 vs PQ32×8 0.706 at the same 32 bytes), but with re-ranking (`k_factor = 16`) PQ64×4 matches PQ32×8: 0.931 vs 0.932 at `nprobe = 16`, 0.995 vs 0.995 at 64.

### `sq.hpp` / `sq.cpp`: `SQ` (`vecengine::detail`)

Scalar quantization with `bits` = 8 or 4, used by `HNSWIndex::enable_sq()`. `train` sets each dimension's range to the min and max of the sample: `vmin[d]` is code 0 and `step[d] = (max - min) / max_code()` the spacing (`max_code()` is 255 or 15; `step` is 0 for a constant dimension, which then always encodes as 0). 8-bit codes take one byte per dimension; 4-bit codes are packed two per byte, dimension `2i` in the low nibble of byte `i` and `2i + 1` in the high nibble, so a vector takes `code_bytes()` = `ceil(dim / 2)` bytes and an odd `dim` leaves the last high nibble 0. `encode` rounds to the nearest level and clamps values outside the range; `decode` returns `vmin + code * step`, so a decoded value is within `step / 2` of the original inside the range. `distance(q, code)` is the squared L2 from a float query to the decoded vector without writing it out. Both widths share one scoring path: NEON widens 16 one-byte codes to four float lanes and computes `q - (vmin + c * step)` with FMAs into two accumulators, and for 4 bits it first splits 16 packed bytes into low and high nibbles and interleaves them (`vzip1q_u8` / `vzip2q_u8`) into 32 one-byte codes in dimension order. AVX2 does the same 8 dimensions at a time (`_mm_unpacklo_epi8` for the nibbles). A scalar loop handles the tail. Unlike PQ there are no codebooks: each dimension is independent, so nothing needs k-means, and SQ8 loses far less than PQ at 4x compression; SQ4's 16 levels are coarse enough that it needs re-ranking.

---

## Layer 3: Indexes

### `index.hpp`: `IndexBase` and `DenseIndex`

Indexes form two families under `IndexBase`, which holds what doesn't depend on the vectors' form: the `IdMap` accessor, `remove`, `compact`, `save`, `size` / `slots`, the metadata store and its methods, `where_filter`, the mutex and the `wrapped()` flag. `DenseIndex` (named `Index` before 0.1.0a24) adds dense vectors: `dim`, `metric`, the float `add` / `query` methods and the `*_impl` hooks, implemented by `FlatIndex`, `IVFIndex`, `HNSWIndex` and `RefineIndex`. `SparseIndex` (`sparse_index.hpp`) is the sparse family, implemented by `InvertedIndex` and `SparseApproxIndex`. Each class is one search algorithm, fixed at construction; search settings are setters. The Python bindings mirror the tree: `qann.IndexBase` carries `save`, `remove`, `compact`, `size` and the metadata methods, `qann.DenseIndex` and `qann.SparseIndex` add `add` / `query` / `batch_query` for their kind of vectors, and `qann.Index` is kept as an alias of `qann.DenseIndex` (`m.attr("Index")`; the stubs show it as a `TypeAlias`).

```cpp
void add(span<const float> vec);                  // non-virtual: prepare for the metric, then *_impl
void add_batch(span<const float> vecs, size_t n, const int64_t* ids = nullptr, const Metadata& metadata = {});
vector<Neighbor> query(span<const float> vec, size_t k) const;
vector<vector<Neighbor>> query_batch(span<const float> queries, size_t num_queries, size_t k) const;
vector<Neighbor> query(span<const float> vec, size_t k, span<const int64_t> allowed) const;     // filtered
vector<vector<Neighbor>> query_batch(span<const float> queries, size_t num_queries, size_t k,
                                     span<const int64_t> allowed) const;
vector<Neighbor> query(span<const float> vec, size_t k, const Expr& where) const;              // metadata filter
// also query(vec, k, where, allowed) and query_batch(..., where) / query_batch(..., where, allowed)
vector<std::pair<std::string, ColumnType>> metadata_schema() const;
Metric metric() const noexcept;
virtual size_t remove(span<const int64_t> ids) = 0;
virtual size_t compact() = 0;                   // frees deleted slots, ids unchanged
virtual void save(std::ostream& out) const = 0;
virtual size_t slots() const noexcept = 0;      // current slots, including deleted
virtual bool custom_ids() const noexcept = 0;
virtual bool ids_are_slots() const noexcept = 0;
virtual size_t size() const noexcept = 0;       // live vectors
virtual size_t dim() const noexcept = 0;
```

`Neighbor { size_t index; float distance; }`. Results are sorted nearest first.

**Metrics.** `Metric { L2, Cosine, InnerProduct }` is fixed at construction (`metric_`, set by each constructor, a `RefineIndex` copying its base's). For unit vectors `‖a − b‖² = 2 (1 − cos(a, b))`, so cosine needs no new search code: the public `add`, `add_batch`, `query` and `query_batch` are non-virtual and, for `Cosine`, copy the input through `normalize_rows` (each row scaled to unit length; a zero row throws `invalid_argument`), call the index's private virtual `add_batch_impl` / `query_impl` / `query_batch_impl`, and halve the returned squared L2 into `1 − cos`. `IVFIndex::train` normalizes its training set the same way, so clusters are learned on unit vectors. Normalizing happens exactly once per vector: a `RefineIndex` (a friend of `DenseIndex`) passes its already prepared vectors to the base's `*_impl` methods rather than its public ones, and the default `query_batch_impl` calls `query_impl` per row. (Normalizing a unit vector again can change its last bits, which would make `query` and `query_batch` disagree.)

`Metric::InnerProduct` can't be reduced to L2 at the edge, so the `*_impl` methods score by `-(a . b)` themselves, smallest first like the other metrics: `DenseIndex::exact_score` (squared L2, or `-inner_product`) for Flat, RefineIndex's re-ranking and IVF's float lists and coarse probing; `SQ::inner_product` (the same decode loop as `SQ::distance`) for SQ codes. HNSW searches by `-(q . x)` but links stored vectors as if each had an extra coordinate `sqrt(M^2 - |x|^2)` (Bachrach et al. [7]) (`HNSWIndex::Probe`; only `|x|^2` per slot is kept and `M` is recomputed on add, compact and load). IVF keeps L2 k-means and assignment and probes by `-(q . c)`; for PQ the table of `-(q_s . y_sj)` doesn't depend on the list, so `scan` builds (and for fast-scan quantizes) it once per query and adds each list's `-(q . c)`, with no precomputed tables and no SDC. The measurements behind these choices are in the comments on `HNSWIndex::Probe` and `IVFIndex::Probe`, and on #27.

**Slots and ids.** Every added vector gets a *slot*: its position in storage (0, 1, 2, ... in insertion order). Indexes store and scan slots internally (IVF lists hold slots; `RefineIndex` finds its raw vector by slot). Slots only change in `compact()`, which renumbers them in order. The id users see is separate: with `custom_ids` it is the id passed to `add_batch`; otherwise it is the slot until the first compaction, and the original slot number after it. `Neighbor::index` always reports the id. `add_batch` must keep slots in input order: row `i` of a batch gets the next slot.

**Filtered search.** The `allowed` overloads turn the ids into a `detail::SlotFilter` once per call (`id_map().filter(allowed)`: one bit per slot plus the count of set bits; unknown, deleted and repeated ids are dropped), and every query of a batch shares it. A count of 0 returns empty rows without calling the index. Otherwise the filter goes to `query_impl` / `query_batch_impl` as a pointer, `nullptr` meaning unfiltered, and every index tests `filter ? filter->test(slot) : !is_deleted(slot)` where it used to test only `is_deleted`: deleted slots are never in the filter, so one test covers both. Filtering happens during the search, like deletion, so a selective filter still fills the top k. Per index: `FlatIndex` walks the set bits (`for_each`) instead of every slot; `IVFIndex` keeps probing past `nprobe` (see below); `HNSWIndex` treats disallowed nodes like deleted ones, or scores the allowed slots directly when there are few; `RefineIndex` builds the filter from its own id map and passes it to the base unchanged (its slots are the base's), asking for `min(k * k_factor, count)` candidates. Each index exposes its `IdMap` through a private `id_map()` override.

**Reading vectors back** (issue #110). `IndexBase::ids()` lists every live id, ascending: a pass over the `IdMap`'s slots plus a sort, since custom ids needn't follow slot order. `DenseIndex::get_vectors(ids)` resolves ids with `IdMap::slots_of` (throws on unknown, deleted or repeated ids, like `get_metadata`) and copies each slot's floats through the private virtual `stored_vector(slot)`. Indexes that keep floats override it and `stores_vectors()`: `FlatIndex`, `HNSWIndex` without SQ and `RefineIndex` index their row-major `data_`, and an `IVFIndex` without PQ or SQ finds the slot's list and position through `slot_list_` / `slot_pos_`. The rest return `false` and `get_vectors` throws `invalid_argument`. Results are copies, not views, because `add` and `compact` reallocate the storage. Cosine indexes store, and so return, unit-length vectors.

**Metadata** (`metadata.hpp`, `src/metadata.cpp`, issue #38). `IndexBase` owns a `detail::MetadataStore metadata_`: named columns aligned to slots (row `s` belongs to slot `s`), each `Int64`, `Float64` or `String` (dictionary-encoded: `dict` holds each distinct string once, rows hold `uint32` codes) with a null flag per row. The non-virtual `add_batch` runs `metadata_.check()` (lengths, names, a column keeps its type), then `add_batch_impl`, then `metadata_.append()`, so a throw from either side leaves both unchanged. A column first seen in an add is backfilled with nulls for the earlier rows, and a column an add leaves out gets nulls. A `RefineIndex` calls its base's `add_batch_impl` directly, so the base's store stays empty and the metadata lives in the `RefineIndex`, next to its user ids. `remove` needs nothing (filters drop deleted slots); every `compact_impl` and `RefineIndex::compact` apply the same remap to the columns. A `MetadataColumn` may carry `valid` flags (empty means no nulls; Python's `None` sets them). Int values fit a `Float64` column (converted in `write_row`); the reverse throws. `IndexBase::update_metadata` (issue #73) resolves ids with `IdMap::slots_of` (throws on unknown, deleted or repeated ids), runs `check_update` (a column the store lacks is an error; `add_metadata_column` creates a column of a given type, all null, all one default, or filled for given ids through the same `slots_of` + `update` path, validated by `check_new` before the column exists; `drop_metadata_column` erases one), then `MetadataStore::update` overwrites those rows in place, so it is O(rows changed) with no file-format change. `IndexBase::get_metadata` (issue #77) resolves ids the same way and `MetadataStore::get` copies those rows out (strings looked up in `dict`, nulls as 0 / empty with `valid` cleared); the bindings turn number columns into `numpy.ma` masked arrays and string columns into lists with `None`. Replaced strings stay in the dictionary until compaction: `compact` rebuilds each dictionary from the remaining rows, and a compaction with nothing deleted still calls `drop_unused_strings`.

A filter is an immutable `Expr` tree (`compare`, `isin`, `is_null`, `&`, `|`, `~`; children are shared). `&` and `|` go through `Expr::join`, which merges children of the same op, so `a | b | c | ...` is one `Or` node with n children however it was built. Each `|` copies the left chain's children, so a chain built one term at a time is O(n²); `qann.any_of` / `qann.all_of` call `join` once over the whole list. Making `e = e | t` itself O(1) was considered and left out (#74): `|` would have to extend the left node in place, which is only safe when nothing else holds it, and from Python that means a reference-count check (NumPy's trick) tuned to nanobind's internals; if it misjudged, a filter held in another variable would change silently. Measured on an M3 (2026-10-29), the loop takes 2 ms at 1,000 terms and 1 s at 20,000, against 0.4 ms for `any_of`; long chains are rare, usually one column against many values (`isin`, one scan instead of n), and their per-query evaluation costs far more than building them. A C++-only rvalue overload of `|` / `&` would be safe if the C++ API ever needs it. Each node records its depth, and building one deeper than `Expr::kMaxDepth` (256) throws: `evaluate`, `to_string` and the destructor recurse per level, so this keeps them off the stack limit. The `where` overloads of `query` / `query_batch` call `where_filter()`: `MetadataStore::evaluate` turns the tree into one bit per slot (leaves scan their column into 64-bit words built in a register, with the operator chosen outside the loop and no branches per row; string leaves decide each dictionary entry once and look rows up by code; `&` / `|` / `~` combine words), ANDs in the `allowed` ids when given, and `IdMap::live()` clears deleted slots and counts. From there it is the `SlotFilter` of filtered search, so every index's filtered path, including HNSW's switch to exact scoring and IVF's extra probing, applies unchanged. Nulls fail every comparison and `In`; `Not` is a plain complement, so it includes them. Ints compare exactly against ints and as doubles against floats; a string column takes only strings. Measured on 1M rows (one query, `allowed` of one id so the search is free): 0.4 ms for an int, float or string comparison, 1.2 ms for three combined. `IndexBase::ids(where)` (#158) takes the same `where_filter()` with no search: it walks the set bits, maps each slot to its id and sorts, for callers that need the matching ids themselves (delete by filter, the LlamaIndex store's `get_nodes`).

**String rows per code** (#72 step 3). A pass over 1M rows costs ~0.4 ms however few rows match, which was 50-90% of a single filtered query on SIFT1M (`benchmarks/where_cost.py`). So each string column also keeps `rows_of`: for every dictionary code, its non-null rows, as an unordered `uint32` list while the code is rare and as a bitmap once it holds at least 1/32 of the rows and 64 rows (back to a list below 1/64; the 64-row floor stops a tiny first add from leaving bitmaps behind). Lists total at most 4 bytes a row; each bitmap is one bit per row. A string leaf adds up the matching codes' cost, `kScatterCost` (4) scanned rows per listed row and one per bitmap word, and uses them when that is less than the slot count, else falls back to the pass, so `!=` against one of many rare values still scans. `append` indexes its new rows, `update` removes the overwritten rows under their old codes before writing (batched per code, one pass over each list) and adds them under the new ones, and `drop_unused_strings` (so also `compact`), `add_column` and `load` rebuild it. `rebalance` then switches only the codes those rows touched, plus every code once the column has grown by a quarter since the last full pass, so a one-row add into a column of a million distinct strings doesn't walk the dictionary. `remove` needs nothing: deleted slots stay listed until compaction, and `IdMap::live()` clears them from the result as before. It is never saved, so the file format is unchanged.

The thresholds come from `benchmarks/filter_sweep.cpp` (M3, 1M rows, one string at a fraction p of random rows, 2026-10-30): the pass costs ~410 us at any p, a bitmap ~4 us at any p (mostly zeroing the result), and a list 1 us at 0.01%, 7 us at 1%, 27 us at 3% and 159 us at 10%. Per listed row that is 1.7-4.5x a scanned row (rising with p: rows added in order set bits in the same word back to back, a read-modify-write chain), hence `kScatterCost = 4`. A bitmap is faster than a list from about 0.5%, but costs one bit per row against 4 bytes per listed row, which break even at 1/32; switching at 1/32 instead of 0.5% gives up at most ~23 us per filter (a list between 0.5% and 3%) so that a code only takes a bitmap when it is no bigger than the list it replaces (at 0.5%, a bitmap is 6x its list).

**Sorted numeric rows** (#72 step 3). Each `Int64` / `Float64` column keeps `sorted`: its non-null rows (NaN left out) ordered by value, with the values they had then (`sorted_ints` / `sorted_floats`, 12 bytes a row in all). A comparison or `In` leaf binary-searches those values for each bound (`<`, `<=`, `>`, `>=` take a prefix or suffix, `=` and each `In` value a run) and sets the run's rows, when that is cheaper than the pass (`kSortedScatterCost` = 2 per row, against `kScatterCost` = 4 for string lists, since these rows come in random order and don't chain read-modify-writes on one word); `!=` always scans. Inside an `And`, `evaluate` hands all comparisons on one numeric column to `sorted_leaves` together and intersects their runs, so `year BETWEEN 2010 AND 2012` costs its matching rows even though `year >= 2010` alone matches most of the column; if the overlap is still too wide, each comparison is evaluated alone as before. The search uses the saved values, not the column, because an overwritten row may now hold anything: the binary search must see a sorted array. Rows added since the sort (`[sorted_rows, rows())`) and rows overwritten since (`stale`) are tested one by one: stale rows are first cleared from the result, then tested on their current value, so a row that moved into or out of range is right either way. `append` and `update` only extend that tail and `stale`, and `maybe_sort` re-sorts once they reach 1/8 of the rows, so a small add costs its own rows and re-sorting is amortized (measured 80-100 ms for 1M random floats on an M3, at most once per 12.5% growth). `compact`, `add_column` and `load` sort from scratch. The comparisons are the pass's own (`compare`, exact for an int column against an int, in double otherwise), and NaN never matches, so both paths agree; the numeric fuzz test checks that with ties, NaN, -0.0, ints past 2^53, the tail and stale rows. Measured with `benchmarks/filter_sweep.cpp` (M3, 1M floats, 2026-10-30): `price < t` costs 1.3 us at 0.01% of rows, 7 us at 1%, 59 us at 10%, 174 us at 30%, 292 us at 50%, and the pass 383 us above that.

**And narrowing** (#72 step 3). An `And` evaluates its children in order of how few rows they are estimated to match, and once few rows are left it tests only those. `evaluate` splits the children into parts: each child, except that the comparisons on one numeric column form one part (the BETWEEN case above). `estimate()` gives each leaf part its matches and cost without evaluating it: for a string leaf the matching codes' row counts (exact) and list or bitmap cost; for a numeric part the binary-searched runs plus the unsorted tail and stale rows (an upper bound); for `IsNull` and `!=`, the whole column. `estimate_tree` extends this to nested parts: an `And`'s fewest matches, an `Or`'s summed matches (capped at the column), a `Not`'s whole column, and summed costs. Parts run in ascending order of matches (a stable sort, so ties keep the filter's order). After the first, each leaf part either runs in full and is ANDed in as before, or, when the rows still set times `kTestCost` is less than its estimated cost, `narrow()` tests only those rows (iterating set bits, comparisons chosen outside the loop) and clears the ones that fail. A nested part gets the rows still set passed down (`evaluate_tree`'s `within`): an `Or` runs each branch only on the rows no earlier branch matched, a `Not` complements within them, and each leaf makes the same narrow-or-evaluate choice. Results don't depend on the order: `And` is commutative, every leaf still validates its column and values (an unknown column or a wrong-type value throws even when no rows are left), and `narrow` uses the pass's comparisons. A tested row's values are read out of order, so it costs more than a scanned row, and more on x86 than on ARM: forcing narrowing on and off for `tag = 'x' AND <condition>` on 1M rows, narrowing won up to about 20% of the rows for a numeric pass, 7% for string bitmaps and 4.5% for sorted rows on an M3, and 15%, 3% and 3% on an AMD EPYC 9J14 (#146). `kTestCost` is 5 on ARM and 8 on x86. `string_match` also looks `=` and `IN` values up in `code_of` instead of comparing every dictionary entry.

**Factoring.** Before evaluating, `evaluate` calls `factor()`, which pulls a condition shared by two or more `Or` branches out in front: `(a & x) | (a & y) | z` becomes `(a & (x | y)) | z`, so `a` is evaluated once and `x | y` only on its rows. It repeats with the condition found in the most branches (ties broken by `to_string`, so the result doesn't depend on hash order) until no two branches share one, and recurses into the pulled-out `Or`. Conditions are matched with `same()`, node by node, with `to_string` only as the hash key, so two conditions that print alike but differ can't be merged. A branch that is only the shared condition absorbs its group (`a | (a & x)` is `a`). The rows matched never change: the filter logic is two-valued (nulls fail every comparison, `~` is a plain complement), where `&` and `|` distribute exactly. Factoring can nest one level deeper per group, so if the result would pass `Expr::kMaxDepth` the filter is evaluated as given. Measured with `MetadataStore::evaluate` alone on 1M rows of `where_cost.py`'s metadata, this branch against main alternating three rounds on a loaded M3 (2026-10-30): `(category = 'c3' OR brand = 'b17') AND NOT (price >= 90)` 970 -> 245 us (the `Or` is now estimated at ~101k rows and runs first, then `price` is tested on those), `(category = 'c3' AND price < 50) OR (category = 'c3' AND year >= 2015)` 735 -> 425 us. A filter whose shared condition already leaves ~1k rows costs ~10 us more, the price of building the factored tree.

**Row lists for few rows.** Every step above works on a bitmap of all slots, so it costs a pass over `slots / 64` words however few rows are left: counting them, copying the mask for an `Or` branch, `narrow` scanning every word for its set bits. Once a filter's candidates drop below 1/32 of the slots (`few_rows`: a `uint32` row list is then smaller than the bitmap), `evaluate_tree` switches to `evaluate_rows`, which works on a sorted row list: an `And` filters it child by child (fewest estimated matches first), an `Or` gives each branch only the rows no earlier one matched and merges what they keep, a `Not` subtracts, and a leaf tests each row (`narrow` on a list) or, when its own evaluation is cheaper than testing the rows (`brand = 'b17'` through its 1k-row list), evaluates over the column and keeps the listed rows whose bit is set. The switch happens at the top of a nested part handed few rows and inside an `And` once its rows left get few; the bitmap is rebuilt once at the end. `evaluate_tree` also takes the count of `within`'s rows from its caller (an `And` counts as it ANDs, an `Or` as it clears matched rows) instead of counting it again. Measured with `MetadataStore::evaluate` on 1M rows, branch against main alternating three rounds on a quiet M3 (2026-10-30): `(brand = 'b17' AND price < 50) OR (brand = 'b17' AND year >= 2015) OR (brand = 'b17' AND category = 'c1')` 52.5 -> 26.7 us (before factoring it was ~43 us); filters whose candidates stay above 1/32 of the rows are unchanged (one ran ~10% slower after other filters in the same process, but the same alone over 300 rounds: 164 us both).

A full normal form (CNF, an `And` of `Or`s) was left out: it can grow the filter exponentially (`(a & b) | (c & d) | ...` doubles per term), and evaluation already costs about the rows each part touches, so only the targeted rewrite above pays. Measured on SIFT1M (2026-10-30, 1 thread, loaded machine): `category = 'c3'` (10%) 419 -> 12 us, `brand = 'b17'` (0.1%) 352 -> under 1 us, `category IN` 3 values 418 -> 22 us, `brand IN` 20 values 425 -> 13 us; int and float leaves are unchanged.

`Expr::parse` (issue #46) builds the same tree from a SQL `WHERE` clause, so evaluation and search are unchanged. It is a recursive-descent parser (`SqlParser` in `src/metadata.cpp`) over the string itself, with no separate token list: `or_expr` > `and_expr` > `not_expr` > `predicate`, so precedence is SQL's. SQL's `NOT` is three-valued (`NOT (price < 50)` is unknown, so excluded, where price is null), unlike `~`, so the parser never emits `Not` for it: it carries a `neg` flag down the recursion instead. A negated comparison flips its operator (`<` to `>=`), `AND` and `OR` swap (De Morgan), negated `IN` becomes `~In & ~IsNull`, and negated `BETWEEN` becomes `< lo | > hi`. `IS [NOT] NULL` is two-valued, so it may use `~`. Placeholders (`?` from a list, `:name` from a map) are replaced by values as they are read, so a value can't change the tree. Errors throw `std::invalid_argument` with the 1-based column. `AND` / `OR` chains are collected in a loop and joined once; only `NOT` and parentheses recurse, and the parser counts them against the same 256-level cap, so deeply nested input fails with a column instead of overflowing the stack. It also counts conditions (each `predicate`, so an `IN` list or a negated `BETWEEN` is one) against `Expr::max_conditions()` (default 1024, a process-wide atomic read once per parse), because each condition is one scan of its column per query; filters built through `compare` / `join` aren't limited, since they come from code rather than user strings. The Python binding takes an `Expr`, a string, or `(string, list | dict)` for `where=` and parses before taking the index lock.

### `id_map.hpp` / `id_map.cpp`: `IdMap` (`vecengine::detail`)

Each index owns one. It holds `labels_` (slot → id; empty while ids equal slots), `slot_of_` (live custom id → slot, for `remove` and duplicate checks), `next_id_` (the next auto id) and a deleted flag per slot.

- `check(n, ids)` validates an add without changing anything: ids present iff custom ids are on, each `>= 0` (`-1` is the padding id in batch results), no duplicates in the batch or among live ids, and at most `2^32 - 1` slots. `add` runs `check` and then commits.
- `remove(ids, removed_slots)` marks slots deleted and erases their ids from `slot_of_`, so a deleted id can be added again (it gets a new slot). Unknown and already deleted ids are skipped.
- `filter(ids)` builds the `SlotFilter` of a filtered query: the slots of the live ids among `ids`, found the same way `remove` finds them.
- `label(slot)` and `is_deleted(slot)` are inline: queries call them per candidate. `label` returns `labels_[slot]`, or the slot itself while `labels_` is empty.
- Auto ids: while `labels_` is empty and `next_id_ == slots_`, ids are slots and `add` is a counter bump. After a compaction `labels_` holds each slot's id, and `add` appends `next_id_++`. Auto ids are assigned in increasing order and compaction keeps order, so `labels_` stays sorted and `remove` finds a slot with `lower_bound` instead of a hash map (8 bytes per vector, only once compacted).
- `compact(keep_ids)` returns `remap` (old slot → new slot, or `kRemoved`), or `{}` when nothing is deleted. It drops deleted slots, moves each live label forward (`remap[old] <= old`, so in place), rewrites `slot_of_` and clears the deleted flags. `keep_ids = false` is for a `RefineIndex` base: `labels_` stays empty and `next_id_` is reset to the new slot count, so its ids keep equalling its slots.
- `ids_are_slots()`: auto ids, `labels_` empty and `next_id_ == slots_`. `RefineIndex` requires it of its base; it rejects custom ids and also a base that was compacted (or emptied by compaction) before being wrapped.

**Deletion is tombstoning; `compact()` reclaims.** `remove` moves nothing. Queries skip deleted slots *during* the scan (filtering a finished top-k would return fewer than k), so deleted vectors still cost a distance computation and keep their memory until `compact()`.

**Compaction.** `compact()` runs `id_map_.compact(true)` and then moves storage with the remap, keeping live entries in order, in place with a write pointer (no second copy; the remap is 4 bytes per old slot), then `shrink_to_fit`. Flat moves row `old` to row `remap[old]`. IVF filters each list's `ids` with its `codes` or `vecs`, rewrites the ids to their new slots and erases lists left empty; centroids, the PQ codebook and the precomputed tables don't depend on slots, so nothing is retrained. `RefineIndex::compact` compacts its id map, calls the base's private `compact_as_base()` (the same storage compaction with `keep_ids = false`), then moves its own raw rows. Both id maps have the same deleted set (`RefineIndex::remove` deletes the same slots in the base), so both compute the same remap. `HybridIndex::compact` does the same with both of its parts: every index that can be wrapped has `compact_as_base()`, including the sparse ones and `RefineIndex` itself (a `RefineIndex` can be a `HybridIndex`'s dense part). Results are bit-identical before and after, and a second call returns 0.

Defaults in `src/index.cpp`: `add_batch` calls `add` per row; `query_batch` calls `query` for each row in parallel via `parallel_for`. This is safe because `query` is `const` and touches no shared mutable state, and each result goes to its own slot. Subclasses override `add_batch` only when a whole batch allows a faster path (`IVFIndex`, `RefineIndex`).

### `src/parallel.hpp`: `parallel_for` (`vecengine::detail`)

`parallel_for(n, fn)` calls `fn(i)` once for each `i` in `[0, n)` on up to `num_threads()` `std::thread`s, the caller being one of them. With one thread (or `n <= 1`) it is a plain loop on the caller: no atomics, no threads, exceptions propagate directly. Workers take the next index from a shared atomic counter, so uneven per-item cost (IVF list sizes, M-series performance vs efficiency cores) doesn't leave threads idle. The first exception thrown by `fn` stops the other workers and is rethrown on the caller after all join. Threads are created per call; at batch and training granularity that cost is negligible, so there is no pool. Don't nest it: `fn` must not call `parallel_for` itself.

**Thread count** (`include/vecengine/threads.hpp`, `src/threads.cpp`): `set_num_threads(n)` sets one process-wide count in a relaxed `std::atomic`, safe to change while other threads query. `0` (the default) means one thread per core; `num_threads()` resolves `0` to `hardware_concurrency()` (at least 1) on every read without writing it back. It does not cap the BLAS library's own threads inside `sgemm`; use `VECLIB_MAXIMUM_THREADS` / `OPENBLAS_NUM_THREADS` for those.

### `flat_index.hpp`: `FlatIndex`

Exact search. Vectors stored row-major in one `vector<float>`, one row per slot. `query` scans every live slot (or, filtered, only the allowed ones) with a size-`k` max-heap, drains it back to front for ascending order and reports each slot's id. This is the ground truth for recall tests.

### `ivf_index.hpp`: `IVFIndex`

`IVFIndex(dim, nlist, nprobe = 10, custom_ids = false)`, with `nlist` in `[100, 65535]` (cluster IDs are `uint16_t`) and `nprobe` in `[1, nlist]`.

**Lifecycle:** `enable_pq(...)` or `enable_sq(bits)` (optional, not both) → `train(sample)` → `add(v)` for each vector → `query`. `train` learns the model only; it stores no vectors. Training vectors are not searchable unless they are also added.

- **`train`**: one `kmeans` call for the `nlist` coarse centroids. With PQ on, computes residuals `v − centroid(assignment)` from `kmeans`'s assignments and trains the codebook on them. With SQ on, `detail::SQ::train` learns each dimension's range from the sample itself (unit vectors for Cosine).
  - **Cosine trains spherical k-means** (#148): every centroid is scaled back to unit length after each update, so assigning and probing by L2 ranks lists by cosine. Plain means of unit vectors come out short for spread-out clusters (0.39-0.86 on landmark-dino-768), and L2 probing then passes over those lists. On landmark-dino-768 (VIBE, 761k, `nlist` 512, k = 100, x86 VM) plain IVF recall@100 at `nprobe` 16 went from 0.951 to 0.967 (FAISS's inner-product probing: 0.964). With fast-scan PQ384 + `RefineIndex(k_factor=4)` qann now matches FAISS's IVF-PQ fast-scan recall at every `nprobe` (0.967 vs 0.964 at 16), and is 0.84-0.95x its single-thread speed. L2 and InnerProduct are unchanged, and saved indexes keep the centroids they were trained with.
  - **Cosine scores PQ codes by inner product** (#148): `2 - 2 q.x = (2 - 2 q.c) - 2 sum_s q_s . r_s`, so one table per query (rounded once for fast-scan) serves every list, as for `Metric::InnerProduct`, and each list adds `|q - c|^2 + 1 - |c|^2`. The L2 table per list (`|q - c - r|^2`) was 16% of a landmark-dino query at PQ384 (build and round per probed list). Dropping `|x̂|^2`, which is about 1 but noisy in the codes, makes the order before re-ranking noisier: recall without re-ranking fell 0.07 on FiQA bge-384 and 0.02 on GloVe-100 at the same `nprobe`. At equal recall after re-ranking it is ahead: FiQA 1.35-1.6x faster from 0.90 to 0.98 recall@10 (M3, `k_factor` free), GloVe-100 level, and landmark-dino-768 (x86, k = 100) 9-22% faster than per-list tables and level with or ahead of FAISS's IVF-PQ fast-scan at every recall from 0.90 to 0.98 (3,793 vs 3,649 QPS at 0.90; 1,464 vs 1,440 at 0.98). Re-ranked results are exact either way; use a `RefineIndex`, typically with `k_factor` 4-8, when unrefined cosine PQ order matters.
  - **Cosine picks inner product or L2 tables per index** (#148, format 12): neither ranks better on all data. The one table per query rounds a table dominated by the part of `q` every candidate shares, which loses on data in a narrow cone, and dropping `|x̂|^2` loses where the codes' length errors are large. On VIBE (VM2, nlist 512, fast-scan m = d/2, nprobe 8, `k_factor` 2, recall@100) inner product against L2 tables: imagenet-clip-512 0.843 vs 0.949, landmark-nomic-768 0.921 vs 0.946, arxiv-nomic-768 0.886 vs 0.894; but glove-200 0.635 vs 0.592, inaturalist-2048 0.844 vs 0.829, yahoo-384, gooaq-768 and landmark-dino-768 level or ahead and 5-9% faster. `train()` decides (`pick_cosine_inner_product`): 200 sample rows query up to 20,000 others, each probing its nearest lists until about 2,000 candidate rows, scored both ways as queries score them (fast-scan's rounded tables included), and L2 tables are kept only when they put strictly more of the exact top 10 in their top 20. It picked the better path on all eight sets above. `cosine_inner_product` reads or overrides the choice; L2 tables use the precomputed terms like `Metric::L2`.
  - **Cosine takes PQ residuals against each list's mean** (format 13): the unit centroid still picks the list, but residuals, the precomputed list terms and each list's offset (`|q - e|^2`, or `2 - 2 q.e` with inner product) use `residual_centers_`, the plain mean of the list's training vectors. A spread-out cluster's unit centroid sits beyond its vectors, so residuals against it were larger and PQ ranked worse than L2 on the same unit vectors. glove-25 (nlist 256, every list probed, m 16 fast-scan, recall@10): 0.930 -> 0.945 at `k_factor` 8, 0.9990 -> 0.99975 at 64 (L2 on the unit vectors: 0.941, 0.9996). Five VIBE sets (VM2, nlist 512, fast-scan m = d/2, recall@100 at nprobe 8-32): glove-200 +0.013-0.021, yahoo-384 +0.001-0.005, landmark-dino-768 +0.000-0.004, imagenet-clip-512 +0.000-0.001, landmark-nomic-768 level, at the same speed. Files from before format 13 have no centers and keep using the unit centroids.
- **SQ storage** (`enable_sq(bits)`, 8 or 4): each vector's SQ codes go in its list's `codes` (`sq_code_bytes()` per vector) instead of `vecs`, and `scan` scores them with `SQ::distance`, the kernel HNSW uses. The codes encode the vector, not its residual: a study (`benchmarks/ivf_sq_bench.cpp` on branch `ivf-sq-study`, issue #25) found residual codes no more accurate on SIFT1M (0.924 vs 0.925 recall at `nprobe = 16`), and direct codes need no per-list query offset. The float scan is bandwidth-bound, so SQ8's 4x smaller lists pay off on all cores (1.35-1.7× in that study) more than on one thread (1.0-1.1×, where decoding costs as much as the bytes it saves).
- **`add`**: `nearest_centroid` picks the cluster; the vector's slot is appended to that cluster's `InvertedList`, plus either the raw floats (`vecs`) or the PQ code of its residual (`codes`).
- **`add_batch`**: three phases. (1) One `assign_nearest` call assigns every row. (2) With PQ on, `parallel_for` encodes each residual into its own slot of an `n * m` buffer. (3) A serial loop appends slots and data to the lists in input order, because `unordered_map` and list growth are not thread-safe and slots must follow input order. The ids are checked by `IdMap` before any of this, so a bad batch changes nothing. `assign_nearest` ranks by `‖c‖² − 2x·c`, so a near-tie can pick a different list than `add` would.
- **`query`**:
  1. Coarse: find the `nprobe` nearest coarse centroids.
  2. Fine: scan only those lists with a size-`k` max-heap. One ADC table buffer is allocated per query and reused for every list. Per list, all query-and-cluster-dependent work happens once, before the per-vector loop:
     - PQ off: `l2_distance` per stored vector.
     - ADC with precomputed tables (the default): table = `B[list] + C`, plus `A` on subspace 0's row → `distances_adc` over the list's codes. See below.
     - ADC without them: residual `q − centroid(c)` → `compute_adc_table` → `distances_adc`.
     - Fast-scan (`enable_pq(m, 16, true)`): either float table above → `quantize_lut` (`build_quantize_lut` with precomputed tables) → `fast_scan_block` per 32-vector block. The top-k threshold is converted to the table's integer scale once per block (`(threshold − offset) · scale`), so most vectors are rejected by one integer compare; survivors, minus padding, are pushed with `sum / scale + offset`. Distances are approximate; a `RefineIndex` makes them exact. SDC is refused (`set_pq_distance` and `enable_pq` throw `invalid_argument`).
     - SDC: residual → `encode` → `distance_sdc` per code.

The residual depends on the cluster's centroid, so without precomputed tables it is rebuilt per probed list. Stored codes encode `x − c`, the query becomes `q − c`, and `(q − c) − (x − c) = q − x`, so residual distances equal true distances. SDC still rebuilds and encodes the residual per list, so it is slower than precomputed ADC as well as less accurate. ADC is the default.

**Precomputed tables** (FAISS-style [4]). With `y` the PQ reconstruction of a stored residual, the ADC distance expands per subspace as `‖q − c − y‖² = ‖q − c‖² + (‖y‖² + 2⟨c, y⟩) − 2⟨q, y⟩ = A + B + C`:

| Term | Depends on | Built | Stored |
|---|---|---|---|
| `A = ‖q − c‖²` | query, list | coarse search already computes it | the coarse heap (read before `pop`) |
| `B[list][s][j] = ‖y_sj‖² + 2⟨c_s, y_sj⟩` | list | `build_precomputed()`, once per list, in parallel | `precomputed_`, `nlist * m * K` floats, list-major |
| `C[s][j] = −2⟨q_s, y_sj⟩` | query | `compute_inner_table`, once per query | a local `m * K` vector |

Per probed list the table is then `m * K` additions instead of a `sub_dim`-long loop per entry, and `A` is added to the `K` entries of subspace 0 only: each code picks exactly one entry per row, so every distance gets `A` once and `distances_adc` stays unchanged. Results match the per-list path up to float rounding (the tests allow `1e-3`).

`build_precomputed()` runs at the end of `train()`, after `load_body()` (the tables are derived, never saved), and from `set_precomputed_tables(true)`. It leaves `precomputed_` empty, and queries fall back to the per-list build, when PQ is off, the index is untrained, the setting is off, or the tables would exceed `kPrecomputedMaxBytes` (256 MB). SIFT1M with `nlist = 1000` and PQ16 needs 16 MB. `precomputed_tables()` reports whether the tables exist; `set_precomputed_tables(false)` frees them.

`query()` is `coarse()` (a size-`nprobe` heap over exact `l2_distance`s) followed by `scan()` (the fine step above). Each `Probe` carries its list id and its exact coarse distance, which is term `A` of the precomputed tables.

**`query_batch`** (with Accelerate; elsewhere the `DenseIndex` default, per-query `query_impl` in parallel) replaces the per-query coarse loop. OpenBLAS used to take this path too, but its threads spin for a while after each sgemm and take cores from the `parallel_for` scan that follows: on Zen 4 (VM2, 10k queries, 200k x 128) it ran 20-30% below the per-query path, and still no faster with the spin cut short (`OPENBLAS_THREAD_TIMEOUT=4`) (#209). Queries go in blocks of up to 1024, capped so the score buffer (`block * nlist` floats) stays within 32 MB. Per block, `coarse_batch()`:
1. computes `‖c‖²` for every centroid,
2. makes one `cblas_sgemm` call for all `q·c` dot products in the block, on the calling thread so Accelerate can use its own threads without oversubscribing `parallel_for`,
3. per query, in `parallel_for`, ranks the lists by `‖c‖² − 2q·c` (`‖q‖²` is the same for every list) and keeps the `nprobe` lowest with `nth_element`,
4. recomputes the exact `‖q − c‖²` for those `nprobe` lists only. The sgemm score suffers cancellation, and `A` feeds straight into the returned distances, so it must match `query()`.

Then `scan()` runs per query in `parallel_for`. Like `assign_nearest`, a near-tie between two centroids' scores can pick a different list than `query()` would, so batch and single results can differ in rare ids; the tests allow 1%.

Every candidate goes through one `push` lambda that checks the `TopK` threshold first and then `is_deleted` (or the filter), and pushes the slot's id.

**Filtered queries** may find fewer than `k` allowed vectors in the `nprobe` nearest lists (at 0.1% of SIFT1M, a list of ~1000 vectors holds one on average). So `query_impl` takes `coarse_all()`: every list, with only the `nprobe` nearest sorted (`partial_sort`), and `scan()` continues past the first `nprobe` while `TopK` holds fewer than `min(k, count)` results, sorting the remaining lists the first time it needs them. A filter that the probed lists satisfy costs only the partial sort over `nlist` distances. A filtered `query_batch` takes the `DenseIndex` default (per-query `query_impl` in parallel) rather than `coarse_batch`, which ranks only `nprobe` lists per query. `nprobe` and `pq_distance` both have setters and can be changed at any time after training; they only affect queries.

**Rotation** (`enable_pq(..., rotate = true)`, `src/rotation.hpp`, issue #41). PQ quantizes each subspace independently, so it wastes bits when dimensions are correlated across subspaces and when some subspaces hold far more variance than others. `train()` learns an orthogonal `R` (`dim × dim`, row-major; a row vector rotates as `x · R`) and then trains the coarse centroids and the codebook on the rotated sample; `add_batch_impl`, `query_impl` and the BLAS `query_batch_impl` rotate their input first (the batch path only after its early returns, which go through `query_impl`, so nothing is rotated twice). Distances are unchanged by a rotation, so everything downstream (coarse search, precomputed tables, fast-scan, results) works in rotated space as is, and a `RefineIndex` keeps re-ranking against its own unrotated vectors.
- `balanced_pca_rotation`: the covariance of the sample (double, `cblas_dsyrk` with BLAS), its eigenvectors from `symmetric_eigen` (cyclic Jacobi, so no LAPACK; O(d³) per sweep, milliseconds at 128 dimensions), then eigenvalue allocation (Ge et al. [5]): largest eigenvalue first, each into the subspace with room whose product of eigenvalues is smallest, so subspaces hold equally hard mixes of high- and low-variance directions.
- `rotate` uses plain loops (auto-vectorized, parallel in blocks of 64 rows) rather than BLAS, so a vector rotates to the same floats on every platform and saved codes stay consistent with queries.
- The study (branch `opq-study`, results on #41) compared this with non-parametric OPQ (Procrustes alternation), which gained nothing: from identity it stays near identity, and from the PCA start it is worse on SIFT, whose natural order already groups correlated dimensions. Measured with the implementation on SIFT1M, PQ64×4 fast-scan, alternating rounds: recall@10 at `nprobe = 16` 0.635 → 0.718 unranked; with re-ranking, `k_factor = 4` matches what 8 did and 8 what 16 did, about 1.05× QPS at equal recall after the per-query rotation (~5% at identical settings). GloVe-100 gains nothing (its dimensions are nearly uncorrelated already). On synthetic data, duplicated dimensions in different subspaces gain 0.17-0.2 recall, while a random rotation of a steep Gaussian spectrum loses 0.01-0.05: it is opt-in for that reason.

**Mapped lists** (`load_index(path, mmap=true)`, issue #58 phase 2). Float and SQ lists hold most of a plain IVF index's memory (`dim * 4` and `dim` bytes per vector), so a mapped load leaves them in the file; PQ and fast-scan codes (`m` or `m / 2` bytes per vector) and every list's ids stay in RAM.
- **Rows:** an `InvertedList` loaded this way points `mapped` at its rows in the file (`mapped_rows` of them); rows added later go to `vecs` / `codes` as before. `vec(j, dim)` and `code(j, w)` pick the right one, and the float and SQ scans, `direct_scan` and `get_vectors` read through them.
- **Readahead stays on.** A scan reads each probed list front to back and the list is contiguous in the file, so the kernel's default readahead fetches the next pages while the first are scored. (The RefineIndex's rows turn it off with `MappedFile::advise_random`, since re-ranking reads scattered rows.)
- **Compaction** can't move mapped rows, so it renumbers the list's ids in place and marks removed vectors `IdMap::kRemoved`; the scan, the slot lookup and the next compaction skip them. Removed rows stay where they are until the next `save`: in the file for loaded rows, and in the list's RAM tail for rows added since. `save` writes only live rows, so its output is byte for byte what compacting in RAM would have saved. Unmapped lists are written in one block, as before. Once compaction has dropped every mapped list, the index releases the file and `mapped()` is false.
- **Older files:** float and SQ lists gained their padding in format 11, so lists from earlier files are read into RAM even with `mmap`.

### `hnsw_index.hpp`: `HNSWIndex`

`HNSWIndex(dim, M = 16, ef_construction = 200, custom_ids = false, seed)` is a Hierarchical Navigable Small World graph (Malkov & Yashunin [6]). Every vector is a node on level 0; a node's top level is drawn as `floor(-ln(U) / ln(M))`, so each level up holds about 1/M of the nodes. Vectors are stored in full, in slot order (`data_`), or as SQ codes (`codes_`, see below), with ids from an `IdMap` like `FlatIndex`.

**Storage.** Level 0 is one flat `vector<uint32_t>` with `2M + 1` entries per slot (a count, then up to `2M` neighbor slots), so the hot level is contiguous. Upper levels, which hold few nodes, are `upper_[slot][level - 1]`, a list per level. `levels_` holds each slot's top level; `entry_` is a node on the top level `max_level_` (`-1` while empty).

**Search** (`search_layer(q, entry_points, ef, level)`): a beam search with a min-heap of nodes to expand and a max-heap of the best `ef` so far; it stops when the nearest unexpanded node is farther than the worst result and the results are full. Visited nodes are tracked with a per-thread array of generation tags, so nothing is cleared between searches. `query()` descends greedily through the upper levels (`ef = 1`), then searches level 0 with `max(ef_search, k)`. With `skip_deleted`, deleted nodes are still expanded (they keep the graph connected) but never enter the results heap, so a query's beam fills with live nodes even when most nodes are deleted. A filtered query passes its filter, and nodes outside it are handled the same way.

**Filtered queries.** With a fraction `s` allowed, the beam stops only once it holds `ef` allowed nodes, so it expands about `1/s` times as many nodes as an unfiltered search: about `D / s` distances, where `D` (~1,200 on SIFT1M at `ef_search = 64`) is the unfiltered cost. Scoring the allowed slots directly costs `s * slots` and is exact. The two cross at `count² = D * slots`, so `query_impl` scores directly when `count² <= ef * M * slots` (`ef * M` stands in for `D`: 1,024 at the defaults, i.e. below 32k allowed vectors of 1M). Measured on SIFT1M with 1,000 queries, the crossover between graph and direct scoring was between 3% and 5% allowed, for both the float and the SQ8 graph. The graph search keeps 0.99+ recall all the way down, but at 0.1% it ran at ~100 QPS against ~120k for direct scoring. Results by selectivity are under Benchmarks.

**Beam scaling for filters** (#89, `filter_ef_scaling`, on by default, not saved). Because the beam only stops once it holds `ef` allowed nodes, a filtered search ends up nearer the true neighbors than an unfiltered one at the same `ef`, and pays for it: on SIFT1M at `ef_search = 64`, recall 0.998 with 10% allowed against 0.953 unfiltered, at 405 us against 61 us per query. `query_impl` therefore shrinks the beam to `max(k, ef * sqrt(s))`, `s = count / slots`. Measured on SIFT1M (500 queries, 1 thread, on and off alternating, 2026-10-30), filtered recall stays at or above unfiltered at every `ef` tested (ef 64: 0.960 / 0.972 / 0.971 / 0.968 at 50% / 20% / 10% / 5%) and time drops 1.3-3.7x (103 -> 77, 217 -> 109, 405 -> 143, 730 -> 191 us); on GloVe-100 recall stays within 0.01 of unfiltered (ef 64: 0.762-0.776 against 0.764) at 1.3-4.4x less time. `s^0.7` was faster but fell below unfiltered recall (0.935 at 10%). The direct-scoring cutoff uses the scaled `ef`, but a scaled search costs about twice the `D / s` model at small `s` (the beam can't shrink below `k`), so with scaling it doubles `D`: `count² <= 2 * ef * M * slots`. That puts the crossover at 1.8% (ef 32 and 64) and 2.5% (ef 128), against measured ~1.8%, ~2% and ~2.5%. With scaling off, both the beam and the cutoff are as before.

**Beam retuned at 384 and 768 dimensions** (#153; M3 and the x86 VM, one thread, a different random window of a 1,000-value column per query). The beam is now `max(k, ef * cbrt(s))`: on arxiv-nomic-768 (1.34M) sqrt cut the beam to `k` at 10% allowed with `ef_search = 32`, and filtered recall fell to 0.943 against 0.958 unfiltered; cbrt gives 0.958-0.966 for 5-20% (ef 64: 0.984-0.987 against 0.983), the same on both CPUs. In the RAG matrix (one filter for all queries, x86) 10% allowed went from 0.933 to 0.961 for float HNSW at `ef_search = 32` and 0.958 to 0.974 for SQ8, at about 1.4x the time. On SIFT1M and yahoo-minilm-384 (677k), where sqrt already held recall, cbrt costs 13-55% more time at 5-20% for 0.01-0.04 more recall, about where sqrt lands at a larger `ef_search`. A lower direct-scoring cutoff was tried and dropped: with a new filter per query, float graphs on the M3 crossed at `count² ≈ beam * M * slots / 3` (0.7% allowed, 128 and 768 dimensions), but x86 crossed at about twice that, and with the filter repeated or SQ8 codes (a quarter of the bytes to read) direct scoring stays faster up to the current cutoff: in the RAG matrix at 1% the lower cutoff was 15% slower for float HNSW, 68% for SQ8 and 3.2x for SQ8 + R2. A cutoff that weighs bytes per vector, re-ranking depth and the CPU is #166.

Two alternatives were measured and dropped. Raising the direct-scoring cutoff loses: direct scoring costs ~20 us per 1,000 allowed vectors, so 10% would cost ~2 ms. ACORN-style two-hop expansion, where a rejected neighbor isn't scored but its own allowed neighbors are, does score only allowed nodes, but at equal recall it was slower than the plain search with a smaller `ef` (10% allowed: 200-228 us at recall 0.96-0.97, against 122 us at 0.957 for the plain search at ef 16): the rejected nodes' distances weren't the cost, the oversized beam was.

**Insert.** Descend to the new node's level, then on each level from there down: search with `ef_construction`, pick up to `M` neighbors with the paper's heuristic (`select_neighbors`: sorted nearest first, a candidate is kept only if it is closer to the new node than to every neighbor already kept, which favors neighbors in different directions), and add the reverse links (`add_link`), re-selecting a neighbor's list with the same heuristic when it is full. Candidates sort as `(distance, slot)` pairs, so ties break the same way everywhere.

**Parallel build** (`build(first, n)`, used by `add_batch` and `compact`): levels are drawn serially in slot order first, so a seed fixes them, and storage for the batch is sized before any thread starts, so nothing reallocates. The first `kSerialBuild` (1024) slots of a graph are inserted serially, because vectors inserted at the same time cannot see each other and that costs recall while the graph is small; the rest are inserted with `parallel_for`. Neighbor lists are guarded by a pool of `kLockStripes` (1024) mutexes indexed by `slot % kLockStripes`. A thread holds at most one of them at a time, so threads cannot deadlock waiting on each other: `add_link` holds the neighbor's lock throughout, and a search during an insert copies each list under its lock and computes distances unlocked. Queries never run during an add (the Python bindings lock the index), so they skip the locks. `top_lock_` guards `entry_` and `max_level_`; an insert that raises the top level holds it for its whole insert. A node can be reached through an upper level before its insert reaches the lower ones, so other threads may already have linked into a lower level; `set_own_neighbors` merges those links instead of overwriting them. The test suite was run under ThreadSanitizer clean. Parallel builds lose little quality (on 20k random vectors, 0.21% of vectors fail to find themselves vs 0.17% serially), but they are not reproducible run to run; with `set_num_threads(1)` and a seed they are.

**Deletion and compaction.** `remove()` only marks slots deleted. `compact()` drops deleted vectors and rebuilds the graph from the live ones (`build(0, slots)`): repairing a graph in place is complex and degrades it, and compaction is meant for occasional cleanup. Ids are kept; results can shift slightly because the graph is new.

**Memory access.** A search is limited by memory, not arithmetic: on SIFT1M a query at `ef_search = 64` computes about 1,210 distances and expands 76 nodes, and each neighbor's vector is a random 512-byte read from a 512 MB array (~125 ns per distance before prefetching, against ~17 ns for the arithmetic on data in cache). So `search_layer` expands a node in two passes: the first marks its unvisited neighbors and calls `prefetch_vector` on each, so their reads overlap; the second computes the distances. On level 0 it also prefetches the neighbor list of the node it will most likely expand next (the new top of the candidate heap). The upper levels only need the single closest node, so `greedy_closest` walks to whichever neighbor is closer until none is, with the same prefetching and no heaps. Together these took a single-threaded query from 152–157 to 94–95 µs at `ef_search = 64` (recall 0.958) and from 513–596 to 263–287 µs at 256 (0.994), with identical results; builds, which are mostly searches, got faster too.

**Measured** (SIFT1M, `M = 16`, `ef_construction = 200`, all 8 cores, machine busy, IVF in the same run; full tables under Benchmarks): the float graph builds in 75 s (IVF + PQ64×4 fast-scan + R16: 5.3 s). At 0.995 recall it reaches 11.4k QPS against 16.9k for IVF + fast-scan + R16, 0.67× (it was 0.5× in 0.1.0a10, and 0.33× before the prefetching). Most of the gap is the size of the vectors it reads, which SQ storage (below) cuts from 512 to 128 bytes (8 bits) or 64 (4 bits).

**SQ storage** (`enable_sq(bits)` with `bits` 8 or 4, before `train()` and any add, like `IVFIndex::enable_pq`). `train()` learns a `detail::SQ` from a sample (unit vectors for Cosine, like IVF's training), and adds encode into `codes_` (`code_bytes_` per slot; `data_` stays empty). Everything goes through two helpers: `distance(q, slot)` uses `SQ::distance` on the slot's code, and `vector_of(slot, buf)` returns a pointer into `data_`, or decodes the code into the caller's `buf`. Inserts and neighbor selection use `vector_of` for the node being linked, so the graph is built and searched entirely with SQ distances, and `compact()` rebuilds from the codes. `prefetch_vector` fetches `stored_bytes()` (on SIFT 2 cache lines for SQ8, 1 for SQ4, instead of 8). Query distances are approximate; a `RefineIndex` over the SQ graph restores exact ranking: `k_factor = 2` is enough for SQ8 on SIFT1M because it ranks nearly like the floats, and SQ4 needs 4. Measured on SIFT1M (all cores, machine busy; tables under Benchmarks), at 0.995 recall: SQ8 + R2 15.8k QPS and SQ4 + R4 15.6k, against 11.4k for the float graph and 16.9k for IVF + fast-scan + R16. Single-threaded, SQ8 + R2 is 1.6 to 1.7× the float graph at the same recall. Plain SQ8 uses about 40% of the float graph's memory (128 + 132 bytes of level-0 links per vector vs 512 + 132) and loses a little recall (0.978 vs 0.987 at `ef_search = 128`); SQ4 alone levels off near 0.86, so it needs re-ranking. SQ4 is not faster than SQ8 because a search waits on the latency of each random read (the vector and its 132-byte link list), not on the bytes moved.

### `refine_index.hpp`: `RefineIndex`

Re-ranks an approximate index's shortlist with exact distances, as in Jégou et al. [2]. `RefineIndex(base, k_factor = 10, custom_ids = false)` wraps an approximate index with **no slots and ids equal to its slots** (`ids_are_slots()`: no custom ids, never compacted) by reference and keeps its own row-major copy of the raw vectors. User ids live in the `RefineIndex`'s `IdMap`; the base gets plain slots, so base slot `i` and refine slot `i` are always the same vector. (Checking `base.slots()` rather than `size()` matters: a base whose vectors were all deleted has size 0 but its slots are taken.)

A RefineIndex built this way holds `base` by reference (`Index& base_`); one created by `load_body` owns its base through `owned_base_`, declared before `base_` so it is initialized first, and binds `base_` to it via a private constructor. `base()` exposes the wrapped index either way, so a loaded index can still be tuned.

- `add` / `add_batch`: `id_map_.check(...)` first, then `base.add_batch` (no ids), then `id_map_.add(...)` and the raw floats, so slot `i` is `data_.row(i)`. Checking before touching the base keeps the two in step when either side rejects the add (bad ids, untrained base).
- `remove(ids)`: removes the ids from its own map, then removes the same slots from the base (whose ids are its slots), so the base stops returning them.
- `query(q, k)`: asks `base` for `min(k * k_factor, size())` candidates, replaces each approximate distance with the exact `l2_distance` against its raw vector, and returns the exact top `k` with ids from its own map. Returns nothing when every vector is deleted.

Changing the base directly would break that alignment (an add gives the base a vector the `RefineIndex` has no raw copy of; a remove hides a vector the `RefineIndex` still counts), so the constructor sets the base's `wrapped()` flag (an `std::atomic<bool>` on `IndexBase`, cleared by `~RefineIndex`) and rejects a base that is already wrapped. The Python `add`/`remove` bindings check the flag under the index's write lock and raise `ValueError`. The C++ API doesn't enforce it, since `RefineIndex` itself calls `add_batch`/`remove` on its base.

`query_batch` makes one `base.query_batch` call for every query's candidates (so IVF's batched coarse search applies) and then re-ranks each query in `parallel_for`. Without it, the `DenseIndex` default would run `query()` per row and call `base.query()` one query at a time.

It only helps when `base` ranks with approximate distances (IVF + PQ). `k_factor` is a query-time setting; `k_factor = 1` returns the base's IDs with exact distances.

**Raw vectors (`VectorStore`, issue #58 phase 1).** The raw copy is what makes IVF + PQ + re-ranking use more memory than plain IVF (30.7 GB at 10M x 768), so `load_index(path, mmap=true)` (`qann.load(path, mmap=True)`) can leave it in the file:
- **`MappedFile`** maps the whole file read-only; the RefineIndex's rows get `MADV_RANDOM` (`advise_random`: no readahead, since candidates are scattered). Everything else is still read through the stream into RAM; only the RefineIndex's rows, also inside a HybridIndex, point into the map (`LoadContext` carries it through `load_body`). The map is shared by the store and unmapped with the index. Rows are paged in from the page cache as queries touch them, so the process's own memory is the base, ids and metadata.
- **Rows** live in the map for loaded slots and in a RAM tail (`owned_`) for slots added since; `row(slot)` picks one. An index built in RAM has only the tail, so it behaves as before.
- **Measured** (`benchmarks/refine_mmap.py`; x86 VM with a network-attached block volume, 1M x 384, IVF fast-scan base, one thread):
  - Loading takes 0.1 s and 93 MB RSS mapped, against 0.89 s and 1,568 MB read in.
  - With a warm page cache, mapped queries match RAM: 360 vs 361 µs at `k_factor` 10, 491 vs 498 µs at 50.
  - From a cold cache each query faults its `k * k_factor` candidate rows in one at a time: 35 ms at `k_factor` 10, 144 ms at 50, about 340 µs per row.
- **Tried and dropped: `MADV_WILLNEED` on the candidates' pages before re-ranking.** Cold queries were only 1.3x faster (26 and 109 ms), since the kernel overlapped few of the reads. It cost one `madvise` per candidate on every query, so warm queries were 24% slower at `k_factor` 10 and 74% slower at 50 (446 and 853 µs).
- **Not yet: reading the candidates in parallel (#121).** A cold re-rank is a known set of `k * k_factor` independent rows, so a disk that serves dozens of reads at once could return them all in about one read's time instead of one after another.
  - Issue them together: `pread` into a per-query buffer from a small thread pool, or one `io_uring` submission on Linux. Only candidates whose pages aren't resident need reading; `mincore` can tell, though it is also a system call per range.
  - Score from that buffer: the scoring code takes row pointers, so only `VectorStore` changes.
  - The cost to beat is the warm path's zero system calls: a warm query must not pay for the cold path, which is where `MADV_WILLNEED` failed.
- **Compaction** can't move mapped rows, so it rewrites a slot -> row table (`table_`, 4 B per slot) instead; removed rows stay in the file, costing disk but not RAM, until the next save, which writes the live rows in slot order and so needs no table on reload. Compacting away every row drops the mapping.
- **Saving over the mapped file** is safe: `save_index` renames a new file into place and the old one stays mapped until the index goes. Truncating the file in place while it is mapped is not (the next read of a lost page is a `SIGBUS`).

### `sparse_index.hpp`: `SparseIndex`, and `inverted_index.hpp`: `InvertedIndex`

The sparse family (issue #59), derived from `IndexBase` rather than `DenseIndex`: no `dim`, and `SparseRows` input (a CSR view: `indptr` as u64, `indices` as u32 term ids, `values` as floats) instead of float rows. `SparseIndex`'s non-virtual `add_batch` / `query_batch` check the rows, check and append metadata, build `allowed` / `where` filters, make each query canonical and run queries in `parallel_for`, calling the private virtual `add_batch_impl` and `query_impl` (as `DenseIndex` does). Ids, deletion, metadata, `where=` and `allowed` come from `IndexBase` unchanged. `InvertedIndex` is the exact algorithm:

- **Storage:** `lists_` maps each term to its `List`: the posting list, `(slot, weight)` pairs in increasing slot order, and the largest and smallest weight in it (kept on add, recomputed on compaction and load, not saved). Adds append, since new slots are the largest. Each row is made canonical first (`canonical_row`: sorted by term, repeats summed in their original order, zeros dropped), so a list never holds a slot twice. A row with no nonzero values still gets a slot.
- **Query (term at a time, `search_one`):** each query term's list gets bounds on what it can add to a score: `hi = max(0, q·max, q·min)` and `lo = min(0, q·max, q·min)` (0 for a vector not in the list, so negative weights are allowed). Lists are taken from the largest `hi` down, shorter first on ties, and each adds `q * w` with `std::fma` into a per-thread dense `scores` array, recording each slot on first touch. Both modes add the same lists in the same order, so pruning returns bit-identical distances. The scratch is zeroed as it is read back, so it costs O(slots) memory per thread once. Distances are `-(q . d)`, like `Metric::InnerProduct`; only vectors sharing a nonzero term with the query are candidates. `query_batch` runs queries in `parallel_for`.
- **Pruning (on by default, `pruning`; MaxScore's term-at-a-time form, Turtle and Flood 1995):** `kth` is a lower bound on the k-th best final score among allowed vectors: a min-heap of k distinct vectors, each entered with its partial score plus the remaining lists' `lo` (entries aren't raised as scores grow, so it lags but stays valid), updated only when a score beats its minimum. Once the remaining lists' summed `hi` can't beat `kth`, an unseen vector can't make the top k, so the rest of the lists only add to seen vectors whose partial score plus the remaining `hi` still beats `kth`; one that falls out is never added to again and the final `TopK` drops it. Those lists are read testing a flag per posting, or, when the vectors seen are under 1/16 of a list, the allowed candidates are collected, sorted and looked up with an exponential search (`seek`). Every bound comparison is widened by a margin for float rounding (`2 · Σ|bounds| · (lists + 2) · 1.2e-7`), so pruning never drops a vector full scoring would keep. Pruning only runs when `k · 128 <= ` the postings in the query's lists, and stops once fewer postings are left than vectors seen: past those points keeping `kth` costs more than it saves (measured on BM25 over BEIR SciFact and FiQA, and on a synthetic corpus with no IDF, its worst case). Measured with `benchmarks/sparse_bm25.py`: FiQA 1.58x at k = 10, 1.08x at k = 100, about 1.0x at k = 1000 and on SciFact; 0.8 to 0.9x on the no-IDF corpus. A document-at-a-time MaxScore was tried first and was 2 to 3x slower than plain term-at-a-time scoring here, since that costs about one add per posting.
- **Compaction:** the `IdMap` remap keeps slot order, so each list is rewritten in place without re-sorting; lists left empty are erased.
- **Mapped lists** (`load_index(path, mmap=true)`, issue #58). A list is a `detail::PostingList` (`sparse_index.hpp`, shared with `SparseApproxIndex`): entries `mapped` from the loaded file, then `postings` in RAM (added since, or all of them when not mapped), read through `each(begin, end, f)` and `operator[]`. Slots added later are larger, so the two parts together stay in slot order, and the pruning search seeks each part in turn. Lists keep the kernel's readahead, since a query reads each list front to back.
  - **Load still checks every entry**, as the slot indexes the per-thread score arrays: a mapped load reads the file once (into the page cache, which the OS can drop, not the process's memory) and computes the weight bounds on the way, so it isn't instant like a mapped IVF or RefineIndex load.
  - **Compaction can't renumber mapped entries**: unlike IVF, whose list ids are in RAM apart from the mapped vectors, a posting's slot is in the file. `compact_mapped` writes the compacted lists to a temporary file next to the loaded one (`MappedFile::temporary`: written, mapped, then deleted, so it lasts as long as the map) and points the lists into it. The new slots come from `IdMap::compact_remap`, so nothing changes until the file is written, and a compaction that can't write it throws with the index as it was. It costs a write the size of the live postings, and that much free disk.
- **Not yet:** block-level bounds (Block-Max WAND) to skip within lists.

### `sparse_approx_index.hpp`: `SparseApproxIndex`

Approximate search for learned sparse vectors (issue #59), whose ~49-term queries make exact search read about 2.6M postings each at 1M SPLADE passages.

- **Storage:** like `InvertedIndex`, a `List` per term with the extremes of its weights, but in weight order: `postings[0, sorted)` heaviest first (ties by slot), then the entries added since in slot order. `settle()` runs at the end of an add for each list it touched: once more than 64 entries, and more than an eighth of the sorted ones (at most 4,096), are new, they are sorted and `inplace_merge`d in, O(list) per merge. Plus a forward index (each slot's terms, increasing, and weights, CSR by slot), appended on add and rebuilt from the lists on compaction and load, not saved: about twice `InvertedIndex`'s memory.
- **Query (`query_impl`):** takes the `query_terms` largest values (`nth_element`), reads `postings[0, min(list_depth, sorted))` and `postings[sorted, end)` of each of their lists into a per-thread dense scratch, keeps the `k * k_factor` best allowed partial scores, and re-scores each by merging its forward row with the query's terms in term order, then adding the per-list weights with `std::fma` in the order `InvertedIndex::query_impl` adds its lists (largest bound first, ties to the shorter list). So each result's distance is bit-identical to `InvertedIndex`'s, which the tests check.
- **Mapped** (`load_index(path, mmap=true)`): the lists as for `InvertedIndex`, and the forward index too: its entries (`FwdEntry`, term and weight) are saved since format 11, mapped with readahead off (re-scoring reads candidates' rows, scattered), and checked against the lists on load (per-slot counts, terms increasing in a row); `fwd_ptr_` stays in RAM. A mapped list's sorted part can't change, so `settle()` leaves its new entries unsorted, and every query reads them all, until the next save. Compaction writes the lists and the live rows of the forward index to a new temporary file, as `InvertedIndex` does.
- **Measured** (big-ann sparse track 1M, M3, one thread): `10:2000:50` 2,477 QPS at recall@10 0.907, `10:10000:10` (the defaults) 1,621 at 0.962, `10:10000:50` 1,183 at 0.989, against `InvertedIndex`'s 118. Re-scoring by merge was about 1.5x faster than a binary search per query term. The approach was first built into one sparse class, with lists split into a weight-ordered head of 16,384 entries and a slot-ordered rest so exact search kept its sequential access (fully weight-ordered lists made exact search 20-25% slower at 1M); as its own class, the lists can be fully weight-ordered with no cap.

### `fusion.hpp`: `fuse` (issue #60)

Merges ranked results from several retrievers, typically a dense and a sparse index holding the same documents under the same ids. `FusionMethod` picks the score, summed over the lists that hold an id, each list with weight `w_i`:

- **`RRF`** (reciprocal rank fusion, Cormack et al. [10]): `w_i / (k + rank_i)`, `k = 60` by default, rank counting from 1. Positions only, so retrievers whose scores aren't comparable (BM25 is unbounded, cosine distance is in [0, 2]) combine without normalization, and nothing needs tuning beyond `k`. A document ranked well by several lists beats one ranked first by a single list (5th in two lists: 2/65 > 1/61).
- **`Linear`** (convex combination): `w_i · (max_i − d) / (max_i − min_i)`, each list's distances min-max normalized per query over the hits it returned, so its nearest hit scores 1 and its farthest 0 (all 1 when they're equal). A document missing from a list gets 0 from it. Bruch et al. [11] found this beats RRF once the weights are tuned on a small labeled sample; untuned, RRF is the safer default. The normalization depends on how deep each list was fetched, since the farthest returned hit defines 0.

Implementation: per query, an `unordered_map` from id to (score, last list that added to it). Scores accumulate in `double`. Negative ids (padding) and, for `Linear`, non-finite distances are skipped (also when finding min and max); an id repeated within one list counts only at its first position; lists with weight 0 are skipped entirely, so their ids don't appear with score 0. A `partial_sort` keeps `limit` hits by score, then smaller id, so equal scores come out in a fixed order; scores are rounded to `float` only on output. `fuse_batch` fuses row `q` of every list into result `q`, rows in parallel through `parallel_for`; `qann.fuse` calls it with the GIL released, for one query (1D inputs) or a `batch_query`-shaped batch (2D), and pads to `limit` with `-1` / 0.

**Ids must mean the same document in every list.** `fuse` can only match equal integers, so callers keep the indexes in step (custom ids from their own data; `ids()` checks the sets agree). `HybridIndex` (below) owns both indexes to make that automatic.

### `hybrid_index.hpp`: `HybridIndex` (issue #60)

An `IndexBase` that owns a dense and a sparse representation of every document, so hybrid search can't misalign two separately kept indexes. It wraps a `DenseIndex` and a `SparseIndex` the way `RefineIndex` wraps its base: both must be empty, use auto ids and not be wrapped already. User ids and metadata live in the `HybridIndex`; the parts only ever see slots, and only the `HybridIndex` changes them, so slot `i` is the same document in both. Loaded from a file it owns its parts (`owned_dense_`, `owned_sparse_`); otherwise it holds caller-owned references, and the Python binding keeps them alive with `keep_alive`.

- **Adds are all or nothing.** `add_batch` checks the sparse rows (`SparseIndex::check_rows`), that both sides have the same number of rows, the ids and the metadata, and for `Metric::Cosine` normalizes the dense rows (which throws on a zero row), all before changing anything. Then the dense part's `add_batch_impl` (which can still refuse, e.g. an untrained `IVFIndex`, but before it changes anything), the sparse part's `add_batch_impl`, the id map and the metadata.
- **Queries** search both parts with the same `SlotFilter` (their slots are the `HybridIndex`'s), each for `k * depth_factor` results capped at the vectors that may be returned, through the dense part's `query_prepared` (so Cosine queries are normalized once) and the sparse part's `search`. Each query row's two lists are fused with `fuse()` on slots, and the winners mapped to user ids.
- **Settings** (`method`, `weights` `{dense, sparse}`, `rrf_k`, `depth_factor`) are setters, saved with the index. `method` defaults to `Linear` with weights `{1, 1}`: on BEIR it beat RRF on nDCG@10 in all four dataset and model pairs measured (see [Usage Details](#hybrid-search)). With `Linear` the depth also matters to scores: each side's farthest returned hit normalizes to 0.
- **`remove`** deletes the same slots in both parts; **`compact`** runs its id map's `compact(true)` and both parts' `compact_as_base()`, which compute the same remap from the same deleted set.
- **File:** kind `Hybrid` = 7 (no version bump). Body: method (`uint8`), the two weights and `rrf_k` (`float32`), `depth_factor` and the slot count (`uint64`), then the dense part's and the sparse part's own headers and bodies, the id map and the metadata. On load the settings are validated, the dense part must be Flat, IVF, HNSW or Refine and the sparse part Inverted or SparseApprox (so files can't nest hybrids), both must be at the same format version, have ids equal to their slots and exactly the saved slot count.

### `multi_vector_index.hpp`: `MultiVectorIndex` (issue #61)

An `IndexBase` for late-interaction retrieval: each document is a set of token vectors, scored against a query's token vectors with MaxSim (Khattab and Zaharia, ColBERT). It wraps one `DenseIndex`, the token index, the way `HybridIndex` wraps its parts (empty, auto ids, not wrapped or persisted), which must use `InnerProduct` or `Cosine` and must not be a `RefineIndex` (the MaxSim step already re-scores exactly). User ids and metadata are per document and live here; the token index sees only token slots. A document's tokens take consecutive token slots, so `first_token_` (`slots() + 1` offsets, 4 bytes per document) is the whole document to token map: `doc_of(token)` is a binary search over it.

- **Queries** run in three steps, a token-retrieval scheme in the style of XTR (Lee et al.) and PLAID (Santhanam et al.):
  1. every query token of the batch goes to the token index's `query_batch_impl` in one call (so IVF's batched coarse search applies), each for `token_k` tokens;
  2. per query, every document owning a fetched token gets an estimated MaxSim. With an `IVFIndex` token index it is PLAID's centroid interaction: each token stands in for its coarse centroid, so the estimate is each query token's best centroid similarity among the document's tokens, summed. `IVFIndex::add_batch_impl` hands back each token's list (`token_list_`, u16 per token, so no second assignment), and the query tokens' similarities to every centroid are one `cblas_sgemm` per block of 16 queries, on the calling thread (rotated first when the IVF rotates), so scoring a candidate reads one centroid row per token. Other token indexes estimate from the fetched similarities alone; a query token that fetched none of the document's tokens counts its lowest fetched similarity instead (XTR's missing similarity imputation). Counting 0 instead raised recall on both BEIR sets but lowered SciFact's nDCG@10 (0.705 to 0.695 at `k_factor` 4), so the imputation stays;
  3. the `k * k_factor` best estimates (`nth_element`) are scored with exact MaxSim, and the best k kept with `TopK`. With BLAS each document is one `cblas_sgemm` of the query tokens against its token rows (used in place when consecutive in memory, else decoded or copied into a thread-local block), then a max per query token; otherwise a token row at a time against every query token with the float kernel. A batch of several queries scores in `parallel_for` workers, and there a multi-threaded OpenBLAS (`openblas_get_num_threads() > 1`) would start its own threads inside every worker's call, so batches use the float kernel with it; single queries, Accelerate and single-threaded BLAS use sgemm. With such an OpenBLAS, `query()` and `batch_query()` scores can then differ in rounding (the two sum in different orders).
  Cosine queries are normalized once here and the token index's `*_impl` distances converted back (`1 - d / 2`). Results are `Neighbor`s with `distance = -MaxSim`, as `InnerProduct` reports `-(a . b)`.
- **Filters** are per document. With at most `k * k_factor` allowed documents every one is scored exactly, without the token index (step 3 would score that many anyway). Otherwise the document filter becomes a token `SlotFilter` (each allowed document's token range) for step 1.
- **Token vectors for step 3** come from the token index's `stored_vector()` when it `stores_vectors()` (Flat, HNSW without SQ, IVF without PQ or SQ), so floats aren't kept twice; otherwise a `VectorStore` here holds them, mapped from the file on an mmap load. `enable_pq` / `enable_sq` refuse once the token index has vectors, so which of the two holds them is fixed by the first add.
- **SQ token store:** `enable_sq(bits)` then `train(sample)` (as on `HNSWIndex`; Cosine samples are normalized first) keeps step 3's tokens as `detail::SQ` codes in `codes_` instead: 4 or 8 bits per dimension, read into RAM even on an mmap load. It is refused while the token index stores floats (nothing would be saved). `maxsim` decodes each token row once into a thread-local buffer and scores it against every query token with the float kernel; `compact` moves code rows down with the token remap.
- **Adds are all or nothing:** counts (each >= 1, summing to the rows), the 2^32 - 1 token slot limit, ids and metadata are checked and Cosine rows normalized before the token index's `add_batch_impl`, which can still refuse (untrained IVF) before changing anything.
- **`remove`** deletes the documents' token slots in the token index; **`compact`** compacts the id map, derives the token remap from the document remap (a removed document's tokens are exactly the token index's deleted slots, in order), calls the token index's `compact_as_base()`, compacts the `VectorStore` with that remap and rebuilds `first_token_`.
- **File:** kind `MultiVector` = 9 (no version bump). Body: `token_k`, `k_factor` and the document count (`uint64`), the token index's own header and body, `first_token_` (`write_vec` of u32), `token_list_` (`write_vec` of u16; empty unless the token index is IVF), a storage byte (0: the token index holds step 3's vectors, 1: a `VectorStore` follows, as a Refine's rows so it is mappable, 2: SQ bits (u8), `vmin` and `step` (`dim` floats each, or empty with no tokens) and the codes follow), the id map and the metadata. On load the settings must be nonzero, the token index Flat, IVF or HNSW at the same version with ids equal to its slots and a metric other than L2, `first_token_` must start at 0, strictly increase and end at the token index's slot count, `token_list_` must hold one list below `nlist` per token slot for an IVF token index and be empty otherwise, the storage byte must be 0 exactly when the token index stores vectors, and SQ bits must be 4 or 8 with exactly one code row per token slot.
- **Persist:** log record `AddMulti` (9) holds the token rows, the per-document counts, the assigned ids and the metadata.

### `index_factory.hpp`: `make_index`

`make_index(IndexType, dim, IndexOptions)` returns `unique_ptr<IndexBase>`: a dense index of `dim` floats, an `InvertedIndex` for `IndexType::Inverted` (`pruning`) or a `SparseApproxIndex` for `IndexType::SparseApprox` (`query_terms`, `list_depth`, `k_factor`); `dim` is unused for the sparse types. `IndexOptions` holds `capacity` (Flat), `nlist`, `nprobe`, `pq_subspaces` (0 = PQ off) and `pq_centroids` (IVF), `hnsw_m`, `ef_construction`, `ef_search` and `ivf_sq_bits` (IVF) and `hnsw_sq_bits` (HNSW) (0 for floats, 8 or 4 calls `enable_sq()`), and `custom_ids` (all). Type-specific calls like `train()` require the concrete `IVFIndex` or `HNSWIndex`.

`load_index(std::istream&)` reads a file header and dispatches to the `load_body` of the kind in it (`FlatIndex`, `IVFIndex`, `HNSWIndex`, `RefineIndex`, `InvertedIndex`, `SparseApproxIndex`, `HybridIndex` or `MultiVectorIndex`). It returns `unique_ptr<IndexBase>`; C++ callers `dynamic_cast` to `DenseIndex` for a dense index (the tests use `load_dense` and `make_dense` in `tests/load_dense.hpp`). The path overloads wrap it for files:

- `save_index(index, path)` writes to `path + ".tmp"`, checks the stream after `close()` (write errors don't throw on their own), then renames into place; on any failure it removes the `.tmp` file and rethrows.
- `load_index(path)` opens in binary mode, rethrows `invalid_argument` from constructors and setters (bad `nlist`, `nprobe`, ...) as `runtime_error("corrupt file: ...")` so every bad file reports the same way, and rejects trailing bytes after the index.

---

## File Format (`src/serialize.hpp`)

Binary, little-endian (a `static_assert` requires a little-endian host), every size and count stored as `uint64`. Vectors are stored as a `uint64` element count followed by the raw elements (`write_vec` / `read_vec`).

Every index starts with a 9-byte header: magic `QANN` (`uint32`), format version (`uint32`, currently 13) and an `IndexKind` tag (`uint8`). `DenseIndex::save` writes header + body; `load_index` reads the header (`read_header` returns `{kind, version}`) and passes the version to the type's static `load_body`, which reads only the body. Versions `kMinFormatVersion` (1) through `kFormatVersion` (13) are readable. Since version 12 an IVF body ends, after its metadata, with the cosine scoring choice (u8, `cosine_inner_product`); older files load as inner product, as 0.1.0a30-a31 scored them. Since version 13 that byte is followed by the residual centers (`write_vec`: `nlist * dim` floats for a trained Cosine index with PQ, else empty); older files load without them and take residuals against the unit centroids, as they were encoded. Since version 5, Flat, IVF and HNSW bodies end with the metric (u8; `read_metric` rejects unknown values); older files load as L2. A Refine stores no metric of its own: it takes its base's. Since version 9 every body ends with its metadata (`MetadataStore::save`): the column count (u64), then per column its name (u64 length + bytes), type (u8), null flags (u8 per slot) and values (`count` i64 or f64; for strings `count` u32 codes, then the dictionary size and each entry as length + bytes). A Refine's base writes an empty section (count 0).

| Kind | Body |
| --- | --- |
| `Flat` (1) | `dim`, `count` (slots), `data` (`count * dim` floats), id map |
| `IVF` (2) | `dim`, `nlist`, `nprobe`, `n_total` (slots), `trained` (u8), `pq_distance` (u8), coarse centroids (`nlist * dim`, or empty if untrained), PQ flag (u8) + `PQCodebook`, `fast_scan` (u8, version 4+) and the rotate flag (u8) + rotation (`dim * dim` floats, or empty while untrained; version 8+) if set, SQ bits (u8, version 7+: 0, 4 or 8) + `vmin` and `step` (`dim` floats each, or empty while untrained) if nonzero, then `nlist` lists in cluster order `0..nlist-1` (since version 11 a float or SQ list's u64 element count is followed by a u32 pad length and that many zero bytes, so its rows start at a 64-byte file offset), each slot `ids` + `codes` (PQ: `n * m` bytes, or `ceil(n / 32) * m * 16` in fast-scan blocks; SQ: `n * dim` bytes for 8 bits, `n * ceil(dim / 2)` for 4) or `vecs` (neither), empty lists written as empty vectors; id map; `use_precomputed` (u8, version 3+) |
| `Refine` (3) | `k_factor`, `count` (slots), the base index (full header + body, same version), `data` (`count * dim` floats; since version 10 the u64 element count is followed by a u32 pad length and that many zero bytes, so the rows start at a 64 KB file offset and can be mapped on every page size in use), id map |
| `Inverted` (5, version 9+; named `Sparse` before it was released) | `count` (slots), the number of posting lists, then per list in increasing term order the term (u32) and its postings (`write_vec` of `(slot u32, weight f32)` pairs), id map. Since version 11: per list in increasing term order the term (u32) and its length (u64), then the total (u64), a u32 pad length and zero bytes to a 64-byte offset, and every list's `(slot u32, weight f32)` pairs in that order (`sparse_lists.hpp`), so a load with mmap points into them. Loading requires non-empty lists with slots strictly increasing and below `count`, and no term twice |
| `SparseApprox` (6, version 9+) | `count` (slots), `query_terms`, `list_depth`, `k_factor`, the number of posting lists, then per list in increasing term order the term (u32), `sorted` (u64) and its postings (`write_vec` of `(slot u32, weight f32)` pairs), id map. Since version 11: the lists as for `Inverted` with `sorted` after each length, then the forward index (`write_vec` of `fwd_ptr`, `count + 1` offsets; the entry count, a pad to a 64-byte offset, and the `(term u32, weight f32)` entries), then the id map; loading also requires `fwd_ptr` to start at 0 and give each slot as many entries as the lists hold for it, each row's terms strictly increasing. Loading requires `k_factor >= 1`, non-empty lists with `sorted <= length`, `[0, sorted)` heaviest first (ties by slot) and the rest in increasing slot order, slots below `count` and not repeated within a list, and no term twice; the forward index is rebuilt |
| `HNSW` (4) | `dim`, `M`, `ef_construction`, `ef_search`, `count` (slots), `max_level` (i32), `entry` (u32), the level generator's state (version 5: one u64, the splitmix64 state, so adds after a load draw the same levels; version 4 stored `std::mt19937`'s text form, which libc++ and libstdc++ write differently, so a version-4 file continues from an FNV-1a hash of that text), the SQ bits per dimension (u8, version 6+: 0 for floats, 8 or 4) and, if nonzero, `vmin` and `step` (`dim` floats each, or empty while untrained) and the codes (`count * dim` bytes for 8 bits, `count * ceil(dim / 2)` for 4), `data` (`count * dim` floats, empty with SQ), `levels` (u8 per slot), level 0 (`count * (2M + 1)` u32), then each slot's upper-level lists in slot and level order, id map |

The id map (`IdMap::save`, version 2+) is `custom_ids` (u8), the slot count, `next_id` (i64, version 3+), `labels` (empty while ids equal slots) and one deleted flag (u8) per slot. It ends each body (in IVF, only the `use_precomputed` flag follows it). For version 1, `load_body` skips it and starts from a map with every slot live and no custom ids; for version 2, `next_id` is the slot count and auto ids carry no labels. Version 3 added `next_id` and auto-id labels for compaction, and IVF's `use_precomputed` flag (version 2 files load with the tables on).

`PQCodebook` (inside IVF, no header): `dim`, `num_subspaces`, `centroids_per_subspace`, `centroids_`. `centroids_t_` and `sdc_table_` are derived and rebuilt on load by `build_tables()`, the same code `train()` runs, so they come out bit-identical.

**Validation on load.** Files are untrusted input, so every loader checks before allocating or indexing: `read_vec` takes a `max_len` and callers then require the exact expected length; sizes are checked against overflow (`count > UINT64_MAX / dim`); IVF ids must be `< n_total` and list sizes must sum to `n_total`; the PQ codebook's `dim` must match the index, and a fast-scan flag needs 16 centroids, an even `m <= 1024` and ADC; a rotation must be present exactly when its flag is set and the index is trained, have `dim * dim` entries and be orthogonal (`RᵀR = I` within 1e-3); a Refine's `count` must equal its base's `slots()` (queries index the raw vectors by base slot), its base's ids must equal its slots and it must have the same format version. A Refine base must be Flat, IVF or HNSW, which also stops a crafted file from nesting Refines until the stack overflows. An HNSW file's neighbor lists must be within capacity and point at real slots, and its entry point must sit on the top level; the SQ bits must be 0, 4 or 8, and with SQ the ranges must have `dim` entries (or none, with no slots) and the codes exactly `count` rows of the width's code bytes. The id map must match its index's slot count, with no duplicate live ids; auto-id labels must be strictly increasing, `>= 0` and below `next_id`, and without labels `next_id` must equal the slot count (or the index must be empty). Metadata columns must have unique non-empty names, a known type, 0/1 null flags and exactly `count` rows, and string codes of non-null rows must point into a dictionary without duplicates. Any failure throws `runtime_error`.

**Changing the format.** `IndexKind` values are append-only: never renumber or reuse one. A new kind needs no version bump: older readers reject it as an unknown kind (`Inverted`, `SparseApprox` and `Hybrid` were added within version 9). Bump `kFormatVersion` whenever an existing type's layout changes, and read older versions explicitly in each `load_body` (as version 12 does for versions 1 to 11; only the Refine body changed in 10, in 11 IVF float and SQ lists and the sparse bodies, and in 12 the IVF body's last byte). `tests/data/` holds files saved by 0.1.0a4 (version 1), 0.1.0a6 (version 2, with deletions and custom ids) 0.1.0a7 (version 3, compacted, with precomputed tables off on the IVF file) 0.1.0a10 (version 4: Flat with deletions, IVF fast-scan, and HNSW with deletions) and 0.1.0a11 (version 5: cosine Flat and HNSW, with deletions) with the results they returned, a version-9 SparseApproxIndex (custom ids, two adds, uncompacted deletions, a metadata column, saved settings; queries in `v9_sparse_approx_queries.npz`), plus version-6 RefineIndexes over SQ8 and SQ4 HNSW graphs (odd `dim`, so 4-bit rows end in half a byte) saved on macOS, version-7 SQ8 IVF and SQ4 IVF under a RefineIndex (odd `dim`), a version-8 rotated IVF-PQ under a RefineIndex, a version-9 RefineIndex with int, float and string metadata (nulls from a second add, deletions), a version-9 SparseIndex (custom ids, uncompacted deletions, term ids up to 100,000, metadata with nulls; queries in `v9_sparse_queries.npz`), and a version-9 HybridIndex (cosine HNSW + InvertedIndex, custom ids, uncompacted deletions, metadata from two adds, linear fusion settings; queries in `v9_hybrid_q_*`), a version-10 RefineIndex over Flat (custom ids, compacted deletions, a second add, uncompacted deletions; loaded both read in and mapped), version-11 IVF float and SQ8 indexes (odd `dim`, the same history, also loaded both ways), version-11 InvertedIndex and SparseApproxIndex files (custom ids, compacted deletions, a second add leaving unsorted entries, uncompacted deletions; queries in `v11_sparse_queries.npz`; loaded both ways), and a version-11 cosine fast-scan IVF-PQ from 0.1.0a31 (loads scoring by inner product), also saved on macOS, so Linux CI checks they are portable; the C++ and Python tests load them to catch compatibility breaks, and re-save them in the current version.

---

## Usage Details

The README keeps to what each feature does and how to call it. This section holds the measurements behind its advice and the finer behavior, in the README's order.

### Choosing an index

- **IVF + fast-scan + `RefineIndex` vs HNSW.** On SIFT1M, `HNSWIndex(M=16, ef_construction=200)` reaches recall@10 0.960 at `ef_search=64` (about 80 µs per query on one thread) and 0.995 at 256 (about 340 µs).
- **All cores, SIFT1M, busy machine:**
  - the float graph built in 75 s and reached 0.996 at 11.4k queries/s;
  - HNSW-SQ8 + `RefineIndex(k_factor=2)` reached 0.996 at 15.8k/s;
  - IVF + fast-scan + `RefineIndex` reached 0.995 at 16.9k/s and built in 5 s.
- **Below 0.96 recall HNSW is faster on SIFT1M.** On GloVe-100 (cosine) the order flips: IVF + fast-scan + `RefineIndex` was about twice as fast up to 0.94 recall, and HNSW with `M=16` needed `ef_search=1024` to reach 0.95.
- **Rule of thumb:** IVF + fast-scan when you can train on representative data and build time matters; HNSW when you can't train up front, or when new vectors keep arriving that IVF's clusters weren't trained on.

### IVF: fast-scan, rotation and SQ

- **Fast-scan** is about 6x faster than regular PQ at scanning codes of the same size: 4-bit codes, scored 32 vectors at a time by one table lookup per subspace (NEON on ARM, AVX2 on x86).
  - On SIFT1M with `RefineIndex(k_factor=16)`, 64 fast-scan subspaces match 32 regular ones (recall@10 0.931 at `nprobe=16`, 0.995 at 64) and beat 16 regular ones, while scanning several times faster.
  - Without a `RefineIndex`, recall is lower than regular PQ at the same memory, and distances are approximate: the lookup tables are rounded to 6 bits.
- **Rotation** (`enable_pq(..., rotate=True)`) learns a PCA rotation that spreads variance evenly over the subspaces.
  - On SIFT1M with fast-scan, recall@10 at `nprobe=16` goes from 0.635 to 0.718 without re-ranking, and `k_factor=4` reaches what `k_factor=8` did (0.988 vs 0.956 at `nprobe=64`). With re-ranking that is about 5% more queries per second at the same recall, after the cost of rotating each query.
  - On GloVe (dimensions already uncorrelated) it's within 0.004 either way, and with `k_factor=16` there is little left to gain.
  - Training takes about 0.4 s longer on SIFT1M, and the index stores one `dim x dim` matrix (64 KB at 128 dimensions).
- **IVF SQ** on SIFT1M (all cores, busy machine):
  - 8 bits reached recall@10 0.925 at `nprobe=16` and 0.985 at 64 (floats: 0.932 and 0.995), at 1.3 to 1.4x the queries per second of float lists, in a quarter of the memory;
  - 4 bits + `RefineIndex(k_factor=8)` matched the floats' recall at the same speed-up;
  - on one thread the gain mostly disappears: SQ helps because the float scan is limited by memory bandwidth.
  - When raw vectors fit in memory, fast-scan PQ + `RefineIndex` is still faster, and HNSW-SQ8 is faster at the same recall for about twice the memory.
- **`precomputed_tables`** exist once PQ is enabled and trained, if `nlist * num_subspaces * centroids_per_subspace * 4` bytes fit in 256 MB. They're always off with `Metric.InnerProduct`, and with `Metric.Cosine` when it scores by inner product (`cosine_inner_product`), which need only one table per query.

### HNSW: `M`, deletes and SQ

- **Choosing `M`:** on GloVe-100, `M=48` answered 1.5x more queries per second than `M=16` at 0.90 and 0.95 recall, and only `M=48` reached 0.99. It builds about 5x slower and adds 256 bytes of links per vector.
- **Deletes** only mark vectors: queries still route through them so the graph stays connected, but never return them. `compact()` rebuilds the graph, which takes about as long as building it again.
- **SQ** maps each dimension's trained range onto 256 (8-bit) or 16 (4-bit) evenly spaced values. Values outside the training sample's range are clamped, so train on a representative sample.
- **SQ on SIFT1M,** busy machine, `ef_search=256`:
  - 8 bits + `RefineIndex(k_factor=2)` matched the float graph's recall (0.996) at 1.4x its queries per second on all cores (15.8k vs 11.4k) and 1.7x on one thread;
  - 4 bits + `k_factor=4` did nearly the same (0.995, 15.6k);
  - without re-ranking, 8 bits reaches 0.986 and 4 bits only 0.86.
  - 4 bits is no faster than 8, because searches wait on memory latency rather than bytes moved; choose it to halve code memory.
- **SQ on GloVe-100 (cosine):** 8 bits + `k_factor=2` matched the floats exactly; 4 bits alone reached only 0.70 and needed `k_factor=8`.

### Sparse indexes

- **`InvertedIndex` pruning** gives 1.6x more queries per second at `k = 10` on BEIR FiQA (58k documents) with BM25, and about the same at `k = 1000`. Results are identical with it on or off. `benchmarks/sparse_bm25.py` measures it.
- **`SparseApproxIndex`** on SPLADE vectors of 1M MS MARCO passages (big-ann-benchmarks sparse track), one thread on an M3, against exact search at 118 queries per second:

| `query_terms` / `list_depth` / `k_factor` | recall@10 | queries per second |
| --- | --- | --- |
| 10 / 2,000 / 50 | 0.907 | 2,477 (21x) |
| 10 / 10,000 / 10 (the defaults) | 0.962 | 1,621 (14x) |
| 10 / 10,000 / 50 | 0.989 | 1,183 (10x) |
| 20 / 10,000 / 50 | 0.994 | 653 (5.5x) |

  On a 4-CPU x86 VM the defaults gave 0.955 recall at 10.6x exact search on one thread (614 vs 58 queries per second) and 8.0x on all threads (#59). `benchmarks/sparse_bigann.py --approx` measures it.

- **`BM25`** (`bm25.hpp`, #159) moved here from the integrations, which had identical Python copies. It keeps the term ids and values of that Python class bit for bit, so stores saved with it still work: tokens are hashed with zlib's CRC-32 while scanning (no per-token string), stopwords are checked as one packed 64-bit word, and the two non-ASCII characters Python lowercases to ASCII (U+212A to `k`, U+0130 to `i` plus a combining dot) are special-cased. Documents are counted in parallel and merged into the `df` map serially. On FiQA (58k documents) a rebuild takes 0.15 s on all M3 threads, 0.53 s on one, against 3.3 s for the Python class; about 4.7 s at 1M documents. That is fast enough that the counts aren't saved in the index file.

### Hybrid search

`benchmarks/hybrid_beir.py` ranks BEIR test queries with BM25 alone, dense alone (exact cosine) and a `HybridIndex`, against the human relevance labels. nDCG@10:

| | SciFact, MiniLM | SciFact, bge-small | FiQA, MiniLM | FiQA, bge-small |
| --- | --- | --- | --- | --- |
| BM25 alone | 0.664 | 0.664 | 0.238 | 0.238 |
| dense alone | 0.645 | 0.720 | 0.369 | 0.385 |
| `HybridIndex`, `"rrf"` | 0.685 | 0.715 | 0.352 | 0.350 |
| `HybridIndex`, `"linear"` (1, 1), the default | 0.710 | 0.732 | 0.375 | 0.374 |
| `"linear"`, `tune_weights` on the test queries | 0.710 (1, 1) | 0.740 (1, 0.5) | 0.402 (1, 0.5) | 0.402 (1, 0.5) |

- **Setup:** SciFact (5,183 abstracts, 300 queries) and FiQA (57,638 forum answers, 648 queries); models `all-MiniLM-L6-v2` and `bge-small-en-v1.5` (fastembed's quantized ONNX build); default `depth_factor` 5. BM25 and dense match published BEIR figures.
- **Hybrid helps when fused well.** Equal-weight linear fusion beat the better single retriever in 3 of 4 cases, and tuned weights by up to +0.05 nDCG@10. Recall@100 on SciFact rose from 0.886 (BM25) and 0.925 (MiniLM) to about 0.965.
- **RRF trusts a weak retriever's ranks as much as a strong one's.** Where BM25 is much weaker (FiQA), RRF fell below dense alone, by up to 0.035. It is safest when both sides are about equally good.
- **Tuning on the test queries is optimistic,** and the best weights differ by dataset. A stronger dense model leaves less for BM25 to add. On SciFact MiniLM, (0.5, 1) ties (1, 1); `tune_weights` keeps the earlier pair in its grid.
- **Held out, tuning still pays where the sides differ in strength.** Tuned on the even-numbered queries and scored on the odd ones, nDCG@10 went from 0.361 to 0.378 (FiQA, MiniLM) and 0.368 to 0.391 (FiQA, bge-small), both at (1, 0.5). On SciFact it picked (0.75, 1) and (1, 1) and changed nothing beyond noise (0.709 to 0.707, 0.728 both).

### Multi-vector search

`benchmarks/multi_vector_beir.py` (issue #61) encodes BEIR SciFact with ColBERTv2 through fastembed (5,183 documents, 1,482,423 token vectors of 128 dimensions, 286 per document; 300 queries of 32-33 tokens) and searches it with a `MultiVectorIndex`. Exact MaxSim over the whole corpus gives nDCG@10 0.706 (NumPy brute force, 42 ms per query on all M3 cores). Recall@10 is against that exact ranking; latency is the median single query on one thread:

| Token index | `token_k` | `k_factor` | Recall@10 | nDCG@10 | ms / query |
| --- | --- | --- | --- | --- | --- |
| IVF fast-scan (nlist 4,870, nprobe 16, m 64) + SQ8 store, centroid scoring | 128 | 4 | 0.895 | 0.696 | 3.5 |
| | 128 | 10 (default) | 0.961 | 0.701 | 4.3 |
| | 512 | 4 | 0.872 | 0.689 | 6.2 |
| | 512 | 10 | 0.948 | 0.701 | 7.1 |
| HNSW (M 16, ef_search 64), imputed estimates | 128 | 10 | 0.850 | 0.703 | 3.3 |
| | 512 | 10 | 0.952 | 0.706 | 7.9 |

- **Close to exact quality at a fraction of the cost.** At the defaults the IVF index finds 96% of exact MaxSim's top 10 at 4.3 ms per query, against 42 ms for brute force on all cores; nDCG@10 is within 0.005 of exact.
- **Centroid scoring made the defaults work.** With the imputed estimate the same IVF index found 0.847 of the top 10 at the defaults (0.711 at `k_factor` 4) in 3.2 ms; scoring candidates by their tokens' centroids costs about 1 ms more and lifts that to 0.961 (0.895). More fetched tokens bring more candidates that the centroid estimate has to tell apart, so `token_k` 512 with `k_factor` 4 is slightly worse than 128.
- **Exact scoring is one sgemm per document.** Scoring a token row at a time against every query token with the float kernel took 8.1 ms per query at the defaults (imputed estimates), about 60 µs per document re-scored; one `cblas_sgemm` per document (Accelerate) took it to 3.2 ms, with identical recall and nDCG, and batch throughput from 589 to 1,217 QPS.
- **On x86 with OpenBLAS** (4-core VM1, synthetic ColBERT-shaped data: 5,000 documents of 200-371 unit 128-d tokens, 32-token queries, the same fast-scan settings), single queries at `k_factor` 10 went from 12.7-13.6 to 6.5-6.9 ms. Batches first ran 25% slower (214 to 160 QPS) because OpenBLAS started 4 threads inside each of the 4 workers' sgemm calls; with `OPENBLAS_NUM_THREADS=1` they ran 46% faster (312 QPS). OpenBLAS can't be told to stay single-threaded for one call, so batches now keep the float kernel when it is multi-threaded (189-212 QPS, level with before within the run-to-run spread).
- **Memory is the token vectors.** The file is 781 MiB with fast-scan, of which 724 MiB are the float token vectors kept for step 3, and 918 MiB with HNSW (floats plus the graph).
- **SQ codes for step 3 cost nothing at 8 bits.** With `enable_sq(8)` (trained on 200,000 sampled tokens) the same fast-scan index is 238 MiB (181 MiB of codes), and recall@10 and nDCG@10 match floats within 0.0014 at every setting above (0.847 / 0.705 at the defaults), at the same latency (3.2 ms at the defaults with sgemm, 8.3 vs 8.1 before it). 4 bits give 148 MiB, nDCG@10 still 0.704-0.705, but recall@10 0.007-0.036 lower and, measured before sgemm, 15-18% slower: decoding 4-bit codes costs more than the memory it saves. A document's codes are decoded once into a block for its sgemm.
**FiQA** (57,638 forum answers, 8,157,888 tokens, 142 per document; 648 queries; VM2, 8-core Zen 4, OpenBLAS) is harder. Exact MaxSim scores nDCG@10 0.365 (published ColBERTv2: about 0.356), in 409 ms per query by brute force. IVF fast-scan with the SQ8 token store and centroid scoring (1,311 MiB; 4,283 MiB with floats, same recall), recall@10 / nDCG@10 / single-query ms:

| `token_k` | `k_factor` 4 | `k_factor` 10 | `k_factor` 25 |
| --- | --- | --- | --- |
| 128 | 0.846 / 0.343 / 8.7 | 0.905 / 0.351 / 10.8 | 0.921 / 0.355 / 15.5 |
| 512 | 0.822 / 0.340 / 12.9 | 0.930 / 0.354 / 15.4 | 0.970 / 0.359 / 21.1 |

Before centroid scoring, with the imputed estimate (1,295 MiB):

| `token_k` | `k_factor` 10 | `k_factor` 25 | `k_factor` 50 |
| --- | --- | --- | --- |
| 128 | 0.684 / 0.331 / 8.5 | 0.816 / 0.352 / 12.1 | 0.883 / 0.355 / 18.0 |
| 512 | 0.747 / 0.342 / 11.0 | 0.868 / 0.354 / 15.2 | 0.927 / 0.359 / 22.0 |
| 2048 | 0.885 / 0.356 / 19.8 | 0.947 / 0.360 / 24.3 | 0.974 / 0.364 / 31.6 |

- **The imputed estimate lost 0.034 nDCG@10 at the defaults,** where it lost nothing on SciFact. At `token_k` 128, `k_factor` 10 to 50 lifted recall@10 from 0.68 to 0.88: the documents were among the candidates, but the estimates ranked them too low to be re-scored. Centroid scoring ranks them well enough that the defaults reach 0.905 (0.351 nDCG@10) at 10.8 ms, and `k_factor` 4 reaches 0.846 at the 8.7 ms the imputed defaults took for 0.684. In a Python prototype on the same candidates, counting 0 for a missing query token instead of the lowest fetched similarity reached 0.729.

**VIBE `cqadupstack-colbert-128-chamfer`** (`benchmarks/multi_vector_vibe.py`): the ColBERT token sets VIBE reduces to single vectors for `cqadupstack-muvera-5120-ip` and `-lemur-2048-ip`. 457,149 documents, 48,812,876 tokens (107 per document), 1,000 queries of 32 tokens. The file has no neighbors; the script computes exact MaxSim top 100 (3.9 hours on VM2, about 14 s per query). IVF fast-scan with nlist 16,384 and the SQ8 token store: 7,699 MiB, trained in 84 s, added in 884 s. Recall@10 / single-query ms / batch QPS:

| `token_k`, `k_factor` | nprobe 16 | nprobe 32 |
| --- | --- | --- |
| 128, 4 | 0.750 / 11.1 / 152 | 0.756 / 14.9 / 137 |
| 128, 10 (defaults) | 0.831 / 12.4 / 108 | 0.836 / 16.1 / 100 |
| 512, 4 | 0.809 / 14.3 / 143 | 0.815 / 18.4 / 129 |
| 512, 10 | 0.890 / 15.5 / 87 | 0.896 / 19.5 / 82 |

With centroid scoring (7,792 MiB, nprobe 16), recall@10 / single-query ms / batch QPS: `token_k` 128 with `k_factor` 4: 0.831 / 12.5 / 114; 128, 10: 0.835 / 14.0 / 83; 512, 4: 0.933 / 17.5 / 101; 512, 10: 0.946 / 18.6 / 66.

- nprobe adds little. With imputed estimates `k_factor` added most, as on FiQA; with centroid scoring `token_k` 128 stops near 0.83 whatever `k_factor` is, so at 457k documents the true top 10 aren't all among the candidates 128 tokens per query token bring. At `token_k` 512 centroid scoring reaches 0.93-0.95. Large collections want `token_k` 512; the default stays 128, which SciFact and FiQA suit. VIBE scores its MUVERA and LEMUR reductions against their own inner-product neighbors, not against exact MaxSim, so their published recall isn't comparable with these.

- A `FlatIndex` token index searches every token for every query token, 600 to 800 ms per query here: only for small collections.

### Inner product

- **HNSW** links its graph as if every stored vector had one more coordinate, `sqrt(M^2 - |x|^2)` with `M` the largest stored length, which turns inner product search into L2 search for the links. At `ef_search=64`, recall@10 was 0.96 instead of 0.05 on ann-benchmarks' Last.fm factors, and 0.50 instead of 0.05 on VIBE's llama-128-ip, against linking by raw inner product as hnswlib does.
- **IVF** clusters by L2 and probes the lists whose centroids have the largest `q . c`. With exact lists and `nprobe=64`, recall@10 was 0.98 on Last.fm, 0.88 on VIBE's yi-128-ip and 0.84 on llama-128-ip; with fast-scan PQ (rotated, `dim / 2` subspaces) and `RefineIndex(k_factor=8)`, 0.91, 0.81 and 0.73.

### Filtered search

- **How each index filters:**
  - `FlatIndex` scores only the allowed vectors.
  - `IVFIndex` skips the others while scanning, and keeps probing the next nearest lists until it has `k` allowed vectors.
  - `HNSWIndex` walks its graph through every node but returns only allowed ones.
  - A `RefineIndex` passes the filter to its base and re-ranks as usual.
- **Narrow filters are scored directly, which is exact:**
  - HNSW below about `sqrt(ef_search * M * size)` allowed vectors, about 2% of SIFT1M at `ef_search=64` and 2.5% at 128;
  - a plain or SQ `IVFIndex` at up to `3 * nlist` allowed vectors;
  - a `RefineIndex` over IVF at up to `6 * nlist`, from its raw copies.
  - A PQ `IVFIndex` doesn't do this, so wrap it in a `RefineIndex` for narrow filters.
- **HNSW `filter_ef_scaling`** narrows the search width to `max(k, ef_search * cbrt(s))` for a fraction `s` allowed (sqrt before 0.1.0a30, #153). A filtered beam finds more of its true neighbors than an unfiltered one, so at the full `ef_search` it overshoots unfiltered recall at several times the cost.
  - With the scaling, filtered recall stays at or above unfiltered from 2% to 20% allowed on SIFT1M, yahoo-minilm-384 and arxiv-nomic-768 at `ef_search` 32 and 64 (arxiv ef 32: 0.958-0.966 against 0.958).
  - Queries are up to several times faster than at the full `ef_search` (sqrt scaling on SIFT1M at 10%: 405 to 143 µs).
- **IVF `filter_probe_scaling`** probes about `0.75 * nprobe * s^(-1/3)` lists for a fraction `s` allowed.
  - On SIFT1M at `nprobe=16` that keeps recall at 0.92 to 0.96 from 0.2% to 20% allowed (0.93 unfiltered), where stopping at the first 10 allowed vectors gave 0.60 to 0.88. It costs 1.3 to 5.7 times fewer queries per second.
  - It helps most on hard data (GloVe-100: filtered recall 0.50 to 0.75 off, 0.72 to 0.78 on, 0.81 unfiltered). Where filtered recall is already high (fashion-mnist: 0.98 or more either way), turning it off is safe and up to 1.9 times faster.
- **Cost of `allowed`:** a pass over the ids per call, plus one bit per vector in the index. The per-selectivity numbers are under [Benchmarks](#benchmarks-benchmarksbench_indexespy).

### Metadata

- **Types:** a column's type is fixed by the first add that has it, or by `add_metadata_column`. Bool arrays become ints. Ints are accepted into a float column (ints beyond 2^53 are rounded to the nearest float); floats into an int column raise `ValueError`.
- **Long filter chains built in code:** adding terms one `|` at a time copies the chain each step, so it gets slow past a few thousand terms; use `qann.any_of` / `qann.all_of`. For one column against many values, `isin` is one condition, scanned once per query instead of once per value.
- **SQL strings in detail:**
  - Keywords are case-insensitive and follow SQL's precedence. Strings are `'...'` (`''` for a quote); quote column names that are keywords or contain non-ASCII characters as `"..."`.
  - Numbers that overflow, such as `1e400`, raise `ValueError`, and a syntax error raises `ValueError` with its column.
  - Filters nest up to 256 levels of parentheses or `NOT`; long `AND` / `OR` chains don't count toward that.
  - A string may have up to 1024 conditions (an `IN` list counts once), so filter strings from users can't make a query scan its columns thousands of times. `qann.set_max_filter_conditions(n)` changes the limit for the process; filters built with `qann.field` aren't limited.
- **Cost:** each query call scans the columns its filter names once, shared by every row of a `batch_query`: about 0.4 ms per condition per million vectors. Storage:
  - strings: each distinct value once, plus 4 bytes per vector;
  - ints and floats: 8 bytes per vector;
  - every column: 1 byte per vector for its null flag.
- **`add_metadata_column` details:**
  - `default` can't be combined with `ids` / `values` (`TypeError`).
  - Unknown, deleted or repeated ids raise `ValueError`, and a failed call changes nothing.
  - `compact()` never removes columns, even ones left with no values; it does free strings no vector uses any more.
  - Re-adding a removed id doesn't bring back its old metadata: pass it again with the `add`.

### Saving and loading

- **Interrupted saves:** the file is written next to the target as `<path>.tmp` and renamed into place when complete, so a failed save never leaves a partial file or destroys an existing one.
- **Memory-mapped loading:** `qann.load(path, mmap=True)` leaves the largest parts of a file in place and reads them through the page cache as queries need them, so loading is quick and memory holds only what every query needs. It maps a RefineIndex's raw vectors (`dim * 4` bytes per vector), an IVFIndex's float and SQ lists, and the posting lists of InvertedIndex and SparseApproxIndex (8 bytes per stored term) with SparseApproxIndex's forward index; PQ codes, graphs, ids and metadata are read in. Results are identical. A sparse load still checks every posting, so it reads the file once, though without keeping it in the process's memory. A RefineIndex needs a file saved in format 10 (0.1.0a25 onward), IVF and sparse lists format 11; older files load without `mmap` (IVF and sparse lists are just read in) and can be saved again. Compacting a mapped sparse index writes its compacted lists to a temporary file next to the index, so it needs write access there and that much free disk. The file must stay in place while the index is open; saving over it is safe. Removed vectors stay in the file, and on a mapped IVF list those added after loading stay in RAM, after `compact()` until the next `save`.
- **Durable writes** (`journal.hpp`, #145 stage 1): `index.persist(dir)` saves the index into `dir` as `index-1.qann` and attaches a `Journal`; `qann.open(dir)` loads the checkpoint and replays the log. Files: `MANIFEST` (magic `QMAN`, version, generation `g`, CRC), `index-g.qann` (an ordinary index file) and `wal-g.log` (magic `QWAL`, version, `g`, then records of `u32 length | u32 CRC-32C | u8 op | payload`, payloads in the index files' raw layout). The library itself doesn't log: the bindings apply each add, remove or metadata change and then append its record under the same exclusive lock, so the log holds exactly the writes that succeeded, in order, with an add's assigned ids (replay checks it gets the same ones). `sync()` runs outside the lock; a waiting writer becomes the leader, fsyncs everything appended so far and wakes the rest (group commit). A checkpoint, under the shared lock, saves generation `g + 1`, syncs it, creates its empty log, then renames a new `MANIFEST` into place and syncs the directory; a crash before the rename leaves `g` intact, and `qann.open` deletes the other generation's files. Replay stops at the first record that is cut short or fails its CRC and truncates the log there. Training, `enable_pq` / `enable_sq` and `compact()` aren't logged; they checkpoint. A failed append or fsync marks the store failed: the in-memory index may hold a write the log lacks, so later writes raise until it is reopened. CRC-32C uses the CPU instruction where the build enables it (SSE4.2 on x86, the ARM CRC extension on Apple arm64), slicing-by-8 tables otherwise. Measured on the M3: an add of 10 768-d vectors goes from ~10 to ~80-150 us (the fsync), 1,000 vectors from ~0.3-3 ms to ~6 ms; a checkpoint of 100k x 768 takes 0.5 s, and opening it with a 100k-vector log to replay 0.14 s.
- **Compatibility:** files saved by 0.1.0a4, 0.1.0a6, 0.1.0a7, 0.1.0a10, 0.1.0a11 and 0.1.0a12 onward all still load (see [File Format](#file-format-srcserializehpp)). A file from a newer release than the one loading it raises `RuntimeError` rather than being misread.

---

## Benchmarks (`benchmarks/bench_indexes.py`)

Recall@10 (overlap of the returned top 10 with the true top 10), QPS on all cores (`query_batch`) and bytes per vector for Flat, IVF, IVF + PQ (ADC and SDC, m ∈ {8, 16, 32}), IVF + fast-scan PQ (m ∈ {32, 64}, 4-bit), IVF + PQ + re-ranking (`k_factor` ∈ {4, 16}), IVF + SQ8, IVF + SQ4 alone and re-ranked (`k_factor = 8`), sweeping `nprobe` from 1 to 128, and HNSW (`M = 16`, `ef_construction = 200`; float, SQ8, SQ4, and each SQ width re-ranked: SQ8 with `k_factor = 2`, SQ4 with 4), sweeping `ef_search` from 10 to 256. Training uses each dataset's `learn` set; `nlist ≈ √N`. Each configuration's QPS is the best of 3 full passes, so cold caches after a build don't distort the first measurement. Writes `benchmarks/results/<dataset>.csv` and a recall-vs-QPS plot.

```bash
PYTHONPATH=build python3 benchmarks/bench_indexes.py                    # siftsmall (10k)
PYTHONPATH=build python3 benchmarks/bench_indexes.py --check benchmarks/baseline_siftsmall.json
PYTHONPATH=build python3 benchmarks/bench_indexes.py --threads 1       # single-threaded (default 0 = all cores)
python3 benchmarks/compare.py [ref] [--dataset sift] [--rounds N]       # ref (default HEAD) vs working tree
PYTHONPATH=build python3 benchmarks/bench_indexes.py --dataset sift     # SIFT1M
PYTHONPATH=build python3 benchmarks/bench_indexes.py --dataset glove-100  # GloVe-100, cosine (pip install h5py)
PYTHONPATH=build python3 benchmarks/bench_indexes.py --max-queries 1000
```

- **Recall gate**: `--seed N --write-baseline FILE` records recall for every row; `--check FILE` reruns with the baseline's dataset and seed and exits 1 if any row drops more than `--tolerance` (default 0.02). `benchmarks/baseline_siftsmall.json` (seed 1) is the committed baseline. Regenerate it when a change is *meant* to move recall.
- **`compare.py`**: builds `ref` in a temporary copy (reusing `build/_deps` sources), runs each side's own `bench_indexes.py` alternately for `--rounds`, keeps the best QPS and fastest build per row, and prints recall, QPS ratios and build times. Speed is compared locally rather than in CI because shared CI runners vary 10 to 20% run to run.

Datasets come from `ftp://ftp.irisa.fr/local/texmex/corpus/` (`siftsmall.tar.gz`, `sift.tar.gz`), extracted into `benchmarks/data/`, and from ann-benchmarks (`http://ann-benchmarks.com/glove-100-angular.hdf5`, saved as `benchmarks/data/glove-100/glove-100-angular.hdf5`). Each dataset sets its metric and PQ sizes in `DATASETS`: PQ subspace counts must divide `dim`, so GloVe (dim 100) uses PQ10 / 20 / 25 and fast-scan 20 / 50 (10 and 25 bytes). GloVe has no learn set, so training uses a fixed random sample of 100k base vectors.

**SIFT1M on all cores, after 0.1.0a11** (`main` at `ecea2bb`, with SQ HNSW; Apple M3, 4 performance + 4 efficiency cores, `nlist = 1000`, 10k queries, seed 1). The machine was busy during this run (load average 13 to 138), so absolute QPS is low (Flat 106 vs 196 on an idle machine, plain IVF 6.9k at `nprobe = 16` vs 10.2k); compare rows within the table.

| Index | B/vec | `nprobe = 16` recall@10 | QPS | `nprobe = 64` recall@10 | QPS |
|---|---|---|---|---|---|
| Flat | 512 | 0.999 (exact scan) | 106 | | |
| Plain IVF | 516 | 0.932 | 6.9k | 0.995 | 1.7k |
| IVF + PQ16 | 20 | 0.555 | 31.5k | 0.565 | 8.9k |
| IVF + PQ64×4 fast-scan | 36 | 0.635 | 53.9k | 0.651 | 14.1k |
| IVF + PQ16 + R16 | 532 | 0.929 | 24.5k | 0.988 | 7.7k |
| IVF + PQ32 + R16 | 548 | 0.932 | 15.0k | 0.995 | 4.5k |
| IVF + PQ32×4 fast-scan + R16 | 532 | 0.912 | 60.1k | 0.962 | 30.2k |
| IVF + PQ64×4 fast-scan + R16 | 548 | 0.931 | 39.4k | 0.995 | 16.9k |

HNSW in the same run (`M = 16`, `ef_construction = 200`; B/vec counts the vector or its codes plus level-0 links, and re-ranked rows add the raw floats):

| Index | B/vec | `ef = 32` recall@10 | QPS | `ef = 64` | QPS | `ef = 128` | QPS | `ef = 256` | QPS | build |
|---|---|---|---|---|---|---|---|---|---|---|
| HNSW (floats) | 644 | 0.897 | 70.4k | 0.960 | 40.8k | 0.987 | 22.4k | 0.996 | 11.4k | 75 s |
| HNSW-SQ8 | 260 | 0.892 | 92.2k | 0.953 | 51.5k | 0.978 | 27.6k | 0.986 | 14.7k | 50 s |
| HNSW-SQ8 + R2 | 772 | 0.896 | 83.7k | 0.960 | 50.7k | 0.987 | 28.6k | 0.996 | 15.8k | |
| HNSW-SQ4 | 196 | 0.805 | 87.0k | 0.840 | 52.1k | 0.853 | 28.9k | 0.857 | 15.3k | 64 s |
| HNSW-SQ4 + R4 | 708 | 0.920 | 70.6k | 0.957 | 47.7k | 0.986 | 28.3k | 0.995 | 15.6k | |

- At 0.93 recall, PQ64×4 fast-scan + R16 is 5.7× plain IVF and 1.6× PQ16 + R16. At 0.995 it is 10× plain IVF and 3.8× PQ32 + R16, the regular-PQ configuration with the same recall.
- PQ32×4 fast-scan is the fastest IVF configuration but tops out at 0.96 recall with R16; use PQ64×4 when recall matters.
- At 0.995, compressed HNSW nearly closes the gap to IVF: SQ8 + R2 at 15.8k and SQ4 + R4 at 15.6k against fast-scan + R16 at 16.9k (0.93×), where the float graph is at 11.4k (0.67×). Around 0.96 recall HNSW is ahead: SQ8 + R2 reaches 0.960 at 50.7k, while fast-scan + R4 reaches 0.956 at `nprobe = 64` with 17.2k.
- SQ8 alone loses little recall (0.978 vs 0.987 at `ef = 128`) at 40% of the float graph's memory; SQ4 alone levels off near 0.86, so it needs re-ranking. SQ4 is no faster than SQ8: a search waits on the latency of each random read, not on the bytes moved.
- PQ alone plateaus at 0.38 / 0.56 / 0.73 recall for m = 8 / 16 / 32; re-ranking lifts m = 16 to 0.99 and m = 32 to 0.995.
- SDC recall *falls* as `nprobe` grows, because more candidates expose its query-side quantization error.

Thread scaling (`set_num_threads`, same commit, every index built once on all cores; QPS by thread count). The machine was busy here too (load average 22 to 90), so the steps are noisy; the HNSW-SQ8 `ef = 256` drop at 8 threads is noise, not a real slowdown.

| Index | recall@10 | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Plain IVF, `nprobe = 16` | 0.932 | 2.3k | 3.7k (1.6×) | 4.2k (1.8×) | 4.7k (2.0×) |
| IVF + PQ16, `nprobe = 16` | 0.555 | 10.3k | 19.1k (1.9×) | 24.9k (2.4×) | 29.0k (2.8×) |
| IVF + PQ16 + R16, `nprobe = 16` | 0.929 | 8.6k | 9.8k (1.1×) | 18.3k (2.1×) | 26.3k (3.1×) |
| IVF + PQ64×4 fast-scan + R16, `nprobe = 16` | 0.931 | 11.1k | 22.8k (2.1×) | 30.5k (2.7×) | 33.2k (3.0×) |
| IVF + PQ64×4 fast-scan + R16, `nprobe = 64` | 0.995 | 5.3k | 9.5k (1.8×) | 12.4k (2.4×) | 14.7k (2.8×) |
| HNSW, `ef = 64` | 0.960 | 12.7k | 19.4k (1.5×) | 26.1k (2.1×) | 32.9k (2.6×) |
| HNSW, `ef = 256` | 0.995 | 3.0k | 6.0k (2.0×) | 8.6k (2.9×) | 9.9k (3.3×) |
| HNSW-SQ8 + R2, `ef = 64` | 0.960 | 20.3k | 31.1k (1.5×) | 34.7k (1.7×) | 42.8k (2.1×) |
| HNSW-SQ8 + R2, `ef = 256` | 0.996 | 5.2k | 8.5k (1.6×) | 11.7k (2.3×) | 9.8k |

- Single-threaded, SQ8 is where compression pays most: HNSW-SQ8 + R2 is 1.6× the float graph at `ef = 64` and 1.7× at 256, with the same recall. On all cores the gain shrinks (about 1.3×), as threads already overlap the memory waits that SQ8 shortens.
- Plain IVF barely scales: it streams 512-byte raw vectors and is limited by memory bandwidth, while PQ and fast-scan scan small codes and keep scaling. The efficiency cores add less than the performance cores.
- On one thread, fast-scan + R16 at 0.995 (5.3k) beats the float HNSW at the same recall (3.0k) and matches SQ8 + R2 (5.2k).

**GloVe-100 on all cores, cosine** (1,183,514 word vectors, dim 100, 10k queries, ground truth from ann-benchmarks' angular neighbors, `nlist = 1088`, seed 1, same commit as the SIFT1M run plus the GloVe loader). The machine was even busier (load average 80 to 135), so QPS is rough; compare within the table. Flat returns recall 1.000, which checks the cosine metric against the dataset's own ground truth.

| Index | B/vec | recall@10 / QPS at `nprobe` 16 | 64 | 128 |
|---|---|---|---|---|
| Plain IVF | 404 | 0.784 / 5.9k | 0.903 / 1.4k | 0.947 / 0.8k |
| IVF + PQ25 + R16 | 429 | 0.783 / 16.9k | 0.900 / 5.6k | 0.942 / 3.0k |
| IVF + PQ50×4 fast-scan + R16 | 429 | 0.782 / 47.6k | 0.897 / 18.6k | 0.938 / 9.5k |

| Index | B/vec | recall@10 / QPS at `ef` 64 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| HNSW (floats) | 532 | 0.761 / 28.2k | 0.884 / 8.7k | 0.926 / 4.4k | 0.956 / 2.3k |
| HNSW-SQ8 | 232 | 0.756 / 34.5k | 0.875 / 10.4k | | |
| HNSW-SQ8 + R2 | 632 | 0.761 / 27.0k | 0.885 / 9.6k | 0.926 / 4.1k | 0.956 / 2.7k |
| HNSW-SQ4 | 182 | 0.624 / 35.3k | 0.697 / 11.1k | | |
| HNSW-SQ4 + R4 | 582 | 0.747 / 34.4k | 0.871 / 10.7k | | |
| HNSW-SQ4 + R8 | 582 | 0.774 / 28.7k | 0.875 / 10.5k | 0.917 / 5.9k | 0.950 / 3.1k |

(`ef` 512 and 1024 come from a second run on the same busy machine; with `k_factor = 8` the base searches with `ef = max(ef_search, 80)`, which is why SQ4 + R8 beats the floats at 64.)

- GloVe is much harder than SIFT: at the same settings every index loses 0.05 to 0.1 recall, and reaching 0.95 takes `nprobe = 128` or `ef_search = 1024` rather than 64 and 256.
- Here IVF + fast-scan + re-ranking is the fastest path up to about 0.94 recall (0.897 at 18.6k vs HNSW's 0.884 at 8.7k), the opposite of SIFT1M. HNSW with `M = 16` reaches 0.95 only at `ef = 1024` (2.3k); a larger `M` is the usual fix for GloVe and was not swept.
- SQ8 holds up on real embeddings: alone it loses 0.01 against the floats, and with `k_factor = 2` it matches them exactly at every `ef`.
- SQ4 does not: 16 levels per dimension are coarse for GloVe's continuous values, so alone it levels off near 0.70 (0.86 on SIFT), and `k_factor = 4` stays 0.01 short. `k_factor = 8` matches the floats within 0.01, so use 8 for SQ4 on embeddings like these.

**HNSW `M` sweep** (`benchmarks/hnsw_m_sweep.py`, issue #33): one float graph per (`M`, `ef_construction`) of (16, 200), (32, 300) and (48, 400), `ef_search` swept over 16 to 1024 (doubling), then the smallest `ef` reaching each recall target timed on all cores. The timings alternate between the three graphs in 3 rounds and keep each one's best, because load swung between about 40 and 390 during the run; a first run timed the configurations one after another and its QPS contradicted itself, so only its recall (identical) is used. Each `ef` step doubles, so a row can overshoot its target, which understates the gaps. SQ8 + R2 matched the float recall at every `M` and `ef` on both datasets (first run).

| GloVe-100 | build | link bytes / vec | QPS at 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| `M = 16` | 121 s | 132 | 4.4k (`ef` 512) | 2.4k (`ef` 1024) | not reached |
| `M = 32` | 384 s | 260 | 5.1k (`ef` 256) | 2.7k (`ef` 512) | not reached |
| `M = 48` | 625 s | 388 | 6.7k (`ef` 128) | 3.7k (`ef` 256) | 1.0k (`ef` 1024) |

| SIFT1M | build | link bytes / vec | QPS at 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| `M = 16` | 78 s | 132 | 29.6k (`ef` 64) | 30.1k (`ef` 64) | 9.6k (`ef` 256) |
| `M = 32` | 169 s | 260 | 39.9k (`ef` 32) | 23.8k (`ef` 64) | 12.5k (`ef` 128) |
| `M = 48` | 246 s | 388 | 34.2k (`ef` 32) | 36.4k (`ef` 32) | 11.2k (`ef` 128) |

- On GloVe a larger `M` is clearly worth it: `M = 48` is about 1.5× `M = 16` at 0.90 and 0.95, and the only one to reach 0.99 within `ef = 1024`. Recall at `ef = 256` goes 0.884 / 0.941 / 0.962. The cost is a 5× longer build and 256 more bytes of links per vector (more than half the 400-byte vector).
- On SIFT `M = 16` is enough up to 0.95 (the differences there are within one `ef` step); at 0.99 `M = 32` is 1.3× faster and `M = 48` adds nothing.
- So the default stays `M = 16` (fast builds, right for SIFT-like data), and the README advises `M = 32` to 48 for high-dimensional embeddings like GloVe. Even at `M = 48`, IVF + PQ50×4 fast-scan + R16 stays ahead on GloVe up to 0.94 (18.6k at 0.897 in the earlier run, against 6.7k at 0.925 here, though from runs at different load).

**IVF + SQ** (`benchmarks/bench_indexes.py` rows `IVF-SQ8`, `IVF-SQ4`, `IVF-SQ4+R8`; numbers from a separate script that built float, SQ8 and SQ4 + R8 IVF indexes from the same training and timed them in alternating rounds, best of 3, all cores, load 7 to 126):

| SIFT1M | B/vec | `nprobe = 16` recall / QPS | `nprobe = 64` |
|---|---|---|---|
| IVF (floats) | 516 | 0.932 / 9.2k | 0.995 / 2.5k |
| IVF-SQ8 | 132 | 0.925 / 13.0k (1.41×) | 0.985 / 3.3k (1.34×) |
| IVF-SQ4 + R8 | 580 | 0.932 / 11.9k (1.30×) | 0.995 / 3.2k (1.32×) |

| GloVe-100 (second run) | `nprobe = 8` | 16 | 32 | 128 |
|---|---|---|---|---|
| IVF (floats) | 0.707 / 19.4k | 0.784 / 11.3k | 0.849 / 3.1k | 0.947 / 0.8k |
| IVF-SQ8 | 0.702 / 1.53× | 0.778 / 0.89× | 0.840 / 1.34× | 0.934 / 1.56× |
| IVF-SQ4 + R8 | 0.707 / 1.25× | 0.784 / 0.65× | 0.848 / 1.36× | 0.947 / 1.56× |

- SQ8 costs about 0.01 recall (0.013 on GloVe at 128) for 4× smaller lists and 1.3-1.6× QPS; SQ4 + R8 recovers the floats' recall exactly at a similar speed-up, but keeps the raw vectors.
- GloVe at `nprobe = 16` was slower with SQ in both runs (0.68× / 0.85× in the first). It is not explained yet: the float rows' own QPS falls 3.6× from 16 to 32 lists for 2× the work, which suggests the float timing at 16 is the outlier, but the machine was too loaded (load ~100) to settle it.
- Positioning: IVF-SQ8 is the IVF option for high recall without raw vectors in RAM. HNSW-SQ8 reaches the same recall faster for about twice the memory (260 vs 132 B/vec on SIFT), and fast-scan + R16 is faster when the raw vectors fit.

**Filtered search** (`benchmarks/filter_selectivity.py`, issue #37): a random allowed set per selectivity, ground truth from a filtered `FlatIndex` query, 1,000 queries on all cores, timings in alternating rounds (best of 3). Load was 75 to 210 during the run, so the QPS are rough; recall is exact. Recall / QPS:

| SIFT1M allowed | Flat | IVF `nprobe = 16` | IVF-PQ64×4fs + R4 | HNSW `ef = 64` | HNSW-SQ8 + R2 |
|---|---|---|---|---|---|
| 100% | 1.000 / 170 | 0.929 / 5.0k | 0.900 / 8.9k | 0.954 / 5.8k | 0.957 / 6.7k |
| 20% | 1.000 / 280 | 0.891 / 6.0k | 0.880 / 9.9k | 0.992 / 3.4k | 0.993 / 5.3k |
| 5% | 1.000 / 740 | 0.845 / 5.6k | 0.843 / 10.7k | 0.998 / 2.0k | 0.999 / 2.9k |
| 2% | 1.000 / 4.9k | 0.795 / 8.7k | 0.795 / 46.4k | 1.000 / 4.8k | 1.000 / 8.5k |
| 0.5% | 1.000 / 20.6k | 0.704 / 8.2k | 0.704 / 44.0k | 1.000 / 24.2k | 1.000 / 23.1k |
| 0.1% | 1.000 / 135k | 0.519 / 9.4k | 0.750 / 19.4k | 1.000 / 127k | 1.000 / 122k |

- **HNSW** gains recall as the filter narrows (the beam searches longer for `ef` allowed nodes), and slows down until 3.2%, where it switches to scoring the allowed vectors directly: exact, and as fast as `FlatIndex` over the same set. (These rows predate `filter_ef_scaling` (#89), which now narrows the beam so filtered recall stays near unfiltered at 1.3-3.7x less time, with the switch at about 2%; see the HNSW section.) A separate run with the switch forced either way put the crossover between 3% and 5% for both the float and the SQ8 graph; graph search at 0.1% ran at ~100 QPS against ~120k for direct scoring.
- **IVF** lost recall as the filter narrowed (the table above, from before #72): the filtered top 10 at selectivity `s` lie about as deep as the unfiltered top `10 / s`, and those are spread over more lists than `nprobe`. Probing past `nprobe` only guaranteed `k` results, not the right ones. Since #72 a filtered query probes at least `0.75 * nprobe * s^(-1/3)` lists (`filter_probe_scaling`, on by default, not saved), measured on SIFT1M (`nlist` 1000, `nprobe` 16) to keep recall@10 at 0.92 to 0.96 from 0.2% to 20% allowed (unfiltered 0.93), at 1.3 to 5.7 times lower QPS than stopping at the first `k` allowed (plain IVF 0.5%: 170k QPS / 0.71 to 30k / 0.96; fast-scan + re-rank 1%: 104k / 0.75 to 31k / 0.95). `nprobe / s` was tried first and overshot (recall 1.0 at many times the cost). Raising `nprobe` restores recall at the usual cost; below ~1%, `FlatIndex` or `HNSWIndex` over the same vectors are both exact and faster. A `RefineIndex` over an IVF base skips the base when the filter allows at most `6 * nlist` vectors and scores them from its raw copies (`RefineIndex::use_direct` / `direct_scan`, #72). Against the scaled probing above on SIFT1M fast-scan + re-rank 4 (`nlist` 1000, `nprobe` 16), the exact direct scan ran at 110k QPS against 36k at 2,000 allowed, 49k against 37k at 5,000 and 23k against 36k at 10,000, a crossover near 6,400. A bare plain or SQ `IVFIndex` makes the same switch at `3 * nlist` allowed vectors (`IVFIndex::use_direct` / `direct_scan`), finding each through `slot_list_` / `slot_pos_` (6 bytes per vector, kept on add and rebuilt on compact and load, not saved). Against the scaled probing on SIFT1M, plain IVF's direct scan ran at 98k QPS against 44k at 2,000 allowed and 33k against 49k at 5,000, a crossover near 4,000; SQ's direct scoring is somewhat slower, hence 3. PQ has no lookup and doesn't switch: scoring scattered allowed vectors needs one ADC table per list, which measured 2-50x slower.

**Build times** on all cores (this run, busy machine): IVF trains in 2.3 s and adds 1M vectors in 1.1 s (`add_batch`); IVF + PQ16 trains in 5.2 s and adds in 4.0 s; PQ64×4 fast-scan, the fastest PQ build, 3.4 s and 1.9 s; HNSW builds in 50 to 75 s. On an idle machine earlier, IVF + PQ16 trained in 3.4 s (8.6 s on one thread) and added in 3.0 s. Before `assign_nearest`, IVF training took 37 s and IVF + PQ16 55 s.

The sections below are from earlier releases.

**Precomputed tables** (`profile_query`, `nprobe = 16`, 1 thread, both paths in one run): the ADC table build drops from 37.8 to 9.0 µs per query, taking IVF + PQ16 from 131 to 108 µs (+21% QPS). The code scan (~70 µs) is now most of a PQ query.

**Batched coarse search** (`profile_query`, which uses `query_batch`, 1 thread, `VECLIB_MAXIMUM_THREADS=1`): coarse search drops from about 19 µs to 7.5 µs per query. Together with precomputed tables, IVF + PQ16 goes from 131 to 103 µs per query and IVF + PQ16 + R16 from 188 to 149 µs. The machine was loaded (load average 6), so treat the totals as approximate; the coarse section is the reliable comparison. The thread-scaling table above predates both changes.

**Fast-scan** (`profile_query`, 1 thread, `VECLIB_MAXIMUM_THREADS=1`, `nprobe = 16`, IVF-PQ64×4fs vs IVF-PQ16 in the same run, load average 3 to 6): 49 vs 91 µs per query (1.9×), with the code scan at 33.5 vs 66 µs (2.0×); with re-ranking 102 vs 159 µs. In an earlier, more loaded run, `nprobe = 64` gave 184 vs 351 µs (1.9×). PQ64×4fs is also the more accurate of the two after re-ranking (see the fast-scan section). The scan is about half of PQ16's rather than the kernel's 6×: the kernel is ~19 µs per query, rounding the 16 lists' tables ~3 µs (NEON `quantize_lut`; ~10 µs scalar), and the rest is building the tables and pushing survivors. `fast_scan_block_mask` compares each block's sums with the threshold in registers, so blocks with no survivor (most of them once the top k fills) cost nothing beyond the kernel. Coarse search, re-ranking and result handling don't change, which bounds the end-to-end gain (~3.6× at most without re-ranking, ~2.8× with it, even if the scan took no time).


### RAG configuration matrix

`benchmarks/rag_matrix.py` (issue #143) measures the choices a RAG builder makes together: index type, compression, re-ranking, metadata filters and hybrid fusion. It reports answer quality, latency, memory and build time. The README's "Choosing a configuration" section draws on these tables.

**Setup.** AMD EPYC 9J14 VM, 8 cores, qann 0.1.0a28, idle machine, timings the best of 3 rounds. Each index sweeps its search setting (`nprobe` or `ef_search`) for top-10 queries and stops at its *operating point*, the cheapest setting within 0.005 nDCG@10 of exact search (BEIR, human labels) or reaching 0.95 recall@10 (arxiv, no labels).

- **Indexes:** IVF uses `nlist = max(100, √n)`, fast-scan PQ uses `dim / 2` 4-bit subspaces, and HNSW uses `M = 16`, `ef_construction = 200`. All are cosine.
- **Latency:** "µs" is one query at a time on one thread; "QPS" is `batch_query` on all cores.
- **Memory:** "B/vec" is the saved file per vector. "RAM" subtracts a `RefineIndex`'s full vectors, which `mmap=True` leaves on disk.
- **Filters:** `where="cat < c"` on a random int column, keeping 1%, 10% or 50% of the corpus. Each cell is recall@10 against exact filtered search, then µs on one thread.

**BEIR FiQA** (57,638 passages, bge-small, 384 dimensions, 648 test queries). BM25 (`InvertedIndex`) alone scores 0.238 nDCG@10 at 263 µs.

| Index | Setting | nDCG@10 | R@10 vs exact | µs | QPS | B/vec | RAM | Build s | Filter 1% | 10% | 50% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat | exact | 0.385 | 1.000 | 2,704 | 1.7k | 1,546 | 1,546 | 0.1 | 1.000 / 26 | 1.000 / 322 | 1.000 / 3,381 |
| HNSW | ef 128 | 0.380 | 0.990 | 261 | 20.0k | 1,683 | 1,683 | 4.1 | 1.000 / 25 | 1.000 / 319 | 0.992 / 336 |
| HNSW-SQ8 | ef 128 | 0.381 | 0.982 | 183 | 32.1k | 531 | 531 | 3.1 | 0.994 / 38 | 0.992 / 413 | 0.984 / 239 |
| HNSW-SQ8 + R2 | ef 128 | 0.380 | 0.989 | 178 | 32.7k | 2,068 | 532 | 2.9 | 1.000 / 38 | 1.000 / 385 | 0.991 / 230 |
| IVF | nprobe 64 | 0.383 | 0.993 | 697 | 4.0k | 1,557 | 1,557 | 3.5 | 1.000 / 36 | 0.996 / 230 | 0.993 / 855 |
| IVF-SQ8 | nprobe 64 | 0.383 | 0.986 | 762 | 6.4k | 405 | 405 | 3.5 | 0.994 / 50 | 0.988 / 250 | 0.985 / 550 |
| IVF-SQ4 + R4 | nprobe 64 | 0.383 | 0.993 | 879 | 5.2k | 1,751 | 215 | 3.5 | 1.000 / 25 | 0.996 / 249 | 0.993 / 552 |
| IVF-PQfs | nprobe 128 | 0.381 | 0.800 | 218 | 19.3k | 123 | 123 | 4.7 | 0.831 / 302 | 0.801 / 356 | 0.796 / 222 |
| IVF-PQfs + R4 | nprobe 64 | 0.383 | 0.991 | 121 | 33.3k | 1,661 | 125 | 4.9 | 1.000 / 25 | 0.994 / 199 | 0.991 / 128 |

**arxiv-nomic-768-normalized** (VIBE, 1,344,643 abstracts, 768 dimensions, 1,000 queries, recall against the file's exact neighbors).

| Index | Setting | R@10 | µs | QPS | B/vec | RAM | Build s | Filter 1% | 10% | 50% |
|---|---|---|---|---|---|---|---|---|---|---|
| Flat | exact | 1.000 | 132,396 | 30 | 3,082 | 3,082 | 5 | 1.000 / 4,261 | 1.000 / 40,747 | 1.000 / 173,866 |
| HNSW | ef 32 | 0.954 | 271 | 13.1k | 3,219 | 3,219 | 437 | 1.000 / 3,798 | 0.933 / 612 | 0.952 / 354 |
| HNSW-SQ8 | ef 48 | 0.967 | 315 | 17.2k | 915 | 915 | 269 | 0.995 / 2,326 | 0.958 / 769 | 0.967 / 399 |
| HNSW-SQ8 + R2 | ef 32 | 0.951 | 240 | 21.6k | 3,988 | 916 | 272 | 1.000 / 2,282 | 0.975 / 974 | 0.951 / 312 |
| IVF | nprobe 16 | 0.955 | 2,238 | 612 | 3,089 | 3,089 | 645 | 0.959 / 426 | 0.949 / 1,338 | 0.946 / 3,384 |
| IVF-SQ8 | nprobe 16 | 0.951 | 2,138 | 2.3k | 785 | 785 | 644 | 0.955 / 356 | 0.945 / 1,078 | 0.942 / 2,150 |
| IVF-SQ4 + R4 | nprobe 16 | 0.955 | 2,266 | 2.0k | 3,474 | 402 | 643 | 0.959 / 349 | 0.949 / 953 | 0.946 / 1,769 |
| IVF-PQfs | nprobe 1,160 (all) | 0.851 | 14,887 | 142 | 211 | 211 | 721 | 0.834 / 14,666 | 0.838 / 14,986 | 0.845 / 14,938 |
| IVF-PQfs + R4 | nprobe 16 | 0.955 | 279 | 8.0k | 3,284 | 212 | 724 | 0.959 / 802 | 0.948 / 516 | 0.946 / 325 |

**BEIR SciFact** (5,183 documents, 300 queries). Exact search scores 0.720 nDCG@10 at 130 µs, and BM25 0.664 at 25 µs. Every index reaches its operating point at `nprobe = 32` or `ef_search = 24-32` in 23-112 µs, except IVF-PQfs without re-ranking (0.710 at every `nprobe`).

**Hybrid** (`HybridIndex` with the index at its operating point and BM25). Weights tuned with `tune_weights` on the even-numbered queries, nDCG@10 on the odd ones:
- **FiQA:** linear (1, 1) gives 0.370-0.373, below dense alone. Tuned weights (1, 0.5) give 0.386-0.391 against 0.365-0.368 for (1, 1) on the same queries, the same for every index.
- **SciFact:** (1, 1) gives 0.735-0.739, above dense alone, and tuning keeps (1, 1).
- **Latency:** hybrid adds the BM25 query and fusion: 476 µs with IVF-PQfs + R4 on FiQA, 3,052 µs with Flat.

**What the tables show:**
- **Labels vs exact neighbors.** Fast-scan PQ without re-ranking finds only 80% of exact search's top 10 on FiQA, yet loses just 0.004 nDCG@10, because the labeled passages are usually near the top either way. Recall against exact search overstates the quality cost for RAG. Under filters, though, its recall drops to about 0.8, and at 1.34M it cannot reach 0.95 even probing every list, so PQ needs `RefineIndex`.
- **IVF + fast-scan PQ + R4 with `mmap=True` is the best all-round choice.** It is the fastest single-thread query on FiQA and the fastest at a 50% filter. It keeps 125-212 B per vector in RAM, 12-15x less than floats. At 1.34M, HNSW-SQ8 + R2 is slightly faster on one thread (240 against 279 µs) and 2.7x faster batched, for 4.3x the RAM.
- **IVF builds slowly at scale.** At 1.34M × 768, an IVF index took about 645 s to build, against 270 s for an SQ8 HNSW graph. The benchmark trains k-means on all 1.34M vectors, so training on a sample would likely cut that.
- **HNSW under selective filters.** At 1% of 1.34M (13k vectors allowed), `count² <= ef * M * slots` picks direct scoring: exact, but 2.3-3.8 ms at 768 dimensions, while IVF answers in 0.35-0.8 ms at 0.96 recall. The threshold was tuned on SIFT (128 dimensions), where scoring a vector costs a sixth as much. At 10%, HNSW at its operating `ef` loses recall (0.933 float, 0.958 SQ8).

---

## Python Bindings (`bindings/python_bindings.cpp`)

Inputs are float32 C-contiguous NumPy arrays, passed zero-copy as `nb::ndarray` (`FloatMatrix` 2D, `FloatVector` 1D, `ByteVector` uint8 1D). Wrappers validate shapes and raise `ValueError` so mismatched input never reaches C++ in Release builds, where asserts are off.

```python
import numpy as np, qann

x = np.random.rand(10_000, 128).astype(np.float32)

ivf = qann.IVFIndex(128, nlist=100, nprobe=10)
ivf.enable_pq(16)                      # optional; before train/add
ivf.train(x)
refine = qann.RefineIndex(ivf, k_factor=10)   # optional; wrap before adding
refine.add(x)                          # adds to ivf too
ivf.nprobe = 32                        # tune after training
ivf.pq_distance = qann.PQDistance.ADC    # default ADC
ivf.precomputed_tables = False         # default True; frees the precomputed ADC tables
ids, dists = refine.query(x[0], 10)      # (10,) arrays
ids, dists = refine.batch_query(x[:5], 10)  # (5, 10) arrays

pq = qann.PQCodebook(128, 16)
pq.train(x)
code = pq.encode(x[0])                 # (16,) uint8
table = pq.compute_adc_table(x[1])     # (16 * 256,) float32
pq.distance_adc(table, code)
```

`RefineIndex` holds its base by reference; `keep_alive` keeps the Python base object alive as long as the wrapper exists. A `RefineIndex` returned by `load` owns its base instead (`owned_base_`).

Also exposed: `FlatIndex`, `IndexType`, `IndexOptions`, `make_index`, `set_num_threads(n)` / `num_threads()`, and row-wise `l2_distance(a, b)` / `cosine_distance(a, b)`.

Ids: `add(data, ids=None)` is bound once on `DenseIndex`, `remove(ids)` and `compact()` once on `IndexBase`; all three take the write lock and are refused (`ValueError`) on an index a `RefineIndex` wraps. `ids` accepts any sequence of integers: `as_ids` runs `numpy.asarray`, rejects non-integer and non-1D input with `TypeError`, then converts to contiguous `int64`; the stubs show it as `Iterable[int]` (`nb::typed<nb::iterable, int>`). Constructors take `custom_ids` as a keyword-only argument.

Save/load: `save(path)` is bound once on `IndexBase` and inherited by every index class; `qann.load(path)` binds the path overload of `load_index` and returns the concrete type. Paths go through nanobind's `std::filesystem::path` caster, so `str` and `pathlib.Path` both work. `RefineIndex.base` is a read-only property returned with `rv_policy::reference_internal`, which keeps the RefineIndex alive while Python holds its base (needed for a loaded RefineIndex, which owns its base).

**GIL and locking.** Every `DenseIndex` carries a `std::shared_mutex` (`DenseIndex::mutex()`), unused by the C++ library itself. The bindings run index work through `read_locked` (shared: `query`, `batch_query`, `size`, `save`, getters) or `write_locked` (exclusive: `add`, `remove`, `compact`, `train`, `enable_pq`, setters, and `RefineIndex.__init__`, which checks its base is empty). Both release the GIL *before* taking the lock, so a thread waiting for a lock never holds the GIL the lock holder needs to finish; the work inside must not touch Python objects, so NumPy results are built after the lock and GIL are released and reacquired. `lock_chain` locks an index and then every index it wraps, depth first and always outermost first: a `RefineIndex`'s base, a `HybridIndex`'s dense part (and its base, if it's a `RefineIndex`) then its sparse part, a `MultiVectorIndex`'s token index. Wrapped parts are also reachable from Python (e.g. `ivf.add()` while queries run through a `RefineIndex` over `ivf`, or `hybrid.dense.ef_search = 64`). Changing a wrapped part directly (`add`, `remove`, `compact`, metadata changes) raises `ValueError` through `refuse_if_wrapped`; tuning it is allowed. `load` only releases the GIL (`call_guard`), since the index it creates isn't shared yet. `PQCodebook` methods keep the GIL.

**Type stubs.** `nanobind_add_stub` (CMake target `qann_stub`) imports the built module and writes `build/qann.pyi`, so stubs always match the bindings. Wheels install it as `qann-stubs/__init__.pyi`: type checkers read installed stubs only from packages (PEP 561), and `qann` itself is a single extension module. The shared `add`/`query`/`batch_query`/`size`/`dim` methods are bound once on `DenseIndex`, so the `DenseIndex` returned by `load` and `make_index` type-checks with them.

Results are NumPy arrays that take ownership of the C++ buffer (no copy): IDs are `int64`, distances `float32`, codes `uint8`. `query` returns 1D arrays with one entry per result. `batch_query` returns `(num_queries, k)` arrays; a row with fewer than `k` results is padded with ID `-1` and distance `inf`.

---

## Build, Test, Benchmark

```bash
pip install .               # builds the Python module into a wheel (no C++ tests)
./build.sh                  # Release build in ./build/, then ctest
./build.sh build Debug      # Debug build (asserts on)
./build/test_vecengine "[pq]"   # run one tag: [l2] [cosine] [index] [ivf] [pq] [adc] [sdc] [refine] [serialize] [file] [precomputed] ...
./build/bench_vecengine
```

- Dependencies come from FetchContent: Catch2 v3.5.3, Google Benchmark v1.8.3, nanobind v3.1.0.
- Windows: built with clang-cl (Ninja inside the MSVC environment), not MSVC's `cl`, since the kernels use GCC-style builtins (`__builtin_prefetch`) and per-function `target("avx512f")` attributes; CMake gives the MSVC-style driver `/EHsc` instead of `-O3` / `-Wall`. AVX-512 is detected with `__cpuidex` and `_xgetbv` (`__builtin_cpu_supports` needs compiler-rt). Mapped files use `CreateFileMappingW` / `MapViewOfFile`; a mapped file can't be deleted there, so compaction's temporary file is deleted when its map goes, not right after mapping, and saving over a file that an open index still maps is untested there (the tests save over a mapped file only after compaction moved the map to a temporary file). The journal writes through the C runtime (`_wopen` in binary mode, `_write`, `_commit` for fsync) and skips directory syncs. BLAS is OpenBLAS's official prebuilt x64 DLL (`.github/scripts/openblas-windows.sh` unpacks it to `C:/openblas`; configure with `-DBLA_VENDOR=OpenBLAS -DCMAKE_PREFIX_PATH=C:/openblas`). Python only looks for an extension's DLLs next to it, so configure copies the DLL into the build directory (tests and the stub step load it from there), and the wheels bundle it with delvewheel. Its threads are Win32 threads, and `openblas_get_num_threads()` keeps multi-vector batches off sgemm in workers as on Linux.
- BLAS for k-means (`VECENGINE_USE_BLAS`): on Apple, `vecengine_core` links `-framework Accelerate` (PUBLIC, so tests and the Python module link it too). Elsewhere `find_package(BLAS)` plus a `cblas.h` search (also under `include/openblas`); on Debian/Ubuntu `apt install libopenblas-dev`. Configure prints which one it used, or that it fell back to the per-point scan. OpenBLAS runs its own threads inside `sgemm`; if PQ training (which calls it from every `parallel_for` worker) oversubscribes, set `OPENBLAS_NUM_THREADS=1`.
- Packaging: `pyproject.toml` uses scikit-build-core, builds only `vecengine_py` and `qann_stub` with `VECENGINE_BUILD_TESTS=OFF` (skips fetching Catch2 and Google Benchmark), and installs the module at the wheel root and the stubs as `qann-stubs/`. Runtime dependency: NumPy.
- `-mavx2 -mfma` are only added on x86 so arm64 builds never see unsupported flags.
- Google Benchmark's own tests are disabled via cache variables to avoid its stale GoogleTest download.
- Link-time optimization was tried and left off: no query speedup, and k-means training got ~35% slower.
- `CMAKE_EXPORT_COMPILE_COMMANDS=ON` writes `build/compile_commands.json` for clangd.
- Targets: `vecengine_core` (static lib), `test_vecengine`, `bench_vecengine`, `vecengine_py` (Python module), `qann_stub` (`qann.pyi`).
- CI (`.github/workflows/ci.yml`, on pushes to `main` and on PRs): builds and runs `ctest` and the Python tests on `ubuntu-24.04` (with OpenBLAS), `macos-15` and `windows-2022` (clang-cl, prebuilt OpenBLAS), then runs the siftsmall recall gate on macOS only, since the baseline was recorded with Accelerate. siftsmall is cached between runs.

---

## Not Yet Implemented

Future work and ideas are tracked as GitHub issues, not here: see the [open `idea` issues](https://github.com/maxtmiller/qann/issues?q=is%3Aissue+is%3Aopen+label%3Aidea). Each one records what was measured or decided so far.

## References

Methods qann implements, and the benchmarks it is measured with. Numbers match the citations above.

1. H. Jégou, M. Douze, C. Schmid. **Product Quantization for Nearest Neighbor Search.** IEEE TPAMI 33(1):117-128, 2011. [doi:10.1109/TPAMI.2010.57](https://doi.org/10.1109/TPAMI.2010.57). Product quantization with ADC and SDC (`PQCodebook`) and the inverted file over residuals (`IVFIndex` with PQ).
2. H. Jégou, R. Tavenard, M. Douze, L. Amsaleg. **Searching in one billion vectors: re-rank with source coding.** ICASSP 2011, 861-864. [doi:10.1109/ICASSP.2011.5946540](https://doi.org/10.1109/ICASSP.2011.5946540). Re-ranking a shortlist with exact distances (`RefineIndex`).
3. F. André, A.-M. Kermarrec, N. Le Scouarnec. **Cache locality is not enough: High-Performance Nearest Neighbor Search with Product Quantization Fast Scan.** PVLDB 9(4):288-299, 2015. [doi:10.14778/2856318.2856324](https://doi.org/10.14778/2856318.2856324). 4-bit PQ codes scored with SIMD shuffle lookups (`fast_scan`).
4. M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, H. Jégou. **The Faiss library.** arXiv:2401.08281, 2024. [arxiv.org/abs/2401.08281](https://arxiv.org/abs/2401.08281). Implementation details qann follows: precomputed IVF-PQ tables, the fast-scan block layout, empty-cluster splitting in k-means.
5. T. Ge, K. He, Q. Ke, J. Sun. **Optimized Product Quantization.** IEEE TPAMI 36(4):744-755, 2014. [doi:10.1109/TPAMI.2013.240](https://doi.org/10.1109/TPAMI.2013.240). Eigenvalue allocation for the PCA-balanced rotation (`rotation.cpp`).
6. Y. A. Malkov, D. A. Yashunin. **Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.** IEEE TPAMI 42(4):824-836, 2020. [doi:10.1109/TPAMI.2018.2889473](https://doi.org/10.1109/TPAMI.2018.2889473). The HNSW graph and its neighbor-selection heuristic (`HNSWIndex`).
7. Y. Bachrach, Y. Finkelstein, R. Gilad-Bachrach, L. Katzir, N. Koenigstein, N. Nice, U. Paquet. **Speeding up the Xbox recommender system using a euclidean transformation for inner-product spaces.** RecSys 2014, 257-264. [doi:10.1145/2645710.2645741](https://doi.org/10.1145/2645710.2645741). The extra coordinate that lets HNSW link by L2 for `Metric::InnerProduct`.
8. M. Aumüller, E. Bernhardsson, A. Faithfull. **ANN-Benchmarks: A benchmarking tool for approximate nearest neighbor algorithms.** Information Systems 87:101374, 2020. [doi:10.1016/j.is.2019.02.006](https://doi.org/10.1016/j.is.2019.02.006). External benchmark suite (`benchmarks/external`, branch `external-benchmarks`).
9. E. Jääsaari, V. Hyvönen, M. Ceccarello, T. Roos, M. Aumüller. **VIBE: Vector Index Benchmark for Embeddings.** arXiv:2505.17810, 2025. [arxiv.org/abs/2505.17810](https://arxiv.org/abs/2505.17810). External benchmark suite with embedding and inner product datasets (`benchmarks/external`).
10. G. V. Cormack, C. L. A. Clarke, S. Büttcher. **Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.** SIGIR 2009, 758-759. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114). `FusionMethod::RRF`.
11. S. Bruch, S. Gai, A. Ingber. **An Analysis of Fusion Functions for Hybrid Retrieval.** ACM Transactions on Information Systems 42(1), 2023. [doi:10.1145/3596512](https://doi.org/10.1145/3596512). Convex combination vs RRF: `FusionMethod::Linear`.
12. O. Khattab, M. Zaharia. **ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.** SIGIR 2020, 39-48. [doi:10.1145/3397271.3401075](https://doi.org/10.1145/3397271.3401075). MaxSim scoring (`MultiVectorIndex`).
13. K. Santhanam, O. Khattab, C. Potts, M. Zaharia. **PLAID: An Efficient Engine for Late Interaction Retrieval.** CIKM 2022, 1747-1756. [doi:10.1145/3511808.3557325](https://doi.org/10.1145/3511808.3557325). Candidate generation from token retrieval, then exact MaxSim on a shortlist.
14. J. Lee, Z. Dai, S. M. K. Duddu, T. Lei, I. Naim, M.-W. Chang, V. Y. Zhao. **Rethinking the Role of Token Retrieval in Multi-Vector Retrieval.** NeurIPS 2023. [arxiv.org/abs/2304.01982](https://arxiv.org/abs/2304.01982). Missing similarity imputation for documents a query token didn't retrieve (`MultiVectorIndex` step 2).
