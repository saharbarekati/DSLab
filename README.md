# Large-Scale Reverse Image Search & Near-Duplicate Detection via Multi-Index Hashing

> **Scope (Strictly Layer 1 Only):** This repository implements **Layer 1: Coarse Candidate Filtering (Hamming Space)** over ImageNet ($N > 10^6$ images organized via WordNet synsets), matching **Figure 1** and **Sections 4–6** of our research paper.

---

## Architecture Overview (Offline & Online Phases)

The system is strictly decoupled into an **Offline Indexing Phase** and an **Online Query Phase** communicating exclusively through serialized disk artifacts in `artifacts/`:

```text
====================================================================================
                    OFFLINE INDEXING PHASE (scripts/build_index.py)
====================================================================================

  ImageNet Corpus D (N > 10^6 images, WordNet synsets)
         │
         ▼  [Member 1: src/data/imagenet_loader.py]
  Dense ImageRecord Stream (image_id in [0, N-1], synset_id, top_subtree)
         │
         ▼  [Member 2: src/hashing/dct_iscc_hasher.py]
  64-bit ISCC Image-Code Hashes H  (ISO 24138, shape=(N,), dtype=np.uint64)
         │
         ▼  [Member 3: src/indexing/mih_index.py]
  Multi-Index Hashing Partitioning (q = 64 bits -> m = 4 x s = 16-bit chunks)
    ├── Table 0 (bits  0..15): 2^16 = 65,536 direct-address buckets (CSR NumPy)
    ├── Table 1 (bits 16..31): 2^16 = 65,536 direct-address buckets (CSR NumPy)
    ├── Table 2 (bits 32..47): 2^16 = 65,536 direct-address buckets (CSR NumPy)
    └── Table 3 (bits 48..63): 2^16 = 65,536 direct-address buckets (CSR NumPy)
         │
         ▼  [Member 3: src/pipelines/offline_indexer.py -> save()]
  +--------------------------------------------------------------------------+
  |                     SERIALIZED DISK ARTIFACTS (artifacts/)               |
  |  • hashes_uint64.npy    : Raw contiguous (N,) np.uint64 hash array       |
  |  • image_records.jsonl  : Dense image_id -> path / synset / subtree map  |
  |  • mih_tables_csr.npz   : 4 flat CSR NumPy tables (offsets + image_ids)  |
  |  • index_manifest.json  : q=64, m=4, s=16, hash method, corpus size N    |
  +--------------------------------------------------------------------------+
         │
         │  Loaded into RAM ONCE at startup (OnlineSearcher.from_artifacts)
         ▼
====================================================================================
                     ONLINE QUERY PHASE (scripts/run_query.py)
====================================================================================

  Query Image I_q (modified copy)
         │
         ▼  [Member 2: BaseHasher.extract_hash()]
  64-bit Query Hash h_q (np.uint64)
         │
         ▼  [Member 3: MIHIndex.query(h_q, tau_1)]
  1. Split h_q into m = 4 disjoint 16-bit substrings
  2. Probe each CSR table within Pigeonhole radius r' = floor(tau_1 / m)
     (100% exact recall guarantee for d_H(h_q, h_i) <= tau_1)
  3. Deduplicate union of colliding candidate IDs across all 4 tables
  4. Verify full 64-bit Hamming distance d_H(h_q, h_i) <= tau_1 via XOR + popcount
         │
         ▼
  Colliding Candidate Set C_1  (|C_1| << N, pruning >99.99% of corpus D)
```

---

## 4-Person Team Ownership & Repository Layout

For step-by-step per-member implementation roadmaps, Git branching workflow, independent dummy-data testing recipes, and PR checklists, see **[docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md)** (or the printable PDF version **[docs/TEAM_GUIDE.pdf](docs/TEAM_GUIDE.pdf)**).

Shared data contracts live in `src/core/types.py` (`ImageRecord`, `ImagePair`, `AttackSpec`, `MIHTableCSR`, `QueryResult`, `BenchmarkMetrics`) and `src/core/interfaces.py` (`BaseHasher`, `BaseHammingIndex`). Coordinate across all 4 members before changing files in `src/core/`.

| Team Member | Ownership Area | Modules & Files | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Member 1** | Dataset & Synthetic Benchmarks | `src/data/imagenet_loader.py`<br>`src/data/negative_sampler.py`<br>`src/data/synthetic_attacks.py` | ImageNet ingestion ($N > 10^6$), WordNet subtree mapping, 100k distinct-subtree negative pairs (FPR < 0.001%), 5k synthetic infringement pairs (crops 10/25/50%, JPEG Q=30, stretch ±15%; FNR < 2%). |
| **Member 2** | Hashing & Representations | `src/hashing/dct_iscc_hasher.py`<br>`src/hashing/optional_representations.py` | 64-bit **ISCC Image-Code (ISO 24138 / `iscc-core` `soft_hash_image_v0`)** extractor returning `np.uint64` + multiprocessing batch helper; optional DWT-SVD and Radon Transform + PCA/ITQ 64-bit encoders (`BaseHasher`). |
| **Member 3** | Core MIH Index & Offline/Online Pipelines | `src/indexing/mih_index.py`<br>`src/pipelines/offline_indexer.py`<br>`src/pipelines/online_searcher.py`<br>`scripts/build_index.py`<br>`scripts/run_query.py` | Flat CSR NumPy MIH tables ($m=4, s=16, 2^{16}$ buckets), disk serialization, Pigeonhole sub-radius $r' = \lfloor \tau_1 / m \rfloor$ probing, exact 64-bit XOR + popcount verification, Offline/Online CLI pipelines. |
| **Member 4** | Baselines & Evaluation Suite | `src/baselines/linear_scan.py`<br>`src/baselines/hamming_lsh.py`<br>`src/baselines/binary_hnsw.py`<br>`src/evaluation/metrics.py`<br>`src/evaluation/threshold_tuner.py`<br>`src/evaluation/benchmark_runner.py`<br>`scripts/run_benchmarks.py` | `BaseHammingIndex` baselines (Linear Scan, Hamming LSH, Binary HNSW), $\tau_1$ calibration sweep, CRF ($N / |C_1|$), Precision, Recall, FPR, FNR, CPU latency (ms/query), and RAM footprint benchmarks. |

---

## How Offline Artifacts Feed the Online Phase

1. **Run the Offline Indexing Phase once per corpus/hasher configuration:**
   ```bash
   python scripts/build_index.py --config configs/default.yaml
   ```
   `OfflineIndexer.run()` scans ImageNet via `ImageNetLoader`, extracts a contiguous `(N,)` `np.uint64` hash array via `DctIsccHasher`, constructs the 4 flat CSR MIH tables ($65,536$ buckets each), and writes four canonical files into `artifacts/`:
   - `artifacts/hashes_uint64.npy` — Raw 64-bit hashes (`np.uint64`, shape `(N,)`).
   - `artifacts/image_records.jsonl` — Row-aligned `ImageRecord` metadata (`image_id`, `path`, `synset_id`, `top_subtree`).
   - `artifacts/mih_tables_csr.npz` — Flat CSR arrays (`offsets`, `image_ids`) for all $m = 4$ tables.
   - `artifacts/index_manifest.json` — Index metadata (`q=64`, `m=4`, `s=16`, hasher name, corpus size $N$).

2. **Serve Online Queries directly from disk artifacts:**
   ```bash
   python scripts/run_query.py --config configs/default.yaml --query-image path/to/query.jpg --tau-1 10
   ```
   `OnlineSearcher.from_artifacts()` loads `hashes_uint64.npy`, `mih_tables_csr.npz`, and `image_records.jsonl` into RAM **once** at startup. Every subsequent `search_image()` call hashes $I_q \to h_q$ and runs pure in-RAM sub-linear MIH lookup with zero disk I/O.

3. **Run Empirical Benchmarks & Baselines (Section 6):**
   ```bash
   python scripts/run_benchmarks.py --config configs/default.yaml --tune-tau
   ```
   Reuses the serialized `artifacts/hashes_uint64.npy` and metadata to build/evaluate `MIHIndex`, `LinearScanIndex`, `HammingLSHIndex`, and `BinaryHNSWIndex` on identical `np.uint64` query hashes across the 100k True Negative and 5k Synthetic Infringement benchmarks.

---

## Setup & Running Contract Tests

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

`tests/test_contracts.py` validates `configs/default.yaml` invariants, `src/core` dataclasses, `BaseHasher` / `BaseHammingIndex` contracts with dummy `np.uint64` arrays, and exact signatures across all 4 team modules.
