# Team Implementation & Collaboration Guide

**Project:** Large-Scale Reverse Image Search & Near-Duplicate Detection via Multi-Index Hashing  
**Scope:** Strictly **Layer 1 — Coarse Candidate Filtering (Hamming Space)** (Paper Figure 1 & Sections 4–6)

---

## 1. How 4 Members Work in Parallel Without Merge Conflicts

The repository is architected around **frozen shared contracts** so all four team members can code, test, and iterate independently from Day 1 without blocking one another:

- `src/core/types.py` — Shared immutable dataclasses and strict type aliases (`Hash64`, `HashArray`, `ImageRecord`, `ImagePair`, `AttackSpec`, `MIHTableCSR`, `QueryResult`, `BenchmarkMetrics`, `ThresholdSweepPoint`).
- `src/core/interfaces.py` — Abstract base classes (`BaseHasher` and `BaseHammingIndex`).
- `configs/default.yaml` — Canonical hyperparameters (`q=64`, `m=4`, `s=16`, `tau_1=10`), artifact paths, and benchmark parameters.

### Golden Rules
1. **Do not modify `src/core/` or `configs/default.yaml` unilaterally.** Treat them as breaking contract changes; propose updates in team chat before opening a PR.
2. **Stay strictly inside your assigned folders.** Each member owns disjoint directories, eliminating merge conflicts.
3. **Never wait on teammates to test your code.** Test against synthetic `np.uint64` arrays, small local image folders, or the dummy reference fixtures in `tests/test_contracts.py`.
4. **Keep scope strictly Layer 1.** All components operate on 64-bit binary codes (`np.uint64`) in Hamming space.

---

## 2. Git Branching & Pull Request Workflow

Every member creates a dedicated feature branch from `main`:

| Member | Branch Name | Owned Files & Directories |
| :--- | :--- | :--- |
| **Member 1** | `feat/member1-data-benchmarks` | `src/data/` (`imagenet_loader.py`, `negative_sampler.py`, `synthetic_attacks.py`) |
| **Member 2** | `feat/member2-hashing` | `src/hashing/` (`dct_iscc_hasher.py`, `optional_representations.py`) |
| **Member 3** | `feat/member3-mih-pipelines` | `src/indexing/`, `src/pipelines/`, `scripts/build_index.py`, `scripts/run_query.py` |
| **Member 4** | `feat/member4-baselines-eval` | `src/baselines/`, `src/evaluation/`, `scripts/run_benchmarks.py` |

### Pull Request Acceptance Checklist
- [ ] All assigned `raise NotImplementedError("Assigned to Member X")` stubs are replaced with tested implementations.
- [ ] Strict type contracts preserved (`np.uint64` scalars, `(N,)` `np.uint64` arrays, `Path` objects, `QueryResult`, etc.).
- [ ] Module-specific unit tests added under `tests/` and passing via `pytest`.
- [ ] Existing contract tests in `tests/test_contracts.py` updated/passing (no interface signature drift).

---

## 3. Architecture & Dataflow Boundaries

```text
[Member 1: src/data/]             [Member 2: src/hashing/]          [Member 3: src/indexing/ & pipelines/]
ImageNet Corpus D (N > 10^6) ---> BaseHasher (DCT / ISCC)      ---> MIHIndex (m=4, s=16 CSR Tables)
  • ImageRecord (0..N-1)            • extract_hash() -> uint64        • OfflineIndexer -> artifacts/
  • 100k Negative ImagePairs        • extract_batch() -> (N,) u64     • OnlineSearcher <- artifacts/
  • 5k Synthetic Attack Pairs       • Optional: DWT-SVD / Radon+ITQ   • Exact r' = floor(tau_1/m) + XOR/popcount
                                                                               │
                                                                               ▼
                                                                    [Member 4: src/baselines/ & evaluation/]
                                                                      • LinearScanIndex, HammingLSHIndex, BinaryHNSWIndex
                                                                      • Metrics: CRF, Precision, Recall, FPR, FNR, Latency, RAM
                                                                      • ThresholdTuner (tau_1 sweep) & BenchmarkRunner
```

---

## 4. Individual Member Roadmaps

### Member 1 — Dataset & Synthetic Benchmarks (`src/data/`)

**Goal:** Ingest the ImageNet corpus ($N > 10^6$), resolve WordNet subtree taxonomy, and construct the two empirical benchmarks from Section 5.

**Implementation Order:**
1. `src/data/imagenet_loader.py` (`ImageNetLoader`)
   - `load_wordnet_subtrees()`: Parse WordNet is-a hierarchy and map each synset offset to a disjoint high-level `top_subtree`.
   - `scan_corpus(max_images)`: Deterministically discover corpus images, assigning dense `image_id` in `[0, N - 1]`.
   - `iter_batches()`, `save_metadata()`, `load_metadata()`: Stream batches and round-trip `image_records.jsonl`.
2. `src/data/negative_sampler.py` (`NegativeSampler`)
   - `sample_distinct_subtree_pairs(records, num_pairs=100_000)`: Sample 100,000 unique unordered pairs where `u.top_subtree != v.top_subtree` (FPR target `< 0.001%`).
   - `save_pairs()` / `load_pairs()`: Persist reproducible negative pair manifests.
3. `src/data/synthetic_attacks.py` (`SyntheticAttackGenerator`)
   - `apply_crop()` (10%, 25%, 50%), `apply_jpeg_compression()` (Q=30), `apply_aspect_stretch()` (0.85x, 1.15x), and `apply_attack()`.
   - `generate_benchmark(records, num_pairs=5_000)`: Generate 5,000 stratified modified duplicate pairs saved to `artifacts/benchmarks/` (FNR target `< 2%`).

**Independent Testing (No Teammates Needed):**
- Create a temporary folder with 20 sample `.jpg` images across 2 synthetic synsets/subtrees.
- Verify dense sequential IDs (`records[i].image_id == i`), metadata JSONL round-trip equality, zero same-subtree negative pairs, and valid non-empty distorted images on disk.

---

### Member 2 — 64-Bit ISCC Perceptual Hashing & Representations (`src/hashing/`)

**Goal:** Implement the mandatory **ISCC Image-Code (ISO 24138)** 64-bit perceptual hash extractor (`np.uint64`) implementing `BaseHasher`, plus optional ablation representations.

**Implementation Order:**
1. `src/hashing/dct_iscc_hasher.py` (`DctIsccHasher` / `IsccImageHasher`) — *Primary Priority*
   - `normalize_image()`: Follow ISO 24138 normalization (EXIF orientation transpose, alpha compositing onto white, uniform border trimming, grayscale conversion, 32×32 resize → flat 1,024 `uint8` pixels).
   - `compute_iscc_digest()`: Compute the 64-bit (8-byte) ISCC `soft_hash_image_v0` DCT digest via `iscc-core` and pack losslessly into big-endian `np.uint64`.
   - `encode_iscc_code()`: Optional helper encoding `np.uint64` into canonical `ISCC:...` string for reporting/debugging.
   - `extract_hash()` & `extract_batch(image_paths, num_workers)`: Single-image `Path -> np.uint64` and multiprocessing worker pool preserving exact input order and returning `(N,)` `np.uint64`.
2. `src/hashing/optional_representations.py` — *Optional Representation Ablation*
   - `PcaItqBinarizer`: Fit mean-centered top-64 PCA projection + alternating orthogonal Procrustes ITQ rotation matrix $R$, binarizing to `np.uint64` with `save()`/`load()`.
   - `DwtSvdHasher` and `RadonItqHasher`: Compute continuous descriptors and binarize via `PcaItqBinarizer`.

**Independent Testing (No Teammates Needed):**
- Run on 10 local images plus Pillow JPEG Q=30 and cropped copies.
- Assert bit-for-bit match against `iscc_core.soft_hash_image_v0`, strict `np.uint64` return types, `(N,)` batch shapes, deterministic repeated calls, small Hamming distance (`<= 10`) for modified duplicates, and ~32-bit Hamming distance for unrelated images.

---

### Member 3 — Core MIH Index & Offline/Online Pipelines (`src/indexing/`, `src/pipelines/`, `scripts/`)

**Goal:** Build the exact sub-linear Multi-Index Hashing engine ($m=4, s=16$) with flat CSR NumPy tables and wire the Offline and Online phases via `artifacts/`.

**Implementation Order:**
1. `src/indexing/mih_index.py` (`MIHIndex`) — *Primary Priority*
   - `extract_substrings()`: Vectorized bit-shift and `& 0xFFFF` mask splitting `(N,)` `uint64` into `(4, N)` `uint16`.
   - `build()`: Construct 4 flat CSR tables (`MIHTableCSR`), each with `offsets` of shape `(65537,)` (`int64`) and flat `image_ids` of shape `(N,)` (`uint32`) — zero Python list-of-lists overhead.
   - `compute_subradius(tau_1)` & `generate_ball_keys(key, r_prime)`: Compute $r' = \lfloor \tau_1 / 4 \rfloor$ and enumerate all 16-bit bucket keys within Hamming distance $\le r'$.
   - `verify_candidates()` & `query()`: Probe all 4 CSR tables, deduplicate candidate indices, verify exact 64-bit `XOR + popcount <= tau_1`, and record telemetry (`num_buckets_probed`, `num_candidates_verified`, `latency_ms`).
   - `save()` / `load()` & `memory_usage_bytes()`: Serialize `hashes_uint64.npy`, `mih_tables_csr.npz`, and `index_manifest.json`.
2. `src/pipelines/offline_indexer.py` & `scripts/build_index.py`
   - Stream `ImageNetLoader -> BaseHasher -> MIHIndex.build() -> save()` into `artifacts/`.
3. `src/pipelines/online_searcher.py` & `scripts/run_query.py`
   - `OnlineSearcher.from_artifacts()`: Load serialized artifacts into RAM once at startup.
   - `search_image()`, `search_batch()`, `resolve_candidates()`: Serve pure in-RAM queries with zero per-query disk I/O.

**Independent Testing (No Teammates Needed):**
- Generate `N = 100,000` random `np.uint64` hashes plus injected near-duplicates (flipping 1–10 random bits).
- Verify **100% exact set equality** against a 10-line NumPy brute-force XOR+popcount oracle across `tau_1 in [0, 4, 8, 10, 12]`.
- Verify `save()` / `load()` round-trip reproduces identical `QueryResult` outputs and `memory_usage_bytes()` matches array sizes.

---

### Member 4 — Baselines & Evaluation Suite (`src/baselines/`, `src/evaluation/`, `scripts/`)

**Goal:** Implement the three `BaseHammingIndex` baselines, calibrate $\tau_1$, and produce the Section 6 empirical comparison metrics.

**Implementation Order:**
1. `src/baselines/linear_scan.py` (`LinearScanIndex`) — *First Priority (also serves as exact ground-truth oracle for Member 3)*
   - Chunked vectorized 64-bit XOR + popcount scan with `save()`/`load()`.
2. `src/baselines/hamming_lsh.py` (`HammingLSHIndex`) & `src/baselines/binary_hnsw.py` (`BinaryHNSWIndex`)
   - Implement both approximate baselines adhering strictly to `BaseHammingIndex`.
3. `src/evaluation/metrics.py`
   - Implement `compute_candidate_reduction_factor` ($N / |C_1|$), `compute_precision_recall`, `compute_fpr`, `compute_fnr` (overall + per-attack breakdown), `compute_latency_stats_ms`, and `measure_process_ram_mb` (`psutil`).
4. `src/evaluation/threshold_tuner.py` (`ThresholdTuner`), `src/evaluation/benchmark_runner.py` (`BenchmarkRunner`), & `scripts/run_benchmarks.py`
   - Implement `tau_1` sweep (`[4, 6, 8, 10, 12, 14, 16]`), `verify_exactness_against_linear_scan`, multi-index comparison on identical query hashes, and JSON/CSV report export.

**Independent Testing (No Teammates Needed):**
- Test all three baselines on synthetic `np.uint64` datasets (e.g., `N = 50,000`).
- Unit-test every function in `metrics.py` with hand-computed edge cases (0 candidates, 100% recall, stratified attacks).
- Test `ThresholdTuner` and `BenchmarkRunner` end-to-end using `_DummyHammingIndex` and `_DummyHasher` from `tests/test_contracts.py`.

---

## 5. Integration Milestones

| Phase | Target Window | Milestone Goal & Exit Criteria |
| :--- | :--- | :--- |
| **Phase 1: Parallel Modules** | Week 1 | All 4 members complete their module code + independent unit tests on dummy data and merge cleanly into `main`. |
| **Phase 2: 10k-Image Smoke Run** | Early Week 2 | Run `build_index.py --max-images 10000`, `run_query.py`, and `run_benchmarks.py`. Confirm `verify_exactness_against_linear_scan(...) == True` (100% MIH exact recall). |
| **Phase 3: Full-Scale Paper Runs** | Late Week 2 | Index full ImageNet ($N > 10^6$), run 100k True Negative & 5k Synthetic Infringement benchmarks, calibrate $\tau_1$ (`FPR < 0.001%`, `FNR < 2%`, `CRF > 10,000`), and export final tables for Section 6. |

---

## 6. Quick Command Reference

```bash
# 1. Setup virtual environment and install dependencies
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify all data contracts and interface signatures
pytest

# 3. Offline Indexing Phase (writes artifacts/ once)
python scripts/build_index.py --config configs/default.yaml

# 4. Online Query Phase (loads artifacts/ into RAM once)
python scripts/run_query.py --config configs/default.yaml --query-image path/to/query.jpg --tau-1 10

# 5. Empirical Evaluation & Threshold Calibration
python scripts/run_benchmarks.py --config configs/default.yaml --tune-tau
```
