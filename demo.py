import numpy as np
from src.baselines import LinearScanIndex, HammingLSHIndex, BinaryHNSWIndex

hashes = np.random.default_rng(0).integers(0, 2**63, size=5000, dtype=np.uint64)

for idx in (LinearScanIndex(), HammingLSHIndex(),
            BinaryHNSWIndex(ef_construction=50, ef_search=50)):
    idx.build(hashes)
    r = idx.query(hashes[5], tau_1=10)
    print(idx.name, r.candidate_ids[:5], f"{r.latency_ms:.2f} ms")
