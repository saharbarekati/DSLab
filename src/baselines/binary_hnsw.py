"""Member 4: Approximate Binary HNSW (Hierarchical Navigable Small World) baseline.

Graph-based approximate nearest-neighbor baseline operating directly on 64-bit
binary hashes under Hamming distance, filtered by threshold tau_1.

Implementation notes:
    - Pure NumPy/Python HNSW (Malkov & Yashunin) with exact 64-bit Hamming edges.
    - Layer 0 adjacency lives in a fixed-width `int32` matrix (`2 * M` slots per node);
      upper layers are sparse (only nodes with a drawn level >= l appear).
    - Neighbor selection uses the "simple" closest-M rule (Algorithm 3 of the HNSW paper).
    - Radius queries descend greedily, run a layer-0 beam search of width `ef_search`,
      and report every evaluated node with `d_H <= tau_1`.
"""

from __future__ import annotations

import heapq
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.baselines._hamming import (
    popcount64,
    read_manifest,
    validate_build_inputs,
    validate_query_batch,
    validate_tau_1,
    write_manifest,
)
from src.core.interfaces import BaseHammingIndex
from src.core.types import Hash64, HashArray, QueryResult


class BinaryHNSWIndex(BaseHammingIndex):
    """Binary-code HNSW graph baseline implementing `BaseHammingIndex`."""

    def __init__(
        self,
        m_neighbors: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        seed: int = 42,
    ) -> None:
        """Configure Binary HNSW graph construction and search parameters.

        Args:
            m_neighbors: Maximum bi-directional links per node per layer (M).
            ef_construction: Dynamic candidate list size during graph construction.
            ef_search: Dynamic candidate list size during online graph traversal.
            seed: Random seed for layer assignment.
        """
        if m_neighbors < 2:
            raise ValueError("m_neighbors must be >= 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")
        self.m_neighbors = m_neighbors
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self._hashes: HashArray | None = None
        self._image_ids: NDArray[np.int64] | None = None
        self._levels: NDArray[np.int32] | None = None
        self._links0: NDArray[np.int32] | None = None  # (N, 2M), -1 padded
        self._deg0: NDArray[np.int32] | None = None  # (N,)
        self._upper: list[dict[int, list[int]]] = []  # index l - 1 holds layer l
        self._entry_point: int = -1
        self._max_level: int = 0

    @property
    def name(self) -> str:
        """Return canonical baseline identifier."""
        return "binary_hnsw"

    @property
    def size(self) -> int:
        """Return number of indexed 64-bit hashes."""
        return 0 if self._hashes is None else int(self._hashes.shape[0])

    # ------------------------------------------------------------------
    # Graph helpers
    # ------------------------------------------------------------------

    def _max_links(self, level: int) -> int:
        return 2 * self.m_neighbors if level == 0 else self.m_neighbors

    def _neighbors(self, node: int, level: int) -> list[int]:
        if level == 0:
            assert self._links0 is not None and self._deg0 is not None
            return self._links0[node, : self._deg0[node]].tolist()
        return self._upper[level - 1].get(node, [])

    def _set_neighbors(self, node: int, level: int, nbrs: list[int]) -> None:
        if level == 0:
            assert self._links0 is not None and self._deg0 is not None
            self._links0[node, :] = -1
            self._links0[node, : len(nbrs)] = nbrs
            self._deg0[node] = len(nbrs)
        else:
            self._upper[level - 1][node] = list(nbrs)

    def _dist_scalar(self, a: int, query: int) -> int:
        assert self._hashes is not None
        return (int(self._hashes[a]) ^ query).bit_count()

    def _add_link(self, node: int, new: int, level: int) -> None:
        """Add `new` to `node`'s adjacency, pruning to the closest `max_links` if overfull."""
        assert self._hashes is not None
        existing = self._neighbors(node, level)
        if new in existing:
            return
        cap = self._max_links(level)
        if len(existing) < cap:
            self._set_neighbors(node, level, existing + [new])
            return
        cands = np.asarray(existing + [new], dtype=np.int64)
        node_hash = self._hashes[node]
        dists = popcount64(self._hashes[cands] ^ node_hash)
        keep = np.lexsort((cands, dists))[:cap]
        self._set_neighbors(node, level, cands[keep].tolist())

    def _search_layer(
        self,
        query: np.uint64,
        entry_points: list[tuple[int, int]],
        ef: int,
        level: int,
    ) -> tuple[list[tuple[int, int]], dict[int, int]]:
        """Beam search on one layer.

        Returns:
            `(results, visited)` where `results` is up to `ef` `(dist, node)` tuples sorted
            by ascending distance and `visited` maps every evaluated node to its distance.
        """
        assert self._hashes is not None
        visited: dict[int, int] = {node: d for d, node in entry_points}
        candidates = list(entry_points)
        heapq.heapify(candidates)
        results = [(-d, node) for d, node in entry_points]
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            d_c, c = heapq.heappop(candidates)
            if len(results) >= ef and d_c > -results[0][0]:
                break
            new = [n for n in self._neighbors(c, level) if n not in visited]
            if not new:
                continue
            arr = np.asarray(new, dtype=np.int64)
            dists = popcount64(self._hashes[arr] ^ query).tolist()
            for n, d in zip(new, dists):
                visited[n] = d
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)

        ordered = sorted((-nd, n) for nd, n in results)
        return ordered, visited

    def _insert(self, node: int) -> None:
        assert self._hashes is not None and self._levels is not None
        level_of_node = int(self._levels[node])
        for lvl in range(1, level_of_node + 1):
            self._upper[lvl - 1].setdefault(node, [])

        if self._entry_point < 0:
            self._entry_point = node
            self._max_level = level_of_node
            return

        query = self._hashes[node]
        entry = self._entry_point
        eps = [(self._dist_scalar(entry, int(query)), entry)]
        for lvl in range(self._max_level, level_of_node, -1):
            eps, _ = self._search_layer(query, eps, 1, lvl)
        for lvl in range(min(level_of_node, self._max_level), -1, -1):
            found, _ = self._search_layer(query, eps, self.ef_construction, lvl)
            chosen = [n for _, n in found[: self.m_neighbors]]
            self._set_neighbors(node, lvl, chosen)
            for nb in chosen:
                self._add_link(nb, node, lvl)
            eps = found

        if level_of_node > self._max_level:
            self._max_level = level_of_node
            self._entry_point = node

    # ------------------------------------------------------------------
    # BaseHammingIndex API
    # ------------------------------------------------------------------

    def build(
        self,
        hashes: HashArray,
        image_ids: list[int] | None = None,
    ) -> None:
        """Build multi-layer HNSW proximity graph over N 64-bit Hamming codes.

        Args:
            hashes: 1-D `np.ndarray` of shape `(N,)` and `dtype=np.uint64`.
            image_ids: Optional list of N integer image IDs.

        Invariants:
            - Graph edges use exact 64-bit Hamming distance.
            - `self.size == len(hashes)` after build.
        """
        hashes, ids = validate_build_inputs(hashes, image_ids)
        n = int(hashes.shape[0])
        rng = np.random.default_rng(self.seed)
        level_mult = 1.0 / np.log(self.m_neighbors)
        levels = np.floor(-np.log(1.0 - rng.random(n)) * level_mult).astype(np.int32)

        self._hashes, self._image_ids, self._levels = hashes, ids, levels
        self._links0 = np.full((n, 2 * self.m_neighbors), -1, dtype=np.int32)
        self._deg0 = np.zeros(n, dtype=np.int32)
        top = int(levels.max()) if n else 0
        self._upper = [dict() for _ in range(top)]
        self._entry_point, self._max_level = -1, 0
        for node in range(n):
            self._insert(node)

    def query(self, query_hash: Hash64, tau_1: int) -> QueryResult:
        """Traverse Binary HNSW graph and return visited nodes with `d_H <= tau_1`.

        Args:
            query_hash: 64-bit query perceptual hash (`np.uint64`).
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            `QueryResult` with candidate set `C_1` (approximate recall <= 100%).

        Invariants:
            - Every returned candidate satisfies exact `d_H(h_q, h_i) <= tau_1`.
        """
        if self._hashes is None or self._image_ids is None:
            raise RuntimeError("BinaryHNSWIndex is empty: call build() or load() first")
        tau_1 = validate_tau_1(tau_1)
        q = np.uint64(query_hash)

        start = time.perf_counter()
        if self._entry_point < 0:
            cand_ids: list[int] = []
            cand_dists: list[int] = []
            verified = 0
        else:
            eps = [(self._dist_scalar(self._entry_point, int(q)), self._entry_point)]
            for lvl in range(self._max_level, 0, -1):
                eps, _ = self._search_layer(q, eps, 1, lvl)
            _, visited = self._search_layer(q, eps, self.ef_search, 0)
            hits = [(d, node) for node, d in visited.items() if d <= tau_1]
            hits.sort(key=lambda t: (t[0], int(self._image_ids[t[1]])))
            cand_ids = [int(self._image_ids[node]) for _, node in hits]
            cand_dists = [int(d) for d, _ in hits]
            verified = len(visited)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return QueryResult(
            query_hash=q,
            tau_1=tau_1,
            candidate_ids=cand_ids,
            distances=cand_dists,
            num_buckets_probed=0,
            num_candidates_verified=verified,
            latency_ms=latency_ms,
        )

    def query_batch(
        self,
        query_hashes: HashArray,
        tau_1: int,
    ) -> list[QueryResult]:
        """Run Binary HNSW radius search across Q query hashes.

        Args:
            query_hashes: 1-D `np.ndarray` of shape `(Q,)` and `dtype=np.uint64`.
            tau_1: Inclusive Hamming distance threshold.

        Returns:
            List of Q `QueryResult` objects aligned with `query_hashes`.
        """
        validate_query_batch(query_hashes)
        return [self.query(np.uint64(h), tau_1) for h in query_hashes]

    def save(self, output_dir: Path) -> None:
        """Serialize Binary HNSW adjacency lists and raw `uint64` hashes to `output_dir`.

        Args:
            output_dir: Destination directory for baseline artifacts.
        """
        if (
            self._hashes is None
            or self._image_ids is None
            or self._levels is None
            or self._links0 is None
            or self._deg0 is None
        ):
            raise RuntimeError("BinaryHNSWIndex is empty: nothing to save")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "hashes_uint64.npy", self._hashes)
        np.save(output_dir / "image_ids.npy", self._image_ids)

        graph: dict[str, NDArray] = {
            "levels": self._levels,
            "links0": self._links0,
            "deg0": self._deg0,
        }
        for lvl, layer in enumerate(self._upper, start=1):
            nodes = np.asarray(sorted(layer), dtype=np.int64)
            lengths = np.asarray([len(layer[int(n)]) for n in nodes], dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
            flat = np.asarray(
                [nb for n in nodes for nb in layer[int(n)]],
                dtype=np.int64,
            )
            graph[f"upper_nodes_{lvl}"] = nodes
            graph[f"upper_offsets_{lvl}"] = offsets
            graph[f"upper_flat_{lvl}"] = flat
        np.savez(output_dir / "hnsw_graph.npz", **graph)
        write_manifest(
            output_dir / "binary_hnsw_manifest.json",
            {
                "name": self.name,
                "size": self.size,
                "m_neighbors": self.m_neighbors,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
                "seed": self.seed,
                "entry_point": self._entry_point,
                "max_level": self._max_level,
                "num_upper_levels": len(self._upper),
            },
        )

    @classmethod
    def load(cls, input_dir: Path) -> BinaryHNSWIndex:
        """Load a serialized `BinaryHNSWIndex` from `input_dir`.

        Args:
            input_dir: Directory containing saved Binary HNSW artifacts.

        Returns:
            Loaded `BinaryHNSWIndex` instance.
        """
        input_dir = Path(input_dir)
        manifest = read_manifest(input_dir / "binary_hnsw_manifest.json")
        inst = cls(
            m_neighbors=int(manifest["m_neighbors"]),
            ef_construction=int(manifest["ef_construction"]),
            ef_search=int(manifest["ef_search"]),
            seed=int(manifest["seed"]),
        )
        inst._hashes = np.load(input_dir / "hashes_uint64.npy")
        inst._image_ids = np.load(input_dir / "image_ids.npy")
        with np.load(input_dir / "hnsw_graph.npz") as graph:
            inst._levels = graph["levels"]
            inst._links0 = graph["links0"]
            inst._deg0 = graph["deg0"]
            inst._upper = []
            for lvl in range(1, int(manifest["num_upper_levels"]) + 1):
                nodes = graph[f"upper_nodes_{lvl}"]
                offsets = graph[f"upper_offsets_{lvl}"]
                flat = graph[f"upper_flat_{lvl}"]
                inst._upper.append(
                    {
                        int(node): flat[offsets[i] : offsets[i + 1]].tolist()
                        for i, node in enumerate(nodes)
                    }
                )
        inst._entry_point = int(manifest["entry_point"])
        inst._max_level = int(manifest["max_level"])
        return inst

    def memory_usage_bytes(self) -> int:
        """Return total RAM footprint of HNSW graph layers and stored hashes in bytes.

        Returns:
            Non-negative integer byte count.
        """
        if (
            self._hashes is None
            or self._image_ids is None
            or self._levels is None
            or self._links0 is None
            or self._deg0 is None
        ):
            return 0
        total = (
            self._hashes.nbytes
            + self._image_ids.nbytes
            + self._levels.nbytes
            + self._links0.nbytes
            + self._deg0.nbytes
        )
        # Sparse upper layers: counted as 8 bytes per node key plus 8 bytes per stored link
        # (deterministic estimate; independent of Python list over-allocation).
        for layer in self._upper:
            total += 8 * len(layer) + 8 * sum(len(v) for v in layer.values())
        return int(total)
