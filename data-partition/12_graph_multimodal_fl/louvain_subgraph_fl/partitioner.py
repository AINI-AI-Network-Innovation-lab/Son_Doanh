"""Group 12 (Graph & Incomplete Multimodal FL): Louvain Community Subgraph Partitioner.

Mechanism (OpenFGL — Li et al., 2025):
    1. Detect structural communities on global graph G = (V, E) via Louvain modularity.
    2. Merge or split communities to form exactly K client subgraphs G_k = (V_k, E_k).
    3. Remove cross-client edges E_cross = {(u, v) in E : client(u) != client(v)}.

Reports structural heterogeneity: cross_edge_ratio = |E_cross| / |E| and mean homophily.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.base import BasePartitioner, PartitionResult


class LouvainSubgraphPartitioner(BasePartitioner):
    """Community-based Subgraph-FL partitioner using NetworkX Louvain modularity."""

    name = "louvain_subgraph_fl"

    def __init__(
        self,
        num_clients: int = 6,
        resolution: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        self.resolution = float(resolution)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        graph: Optional[nx.Graph] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if graph is None:
            raise ValueError("LouvainSubgraphPartitioner requires a networkx Graph `graph`.")
        rng = self._rng()

        raw_comms = list(
            nx.community.louvain_communities(
                graph, resolution=self.resolution, seed=self.seed
            )
        )
        comm_lists: List[List[int]] = [sorted(int(u) for u in c) for c in raw_comms]

        # Adjust number of communities to exactly num_clients
        while len(comm_lists) < self.num_clients:
            # Split largest community in half
            largest_idx = int(np.argmax([len(c) for c in comm_lists]))
            largest = comm_lists.pop(largest_idx)
            mid = len(largest) // 2
            comm_lists.append(largest[:mid])
            comm_lists.append(largest[mid:])

        while len(comm_lists) > self.num_clients:
            # Merge the two smallest communities
            comm_lists.sort(key=len)
            a = comm_lists.pop(0)
            b = comm_lists.pop(0)
            comm_lists.append(sorted(a + b))

        partitions: Dict[int, np.ndarray] = {
            cid: np.asarray(nodes, dtype=np.int64) for cid, nodes in enumerate(comm_lists)
        }

        node_to_client: Dict[int, int] = {}
        for cid, nodes in partitions.items():
            for u in nodes:
                node_to_client[int(u)] = cid

        # Build induced local subgraphs and count cut cross-client edges E_cross
        total_edges = graph.number_of_edges()
        cross_edges = sum(
            1 for u, v in graph.edges() if node_to_client[int(u)] != node_to_client[int(v)]
        )
        cross_edge_ratio = float(cross_edges / total_edges) if total_edges > 0 else 0.0

        subgraphs: Dict[int, nx.Graph] = {
            cid: graph.subgraph(nodes).copy() for cid, nodes in partitions.items()
        }

        homophilies: List[float] = []
        if y is not None:
            y_arr = np.asarray(y, dtype=np.int64)
            for sg in subgraphs.values():
                if sg.number_of_edges() > 0:
                    same = sum(1 for u, v in sg.edges() if y_arr[int(u)] == y_arr[int(v)])
                    homophilies.append(same / sg.number_of_edges())

        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "num_louvain_raw_comms": len(raw_comms),
                "total_edges": total_edges,
                "cross_edges_cut": cross_edges,
                "cross_edge_ratio": cross_edge_ratio,
                "mean_subgraph_homophily": float(np.mean(homophilies)) if homophilies else 0.0,
                "subgraphs": subgraphs,
            },
        )
