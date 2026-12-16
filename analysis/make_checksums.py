#!/usr/bin/env python3
"""SHA-256 of the simulator inputs (networks, travel-time matrices, requests).

    python analysis/make_checksums.py > checksums.txt

Lists, for Manhattan and Utrecht, the files the configuration reads (matrices,
node tables, meeting points, node hierarchy, isolated nodes, request files).
The Utrecht request file is listed by hash only (the file itself is not
published); a hash reveals nothing about its content but lets a
recipient of the data check it is the same file.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

SD = Path(__file__).resolve().parents[1] / "Simulator_Disruption"
FILES = {
    "Manhattan": ["NYC/NYC_Manhattan_AllPathMatrix.npy", "NYC/NYC_Manhattan_AllPathTimeMatrix.npy",
                  "NYC/NYC_Manhattan_AllPathDistanceMatrix.npy", "NYC/Manhattan_Node_Adjacency_Matrix.npy",
                  "NYC/Manhattan_Nodes.pickle", "NYC/NYC_Manhattan_Node_Hierarchy.csv",
                  "NYC/NYC_Manhattan_Meeting_Points_SRS.csv", "NYC/Yellow_Taxi_Data/2016_03/NYC_full_day_8.csv"],
    "Utrecht": ["Utrecht/Utrecht_AllPathMatrix_NEW.npy", "Utrecht/Utrecht_AllPathTimeMatrix_NEW.npy",
                "Utrecht/Utrecht_AllPathDistanceMatrix_NEW.npy", "Utrecht/Utrecht_Node_Adjacency_Matrix_NEW.npy",
                "Utrecht/Utrecht_Nodes_Zone.pickle", "Utrecht/Utrecht_node_hierarchy.csv",
                "Utrecht/Utrecht_IsolatedNodes.pkl", "Utrecht/Utrecht_Meeting_Points_ILP_Weighted_0.5_r400_d100_log.csv",
                "Utrecht/Utrecht_Requests_distributed_bfs.csv"],
}


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                return h.hexdigest()
            h.update(b)


def main():
    for city, files in FILES.items():
        for rel in files:
            p = SD / rel
            digest = sha256(p) if p.exists() else "MISSING"
            print(f"{digest}  Simulator_Disruption/{rel}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
