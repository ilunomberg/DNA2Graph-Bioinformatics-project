"""Build compact walk graphs from the same labelled DNA2Graph ROI candidates."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import time
from zipfile import ZipFile

import networkx as nx
import numpy as np
from threadpoolctl import threadpool_limits

from ..squiggle_pilot.roi import decode_walks
from .binary_data import Cohort
from .inputs import write_json
from .v2_explore_data import NODE_FEATURES, RELATIVE_NODES


def unit_direction(offset):
    return offset / max(float(np.linalg.norm(offset)), 1e-9)


def describe_path(path):
    diffs = np.diff(path, axis=0)
    steps = np.hypot(*diffs.T)
    length = float(steps.sum())
    step_mean = float(steps.mean()) if steps.size else 0.
    a, b = diffs[:-1], diffs[1:]
    angle = np.abs(np.arctan2(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0], np.einsum("ij,ij->i", a, b)))
    if not angle.size:
        angle = np.zeros(1)
    chord = float(np.linalg.norm(path[-1] - path[0]))
    half = len(path) // 2
    displacement = (float(np.linalg.norm(path[half] - (path[0] + path[-1]) * .5)) / max(length, 1e-9))
    return (length, step_mean, chord / max(length, 1e-9),
            float(steps.std()) / max(step_mean, 1e-9) if steps.size else 0.,
            float(angle.mean()), float(angle.std()), float(np.mean(angle > np.pi / 4)), displacement)


def graph_packet(raw_paths):
    """Use one node per walk and connect walks meeting at each endpoint."""
    paths = [np.asarray(p, dtype=np.float64) for p in raw_paths]
    junctions = defaultdict(list)
    endpoints = []
    topology = nx.Graph()
    local = np.array([describe_path(p) for p in paths])
    lengths = local[:, 0]
    total = max(1e-9, float(lengths.sum()))
    for i, p in enumerate(paths):
        start, end = tuple(p[0]), tuple(p[-1])
        endpoints.append((start, end))
        topology.add_edge(start, end)
        k = min(8, len(p) - 1)
        junctions[start].append((i, unit_direction(p[k] - p[0])))
        junctions[end].append((i, unit_direction(p[-1-k] - p[-1])))
    degrees = np.array([[len(junctions[a]), len(junctions[b])] for a, b in endpoints])
    nodes = np.column_stack((np.log1p(lengths), np.log1p([len(p) for p in paths]), local[:, 1], lengths / total,
                            local[:, 2:7], np.array([a == b for a, b in endpoints]), np.log1p(degrees.min(axis=1)),
                            np.log1p(degrees.max(axis=1)), (degrees >= 3).sum(axis=1), local[:, 7]))
    edges, attrs = [], []
    dots = []
    for branches in junctions.values():
        degree = np.log1p(len(branches))
        for (i, a), (j, b) in combinations(branches, 2):
            angle = float(np.clip(a @ b, -1, 1))
            dots.append(angle)
            if i != j:
                edges.extend(((i, j), (j, i)))
                attrs.extend(((angle, degree), (angle, degree)))
    points = np.concatenate(paths)
    points -= points.mean(axis=0)
    shape = np.linalg.eigvalsh(points.T @ points / len(points)).clip(min=0)
    counts = np.array([len(v) for v in junctions.values()])
    components = nx.number_connected_components(topology)
    sort_length = np.sort(lengths)[::-1]
    node_relative = nodes[:, RELATIVE_NODES]
    compact = np.r_[
        np.log1p(total), np.log1p(len(points)), np.log1p(np.sqrt(shape.sum())),
        np.log1p(len(paths)), np.log1p(len(junctions)), np.log1p(components),
        np.log1p(len(paths) - len(junctions) + components), np.mean(counts == 1), np.mean(counts == 2),
        np.mean(counts == 3), np.mean(counts >= 4), np.log1p(counts.max()), np.sum((lengths / total)**2),
        np.sqrt(shape[0] / max(shape[1], 1e-9)), np.sqrt(shape.sum()) / total,
        sort_length[0] / total, sort_length[:3].sum() / total, np.mean(nodes[:, 9]),
        (np.min(dots), np.median(dots), np.max(dots)) if dots else (0., 0., 0.),
        np.percentile(node_relative, [10, 50, 90], axis=0).ravel(), node_relative.mean(axis=0),
    ]
    return (nodes.astype(np.float32), np.asarray(edges, dtype=np.int64).reshape(-1, 2),
            np.asarray(attrs, dtype=np.float32).reshape(-1, 2), compact.astype(np.float32))


def work_parent(rows):
    start = time.perf_counter()
    output = []
    with ZipFile(rows[0]["archive"]) as archive, threadpool_limits(limits=1):
        for row in rows:
            walks, _ = decode_walks(archive.read(row["member"]))
            output.append((int(row["cache_index"]), graph_packet(walks)))
    return output, time.perf_counter() - start


def make_cache(cohort, out, jobs):
    grouped = defaultdict(list)
    for row in cohort.rows:
        grouped[row["archive"]].append(row)
    begun = time.perf_counter()
    result = {}
    process_seconds = 0.
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (entries, spent) in enumerate(pool.map(work_parent, grouped.values()), 1):
            result.update(entries)
            process_seconds += spent
            if i % 40 == 0:
                print(f"Encoded {i}/{len(grouped)} TIFFs ({len(result):,} candidates)", flush=True)
    packets = [result[i] for i in range(len(cohort.rows))]
    nodes, edges, attrs, summaries = zip(*packets, strict=True)
    node_ptr = np.r_[0, np.cumsum([len(x) for x in nodes])]
    edge_ptr = np.r_[0, np.cumsum([len(x) for x in edges])]
    np.savez(out / "walk_graphs.npz", nodes=np.concatenate(nodes), edges=np.concatenate(edges),
             edge_attr=np.concatenate(attrs), node_ptr=node_ptr, edge_ptr=edge_ptr, summaries=np.stack(summaries),
             manifest_sha256=cohort.digest, node_names=NODE_FEATURES)
    write_json(out / "walk_graph_provenance.json", {"candidates": len(cohort.rows), "nodes": int(node_ptr[-1]),
              "directed_connections": int(edge_ptr[-1]), "summary_features": len(summaries[0]), "workers": jobs,
              "wall_seconds": time.perf_counter()-begun, "sum_worker_seconds": process_seconds,
              "manifest_sha256": cohort.digest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    make_cache(Cohort(args.data / "classification-pilot-staging"), args.out, args.jobs)


if __name__ == "__main__":
    main()
