"""Measure original DNA2Graph walks and the native pixels around them."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
import tifffile

from ..squiggle_pilot.roi import decode_walks
from .inputs import eligible, read_csv, write_rows
from .prepare import read_native


def describe(features, name, values, percentiles=(10, 50, 90)):
    values = np.asarray(values, dtype=float)
    if values.size:
        estimates = np.percentile(values, percentiles)
    else:
        estimates = np.full(len(percentiles), np.nan)
    for percentile, estimate in zip(percentiles, estimates):
        features[f"{name}_p{percentile:02}"] = estimate


def walk_geometry(paths):
    """Keep the upstream walk endpoints and parallel arcs in a multigraph."""
    network = nx.MultiGraph()
    simple = nx.Graph()
    arcs = defaultdict(list)
    lengths, chords, curvatures, displacement = [], [], [], []
    directions = defaultdict(list)
    cycles = []
    for index, path in enumerate(paths):
        start, end = tuple(path[0]), tuple(path[-1])
        network.add_edge(start, end)
        if start == end:
            cycles.append((index,))
        else:
            pair = tuple(sorted((start, end)))
            arcs[pair].append(index)
            simple.add_edge(*pair)
        steps = np.diff(path, axis=0)
        lengths.append(np.hypot(*steps.T).sum())
        chords.append(np.linalg.norm(path[-1] - path[0]))
        for node, branch in ((start, path), (end, path[::-1])):
            direction = branch[min(16, len(path) - 1)] - branch[0]
            norm = np.linalg.norm(direction)
            if norm:
                directions[node].append(direction / norm)
        if len(path) >= 25:
            centers = np.arange(12, len(path) - 12, 12)
            a, b = path[centers] - path[centers - 12], path[centers + 12] - path[centers]
            denom = np.hypot(*a.T) * np.hypot(*b.T)
            good = denom > 0
            curvatures.extend(1 - (a[good] * b[good]).sum(axis=1) / denom[good])
            displacement.extend(np.hypot(*(a + b).T) / 24)

    for parallel in arcs.values():
        if len(parallel) >= 2:
            ordered = sorted(parallel, key=lengths.__getitem__, reverse=True)
            cycles.extend((ordered[0], arc) for arc in ordered[1:])
    for nodes in nx.cycle_basis(simple):
        pairs = (tuple(sorted((a, b))) for a, b in zip(nodes, nodes[1:] + nodes[:1]))
        cycles.append(tuple(min(arcs[pair], key=lengths.__getitem__) for pair in pairs))

    endpoints = [node for node, degree in network.degree if degree == 1]
    junctions = [node for node, degree in network.degree if degree >= 3]
    lengths, chords = np.array(lengths), np.array(chords)
    total = max(1.0, lengths.sum())
    height, width = np.ptp(np.concatenate(paths), axis=0) + 1
    features = {
        "graph_walk_count": len(paths), "graph_components": nx.number_connected_components(network),
        "graph_endpoints": len(endpoints), "graph_junctions": len(junctions),
        "graph_degree3": sum(network.degree[node] == 3 for node in junctions),
        "graph_degree4plus": sum(network.degree[node] >= 4 for node in junctions),
        "graph_length": total, "graph_height_or_width": max(height, width),
        "graph_min_over_max_side": min(height, width) / max(height, width),
        "graph_density": total / (height * width), "graph_longest_share": max(lengths) / total,
        "graph_short_walk_share": np.mean(lengths < 16), "graph_cycle_rank": len(cycles),
    }
    dots = [[float(a @ b) for a, b in combinations(directions[node], 2)] for node in junctions]
    describe(features, "graph_branch_alignment", [min(values) for values in dots if values])
    describe(features, "graph_branch_overlap", [max(values) for values in dots if values])
    describe(features, "graph_walk_length", lengths)
    describe(features, "graph_walk_straightness", chords / np.maximum(lengths, 1))
    describe(features, "graph_curve", curvatures)
    describe(features, "graph_local_displacement", displacement)

    cycle_shapes, two_attachment = [], []
    cycle_paths = set()
    for indices in cycles:
        cycle_paths.update(indices)
        spent = defaultdict(int)
        for index in indices:
            spent[tuple(paths[index][0])] += 1
            spent[tuple(paths[index][-1])] += 1
        external = [node for node in spent if network.degree[node] > spent[node]]
        length = lengths[list(indices)].sum()
        h, w = np.ptp(np.concatenate([paths[index] for index in indices]), axis=0) + 1
        span = np.hypot(h, w)
        shape = (length, len(external), min(h, w) / max(h, w), span / max(length, 1))
        cycle_shapes.append(shape)
        if len(external) == 2:
            separation = np.linalg.norm(np.subtract(*external))
            two_attachment.append((length, separation / max(length, 1)))
    longest = max(cycle_shapes, default=(0, np.nan, np.nan, np.nan))
    two_longest = max(two_attachment, default=(0, np.nan))
    features.update({
        "graph_longest_cycle": longest[0], "graph_longest_cycle_share": longest[0] / total,
        "graph_longest_cycle_attachments": longest[1],
        "graph_longest_cycle_aspect": longest[2], "graph_longest_cycle_span_over_length": longest[3],
        "graph_large_cycle_count": sum(shape[0] >= 100 for shape in cycle_shapes),
        "graph_two_attachment_cycles": len(two_attachment),
        "graph_longest_two_attachment_cycle": two_longest[0],
        "graph_two_attachment_relative_separation": two_longest[1],
    })
    return features, lengths, set(junctions), cycle_paths


OFFSETS = np.arange(-12, 13)


def ridge_profiles(paths, raw, origin, lengths, junctions, cycle_paths):
    """Sample signed cross-sections at native resolution, without a resized crop."""
    # Keep path interiors, junction approaches, and cycle interiors distinct.
    locations, normals, groups = [], [], []
    for index, path in enumerate(paths):
        if len(path) < 9:
            continue
        count = min(40, max(1, int(lengths[index] / 18)))
        interior = np.unique(np.linspace(4, len(path) - 5, count).round().astype(int))
        near = []
        if tuple(path[0]) in junctions:
            near.extend(i for i in (5, 10, 16) if i < len(path) - 4)
        if tuple(path[-1]) in junctions:
            near.extend(len(path) - 1 - i for i in (5, 10, 16) if i < len(path) - 4)
        candidates = np.concatenate((interior, np.array(near, dtype=int)))
        direction = path[candidates + 4] - path[candidates - 4]
        norms = np.hypot(*direction.T)
        good = norms > 0
        locations.extend(path[candidates[good]] - origin)
        normals.extend(direction[good, ::-1] * np.array([1, -1]) / norms[good, None])
        groups.extend(np.where(np.arange(len(candidates))[good] >= len(interior), 2,
                               int(index in cycle_paths)))

    features = {}
    if locations:
        points = np.rint(np.asarray(locations)[:, None, :] +
                         np.asarray(normals)[:, None, :] * OFFSETS[None, :, None]).astype(int)
        inside = ((points >= 0) & (points < raw.shape)).all(axis=(1, 2))
        points = points[inside]
        groups = np.asarray(groups)[inside]
        values = raw[points[:, :, 0], points[:, :, 1]].astype(float)
        background = values[:, np.abs(OFFSETS) >= 8]
        baseline = np.median(background, axis=1)
        scatter = np.median(np.abs(background - baseline[:, None]), axis=1)
        scale = np.maximum(1 if raw.dtype.itemsize == 1 else 16, 1.4826 * scatter)
        center = np.median(values[:, 11:14], axis=1)
        valley = np.min(values[:, 10:15], axis=1)
        drop = (baseline - center) / scale
        common = np.column_stack((
            drop, (baseline - valley) / scale,
            (np.mean(values[:, 7:10], axis=1) + np.mean(values[:, 15:18], axis=1) -
             2 * center) / (2 * scale),
            np.abs(np.median(background[:, :5], axis=1) -
                   np.median(background[:, 5:], axis=1)) / scale,
            np.abs(np.argmin(values[:, 6:19], axis=1) - 6),
            (values[:, 6:19] < (baseline + valley)[:, None] / 2).sum(axis=1),
            scatter / np.maximum(np.abs(baseline), 1),
        ))
    else:
        groups = np.empty(0)
        common = np.empty((0, 7))
    names = ("center_drop", "valley_drop", "shoulder_drop", "background_asymmetry",
             "valley_offset", "valley_width", "relative_texture")
    for part, select in (("all", groups >= 0), ("cycle", groups == 1), ("junction", groups == 2)):
        subset = common[select]
        for name, result in zip(names, subset.T):
            describe(features, f"gray_{part}_{name}", result)
        features[f"gray_{part}_dark_fraction"] = np.mean(subset[:, 0] > 1) if len(subset) else np.nan
    return features


def candidate_features(trace, raw, origin):
    if raw.ndim != 2 or raw.dtype.kind != "u" or raw.dtype.itemsize not in (1, 2):
        raise ValueError(f"Expected a native grayscale uint8 or uint16 crop, got {raw.shape} / {raw.dtype}")
    paths, (left, top, right, bottom) = decode_walks(trace)
    y0, x0 = origin
    if not (x0 <= left <= right < x0 + raw.shape[1] and y0 <= top <= bottom < y0 + raw.shape[0]):
        raise ValueError("Trace coordinates fall outside the supplied candidate crop")
    graph, lengths, junctions, cycle_paths = walk_geometry(paths)
    return {**graph, **ridge_profiles(paths, raw, np.asarray(origin), lengths, junctions, cycle_paths)}


METADATA = ("key", "parent_id", "sample", "split", "expert_code", "original_prediction", "roi_name")


def extract_parent(rows):
    first = rows[0]
    if len({(row["archive"], row["tiff"]) for row in rows}) != 1:
        raise ValueError(f"Parent {first['parent_id']} maps to multiple archives or TIFFs")
    pixels = tifffile.memmap(first["tiff"], mode="r")
    results = []
    with ZipFile(first["archive"]) as archive:
        for row in rows:
            try:
                raw = read_native(row, pixels)
                expected_shape = (int(row["native_height"]), int(row["native_width"]))
                if raw.shape != expected_shape:
                    raise ValueError(f"Native crop shape {raw.shape} differs from {expected_shape}")
                origin = (int(row["crop_y0"]), int(row["crop_x0"]))
                features = candidate_features(archive.read(row["member"]), raw, origin)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{row['key']}: {error}") from error
            results.append({**{name: row[name] for name in METADATA}, **features})
    return results


def extract(manifest, output, cohort, workers, limit=None):
    rows = read_csv(manifest)
    if len({row["key"] for row in rows}) != len(rows) or not all(eligible(row) for row in rows):
        raise ValueError("Expected unique original NON_LINEAR candidates in the frozen manifest")
    splits = defaultdict(set)
    for row in rows:
        splits[row["parent_id"]].add(row["split"])
    if any(len(partitions) != 1 for partitions in splits.values()):
        raise ValueError("The frozen manifest splits a source TIFF across partitions")
    requested = {"train", "validation"} if cohort == "development" else {"test"}
    parents = defaultdict(list)
    for row in rows:
        if row["split"] in requested:
            parents[row["parent_id"]].append(row)
    parent_rows = list(parents.values())[:limit]
    results = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, group in enumerate(pool.map(extract_parent, parent_rows), 1):
            results.extend(group)
            if count % 20 == 0:
                print(f"{count}/{len(parent_rows)} TIFFs, {len(results)} candidates", flush=True)
    write_rows(output, results)
    print(f"Wrote {len(results)} {cohort} candidates from {len(parent_rows)} TIFFs to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "historical"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    extract(args.manifest, args.output, args.cohort, args.workers, args.limit)
