"""Shared walk-cache schema and comparison partitions."""

import numpy as np

from .binary_data import leave_sample_out


NODE_FEATURES = ("log_length", "log_points", "mean_step", "length_share", "chord_over_length", "step_variation",
                 "mean_abs_turn", "std_abs_turn", "large_turn_fraction", "closed", "log_min_endpoint_degree",
                 "log_max_endpoint_degree", "endpoints_at_junctions", "bend_displacement_ratio")
RELATIVE_NODES = tuple(range(3, len(NODE_FEATURES)))
ABSOLUTE_SUMMARY = 3


def contexts(cohort):
    yield "historical", tuple(cohort.indices[x] for x in ("train", "validation", "test"))
    yield from leave_sample_out(cohort)


def load_cache(out, cohort):
    with np.load(out / "walk_graphs.npz", allow_pickle=False) as archive:
        if archive["manifest_sha256"].item() != cohort.digest or archive["node_names"].tolist() != list(NODE_FEATURES):
            raise ValueError("Walk graph data differs from the frozen candidate cohort")
        return {key: archive[key] for key in ("nodes", "edges", "edge_attr", "node_ptr", "edge_ptr", "summaries")}
