"""Probe orientation, walk order and pixel-scale sensitivity on unchanged candidate identities."""

import argparse
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from ..squiggle_pilot.roi import decode_walks
from .binary_data import Cohort, SEED
from .inputs import write_json, write_rows


TRANSFORMS = ("unaltered", "rotate90", "rotate45", "reflect", "reverse_walks", "scale_0.80", "scale_1.25")


def transform(walks, mode):
    if mode == "unaltered":
        return walks
    if mode == "reverse_walks":
        return [p[::-1] for p in walks]
    if mode == "rotate90":
        return [np.column_stack((-p[:, 1], p[:, 0])) for p in walks]
    if mode == "reflect":
        return [p * [-1, 1] for p in walks]
    factor = np.sqrt(.5)
    matrix = {"rotate45": np.array([[factor, factor], [-factor, factor]]),
              "scale_0.80": .8 * np.eye(2), "scale_1.25": 1.25 * np.eye(2)}[mode]
    return [p @ matrix for p in walks]


def extract(upstream, previous, work, cohort):
    from .v2_benchmark_inputs import activate, checked_embeddings
    from .v2_explore_graphs import graph_packet
    activate(upstream)
    from dna2graph.core.classification.embeddings import enhanced_molecule_features, molecule_features

    selected = np.sort(np.random.default_rng(SEED).choice(cohort.indices["test"], size=256, replace=False))
    cases = []
    for i in selected:
        row = cohort.rows[i]
        with ZipFile(row["archive"]) as archive:
            walks, _ = decode_walks(archive.read(row["member"]))
        cases.append([p.astype(float) for p in walks])
    directions, compact, timing = [], [], []
    with threadpool_limits(limits=1):
        for mode in TRANSFORMS:
            moved = [transform(p, mode) for p in cases]
            directions.append(np.stack([enhanced_molecule_features(p) for p in moved]))
            compact.append(np.stack([graph_packet(p)[3] for p in moved]))
            print(f"Measured {mode} on the same {len(selected)} candidates", flush=True)
        for label, fn in (("v2_base", molecule_features), ("v2_full", enhanced_molecule_features),
                          ("compact_with_graph_packets", graph_packet)):
            durations = []
            for _ in range(3):
                started = time.process_time()
                returned = [fn(p) for p in cases]
                durations.append(time.process_time() - started)
            if label == "v2_base" and not np.array_equal(np.stack(returned), directions[0][:, :143]):
                raise ValueError("The cheap v2 feature prefix is different from the original base function")
            timing.append({"extractor": label, "candidates": len(selected), "threads": 1,
                           "median_process_seconds": float(np.median(durations))})
    original, _ = checked_embeddings(previous, cohort)
    np.testing.assert_array_equal(original[selected], directions[0])
    np.savez(work / "perturbation_inputs.npz", index=selected, v2=np.stack(directions), compact=np.stack(compact),
             transform_names=TRANSFORMS, manifest_sha256=cohort.digest)
    write_json(work / "feature_extraction_cost.json", timing)


def score_supplied(upstream, work, cohort):
    from .v2_benchmark_inputs import RestrictedUnpickler, MODEL, provenance
    if sklearn.__version__ != "1.4.1.post1":
        raise ValueError("The shipped checkpoint requires the isolated v2 environment")
    provenance(upstream)
    path = upstream / MODEL
    with path.open("rb") as file:
        artifact = RestrictedUnpickler(str(path), file).load()
    with np.load(work / "perturbation_inputs.npz", allow_pickle=False) as inputs:
        if inputs["manifest_sha256"].item() != cohort.digest or inputs["transform_names"].tolist() != list(TRANSFORMS):
            raise ValueError("Unexpected inputs to the transformation probe")
        values = inputs["v2"]
        indices = inputs["index"]
    with threadpool_limits(limits=1):
        clean = artifact["model"].predict_proba(values.reshape(-1, values.shape[-1]))[:, 1].reshape(values.shape[:2])
    np.savez(work / "shipped_perturbation_scores.npz", index=indices, scores=1 - clean,
             flags=clean < artifact["threshold"], manifest_sha256=cohort.digest)


def records(model, scores, flags, codes):
    result = []
    for mode, value, flag in zip(TRANSFORMS, scores, flags, strict=True):
        movement = np.abs(value - scores[0])
        result.append({"model": model, "transform": mode, "candidates": len(value),
                       "median_abs_score_change": float(np.median(movement)), "p95_abs_score_change": float(np.quantile(movement,.95)),
                       "decision_changes": int((flag != flags[0]).sum()), "now_flagged": int(flag.sum()),
                       "new_protected_flags": int((flag & ~flags[0] & (codes != 1)).sum())})
    return result


def summarize(work, cohort, deliver):
    import joblib
    from .binary_results import cutoff
    with np.load(work / "perturbation_inputs.npz", allow_pickle=False) as inputs, np.load(
            work / "shipped_perturbation_scores.npz", allow_pickle=False) as shipped:
        indices = inputs["index"]
        if not np.array_equal(indices, shipped["index"]) or shipped["manifest_sha256"].item() != cohort.digest:
            raise ValueError("Perturbation scores do not align")
        compact = inputs["compact"]
        output = records("v2_shipped", shipped["scores"], shipped["flags"], cohort.codes[indices])
    for name, x in (("compact_graph", compact), ("relative_graph", compact[:, :, 3:])):
        trained = joblib.load(work / "historical" / f"{name}.joblib")
        with threadpool_limits(limits=1):
            score = trained.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])
        with np.load(work / "historical" / f"{name}.npz", allow_pickle=False) as held:
            boundary = cutoff(held["validation"], cohort.y[held["validation_idx"]], "100")
        output.extend(records(name, score, score > boundary, cohort.codes[indices]))
    deliver.mkdir(parents=True, exist_ok=True)
    write_rows(deliver / "graph_sensitivity.csv", output)
    (deliver / "feature_extraction_cost.json").write_bytes((work / "feature_extraction_cost.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "score", "summarize"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/dna2graph-v2-comparison"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-exploration"))
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    if args.stage in ("extract", "score") and args.upstream is None:
        parser.error("The supplied v2 folder is required for extraction and shipped scoring")
    if args.stage == "extract":
        extract(args.upstream.resolve(strict=True), args.previous, args.work, cohort)
    elif args.stage == "score":
        score_supplied(args.upstream.resolve(strict=True), args.work, cohort)
    else:
        summarize(args.work, cohort, args.deliver)


if __name__ == "__main__":
    main()
