"""Replay the supplied v2 feature extractor and classifier on the archived walks."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from ..squiggle_pilot.roi import decode_walks
from .binary_data import Cohort
from .inputs import write_json


MODEL = "dna2graph/assets/classifier_model.joblib"
EXPECTED_DIGEST = "ec1668c12b0a942889f2ca1e4aca85dd9fde0ce14da39f5c64a592c606aea384"
PICKLE_GLOBALS = {
    ("sklearn.pipeline", "Pipeline"),
    ("sklearn.impute._base", "SimpleImputer"),
    ("sklearn.ensemble._hist_gradient_boosting.gradient_boosting", "HistGradientBoostingClassifier"),
    ("sklearn.ensemble._hist_gradient_boosting.binning", "_BinMapper"),
    ("sklearn.ensemble._hist_gradient_boosting.predictor", "TreePredictor"),
    ("sklearn._loss.loss", "HalfBinomialLoss"), ("sklearn._loss.loss", "Interval"),
    ("sklearn._loss._loss", "CyHalfBinomialLoss"), ("sklearn._loss.link", "LogitLink"),
    ("sklearn._loss._loss", "__pyx_unpickle_CyHalfBinomialLoss"),
    ("sklearn._loss.link", "Interval"), ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy", "float64"),
    ("numpy.core.multiarray", "scalar"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.random._pickle", "__randomstate_ctor"), ("numpy.random._pickle", "__bit_generator_ctor"),
    ("numpy.random._pickle", "__generator_ctor"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
}


class RestrictedUnpickler(joblib.numpy_pickle.NumpyUnpickler):
    def find_class(self, module, name):
        if (module, name) not in PICKLE_GLOBALS:
            raise ValueError(f"Unexpected global in the v2 checkpoint: {module}.{name}")
        return super().find_class(module, name)


def activate(upstream):
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    import dna2graph
    if not Path(dna2graph.__file__).resolve().is_relative_to(upstream):
        raise ValueError("An installed DNA2Graph shadows the supplied version")


def extract_parent(task):
    upstream, group = task
    activate(upstream)
    from dna2graph.core.classification.embeddings import enhanced_molecule_features

    indices, embeddings, gated = [], [], []
    decode_time = feature_time = 0.
    with ZipFile(group[0]["archive"]) as archive, threadpool_limits(limits=1):
        for row in group:
            start = time.perf_counter()
            paths, _ = decode_walks(archive.read(row["member"]))
            decode_time += time.perf_counter() - start
            start = time.perf_counter()
            gated.append(len(paths) > 1 or np.array_equal(paths[0][0], paths[0][-1]))
            embeddings.append(enhanced_molecule_features([path.astype(float) for path in paths]))
            feature_time += time.perf_counter() - start
            indices.append(int(row["cache_index"]))
    return np.array(indices), np.stack(embeddings), np.array(gated), decode_time, feature_time


def provenance(upstream):
    file_list = (MODEL, "dna2graph/core/classification/embeddings.py", "dna2graph/core/classification/classifier.py")
    digest = {name: sha256((upstream / name).read_bytes()).hexdigest() for name in file_list}
    if digest[MODEL] != EXPECTED_DIGEST:
        raise ValueError("The classifier bundle differs from the checked attachment")
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    return {"revision": revision, "files_sha256": digest}


def extract(upstream, cohort, out, jobs):
    groups = defaultdict(list)
    for row in cohort.rows:
        groups[row["archive"]].append(row)
    embedding_matrix = None
    slots, eligible = np.zeros(len(cohort.rows), dtype=bool), np.zeros(len(cohort.rows), dtype=bool)
    cost = np.zeros(2)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((upstream, group) for group in groups.values())
        for i, (indices, features, gate, decoding, embedding) in enumerate(pool.map(extract_parent, tasks), 1):
            if embedding_matrix is None:
                embedding_matrix = np.empty((len(cohort.rows), features.shape[1]))
            if np.any(slots[indices]) or not np.isfinite(features).all():
                raise ValueError("Invalid or duplicated archived features")
            embedding_matrix[indices] = features
            slots[indices], eligible[indices] = True, gate
            cost += (decoding, embedding)
            if i % 30 == 0:
                print(f"Extracted {i}/{len(groups)} TIFFs ({slots.sum():,} candidates)", flush=True)
    if not np.all(slots):
        raise ValueError("Feature coverage is incomplete")
    np.savez(out / "v2_embeddings.npz", x=embedding_matrix, eligible=eligible,
             keys=[row["key"] for row in cohort.rows], manifest_sha256=cohort.digest)
    write_json(out / "v2_feature_provenance.json", {**provenance(upstream), "manifest_sha256": cohort.digest,
               "features": embedding_matrix.shape[1], "candidates": len(eligible), "passes_v2_gate": int(eligible.sum()),
               "workers": jobs, "wall_seconds": time.perf_counter() - start,
               "sum_worker_decode_seconds": float(cost[0]), "sum_worker_feature_seconds": float(cost[1])})
    print(f"Extracted {len(eligible):,} candidates with {embedding_matrix.shape[1]} features", flush=True)


def checked_embeddings(out, cohort):
    with np.load(out / "v2_embeddings.npz", allow_pickle=False) as cached:
        x, gate = cached["x"], cached["eligible"]
        if cached["manifest_sha256"].item() != cohort.digest or cached["keys"].tolist() != [r["key"] for r in cohort.rows]:
            raise ValueError("Embedding inputs differ from the frozen cohort")
    return x, gate


def score(upstream, cohort, out):
    if sklearn.__version__ != "1.4.1.post1":
        raise ValueError("Run the supplied checkpoint with its recorded scikit-learn 1.4.1.post1 version")
    source = provenance(upstream)
    activate(upstream)
    from dna2graph.core.classification.classifier import Classifier

    x, gate = checked_embeddings(out, cohort)
    path = upstream / MODEL
    with path.open("rb") as stream:
        artifact = RestrictedUnpickler(str(path), stream).load()
    classifier = Classifier()
    classifier._artifact = artifact
    pipeline = artifact["model"]
    if list(pipeline.classes_) != [0, 1] or x.shape[1] != pipeline.n_features_in_:
        raise ValueError("Unexpected v2 model schema")
    with threadpool_limits(limits=1):
        times = []
        for _ in range(5):
            start = time.perf_counter()
            scores = pipeline.predict_proba(x)[:, 1]
            times.append(time.perf_counter() - start)
        high, low = np.argmax(scores), np.argmin(scores)
        # Compare the exact v2 entry point against vectorized scoring across the score range.
        positions = np.unique(np.r_[high, low, np.linspace(0, len(x) - 1, 21, dtype=int)])
        for i in positions:
            row = cohort.rows[i]
            with ZipFile(row["archive"]) as archive:
                paths, _ = decode_walks(archive.read(row["member"]))
            # The v2 topology rule compares coordinate tuples directly before NumPy conversion.
            walks = [list(map(tuple, p)) for p in paths]
            observed = classifier.classify([walks])[0][0]
            expected = 1 if not gate[i] else 2 if scores[i] < artifact["threshold"] else 3
            if observed != expected:
                raise ValueError(f"Vectorization disagrees with v2 for candidate index {i}")
    np.savez(out / "v2_shipped_scores.npz", clean_score=scores, eligible=gate, manifest_sha256=cohort.digest)
    print("\n")
    metadata = {k: v for k, v in artifact.items() if k != "model"}
    write_json(out / "v2_model_provenance.json", {**source, "scikit_learn": sklearn.__version__, "numpy": np.__version__,
               "artifacts": metadata, "pipeline": [(name, type(step).__name__) for name, step in pipeline.steps],
               "hyperparameters": pipeline.steps[-1][1].get_params(), "features": x.shape[1],
               "prediction_threads": 1, "prediction_median_seconds": float(np.median(times)),
               "wrapper_parity_cases": len(positions)})
    print(f"Scored {len(scores):,} candidates with the supplied model and checked {len(positions)} wrapper decisions.", flush=True)


def time_features(upstream, cohort, out):
    """Time both geometry extractors on identical ready-to-score walks."""
    activate(upstream)
    from dna2graph.core.classification.embeddings import enhanced_molecule_features
    from .graph_features import walk_geometry

    selected = np.sort(np.random.default_rng(27413).choice(cohort.indices["test"], size=256, replace=False))
    case_list = []
    for i in selected:
        row = cohort.rows[i]
        with ZipFile(row["archive"]) as archive:
            walks, _ = decode_walks(archive.read(row["member"]))
        case_list.append(walks)
    methods = (("ours_graph", walk_geometry),
               ("v2_graph", lambda walks: enhanced_molecule_features([p.astype(float) for p in walks])))
    records = []
    with threadpool_limits(limits=1):
        for name, function in methods:
            function(case_list[0])
            runs = []
            for _ in range(3):
                started = time.perf_counter()
                for case in case_list:
                    function(case)
                runs.append(time.perf_counter() - started)
            records.append({"model": name, "candidates": len(case_list), "threads": 1,
                            "median_seconds": float(np.median(runs))})
    write_json(out / "graph_feature_timing.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "score", "timing"))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    upstream = args.upstream.resolve(strict=True)
    cohort = Cohort(args.data / "classification-pilot-staging")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "extract":
        extract(upstream, cohort, args.out, args.jobs)
    elif args.stage == "score":
        score(upstream, cohort, args.out)
    else:
        time_features(upstream, cohort, args.out)


if __name__ == "__main__":
    main()
