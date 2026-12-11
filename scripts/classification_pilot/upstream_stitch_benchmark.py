"""Run the supplied DNA2Graph build and benchmark filters on newly exported nonlinear ROIs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


UPSTREAM_REVISION = 'd6398a297d6624a530629799b30adbaf60d9ce4f'
CASES = ('T03', 'T05', 'T01')
FULL = 'v2_refit__cnn20__route010'
COMPACT = 'compact_graph__cnn20__route025'
IMAGE = 'multiscale'
MODELS = (COMPACT, FULL, IMAGE)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def classifier_worker(args):
    """Use the original classifier in its bundled scikit-learn ABI."""
    from contextlib import redirect_stdout
    from hashlib import sha256
    import pickle

    import sklearn

    sys.path.insert(0, str(args.upstream))
    from dna2graph.core.classification.classifier import Classifier, MODEL_PATH

    expected = 'ec1668c12b0a942889f2ca1e4aca85dd9fde0ce14da39f5c64a592c606aea384'
    if sklearn.__version__ != '1.4.1.post1' or sha256(MODEL_PATH.read_bytes()).hexdigest() != expected:
        raise ValueError('Native classifier environment or bundled checkpoint changed')
    classifier = Classifier()
    # Keep model loading within the native classification call, as in DNA2Graph.
    print('ready', flush=True)
    for line in sys.stdin:
        files = json.loads(line)
        with Path(files[0]).open('rb') as source, open(os.devnull, 'w') as silent, redirect_stdout(silent):
            groups, ids = classifier.classify(pickle.load(source))
        save_json(Path(files[1]), [groups, ids])
        print('done', flush=True)


class NativeClassifier:
    def __init__(self, process, folder):
        self.process, self.folder = process, folder

    def classify(self, walks):
        import pickle

        source, target = self.folder / 'native_classifier_walks.pkl', self.folder / 'native_classifier_output.json'
        with source.open('wb') as stream:
            pickle.dump(walks, stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.process.stdin.write(json.dumps([str(source), str(target)]) + '\n')
        self.process.stdin.flush()
        if self.process.stdout.readline().strip() != 'done':
            raise RuntimeError('The pinned native classifier stopped before returning results')
        return load_json(target)


def run_upstream(args):
    from collections import Counter
    import multiprocessing as mp

    import cv2

    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ[variable] = '1'
    cv2.setNumThreads(1)
    mp.cpu_count = lambda: args.workers
    resolved = args.upstream.resolve(strict=True)
    revision = subprocess.check_output(['git', '-C', str(resolved), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f'The supplied DNA2Graph revision differs: {revision}')
    sys.path.insert(0, str(resolved))
    # This environment needs joblib for the import; native sklearn execution stays in the pinned worker.
    sys.path.append(str(args.pinned.resolve().parent.parent / 'Lib' / 'site-packages'))
    from dna2graph.core import app, export

    staging = args.data / 'classification-pilot-staging'
    from .inputs import read_csv

    rows = read_csv(staging / 'manifest.csv')
    raw_cases = load_json(args.data / 'dna2graph-threshold-followup' / 'stitch_timing' / 'cases.json')
    cases = {r['case_id']: r for r in raw_cases}
    config = load_json(resolved / 'dna2graph' / 'assets' / 'defaults.json')
    for name in args.case or CASES:
        metadata = cases[name]
        field = next(r for r in rows if r['parent_id'] == metadata['stitch'])
        folder = args.work / name
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path = folder / 'upstream.json'
        if manifest_path.exists() and load_json(manifest_path).get('status') == 'complete':
            continue
        timings = {}
        probe = {'status': 'running', 'case_id': name, 'sample': field['sample'], 'stitch': field['parent_id'],
                 'source': field['tiff'], 'width': int(field['parent_width']), 'height': int(field['parent_height']),
                 'revision': revision, 'workers': args.workers, 'segmentation': 'classical', 'stages_seconds': timings}
        save_json(manifest_path, probe)
        print(f"Starting {name} | {field['sample']} | {probe['width']} x {probe['height']}", flush=True)
        methods = [(app.Segmenter, 'segment', 'segmentation'), (app.Corrector, 'correct', 'graph_correction'),
                   (app.Corrector, 'finalize', 'graph_finalization'),
                   (app.Exporter, 'load_graph', 'decomposition_and_native_classification'),
                   (app.Exporter, 'save', 'report_and_roi_export')]

        def watch(original, stage):
            def timed(self, *call, **kwargs):
                before = time.perf_counter()
                print(f'{name} | {stage} started', flush=True)
                result = original(self, *call, **kwargs)
                timings[stage] = time.perf_counter() - before
                save_json(manifest_path, probe)
                print(f'{name} | {stage}: {timings[stage]:.2f}s', flush=True)
                return result
            return timed

        originals = [(owner, method, getattr(owner, method)) for owner, method, _ in methods]
        original_classifier = export.Classifier
        command = [str(args.pinned), '-B', '-m', __spec__.name, 'native-classifier', '--upstream', str(resolved)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8') as process:
            try:
                if process.stdout.readline().strip() != 'ready':
                    raise RuntimeError('Pinned classifier worker did not initialize')
                bridge = NativeClassifier(process, folder)
                export.Classifier = lambda: bridge
                for (owner, method, stage), (_, _, original) in zip(methods, originals, strict=True):
                    setattr(owner, method, watch(original, stage))
                tool = app.DNA2Graph(str(folder), config, False, False, False, True, True, False, False, True)
                before = time.perf_counter()
                tool.forward(field['tiff'])
                probe['total_seconds'] = time.perf_counter() - before
                timings['image_read_preprocessing_and_cache'] = probe['total_seconds'] - sum(timings.values())
                group = Counter(x['group'] for x in tool.exporter.components_info)
                if not group[2] + group[3]:
                    raise ValueError('No nonlinear candidates were produced')
                roi_archive = Path(tool.exporter.output_dir) / f'{tool.exporter.img_name}_segmentation_rois.zip'
                if not roi_archive.is_file():
                    raise ValueError('DNA2Graph did not export its segmentation ROI archive')
                probe.update({'status': 'complete', 'boundary': group[0], 'linear': group[1],
                              'native_rejected_nonlinear': group[2], 'native_clean_nonlinear': group[3],
                              'nonlinear': group[2] + group[3], 'roi_archive': str(roi_archive)})
                save_json(manifest_path, probe)
                print(f"{name} | DNA2Graph: {probe['total_seconds']:.2f}s for {probe['nonlinear']} nonlinear candidates", flush=True)
            finally:
                export.Classifier = original_classifier
                for owner, method, original in originals:
                    setattr(owner, method, original)
                process.stdin.close()
                process.wait(timeout=20)


def fresh_candidates(probe):
    import struct
    from zipfile import ZipFile

    import tifffile

    from ..squiggle_pilot.roi import decode_walks, roi_bounds
    from .inputs import CONTEXT

    image = tifffile.memmap(probe['source'], mode='r')
    candidates = []
    with ZipFile(probe['roi_archive']) as archive:
        for member in archive.namelist():
            name = Path(member).stem
            if not name.startswith(('NON_LINEAR_CLEAN_', 'NON_LINEAR_REJECTED_')):
                continue
            data = archive.read(member)
            # This v2 exporter uses half-open bounding boxes. The shared decoder checks inclusive bounds.
            left, top, right, bottom = roi_bounds(data)
            normalized = data[:8] + struct.pack('>4H', top, left, bottom-1, right-1) + data[16:]
            paths, _ = decode_walks(normalized)
            y0, x0 = max(0, top-CONTEXT), max(0, left-CONTEXT)
            y1, x1 = min(image.shape[0], bottom+CONTEXT), min(image.shape[1], right+CONTEXT)
            candidates.append((name, paths, image[y0:y1, x0:x1], (y0, x0)))
    names = [entry[0] for entry in candidates]
    a = sum(name.startswith('NON_LINEAR_CLEAN_') for name in names)
    b = sum(name.startswith('NON_LINEAR_REJECTED_') for name in names)
    if (a, b) != (probe['native_clean_nonlinear'], probe['native_rejected_nonlinear']) or len(set(names)) != len(names):
        raise ValueError(f"ROI counts or identifiers differ for {probe['case_id']}")
    return candidates


def finished_cases(args):
    targets = args.case or CASES
    result = []
    for name in targets:
        path = args.work / name / 'upstream.json'
        if path.exists():
            value = load_json(path)
            if value['status'] == 'complete':
                result.append(value)
    if not result:
        raise RuntimeError('No completed native DNA2Graph runs were found')
    return result


def prepare_filter(args):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    from .binary_data import Cohort
    from .confirmed_retention_stitch_timing import ranks
    from .detail_data import DETAIL, WIDE_DETAIL, focus, window_image
    from .inputs import model_input
    from .matched_holdout_cost import ROUTES, measure
    from .v2_benchmark_inputs import activate
    from .v2_explore_graphs import graph_packet

    activate(args.upstream.resolve(strict=True))
    from dna2graph.core.classification.embeddings import enhanced_molecule_features

    cohort = Cohort(args.data / 'classification-pilot-staging')
    with threadpool_limits(limits=1):
        for job in finished_cases(args):
            sample, case = job['sample'], job['case_id']
            folder = args.work / case
            records = []
            for name in MODELS:
                classifier, reference = None, None
                if name in ROUTES:
                    model, gate, family = ROUTES[name]
                    origin = args.data / ('dna2graph-v2-comparison' if family == 'v2' else 'dna2graph-v2-exploration') / sample
                    classifier = joblib.load(origin / f'{model}.joblib')
                    with np.load(origin / f'{model}.npz', allow_pickle=False) as archive:
                        if archive['manifest_sha256'].item() != cohort.digest:
                            raise ValueError('Unexpected validation scores for gate')
                        reference = archive['validation']

                def cpu_pipeline():
                    fresh = fresh_candidates(job)
                    if classifier is not None:
                        x = (np.stack([graph_packet(paths)[3] for _, paths, _, _ in fresh]) if name == COMPACT else
                             np.stack([enhanced_molecule_features([p.astype(float) for p in paths])
                                       for _, paths, _, _ in fresh]).astype(np.float32))
                        graph = ranks(reference, classifier.predict_proba(x)[:, 1])
                        selected = np.flatnonzero(graph >= gate)
                    else:
                        graph, selected = np.zeros(len(fresh)), np.arange(len(fresh))
                    crops = np.empty((len(selected), 512, 512), dtype=np.uint8)
                    details = {k: np.empty((len(selected), 256, 256), dtype=np.uint8)
                               for k in ('tight', 'wide')} if name == IMAGE else {}
                    for j, i in enumerate(selected):
                        _, paths, image, origin = fresh[i]
                        crops[j] = model_input(image, 512)[0]
                        if details:
                            center = focus(paths, origin, image.shape)
                            for k, spec in (('tight', DETAIL), ('wide', WIDE_DETAIL)):
                                details[k][j] = window_image(image, origin, center, spec)[0]
                    return {'whole': crops, 'chosen': selected, 'rank': graph,
                            'ids': np.array([x[0] for x in fresh]), **details}

                arrays, median, low, high = measure(cpu_pipeline)
                np.savez(folder / f'{name}_filter_inputs.npz', manifest_sha256=cohort.digest, **arrays)
                records.append({'case_id': case, 'model': name, 'median_s': median, 'min_s': low, 'max_s': high,
                                'cnn_candidates': len(arrays['chosen'])})
                print(f"{case} | {name}: {median:.2f}s CPU for {job['nonlinear']} newly exported ROIs", flush=True)
            save_json(folder / 'filter_cpu.json', records)


def infer_filter(args):
    import numpy as np
    import torch

    from .binary_cnn import build, predict
    from .binary_data import Cohort
    from .binary_refine_gpu import baseline_name, load_model
    from .confirmed_retention_stitch_timing import ranks
    from .inputs import write_rows
    from .matched_holdout_cost import gpu_inputs, measure

    if not torch.cuda.is_available():
        raise RuntimeError('The follow-up CNN timing requires the local CUDA environment')
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cohort = Cohort(args.data / 'classification-pilot-staging')
    rules = {COMPACT: 'old_margin', IMAGE: 'real00', FULL: 'real05'}
    calibration = load_json(args.out / 'calibration.json')
    cutoffs = {(r['sample'], r['model'], r['rule']): r['cutoff'] for r in calibration['cutoffs']}
    for job in finished_cases(args):
        sample, case = job['sample'], job['case_id']
        folder = args.work / case
        trained = args.data / 'dna2graph-matched-holdouts' / sample
        reference = args.data / 'dna2graph-v2-comparison' / f'held_{sample}_resnet.npz'
        with np.load(reference, allow_pickle=False) as data:
            cnn_ref = data['validation']
        cnn, geometry = load_model(trained / baseline_name('multiscale') / 'model.pt', cohort, 'multiscale')
        spec = load_json(trained / 'grayscale_normalization.json')
        with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.StrDType]):
            weights = torch.load(reference.with_suffix('.pt'), map_location='cpu', weights_only=True)
        if (weights['manifest_sha256'], str(weights['held_sample'])) != (cohort.digest, sample):
            raise ValueError('ResNet checkpoint differs from the held-out model')
        resnet = build('resnet18', 'whole', pretrained=False)
        resnet.load_state_dict(weights['state_dict'])
        cpu = {row['model']: row for row in load_json(folder / 'filter_cpu.json')}
        results, recorded = [], []
        for name in MODELS:
            with np.load(folder / f'{name}_filter_inputs.npz', allow_pickle=False) as archive:
                if archive['manifest_sha256'].item() != cohort.digest:
                    raise ValueError('Unexpected input preprocessing manifest')
                images = {k: archive[k] for k in ('whole', 'tight', 'wide') if k in archive}
                ids, chosen, graph = (archive[k] for k in ('ids', 'chosen', 'rank'))
            if len(ids) != job['nonlinear'] or len(chosen) != cpu[name]['cnn_candidates']:
                raise ValueError('Mismatch in number of new candidates')
            if recorded:
                np.testing.assert_array_equal(ids, recorded)
            else:
                recorded = ids.tolist()
            ms = name == IMAGE
            normalize = spec if ms else weights
            local = np.arange(len(chosen))
            boundary = cutoffs[sample, name, rules[name]]

            def predict_selected():
                score = np.zeros(len(ids))
                if len(chosen):
                    inputs = gpu_inputs(images, local, geometry if ms else 'whole', normalize['mean'], normalize['std'])
                    prediction = predict(cnn if ms else resnet, inputs, local, geometry if ms else 'whole', 24 if ms else 64)
                    score[chosen] = prediction if ms else .8 * graph[chosen] + .2 * ranks(cnn_ref, prediction)
                return score > boundary

            selected, median, low, high = measure(predict_selected, torch.cuda.synchronize)
            baseline = job['total_seconds']
            added = cpu[name]['median_s'] + median
            results.append({'case_id': case, 'sample': sample, 'stitch': job['stitch'], 'width': job['width'],
                            'height': job['height'], 'baseline_workers': job['workers'], 'baseline_revision': job['revision'],
                            'nonlinear_candidates': job['nonlinear'], 'native_rejected_nonlinear': job['native_rejected_nonlinear'],
                            'native_clean_nonlinear': job['native_clean_nonlinear'], 'model': name,
                            'cnn_candidates': len(chosen), 'cutoff_rule': rules[name], 'flags_without_new_labels': int(selected.sum()),
                            'dna2graph_seconds': baseline, **job['stages_seconds'],
                            'filter_cpu_median_seconds': cpu[name]['median_s'], 'filter_cpu_min_seconds': cpu[name]['min_s'],
                            'filter_cpu_max_seconds': cpu[name]['max_s'], 'filter_gpu_median_seconds': median,
                            'filter_gpu_min_seconds': low, 'filter_gpu_max_seconds': high, 'filter_seconds': added,
                            'total_seconds': baseline + added, 'filter_share_of_total': added / (baseline + added),
                            'filter_overhead_relative_to_dna2graph': added / baseline, 'gpu': torch.cuda.get_device_name()})
            print(f'{case} | {name}: +{added:.2f}s ({added / (baseline + added):.2%} of combined time)', flush=True)
        save_json(folder / 'comparison.json', results)
    all_results = [row for name in CASES if (args.work / name / 'comparison.json').exists()
                   for row in load_json(args.work / name / 'comparison.json')]
    write_rows(args.out / 'upstream_runtime_comparison.csv', all_results)


def main():
    import multiprocessing as mp

    mp.freeze_support()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('upstream', 'native-classifier', 'prepare-filter', 'infer-filter'))
    cli.add_argument('--upstream', type=Path, required=True)
    cli.add_argument('--pinned', type=Path, default=Path('data/dna2graph-v2-model-env/Scripts/python.exe'))
    cli.add_argument('--data', type=Path, default=Path('data'))
    cli.add_argument('--work', type=Path, default=Path('data/dna2graph-upstream-runtime'))
    cli.add_argument('--out', type=Path, default=Path('output/dna2graph-threshold-followup'))
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--case', nargs='+', choices=CASES)
    args = cli.parse_args()
    stages = {'upstream': run_upstream, 'native-classifier': classifier_worker,
              'prepare-filter': prepare_filter, 'infer-filter': infer_filter}
    stages[args.stage](args)


if __name__ == '__main__':
    main()
