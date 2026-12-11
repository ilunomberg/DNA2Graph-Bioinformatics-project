"""Measure complete annotated TIFF workloads from existing ROIs on the local laptop."""

import argparse
import json
from pathlib import Path

import numpy as np

from .binary_data import Cohort, leave_sample_out
from .inputs import read_csv, write_json, write_rows
from .matched_holdout_cost import COMPACT, ROUTES, V2, gpu_inputs, measure, native_cases


MODELS = ('multiscale', COMPACT, V2)


def ranks(ref, scores):
    ordered = np.sort(ref)
    return (np.searchsorted(ordered, scores, 'left') + np.searchsorted(ordered, scores, 'right')) / (2 * len(ref))


def select_stitches(out):
    base = read_csv(out / 'baseline_by_stitch.csv')
    chosen = []
    for sample in sorted({r['sample'] for r in base}):
        rows = [r for r in base if r['sample'] == sample]
        largest = max(rows, key=lambda x: int(x['candidates']))
        eligible = [r for r in rows if r != largest and int(r['candidates']) >= 40 and int(r['real']) > 0]
        difficult = max(eligible, key=lambda x: float(x['original_false_per_real']))
        chosen.extend((largest, difficult))
    return chosen


def prepare(data, out, work, cohort, upstream):
    import joblib
    from threadpoolctl import threadpool_limits

    from .detail_data import DETAIL, WIDE_DETAIL, focus, window_image
    from .inputs import model_input
    from .v2_benchmark_inputs import activate
    from .v2_explore_graphs import graph_packet

    activate(upstream.resolve(strict=True))
    from dna2graph.core.classification.embeddings import enhanced_molecule_features

    cases = select_stitches(out)
    timer = work / 'stitch_timing'
    timer.mkdir(parents=True, exist_ok=True)
    held = dict(leave_sample_out(cohort))
    records = []
    with threadpool_limits(limits=1):
        for i, row in enumerate(cases, 1):
            sample = row['sample']
            indices = np.flatnonzero(cohort.parents == row['stitch'])
            assert len(indices) == int(row['candidates'])
            case_id = f'T{i:02d}'
            row['case_id'] = case_id
            for name in MODELS:
                graph, gate, classifier, ref, expected = None, None, None, None, None
                if name in ROUTES:
                    graph, gate, kind = ROUTES[name]
                    folder = data / ('dna2graph-v2-comparison' if kind == 'v2' else 'dna2graph-v2-exploration') / sample
                    classifier = joblib.load(folder / f'{graph}.joblib')
                    with np.load(folder / f'{graph}.npz', allow_pickle=False) as rec:
                        if rec['manifest_sha256'].item() != cohort.digest or not np.array_equal(rec['test_idx'], held[sample][2]):
                            raise ValueError('Timing classifier is from a different cohort')
                        ref = rec['validation']
                        expected = rec['test'][np.searchsorted(rec['test_idx'], indices)]

                def cpu_pipeline():
                    native = native_cases(cohort, indices)
                    if classifier is not None:
                        features = (np.stack([graph_packet(paths)[3] for paths, _, _ in native]) if name == COMPACT else
                                    np.stack([enhanced_molecule_features([p.astype(float) for p in paths])
                                              for paths, _, _ in native]).astype(np.float32))
                        scores = classifier.predict_proba(features)[:, 1]
                        g_rank = ranks(ref, scores)
                        selected = np.flatnonzero(g_rank >= gate)
                    else:
                        scores, g_rank = np.zeros(len(native)), np.zeros(len(native))
                        selected = np.arange(len(native))
                    crop = np.empty((len(selected), 512, 512), dtype=np.uint8)
                    detail = {k: np.empty((len(selected), 256, 256), dtype=np.uint8) for k in ('tight', 'wide')} if classifier is None else {}
                    for j, k in enumerate(selected):
                        paths, pixels, origin = native[k]
                        crop[j] = model_input(pixels, 512)[0]
                        if detail:
                            center = focus(paths, origin, pixels.shape)
                            for key, spec in (('tight', DETAIL), ('wide', WIDE_DETAIL)):
                                detail[key][j] = window_image(pixels, origin, center, spec)[0]
                    return scores, {'whole': crop, 'chosen': selected, 'rank': g_rank, **detail}

                (scores, staged), median, lo, hi = measure(cpu_pipeline)
                if classifier is not None:
                    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
                np.savez(timer / f'{case_id}_{name}.npz', manifest_sha256=cohort.digest, indices=indices, **staged)
                records.append({'case_id': case_id, 'model': name, 'stage': 'from_tiff_to_model_inputs',
                                'candidates': len(indices), 'cnn_candidates': len(staged['chosen']),
                                'median_s': median, 'min_s': lo, 'max_s': hi})
                print(f'{case_id} {sample} | {name}: {median:.2f}s CPU for {len(indices)} candidates', flush=True)
    write_json(timer / 'cases.json', cases)
    write_rows(out / 'stitch_timing_cpu.csv', records)


def infer(data, out, work, cohort):
    import torch

    from .binary_cnn import build, predict
    from .binary_refine_gpu import baseline_name, load_model

    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU was found')
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    timer = work / 'stitch_timing'
    sites = json.loads((timer / 'cases.json').read_text(encoding='utf-8'))
    lock = json.loads((out / 'calibration.json').read_text(encoding='utf-8'))
    cutoffs = {(r['sample'], r['model'], r['rule']): r['cutoff'] for r in lock['cutoffs']}
    records = []
    for sample in sorted({r['sample'] for r in sites}):
        folder = data / 'dna2graph-matched-holdouts' / sample
        validation = data / 'dna2graph-v2-comparison' / f'held_{sample}_resnet.npz'
        with np.load(validation, allow_pickle=False) as cache:
            cnn_ref = cache['validation']
        network, geometry = load_model(folder / baseline_name('multiscale') / 'model.pt', cohort, 'multiscale')
        norm = json.loads((folder / 'grayscale_normalization.json').read_text(encoding='utf-8'))
        path = validation.with_suffix('.pt')
        with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.StrDType]):
            weights = torch.load(path, map_location='cpu', weights_only=True)
        if (weights['manifest_sha256'], str(weights['held_sample'])) != (cohort.digest, sample):
            raise ValueError('Unexpected ResNet checkpoint')
        resnet = build('resnet18', 'whole', pretrained=False)
        resnet.load_state_dict(weights['state_dict'])
        with np.load(work / 'decisions.npz', allow_pickle=False) as decisions:
            rules = decisions['rules'].tolist()
            for row in (r for r in sites if r['sample'] == sample):
                case_id = row['case_id']
                for name in MODELS:
                    with np.load(timer / f'{case_id}_{name}.npz', allow_pickle=False) as archive:
                        if archive['manifest_sha256'].item() != cohort.digest:
                            raise ValueError('Unexpected dataset in staged timing arrays')
                        arrays = {k: archive[k] for k in ('whole', 'tight', 'wide') if k in archive}
                        indices, chosen, graph = (archive[k] for k in ('indices', 'chosen', 'rank'))
                    n = len(chosen)
                    ms = name == 'multiscale'
                    means = norm if ms else weights
                    local = np.arange(n)

                    def image_pipeline():
                        if not n:
                            return np.zeros(len(indices))
                        inp = gpu_inputs(arrays, local, geometry if ms else 'whole', means['mean'], means['std'])
                        raw = predict(network if ms else resnet, inp, local, geometry if ms else 'whole', 24 if ms else 64)
                        if ms:
                            return raw
                        score = np.zeros(len(indices))
                        score[chosen] = .8 * graph[chosen] + .2 * ranks(cnn_ref, raw)
                        return score

                    result, median, lo, hi = measure(image_pipeline, torch.cuda.synchronize)
                    changes = {r: int(np.count_nonzero((result > cutoffs[sample, name, r]) != decisions[name][j, indices]))
                               for j, r in enumerate(rules)}
                    records.append({'case_id': case_id, 'model': name, 'stage': 'transfer_and_image_score',
                                    'candidates': len(indices), 'cnn_candidates': n, 'median_s': median, 'min_s': lo,
                                    'max_s': hi, 'max_decision_changes_at_one_cutoff': max(changes.values())})
                    print(f'{case_id} {sample} | {name}: {median:.2f}s GPU, {n} crops', flush=True)
        del network, resnet
    write_rows(out / 'stitch_timing_gpu.csv', records)
    summarize(out, sites, torch.cuda.get_device_name())


def summarize(out, sites, gpu_name):
    keys = ('case_id', 'model')
    phases = [{tuple(r[k] for k in keys): r for r in read_csv(out / f'stitch_timing_{part}.csv')} for part in ('cpu', 'gpu')]
    rows = []
    for site in sites:
        for name in MODELS:
            a, b = [m[site['case_id'], name] for m in phases]
            assert (a['candidates'], a['cnn_candidates']) == (b['candidates'], b['cnn_candidates'])
            rows.append({'case_id': site['case_id'], 'stitch': site['stitch'], 'sample': site['sample'], 'model': name,
                         'candidates': site['candidates'], 'original_false_per_real': site['original_false_per_real'],
                         'cnn_candidates': a['cnn_candidates'], 'cpu_median_seconds': a['median_s'], 'gpu_median_seconds': b['median_s'],
                         'combined_median_seconds': float(a['median_s']) + float(b['median_s']),
                         'max_decision_changes_at_one_cutoff': b['max_decision_changes_at_one_cutoff'], 'gpu': gpu_name})
    write_rows(out / 'stitch_timing.csv', rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'infer'))
    cli.add_argument('--upstream', type=Path)
    cli.add_argument('--data', type=Path, default=Path('data'))
    cli.add_argument('--out', type=Path, default=Path('output/dna2graph-threshold-followup'))
    cli.add_argument('--work', type=Path, default=Path('data/dna2graph-threshold-followup'))
    args = cli.parse_args()
    cohort = Cohort(args.data / 'classification-pilot-staging')
    if args.stage == 'prepare':
        if not args.upstream:
            cli.error('Provide the checked DNA2Graph v2 folder via --upstream')
        prepare(args.data, args.out, args.work, cohort, args.upstream)
    else:
        infer(args.data, args.out, args.work, cohort)


if __name__ == '__main__':
    main()
