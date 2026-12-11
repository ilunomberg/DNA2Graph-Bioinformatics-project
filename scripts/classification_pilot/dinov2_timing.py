"""Benchmark annotated TIFF replay and join previously measured DNA2Graph times."""

import argparse
import json
from pathlib import Path

import numpy as np

from .binary_data import Cohort
from .dinov2_config import ADAPTED, BATCH, FEATURES, VIEWS
from .inputs import read_csv, write_rows
from .matched_holdout_cost import measure, native_cases


WORK = Path('data/dna2graph-dinov2')
OUT = Path('output/dna2graph-dinov2')
BASELINE = Path('output/dna2graph-threshold-followup')
CASE_FILE = Path('data/dna2graph-threshold-followup/stitch_timing/cases.json')
CACHE_FILES = {'whole': 'crops_512.npy', 'tight': 'details_256.npy', 'wide': 'details_wide_256.npy',
               'mask': 'masks_512_packed.npy'}
MODELS = {**FEATURES, ADAPTED: FEATURES['whole_trace_tight']}


def cases():
    return json.loads(CASE_FILE.read_text(encoding='utf-8'))


def cpu_timing(work, cohort):
    from threadpoolctl import threadpool_limits

    from .detail_data import DETAIL, WIDE_DETAIL, focus, window_image
    from .inputs import model_input
    from .mask_data import trace_pixels

    folder = Path('data/classification-crop-cache')
    caches = {name: np.load(folder / file, mmap_mode='r', allow_pickle=False) for name, file in CACHE_FILES.items()}
    transforms = read_csv(cohort.pilot / 'transforms.csv')
    if any(t['key'] != row['key'] for t, row in zip(transforms, cohort.rows, strict=True)):
        raise ValueError('Timing masks would be out of order')
    records = []
    with threadpool_limits(limits=1):
        for case in cases():
            code = case['case_id']
            ids = np.flatnonzero(cohort.parents == case['stitch'])
            if len(ids) != int(case['candidates']):
                raise ValueError(f'Timing candidate count changed for {code}')

            def timed(name, callback):
                value, median, low, high = measure(callback)
                records.append({'case_id': code, 'stage': name, 'median_s': median, 'min_s': low, 'max_s': high})
                return value

            native = timed('tiff_roi_read', lambda: native_cases(cohort, ids))
            whole = timed('whole', lambda: np.stack([model_input(img, 512)[0] for _, img, _ in native]))
            mask = timed('mask', lambda: np.stack([np.packbits(trace_pixels(paths, origin, img.shape, transforms[i], 512), axis=-1)
                                                  for (paths, img, origin), i in zip(native, ids, strict=True)]))
            centers = timed('focus', lambda: [focus(paths, origin, img.shape) for paths, img, origin in native])

            def detail(spec):
                return np.stack([window_image(img, origin, center, spec)[0] for (_, img, origin), center in zip(native, centers, strict=True)])

            arrays = {'whole': whole, 'mask': mask, 'tight': timed('tight', lambda: detail(DETAIL)),
                      'wide': timed('wide', lambda: detail(WIDE_DETAIL))}
            for name, arr in arrays.items():
                np.testing.assert_array_equal(arr, caches[name][ids])
            np.savez(work / f'{code}_timing_inputs.npz', manifest_sha256=cohort.digest, indices=ids, **arrays)
            print(f'{code}: raw inputs match training caches for all {len(ids)} candidates', flush=True)
    write_rows(work / 'cpu_timing.csv', records)


def graph_timing(work, cohort):
    from threadpoolctl import threadpool_limits

    from .v2_explore_graphs import graph_packet

    with np.load(Path('data/dna2graph-v2-exploration/walk_graphs.npz'), allow_pickle=False) as archive:
        if archive['manifest_sha256'].item() != cohort.digest:
            raise ValueError('Compact graph descriptors are from a different cohort')
        cached = archive['summaries']
    records = []
    with threadpool_limits(limits=1):
        for case in cases():
            code = case['case_id']
            with np.load(work / f'{code}_timing_inputs.npz', allow_pickle=False) as archive:
                if archive['manifest_sha256'].item() != cohort.digest:
                    raise ValueError(f'Raw TIFF input mismatch on {code}')
                ids = archive['indices']
            native = native_cases(cohort, ids)
            features, median, low, high = measure(lambda: np.stack([graph_packet(paths)[3] for paths, _, _ in native]))
            np.testing.assert_array_equal(features, cached[ids])
            np.save(work / f'{code}_graph_inputs.npy', features)
            records.append({'case_id': code, 'stage': 'compact_graph', 'median_s': median, 'min_s': low, 'max_s': high})
            print(f'{code}: compact graph descriptors match the cached training inputs', flush=True)
    write_rows(work / 'graph_timing.csv', records)


def gpu_timing(work, cohort):
    import torch

    from .dinov2_experiment import TwoViewTail, load_encoder, pixels, pooled, prefix, suffix, trace_selection

    model = load_encoder(work)
    coefs, tails, records = {}, {}, []
    calibration = json.loads((OUT / 'calibration.json').read_text(encoding='utf-8'))
    if calibration['manifest_sha256'] != cohort.digest:
        raise ValueError('Timing thresholds are from a different cohort')
    cutoffs = {(r['sample'], r['model']): r['cutoff'] for r in calibration['cutoffs'] if r['rule'] == 'real00'}
    for case in cases():
        code, sample = case['case_id'], case['sample']
        folder = work / sample
        with np.load(work / f'{code}_timing_inputs.npz', allow_pickle=False) as archive:
            if archive['manifest_sha256'].item() != cohort.digest:
                raise ValueError(f'Raw TIFF input mismatch on {code}')
            ids = archive['indices']
            arr = {key: archive[key] for key in CACHE_FILES}
        graph = np.load(work / f'{code}_graph_inputs.npy', allow_pickle=False)
        if sample not in tails:
            with np.load(folder / 'whole_trace_tight.npz', allow_pickle=False) as linear:
                tail = TwoViewTail(model, linear).eval()
            tail.load_state_dict(torch.load(folder / f'{ADAPTED}.pt', weights_only=True))
            tails[sample] = tail
            for name in FEATURES:
                with np.load(folder / f'{name}.npz', allow_pickle=False) as linear:
                    coefs[sample, name] = (torch.as_tensor(linear['coef'].T, dtype=torch.float32, device='cuda'),
                                           torch.as_tensor(linear['intercept'], dtype=torch.float32, device='cuda'))

        slices = [slice(start, min(start + BATCH, len(ids))) for start in range(0, len(ids), BATCH)]

        def timed(callback):
            @torch.inference_mode()
            def execute():
                with torch.autocast('cuda', torch.float16):
                    return callback()

            value, median, _, _ = measure(execute, torch.cuda.synchronize)
            return value, median

        features, hidden, selected = {}, {}, {}
        prefix_s, suffix_s, selection_s, pooling_s = {}, {}, {}, {}

        def finish(part):
            tokens = [suffix(model, batch) for batch in part]
            return tokens, [pooled(batch, None)[0].contiguous() for batch in tokens]

        for view, (source, side) in VIEWS.items():
            part, prefix_s[view] = timed(lambda: [prefix(model, pixels(arr[source][sl], side)) for sl in slices])
            (tokens, features[f'{view}_cls']), suffix_s[view] = timed(lambda: finish(part))
            if source == 'whole':
                mask, selection_s[view] = timed(lambda: [trace_selection(arr['mask'][sl], side) for sl in slices])
                features[f'{view}_trace'], pooling_s[view] = timed(
                    lambda: [pooled(x, m)[1] for x, m in zip(tokens, mask, strict=True)])
                if view == 'whole':
                    selected[view] = mask
            if view in ('whole', 'tight'):
                hidden[view] = part
            del part, tokens

        for name, keys in MODELS.items():
            requested = [view for view in VIEWS if f'{view}_cls' in keys]
            trace = [view for view in requested if f'{view}_trace' in keys]
            encoding = sum(prefix_s[view] for view in requested)
            trace_seconds = sum(selection_s[view] for view in trace)
            threshold = cutoffs[sample, name]

            def replay():
                if name == ADAPTED:
                    logits = [tails[sample](*batch) for batch in zip(hidden['whole'], hidden['tight'], selected['whole'], strict=True)]
                else:
                    groups = [features[key] if key != 'compact_graph' else
                              [torch.as_tensor(graph[sl], device='cuda') for sl in slices] for key in keys]
                    w, b = coefs[sample, name]
                    with torch.autocast('cuda', enabled=False):
                        logits = [(torch.cat(group, dim=1) @ w + b).flatten() for group in zip(*groups, strict=True)]
                scores = torch.cat(logits).sigmoid()
                return scores.cpu().numpy(), (scores > threshold).cpu().numpy()

            (scores, flags), decision_seconds = timed(replay)
            if name != ADAPTED:
                encoding += sum(suffix_s[view] for view in requested)
                trace_seconds += sum(pooling_s[view] for view in trace)
            median = encoding + trace_seconds + decision_seconds
            with np.load(folder / f'{name}.npz', allow_pickle=False) as archive:
                held_ids = archive['test_idx']
                positions = np.searchsorted(held_ids, ids)
                np.testing.assert_array_equal(held_ids[positions], ids)
                expected = archive['test'][positions]
            np.testing.assert_allclose(scores, expected, atol=.006, rtol=0)
            records.append({'case_id': code, 'model': name, 'median_s': median, 'gpu_encoder_s': encoding,
                            'gpu_trace_s': trace_seconds, 'gpu_score_s': decision_seconds, 'candidates': len(ids),
                            'repeats': 3, 'gpu': torch.cuda.get_device_name(),
                            'max_score_drift': float(np.abs(scores-expected).max()),
                            'replay_decision_differences': int(np.count_nonzero(flags != (expected > threshold)))})
            print(f'{code} | {name}: {median:.3f}s GPU stage for {len(ids)} candidates', flush=True)
        write_rows(work / 'gpu_timing.csv', records)


def summarize(work, out, models=MODELS, preparation_work=None):
    case_map = {r['case_id']: r for r in cases()}
    prior = {r['case_id']: r for r in read_csv(BASELINE / 'upstream_runtime_comparison.csv') if r['model'] == 'multiscale'}
    annotated = {(r['case_id'], r['model']): r for r in read_csv(BASELINE / 'stitch_timing.csv')}
    preparation_work = preparation_work or work
    cpu = {(r['case_id'], r['stage']): float(r['median_s']) for filename in ('cpu_timing.csv', 'graph_timing.csv')
           for r in read_csv(preparation_work / filename)}
    rows = []
    for gpu in read_csv(work / 'gpu_timing.csv'):
        code, name = gpu['case_id'], gpu['model']
        case = case_map[code]
        upstream = prior.get(code)
        if upstream and upstream['stitch'] != case['stitch']:
            raise ValueError(f'Cannot join upstream time to a different TIFF for {code}')
        base = float(upstream['dna2graph_seconds']) if upstream else None
        keys = models[name]
        cpu_stages = ['tiff_roi_read', 'whole']
        if any(key.endswith('_trace') for key in keys):
            cpu_stages.append('mask')
        if 'tight_cls' in keys:
            cpu_stages.extend(('focus', 'tight'))
        if 'wide_cls' in keys:
            cpu_stages.append('wide')
        if 'compact_graph' in keys:
            cpu_stages.append('compact_graph')
        preparation = sum(cpu[code, stage] for stage in cpu_stages)
        elapsed = preparation + float(gpu['median_s'])
        rows.append({'case_id': code, 'sample': case['sample'], 'stitch': case['stitch'], 'model': name,
                     'annotated_candidates': int(case['candidates']), 'cpu_input_seconds': preparation,
                     'gpu_scoring_seconds': float(gpu['median_s']), 'filter_seconds': elapsed,
                     'gpu_encoder_seconds': float(gpu['gpu_encoder_s']), 'gpu_trace_seconds': float(gpu['gpu_trace_s']),
                     'gpu_decision_seconds': float(gpu['gpu_score_s']),
                     'prior_efficientnet_annotated_seconds': float(annotated[code, 'multiscale']['combined_median_seconds']),
                     'prior_dna2graph_seconds': base, 'prior_upstream_candidates': upstream['nonlinear_candidates'] if upstream else None,
                     'estimated_total_seconds': base + elapsed if base else None,
                     'estimated_filter_overhead': elapsed / base if base else None,
                     'estimated_filter_share_of_total': elapsed / (base + elapsed) if base else None,
                     'replay_decision_differences': gpu['replay_decision_differences'], 'gpu': gpu['gpu']})
    if len(rows) != len(models) * len(case_map):
        raise ValueError('The TIFF latency comparison is incomplete')
    write_rows(out / 'timing_by_tiff.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cpu', 'graph', 'summarize'))
    args = parser.parse_args()
    if args.stage == 'cpu':
        cpu_timing(WORK, Cohort(Path('data/classification-pilot-staging')))
    elif args.stage == 'graph':
        graph_timing(WORK, Cohort(Path('data/classification-pilot-staging')))
    else:
        summarize(WORK, OUT)


if __name__ == '__main__':
    main()
