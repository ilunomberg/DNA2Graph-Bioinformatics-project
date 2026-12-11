"""Measure classifier cost on the same stratified slice of the sample holdouts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from .binary_data import Cohort, SEED, leave_sample_out
from .inputs import write_rows


V2 = 'v2_refit__cnn20__route010'
COMPACT = 'compact_graph__cnn20__route025'
ROUTES = {V2: ('v2_refit', .90, 'v2'), COMPACT: ('compact_graph', .75, 'compact')}
SAMPLE_SIZE = 1536
REPEATS = 3


def benchmark_cases(data, cohort):
    groups = []
    rng = np.random.default_rng(SEED)
    for sample, split in leave_sample_out(cohort):
        _, val, test = split
        masks = []
        for graph, gate, source in ROUTES.values():
            folder = 'dna2graph-v2-comparison' if source == 'v2' else 'dna2graph-v2-exploration'
            path = data / folder / sample / f'{graph}.npz'
            with np.load(path, allow_pickle=False) as scores:
                if (scores['manifest_sha256'].item() != cohort.digest or not np.array_equal(scores['validation_idx'], val)
                        or not np.array_equal(scores['test_idx'], test)):
                    raise ValueError(f'Unaligned graph scores in {path}')
                ref, values = np.sort(scores['validation']), scores['test']
            rank = (np.searchsorted(ref, values, 'left') + np.searchsorted(ref, values, 'right')) / (2 * len(ref))
            masks.append(rank >= gate)
        strata = masks[0].astype(int) + masks[1].astype(int) * 2
        for stratum in range(4):
            group = np.flatnonzero(strata == stratum)
            groups.append((str(sample), split, group, masks))
    quotas = np.array([len(group) for _, _, group, _ in groups]) * SAMPLE_SIZE / len(cohort.rows)
    take = quotas.astype(int)
    take[np.argsort(-(quotas-take))[:SAMPLE_SIZE-int(take.sum())]] += 1
    cases = defaultdict(list)
    for size, (sample, split, group, masks) in zip(take, groups, strict=True):
        chosen = rng.choice(group, size=size, replace=False)
        cases[sample].append((split, chosen, masks))
    for sample, rows in cases.items():
        split, _, masks = rows[0]
        positions = np.sort(np.concatenate([picked for _, picked, _ in rows]))
        yield sample, split, positions, {name: mask[positions] for name, mask in zip(ROUTES, masks, strict=True)}


def measure(callback, sync=lambda: None):
    result = callback()
    runs = []
    for _ in range(REPEATS):
        sync()
        before = time.perf_counter()
        result = callback()
        sync()
        runs.append(time.perf_counter() - before)
    return result, float(np.median(runs)), min(runs), max(runs)


class CacheSubset:
    def __init__(self, source, indices):
        self.source, self.indices = source, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, interval):
        return self.source[self.indices[interval]]


def gpu_inputs(caches, indices, geometry, mean, std):
    from .binary_cnn import ImageInputs

    inputs = object.__new__(ImageInputs)
    inputs.mean, inputs.std = mean, std
    inputs.whole = inputs.mask = inputs.details = None
    if geometry == 'mask':
        inputs.mask = inputs.resize(CacheSubset(caches['mask'], indices), 256, mask=True)
    else:
        side = 512 if geometry == 'multiscale' else 256
        inputs.whole = inputs.resize(CacheSubset(caches['whole'], indices), side)
        if geometry == 'multiscale':
            inputs.details = tuple(inputs.resize(CacheSubset(caches[view], indices), 256) for view in ('tight', 'wide'))
    return inputs


def gpu_timings(data, work, cohort):
    import torch

    from . import binary_refine_gpu as gpu
    from .binary_cnn import build, predict

    if not torch.cuda.is_available():
        raise RuntimeError('The comparison uses the same CUDA GPU as the model fits')
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cache = data / 'classification-crop-cache'
    names = {'whole': 'crops_512.npy', 'mask': 'masks_512_packed.npy', 'tight': 'details_256.npy', 'wide': 'details_wide_256.npy'}
    caches = {key: np.load(cache / filename, mmap_mode='r', allow_pickle=False) for key, filename in names.items()}
    records = []
    for sample, split, positions, routes in benchmark_cases(data, cohort):
        case_indices = split[2][positions]
        folder = work / sample

        def time_call(name, stage, n, callback):
            value, median, lo, hi = measure(callback, torch.cuda.synchronize)
            records.append(dict(sample=sample, model=name, stage=stage, candidates=n, median_seconds=median,
                                min_seconds=lo, max_seconds=hi, repeats=REPEATS, device=torch.cuda.get_device_name()))
            print(f'{sample} | {name} | {stage}: {median:.3f}s for {n} candidates', flush=True)
            return value

        spec = json.loads((folder / 'grayscale_normalization.json').read_text(encoding='utf-8'))
        for family, members in {'multiscale': ('multiscale', 'multiscale_readout'),
                                'mask': ('mask', 'mask_ft_inverse', 'mask_ft_focal_rot')}.items():
            inp = time_call(family, 'input_transfer', len(positions),
                            lambda: gpu_inputs(caches, case_indices, family, spec['mean'], spec['std']))
            local = np.arange(len(positions))
            base = gpu.baseline_name(family)
            for name in members:
                checkpoint = folder / (base if name in ('mask', 'multiscale', 'multiscale_readout') else name.removesuffix('_rot')) / 'model.pt'
                network, kind = gpu.load_model(checkpoint, cohort, family)
                batch = gpu.RECIPES[family]['batch']
                if name in ('multiscale_readout', 'mask_ft_focal_rot'):
                    time_call(name, 'cnn', len(positions), lambda: gpu.infer(network, inp, kind, local, batch, (0, 1, 2, 3),
                                                                            features=name == 'multiscale_readout'))
                else:
                    time_call(name, 'cnn', len(positions), lambda: predict(network, inp, local, kind, batch))
                del network
            del inp
        path = data / 'dna2graph-v2-comparison' / f'held_{sample}_resnet.pt'
        with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.StrDType]):
            bundle = torch.load(path, map_location='cpu', weights_only=True)
        if (bundle['manifest_sha256'], str(bundle['held_sample'])) != (cohort.digest, sample):
            raise ValueError(f'Unexpected ResNet checkpoint for {sample}')
        network = build('resnet18', 'whole', pretrained=False)
        network.load_state_dict(bundle['state_dict'])
        for name, route in routes.items():
            indices = case_indices[route]
            inp = time_call(name, 'input_transfer', len(indices),
                            lambda: gpu_inputs(caches, indices, 'whole', bundle['mean'], bundle['std']))
            time_call(name, 'cnn', len(indices), lambda: predict(network, inp, np.arange(len(indices)), 'whole', 64))
            del inp
        del network
    return records


def native_cases(cohort, indices):
    from zipfile import ZipFile

    import tifffile

    from ..squiggle_pilot.roi import decode_walks
    from .prepare import read_native

    sources = defaultdict(list)
    for pos, index in enumerate(indices):
        row = cohort.rows[index]
        sources[row['tiff'], row['archive']].append((pos, row))
    cases = [None] * len(indices)
    for (tiff, archive), rows in sources.items():
        pixels = tifffile.memmap(tiff, mode='r')
        with ZipFile(archive) as traced:
            for pos, row in rows:
                walks, _ = decode_walks(traced.read(row['member']))
                origin = (int(row['crop_y0']), int(row['crop_x0']))
                cases[pos] = (walks, read_native(row, pixels), origin)
    return cases


def cpu_timings(data, cohort, upstream):
    import os

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    from .binary_data import fit_sample
    from .binary_refine_fit import fit_boost, head_scores, load_embeddings
    from .binary_refine_results import fused, load_json
    from .binary_results import load_score_file, percentile
    from .binary_study import fit_estimator
    from .detail_data import DETAIL, WIDE_DETAIL, focus, window_image
    from .graph_features import ridge_profiles, walk_geometry
    from .inputs import model_input, read_csv
    from .mask_data import trace_pixels
    from .matched_holdout_results import GPU_SCORES, HEADS, ORIGINALS, folds
    from .v2_benchmark import matrices
    from .v2_benchmark_inputs import activate
    from .v2_explore_data import load_cache
    from .v2_explore_graphs import graph_packet

    activate(upstream.resolve(strict=True))
    from dna2graph.core.classification.embeddings import enhanced_molecule_features

    previous = data / 'dna2graph-v2-comparison'
    explore = data / 'dna2graph-v2-exploration'
    work = data / 'dna2graph-matched-holdouts'
    refinement = data / 'classification-binary-refinement'
    feature_sets = matrices(data, previous, cohort)
    compact = load_cache(explore, cohort)['summaries']
    transforms = read_csv(cohort.pilot / 'transforms.csv')
    cache = data / 'classification-crop-cache'
    pixels = {name: np.load(cache / (name + '.npy'), mmap_mode='r', allow_pickle=False)
              for name in ('crops_512', 'details_256', 'details_wide_256', 'masks_512_packed')}
    if any(t['key'] != row['key'] for t, row in zip(transforms, cohort.rows, strict=True)):
        raise ValueError('Trace mask transforms are out of order')
    archived = load_json(refinement / 'locked_refinement.json')['recipes']
    recipes = {name: archived[name] for name in ORIGINALS}
    ref = recipes['ensemble_1962']
    recipes['ensemble_1962_v2_swap'] = {**ref, 'members': ['v2_gray_boost_55', *ref['members'][1:]]}
    tuning = load_json(refinement / 'boost_search_plan.json')['trials']
    split_by_name = dict(folds(cohort))
    records = []

    def timed(sample, model, stage, n, callback):
        result, median, lo, hi = measure(callback)
        records.append(dict(sample=sample, model=model, stage=stage, candidates=n, median_seconds=median,
                            min_seconds=lo, max_seconds=hi, repeats=REPEATS,
                            device=os.environ.get('PROCESSOR_IDENTIFIER', 'CPU') + ' (1 thread)'))
        print(f'{sample} | {model} | {stage}: {median:.3f}s for {n} candidates', flush=True)
        return result

    def our_features(cases):
        results = []
        for paths, native, origin in cases:
            graph, lengths, junctions, cycles = walk_geometry(paths)
            results.append({**graph, **ridge_profiles(paths, native, np.asarray(origin), lengths, junctions, cycles)})
        return results

    def scale_views(cases):
        for paths, native, origin in cases:
            model_input(native, 512)
            center = focus(paths, origin, native.shape)
            for spec in (DETAIL, WIDE_DETAIL):
                window_image(native, origin, center, spec)

    with threadpool_limits(limits=1):
        for sample, (train, validation, test), positions, routes in benchmark_cases(data, cohort):
            selected = test[positions]
            cases = native_cases(cohort, selected)
            n = len(selected)
            paths, native, origin = cases[0]
            k = selected[0]
            center = focus(paths, origin, native.shape)
            np.testing.assert_array_equal(model_input(native, 512)[0], pixels['crops_512'][k])
            for name, spec in (('details_256', DETAIL), ('details_wide_256', WIDE_DETAIL)):
                np.testing.assert_array_equal(window_image(native, origin, center, spec)[0], pixels[name][k])
            raster = trace_pixels(paths, origin, native.shape, transforms[k], 512)
            np.testing.assert_array_equal(np.packbits(raster, axis=-1), pixels['masks_512_packed'][k])

            # Time builders without retaining the images. The GPU measurements use their byte-equivalent caches.
            timed(sample, 'our_graph_gray', 'graph_features', n, lambda: our_features(cases))
            v2_features = timed(sample, 'v2', 'graph_features', n, lambda: np.stack([
                enhanced_molecule_features([p.astype(float) for p in paths]) for paths, _, _ in cases]).astype(np.float32))
            compact_features = timed(sample, 'compact', 'graph_features', n,
                                     lambda: np.stack([graph_packet(paths)[3] for paths, _, _ in cases]))
            np.testing.assert_array_equal(v2_features, feature_sets['v2_refit'][selected])
            np.testing.assert_array_equal(compact_features, compact[selected])
            timed(sample, 'multiscale', 'image_build', n, lambda: scale_views(cases))

            def masks():
                for (paths, raw, origin), index in zip(cases, selected, strict=True):
                    trace_pixels(paths, origin, raw.shape, transforms[index], 512)
            timed(sample, 'mask', 'image_build', n, masks)
            for name, mask in routes.items():
                inputs = [cases[i][1] for i in np.flatnonzero(mask)]
                timed(sample, name, 'image_build', len(inputs), lambda: [model_input(native, 512) for native in inputs])

            folder = work / sample
            split = split_by_name[sample]
            y, codes = cohort.y[train], cohort.codes[train]
            ours = feature_sets['ours_graph_gray']
            fit, _ = fit_estimator(('histgb', 'combined', 'oversample'), ours[train], codes, y, SEED)
            tree_models = {'boost': (fit, ours)}
            for name, base, field in (('boost_15', 'boost_15', 'ours_graph_gray'), ('boost_55', 'boost_55', 'ours_graph_gray'),
                                      ('v2_gray_boost_55', 'boost_55', 'v2_graph_gray')):
                x, settings = feature_sets[field], tuning[base]
                tree_models[name] = (fit_boost(x[train], codes, y, settings['balance'], settings['settings'], SEED), x)

            heads = {}
            train_emb, source = load_embeddings(folder, 'multiscale', 'train', split)
            held_emb, fingerprint = load_embeddings(folder, 'multiscale', 'test', split)
            if source != fingerprint:
                raise ValueError(f'Unaligned embeddings for {sample}')
            x = train_emb.reshape(-1, train_emb.shape[2])
            scaler = StandardScaler().fit(x)
            x = scaler.transform(x)
            stack = held_emb[positions]
            embeddings = stack.reshape(-1, stack.shape[2])
            for name, balance in HEADS.items():
                _, weights = fit_sample(codes, balance, np.random.default_rng(SEED))
                model = LogisticRegression(C=.0001, max_iter=500, tol=.0001).fit(
                    x, np.repeat(y, train_emb.shape[1]), sample_weight=np.repeat(weights, train_emb.shape[1]))
                heads[name] = model
            del held_emb, train_emb, x

            known = {**GPU_SCORES, **{m: m for m in (*HEADS, *tree_models)}}
            for name, recipe in recipes.items():
                ref, target = [{m: load_score_file(folder / known[m] / f'{part}.npz', split, part)
                                for m in recipe['members']} for part in ('validation', 'test')]
                held = {m: scores[positions] for m, scores in target.items()}
                tree = next(m for m in recipe['members'] if m in tree_models)
                model, x = tree_models[tree]
                cases_x = x[selected]
                head = next((m for m in recipe['members'] if m in heads), None)

                def cpu_scores():
                    current = {**held, tree: model.predict_proba(cases_x)[:, 1]}
                    if head:
                        current[head] = head_scores(heads[head], scaler.transform(embeddings), stack.shape[:2])
                    return fused(ref, current, recipe)

                scored = timed(sample, name, 'cpu_score', n, cpu_scores)
                np.testing.assert_allclose(scored, fused(ref, held, recipe), atol=1e-12, rtol=0)
            for name, source, graph, x in ((V2, previous, 'v2_refit', v2_features),
                                           (COMPACT, explore, 'compact_graph', compact_features),
                                           ('v2_sample_weighted', explore, 'v2_sample_weighted', v2_features)):
                model = joblib.load(source / sample / f'{graph}.joblib')
                with np.load(source / sample / f'{graph}.npz', allow_pickle=False) as stored:
                    graph_val, graph_test = stored['validation'], stored['test'][positions]
                with np.load(previous / f'held_{sample}_resnet.npz', allow_pickle=False) as stored:
                    cnn_val, cnn_test = stored['validation'], stored['test'][positions]
                gate = ROUTES[name][1] if name in ROUTES else None

                def cpu_scores():
                    scores = model.predict_proba(x)[:, 1]
                    if gate is None:
                        return scores
                    ranks = percentile(graph_val, scores)
                    selected = ranks >= gate
                    image = percentile(cnn_val, cnn_test[selected])
                    ranks[selected] = .8 * ranks[selected] + .2 * image
                    ranks[~selected] = 0
                    return ranks

                scored = timed(sample, name, 'cpu_score', n, cpu_scores)
                if gate is not None:
                    reference = percentile(graph_val, graph_test)
                    np.testing.assert_array_equal(reference >= gate, routes[name])
                    np.testing.assert_allclose(scored, np.where(routes[name], .8 * reference + .2 * percentile(cnn_val, cnn_test), 0),
                                               atol=1e-12, rtol=0)
                else:
                    np.testing.assert_allclose(scored, graph_test, atol=1e-12, rtol=0)
            del cases
    return records


def summarize(out):
    from .inputs import read_csv
    from .matched_holdout_results import ORIGINALS

    elapsed, measured = defaultdict(float), defaultdict(int)
    for flavor in ('cpu', 'gpu'):
        for row in read_csv(out / f'cost_{flavor}_timings.csv'):
            key = row['model'], row['stage']
            elapsed[key] += float(row['median_seconds'])
            measured[key] += int(row['candidates'])
    n = measured['multiscale', 'cnn']
    if n != SAMPLE_SIZE:
        raise ValueError(f'Expected {SAMPLE_SIZE} timed candidates, got {n}')
    accuracy = {r['model']: r for r in read_csv(out / 'pooled.csv') if r['policy'] == '100'}
    rows = []
    names = (*ORIGINALS, 'ensemble_1962_v2_swap', 'multiscale', 'v2_sample_weighted', V2, COMPACT)
    for name in names:
        if name in (*ORIGINALS, 'ensemble_1962_v2_swap'):
            image_inputs = ('multiscale', 'mask')
            cnn = ('multiscale_readout' if name in ('ensemble_1068', 'ensemble_0807', 'ensemble_0883') else 'multiscale',
                   'mask_ft_focal_rot' if name == 'ensemble_1068' else 'mask_ft_inverse'
                   if name in ('ensemble_1962', 'ensemble_0883', 'ensemble_1962_v2_swap') else 'mask')
            features = ('our_graph_gray', 'v2') if name == 'ensemble_1962_v2_swap' else ('our_graph_gray',)
        else:
            image_inputs = cnn = () if name == 'v2_sample_weighted' else (name,)
            features = {V2: ('v2',), COMPACT: ('compact',), 'v2_sample_weighted': ('v2',), 'multiscale': ()}[name]
        cnn_count = int(accuracy[name]['cnn_candidates'])
        timed_cnn = measured[cnn[0], 'cnn'] if cnn else 0
        for kind, members in (('graph_features', features), ('image_build', image_inputs),
                              ('input_transfer', image_inputs), ('cnn', cnn)):
            for branch in members:
                expected = n if kind == 'graph_features' else timed_cnn
                if measured[branch, kind] != expected:
                    raise ValueError(f'Incomplete timings for {name} / {branch} / {kind}')
        breakdown = {
            'graph_features': sum(elapsed[m, 'graph_features'] for m in features),
            'cpu_scoring': elapsed[name, 'cpu_score'],
            'image_build': sum(elapsed[m, 'image_build'] for m in image_inputs),
            'input_transfer': sum(elapsed[m, 'input_transfer'] for m in image_inputs),
            'cnn': sum(elapsed[m, 'cnn'] for m in cnn),
        }
        rows.append({'model': name, 'timed_candidates': n, 'timed_cnn_candidates': timed_cnn,
                     'cnn_share_full_test': cnn_count / int(accuracy[name]['candidates']),
                     **{key + '_s_per_1000': seconds * 1000 / n for key, seconds in breakdown.items()},
                     'total_s_per_1000': sum(breakdown.values()) * 1000 / n})
    write_rows(out / 'cost_by_model.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('gpu', 'cpu', 'summarize'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('output/dna2graph-matched-holdouts'))
    parser.add_argument('--upstream', type=Path)
    args = parser.parse_args()
    if args.stage == 'summarize':
        summarize(args.out)
        return
    cohort = Cohort(args.data / 'classification-pilot-staging')
    if args.stage == 'gpu':
        records = gpu_timings(args.data, args.data / 'dna2graph-matched-holdouts', cohort)
    else:
        if args.upstream is None:
            parser.error('CPU timings require the supplied v2 folder')
        records = cpu_timings(args.data, cohort, args.upstream)
    write_rows(args.out / f'cost_{args.stage}_timings.csv', records)


if __name__ == '__main__':
    main()
