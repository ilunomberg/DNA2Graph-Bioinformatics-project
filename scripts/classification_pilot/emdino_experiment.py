"""Compare a frozen EM-DINO ViT-L/14 with the existing annotated-candidate models."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .binary_data import Cohort
from .dinov2_config import REVISION as DINO_IMPLEMENTATION
from .inputs import write_json, write_rows


DATA = Path('data')
WORK = DATA / 'emdino'
OUT = Path('output/emdino')
PREVIOUS_WORK = DATA / 'dna2graph-dinov2'
PREVIOUS_RESULTS = Path('output/dna2graph-dinov2')
CHECKPOINT = WORK / 'backbone_emdino_v1.pt'
REVISION = 'emdinov1'
MEAN, STD = .595446, .211906
SIDE, WIDTH, BATCH = 224, 1024, 24
VIEWS = ('whole', 'tight')
MODELS = {
    'emdino_whole': ('whole_cls',),
    'emdino_whole_trace': ('whole_cls', 'whole_trace'),
    'emdino_whole_tight': ('whole_cls', 'tight_cls'),
    'emdino_whole_trace_tight': ('whole_cls', 'whole_trace', 'tight_cls'),
    'emdino_whole_trace_tight_graph': ('whole_cls', 'whole_trace', 'tight_cls', 'compact_graph'),
}


def load_model():
    import torch

    os.environ['XFORMERS_DISABLED'] = '1'
    sys.path.insert(0, str((PREVIOUS_WORK / 'source' / f'dinov2-{DINO_IMPLEMENTATION}').resolve(strict=True)))
    from dinov2.hub.backbones import dinov2_vitl14

    original = torch.load(CHECKPOINT, map_location='cpu', mmap=True, weights_only=True)
    if not original or not all(key.startswith('vit.') for key in original):
        raise ValueError('Expected the authors’ bare EM-DINO backbone state dictionary')
    state = {key.removeprefix('vit.'): value for key, value in original.items()}
    model = dinov2_vitl14(pretrained=False, init_values=1e-5, drop_path_rate=.3, drop_path_uniform=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().cuda()


def run_view(model, arr):
    import torch
    from torch.nn import functional as F

    x = torch.from_numpy(arr).cuda().float().unsqueeze(1).div_(255)
    x = F.interpolate(x, size=(SIDE, SIDE), mode='bilinear', align_corners=False, antialias=True)
    return model.forward_features(((x - MEAN) / STD).expand(-1, 3, -1, -1))


def trace_descriptor(tokens, mask):
    patches = (tokens.float() * mask.unsqueeze(-1)).sum(dim=1)
    return patches / mask.sum(dim=1, keepdim=True).clamp_min(1)


def extract(cohort):
    import torch

    from .dinov2_experiment import trace_selection, verified_caches

    digest = hashlib.sha256()
    with CHECKPOINT.open('rb') as handle:
        for block in iter(lambda: handle.read(4 << 20), b''):
            digest.update(block)
    checkpoint_hash = digest.hexdigest()
    caches, hashes = verified_caches(DATA, cohort)
    model = load_model()
    n = len(cohort.rows)
    seconds = {}
    for view in VIEWS:
        path = WORK / f'{view}_features.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved['manifest_sha256'].item() != cohort.digest or saved['checkpoint_sha256'].item() != checkpoint_hash:
                    raise ValueError(f'Cannot resume {view} with different inputs')
                seconds[view] = saved['extract_s'].item()
            continue
        vectors = {f'{view}_cls': np.empty((n, WIDTH), dtype=np.float32)}
        if view == 'whole':
            vectors['whole_trace'] = np.empty((n, WIDTH), dtype=np.float32)
        start = time.perf_counter()
        print(f'{view}: extracting {n} views at {SIDE}px', flush=True)
        with torch.inference_mode(), torch.autocast('cuda', torch.float16):
            for k in range(0, n, BATCH):
                sl = slice(k, min(k+BATCH, n))
                feats = run_view(model, caches[view][sl].copy())
                vectors[f'{view}_cls'][sl] = feats['x_norm_clstoken'].float().cpu().numpy()
                if view == 'whole':
                    mask = trace_selection(caches['mask'][sl], SIDE)
                    vectors['whole_trace'][sl] = trace_descriptor(feats['x_norm_patchtokens'], mask).cpu().numpy()
                if k and k % (100*BATCH) == 0:
                    print(f'{view}: {sl.stop}/{n}, {time.perf_counter()-start:.1f}s', flush=True)
        if not all(np.isfinite(v).all() for v in vectors.values()):
            raise ValueError(f'Non-finite visual descriptors for {view}')
        seconds[view] = time.perf_counter() - start
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, **vectors, manifest_sha256=cohort.digest, revision=REVISION, checkpoint_sha256=checkpoint_hash,
                 extract_s=seconds[view])
        tmp.replace(path)
    write_json(WORK / 'extraction.json', {'manifest_sha256': cohort.digest, 'checkpoint_sha256': checkpoint_hash,
                                         'architecture': REVISION, 'architecture_code': DINO_IMPLEMENTATION,
                                         'normalization': [MEAN, STD], 'size': SIDE, 'seconds': seconds,
                                         'device': torch.cuda.get_device_name(), 'torch': torch.__version__, **hashes})


def evaluate(cohort):
    from .dinov2_results import fit_heads, threshold_rows

    OUT.mkdir(exist_ok=True)
    fit_heads(WORK, cohort, tuple(MODELS), MODELS, VIEWS, REVISION)
    threshold_rows(WORK, OUT, cohort, tuple(MODELS), REVISION, PREVIOUS_RESULTS)


def time_annotated(cohort):
    import torch

    from .dinov2_experiment import trace_selection
    from .dinov2_timing import cases, summarize
    from .matched_holdout_cost import measure

    model = load_model()
    calibration = json.loads((OUT / 'calibration.json').read_text(encoding='utf-8'))
    if calibration['manifest_sha256'] != cohort.digest:
        raise ValueError('Timing thresholds are from a different cohort')
    thresholds = {(r['sample'], r['model']): r['cutoff'] for r in calibration['cutoffs'] if r['rule'] == 'real00'}
    records = []

    def timed(callback):
        @torch.inference_mode()
        def execute():
            with torch.autocast('cuda', torch.float16):
                return callback()

        value, median, _, _ = measure(execute, torch.cuda.synchronize)
        return value, median

    for case in cases():
        code, sample = case['case_id'], case['sample']
        with np.load(PREVIOUS_WORK / f'{code}_timing_inputs.npz', allow_pickle=False) as archive:
            if archive['manifest_sha256'].item() != cohort.digest:
                raise ValueError(f'Timing manifest mismatch for {code}')
            ids = archive['indices']
            arr = {key: archive[key] for key in (*VIEWS, 'mask')}
        np.testing.assert_array_equal(ids, np.flatnonzero(cohort.parents == case['stitch']))
        graph = np.load(PREVIOUS_WORK / f'{code}_graph_inputs.npy', allow_pickle=False)
        spans = [slice(k, min(k+BATCH, len(ids))) for k in range(0, len(ids), BATCH)]
        features, encoder_s = {}, {}

        def encode(view):
            parts = [run_view(model, arr[view][sl]) for sl in spans]
            cls = [p['x_norm_clstoken'].float().contiguous() for p in parts]
            patches = [p['x_norm_patchtokens'].contiguous() for p in parts] if view == 'whole' else []
            return cls, patches

        for view in VIEWS:
            (features[f'{view}_cls'], patches), encoder_s[view] = timed(lambda: encode(view))
            if view == 'whole':
                features['whole_trace'], trace_s = timed(lambda: [trace_descriptor(p, trace_selection(arr['mask'][sl], SIDE))
                                                                   for p, sl in zip(patches, spans, strict=True)])
            del patches

        for name, keys in MODELS.items():
            with np.load(WORK / sample / f'{name}.npz', allow_pickle=False) as fit:
                w = torch.as_tensor(fit['coef'].T, dtype=torch.float32, device='cuda')
                b = torch.as_tensor(fit['intercept'], dtype=torch.float32, device='cuda')
                held = fit['test_idx']
                pos = np.searchsorted(held, ids)
                np.testing.assert_array_equal(held[pos], ids)
                expected = fit['test'][pos]
            boundary = thresholds[sample, name]

            def score():
                groups = [features[key] if key != 'compact_graph' else
                          [torch.as_tensor(graph[sl], device='cuda') for sl in spans] for key in keys]
                with torch.autocast('cuda', enabled=False):
                    p = torch.cat([(torch.cat(batch, dim=1) @ w + b).flatten()
                                   for batch in zip(*groups, strict=True)]).sigmoid()
                return p.cpu().numpy(), (p > boundary).cpu().numpy()

            (scores, flags), decision = timed(score)
            np.testing.assert_allclose(scores, expected, atol=.008, rtol=0)
            encoding = sum(encoder_s[view] for view in VIEWS if f'{view}_cls' in keys)
            traced = trace_s if 'whole_trace' in keys else 0.
            records.append({'case_id': code, 'model': name, 'median_s': encoding+traced+decision,
                            'gpu_encoder_s': encoding, 'gpu_trace_s': traced, 'gpu_score_s': decision,
                            'gpu': torch.cuda.get_device_name(), 'repeats': 3,
                            'max_score_drift': float(np.abs(scores-expected).max()),
                            'replay_decision_differences': int(np.count_nonzero(flags != (expected > boundary)))})
            print(f'{code} | {name}: {encoding+traced+decision:.3f}s GPU for {len(ids)} candidates', flush=True)
    write_rows(WORK / 'gpu_timing.csv', records)
    summarize(WORK, OUT, MODELS, PREVIOUS_WORK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'evaluate', 'time'))
    args = parser.parse_args()
    cohort = Cohort(DATA / 'classification-pilot-staging')
    if args.stage == 'evaluate':
        evaluate(cohort)
    else:
        import torch

        torch.set_num_threads(2)
        (extract if args.stage == 'extract' else time_annotated)(cohort)


if __name__ == '__main__':
    main()
