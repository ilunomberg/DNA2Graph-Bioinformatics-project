"""Train linear heads and measure conservative rejection on held-out samples."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .binary_data import Cohort, SEED, fit_sample, leave_sample_out
from .binary_results import cutoff
from .confirmed_retention_followup import RULES, TARGETS, confirmed, image_outcome, risk_counts, tally
from .dinov2_config import ADAPTED, FEATURES, REVISION, VIEWS
from .inputs import read_csv, write_json, write_rows


def read_features(work, cohort, names, recipes=FEATURES, views=VIEWS, revision=REVISION):
    requested = {key for name in names for key in recipes[name]}
    features = {}
    for view in views:
        used = requested & {f'{view}_cls', f'{view}_trace'}
        if not used:
            continue
        with np.load(work / f'{view}_features.npz', allow_pickle=False) as archive:
            if archive['manifest_sha256'].item() != cohort.digest or archive['revision'].item() != revision:
                raise ValueError(f'Features for {view} are not aligned with the cohort')
            features.update({key: archive[key] for key in used})
    if 'compact_graph' in requested:
        with np.load(Path('data/dna2graph-v2-exploration/walk_graphs.npz'), allow_pickle=False) as archive:
            if archive['manifest_sha256'].item() != cohort.digest:
                raise ValueError('Compact graph descriptors are from a different cohort')
            features['compact_graph'] = archive['summaries']
    return features


def validation_quality(scores, codes, target):
    real = confirmed(codes)
    reference = np.sort(scores[real])[::-1]
    false = scores[target == 1]
    rejection = np.mean([(false > reference[len(reference)*budget//1000]).mean() for budget in (0, 5, 10, 20)])
    labeled = real | (target == 1)
    return rejection, average_precision_score(1 - target[labeled], -scores[labeled])


def fit_heads(work, cohort, names, recipes=FEATURES, views=VIEWS, revision=REVISION):
    features = read_features(work, cohort, names, recipes, views, revision)
    with threadpool_limits(limits=1):
        for sample, (train, val, test) in leave_sample_out(cohort):
            folder = work / sample
            folder.mkdir(exist_ok=True)
            for name in names:
                path = folder / f'{name}.npz'
                if path.exists():
                    with np.load(path, allow_pickle=False) as saved:
                        if (saved['manifest_sha256'].item() != cohort.digest or not np.array_equal(saved['validation_idx'], val)
                                or not np.array_equal(saved['test_idx'], test)):
                            raise ValueError(f'Cannot resume a head from different splits at {path}')
                    continue
                start = time.perf_counter()
                x = np.concatenate([features[key] for key in recipes[name]], axis=1)
                standardized = StandardScaler().fit(x[train])
                xt, xv = (standardized.transform(x[ids]).astype(np.float64) for ids in (train, val))
                best = (-np.inf, -np.inf)
                for balance in ('sqrt', 'inverse'):
                    _, weights = fit_sample(cohort.codes[train], balance, np.random.default_rng(SEED))
                    for strength in (.0002, .002, .02):
                        head = LogisticRegression(C=strength, max_iter=500, tol=.0001).fit(
                            xt, cohort.y[train], sample_weight=weights)
                        scores = head.predict_proba(xv)[:, 1]
                        quality = validation_quality(scores, cohort.codes[val], cohort.y[val])
                        if quality > best:
                            best, choice = quality, (head, balance, strength, scores)
                head, balance, strength, scores = choice
                coef = head.coef_ / standardized.scale_
                intercept = head.intercept_ - coef @ standardized.mean_
                held = expit((x[test] @ coef.T).ravel() + intercept)
                np.testing.assert_allclose(scores, expit((x[val] @ coef.T).ravel() + intercept), atol=1e-6)
                tmp = path.with_suffix('.tmp.npz')
                np.savez(tmp, validation=scores, test=held, manifest_sha256=cohort.digest, validation_idx=val, test_idx=test,
                         coef=coef, intercept=intercept, balance=balance, strength=strength, val_mean_reject=best[0],
                         val_real_ap=best[1], fit_s=time.perf_counter() - start)
                tmp.replace(path)
                print(f'{sample} | {name}: {balance}, C={strength:g}, {time.perf_counter()-start:.1f}s', flush=True)


def scores_for(work, cohort, names):
    for sample, (train, val, test) in leave_sample_out(cohort):
        if set(cohort.parents[test]) & set(cohort.parents[np.r_[train, val]]):
            raise ValueError('A held-out TIFF entered fitting or threshold calibration')
        if set(cohort.parents[train]) & set(cohort.parents[val]):
            raise ValueError('Calibration TIFFs overlap the fit set')
        for name in names:
            path = work / sample / f'{name}.npz'
            with np.load(path, allow_pickle=False) as run:
                if (run['manifest_sha256'].item() != cohort.digest or not np.array_equal(run['validation_idx'], val)
                        or not np.array_equal(run['test_idx'], test)):
                    raise ValueError(f'Unexpected scores from {path}')
                stats = {key: run[key].item() if key in run else None for key in
                         ('balance', 'strength', 'val_mean_reject', 'val_real_ap', 'epoch', 'fit_s')}
                yield sample, name, train, val, test, run['validation'], run['test'], stats


def threshold_rows(work, out, cohort, names=(*FEATURES, ADAPTED), revision=REVISION, extra_baseline=None):
    decisions = {name: np.zeros((len(RULES), len(cohort.rows)), dtype=bool) for name in names}
    seen = {name: np.zeros(len(cohort.rows), dtype=np.int8) for name in names}
    thresholds, fits = [], []
    for sample, name, train, val, test, fitted, held, stats in scores_for(work, cohort, names):
        if not (np.isfinite(held).all() and np.isfinite(fitted).all()):
            raise ValueError(f'Invalid scores from {sample}/{name}')
        val_real = confirmed(cohort.codes[val])
        ranked = np.sort(fitted[val_real])[::-1]
        use = ~np.isin(cohort.codes[test], (7, 8))
        fits.append({'sample': sample, 'model': name, 'train_candidates': len(train), 'validation_candidates': len(val),
                     'test_candidates': len(test), 'test_real_ap': average_precision_score(1 - cohort.y[test][use], -held[use]),
                     'test_auc': roc_auc_score(cohort.y[test][use], held[use]), **stats})
        seen[name][test] += 1
        for i, (rule, budget) in enumerate(zip(RULES, (0, *TARGETS), strict=True)):
            allowed = len(ranked) * budget // 1000
            boundary = cutoff(fitted, cohort.y[val], '100_margin') if i == 0 else float(ranked[allowed])
            observed = int((val_real & (fitted > boundary)).sum())
            if observed > allowed:
                raise ValueError('Validation lost more structures than allowed')
            decisions[name][i, test] = held > boundary
            thresholds.append({'sample': sample, 'model': name, 'rule': rule, 'cutoff': boundary, 'val_real': len(ranked),
                               'val_real_loss_budget': allowed, 'val_real_flagged': observed})
    if any((n != 1).any() for n in seen.values()):
        raise ValueError('Each model must hold out each candidate exactly once')
    parents = {p: np.flatnonzero(cohort.parents == p) for p in np.unique(cohort.parents)}
    samples = np.array([row['sample'] for row in cohort.rows])
    totals, stitches, by_label = [], [], []
    for name, masks in decisions.items():
        if np.any(masks[:-1] & ~masks[1:]):
            raise ValueError(f'Nonmonotonic filtering for {name}')
        for rule, mask in zip(RULES, masks, strict=True):
            per_stitch = [{'model': name, 'rule': rule, 'stitch': parent, 'sample': parent.split('/')[0],
                           **image_outcome(cohort.codes[idx], mask[idx])} for parent, idx in parents.items()]
            stitches.extend(per_stitch)
            for scope in ('pooled', *sorted(set(samples))):
                select = np.ones(len(samples), dtype=bool) if scope == 'pooled' else samples == scope
                images = per_stitch if scope == 'pooled' else [row for row in per_stitch if row['sample'] == scope]
                one = [row for row in images if row['real'] == 1]
                difficult = [row for row in images if row['original_ratio_group'] == '100_or_more']
                totals.append({'sample': scope, 'model': name, 'rule': rule, **tally(cohort.codes[select], mask[select]),
                               **risk_counts(images), 'stitches_with_one_real': len(one),
                               'stitches_losing_only_real': sum(row['lost_all_real'] for row in one),
                               'stitches_starting_at_100_false_per_real': len(difficult),
                               'difficult_stitches_losing_real': sum(row['lost_any_real'] for row in difficult),
                               'difficult_stitches_losing_all_real': sum(row['lost_all_real'] for row in difficult)})
                for code, label in enumerate(('Not-real', 'Y', 'X', 'Bubble', 'i-loop', 'other-complex', 'uncertain', 'wild-card'), 1):
                    label_mask = select & (cohort.codes == code)
                    by_label.append({'sample': scope, 'model': name, 'rule': rule, 'label': label,
                                     'total': int(label_mask.sum()), 'flagged': int((label_mask & mask).sum())})
    write_rows(out / 'thresholds.csv', totals)
    write_rows(out / 'thresholds_by_tiff.csv', stitches)
    write_rows(out / 'thresholds_by_label.csv', by_label)
    write_rows(out / 'fit_details.csv', fits)
    write_json(out / 'calibration.json', {'manifest_sha256': cohort.digest, 'revision': revision, 'cutoffs': thresholds})
    np.savez_compressed(work / 'decisions.npz', manifest_sha256=cohort.digest, rules=RULES, **decisions)
    previous = [Path('output/dna2graph-threshold-followup')]
    if extra_baseline is not None:
        previous.append(extra_baseline)
    old = []
    for folder in previous:
        old_meta = json.loads((folder / 'calibration.json').read_text(encoding='utf-8'))
        if old_meta['manifest_sha256'] != cohort.digest:
            raise ValueError('Baseline thresholds use a different manifest')
        old.extend(read_csv(folder / 'thresholds.csv'))
    fields = ('sample', 'model', 'rule', 'false', 'false_flagged', 'real', 'real_flagged', 'false_flag_rate', 'real_loss_rate',
              'uncertain', 'uncertain_flagged', 'stitches_with_real', 'stitches_losing_real', 'stitches_losing_all_real',
              'stitches_losing_only_real')
    rows = [r for r in [*totals, *old] if r['rule'] in ('old_margin', 'real00', 'real05', 'real10', 'real20')]
    write_rows(out / 'comparison.csv', [{key: row[key] for key in fields} for row in rows])
    print(f'Evaluated {len(names)} model variants across {len(parents)} TIFFs at {len(RULES)} validation rules.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'evaluate'))
    parser.add_argument('--models', nargs='+', choices=tuple(FEATURES), default=tuple(FEATURES))
    args = parser.parse_args()
    data = Path('data')
    work = data / 'dna2graph-dinov2'
    out = Path('output/dna2graph-dinov2')
    out.mkdir(exist_ok=True)
    cohort = Cohort(data / 'classification-pilot-staging')
    if args.stage == 'fit':
        fit_heads(work, cohort, args.models)
    else:
        threshold_rows(work, out, cohort)


if __name__ == '__main__':
    main()
