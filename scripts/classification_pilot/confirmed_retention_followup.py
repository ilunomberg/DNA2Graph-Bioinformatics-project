"""Recalibrate held-out classifiers on confirmed structures and audit their misses."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .binary_data import AMBIGUOUS, NOT_REAL, Cohort
from .binary_refine_results import fused, load_json
from .binary_results import cutoff, load_score_file
from .inputs import write_json, write_rows
from .matched_holdout_cost import COMPACT, V2
from .matched_holdout_results import GPU_SCORES, HEADS, folds
from .v2_explore_compare import load_context, ranked, route_scores


MODELS = {'multiscale': 'Multiscale EfficientNet-B0', COMPACT: 'Compact graph + selective CNN',
          V2: 'Full v2 graph + selective CNN', 'v2_sample_weighted': 'Full v2 graph, equal sample weight',
          'ensemble_0807': 'Blend 807', 'ensemble_1962': 'Blend 1962'}
TARGETS = (0, 5, 10, 20, 50, 100)
RULES = ('old_margin', *(f'real{n:02d}' for n in TARGETS))
REVIEW_RULES = ('real00', 'real10', 'real20', 'real50')


def confirmed(codes):
    return (codes != NOT_REAL) & ~np.isin(codes, AMBIGUOUS)


def aligned_scores(data, cohort):
    matched = data / 'dna2graph-matched-holdouts'
    previous = data / 'dna2graph-v2-comparison'
    exploration = data / 'dna2graph-v2-exploration'
    archived = load_json(data / 'classification-binary-refinement' / 'locked_refinement.json')['recipes']
    graph_plans = load_json(exploration / 'locked_exploration.json')
    original = load_json(Path('output/dna2graph-matched-holdouts/matched_cutoffs.json'))
    if any(f['manifest_sha256'] != cohort.digest for f in (graph_plans, original)):
        raise ValueError('Saved validation recipes use another candidate manifest')
    plans = {n: archived[n] for n in MODELS if n in archived}
    members = {'multiscale'} | {m for plan in plans.values() for m in plan['members']}
    folders = {**GPU_SCORES, **{m: m for m in (*HEADS, 'boost_15', 'boost_55')}}
    for sample, split in folds(cohort):
        fit, val, test = (split.indices[role] for role in ('train', 'validation', 'test'))
        if set(split.parents[test]) & set(split.parents[np.r_[fit, val]]):
            raise ValueError('A test TIFF entered model fitting or calibration')
        stored = {part: {name: load_score_file(matched / sample / folders[name] / f'{part}.npz', split, part)
                         for name in sorted(members)} for part in ('validation', 'test')}
        scores = {'multiscale': (stored['validation']['multiscale'], stored['test']['multiscale'])}
        scores.update({name: tuple(fused(stored['validation'], stored[part], spec) for part in ('validation', 'test'))
                       for name, spec in plans.items()})
        parts, cnns = load_context(sample, (fit, val, test), data, previous, exploration, cohort)
        ranks = ranked(parts, cnns, np.arange(len(val)), np.arange(len(test)))
        for name in (V2, COMPACT, 'v2_sample_weighted'):
            scores[name], _ = route_scores(graph_plans['plans'][name], *ranks)
        yield str(sample), val, test, scores, original['cutoffs'][sample]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def risk_counts(rows):
    relevant = [row for row in rows if row['real'] > 0]
    lost_some = sum(row['real_flagged'] > 0 for row in relevant)
    lost_all = sum(row['real_remaining'] == 0 for row in relevant)
    return {'stitches': len(rows), 'stitches_with_real': len(relevant),
            'stitches_losing_real': lost_some, 'stitches_losing_all_real': lost_all,
            'share_stitches_losing_real': ratio(lost_some, len(relevant)),
            'share_stitches_losing_all_real': ratio(lost_all, len(relevant))}


def image_support(real):
    return 'none' if real == 0 else 'one' if real == 1 else 'two_to_four' if real < 5 else 'five_or_more'


def image_difficulty(original_ratio):
    if original_ratio is None:
        return 'no_confirmed_real'
    return ('100_or_more' if original_ratio >= 100 else '50_to_100' if original_ratio >= 50 else
            '20_to_50' if original_ratio >= 20 else '10_to_20' if original_ratio >= 10 else 'under_10')


def tally(codes, masks):
    counts = {}
    for label, group in {'false': codes == NOT_REAL, 'real': confirmed(codes), 'uncertain': codes == 7,
                         'wildcard': codes == 8}.items():
        counts[label] = int(group.sum())
        counts[label + '_flagged'] = int((group & masks).sum())
    f, p = counts['false'], counts['real']
    removed, lost = counts['false_flagged'], counts['real_flagged']
    f_after, p_after = f - removed, p - lost
    counts.update({'false_remaining': f_after, 'real_remaining': p_after,
                   'original_false_per_real': ratio(f, p), 'false_flag_rate': ratio(removed, f),
                   'real_loss_rate': ratio(lost, p)})
    return counts


def image_outcome(codes, mask):
    details = tally(codes, mask)
    return {**details, 'original_real_group': image_support(details['real']),
            'original_ratio_group': image_difficulty(details['original_false_per_real']),
            'lost_any_real': int(details['real_flagged'] > 0),
            'lost_all_real': int(details['real'] > 0 and details['real_remaining'] == 0)}


def analyze(data, out, work):
    cohort = Cohort(data / 'classification-pilot-staging')
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    archives = {name: np.zeros((len(RULES), len(cohort.rows)), dtype=bool) for name in MODELS}
    candidates_seen = np.zeros(len(cohort.rows), dtype=np.int64)
    locks = []
    for sample, val, test, scores, old in aligned_scores(data, cohort):
        candidates_seen[test] += 1
        for name, (fit, observed) in scores.items():
            ranks = np.sort(fit[confirmed(cohort.codes[val])])[::-1]
            old_boundary = cutoff(fit, cohort.y[val], '100_margin')
            if old_boundary != old[name]['100_margin']:
                raise ValueError(f'Legacy cutoff changed in {sample} / {name}')
            for i, rule in enumerate(RULES):
                allowed = 0 if i == 0 else len(ranks) * TARGETS[i-1] // 1000
                boundary = old_boundary if i == 0 else ranks[allowed]
                val_flags = fit > boundary
                missed = int((val_flags & confirmed(cohort.codes[val])).sum())
                assert missed <= allowed
                archives[name][i, test] = observed > boundary
                locks.append({'sample': sample, 'model': name, 'rule': rule, 'cutoff': float(boundary),
                              'val_real': len(ranks), 'val_real_loss_budget': allowed, 'val_real_flagged': missed,
                              'val_uncertain_flagged': int((val_flags & (cohort.codes[val] == 7)).sum())})
    assert (candidates_seen == 1).all()
    for arr in archives.values():
        assert not np.any(arr[:-1] & ~arr[1:])  # Sweeping toward a lower cutoff can only add flags.

    parents = {p: np.flatnonzero(cohort.parents == p) for p in np.unique(cohort.parents)}
    base = [{'stitch': parent, 'sample': parent.split('/')[0], 'candidates': len(idx),
             **image_outcome(cohort.codes[idx], np.zeros(len(idx), dtype=bool))} for parent, idx in parents.items()]
    sample_names = np.array([r['sample'] for r in cohort.rows])
    by_label, by_stitch, totals, strata = [], [], [], []
    for name, arr in archives.items():
        last = None
        for rule, mask in zip(RULES, arr, strict=True):
            per_parent = []
            for parent, idx in parents.items():
                per_parent.append({'model': name, 'rule': rule, 'stitch': parent, 'sample': parent.split('/')[0],
                                   **image_outcome(cohort.codes[idx], mask[idx])})
            by_stitch.extend(per_parent)
            for scope in ('pooled', *sorted(set(sample_names))):
                use = np.ones(len(cohort.rows), dtype=bool) if scope == 'pooled' else sample_names == scope
                current = tally(cohort.codes[use], mask[use])
                views = per_parent if scope == 'pooled' else [r for r in per_parent if r['sample'] == scope]
                one = [r for r in views if r['real'] == 1]
                current.update({**risk_counts(views), 'stitches_with_one_real': len(one),
                                'stitches_losing_only_real': sum(r['lost_all_real'] for r in one)})
                for field, groups in (
                    ('original_real_group', ('none', 'one', 'two_to_four', 'five_or_more')),
                    ('original_ratio_group', ('no_confirmed_real', 'under_10', '10_to_20', '20_to_50', '50_to_100', '100_or_more')),
                ):
                    for group in groups:
                        subset = [r for r in views if r[field] == group]
                        strata.append({'sample': scope, 'model': name, 'rule': rule, 'stratify_by': field, 'group': group,
                                       **risk_counts(subset), 'original_real': sum(r['real'] for r in subset),
                                       'confirmed_real_lost': sum(r['real_flagged'] for r in subset),
                                       'false_flagged': sum(r['false_flagged'] for r in subset)})
                if scope == 'pooled':
                    prev_false, prev_real = last or (0, 0)
                    more = current['false_flagged'] - prev_false
                    extra_real = current['real_flagged'] - prev_real
                    last = (current['false_flagged'], current['real_flagged'])
                else:
                    more = extra_real = None
                totals.append({'sample': scope, 'model': name, 'rule': rule, **current,
                               'additional_false_vs_previous': more, 'additional_real_lost_vs_previous': extra_real})
                for code, label in enumerate(('Not-real', 'Y', 'X', 'Bubble', 'i-loop', 'other-complex', 'uncertain', 'wild-card'), 1):
                    label_mask = use & (cohort.codes == code)
                    by_label.append({'sample': scope, 'model': name, 'rule': rule, 'label': label,
                                     'total': int(label_mask.sum()), 'flagged': int((label_mask & mask).sum())})

    artifact = np.flatnonzero(cohort.codes == NOT_REAL)
    crops = np.array([max(int(row['roi_right']) - int(row['roi_left']) + 1,
                          int(row['roi_bottom']) - int(row['roi_top']) + 1) for row in cohort.rows])
    cuts = np.quantile(crops[artifact], [.25, .50, .75], method='higher')
    bins = np.searchsorted(cuts, crops[artifact], side='left')
    size_rows = [{'model': name, 'rule': rule, 'span_quartile': k + 1,
                  'min_span_px': int(crops[artifact[bins == k]].min()), 'max_span_px': int(crops[artifact[bins == k]].max()),
                  'false_total': int((bins == k).sum()), 'false_flagged': int(mask[artifact[bins == k]].sum())}
                 for name, arr in archives.items() for rule, mask in zip(RULES, arr, strict=True) for k in range(4)]

    write_rows(out / 'thresholds.csv', totals)
    write_rows(out / 'baseline_by_stitch.csv', base)
    write_rows(out / 'thresholds_by_stitch.csv', by_stitch)
    write_rows(out / 'stitch_risk_strata.csv', strata)
    write_rows(out / 'thresholds_by_label.csv', by_label)
    write_rows(out / 'false_detection_span.csv', size_rows)
    write_json(out / 'calibration.json', {'manifest_sha256': cohort.digest, 'rules': list(RULES), 'cutoffs': locks})
    np.savez_compressed(work / 'decisions.npz', manifest_sha256=cohort.digest, rules=RULES, **archives)
    print(f'Checked {len(cohort.rows):,} candidates from {len(parents)} TIFFs at {len(RULES)} rules for {len(MODELS)} models.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('output/dna2graph-threshold-followup'))
    parser.add_argument('--work', type=Path, default=Path('data/dna2graph-threshold-followup'))
    args = parser.parse_args()
    analyze(args.data, args.out, args.work)


if __name__ == '__main__':
    main()
