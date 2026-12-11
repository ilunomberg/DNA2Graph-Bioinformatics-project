"""Prepare paired native-pixel previews and an audit list for manual review."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .binary_data import NOT_REAL, SEED, Cohort
from .confirmed_retention_followup import MODELS, REVIEW_RULES, RULES, confirmed
from .detail_data import DETAIL, focus, window_image
from .inputs import model_input, write_json, write_rows
from .mask_data import trace_pixels
from .matched_holdout_cost import COMPACT, V2, native_cases


SHORTLIST = (('multiscale', 'real10'), (COMPACT, 'real10'), ('ensemble_0807', 'real20'))
SHORT = {'multiscale': 'Image', COMPACT: 'Compact', V2: 'Full v2', 'ensemble_0807': 'Blend 807',
         'ensemble_1962': 'Blend 1962', 'v2_sample_weighted': 'Graph'}


def build_previews(native_case, folder, ident):
    walks, pixels, origin = native_case
    side = 400
    overview, transform = model_input(pixels, side)
    mask = trace_pixels(walks, origin, pixels.shape, transform, side, width=2)
    raw = Image.fromarray(overview).convert('RGB')
    outline = Image.new('RGB', (side, side), '#f7be48')
    overlay = Image.composite(outline, raw, Image.fromarray((mask * 180).astype(np.uint8)))
    area = focus(walks, origin, pixels.shape)
    zoom, _ = window_image(pixels, origin, area, {**DETAIL, 'network_side': side})
    for suffix, img in zip(('raw', 'trace', 'detail'), (raw.convert('L'), overlay, Image.fromarray(zoom)), strict=True):
        img.save(folder / f'{ident}_{suffix}.jpg', quality=89, optimize=True)


def from_scores(data, work, cohort):
    with np.load(work / 'decisions.npz', allow_pickle=False) as rec:
        if rec['manifest_sha256'].item() != cohort.digest or rec['rules'].tolist() != list(RULES):
            raise ValueError('The visual review inputs do not match the held-out decisions')
        decisions = {model: rec[model] for model in MODELS}
    view = work / 'previews'
    view.mkdir(parents=True, exist_ok=True)
    codes = cohort.codes
    all_uncertain, wild = (np.flatnonzero(codes == code) for code in (7, 8))
    changed = np.unique(np.concatenate([np.flatnonzero(confirmed(codes) & decisions[name][RULES.index(rule)])
                                       for name, rule in SHORTLIST]))
    real10 = [decisions[m][RULES.index('real10')] for m in MODELS]
    votes = np.sum(real10, axis=0)
    art = np.flatnonzero(codes == NOT_REAL)
    rng = np.random.default_rng(SEED + 20)
    span = np.array([max(int(row['roi_right']) - int(row['roi_left']) + 1,
                         int(row['roi_bottom']) - int(row['roi_top']) + 1) for row in cohort.rows])
    cuts = np.quantile(span[art], [.25, .50, .75], method='higher')
    art_review = []
    for k in range(4):
        in_band = art[np.searchsorted(cuts, span[art], side='left') == k]
        for is_flagged in (True, False):
            group = in_band[(votes[in_band] >= 3) if is_flagged else (votes[in_band] == 0)]
            chosen = rng.choice(group, size=min(2, len(group)), replace=False)
            art_review.extend(sorted(chosen.tolist()))

    card_buckets = (('U', all_uncertain), ('W', wild), ('R', changed), ('F', art_review))
    records, index = [], []
    for prefix, cases in card_buckets:
        for order, i in enumerate(cases, 1):
            ident = f'{prefix}{order:03d}'
            item = cohort.rows[i]
            index.append(int(i))
            outcomes = {SHORT[model]: {r: bool(decisions[model][RULES.index(r), i]) for r in ('old_margin', *REVIEW_RULES)}
                        for model in MODELS}
            records.append({'id': ident, 'index': int(i), 'label': item['expert_label'], 'sample': item['sample'],
                            'field': item['image_stem'], 'roi': item['group2_no'], 'span_px': int(span[i]),
                            'vote_count_1pct': int(votes[i]), 'outcomes': outcomes})
    for item, native in zip(records, native_cases(cohort, np.array(index)), strict=True):
        build_previews(native, view, item['id'])
    expected = Counter(r['label'] for r in records)
    assert expected['uncertain'] == len(all_uncertain) and expected['wild-card'] == len(wild)
    write_json(work / 'review_cases.json', {'cases': records, 'manifest_sha256': cohort.digest})

    # Keep manual labels blank. Each candidate can be looked up by sample, field and ROI.
    rows = []
    for item in (r for r in records if r['id'].startswith(('U', 'W'))):
        row = {k: item[k] for k in ('id', 'label', 'sample', 'field', 'roi', 'span_px')}
        for name, options in item['outcomes'].items():
            for rule, flagged in options.items():
                row[f'{name}_{rule}'] = 'flag' if flagged else 'keep'
        rows.append({**row, 'reviewer_call': '', 'reviewer_notes': ''})
    write_rows(work / 'ambiguous_review_index.csv', rows)
    print(f'Prepared {len(records)} visual cases, including all {len(all_uncertain)} uncertain and {len(wild)} wild-card candidates.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=Path('data'))
    cli.add_argument('--work', type=Path, default=Path('data/dna2graph-threshold-followup'))
    args = cli.parse_args()
    cohort = Cohort(args.data / 'classification-pilot-staging')
    from_scores(args.data, args.work, cohort)


if __name__ == '__main__':
    main()
