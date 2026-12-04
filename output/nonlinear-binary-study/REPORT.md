# Real versus Not-real in nonlinear DNA2Graph candidates

**The validation-selected binary ensemble retained all 263 protected candidates and flagged 376 of 1,607 Not-real candidates (23.4%) on 30 historical test TIFFs.** The previous eight-class blend flagged 239 (14.9%) with zero protected flags at the same conservative validation rule. The new ensemble flagged 137 additional Not-real candidates, a gain of 8.5 percentage points with a paired TIFF-bootstrap 95% interval of +1.7 to +13.3 points. [Paired comparisons](paired_test_deltas.csv)

Use the ensemble to prioritize expert review and keep all candidates in automatic processing. The test TIFFs were separate from training and validation for these fits and had been used in earlier experiments. Zero protected flags in 30 TIFFs leaves a one-sided 95% upper bound of about 9.5% for the chance of any protected flag on a TIFF, under an independent-TIFF model. [TIFF-level uncertainty](test_tiff_uncertainty.csv)

## Review policies

The selected model averages the validation-referenced score ranks of an oversampled histogram gradient boosting model and a square-root-weighted ResNet18. The tree model sees graph geometry and native grayscale measurements. ResNet18 sees the whole grayscale crop. The primary threshold is the highest protected validation score with an additional 0.5 log-odds margin. Each validation TIFF was assessed using a cutoff derived from other validation TIFFs. All test cutoffs were fixed using the complete validation set before scoring the historical test TIFFs. Across each evaluation set, `protected` includes the five structural labels plus `uncertain` and `wild-card`. [Frozen policies](locked_policies.json) · [Validation fold results](validation_crossfit.csv)

| Model and validation rule | Validation Not-real flagged | Validation protected flagged | Historical Not-real flagged | Historical protected flagged |
|---|---:|---:|---:|---:|
| **Selected binary ensemble, 100% with margin** | **419 / 1,590** | **0 / 271** | **376 / 1,607** | **0 / 263** |
| Three-input binary ensemble, 100% without margin | 476 / 1,590 | 0 / 271 | 446 / 1,607 | 0 / 263 |
| Previous eight-class blend, 100% with margin | 333 / 1,590 | 0 / 271 | 239 / 1,607 | 0 / 263 |
| Previous eight-class blend, 99% as previously reported | 663 / 1,590 | 3 / 271 | 528 / 1,607 | 0 / 263 |
| Selected binary ensemble, 100% without margin | 666 / 1,590 | 1 / 271 | 649 / 1,607 | 2 / 263 |
| Retain all | 0 / 1,590 | 0 / 271 | 0 / 1,607 | 0 / 263 |

The three-input ensemble combined the feature model with full-resolution multiscale and mask-only EfficientNet-B0 fits. At the 100% rule without a margin, it flagged the most Not-real candidates among configurations with zero protected flags in both evaluations. The prior blend's 99% rule yielded more historical flags and flagged two confirmed structural labels and one ambiguous candidate in cross-fitted validation. Removing the margin from the selected binary ensemble flagged two historical Y candidates, both from Rac19_A3. At its 99% rule, an i-loop from the same sample was also flagged. [All policy results](policy_results.csv)

![High-retention tradeoffs. Dots mark the primary validation-set thresholds. The curves describe historical score rankings.](retention_tradeoffs.png)

## Architecture, input and balancing comparisons

The main comparison covered 25 fits across logistic regression, Extra Trees, histogram gradient boosting, a compact CNN, ResNet18, and EfficientNet-B0. The comparison also included ten ensembles, the previous blend, and retain-all. Six balancing approaches covered the natural class ratio, square-root and full inverse-frequency weighting, oversampling, undersampling, and extra weighting for rare protected labels. Each CNN configuration used one seed and six epochs. [Training runs and checkpoints](training_runs.csv)

| Individual binary fit at the primary rule | Validation Not-real flagged | Historical Not-real flagged | Historical protected flagged |
|---|---:|---:|---:|
| Gradient boosting, graph + grayscale, oversampling | 358 | 366 | 1 |
| ResNet18, whole crop, square-root weighting | 176 | 102 | 0 |
| EfficientNet-B0, full-resolution multiscale, square-root weighting | 133 | 89 | 0 |
| EfficientNet-B0, mask only, square-root weighting | 141 | 100 | 0 |
| EfficientNet-B0, 256-pixel multiscale, square-root weighting | 14 | 4 | 0 |

Oversampling led the single-fit conservative validation comparison with graph and grayscale features. The 60 feature refits rotated development TIFFs across training, calibration and assessment. In that check, full inverse-frequency weighting flagged 634 of 9,053 Not-real candidates, oversampling flagged 500, and both retained all 1,523 protected candidates. ResNet18 flagged 176 Not-real candidates with square-root weighting and 53 with oversampling in cross-fitted validation. Square-root weighting flagged one ambiguous label and oversampling flagged one confirmed structural label. [Complete primary comparison](primary_comparison.csv) · [Feature robustness](feature_robustness.csv)

The selected ensemble retained all 249 historical candidates with structural labels, including all 42 Y, 54 X, 11 Bubble, 113 i-loop and 29 other-complex candidates. It also retained all 14 ambiguous candidates. Its Not-real flags broke down to 212 of 981 in Rac19_A1, 35 of 207 in Rac19_A3 and 129 of 419 in Rac19_A5. [Per-class and sample results](strata.csv) · [Reproduction commands](REPRODUCE.md)
