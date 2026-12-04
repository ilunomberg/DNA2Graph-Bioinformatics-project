# Reproduce the nonlinear binary classifier study

Run the commands from the workspace root. The study reads the existing benchmark, caches and archived scores under `data`. Choose fresh output directories to repeat the run. The scripts keep model checkpoints and intermediate scores in the run directory and write the comparison tables and chart to the results directory.

```powershell
$cpuPython = 'C:/tools/Anaconda3/python.exe'
$cudaPython = 'C:/Users/ilan/.conda/envs/vision/python.exe'
$binaryRun = 'data/classification-binary-reproduction'
$binaryResults = 'output/nonlinear-binary-reproduction'

& $cpuPython -B -m scripts.classification_pilot.binary_study fit --out $binaryRun
& $cudaPython -B -m scripts.classification_pilot.binary_cnn fit --out $binaryRun
& $cpuPython -B -m scripts.classification_pilot.binary_results feature-robustness --out $binaryRun --deliver $binaryResults
& $cpuPython -B -m scripts.classification_pilot.binary_results lock --out $binaryRun --deliver $binaryResults
& $cpuPython -B -m scripts.classification_pilot.binary_study test --out $binaryRun
& $cudaPython -B -m scripts.classification_pilot.binary_cnn test --out $binaryRun
& $cpuPython -B -m scripts.classification_pilot.binary_results assess --out $binaryRun --deliver $binaryResults
```

The feature fits use scikit-learn 1.6.1. The CNNs use PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121 on an RTX 3070 Ti Laptop GPU. The pretrained runs use cached torchvision ImageNet weights under `data/classification-torch-cache`. A repeated fit may vary slightly across GPU configurations. The fit stages skip complete checkpoints in the selected run directory. `binary_cnn` also takes `--only` followed by one or more exact model names from `training_runs.csv`.

## Cohort and inputs

The manifest in `data/classification-pilot-staging` fixes the original `NON_LINEAR` cohort and keeps whole TIFFs together. The 137 training TIFFs contribute 8,715 candidates. The 30 validation TIFFs contribute 1,861 candidates. The 30 historical test TIFFs contribute 1,870 candidates. The binary target assigns `Not-real` its own class and keeps expert labels Y, X, Bubble, i-loop, other-complex, uncertain and wild-card in the protected class. The evaluation reports uncertain and wild-card separately from the five structural labels.

- Feature fits use the cached graph geometry and native grayscale measurements in `data/classification-graph-staging`.
- Image fits use the complete grayscale crop, the archived trace mask, or both. The multiscale fits use the whole crop plus detail windows of 384 and 1,536 native pixels around the same trace-selected center. Most whole crops and masks go through a 256-pixel grid, with 192-pixel grids for local views. `multiscale_full` uses the previous pilot’s 512-pixel whole crop and 256-pixel local views, with its batch size and initial learning rate. Associated views share orientation transforms. The `mask_rgb` input repeats the binary mask across three channels for EfficientNet.
- The previous eight-class reference averages the original `Not-real` scores from the published multiscale and mask-only models. `retain_all` supplies the preservation baseline.

## Training and decision rule

The feature fits cover logistic regression, Extra Trees and histogram gradient boosting. The image fits cover a compact CNN, ResNet18 and EfficientNet-B0. Fit runs use the natural class ratio, square-root inverse frequency weights, full inverse frequency weights, random minority oversampling, random majority undersampling, or additional weighting for rare protected subtypes. Oversampled CNN epochs take more updates because they retain every majority candidate and repeat protected candidates. All CNN checkpoints come from epoch six. Model choice and cutoff setting happen afterward.

For all models a larger score means higher priority for Not-real review. The strict operating point uses the largest validation score among protected candidates as the boundary. The primary policy adds 0.5 in log-odds space to that boundary. The two relaxed policies allow up to 0.5% or 1% of protected validation candidates to be flagged, with ties at the boundary kept. These scores serve as rankings. The odds margin is a fixed transformation of those scores.

For model selection, five TIFF-grouped validation folds each receive cutoffs from the other four. The primary rule first minimizes flagged confirmed structural labels, then flagged uncertain and wild-card labels, then maximizes Not-real flags. The best validation member of each input family supplies one of the ensemble candidates. Additional image and mask members qualify by partial ROC area over the first 1% of protected validation losses. Rank-based ensembles take the mean or minimum of their members’ validation-referenced score percentiles. The final ensemble recipe and cutoffs freeze before the historical test scoring stage. The rank references are reconstructible from the aligned `validation.npz` files in the run directory.

The separate feature robustness check rotates five development TIFF folds. Each run fits on three folds, sets cutoffs on one, and assesses on one. Its outputs measure sensitivity to TIFF assignment within the existing labelled dataset.

## Results files

The run generates candidate-level exports and TIFF assignments locally. The repository includes summary results.

| File | Contents |
|---|---|
| `primary_comparison.csv` | All primary-policy comparisons with cross-fitted validation and historical test counts |
| `policy_results.csv` | All models, thresholds, flag counts and denominators on validation and historical test |
| `strata.csv` | Expert category and sample outcomes at every locked threshold |
| `protected_flags.csv` | Candidate IDs and scores for flagged protected labels |
| `historical_test_review_queue.csv` | Review queue for the validation-selected policy on the historical cohort |
| `historical_test_scores.csv` | All candidate-level historical test scores |
| `ranking_metrics.csv` | Threshold-free metrics and descriptive test ranking at fixed protected flag counts |
| `test_tiff_uncertainty.csv` | TIFF-bootstrap flag-rate intervals and one-sided upper bounds on affected TIFFs |
| `paired_test_deltas.csv` | Paired TIFF-bootstrap comparisons with the previous blend |
| `feature_robustness.csv`, `feature_robustness_by_fold.csv` | Repeated held-TIFF feature comparison |
| `training_runs.csv`, `locked_policies.json` | Fitted configurations, checkpoint paths and frozen policy settings |
