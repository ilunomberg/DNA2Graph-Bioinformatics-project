# Reproduce the 100%-retention refinement

Run the commands from the workspace root with the original binary run available under `data/classification-binary-staging`. Choose fresh output directories to repeat the search. Checkpoints, feature caches, and prediction files go in the run directory. The fitted models use the same frozen candidate and TIFF assignments as the original study.

```powershell
$cpuPython = 'C:/tools/Anaconda3/python.exe'
$cudaPython = 'C:/Users/ilan/.conda/envs/vision/python.exe'
$refinementRun = 'data/classification-binary-refinement-reproduction'
$refinementResults = 'output/nonlinear-binary-refinement-reproduction'

& $cpuPython -B -m scripts.classification_pilot.binary_refine_fit boost --out $refinementRun --workers 4
& $cudaPython -B -m scripts.classification_pilot.binary_refine_gpu fit --out $refinementRun
& $cpuPython -B -m scripts.classification_pilot.binary_refine_fit heads --out $refinementRun
& $cpuPython -B -m scripts.classification_pilot.binary_refine_results lock --out $refinementRun --deliver $refinementResults
& $cudaPython -B -m scripts.classification_pilot.binary_refine_gpu test --out $refinementRun
& $cpuPython -B -m scripts.classification_pilot.binary_refine_fit test --out $refinementRun
& $cpuPython -B -m scripts.classification_pilot.binary_refine_results assess --out $refinementRun --deliver $refinementResults
& $cpuPython -B -m scripts.classification_pilot.binary_refine_plot --deliver $refinementResults
```

The boosting and GPU fits can run concurrently. `--family mask` and `--family multiscale` limit the GPU stage or the output-layer fit to one EfficientNet-B0 family. The output-layer fit can start once that family's train and validation embeddings exist. Run the stages in the order shown from cutoff locking onward.

## Search and evaluation

- **Histogram boosting.** The 60 settings vary class balancing, learning rate, number and size of trees, leaf size, regularization, histogram bins, and feature sampling. Each was assessed across three rotations of TIFF folds within the original training split. Twelve candidates advanced to two more rotations. Eight finalists were refit on all original training TIFFs. In every rotation, the fit, cutoff, and assessment TIFFs were separate. [Search settings and outcomes](boost_screened.csv) · [Fold results](boost_fold_results.csv)
- **EfficientNet-B0.** Thirty regularized logistic output layers were fit to representations from the original mask and multiscale backbones. The inputs for the output-layer fit came from the original training TIFFs and their 90-degree rotations. Four output layers per input were shortlisted on grouped validation. Five separate continuations started from the original CNN checkpoints and trained for two more epochs. They varied class weighting and used either weighted binary cross-entropy or focal weighting. The rotation scores average predictions at four right-angle orientations. [Mask output layers](mask_head_search.csv) · [Multiscale output layers](multiscale_head_search.csv)
- **Ensembles.** The original member and up to three refinements per input supplied the combinations. A blend uses a weighted average of the members' validation-referenced ranks. With an agreement weight above zero, the lowest rank also contributes to the score. The sweep compared blend weights and agreement weights. Twelve blends advanced to the historical comparison based on grouped validation protection, diversity of members, and flagging capacity. [Ensemble sweep](ensemble_sweep.csv) · [Frozen choices and cutoffs](locked_refinement.json)

All thresholds use the maximum protected calibration score and flag only strictly higher scores. The grouped validation check uses the same five TIFF folds as the previous binary study, with a threshold and any rank references derived from the other four folds. The full validation set sets the cutoffs for the historical comparison. The run freezes all choices and cutoffs before scoring its historical test candidates. GPU and library versions can cause small differences on a repeat fit.
