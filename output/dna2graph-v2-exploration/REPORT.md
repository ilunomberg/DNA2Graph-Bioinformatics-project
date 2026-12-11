# DNA2Graph classification across samples

**The best tested configuration at the 100% validation cutoff flagged 460 false detections (4.3%) while keeping all 1,688 real structures and all 98 ambiguous candidates across three held-out sample groups.** It used Federico’s v2 graph features and ran a ResNet18 on 4.8% of candidates. The best graph-only configuration with zero protected test flags removed 324 false detections (3.0%).

## How the samples were held out

I held out Rac19 A1, A3 and A5 in turn. Each model trained on training TIFFs from the other two groups, and I set the cutoff on separate validation TIFFs from those two groups. Each cutoff kept 100% of the real and ambiguous candidates in validation. I then applied it to every TIFF in the held-out group. The comparison uses the same archived nonlinear candidates throughout. There were 10,660 false detections, 1,688 confirmed real structures and 98 ambiguous candidates in the three holdouts combined.

I fitted 32 tabular models and 12 graph neural models across those three holdouts and the historical TIFF split. I compared 198 scoring configurations, including blends of graph and CNN scores, at the baseline cutoff and with an extra safety margin. Federico’s shipped classifier was available as a reference. The cross-sample table uses models trained on known source TIFFs because the shipped checkpoint has no list of training samples. [Full results by holdout](outer_comparison.csv) · [Pooled counts](sample_holdout_totals.csv)

## What worked across samples

| Model at the 100% validation cutoff | False detections flagged | Real flagged | Ambiguous flagged | Candidates sent to CNN |
|---|---:|---:|---:|---:|
| Our graph features | 1,655 (15.5%) | 12 | 3 | 0% |
| Federico’s 300 graph features, refit on our labels | 489 (4.6%) | 2 | 0 | 0% |
| **Federico’s features with equal training weight per sample** | **324 (3.0%)** | **0** | **0** | **0%** |
| Federico’s features with 24 direction and bounding-box fields removed | 172 (1.6%) | 0 | 0 | 0% |
| Compact 65-feature graph classifier | 295 (2.8%) | 2 | 0 | 0% |
| Walk pooling | 1,463 (13.7%) | 9 | 5 | 0% |
| Walk graph neural network | 1,784 (16.7%) | 6 | 4 | 0% |
| ResNet18 alone | 1,748 (16.4%) | 24 | 8 | 100% |
| **Federico’s features + selective ResNet18** | **460 (4.3%)** | **0** | **0** | **4.8%** |

![Graph and CNN models and how the selective approach changes with more CNN calls](exploration.png)

**Graph-only.** Federico’s 300 measurements summarize the walks along a molecule. Giving the two training samples equal total weight kept both the real structures that the ordinary refit would have flagged, while reducing the number of false detections flagged from 489 to 324. Dropping direction-related fields also kept every real structure in these holdouts, with a smaller reduction in false detections. In a separate check on the historical test TIFFs, the graph neural network flagged 185 of 1,607 false detections with zero protected flags. The best prior blend of graph, grayscale and CNN scores flagged 539 on those TIFFs with zero protected flags.

**Graph neural network.** I represented each uninterrupted walk as a node and linked walks that meet at a junction. The neural network learned from a walk’s shape and from how neighboring walks connect. Adding those connections to the walk-pooling model increased false-detection flags from 1,463 to 1,784 and reduced real errors from nine to six. It still lost real structures on two of the three held-out groups.

**Selective CNN.** The graph model scores every candidate. A candidate reaches ResNet18 when its graph score is at or above the 90th percentile of the validation graph scores. The final score is 80% graph rank and 20% CNN rank. All candidates below the graph gate are kept. The 90th percentile sent 599 of 12,446 held-out candidates to the CNN because the score distributions shifted between groups. The gain over the best graph-only model came mainly from A5. The two approaches shared 227 false detections, with 97 flagged only by the graph-only model and 233 only by the selective CNN. Across the three holdouts, the same fusion with wider gates flagged 635 false detections and also flagged one real structure and one ambiguous candidate.

| Held-out sample | False detections available | Equal-sample graph flagged | Selective CNN flagged | CNN calls |
|---|---:|---:|---:|---:|
| Rac19 A1 | 6,312 | 137 (2.2%) | 145 (2.3%) | 218 of 7,422 (2.9%) |
| Rac19 A3 | 1,514 | 27 (1.8%) | 14 (0.9%) | 55 of 1,738 (3.2%) |
| Rac19 A5 | 2,834 | 160 (5.6%) | 301 (10.6%) | 326 of 3,286 (9.9%) |

## Compute and sensitivity checks

- **CNN replay.** Running the actual checkpoints on the selected images reproduced all threshold decisions. Summed median CNN scoring time fell from 3.77 to 0.19 seconds on the laptop RTX 3070 Ti with cached images and batches of 64. Graph extraction and image loading sit outside that timing. [Replay timings](actual_cnn_replay.csv)
- **Graph feature extraction.** The full 300-feature v2 extraction took 18.9 ms per candidate, compared with 4.3 ms for the 65 compact features plus walk graph construction, on one CPU thread over 256 decoded candidates. In a separate calibration policy with an extra margin, the compact graph + selective CNN flagged 487 false detections (4.6%) with zero protected flags and used the CNN on 19.8% of candidates. These are component timings. [Extraction timings](feature_extraction_cost.json) · [Both calibration policies](sample_holdout_totals.csv)
- **Orientation and scale.** A 90° turn changed 13 of 256 decisions for Federico’s shipped classifier at its default cutoff and zero for the compact classifier at its conservative cutoff. Rescaling the same decoded walks changed decisions for both. The test altered trace coordinates while keeping the original segmentation. [Perturbation results](graph_sensitivity.csv)
- **A few labels from a new sample.** I repeated an experiment 30 times, reserving separate TIFFs to raise the cutoff using up to 16 labelled TIFFs from each target sample. For the graph neural network, the median fell from eight protected flags to three, and false-detection flagging fell from 17.4% to 9.0%. The selective CNN and equal-sample graph both had zero protected flags in all 30 repeats with or without the extra calibration. The repeats reuse these same three sample groups. [Calibration results](target_calibration_summary.csv)

## What the holdouts establish

The two highlighted models were identified after comparing results from the three holdouts. They each flagged protected candidates in some grouped validation folds. When I used only the other samples’ validation TIFFs to choose a model for each holdout, the graph-only, selective CNN and full CNN blend selection strategies flagged 11, 11 and 8 real structures, respectively. The zero-loss results are therefore candidates for a prospective check. The selective CNN and the equal-sample graph model are the two configurations to freeze for that comparison. These experiments cover three groups from one available dataset. Transfer to another biological source or image acquisition remains untested. [Grouped validation results](grouped_validation.csv) · [Frozen cutoffs and selections](locked_exploration.json)

## Reproduce the analysis

Run from the workspace with the archived candidate dataset and the caches from the [v2 comparison](../dna2graph-v2-comparison/REPORT.md). Use the existing CPU environment for tabular work, the CUDA `vision` environment for graph neural training and checkpoint replay, and the pinned v2 environment for scoring the shipped checkpoint.

```powershell
$exploration = 'data/dna2graph-v2-exploration'
$visionPython = 'C:/Users/ilan/.conda/envs/vision/python.exe'
$v2Python = 'data/dna2graph-v2-model-env/Scripts/python.exe'
$upstreamV2 = 'C:/Users/ilan/Downloads/DNA2Graph_v2.0/DNA2Graph_v2.0'

python -B -m scripts.classification_pilot.v2_explore_graphs --out $exploration
python -B -m scripts.classification_pilot.v2_explore_tabular --out $exploration
& $visionPython -B -m scripts.classification_pilot.v2_explore_gnn --out $exploration
python -B -m scripts.classification_pilot.v2_explore_compare lock --work $exploration
python -B -m scripts.classification_pilot.v2_explore_compare assess --work $exploration
& $visionPython -B -m scripts.classification_pilot.v2_explore_replay --work $exploration
python -B -m scripts.classification_pilot.v2_explore_perturbations extract --work $exploration --upstream $upstreamV2
& $v2Python -B -m scripts.classification_pilot.v2_explore_perturbations score --work $exploration --upstream $upstreamV2
python -B -m scripts.classification_pilot.v2_explore_perturbations summarize --work $exploration
python -B -m scripts.classification_pilot.v2_explore_calibration --work $exploration
python -B -m scripts.classification_pilot.v2_explore_plot
```
