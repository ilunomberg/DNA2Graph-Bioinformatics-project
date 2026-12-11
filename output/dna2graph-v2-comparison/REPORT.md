# Federico’s DNA2Graph v2 classifier compared with ours

**Blend 1962 still gave the best low-loss result on the same 30 test TIFFs. The useful addition from v2 was its graph measurements.** Combining the two graph descriptions gave the best graph-only result with zero protected test flags. No active model kept every protected candidate when an entire sample group was held out in turn.

## What Federico built

The software walks along each segmented molecule and uses its topology to separate linear and nonlinear candidates. For the nonlinear candidates, it calculates 300 measurements from the walks, including length and curvature distributions, tortuosity, orientation histograms, overall shape and how the different walk lengths are distributed. A median imputer and histogram gradient boosting turn those measurements into a shortlist score. The supplied model keeps a candidate when its shortlist score is at least 0.09343. The checkpoint records a 96% recall target, with no training sample list. The CNN in this bundle is wired to produce a segmentation mask upstream.

Our graph-only model uses 40 measurements, with more emphasis on explicit junctions, loops and cycle attachments. Our graph-and-grayscale branch adds 66 brightness and texture measurements from around the trace. Blend 1962 combines that branch with a whole-crop-and-close-up EfficientNet-B0 and a mask EfficientNet-B0. Both approaches use the same family of tree learner for their numeric inputs. The main changes are the measurements, the use of image classifiers in Blend 1962, and the cutoff. [Supplied model and versions](v2_model_provenance.json)

## Same test images and candidates

I replayed the supplied model on ordered walks decoded from the archived ROIs. All 12,446 candidates passed v2's nonlinear gate. Its normal classifier agreed with the batch replay in 23 spot checks. This compares the classifiers on identical candidates. A run starting from raw TIFFs would also measure changes from segmentation and graph correction.

There were 1,607 Not-real candidates, 249 real structures, and 14 ambiguous candidates on the test images. The 100% setting means each model's cutoff kept every real or ambiguous example used to set it in validation.

| Model | Cutoff | Not-real flagged | Real flagged | Ambiguous flagged |
|---|---|---:|---:|---:|
| Federico v2 as supplied | Shipped | 588 (36.6%) | 6 | 2 |
| Federico v2 recalibrated | 100% | 41 (2.6%) | 0 | 0 |
| Our graph features | 100% | 204 (12.7%) | 3 | 0 |
| v2 features with the same learner refitted here | 100% | 153 (9.5%) | 0 | 0 |
| **Both sets of graph features, without image inputs** | **100%** | **236 (14.7%)** | **0** | **0** |
| Federico v2 score + both EfficientNets | 100% | 110 (6.8%) | 0 | 0 |
| Both sets of graph features + both EfficientNets | 100% | 493 (30.7%) | 1 | 0 |
| **Blend 1962** | **100%** | **539 (33.5%)** | **0** | **0** |

The shipped cutoff flagged three Y structures, three i-loops and two uncertain candidates. The combined graph learner flagged 32 more false detections than our graph-only learner with zero protected flags on test. It flagged one protected example in grouped validation. Substituting v2 graph scores for the graph-and-grayscale branch of Blend 1962 did not improve the test trade-off. Blend 1962 was selected in earlier work using these historical test TIFFs, so this is a comparison on the same cohort. [All cutoffs and grouped validation](comparison.csv) · [Results by expert label](comparison_by_label.csv)

![Classifier comparison on the same TIFFs and across held-out samples](v2_comparison.png)

## Holding out an entire sample group

For each of Rac19_A1, A3 and A5, I refit the graph models and a fresh ImageNet-initialized ResNet18 using only training TIFFs from the other two groups. The other groups also supplied the validation TIFFs, including the cutoff and rank references. The held group supplied all test TIFFs. The frozen v2 score is available as a reference, with unknown training overlap. The original Blend 1962 used all three groups during training and was evaluated in the TIFF-held-out comparison above.

| Model at the 100% validation cutoff | Not-real flagged, of 10,660 | Real flagged, of 1,688 | Ambiguous flagged, of 98 |
|---|---:|---:|---:|
| Our graph features | 1,655 (15.5%) | 12 | 3 |
| v2 features refit with the same learner | 489 (4.6%) | 2 | 0 |
| v2 features refit with the shipped tree settings | 753 (7.1%) | 3 | 0 |
| Both graph feature sets | 1,010 (9.5%) | 4 | 1 |
| v2 graph features + grayscale measurements | 1,356 (12.7%) | 5 | 3 |
| Our graph features + ResNet18 | 1,397 (13.1%) | 4 | 2 |
| Both graph feature sets + ResNet18 | 1,324 (12.4%) | 2 | 3 |

The v2 feature refit kept every protected candidate when A1 or A3 was held out and flagged two real structures in A5. The combined graph and ResNet18 model increased false-detection flags from 4.6% to 12.4% compared with the v2 refit. It flagged the same number of real structures overall and three additional ambiguous candidates. These are three groups from the available dataset. A human-to-yeast transfer test would require labelled material from both. [Results by sample](comparison_by_sample.csv) · [Pooled holdout counts](sample_holdout_totals.csv)

## Computational cost

On identical decoded walks, our graph features took **3.9 ms per candidate** on one CPU thread and v2's took **20.6 ms**. The v2 classifier itself took about **0.04 ms** per candidate with the features ready. Its geometry extraction therefore dominates its CPU cost. The two CNNs in Blend 1962 took about **3.2 ms per candidate together** in GPU batches with image inputs already prepared. These measurements exclude segmentation, and the CPU and GPU figures use different hardware and batching. The graph-only route can run on a CPU, with a meaningful trade-off in flagging capacity. [Graph timing](graph_feature_timing.json) · [CNN timing](cnn_timing.json)

## Reproduce the comparison

Run from the workspace with the original classified-candidate caches and the supplied v2 folder accessible. `v2_benchmark_inputs score` uses Python 3.12 with scikit-learn `1.4.1.post1`, NumPy `1.26.4`, SciPy `1.12.0` and joblib `1.4.2`. The other CPU stages use the existing study environment. The two CNN stages use the existing CUDA `vision` environment. In PowerShell, point `$v2` at the supplied folder and `$work` at `data/dna2graph-v2-comparison`.

```powershell
python -B -m scripts.classification_pilot.v2_benchmark_inputs extract --upstream $v2 --out $work
& 'data/dna2graph-v2-model-env/Scripts/python.exe' -B -m scripts.classification_pilot.v2_benchmark_inputs score --upstream $v2 --out $work
python -B -m scripts.classification_pilot.v2_benchmark fit --out $work
& 'C:/Users/ilan/.conda/envs/vision/python.exe' -B -m scripts.classification_pilot.v2_benchmark_cnn fit --out $work
python -B -m scripts.classification_pilot.v2_benchmark_inputs timing --upstream $v2 --out $work
& 'C:/Users/ilan/.conda/envs/vision/python.exe' -B -m scripts.classification_pilot.v2_benchmark_cnn timing --out $work
python -B -m scripts.classification_pilot.v2_benchmark assess --out $work
python -B -m scripts.classification_pilot.v2_benchmark_plot
```
