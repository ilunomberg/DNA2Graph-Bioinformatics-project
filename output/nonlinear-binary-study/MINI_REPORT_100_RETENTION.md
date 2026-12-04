# How many false detections can we flag while keeping real structures?

**The three-input ensemble performed best.** On 30 historical test TIFFs, it flagged **446 of 1,607 false detections (27.8%)** and preserved **all 249 important structures and all 14 ambiguous candidates**. It also kept all **271 protected candidates** in the separate grouped validation check.

## How we chose the 100% cutoff

Each model gave every candidate a score. A higher score meant the candidate looked more like a false detection. We found the highest score among the protected validation candidates and used it as the cutoff. Only candidates scoring **above** it were flagged. A candidate tied at the cutoff was kept. This gives 100% retention on the validation examples used to set the cutoff.

We then applied that same cutoff to historical test TIFFs. The bars show how many false detections each model flagged on those images. The two columns on the right show how many protected candidates each model flagged on test and in grouped validation. In grouped validation, each TIFF group was checked using a cutoff set on the other groups.

![False detections flagged by all 37 configurations at the 100% validation cutoff, with protected flags on test and in grouped validation.](retention_100_by_model.png)

## Why the three-input ensemble won

It averaged the rankings from three models. One used graph and grayscale measurements, one used the whole image plus close-ups, and one used the trace mask. It flagged the most false detections among models that kept every protected candidate in both evaluations.

| Model | False detections flagged on test | Protected candidates flagged on test | Protected candidates flagged in grouped validation |
|---|---:|---:|---:|
| **Three-input ensemble** | **446 of 1,607 (27.8%)** | **0** | **0** |
| Previous eight-class blend | 369 of 1,607 (23.0%) | 0 | 1 |
| Features + ResNet18, highest flag count | 649 of 1,607 (40.4%) | 2 | 1 |

Use the winner to prioritize review and keep every candidate in automatic processing. These were review flags on historical data. Automatic removals were zero, and retention on fresh images still needs to be measured.

[Test results](policy_results.csv) · [Grouped validation results](validation_crossfit.csv) · [Full study](REPORT.md)
