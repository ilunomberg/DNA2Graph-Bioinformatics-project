# Can tuning catch more false detections at the 100% cutoff?

**The best result with zero protected flags was 539 of 1,607 false detections (33.5%).** The original three-input ensemble flagged 446 (27.8%) at the same cutoff rule. The refined blend flagged **93 more false detections** and preserved **all 249 important structures and all 14 ambiguous candidates** on the 30 historical test TIFFs. Both blends also preserved every protected candidate in grouped validation. [Full results](model_comparison_100.csv)

## The cutoff stayed the same

Each model got its own cutoff using the same rule. We took the highest false-detection score among protected candidates in validation and flagged only scores strictly above it. This keeps 100% of the protected examples used to set the cutoff. The grouped validation check set each cutoff using other TIFF groups. For the historical test, the cutoffs were fixed before scoring the images. [Frozen cutoffs](locked_refinement.json)

| Model | False detections flagged on test | Protected candidates flagged on test | Protected candidates flagged in grouped validation |
|---|---:|---:|---:|
| Original three-input ensemble | 446 of 1,607 (27.8%) | 0 of 263 | 0 of 271 |
| **Refined blend 1962** | **539 of 1,607 (33.5%)** | **0 of 263** | **0 of 271** |
| Blend 883, the grouped-validation pick | 619 of 1,607 (38.5%) | 3 of 263 | 0 of 271 |

![All 48 historical results at the 100% validation cutoff. Bars show the percentage and count of false detections flagged. The right columns show protected flags on test and in grouped validation.](refinement_100_by_model.png)

## What changed in the best observed blend

It uses the same three ways of looking at a candidate. The improvement came from changing two of the models and giving the shape and brightness measurements more influence.

| Input | Model used | Share of the combined rank |
|---|---|---:|
| Shape and brightness measurements | Gradient boosting trained with fewer Not-real examples to balance the classes | 60% |
| Whole grayscale image plus two close-ups | Original multiscale EfficientNet-B0 | 20% |
| Black-and-white trace mask | EfficientNet-B0 fine-tuned with more weight on protected examples | 20% |

The search screened **60 boosting settings**, tested **30 replacement output layers**, continued training **five EfficientNet-B0 variants**, and compared **2,495 ways of combining the scores**. The plot shows the 48 finalists and reference results scored on historical images. [Boosting sweep](boost_screened.csv) · [Ensemble sweep](ensemble_sweep.csv) · [Reproduction instructions](REPRODUCE.md)

Blend 1962 is the strongest candidate to check on fresh images. The 30 test TIFFs had been used in earlier experiments, and Blend 1962 led the comparison after those test results were available. Blend 883 was selected on grouped validation before test scoring. It flagged a Y structure, an i-loop, and an uncertain candidate on test. Keep automatic retention in place and use the refined scores to prioritize review. The assessment command in the reproduction instructions generates the review queue and protected-flag details locally.
