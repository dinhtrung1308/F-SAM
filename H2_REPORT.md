# H2: robustness to perturbation radius across architectures

> **H2:** For WideResNet-28-10 trained on CIFAR-100 for 200 epochs, increasing the training perturbation radius from 0.2 to 0.4 produces a smaller decrease in final test accuracy with F-SAM than with SAM.

## Conclusion

**Preliminary descriptive support for H2**.

Verified seed comparisons: 1/1.

Mean robustness advantage: **+0.550 pp**.

No training-seed confidence interval is available. One seed is a descriptive comparison; three or more complete seeds with nonzero sample SD are needed for this report’s interval.

A reference-radius accuracy advantage alone does not test radius robustness. Missing larger-radius runs leave H2 pending. No result is inferred from a different architecture or the earlier corruption study.

## Rationale and hypothesis construction

Li et al. report reduced radius sensitivity in Section 6.3.2 and show ResNet-18 training curves in Appendix A6. Their paper already evaluates WRN-28-10 at its usual radius. This experiment extends the radius-change comparison to WRN-28-10, rather than claiming its first evaluation with F-SAM. The prediction is restricted to increasing rho from 0.2 to 0.4.

For method m and seed i, define D(m,i) = accuracy(m,i,0.2) − accuracy(m,i,0.4). The primary effect is T(i) = D(SAM,i) − D(F-SAM,i). Positive T means that F-SAM retains more accuracy under the prescribed increase in radius. This also equals the F-SAM–SAM accuracy gap at 0.4 minus that gap at 0.2. Negative drops mean accuracy improved; they are retained rather than clipped to zero.

## Fixed protocol

Standard-depth WideResNet-28-10 (four residual units in each of three groups), CIFAR-100 train/test splits 50,000/10,000; SAM and F-SAM at rho 0.2 and 0.4. Each configuration starts from random weights and trains 200 epochs with batch 128, LR 0.05, cosine schedule, momentum 0.9, weight decay 0.001, flipping, cropping, normalization and Cutout. F-SAM sigma is 1 and lambda is 0.9, fixed across radii. No pretrained initialization. Final epoch is the selected endpoint. The radius is used during training; each radius requires a separate run.

The architecture key is `WideResNet28x10Standard`. The older key `WideResNet28x10` adds an extra residual unit per group; its historical checkpoints are preserved but excluded from this standard-depth study. H2 uses a separate training root and protocol metadata.

## Run status and measured results

| Seed | Optimizer | Radius | Status | Final test accuracy (%) | Test loss | Training hours |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | SAM | 0.2 | complete | 85.070 | 0.536 | 12.893 |
| 1 | SAM | 0.4 | complete | 84.440 | 0.534 | 12.891 |
| 1 | F-SAM | 0.2 | complete | 84.680 | 0.537 | 13.011 |
| 1 | F-SAM | 0.4 | complete | 84.600 | 0.529 | 13.017 |

Training hours exclude validation, checkpointing and other overhead.

| Seed | SAM drop (pp) | F-SAM drop (pp) | T: SAM drop − F-SAM drop (pp) | Initialization match | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.630 | 0.080 | 0.550 | True | complete |

![H2_radius_accuracy.png](reports/h2_radius/H2_radius_accuracy.png)


![H2_radius_drop.png](reports/h2_radius/H2_radius_drop.png)


![H2_learning_curves.png](reports/h2_radius/H2_learning_curves.png)


## Writing the results

After completing all four configurations for each requested seed, use: “On WRN-28-10, increasing rho from 0.2 to 0.4 changed SAM accuracy from [a]% to [b]% and F-SAM accuracy from [c]% to [d]%. The corresponding drops were [D_SAM] and [D_FSAM] percentage points. F-SAM’s radius-robustness advantage was [T] pp across [n] training seeds [with a 95% paired interval of L to U, when estimable]. These results [provide preliminary support / support / are inconclusive / oppose] H2.” Replace every bracket using measured values.

If T is positive for one seed, describe preliminary support for this radius increase. If T is zero or negative, the directional prediction is not supported by that observation. With an estimated interval, an interval above zero supports H2, below zero opposes it, and one spanning zero is inconclusive, conditional on the statistical assumptions. Do not substitute a favorable single-radius accuracy gap for the primary interaction.

## Limits and reproducibility

Inference assumes independent training seeds and approximately normal paired radius-response differences. The interval describes training variability conditional on this fixed test set. It is estimated only with at least three complete seeds and nonzero sample SD.

The reference radius is fixed, not assumed optimal for WRN. A two-radius test does not establish low sensitivity over a full radius sweep, all architectures, or all datasets. This is a controlled extension, not a bit-for-bit reproduction of the published numbers. Settings must not be changed after inspecting test results. The inherited trainer evaluates the test set each epoch; disclose this and use the final checkpoint, not historical `best_prec1`. A training-derived validation split would strengthen a future confirmatory study.

The statistical unit is one independent seed’s matched quartet, not four independent replications or 10,000 independent training trials. The analyzer verifies metadata, 200 completed epochs, optimizer settings, cosine trace, final metrics, strict checkpoint shapes, distinct final weights, and identical initial tensors across all four runs. Matching initialization and saved settings do not independently reconstruct historical minibatch order or augmentation draws.

See [H2_README.md](H2_README.md). Machine-readable outputs: `reports/h2_radius`. No training or dataset download is launched by this report command.

## References

- [Li et al. (2024), Friendly Sharpness-Aware Minimization, Sections 6.1 and 6.3.2 and Appendix A6](https://arxiv.org/html/2403.12350v1).
- [Wide Residual Networks: original depth and group construction](https://github.com/szagoruyko/wide-residual-networks/blob/master/models/wide-resnet.lua).
