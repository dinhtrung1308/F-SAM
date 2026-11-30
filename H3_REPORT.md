# H3: generalization to unseen image corruptions

**Status: protocol and report template. The new benchmark study has not been
completed. Bracketed results must be filled from the five-pair evaluation.**

## Hypothesis

> **H3:** Under matched training conditions on CIFAR-100, ResNet-18 models
> trained with F-SAM achieve higher mean classification accuracy on unseen
> CIFAR-100-C image corruptions than models trained with SAM.

The prediction concerns mean corrupted-image accuracy over a fixed benchmark
suite. It does not require F-SAM to outperform at every individual condition.
“Unseen” means evaluation corruptions are excluded from training, tuning, and
checkpoint selection. The null hypothesis is that the expected paired advantage
in the primary endpoint is zero or negative.

## Motivation

Li et al. (2024) investigate F-SAM's generalization and robustness in other
settings [1]. Their results motivate testing whether benefits extend to
inference-time image corruptions. This experiment evaluates that extension
directly; robustness to label noise or an optimizer perturbation radius does
not establish robustness to corrupted pixels.

## Experimental design

The planned comparison uses five independently trained SAM/F-SAM ResNet-18
pairs on CIFAR-100. Within each pair, initialization, data procedure, budget,
batch size, and checkpoint-selection rule are matched. Both methods use 200
epochs, batch size 128, initial learning rate 0.05 with a cosine schedule,
momentum 0.9, weight decay 0.001, and rho 0.2. F-SAM uses sigma 1 and lambda 0.6.
The common training pipeline uses flipping, cropping, normalization, and Cutout,
without benchmark corruption augmentation. The last completed epoch is the
fixed checkpoint rule; logs must verify all training runs completed the budget.

Each checkpoint is evaluated on clean CIFAR-100 and the 15 fixed CIFAR-100-C
corruptions at all five severity levels [2]. Each condition contains all 10,000
test images. Models share the same evaluation inputs and normalization and
receive no test-time augmentation, training, or adaptation. Exact commands,
checkpoint identities, data hashes, versions, and device are recorded in the
generated `metadata.json`. See [H3_README.md](H3_README.md) for the full protocol.

## Outcomes and analysis

For each training pair, the primary endpoint is the difference between F-SAM
and SAM in mean accuracy, equally weighting the 75 corruption/severity
conditions. The primary effect is the mean of the five paired differences.
A two-sided 95% paired Student t interval quantifies uncertainty across training
pairs, conditional on a fixed test set, independent training pairs, and
approximately normal paired differences. Images and corruption conditions are
not counted as independent training replicates.

An interval entirely above zero provides evidence supporting H3; an interval
entirely below zero provides evidence against the predicted advantage. An
interval containing zero is inconclusive. Report the magnitude and practical
importance of the effect regardless of the decision.

Clean accuracy, clean-relative accuracy degradation, and per-corruption and
per-severity results are secondary outcomes. They help distinguish better
absolute corrupted-image performance from smaller sensitivity relative to clean
performance. They do not replace the primary endpoint after inspection.

## Results — to be completed

| Measure | SAM | F-SAM | Paired difference or comparison |
| --- | --- | --- | --- |
| Mean clean accuracy (%) | [measured] | [measured] | [measured] |
| Mean corrupted accuracy (%) | [measured] | [measured] | [F-SAM minus SAM, pp] |
| Mean clean-relative degradation (pp) | [measured] | [measured] | [SAM drop minus F-SAM drop, pp] |

**Primary paired 95% confidence interval:** [lower, upper] pp.

**Hypothesis decision:** [supports H3 / inconclusive / opposes H3], conditional
on the specified design, training provenance, and statistical assumptions.

Insert the generated per-training-pair table and accuracy-by-severity figure.
Report all 75 conditions in a table or supplement. Explain that figure error
bars show training-seed standard deviation, whereas the primary interval is
computed from the paired differences.

### Results paragraph template

“Across five matched training pairs, SAM achieved a mean CIFAR-100-C accuracy
of [A]%, while F-SAM achieved [B]%. The mean paired advantage of F-SAM was
[D] percentage points, with a two-sided 95% paired t interval of [L, U]. This
result [supported H3 / was inconclusive / opposed the predicted advantage].
Clean accuracy was [C_SAM]% and [C_FSAM]%, respectively. The secondary
clean-relative degradation comparison showed [measured pattern]. Individual
corruption and severity results are provided to describe variation in the
effect without changing the primary analysis.”

## Discussion and limitations — to be completed

Discuss the measured primary effect and interval, the size of the improvement,
variation across conditions, and whether the secondary degradation comparison
agrees with absolute corrupted accuracy. Explain any discrepancy.

The study is limited to one architecture, one training dataset, a fixed
corruption benchmark, and five training pairs. The small number of training
pairs limits precision and assessment of the t-interval assumptions. A result
on this benchmark does not establish universal distribution-shift robustness
or a causal mechanism involving weight-space flatness. Report protocol
deviations and any prior exposure to the benchmark or use of its results
during model selection. These files specify a plan, not a formal preregistration.

## Conclusion template

“Under the specified CIFAR-100-C protocol, the mean paired corrupted-accuracy
difference was [D] pp with a 95% interval of [L, U]. The findings therefore
[support H3 / remain inconclusive / oppose the predicted advantage] for this
ResNet-18 comparison. [Describe the effect's practical magnitude and secondary
degradation finding.] Broader conclusions require additional architectures,
datasets, and independent training runs.”

## References

1. Li, T., Zhou, P., He, Z., Cheng, X., and Huang, X. (2024).
   [Friendly Sharpness-Aware Minimization](https://arxiv.org/html/2403.12350v1).
   Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition.
2. Hendrycks, D., and Dietterich, T. (2019).
   [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://github.com/hendrycks/robustness).
   ICLR. [CIFAR-100-C data](https://zenodo.org/records/3555552).
