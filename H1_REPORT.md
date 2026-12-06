# H1: optimizer comparison on SVHN

> **H1:** Under a fixed 200-epoch training protocol on SVHN, F-SAM achieves higher final test accuracy than SAM within each of two architectures trained from scratch: ResNet-18 and VGG16-BN. SGD is an additional reference baseline.

## Conclusion

**Not supported by the observed accuracy differences**.

- **ResNet-18:** Not supported by the observed accuracy differences. F-SAM minus SAM = **-0.0115 pp**, 1/1 verified seed pairs.
- **VGG16-BN:** Not supported by the observed accuracy differences. F-SAM minus SAM = **-0.0615 pp**, 1/1 verified seed pairs.

Primary comparisons: 2/2 complete. All requested pairwise comparisons: 6/6 complete.
A completed architecture result remains visible while other runs are pending. One training seed gives a descriptive comparison, not statistical confirmation.

## Research question and study status

This is an incremental evaluation of optimizer performance on street-view digits. The paper also investigates transfer learning by fine-tuning ImageNet-pretrained DeiT-small; here both architectures start from random weights and train entirely on SVHN. SVHN contains natural-scene images; this is not zero-shot CIFAR-to-SVHN transfer.

The ResNet-18 SAM/F-SAM runs were available before the scope was extended to a second architecture and SGD. The extension is exploratory, not a preregistered confirmation. The existing results are retained. New comparisons cannot retroactively change the original ResNet-18 observation, and architectures are never pooled as independent seeds.

## Fixed protocol

Full cropped SVHN train/test splits: 73,257 / 26,032; no extra split. ResNet-18 and VGG16-BN each have 10 outputs and use 200 epochs, batch 128, LR 0.05 with per-minibatch cosine scheduling, momentum 0.9, and weight decay 0.001. SGD uses one forward/backward pass; SAM and F-SAM use two, with radius 0.1. F-SAM uses sigma 1 and lambda 0.6. No pretrained weights, flips, crops, or Cutout. ToTensor plus mean/std (0.5,0.5,0.5) maps pixels to [-1,1]. Architecture definitions, including VGG dropout, are retained. These are fixed comparison settings, not independently optimized SVHN hyperparameters for each optimizer.

## Measured results

| Architecture | Seed | Optimizer | Status | Final accuracy (%) | Test loss | Training hours |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | 1 | SGD | complete | 96.2892 | 0.1510 | 1.4227 |
| ResNet-18 | 1 | SAM | complete | 96.7886 | 0.1243 | 2.8652 |
| ResNet-18 | 1 | F-SAM | complete | 96.7770 | 0.1233 | 2.9045 |
| VGG16-BN | 1 | SGD | complete | 95.8474 | 0.2015 | 0.8398 |
| VGG16-BN | 1 | SAM | complete | 96.7041 | 0.1508 | 1.6665 |
| VGG16-BN | 1 | F-SAM | complete | 96.6426 | 0.1513 | 1.7360 |

Training hours exclude evaluation and other overhead. Missing values are not zero.

| Architecture | Seed | Comparison | Role | Accuracy difference (pp) | Initialization match | Status |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | 1 | F-SAM − SAM | primary | -0.0115 | True | complete |
| ResNet-18 | 1 | F-SAM − SGD | secondary | 0.4879 | True | complete |
| ResNet-18 | 1 | SAM − SGD | secondary | 0.4994 | True | complete |
| VGG16-BN | 1 | F-SAM − SAM | primary | -0.0615 | True | complete |
| VGG16-BN | 1 | F-SAM − SGD | secondary | 0.7952 | True | complete |
| VGG16-BN | 1 | SAM − SGD | secondary | 0.8566 | True | complete |

Figures include available completed runs and explicitly mark pending configurations.

![H1_final_accuracy.png](reports/h1_svhn/H1_final_accuracy.png)


![H1_test_curves.png](reports/h1_svhn/H1_test_curves.png)


## How to write the findings

For each architecture, report final accuracies for SGD, SAM, and F-SAM, then F-SAM minus SAM in percentage points. Give the separate F-SAM minus SGD and SAM minus SGD differences as baseline comparisons. Discuss test loss and curves as secondary evidence. H1 receives descriptive support across both architectures only when the mean primary difference is positive within each; mixed signs do not support that broader claim. A win against SGD alone does not establish a win against SAM.

Suggested wording after all runs: “On [architecture], SGD, SAM, and F-SAM achieved [x]%, [y]%, and [z]% final test accuracy. The F-SAM–SAM difference was [d] percentage points across [n] training seeds (SD [s], if n > 1). Across the two architectures, these results [provide preliminary support / provide mixed evidence / do not support] the directional prediction.” Replace brackets only with measured values.

## Limitations and reproducibility

A tiny difference can reflect training variability. This analysis supplies descriptive effects and sample SD across seeds, without significance tests. Default n=1 per configuration does not estimate training variability. Fixed equal epochs do not imply equal compute, and fixed hyperparameters do not establish superiority over separately tuned baselines. The inherited trainer evaluates the test set each epoch; use the final checkpoint, not the historical best accuracy, and do not tune against these test results. Independent repetitions and a training-derived validation split would strengthen inference. The same initialization is checked separately for each architecture and seed. VGG dropout and the different number of forward passes mean identical seeds do not guarantee identical minibatch orders or random trajectories across optimizers.

See [H1_README.md](H1_README.md). Artifacts: `reports/h1_svhn`. `model.th` is the final checkpoint; `best_prec1` is not the selected endpoint. Audits verify configuration, all 200 epochs, final metrics, model shape and hashes; pairwise effects require matching saved initial tensors.

- [Friendly Sharpness-Aware Minimization, Section 6.2](https://arxiv.org/html/2403.12350v1).
- [SVHN dataset](https://ufldl.stanford.edu/housenumbers/).
- [Torchvision SVHN](https://docs.pytorch.org/vision/0.15/generated/torchvision.datasets.SVHN.html).
