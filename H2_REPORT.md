# H2: post-training directional weight sensitivity

> **H2:** F-SAM-trained models exhibit a smaller mean increase in test cross-entropy under random, globally L2-normalized weight perturbations than SAM-trained models.

## Conclusion

**Mixed evidence: H2 is not consistently supported across both tested checkpoint pairs.**

| Architecture | Mean SAM − F-SAM loss-change contrast | Directional SD | Descriptive decision |
| --- | --- | --- | --- |
| ResNet-18 | -0.0000040763 | 0.0005791734 | not_supported |
| VGG16-BN | +0.0002252104 | 0.0007560319 | descriptive_support |

Contrasts are cross-entropy units per test example. A positive value favors H2. The architectures are evaluated separately and are not pooled as independent training seeds. Directional SD describes the sampled perturbations conditional on saved weights; no statistical significance across training repetitions is claimed.

## Study and evaluation

This complements the F-SAM paper’s Appendix A7 landscape analysis using fixed random weight directions rather than Hessian eigenvalues. Existing final-epoch H4 SVHN checkpoints are reused: SGD, SAM and F-SAM for ResNet-18, then VGG16-BN. All models were trained for 200 epochs; each architecture uses one matched training seed, recorded in its provenance. There are zero additional training epochs, backward passes or optimizer updates.

The primary comparison is SAM versus F-SAM; SGD is an additional reference. A shared random subset of 2,000 SVHN test images is selected without replacement with evaluation seed 42. Each saved model is evaluated clean and under 10 shared Gaussian directions at global L2 radii 0.1, 0.5, 1.0 and 2.0. The same direction is used at each radius and matched across optimizers within an architecture. All parameters, including biases and BatchNorm affine weights, are included; buffers are fixed. Preprocessing maps pixels to [-1,1] with mean/std (0.5,0.5,0.5).

For each direction and radius, loss change is CE(perturbed weights) minus CE(original weights). T is the equally weighted mean of SAM change minus F-SAM change over the four radii and 10 directions. Signed negative changes are retained. Inference is deterministic float32 with TF32 disabled.

## Measured results

### ResNet-18

| Optimizer | Subset accuracy (%) | Subset CE | Full-test accuracy (%) |
| --- | --- | --- | --- |
| SGD | 96.4000 | 0.14878200 | 96.2892 |
| SAM | 96.9500 | 0.11868891 | 96.7886 |
| F-SAM | 97.0500 | 0.11824159 | 96.7770 |

| Radius | SGD mean ΔCE | SAM mean ΔCE ± SD | F-SAM mean ΔCE ± SD | SAM − F-SAM |
| --- | --- | --- | --- | --- |
| 0.1 | +0.0000299673 | -0.0000179985 ± 0.0000394325 | -0.0000086655 ± 0.0000521600 | -0.0000093330 |
| 0.5 | +0.0002128635 | -0.0000664443 ± 0.0002017375 | -0.0000372706 ± 0.0002548088 | -0.0000291737 |
| 1.0 | +0.0005862394 | -0.0000977250 ± 0.0003976391 | -0.0000579049 ± 0.0004811493 | -0.0000398200 |
| 2.0 | +0.0020260147 | +0.0000133048 ± 0.0007755899 | -0.0000487166 ± 0.0009022416 | +0.0000620214 |

Across the prescribed directions and radii, ResNet-18 had mean signed loss changes of -0.0000422158 for SAM and -0.0000381394 for F-SAM. The primary contrast was **-0.0000040763**, giving **not_supported** for this trained checkpoint pair.

Both average signed changes are negative: the sampled perturbations reduced test loss on average. This comparison ranks signed loss changes, not absolute sensitivity. It does not isolate curvature or demonstrate flatter minima.

Artifacts: [configuration and checkpoint audit](reports/h2/resnet18/config.json), [raw measurements](reports/h2/resnet18/direction_results.csv), [per-radius statistics](reports/h2/resnet18/summary.csv), [paired directional contrasts](reports/h2/resnet18/paired_directions.csv).

### VGG16-BN

| Optimizer | Subset accuracy (%) | Subset CE | Full-test accuracy (%) |
| --- | --- | --- | --- |
| SGD | 96.0000 | 0.17454287 | 95.8474 |
| SAM | 96.8000 | 0.14784972 | 96.7079 |
| F-SAM | 96.2000 | 0.15422615 | 96.6426 |

| Radius | SGD mean ΔCE | SAM mean ΔCE ± SD | F-SAM mean ΔCE ± SD | SAM − F-SAM |
| --- | --- | --- | --- | --- |
| 0.1 | +0.0000260908 | +0.0000207951 ± 0.0000693631 | +0.0000245797 ± 0.0000675669 | -0.0000037846 |
| 0.5 | +0.0000171039 | +0.0000158243 ± 0.0003501081 | -0.0000205134 ± 0.0003275884 | +0.0000363378 |
| 1.0 | -0.0002466316 | -0.0001703811 ± 0.0006854729 | -0.0003573950 ± 0.0006531877 | +0.0001870139 |
| 2.0 | -0.0014902804 | -0.0011661506 ± 0.0012600662 | -0.0018474254 ± 0.0013457177 | +0.0006812747 |

Across the prescribed directions and radii, VGG16-BN had mean signed loss changes of -0.0003249781 for SAM and -0.0005501885 for F-SAM. The primary contrast was **+0.0002252104**, giving **descriptive_support** for this trained checkpoint pair.

Both average signed changes are negative: the sampled perturbations reduced test loss on average. This comparison ranks signed loss changes, not absolute sensitivity. It does not isolate curvature or demonstrate flatter minima.

Here the positive contrast arises from a larger average loss decrease for F-SAM, rather than smaller deterioration when both losses increase. Retain that distinction when describing support for the predefined metric.

Artifacts: [configuration and checkpoint audit](reports/h2/VGG16BN/config.json), [raw measurements](reports/h2/VGG16BN/direction_results.csv), [per-radius statistics](reports/h2/VGG16BN/summary.csv), [paired directional contrasts](reports/h2/VGG16BN/paired_directions.csv).

## Consolidated figures

![H2_loss_increase.png](reports/h2/H2_loss_increase.png)

![H2_accuracy_drop.png](reports/h2/H2_accuracy_drop.png)

## Training provenance

The checkpoints use the H4 protocol: batch 128; initial LR 0.05 with cosine scheduling; momentum 0.9; weight decay 0.001. SAM/F-SAM used training radius 0.1; F-SAM used sigma 1 and lambda 0.6. Initialization tensors match across optimizers within each architecture. These are existing final-epoch checkpoints.

- **ResNet-18 / SGD**, training seed 1: `/home/trung/Desktop/f-sam-bing/F-SAM/results/SGD/SVHN/resnet18/SGD_plain_lr0.05_200_resnet18_bz128_wd0.001_SVHN_cosine_seed1/checkpoints/model.th`. SHA256: `548a13823f6812d16cf9ff1e156dd0cb347c9399b710ff73e5fbb4cca2dc56b0`.
- **ResNet-18 / SAM**, training seed 1: `/home/trung/Desktop/f-sam-bing/F-SAM/results/SAM/SVHN/resnet18/SAM_plain_0.1_1_0.6_200_resnet18_bz128_wd0.001_SVHN_cosine_seed1/checkpoints/model.th`. SHA256: `a6ecc5afd8ee4e8438eaf710a54d2a101624b2915e4936b731078427ef043ea8`.
- **ResNet-18 / F-SAM**, training seed 1: `/home/trung/Desktop/f-sam-bing/F-SAM/results/FriendlySAM/SVHN/resnet18/FriendlySAM_plain_0.1_1_0.6_200_resnet18_bz128_wd0.001_SVHN_cosine_seed1/checkpoints/model.th`. SHA256: `f1856bfc2776ef399a2261cdc505113673677f881eb555a6d1b8facad55836e0`.
- **VGG16-BN / SGD**, training seed 1: `/home/trung/Desktop/f-sam-bing/F-SAM/results/SGD/SVHN/VGG16BN/SGD_plain_lr0.05_200_VGG16BN_bz128_wd0.001_SVHN_cosine_seed1/checkpoints/model.th`. SHA256: `92220333de66b26d53e1190328e89a44bec2aa89f0d45464c9b5b6945e7ae845`.
- **VGG16-BN / SAM**, training seed 1: `/home/trung/Desktop/f-sam-bing/F-SAM/results/SAM/SVHN/VGG16BN/SAM_plain_0.1_1_0.6_200_VGG16BN_bz128_wd0.001_SVHN_cosine_seed1/checkpoints/model.th`. SHA256: `b2c95a20d7c3fea0d3231f11cc661fb2aec7c56f7209e96f5c586bdba1991512`.
- **VGG16-BN / F-SAM**, training seed 1: `/home/trung/Desktop/f-sam-bing/F-SAM/results/FriendlySAM/SVHN/VGG16BN/FriendlySAM_plain_0.1_1_0.6_200_VGG16BN_bz128_wd0.001_SVHN_cosine_seed1/checkpoints/model.th`. SHA256: `f149c3d53e8ce496c79c7d4ca617f679ff26e4f65017c72a015a5d471f6dae96`.

## Runtime and implementation verification

Measured main-evaluation wall times, including auditing, full-test checks and plotting: ResNet-18 95.6 s; VGG16-BN 94.0 s. Total recorded process time: **189.6 s (3.16 min)**.

All six models also received a full 26,032-image clean evaluation and were checked against their final training-log accuracy and loss. These full-test checks validate checkpoint loading; the H2 sensitivity experiment still uses the fixed 2,000-image subset. A separate smaller pilot validated integration without changing the main protocol.

Checks verify matching initial states and training metadata, strict checkpoint loading, shared subset indices, parameter layout and direction hashes, unit direction norms and effective applied perturbation norms, unchanged BatchNorm buffers, exact parameter restoration, absent gradients, and source checkpoint hashes before and after evaluation. The original checkpoint files, trainer and optimizer implementations are unchanged.

## Limitations and report wording

One checkpoint pair per architecture cannot establish a consistent effect over independent training seeds. The 10 directions measure conditional directional variability. Different architectures have different parameterizations, so raw loss changes do not rank their intrinsic flatness. Random one-sided changes contain both gradient and curvature contributions; they are not worst-case sharpness or Hessian eigenvalues. The four radii and one subset define this evaluation; small or negative changes must be reported as observed. No radii, directions, checkpoints or architectures were selected based on favorable outcomes.

Use the per-architecture results paragraphs above in the report, followed by the overall conclusion. Describe a positive contrast as descriptive support under this fixed protocol, not statistical confirmation or a universal flatness claim. If signs differ between architectures, retain both and report mixed evidence.

## Reproduce and inspect

This is the single consolidated H2 report. Completed main artifacts are stored under `reports/h2/resnet18` and `reports/h2/VGG16BN`. Each architecture keeps its raw measurements, per-radius statistics, paired contrasts, result and immutable evaluation configuration. Original command paths in configuration files record where evaluation actually ran, before consolidation.

Regenerate this report and the two combined figures from the saved measurements (no inference or training):

```bash
conda activate fsam
bash run_h2.sh report
```

Repeat the fixed evaluation into a fresh artifact folder using the same saved checkpoints:

```bash
OUTPUT_ROOT=reports/h2_repeat REPORT=H2_repeat_REPORT.md bash run_h2.sh all
```

Use `bash run_h2.sh resnet18` or `bash run_h2.sh VGG16BN` for a single architecture with a fresh output root. `bash run_h2.sh pilot` is optional validation only. The wrapper supports `PYTHON`, `DEVICE`, `TRAINING_SEED`, `DATA_ROOT`, `OUTPUT_ROOT` and `REPORT`. It never starts model training. Run all repository checks with `python -m unittest discover -s tests -v`.

The main results retain only the completed fixed-protocol measurements. Redundant standalone reports and architecture-specific figures were removed. `reports/h2/manifest.json` records hashes of retained raw files.

[Friendly Sharpness-Aware Minimization, Appendix A7](https://arxiv.org/html/2403.12350v1).


[Consolidated validation and precision-check history](reports/h2/verification_history.json). Pilot and interrupted-run outputs are excluded from the main results.


## Baseline precision verification

- VGG16-BN SAM: H2-precision clean accuracy 96.707898%; historical-convolution-precision accuracy 96.704057%, reproducing the training log.

These rechecks validate checkpoint provenance. H2 consistently retains its original TF32-disabled precision, samples, directions, radii and primary metric. Per-model details are recorded in config.json. No sensitivity result is selected using the alternative precision.
