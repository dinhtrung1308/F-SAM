# H1: optimizer comparison on SVHN with two architectures

> **H1:** Under a fixed 200-epoch training protocol on SVHN, F-SAM achieves
> higher final test accuracy than SAM within each of two architectures trained
> from scratch: ResNet-18 and VGG16-BN.

SGD is an additional reference baseline. The primary comparison remains F-SAM
versus SAM; beating SGD alone does not establish H1. This is a separate study
from the [H2 perturbation-radius experiment](H2_README.md).

## 1. Scientific rationale and evaluation

This is a clear, testable **incremental benchmark extension** of Friendly
Sharpness-Aware Minimization. The paper already evaluates several datasets and
transfer learning, so do not claim the first demonstration beyond CIFAR.
Its Section 6.2 fine-tunes an ImageNet-pretrained DeiT-small. Here, two randomly
initialized architectures train entirely on SVHN and predict held-out SVHN
digits. This extends the from-scratch evaluation to street-view digit
recognition; it is not zero-shot transfer from CIFAR to SVHN. SVHN itself
contains natural-scene images.

Use final-epoch test accuracy after 200 epochs. For each architecture and seed:

- Primary effect: `accuracy(F-SAM) - accuracy(SAM)`, in percentage points (pp).
- Secondary comparisons: `accuracy(F-SAM) - accuracy(SGD)` and `accuracy(SAM) - accuracy(SGD)`.
- Additional evidence: final test cross-entropy, learning curves, and measured training time.

Report each architecture separately. Positive mean primary effects within
**both** architectures provide descriptive support for the broader prediction.
Mixed signs do not support it across both architectures. Architectures are not
independent training repetitions and must not be pooled to estimate seed
variability. One seed per configuration gives preliminary evidence only.

**Study history matters:** the original ResNet-18 SAM/F-SAM results were already
available before adding VGG16-BN and SGD. This expansion is exploratory, not a
preregistered confirmation. The original measured difference remains in the
[report](H1_REPORT.md), even if another architecture gives a positive result.
Do not tune settings or choose architectures based on favorable test results.

## 2. Fixed training protocol

| Setting | Value |
| --- | --- |
| Architectures | Repository `resnet18` and `VGG16BN`, each with 10 outputs |
| Optimizers | SGD, SAM, FriendlySAM for each architecture |
| Configuration count | Six per seed; four currently missing for seed 1 |
| Initialization | Random; matching saved tensors required for each within-architecture seed pair |
| Data | Official cropped SVHN train 73,257; test 26,032; no extra split |
| Epochs / batch size | 200 / 128 for every configuration |
| LR / schedule | 0.05 / cosine, updated each minibatch |
| Momentum / weight decay | 0.9 / 0.001; no Nesterov |
| SAM and F-SAM radius | rho 0.1 |
| F-SAM parameters | sigma 1, lambda 0.6 |
| Preprocessing | ToTensor, then mean/std (0.5,0.5,0.5), mapping pixels to [-1,1] |
| Data augmentation | None: no flips, crops, or Cutout |
| Selection | Final epoch, not the best observed test checkpoint |

These are fixed comparison settings, not independently tuned SVHN optima for
each optimizer. Normalization is a fixed scaling, not empirical SVHN statistics.
Torchvision maps the original SVHN label 10 (digit zero) to 0; do not remap again.
The model implementations are retained, including VGG classifier dropout.
The architecture named `VGG16BN` here is the repository's 32×32-image variant,
not the standard ImageNet model with its much larger classifier.

SGD performs one forward/backward/update per minibatch. SAM and F-SAM perform
two forward/backward passes. Thus equal epochs do not mean equal compute.
The same seed and initialization do not guarantee identical random trajectories
or minibatch orders when dropout consumes different numbers of random draws.
Original CIFAR transforms and SAM/F-SAM update behavior are retained.

## 3. Environment and data

Run commands from the repository root:

```bash
conda activate fsam
python -m pip install -r requirements-h1.txt
bash -n run_h1.sh
DRY_RUN=1 bash run_h1.sh all
```

For a fresh environment, install the original `requirements.txt` first. SciPy
loads the SVHN MATLAB files. Expected files:

```text
datasets/SVHN/train_32x32.mat
datasets/SVHN/test_32x32.mat
```

If missing, download and start training with:

```bash
DOWNLOAD=1 bash run_h1.sh all
```

To download without starting training:

```bash
python - <<'PY'
from torchvision.datasets import SVHN
for split in ('train', 'test'):
    dataset = SVHN('datasets/SVHN', split=split, download=True)
    print(split, len(dataset))
PY
```

If the automatic HTTP download fails, obtain `train_32x32.mat` and
`test_32x32.mat` using the official SVHN page's HTTPS links and place them above.
Torchvision checks integrity. Do not substitute the extra split or full-number
bounding-box dataset.

## 4. Run the expanded experiment manually

```bash
# Preview; does not train or create experiment directories
DRY_RUN=1 bash run_h1.sh all

# Run all missing configurations sequentially
bash run_h1.sh all
```

The launcher audits and skips completed valid runs. Your existing ResNet-18
SAM/F-SAM runs retain their original paths and are reused. It starts only:

1. ResNet-18 + SGD.
2. VGG16-BN + SGD.
3. VGG16-BN + SAM.
4. VGG16-BN + F-SAM.

You can run a smaller selection instead:

```bash
# Only VGG16-BN, all three optimizers
MODELS=VGG16BN bash run_h1.sh all

# Only ResNet-18 with SGD
MODELS=resnet18 bash run_h1.sh sgd

# One optimizer on both architectures
bash run_h1.sh sam
bash run_h1.sh fsam
```

Use one training command at a time. Keep the terminal and computer running;
there are no hidden background workers. A selected-model command analyzes only
that selection; run `python evaluate_h1.py` afterward for the full H1 report.
Do not launch the default `all` command simultaneously with a subset command.

Supported environment overrides: `PYTHON`, `DEVICE`, `ROOT`, `DATA_ROOT`,
`OUTPUT_DIR`, `REPORT`, `SEEDS`, `MODELS`, `DOWNLOAD`, and `DRY_RUN`.
`DATA_ROOT` is the parent folder; the loader appends `SVHN`. Example:

```bash
PYTHON=/home/trung/miniconda3/envs/fsam/bin/python DRY_RUN=1 bash run_h1.sh all

# Separate study root and output files
ROOT=results_svhn_new OUTPUT_DIR=reports/h1_svhn_new REPORT=H1_new_report.md \
  bash run_h1.sh all
```

Each run saves `run_config.json`, `log`, `checkpoints/0.pt` (initial weights),
and `checkpoints/model.th` (final weights) under
`results/<optimizer>/SVHN/<architecture>/...`. Invalid or interrupted runs
block overwrite and are preserved; choose a fresh root if restarting.
A faithful mid-run resume is unavailable because the original checkpoint
format does not save full optimizer state. No prior CIFAR checkpoint is reused.

## 5. Runtime: VGG16-BN versus WideResNet

A short synthetic GPU benchmark on the local **RTX 3070, batch 128, float32**
used three warmup and eight measured steps for each configuration. Extrapolating
its training-step time to 200 epochs gives:

| Architecture | SGD | SAM | F-SAM |
| --- | ---: | ---: | ---: |
| ResNet-18 | 1.39 h | 2.80 h | 2.86 h |
| VGG16-BN | 0.82 h | 1.66 h | 1.74 h |
| WideResNet-28-10 (timing comparison only) | 12.05 h | 24.22 h | 24.47 h |

**These are estimates of training computation, not measured complete SVHN
runs.** They exclude data loading, test evaluation, and checkpoint overhead.
The existing real ResNet-18 SAM/F-SAM logs record approximately 2.87 / 2.90
training hours, excluding evaluation. Short benchmarks can vary with GPU load
and sustained temperature.

VGG16-BN was about **14× faster per training step** than WideResNet-28-10 in
this setup. With the two existing ResNet-18 runs reused, the four new runs total
about **5.6 hours of estimated training computation**; allow roughly **6–8 hours
elapsed** including overhead. Starting all six from an empty root is roughly
11.3 hours of computation, so allow about **12–15 hours elapsed**. These are
planning estimates, not guarantees. Use actual epoch timings to refine them.
No full new training was started during implementation.

Raw benchmark measurements and limitations are in
[`reports/h1_svhn/runtime_benchmark.json`](reports/h1_svhn/runtime_benchmark.json).
This synthetic benchmark contains no H1 accuracy evidence. WideResNet is not
included in the H1 training launcher. Additional seeds multiply the training work.

## 6. Figures, results, and writing the report

The launcher refreshes the report after each completed run. Refresh all six
configurations manually with:

```bash
python evaluate_h1.py

# If you trained three seeds, analyze the same seeds
python evaluate_h1.py --seeds 1 2 3
```

Use `SEEDS="1 2 3" bash run_h1.sh all` to train three seeds: **18 runs** total,
not six. Completed valid runs are skipped. Configure training seeds explicitly;
noise repeats or architectures cannot substitute for independent training seeds.

Outputs in `reports/h1_svhn/`:

- `run_results.csv`: architecture, seed, optimizer, status, final accuracy/loss.
- `pair_results.csv`: all three contrasts within each architecture and seed, with initialization checks.
- `summary.json`: separate primary effects and training-seed SD per architecture, and overall descriptive decision.
- `run_audit.json`: protocol checks, metric curves, and checkpoint/log hashes.
- `H1_final_accuracy.png`: grouped comparison by architecture; missing configurations marked pending.
- `H1_test_curves.png`: accuracy and loss curves separately for each architecture.

[H1_REPORT.md](H1_REPORT.md) is generated from these actual artifacts. Figures
show available completed runs even while other configurations are pending;
missing results are never represented as zero accuracy. Pairwise conclusions
require matching initial weights and data root. Metadata, exactly 200 epochs,
final metric consistency, and strict architecture checkpoint loading are checked.

For the written report:

1. Explain the from-scratch SVHN extension and exploratory scope change.
2. State the two architectures, three optimizers, fixed protocol, and final endpoint.
3. Present the accuracy table and architecture-specific figures.
4. Report F-SAM minus SAM as the primary effect for each architecture.
5. Report both SGD comparisons separately, then assess whether signs agree across architectures.
6. Discuss small effects, seed variability, equal-epoch versus compute budgets,
   and fixed rather than separately tuned hyperparameters.

Suggested results sentence:

> On [architecture], SGD, SAM, and F-SAM achieved [x]%, [y]%, and [z]% final
> accuracy. F-SAM differed from SAM by [d] percentage points across [n] seeds
> (sample SD [s] when n > 1). Across the two architectures, these results
> [provide preliminary support / provide mixed evidence / do not support] H1.

Fill brackets using measured outputs only. Do not select favorable seeds or
substitute `best_prec1` for final accuracy. The inherited trainer evaluates the
test set each epoch; disclose that and avoid using it to tune parameters. A
training-derived validation split and independent repetitions would strengthen
a future confirmatory study. This implementation does not perform significance
tests, and a single seed cannot establish statistical superiority.

## 7. Changes and verification

- `train.py`: proper one-pass standard SGD support and scheduler compatibility;
  original two-pass SAM/F-SAM updates retained.
- `run_h1.sh`: six configurations, architecture/optimizer selection, auditing,
  reuse of completed runs, and report refresh.
- `evaluate_h1.py`: architecture-aware validation, all within-architecture
  pairwise contrasts, separate conclusions, and plots of available results.
- `tests/test_h1_svhn.py`: real MATLAB-loader fixtures, 10-class outputs,
  one-pass SGD versus two-pass SAM/F-SAM, checkpoint compatibility, matching
  initialization, missing results, and mixed architecture outcomes.

```bash
python -m unittest discover -s tests -v
```

Synthetic test fixtures verify implementation; they are not experimental results.
H2 is now the separate WRN-28-10 perturbation-radius experiment; see H2_README.md.

## References

- [Friendly Sharpness-Aware Minimization, Sections 6.1–6.2](https://arxiv.org/html/2403.12350v1).
- [Official SVHN dataset](https://ufldl.stanford.edu/housenumbers/).
- [Torchvision 0.15 SVHN documentation](https://docs.pytorch.org/vision/0.15/generated/torchvision.datasets.SVHN.html).
