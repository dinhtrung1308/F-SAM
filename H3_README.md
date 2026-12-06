# H3: robustness to perturbation radius on WideResNet-28-10

> **H3:** For WideResNet-28-10 trained on CIFAR-100 for 200 epochs, increasing
> the training perturbation radius from 0.2 to 0.4 produces a smaller decrease
> in final test accuracy with F-SAM than with SAM.

This replaces the previous H3 corruption experiment. The current report is
[H3_REPORT.md](H3_REPORT.md). H4 remains the separate SVHN study.

## 1. Why this is a clear hypothesis

The research question is whether F-SAM's advantage in radius robustness extends
from the paper's ResNet-18 investigation to a different architecture. This is a
focused architecture extension. The paper already includes WRN-28-10 accuracy
comparisons, so do not claim that evaluating F-SAM on WRN itself is novel.
The extension concerns its **response to a change in radius**.

The independent variables are optimizer (SAM or F-SAM) and training radius
(0.2 or 0.4). The outcome is final-epoch CIFAR-100 test accuracy. A separate
model must be trained at each radius: changing rho on an already trained
checkpoint does not perform this experiment.

The primary endpoint for seed i is:

```text
D_SAM(i)  = accuracy_SAM(i, rho=0.2)  - accuracy_SAM(i, rho=0.4)
D_FSAM(i) = accuracy_FSAM(i, rho=0.2) - accuracy_FSAM(i, rho=0.4)
T(i)      = D_SAM(i) - D_FSAM(i)
```

All differences are **percentage points** (pp). Positive T means F-SAM retains
more accuracy when the prescribed radius doubles. The equivalent interaction is:

```text
T = [accuracy_FSAM(0.4) - accuracy_SAM(0.4)]
  - [accuracy_FSAM(0.2) - accuracy_SAM(0.2)]
```

Consequently, a higher F-SAM accuracy at one or even both radii does not by
itself establish reduced sensitivity. A negative drop means the larger radius
improved accuracy; the code preserves the sign. This hypothesis tests signed
accuracy retention under this increase, not absolute variation over a full
radius sweep. Radius 0.2 is a fixed reference, not an assumed WRN optimum.

## 2. Architecture correction and checkpoint reuse

The repository's historical `WideResNet28x10` implementation adds one
`DownsampleUnit` followed by four `BasicUnit`s in each group: **five units per
group**. Standard WRN-28-10 requires four in total, using the depth rule
`depth = 6n + 4`.

The new key **`WideResNet28x10Standard`** uses the corrected group depth. With
100 outputs, its parameter count is **36,536,884**, versus **46,218,164** in
the historical class. Both are tested. The old class keeps its original shapes
so existing checkpoints remain loadable for their original experiments.

H3 uses the corrected class exclusively. Historical checkpoints made with the
larger class cannot be reused as standard-depth WRN-28-10 results. They remain
in their existing directories. The new study therefore needs **four fresh runs
per seed**. Its root, metadata, model key and report identify the architecture
explicitly. This is a controlled extension, not a bit-for-bit reproduction of
the paper's published numbers.

## 3. Fixed protocol

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-100, all 50,000 train / 10,000 test images |
| Architecture | Standard-depth WRN-28-10; code key `WideResNet28x10Standard` |
| Optimizers | SAM and FriendlySAM |
| Training radii | Reference 0.2; increased radius 0.4 |
| Budget | 200 epochs per configuration, batch size 128 |
| Base optimizer | SGD; LR 0.05; per-minibatch cosine schedule |
| Momentum / weight decay | 0.9 / 0.001; no Nesterov |
| F-SAM sigma / lambda | 1 / 0.9, fixed at both radii |
| Data procedure | Repository flipping, cropping, normalization and Cutout |
| Normalization | Mean (0.4914, 0.4822, 0.4465); std (0.2023, 0.1994, 0.2010) |
| Initialization | From scratch; identical saved tensors across all four runs per seed |
| Primary outcome | Final test accuracy; last completed epoch |
| Default replication | One seed, four runs, exploratory comparison |
| Stronger replication | At least three independent seeds, four runs per seed |

F-SAM's EMA lambda 0.9 follows the paper's WRN setting. Hyperparameters are
fixed comparison settings, not tuned after examining this study's test results.
Different radii receive the same budget and data procedure. Architecture and
other training settings stay fixed. Initialization, metadata and training-source
hashes are checked across the four configurations. These checks cannot
independently reconstruct every historical minibatch or augmentation draw.

The existing CIFAR-100 dataset is sufficient. There is no corruption benchmark
in this H3 design. No pretrained checkpoint is used.

## 4. Prepare the environment

```bash
cd /home/trung/Desktop/f-sam-bing/F-SAM
conda activate fsam
python -m pip install -r requirements-h3.txt
bash -n run_h3.sh
```

For a fresh environment, install `requirements.txt` first. The launcher checks
CUDA availability and the full CIFAR-100 train/test data before creating a run.
If the dataset is missing, download it explicitly:

```bash
python - <<'PY'
from torchvision.datasets import CIFAR100
for train in (True, False):
    data = CIFAR100('datasets', train=train, download=True)
    print('train' if train else 'test', len(data))
PY
```

## 5. Train manually

Preview all four commands first:

```bash
DRY_RUN=1 bash run_h3.sh all
```

Then start the sequential training runs:

```bash
bash run_h3.sh all
```

The default order is SAM at 0.2, SAM at 0.4, F-SAM at 0.2, F-SAM at 0.4.
The report refreshes after each completed run and stays pending until all
requested seed comparisons pass verification. No background jobs are hidden.
Keep the computer and terminal running.

You can select an optimizer:

```bash
bash run_h3.sh sam
bash run_h3.sh fsam
```

Run one training command at a time. Avoid overlapping H3 and H4 GPU training.
For three independent seeds:

```bash
SEEDS="1 2 3" bash run_h3.sh all
```

That is **12 model runs**, not three or four. One seed's four configurations
form one matched comparison; they are not four independent replications.

Supported overrides: `PYTHON`, `DEVICE`, `ROOT`, `OUTPUT_DIR`, `REPORT`,
`SEEDS`, and `DRY_RUN`. Example with separate experiment paths:

```bash
ROOT=results/H3_radius_repeat \
OUTPUT_DIR=reports/h3_radius_repeat \
REPORT=H3_repeat_REPORT.md \
SEEDS="1 2 3" \
  bash run_h3.sh all
```

If needed, prefix commands with
`PYTHON=/home/trung/miniconda3/envs/fsam/bin/python`.

### Runtime

These are full WRN training runs. The older, larger implementation's existing
logs record about 16.4–16.7 training hours per 200-epoch run, excluding
validation and checkpoint overhead. That is context, not a measured time for
the corrected architecture. The corrected variant has not been benchmarked
for complete training. Plan for a multi-day experiment for the default four
runs; additional seeds multiply the work.

Use the mean epoch time after a few completed epochs to estimate:

```text
training hours per run = mean epoch training seconds × 200 / 3600
```

Add validation and checkpoint time for elapsed duration. Full training is not
started by implementation checks or the analysis command.

### Saved files and interrupted runs

Each configuration writes:

```text
results/H3_radius/<SAM or FriendlySAM>/seed1/rho0.2/
    run_config.json
    log
    checkpoints/0.pt
    checkpoints/model.th
```

`0.pt` contains initial weights. `model.th` contains the last saved trained
weights; its `best_prec1` field is a historical maximum and is not the endpoint.
The log must show all epochs 0–199 and all final metric arrays.

Completed valid runs are audited and skipped. Incomplete or invalid runs are
preserved and block overwrite. Choose a fresh `ROOT` if restarting an interrupted
configuration. The original checkpoint format does not store full optimizer
state, so a faithful mid-run resume is unavailable. Do not delete or substitute
weights to make a partial experiment appear complete.

## 6. Evaluate and generate figures/report

The training loop already evaluates the held-out CIFAR-100 test split after
each epoch. The analyzer reads the final-epoch measurements, verifies the
protocol and both checkpoint shapes, and computes the planned radius effect.
It does not repeat test inference or change rho on saved weights.

After training, refresh the report with either command:

```bash
python evaluate_h3.py
# Equivalent:
bash run_h3.sh analyze
```

Use the same seed list and experiment paths as training:

```bash
python evaluate_h3.py \
  --root results/H3_radius \
  --seeds 1 2 3 \
  --output-dir reports/h3_radius \
  --report H3_REPORT.md
```

A larger requested seed list stays pending until every requested quartet is
complete. Analyzing one seed does not imply the remaining seeds completed.
`--no-plots` skips figure generation. `--check-run --optimizer SAM --rho 0.2
--seeds 1` audits an individual configuration; exit codes are 0 for complete,
3 for missing, and 4 for incomplete/invalid.

Outputs:

| File | Contents |
| --- | --- |
| `H3_REPORT.md` | Hypothesis, protocol, results, effect, conclusion and writing guidance |
| `reports/h3_radius/run_results.csv` | Optimizer, radius, seed, completion and final metrics |
| `reports/h3_radius/seed_results.csv` | Signed drops and robustness advantage for each matched seed |
| `reports/h3_radius/summary.json` | Mean primary effect, sample SD, interval when available, decision |
| `reports/h3_radius/run_audit.json` | Completion details, curves, checkpoint/log hashes and provenance |
| `H3_radius_accuracy.png` in the output directory | Final accuracy versus training radius |
| `H3_radius_drop.png` in the output directory | SAM/F-SAM drops for verified complete seed comparisons |
| `H3_learning_curves.png` in the output directory | Test accuracy and training loss over epochs |

Figures appear only when suitable completed runs exist. Missing values are not
zero accuracy. Partial curves are labeled by available completed runs; the
primary effect requires all four configurations. Error bars show training-seed
SD when estimable, not confidence intervals.

## 7. Decision rules and report writing

For a single seed:

- `T > 0`: preliminary descriptive support for the prescribed radius increase.
- `T = 0`: no observed advantage in accuracy retention.
- `T < 0`: the observed response does not support the directional prediction.

For at least three complete independent seeds with nonzero sample SD, the
analyzer reports a two-sided 95% paired Student t interval:

```text
mean(T) ± t(0.975, n−1) × SD(T) / sqrt(n)
```

The observations are the **seed-wise radius-response interactions**. They are
not images, epochs, optimizer configurations or individual radii. An interval
above zero supports H3, below zero opposes it, and one spanning zero is
inconclusive, assuming independent seeds and approximately normal interactions.
With very few seeds these assumptions are difficult to assess. A zero observed
SD does not justify a significance claim; such results remain descriptive.

Write the report in this order:

1. Explain that the contribution is a radius-response extension to WRN.
2. State both radii and the fixed 200-epoch training protocol.
3. Present the four final accuracies per seed and accuracy-versus-radius figure.
4. Report both signed drops, the primary effect T, and uncertainty when available.
5. Give a conclusion restricted to this architecture and radius increase.
6. Discuss replication, the fixed hyperparameters and limitations.

Results paragraph template:

> Increasing rho from 0.2 to 0.4 changed SAM's final accuracy from [a]% to [b]%,
> compared with [c]% to [d]% for F-SAM. SAM and F-SAM therefore had accuracy
> drops of [D_SAM] and [D_FSAM] percentage points. Across [n] independent
> training seeds, the mean robustness advantage was [T] pp [95% interval L–U,
> when estimable]. This [provides preliminary support / supports / is
> inconclusive for / opposes] H3 under the tested protocol.

Populate brackets using measured outputs only. If the effect is small, discuss
its magnitude rather than only its sign. The inherited trainer inspects the
test split every epoch; disclose that and use the final epoch without tuning
on the test results. A training-derived validation split would strengthen a
future confirmatory study. Two radii do not demonstrate robustness across an
entire radius range, all architectures, or all datasets. This study does not
establish a causal explanation in terms of sharpness or gradient noise.

## 8. Replaced files and verification

The retained H3 workflow is `run_h3.sh` → `evaluate_h3.py` → `H3_REPORT.md` and
`reports/h3_radius/`. Old corruption manifests and the old checkpoint audit
were removed. The previous evaluator, tests and documentation were replaced.
Shared datasets, existing checkpoints and H4 artifacts are retained.

```bash
python -m unittest discover -s tests -v
```

Tests use temporary synthetic artifacts to check depth, checkpoint compatibility,
protocol auditing, matched initialization, the radius interaction, uncertainty,
missing results, manual planning, figures and report generation. Synthetic
fixtures are not research evidence.

## References

- [Li et al. (2024), Friendly Sharpness-Aware Minimization, Sections 6.1 and 6.3.2; Appendix A6](https://arxiv.org/html/2403.12350v1).
- [Wide Residual Networks: original model construction](https://github.com/szagoruyko/wide-residual-networks/blob/master/models/wide-resnet.lua).
