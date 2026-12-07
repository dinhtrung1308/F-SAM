# H4: when does F-SAM help? An early-versus-late phase study

> **H4:** For ResNet-18 trained on CIFAR-100 for 30 epochs, applying F-SAM only
> during the first 15 epochs (then plain SAM) retains more of F-SAM's gain over
> SAM than applying it only during the last 15 epochs.

The current report is [H4_REPORT.md](H4_REPORT.md). H1 to H3 remain separate
studies.

**Result (3 seeds, all four arms complete): inconclusive.** F-SAM beat SAM in all
three seeds (mean +1.28 pp), so the gate passes. Early F-SAM kept more of the gain
than late F-SAM in all three seeds, with a mean D of +0.73 pp, but the 95%
interval [-0.49, +1.95] spans zero. Descriptively, the early arm kept 86% of the
full F-SAM gain and the late arm 29%. The full-gradient share q fell steadily over
training (SAM arm, seed 3: 0.068 at epoch 1, 0.004 at epoch 29); it was logged for
one seed only and is not part of the decision. Details and figures are in the report.

## 1. Why this is a clear hypothesis

H1 to H3 ask *whether* F-SAM beats SAM on another dataset, radius or probe. H4
asks *when* it helps. The motivation comes from logs already in this repository
and from our earlier runs:

| Run (F-SAM minus SAM, final test accuracy) | SAM final train loss | Gap (pp) |
| --- | --- | --- |
| ResNet-18, CIFAR-100, 30 epochs | 0.85 | +1.50 |
| VGG16-BN, CIFAR-100, 200 epochs | 0.41 | +0.50 |
| ResNet-18, CIFAR-100, 100 epochs | 0.28 | +0.20 |
| ResNet-18, CIFAR-100, 200 epochs | 0.16 | +0.22 |
| WRN-28-10 standard, rho 0.2 (H2) | 0.08 | -0.39 |
| ResNet-18 / VGG16-BN, SVHN (H1) | 0.01 / 0.02 | -0.01 / -0.06 |

The gap is large while the model is far from fitting the training set and near
zero once it fits. In the ResNet-18 200-epoch run the test gap was +1.99 at epoch
10 and +0.88 at epoch 25. This is a lead, not a result: every row is one seed and
the rank correlation is weak (Spearman 0.6, p about 0.15, 7 pairs).

The paper's mechanism says the full-gradient part of SAM's perturbation is
harmful. That part is largest when the minibatch gradient still has a strong
signal, which is early in training. H4 tests that prediction directly. F-SAM
applied only while the signal is strong should keep the gain; F-SAM applied only
after the model has mostly fit should add little.

## 2. Arms and primary endpoint

All arms use the `FriendlySAM` optimizer; only sigma changes per epoch. With
sigma = 0 the perturbation direction equals SAM's while the EMA `m` is still
tracked, so every arm runs the same code path.

| Arm | Sigma, epochs 0 to 14 | Sigma, epochs 15 to 29 |
| --- | --- | --- |
| `sam` | 0 | 0 |
| `fsam` | 1 | 1 |
| `early` (F-SAM then SAM) | 1 | 0 |
| `late` (SAM then F-SAM) | 0 | 1 |

For seed i, with accuracies in percent:

```text
G(i) = acc(fsam)  - acc(sam)      # full F-SAM gain (gate)
E(i) = acc(early) - acc(sam)
L(i) = acc(late)  - acc(sam)
D(i) = E(i) - L(i) = acc(early) - acc(late)     # primary effect
```

Positive D supports H4. The switch epoch (15) was fixed before any H4 run and
must not change after seeing results.

## 3. Fixed protocol

| Setting | Value |
| --- | --- |
| Data / model | CIFAR-100 (50,000 / 10,000), `resnet18` |
| Epochs / batch | 30 / 128 |
| LR / schedule | 0.05 / per-minibatch cosine |
| Momentum / weight decay | 0.9 / 0.001, no Nesterov |
| rho | 0.2 |
| F-SAM sigma / lambda | 1 / 0.6 (sigma 0 in SAM phases) |
| Data procedure | flip, crop, normalization, Cutout (repository default) |
| Seeds | 1, 2, 3 |
| Endpoint | Final test accuracy, last epoch |

These match the earlier 30-epoch SAM and F-SAM runs, so those can be reused for
seed 1 (section 5).

## 4. Secondary evidence: full-gradient share

With `--log-q`, `FriendlySAM` logs once per epoch, from the same gradients it
already uses:

```text
q_share = sum <g_t, m_{t-1}> / sum |g_t|^2     # share of |g|^2 explained by the EMA
q_cos   = sum <g_t, m_{t-1}> / sqrt(sum |g_t|^2 * sum |m_{t-1}|^2)
m_over_g = sqrt(sum |m_{t-1}|^2 / sum |g_t|^2)
```

Sums run over all steps and parameters in the epoch. Expected under H4: q is
high early and decays. Logging does not change any update (verified: identical
weights with and without logging in a CPU test). q is descriptive evidence only,
not a primary endpoint.

## 5. Run

```bash
python run_h4.py --dry-run          # print the commands, train nothing
python run_h4.py                    # seeds 1 2 3, all missing runs, seed-major order
python run_h4.py --seeds 2          # one seed only (split seeds between machines)
```

Seed 1 `sam` and `fsam` had already been trained with identical settings. If you
have those two logs, reuse them instead of retraining (saves about 1 hour on
the GPU below; the paths are examples):

```bash
python run_h4.py --reuse-sam-log path/to/sam_30ep/log --reuse-fsam-log path/to/fsam_30ep/log
```

Imported runs are marked `IMPORTED.txt`, flagged in the report, and have no q
log. Their equivalence to `sigma = 0` and `sigma = 1` `FriendlySAM` runs rests on
SAM and F-SAM sharing the same perturbation code; a CPU test confirmed that
`FriendlySAM(sigma=0)` reproduces `SAM` bit for bit on a toy model, but this was
not checked on GPU. Retrain seed 1 `sam` if exact equivalence matters.

Runtime on an RTX 3070 Ti Laptop GPU (8 GB): about 54 seconds per epoch without
`--log-q` (31 to 32 minutes per run) and about 72 seconds with it (39 minutes).
Use `--no-log-q` to skip the q logging. Runs are sequential; two at once ran out
of paging file on Windows. They are ordered seed by seed, so any finished seed is
a complete quartet. Completed runs are verified and skipped. There is no mid-run
resume; an interrupted run restarts (use `--redo-incomplete`). Analyze at any
time:

```bash
python evaluate_h4.py --seeds 1 2 3
python -m unittest tests.test_evaluate_h4 -v
```

## 6. Decision rules

- One or two complete seeds: descriptive only. Positive mean D is preliminary
  support; zero or negative means not supported.
- Three or more complete seeds with nonzero sample SD: two-sided 95% paired
  Student t interval for D. Above zero supports H4, below zero opposes it, and an
  interval spanning zero is inconclusive.
- **Gate:** if F-SAM does not beat SAM in this protocol (G not positive in most
  seeds), the premise fails whatever D is. Report that plainly.

## 7. Limits to disclose

- One architecture, one dataset and 30 epochs. Nothing here says anything about
  200-epoch or ImageNet training.
- Phase and learning rate are confounded: the second half has the smaller
  learning rates of the cosine schedule.
- The seed-1 gap that motivated H4 was seen before this study, so the premise is
  exploratory in origin.
- The inherited trainer evaluates the test set every epoch. Only the final epoch
  is used and nothing is tuned on it.
- Arms within a seed share initialization and are not independent replications.

## References

- [Li et al. (2024), Friendly Sharpness-Aware Minimization, Sections 4 and 5](https://arxiv.org/html/2403.12350v1).
