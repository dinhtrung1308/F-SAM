# H4: when does F-SAM help? An early-versus-late phase study

> **H4:** For ResNet-18 trained on CIFAR-100 for 30 epochs, applying F-SAM only during the first 15 epochs (then plain SAM) retains more of the gain over SAM than applying it only during the last 15 epochs.

## Conclusion

**Inconclusive: the 95% interval for D spans zero.**

Seeds with all four arms complete: 3 of 3. Mean D (early minus late): **+0.730 pp**, sample SD 0.491, 95% interval [-0.490, +1.950].

Gate check: F-SAM beat SAM in 3 of 3 complete seeds (mean gain +1.283 pp). If F-SAM does not beat SAM here, the premise of H4 fails regardless of D.

## Measured results

| Seed | SAM | F-SAM | F-SAM then SAM | SAM then F-SAM | G = F-SAM - SAM | E = early - SAM | L = late - SAM | D = early - late |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 71.52 | 73.02 | 73.19 | 71.92 | +1.50 | +1.67 | +0.40 | +1.27 |
| 2 | 71.83 | 72.70 | 72.90 | 72.59 | +0.87 | +1.07 | +0.76 | +0.31 |
| 3 | 71.76 | 73.24 | 72.33 | 71.72 | +1.48 | +0.57 | -0.04 | +0.61 |

Accuracies are final-epoch CIFAR-100 test accuracy in %; differences are percentage points. Pending cells are not zero.

Imported logs (earlier SAM/F-SAM runs with the same settings, see the README): fsam seed 1, sam seed 1.

## Reading the results (descriptive)

Averaged over 3 complete seed(s), F-SAM only in the first half kept 86% of the full F-SAM gain over SAM, and F-SAM only in the second half kept 29%. D was positive in 3 of 3 seeds. These are descriptive summaries, not tests: the decision above rests only on the interval for D.

![H4_final_accuracy.png](reports/h4_phase/H4_final_accuracy.png)

![H4_test_curves.png](reports/h4_phase/H4_test_curves.png)

![H4_q_curves.png](reports/h4_phase/H4_q_curves.png)

Figure: full-gradient share q per epoch, mean over seed(s) 3, the seeds where all four arms logged it. Runs of the other seeds were launched without `--log-q` to save time; logging does not change any update. q is descriptive evidence only and is not part of the decision.

## Limits

One architecture, one dataset and 30 epochs. Phase and learning rate are confounded: the second half also has the smaller learning rates of the cosine schedule. The test set is evaluated every epoch by the inherited trainer; only the final epoch is used and nothing was tuned on it. The seed-1 SAM/F-SAM gap that motivated H4 was seen before this study was written, so the premise is exploratory in origin. Seeds are the statistical unit; arms within a seed are not independent replications. An interval needs at least three complete seeds with nonzero sample SD.
