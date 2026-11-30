# H3: robustness to unseen image corruptions

> **H3:** Under matched training conditions on CIFAR-100, ResNet-18 models
> trained with F-SAM achieve higher mean classification accuracy on unseen
> CIFAR-100-C image corruptions than models trained with SAM.

This is the single retained hypothesis and evaluation design. The earlier
Gaussian-only experiment and its interpretations have been discarded. No result
from that experiment establishes the hypothesis above. The full new study is
**not yet completed**. [H3_REPORT.md](H3_REPORT.md) contains the report protocol
and a results template to fill only after the new evaluation.

## 1. What exactly is being tested?

The independent variable is the training optimizer: SAM or FriendlySAM (F-SAM).
The primary outcome is the equally weighted mean top-1 accuracy across a fixed
suite of 15 corruptions and five severities, evaluated separately for each
independently trained model. The directional prediction is that F-SAM's mean
accuracy is higher.

“Unseen” means these corruption transformations are not used for training,
hyperparameter tuning, checkpoint selection, or choosing the reported test
conditions. Standard training augmentation is identical between methods.
This study tests performance on this benchmark, rather than all possible
distribution shifts or a causal mechanism involving flatness.

The paper motivates the question through improved generalization and other
robustness experiments. Inference-time corruption robustness is an empirical
extension; the paper's label-noise and perturbation-radius studies do not
establish H3.

## 2. Fixed protocol

| Component | Design |
| --- | --- |
| Architecture and training dataset | Repository ResNet-18 on CIFAR-100 |
| Replications | Five independent matched training pairs, seeds 1–5 |
| Within-pair controls | Same initialization, data order, augmentation procedure, batch size, budget, and checkpoint rule |
| Training budget | 200 epochs, batch size 128 |
| Common settings | Initial LR 0.05, cosine schedule, momentum 0.9, weight decay 0.001, rho 0.2 |
| F-SAM settings | sigma 1; lambda 0.6 |
| Training augmentation | Repository flipping, cropping, normalization, and Cutout; no benchmark corruption augmentation |
| Checkpoint rule | Last completed epoch, fixed before evaluation |
| Test data | All 10,000 clean test images and all 10,000 images in each corruption/severity condition |
| Primary endpoint | Mean corrupted accuracy, equally weighting all 75 conditions |
| Secondary endpoints | Clean accuracy, clean-relative degradation, per-corruption and per-severity accuracy |
| Statistical unit | An independently trained SAM/F-SAM pair |

The 15 fixed corruptions are: Gaussian noise, shot noise, impulse noise, defocus
blur, glass blur, motion blur, zoom blur, snow, frost, fog, brightness, contrast,
elastic transform, pixelation, and JPEG compression. All use severity levels
1–5. Extra arrays supplied with the dataset are excluded by this fixed list;
the code offers no selective-corruption option.

The supplied program is an evaluator, not a training-provenance verifier. It
rejects duplicate seed labels and reuse of identical checkpoint files/content,
but distinct hashes cannot prove independent, correctly matched training. Keep
training logs, configuration, and initialization records. Fix this protocol
before the new experiment; these files are not a formal preregistration.

## 3. Environment and datasets

From the repository root:

```bash
conda activate fsam
python -m pip install -r requirements-h3.txt
```

For a fresh environment, install the main `requirements.txt` first. The existing
Conda `fsam` environment contains this repository's PyTorch dependencies; the
local `.venv` did not. The additional dependencies are SciPy for the paired
t interval and matplotlib for the figure. Use `--no-plots` to skip plotting.

The original CIFAR-100 files should be under `datasets/cifar-100-python/`.
Download and extract the official CIFAR-100-C archive separately:

```bash
mkdir -p datasets
curl -L 'https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1' \
  -o datasets/CIFAR-100-C.tar
echo '11f0ed0f1191edbf9fa23466ae6021d3  datasets/CIFAR-100-C.tar' | md5sum -c -
tar -xf datasets/CIFAR-100-C.tar -C datasets
```

The official archive is approximately 2.9 GB. The expected layout is:

```text
datasets/
  cifar-100-python/test
  CIFAR-100-C/
    labels.npy
    gaussian_noise.npy
    shot_noise.npy
    ...
    jpeg_compression.npy
```

Each corruption array has shape (50000, 32, 32, 3), with five consecutive
10,000-image severity blocks. The evaluator reads the precomputed pixels with
memory mapping and checks shape, uint8 dtype, and label alignment with clean
CIFAR-100. It accepts either 10,000 labels or five repeated blocks of 10,000
labels. It does not generate synthetic benchmark corruptions or download data
automatically.

## 4. Train the matched checkpoint pairs

The following commands implement the fixed settings above. They run ten full
training jobs and need a working CUDA environment under the current `train.py`.
Training and full benchmark inference can take substantial time. These jobs
have not been run as part of the code update.

```bash
set -e
for training_seed in 1 2 3 4 5; do
  for optimizer in SAM FriendlySAM; do
    run_dir="results/H3_training/${optimizer}/seed${training_seed}"
    if [ -e "$run_dir" ]; then
      echo "Already exists: $run_dir; preserve it or choose a fresh study directory."
      exit 1
    fi
    python -u train.py \
      --datasets CIFAR100 --arch resnet18 --optimizer "$optimizer" \
      --randomseed "$training_seed" --epochs 200 --batch-size 128 \
      --lr 0.05 --momentum 0.9 --wd 0.001 --schedule cosine \
      --rho 0.2 --sigma 1 --lmbda 0.6 --cutout \
      --save-dir "$run_dir/checkpoints" --log-dir "$run_dir"
  done
done
```

The repository seeds initialization and augmentation in `utils.set_seed`.
Check the saved initial state dictionaries (`0.pt`) for equality within each
pair and preserve the logs. They are not evaluation checkpoints.

`model.th` is overwritten after each epoch and contains the last completed
weights. Its stored `best_prec1` is a historical maximum; it does not make these
weights the best checkpoint. Verify all jobs completed 200 epochs. Do not select
checkpoints or rerun seeds because of corrupted-test performance.

Create the manifest at the repository root:

```bash
cp h3_pairs.example.csv h3_pairs.csv
```

The supplied example already matches the training directories above. CSV paths
are resolved relative to the manifest file, not the working directory. If you
move it, adjust its paths. Each row identifies one independently trained pair;
noise draws do not constitute training seeds. Do not repeat an existing model
under several seed labels.

## 5. Evaluate

```bash
python evaluate_h3.py \
  --pairs h3_pairs.csv \
  --corruption-root datasets/CIFAR-100-C \
  --clean-root datasets \
  --device cuda \
  --output-dir results/H3/cifar100c
```

Use `--device cpu` when needed. Omit `--device` for automatic selection.
Run `python evaluate_h3.py --help` for options. The hypothesis fixes ResNet-18;
there is no architecture-selection flag in this evaluator.

For a smoke test, add `--max-samples 32 --no-plots` and choose a separate output
directory. A manifest with fewer than five pairs also allows preliminary
evaluation. Only five pairs with all test images satisfies the planned design;
other runs are labeled `preliminary_or_smoke_test` even if their descriptive
interval excludes zero.

The evaluator loads both models in evaluation mode without gradients or
adaptation. It gives both the same normalized input tensor. Pixels are already
corrupted in the benchmark files; they are converted to [0, 1] and normalized
with the training mean (0.4914, 0.4822, 0.4465) and standard deviation
(0.2023, 0.1994, 0.2010). No extra test augmentation or random corruption seeds
are used. These constants match this repository's CIFAR-100 training pipeline.

Each pair contributes 75 corrupted-condition accuracies and one clean accuracy.
The default design therefore evaluates 3,750,000 corrupted images per method
across five training pairs. It reuses the same fixed test images, rather than
creating that many independent statistical observations.

## 6. Metrics and hypothesis decision

For pair i and method m, define:

`A_m,i = (1 / 75) * sum(accuracy_m,i,corruption,severity)`

The primary paired difference is:

`Delta_i = A_F-SAM,i - A_SAM,i`

Report the mean difference in percentage points and a two-sided 95% paired
Student t interval: `mean(Delta) ± t(0.975, n-1) * SD(Delta) / sqrt(n)`.
The interval uses the five training pairs, not the individual test images,
corruptions, or severities. It assumes independent training pairs and
approximately normally distributed paired differences. With five pairs this
assumption is difficult to assess and uncertainty may be large.

- Entire interval above zero: evidence supporting H3 within this design.
- Interval includes zero: inconclusive.
- Entire interval below zero: evidence against the predicted advantage.
- Fewer than two pairs or zero observed paired SD: interval is not estimated;
  the code does not claim significance from degenerate observations.

These are statistical rules for the complete planned design, conditional on
correct provenance and assumptions; they do not guarantee a positive result or
universal generality. Report the effect size as well as its interval. A positive
but tiny effect may have limited practical value.

For the secondary analysis, define each model's drop as clean accuracy minus
its mean corrupted accuracy. Positive `drop_advantage` means SAM's drop is
larger than F-SAM's. Higher corrupted accuracy supports the stated H3; a smaller
drop is a distinct secondary finding and should not replace the primary outcome
after seeing results. This study reports mean accuracy, not normalized mCE.

## 7. Outputs and report writing

| File | Contents |
| --- | --- |
| `condition_results.csv` | Training seed, corruption, severity, image/correct counts, accuracies, and drops |
| `pair_results.csv` | Primary and secondary endpoints for each training pair |
| `summary.json` | Paired interval, mean effect, design completeness, and decision |
| `metadata.json` | Running/completed status, exact command, dataset/checkpoint/source hashes, normalization, and versions |
| `accuracy_by_severity.png` | Accuracy averaged over corruption types; error bars are training-seed SD |
| `report.md` | Generated measured-results table and interpretation rules |

A run is complete only when `metadata.json` says `status: complete`. A partial
condition CSV is not a finished study. A completed smoke test is still not a
complete planned design. Rerun interrupted evaluations from the start in a fresh
directory. Existing outputs require `--overwrite`; this replaces known generated
files in that directory.

Use [H3_REPORT.md](H3_REPORT.md) for the report structure. After the complete
study, copy the measured means, paired differences, interval, clean accuracies,
and secondary degradation results from the output files. Include every tested
corruption and severity; do not restrict the report to favorable ones. State
whether the confidence interval supports H3, opposes it, or is inconclusive.
Do not insert the discarded Gaussian results into this report.

Verify the implementation with:

```bash
python -m unittest discover -s tests -v
```

Synthetic test results validate the implementation; they are not evidence for H3.

## Sources

- [Friendly Sharpness-Aware Minimization, Li et al., CVPR 2024](https://arxiv.org/html/2403.12350v1).
- [Official corruption benchmark repository](https://github.com/hendrycks/robustness).
- [CIFAR-100-C dataset and severity-block format](https://zenodo.org/records/3555552).
- [SciPy Student t distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html).
