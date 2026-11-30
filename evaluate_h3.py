"""Evaluate H3 on the fixed CIFAR-100-C suite with paired training seeds."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.stats import t
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from utils import get_model


HYPOTHESIS = (
    "Under matched training conditions on CIFAR-100, ResNet-18 models trained "
    "with F-SAM achieve higher mean classification accuracy on unseen "
    "CIFAR-100-C image corruptions than models trained with SAM."
)
CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)
SEVERITIES = (1, 2, 3, 4, 5)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)
EXPECTED_CONDITIONS = {("clean", 0)} | {(c, s) for c in CORRUPTIONS for s in SEVERITIES}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True,
                        help="CSV: training_seed,sam,fsam; paths relative to the CSV")
    parser.add_argument("--corruption-root", type=Path, required=True,
                        help="Extracted CIFAR-100-C directory containing .npy files")
    parser.add_argument("--clean-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/H3/cifar100c"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-samples", type=int, help="First N images per condition; smoke tests only")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.threads < 1 or args.workers < 0:
        parser.error("batch size and threads must be positive; workers must be nonnegative")
    if args.max_samples is not None and not 1 <= args.max_samples < 10000:
        parser.error("--max-samples must be in [1, 9999]; omit it for a full evaluation")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or
                                    (any(args.output_dir.iterdir()) and not args.overwrite)):
        parser.error("output directory is not empty; choose another or use --overwrite")
    return args


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pairs(path):
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["training_seed", "sam", "fsam"]:
            raise ValueError("Pair CSV header must be training_seed,sam,fsam")
        rows = list(reader)
    if not rows:
        raise ValueError("Pair CSV is empty")
    pairs, seeds, seen_paths, seen_hashes = [], set(), set(), set()
    for row in rows:
        seed = int(row["training_seed"])
        if seed < 0 or seed in seeds:
            raise ValueError("Training seeds must be distinct nonnegative integers")
        seeds.add(seed)
        pair = {"training_seed": seed}
        for method in ("sam", "fsam"):
            if not row[method] or not row[method].strip():
                raise ValueError(f"Missing {method} checkpoint for seed {seed}")
            checkpoint = (path.parent / row[method].strip()).resolve()
            if not checkpoint.is_file() or checkpoint.name == "0.pt":
                raise ValueError(f"Use a trained model.th checkpoint, not initial 0.pt: {checkpoint}")
            digest = sha256(checkpoint)
            if checkpoint in seen_paths or digest in seen_hashes:
                raise ValueError("Checkpoint reuse detected: every method/seed needs distinct trained weights")
            seen_paths.add(checkpoint)
            seen_hashes.add(digest)
            pair[method] = {"path": str(checkpoint), "sha256": digest}
        pairs.append(pair)
    return sorted(pairs, key=lambda pair: pair["training_seed"])


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model = get_model(SimpleNamespace(arch="resnet18", datasets="CIFAR100"))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_benchmark(root, clean_targets):
    """Validate official severity blocks and label alignment before inference."""
    clean_targets = np.asarray(clean_targets)
    labels_path = root / "labels.npy"
    if not labels_path.is_file():
        raise ValueError(f"Missing {labels_path}; see H3_README.md for benchmark download")
    labels = np.load(labels_path, allow_pickle=False)
    if labels.shape not in ((10000,), (50000,)) or labels.dtype.kind not in "iu":
        raise ValueError("labels.npy must contain 10000 or 50000 integer labels")
    if clean_targets.shape != (10000,):
        raise ValueError("Expected all 10000 original CIFAR-100 test labels")
    for block in labels.reshape(-1, 10000):
        if not np.array_equal(block, clean_targets):
            raise ValueError("Corruption labels do not match the clean CIFAR-100 test order")
    arrays, hashes = {}, {"labels.npy": sha256(labels_path)}
    for corruption in CORRUPTIONS:
        path = root / f"{corruption}.npy"
        if not path.is_file():
            raise ValueError(f"Missing benchmark corruption: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (50000, 32, 32, 3) or array.dtype != np.uint8:
            raise ValueError(f"Expected uint8 array of shape (50000,32,32,3): {path}")
        arrays[corruption] = array
        hashes[path.name] = sha256(path)
    return arrays, hashes


class CorruptionDataset(Dataset):
    def __init__(self, images, targets, severity, n_images=10000):
        if severity not in SEVERITIES or not 1 <= n_images <= 10000:
            raise ValueError("Invalid severity or sample count")
        self.images, self.targets = images, targets
        self.offset = (severity - 1) * 10000
        self.n_images = n_images

    def __len__(self):
        return self.n_images

    def __getitem__(self, index):
        # Copy read-only memory-mapped pixels, then convert HWC uint8 to CHW [0,1].
        pixels = np.array(self.images[self.offset + index], copy=True)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
        return tensor, int(self.targets[index])


@torch.inference_mode()
def evaluate_pair(models, loader, device):
    normalize = transforms.Normalize(MEAN, STD)
    counts, total = [0, 0], 0
    for images, labels in loader:
        inputs = normalize(images).to(device)
        labels = labels.to(device)
        for index, model in enumerate(models):
            counts[index] += (model(inputs).argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    if not total:
        raise ValueError("Evaluation loader is empty")
    return counts, total


def summarize_pairs(rows):
    pairs = []
    for seed in sorted({row["training_seed"] for row in rows}):
        runs = [row for row in rows if row["training_seed"] == seed]
        conditions = {(row["corruption"], row["severity"]) for row in runs}
        if conditions != EXPECTED_CONDITIONS or len(runs) != len(EXPECTED_CONDITIONS):
            raise ValueError(f"Seed {seed} needs exactly one clean and all 75 corruption conditions")
        if len({row["n_images"] for row in runs}) != 1:
            raise ValueError("Every condition must use the same number of test images")
        clean = next(row for row in runs if row["corruption"] == "clean")
        noisy = [row for row in runs if row["corruption"] != "clean"]
        a = statistics.mean(row["sam_accuracy"] for row in noisy)
        b = statistics.mean(row["fsam_accuracy"] for row in noisy)
        sam_drop, fsam_drop = clean["sam_accuracy"] - a, clean["fsam_accuracy"] - b
        pairs.append(dict(training_seed=seed, sam_clean=clean["sam_accuracy"],
                          fsam_clean=clean["fsam_accuracy"], sam_corrupted=a, fsam_corrupted=b,
                          fsam_minus_sam=b-a, sam_drop=sam_drop, fsam_drop=fsam_drop,
                          drop_advantage=sam_drop-fsam_drop))
    return pairs


def paired_interval(differences):
    mean = statistics.mean(differences)
    sd = statistics.stdev(differences) if len(differences) > 1 else None
    low = high = None
    direction = "insufficient_variation_or_pairs"
    if sd is not None and sd > 0:
        margin = float(t.ppf(.975, len(differences)-1)) * sd / math.sqrt(len(differences))
        low, high = mean-margin, mean+margin
        direction = "supports_H3" if low > 0 else ("opposes_H3" if high < 0 else "inconclusive")
    return dict(mean_difference_pp=mean, sample_sd_pp=sd, ci95_low_pp=low,
                ci95_high_pp=high, statistical_direction=direction)


def study_summary(pairs, n_images):
    interval = paired_interval([row["fsam_minus_sam"] for row in pairs])
    complete = len(pairs) == 5 and n_images == 10000
    return dict(hypothesis=HYPOTHESIS, n_training_pairs=len(pairs), n_images_per_condition=n_images,
                n_corruption_conditions=75, planned_design_complete=complete,
                decision=interval["statistical_direction"] if complete else "preliminary_or_smoke_test",
                primary_endpoint=interval,
                sam_mean_corrupted_accuracy=statistics.mean(row["sam_corrupted"] for row in pairs),
                fsam_mean_corrupted_accuracy=statistics.mean(row["fsam_corrupted"] for row in pairs),
                mean_drop_advantage_pp=statistics.mean(row["drop_advantage"] for row in pairs),
                ci_method="two-sided paired Student t interval across independent training pairs",
                assumptions="Independent training pairs; approximately normal paired differences; fixed test set. "
                "A seed label and distinct checkpoint hashes do not prove matched training provenance.")


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows, output):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/fsam-h3-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = sorted({row["training_seed"] for row in rows})
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, label, marker in (("sam", "SAM", "o"), ("fsam", "F-SAM", "s")):
        means, sds = [], []
        for severity in range(6):
            values = [statistics.mean(row[f"{method}_accuracy"] for row in rows
                                      if row["training_seed"] == seed and row["severity"] == severity)
                      for seed in seeds]
            means.append(statistics.mean(values))
            sds.append(statistics.stdev(values) if len(values) > 1 else 0)
        ax.errorbar(range(6), means, yerr=sds, marker=marker, capsize=3, label=label)
    ax.set(xlabel="Severity (0 = clean; 1–5 = corruption severity)", ylabel="Accuracy (%)",
           title="CIFAR-100-C: mean ± training-seed SD", xticks=range(6))
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "accuracy_by_severity.png", dpi=300)
    plt.close(fig)


def write_report(pairs, summary, output, plots):
    endpoint = summary["primary_endpoint"]
    low, high = endpoint["ci95_low_pp"], endpoint["ci95_high_pp"]
    ci = "not estimable" if low is None else f"[{low:.3f}, {high:.3f}] pp"
    text = ["# H3: CIFAR-100-C evaluation", "", f"> {HYPOTHESIS}", "",
            f"Decision: **{summary['decision']}**.", "",
            f"Training pairs: {len(pairs)}; images per condition: {summary['n_images_per_condition']}; "
            "15 corruptions × 5 severities; architecture: ResNet-18.", "",
            "| Training seed | SAM clean (%) | F-SAM clean (%) | SAM corrupted (%) | F-SAM corrupted (%) | Difference (pp) |",
            "| --- | --- | --- | --- | --- | --- |"]
    for row in pairs:
        text.append(f"| {row['training_seed']} | " + " | ".join(f"{row[k]:.3f}" for k in
                    ("sam_clean", "fsam_clean", "sam_corrupted", "fsam_corrupted", "fsam_minus_sam")) + " |")
    text += ["", f"Mean paired corrupted-accuracy difference: {endpoint['mean_difference_pp']:+.3f} pp.",
             f"Two-sided 95% paired t confidence interval: {ci}.",
             f"Mean clean-relative drop advantage: {summary['mean_drop_advantage_pp']:+.3f} pp.", "",
             "The primary endpoint equally weights all 75 corruption/severity conditions within each "
             "training pair. The confidence interval uses training pairs as its observations.", "",
             "A complete planned design requires five independently trained matched pairs and all "
             "10000 test images per condition. Smaller evaluations are preliminary, including when "
             "their descriptive interval excludes zero. Distinct checkpoint files do not establish "
             "independence or matched training; verify training logs and initialization.", "",
             summary["assumptions"], "",
             "Higher corrupted accuracy tests H3; a smaller clean-relative drop is a separate secondary "
             "finding. This study does not establish robustness to every distribution shift or mechanism.", ""]
    if plots:
        text += ["![Accuracy by severity](accuracy_by_severity.png)", "",
                 "Error bars show training-seed SD, not confidence intervals. With one pair, no variation is estimated.", ""]
    (output / "report.md").write_text("\n".join(text))


def main(argv=None):
    args = parse_args(argv)
    if not args.no_plots:
        import importlib.util
        if importlib.util.find_spec("matplotlib") is None:
            raise ValueError("Install requirements-h3.txt or use --no-plots")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    started = time.monotonic()
    pairs = read_pairs(args.pairs)
    clean = datasets.CIFAR100(root=str(args.clean_root), train=False, download=False,
                             transform=transforms.ToTensor())
    arrays, data_hashes = load_benchmark(args.corruption_root, clean.targets)
    n_images = args.max_samples or 10000
    clean_subset = Subset(clean, range(n_images))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Clear only known completion artifacts during an explicitly requested overwrite.
    for name in ("pair_results.csv", "summary.json", "report.md", "accuracy_by_severity.png"):
        (args.output_dir / name).unlink(missing_ok=True)
    metadata = dict(status="running", hypothesis=HYPOTHESIS, arch="resnet18",
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    command=shlex.join([sys.executable, *sys.argv]),
                    manifest_path=str(args.pairs.resolve()), manifest_sha256=sha256(args.pairs),
                    checkpoint_pairs=pairs, script_sha256=sha256(Path(__file__)),
                    corruption_root=str(args.corruption_root.resolve()), dataset_sha256=data_hashes,
                    clean_test_sha256=sha256(args.clean_root / "cifar-100-python/test"),
                    corruptions=CORRUPTIONS, severities=SEVERITIES, n_images_per_condition=n_images,
                    normalization=dict(mean=MEAN, std=STD), device=str(device),
                    batch_size=args.batch_size, workers=args.workers, threads=args.threads,
                    python=platform.python_version(), torch=torch.__version__,
                    torchvision=torchvision.__version__, numpy=np.__version__, scipy=scipy.__version__)
    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    for pair in pairs:
        models = tuple(load_model(pair[method]["path"], device) for method in ("sam", "fsam"))
        baseline = None
        for corruption, severity in [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in SEVERITIES]:
            dataset = clean_subset if corruption == "clean" else CorruptionDataset(
                arrays[corruption], clean.targets, severity, n_images)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
            counts, total = evaluate_pair(models, loader, device)
            a, b = (100 * count / total for count in counts)
            if baseline is None:
                baseline = a, b
            rows.append(dict(training_seed=pair["training_seed"], corruption=corruption, severity=severity,
                             n_images=total, sam_correct=counts[0], fsam_correct=counts[1],
                             sam_accuracy=a, fsam_accuracy=b, fsam_minus_sam=b-a,
                             sam_drop=baseline[0]-a, fsam_drop=baseline[1]-b))
            write_csv(args.output_dir / "condition_results.csv", rows)
            print(f"seed={pair['training_seed']} {corruption} severity={severity}: "
                  f"SAM={a:.3f}% F-SAM={b:.3f}%", flush=True)
        del models
    pair_results = summarize_pairs(rows)
    summary = study_summary(pair_results, n_images)
    write_csv(args.output_dir / "pair_results.csv", pair_results)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not args.no_plots:
        plot_results(rows, args.output_dir)
    write_report(pair_results, summary, args.output_dir, plots=not args.no_plots)
    metadata.update(status="complete", elapsed_seconds=time.monotonic()-started,
                    planned_design_complete=summary["planned_design_complete"])
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Completed: {args.output_dir.resolve()}; decision={summary['decision']}", flush=True)


if __name__ == "__main__":
    main()
