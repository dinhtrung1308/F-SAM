#!/usr/bin/env bash
set -euo pipefail

# H3: standard-depth WRN-28-10 on CIFAR-100, two optimizers x two radii.
mode=${1:-all}
case "$mode" in all|sam|fsam|analyze) ;; *) echo "Usage: bash $0 [all|sam|fsam|analyze]" >&2; exit 2;; esac
[[ -f train.py && -f evaluate_h3.py ]] || { echo 'Run from the repository root.' >&2; exit 2; }
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-0}
ROOT=${ROOT:-results/H3_radius}
OUTPUT_DIR=${OUTPUT_DIR:-reports/h3_radius}
REPORT=${REPORT:-H3_REPORT.md}
SEEDS=${SEEDS:-1}
DRY_RUN=${DRY_RUN:-0}
[[ "$DRY_RUN" =~ ^[01]$ ]] || { echo 'DRY_RUN must be 0 or 1.' >&2; exit 2; }
command -v "$PYTHON" >/dev/null || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
read -r -a seeds <<< "$SEEDS"
"$PYTHON" -c 'import sys; x=list(map(int,sys.argv[1:])); assert x and min(x)>=0 and len(set(x))==len(x), "Seeds must be distinct nonnegative integers"' "${seeds[@]}"
analysis=("$PYTHON" evaluate_h3.py --root "$ROOT" --seeds "${seeds[@]}" --output-dir "$OUTPUT_DIR" --report "$REPORT")
if [[ "$mode" == analyze ]]; then
    if [[ "$DRY_RUN" == 1 ]]; then printf '%q ' "${analysis[@]}"; printf '\n'; else "${analysis[@]}"; fi
    exit 0
fi
optimizers=(SAM FriendlySAM)
if [[ "$mode" == sam ]]; then optimizers=(SAM); fi
if [[ "$mode" == fsam ]]; then optimizers=(FriendlySAM); fi
declare -A complete=()
new_runs=0
for seed in "${seeds[@]}"; do
    for opt in "${optimizers[@]}"; do
        for rho in 0.2 0.4; do
            code=0
            "$PYTHON" evaluate_h3.py --check-run --root "$ROOT" --seeds "$seed" --optimizer "$opt" --rho "$rho" || code=$?
            if [[ "$code" == 0 ]]; then complete["$seed:$opt:$rho"]=1
            elif [[ "$code" == 3 ]]; then complete["$seed:$opt:$rho"]=0; new_runs=$((new_runs+1))
            else echo "Preserving incomplete/invalid run: seed=$seed $opt rho=$rho. Use a fresh ROOT to restart." >&2; exit "$code"
            fi
        done
    done
done
echo "H3: $new_runs new runs; standard-depth WRN-28-10, CIFAR-100, 200 epochs each."
echo 'Existing legacy-depth WideResNet checkpoints are excluded. Training may take multiple days; see H3_README.md.'
if [[ "$DRY_RUN" == 0 ]]; then
    if [[ "$new_runs" != 0 ]]; then
        CUDA_VISIBLE_DEVICES="$DEVICE" "$PYTHON" - <<'PY'
import evaluate_h3, torch, matplotlib, scipy
from torchvision.datasets import CIFAR100
assert torch.cuda.is_available(), 'CUDA unavailable; no training started'
print('GPU:',torch.cuda.get_device_name(0))
for train,count in [(True,50000),(False,10000)]:
    dataset=CIFAR100('datasets',train=train,download=False)
    assert len(dataset)==count
    print('Verified CIFAR-100', 'train' if train else 'test',len(dataset))
PY
    fi
    "${analysis[@]}"
fi
for seed in "${seeds[@]}"; do
    for opt in "${optimizers[@]}"; do
        for rho in 0.2 0.4; do
            if [[ "${complete[$seed:$opt:$rho]}" == 1 ]]; then echo "SKIP verified: $opt seed=$seed rho=$rho"; continue; fi
            dst="$ROOT/$opt/seed$seed/rho$rho"
            cmd=("$PYTHON" -u train.py --datasets CIFAR100 --arch WideResNet28x10Standard \
                 --optimizer "$opt" --randomseed "$seed" --epochs 200 --batch-size 128 \
                 --lr 0.05 --momentum 0.9 --wd 0.001 --schedule cosine \
                 --rho "$rho" --sigma 1 --lmbda 0.9 --cutout --workers 4 -p 200 \
                 --save-dir "$dst/checkpoints" --log-dir "$dst")
            echo "RUN H3: $opt seed=$seed rho=$rho"
            if [[ "$DRY_RUN" == 1 ]]; then
                printf 'CUDA_VISIBLE_DEVICES=%q ' "$DEVICE"; printf '%q ' "${cmd[@]}"; printf '\n'
                continue
            fi
            CUDA_VISIBLE_DEVICES="$DEVICE" "$PYTHON" - "$ROOT" "$opt" "$seed" "$rho" "${cmd[@]}" <<'PY'
from pathlib import Path
import sys
from evaluate_h3 import prepare_run
prepare_run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),sys.argv[5:])
PY
            CUDA_VISIBLE_DEVICES="$DEVICE" "${cmd[@]}"
            "$PYTHON" evaluate_h3.py --check-run --root "$ROOT" --seeds "$seed" --optimizer "$opt" --rho "$rho"
            "${analysis[@]}"
        done
    done
done
