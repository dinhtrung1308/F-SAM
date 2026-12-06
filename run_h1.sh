#!/usr/bin/env bash
set -euo pipefail

# Manual H1: ResNet-18 / VGG16-BN, SGD / SAM / F-SAM, SVHN, 200 epochs.
mode=${1:-all}
case "$mode" in all|sgd|sam|fsam) ;; *) echo "Usage: bash $0 [all|sgd|sam|fsam]" >&2; exit 2;; esac
[[ -f train.py && -f utils.py ]] || { echo 'Run from the repository root.' >&2; exit 2; }
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-0}
ROOT=${ROOT:-results}
DATA_ROOT=${DATA_ROOT:-datasets}
OUTPUT_DIR=${OUTPUT_DIR:-reports/h1_svhn}
REPORT=${REPORT:-H1_REPORT.md}
SEEDS=${SEEDS:-1}
MODELS=${MODELS:-resnet18 VGG16BN}
DOWNLOAD=${DOWNLOAD:-0}
DRY_RUN=${DRY_RUN:-0}
[[ "$DOWNLOAD" =~ ^[01]$ && "$DRY_RUN" =~ ^[01]$ ]] || { echo 'DOWNLOAD and DRY_RUN must be 0 or 1.' >&2; exit 2; }
command -v "$PYTHON" >/dev/null || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
read -r -a seeds <<< "$SEEDS"
read -r -a models <<< "$MODELS"
"$PYTHON" -c 'import sys; x=list(map(int,sys.argv[1:])); assert x and min(x)>=0 and len(set(x))==len(x), "Seeds must be distinct nonnegative integers"' "${seeds[@]}"
"$PYTHON" -c 'import sys; from evaluate_h1 import MODELS; x=sys.argv[1:]; assert x and len(set(x))==len(x) and set(x)<=set(MODELS), "MODELS must contain distinct resnet18 and/or VGG16BN"' "${models[@]}"
optimizers=(SGD SAM FriendlySAM)
if [[ "$mode" == sgd ]]; then optimizers=(SGD); fi
if [[ "$mode" == sam ]]; then optimizers=(SAM); fi
if [[ "$mode" == fsam ]]; then optimizers=(FriendlySAM); fi
declare -A complete=()
new_runs=0
for arch in "${models[@]}"; do
    for seed in "${seeds[@]}"; do
        for opt in "${optimizers[@]}"; do
            code=0
            "$PYTHON" evaluate_h1.py --check-run --root "$ROOT" --model "$arch" --seeds "$seed" --optimizer "$opt" || code=$?
            if [[ "$code" == 0 ]]; then
                complete["$arch:$seed:$opt"]=1
            elif [[ "$code" == 3 ]]; then
                complete["$arch:$seed:$opt"]=0
                new_runs=$((new_runs+1))
            else
                echo "Incomplete or invalid H1 run: $arch $opt seed=$seed. Preserve it and use a fresh ROOT." >&2
                exit "$code"
            fi
        done
    done
done
echo "H1: $new_runs new SVHN runs; architectures: ${models[*]}; 200 epochs each, from scratch."
echo 'SGD uses one pass; SAM and F-SAM use two. See H1_README.md for runtime guidance.'
if [[ "$DRY_RUN" == 0 && "$new_runs" != 0 ]]; then
    CUDA_VISIBLE_DEVICES="$DEVICE" "$PYTHON" -c 'import evaluate_h1, torch, matplotlib, scipy; assert torch.cuda.is_available(), "CUDA unavailable; no training started"; print("GPU:",torch.cuda.get_device_name(0))'
    "$PYTHON" - "$DATA_ROOT" "$DOWNLOAD" <<'PY'
from pathlib import Path
import sys
from torchvision.datasets import SVHN
root=Path(sys.argv[1])/'SVHN'
for split,count in [('train',73257),('test',26032)]:
    dataset=SVHN(str(root),split=split,download=sys.argv[2]=='1')
    assert len(dataset)==count, f'Unexpected SVHN {split} count'
    assert set(dataset.labels.tolist())==set(range(10)), 'SVHN labels must be 0–9'
    print(f'Verified SVHN {split}: {len(dataset)} images')
PY
fi
refresh_report() {
    "$PYTHON" evaluate_h1.py --root "$ROOT" --seeds "${seeds[@]}" --models "${models[@]}" --output-dir "$OUTPUT_DIR" --report "$REPORT"
}
if [[ "$DRY_RUN" == 0 ]]; then refresh_report; fi
for arch in "${models[@]}"; do
    for seed in "${seeds[@]}"; do
        for opt in "${optimizers[@]}"; do
            if [[ "${complete[$arch:$seed:$opt]}" == 1 ]]; then echo "SKIP verified: $arch $opt seed=$seed"; continue; fi
            dst=$("$PYTHON" - "$ROOT" "$opt" "$seed" "$arch" <<'PY'
from pathlib import Path
import sys
from evaluate_h1 import run_directory
print(run_directory(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4]))
PY
)
            cmd=("$PYTHON" -u train.py --datasets SVHN --data-root "$DATA_ROOT" --arch "$arch" \
                 --optimizer "$opt" --randomseed "$seed" --epochs 200 --batch-size 128 \
                 --lr 0.05 --momentum 0.9 --wd 0.001 --schedule cosine \
                 --workers 4 -p 200 --save-dir "$dst/checkpoints" --log-dir "$dst")
            if [[ "$opt" != SGD ]]; then cmd+=(--rho 0.1 --sigma 1 --lmbda 0.6); fi
            echo "RUN H1: $arch $opt seed=$seed"
            if [[ "$DRY_RUN" == 1 ]]; then
                printf 'CUDA_VISIBLE_DEVICES=%q ' "$DEVICE"
                printf '%q ' "${cmd[@]}"
                printf '\n'
                continue
            fi
            CUDA_VISIBLE_DEVICES="$DEVICE" "$PYTHON" - "$ROOT" "$opt" "$seed" "$DATA_ROOT" "$arch" "${cmd[@]}" <<'PY'
from pathlib import Path
import sys
from evaluate_h1 import prepare_run
prepare_run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),Path(sys.argv[4]),sys.argv[6:],model=sys.argv[5])
PY
            CUDA_VISIBLE_DEVICES="$DEVICE" "${cmd[@]}"
            "$PYTHON" evaluate_h1.py --check-run --root "$ROOT" --model "$arch" --seeds "$seed" --optimizer "$opt"
            refresh_report
        done
    done
done
