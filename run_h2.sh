#!/usr/bin/env bash
set -euo pipefail
mode=${1:-report}
case "$mode" in report|all|resnet18|VGG16BN|pilot) ;; *) echo "Usage: bash $0 [report|all|resnet18|VGG16BN|pilot]" >&2; exit 2;; esac
[[ -f evaluate_h2.py ]] || { echo 'Run from the repository root.' >&2; exit 2; }
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-0}
TRAINING_SEED=${TRAINING_SEED:-1}
DATA_ROOT=${DATA_ROOT:-datasets}
OUTPUT_ROOT=${OUTPUT_ROOT:-reports/h2}
REPORT=${REPORT:-H2_REPORT.md}
consolidate() {
    "$PYTHON" -B - "$OUTPUT_ROOT/resnet18" "$OUTPUT_ROOT/VGG16BN" "$REPORT" <<'PY'
from pathlib import Path
import sys
from evaluate_h2 import write_combined_report
write_combined_report([Path(sys.argv[1]),Path(sys.argv[2])],Path(sys.argv[3]))
PY
}
if [[ "$mode" == report ]]; then consolidate; exit 0; fi
architectures=(resnet18 VGG16BN)
if [[ "$mode" == resnet18 || "$mode" == VGG16BN ]]; then architectures=("$mode"); fi
for arch in "${architectures[@]}"; do
    output="$OUTPUT_ROOT/$arch"
    settings=(--samples 2000 --directions 10 --verify-full-test)
    if [[ "$mode" == pilot ]]; then output="$OUTPUT_ROOT/validation/$arch"; settings=(--samples 1000 --directions 3); fi
    sam=$("$PYTHON" -c 'from pathlib import Path; import sys; from evaluate_h4 import run_directory; print(run_directory(Path("results"),"SAM",int(sys.argv[1]),sys.argv[2])/"checkpoints/model.th")' "$TRAINING_SEED" "$arch")
    fsam=$("$PYTHON" -c 'from pathlib import Path; import sys; from evaluate_h4 import run_directory; print(run_directory(Path("results"),"FriendlySAM",int(sys.argv[1]),sys.argv[2])/"checkpoints/model.th")' "$TRAINING_SEED" "$arch")
    sgd=$("$PYTHON" -c 'from pathlib import Path; import sys; from evaluate_h4 import run_directory; print(run_directory(Path("results"),"SGD",int(sys.argv[1]),sys.argv[2])/"checkpoints/model.th")' "$TRAINING_SEED" "$arch")
    echo "H2 inference only: $arch, SGD/SAM/F-SAM; output: $output"
    CUDA_VISIBLE_DEVICES="$DEVICE" "$PYTHON" -B evaluate_h2.py --dataset SVHN --arch "$arch" \
      --sam "$sam" --fsam "$fsam" --sgd "$sgd" --data-root "$DATA_ROOT" \
      --radii 0.1 0.5 1.0 2.0 --seed 42 --batch-size 128 --device cuda \
      "${settings[@]}" --output-dir "$output"
done
if [[ "$mode" != pilot && -f "$OUTPUT_ROOT/resnet18/result.json" && -f "$OUTPUT_ROOT/VGG16BN/result.json" ]]; then
    consolidate
fi
