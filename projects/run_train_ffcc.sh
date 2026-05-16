#!/usr/bin/env bash
set -euo pipefail

cd /share/home/jhtang2024/Desktop/pj/V-I-Processing-pj

echo "========== Job Info =========="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "PWD: $(pwd)"
echo "Python: $(which python)"
python -V

echo "========== GPU Info =========="
nvidia-smi || true

echo "========== Torch Check =========="
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu count:", torch.cuda.device_count())
    print("gpu name:", torch.cuda.get_device_name(0))
PY

echo "========== Start Training =========="
python -m awb_lab.train_ffcc \
  --manifest data/metadata/simplecube_train.csv \
  --config configs/ffcc.yaml \
  --out results/checkpoints/ffcc.pt \
  --log-csv results/tables/ffcc_train_log.csv

echo "========== Training Finished =========="
date
