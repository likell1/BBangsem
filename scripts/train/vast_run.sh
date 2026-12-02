#!/usr/bin/env bash
# vast.ai GPU 인스턴스(PyTorch 이미지)에서 실행. /workspace에 bakery_train.tar.gz를 올린 뒤:
#   cd /workspace && tar xzf bakery_train.tar.gz && bash bakery_train/vast_run.sh
# 끝나면 /workspace/bakery_runs.tar.gz 를 내려받는다.
set -euo pipefail
cd "$(dirname "$0")"

pip install -q "ultralytics==8.4.210"   # 로컬 시험과 같은 버전
nvidia-smi --query-gpu=name,memory.total --format=csv

EPOCHS=${EPOCHS:-80}
BATCH=${BATCH:-16}
IMGSZ=${IMGSZ:-1024}

# E5-a: 합성만 / E5-b: 합성 + 기준 쟁반 원본(실제 사진) ×5
python train_yolo.py --data yolo/e5a_synth.yaml      --name e5a_synth      --epochs "$EPOCHS" --batch "$BATCH" --imgsz "$IMGSZ" --project runs/yolo 2>&1 | tee log_e5a.txt
python train_yolo.py --data yolo/e5b_synth_real.yaml --name e5b_synth_real --epochs "$EPOCHS" --batch "$BATCH" --imgsz "$IMGSZ" --project runs/yolo 2>&1 | tee log_e5b.txt

grep -h "val mAP50" log_e5a.txt log_e5b.txt
tar czf ../bakery_runs.tar.gz runs log_e5a.txt log_e5b.txt
echo "done → /workspace/bakery_runs.tar.gz"
