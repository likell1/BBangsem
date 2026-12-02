#!/usr/bin/env bash
# vast.ai에 올릴 묶음 만들기: dist/bakery_train.tar.gz
#   bakery_train/yolo/...        (심볼릭 링크를 실제 파일로 풀어서)
#   bakery_train/train_yolo.py, vast_run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
rm -rf dist/bakery_train && mkdir -p dist/bakery_train
cp -RL data/yolo dist/bakery_train/yolo
rm -f dist/bakery_train/yolo/labels/*/*.cache dist/bakery_train/yolo/labels/*.cache 2>/dev/null || true
cp scripts/train/train_yolo.py scripts/train/vast_run.sh dist/bakery_train/
COPYFILE_DISABLE=1 tar --no-xattrs -czf dist/bakery_train.tar.gz -C dist bakery_train   # 맥 전용 ._ 파일·확장 속성 제외
rm -rf dist/bakery_train
ls -lh dist/bakery_train.tar.gz
