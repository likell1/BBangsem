"""
YOLO11 1클래스("bread") 탐지 학습. 로컬(MPS)·vast.ai(CUDA) 공용.

증강은 CLAUDE.md 7장 규칙을 따른다
- hue 변경 금지 → hsv_h = 0
- 밝기·대비 ±20% 정도 → hsv_v = 0.25, 채도 약하게 hsv_s = 0.25 (약한 색온도 변화 대용)
- flip, mosaic, 이동, 크기 변화 OK / 과도한 원근 변형 금지 → perspective = 0, shear = 0
- 크기 변화: 고정 카메라면 ±10~15%지만 지금 val·test는 손으로 들고 찍어서 scale = 0.3
- 90° 회전은 Ultralytics에 없어서 flipud + fliplr로 대신 (합성 단계에서 이미 90° 회전을 넣었다)

사용:
    python scripts/train/train_yolo.py --data data/yolo/e5a_synth.yaml --name e5a
    python scripts/train/train_yolo.py --data data/yolo/e5a_synth.yaml --name smoke --epochs 1 --fraction 0.02 --imgsz 640
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml


def abs_yaml(p: str) -> str:
    """yaml의 path: . 를 yaml이 있는 폴더의 절대 경로로 바꾼 임시 파일."""
    p = Path(p).resolve()
    d = yaml.safe_load(p.read_text())
    d["path"] = str(p.parent)
    tmp = Path(tempfile.gettempdir()) / f"abs_{p.name}"
    tmp.write_text(yaml.safe_dump(d, allow_unicode=True))
    return str(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 (CUDA), mps, cpu. 기본: 자동")
    ap.add_argument("--fraction", type=float, default=1.0, help="학습 데이터 일부만 (스모크 테스트)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs/yolo")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = a.device or ("0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(a.model)
    model.train(
        data=abs_yaml(a.data), name=a.name, project=str(Path(a.project).resolve()), exist_ok=True,
        imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=device, workers=a.workers, fraction=a.fraction,
        seed=0, deterministic=True, patience=20, cos_lr=True, plots=True,
        # 증강 (규칙 반영)
        hsv_h=0.0, hsv_s=0.25, hsv_v=0.25,
        degrees=0.0, shear=0.0, perspective=0.0,
        translate=0.1, scale=0.3,
        fliplr=0.5, flipud=0.5,
        mosaic=1.0, close_mosaic=10, mixup=0.0, copy_paste=0.0,
    )
    m = model.val(data=abs_yaml(a.data), imgsz=a.imgsz, device=device, split="val", plots=True,
                  project=str(Path(a.project).resolve()), name=a.name + "_val", exist_ok=True)
    print(f"[{a.name}] val mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f} P={m.box.mp:.4f} R={m.box.mr:.4f}")


if __name__ == "__main__":
    main()
