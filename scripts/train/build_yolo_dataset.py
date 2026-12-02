"""
YOLO(1클래스 "bread") 학습용 데이터셋 폴더 구성.

data/yolo/
  images/train_synth  labels/train_synth   합성 쟁반 3,000장 (심볼릭 링크)
  images/train_base   labels/train_base    기준 쟁반 원본 72장 (긴 변 1280px로 줄임, 실제 사진)
  images/val          labels/val           검증 실제 쟁반 42장 (긴 변 1280px)
  e5a_synth.yaml         train = 합성만
  images/train_base_x5  labels/train_base_x5  기준 쟁반을 REPEAT번 반복한 링크 (이름만 다르게)
  e5b_synth_real.yaml    train = 합성 + 기준 쟁반 원본 × REPEAT (실제 사진 비중 ↑)
yaml의 path는 '.'이다. 학습 스크립트(train_yolo.py)가 실행할 때 절대 경로로 바꿔서 쓴다.

⚠️ test 세트는 여기 넣지 않는다 (마지막에 한 번만 평가).
업로드할 때는 scripts/train/pack.sh가 링크를 실제 파일로 풀어서 묶는다.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path("data/yolo")
LONG = 1280
REPEAT = 5      # 기준 쟁반 72장 × 5 = 360장 ≈ 합성 대비 12%


def link_synth():
    for kind in ("images", "labels"):
        d = ROOT / kind / "train_synth"
        d.mkdir(parents=True, exist_ok=True)
        for p in sorted(Path("data/synth/trays", kind).iterdir()):
            q = d / p.name
            if not q.exists():
                os.symlink(p.resolve(), q)


def export_real(split: str, img_dir: Path, labels: pd.DataFrame):
    (ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
    (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for f, g in labels.groupby("file"):
        dst = ROOT / "images" / split / f
        if not dst.exists():
            im = Image.open(img_dir / f).convert("RGB")
            im.thumbnail((LONG, LONG), Image.LANCZOS)
            im.save(dst, quality=92)
        W, H = g.W.iloc[0], g.H.iloc[0]
        (ROOT / "labels" / split / (Path(f).stem + ".txt")).write_text("".join(
            f"0 {(r.x0 + r.x1) / 2 / W:.6f} {(r.y0 + r.y1) / 2 / H:.6f} {(r.x1 - r.x0) / W:.6f} {(r.y1 - r.y0) / H:.6f}\n"
            for r in g.itertuples()))
    return labels.file.nunique()


def repeat_base():
    for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
        d = ROOT / kind / f"train_base_x{REPEAT}"
        d.mkdir(parents=True, exist_ok=True)
        for p in sorted((ROOT / kind / "train_base").glob("*" + ext)):
            for k in range(REPEAT):
                q = d / f"r{k}_{p.name}"
                if not q.exists():
                    os.symlink(p.resolve(), q)


def write_yaml(name, train):
    tr = "\n".join(f"  - images/{t}" for t in train)
    (ROOT / name).write_text(f"# 자동 생성: scripts/train/build_yolo_dataset.py\npath: .\ntrain:\n{tr}\nval: images/val\nnames:\n  0: bread\n")


def main():
    link_synth()
    nb = export_real("train_base", Path("data/processed/images/base"), pd.read_csv("data/synth/base_labels.csv"))
    nv = export_real("val", Path("data/processed/images/val"), pd.read_csv("data/labels/val_labels.csv"))
    write_yaml("e5a_synth.yaml", ["train_synth"])
    repeat_base()
    write_yaml("e5b_synth_real.yaml", ["train_synth", f"train_base_x{REPEAT}"])
    ns = len(list((ROOT / "images/train_synth").iterdir()))
    print(f"train_synth {ns}, train_base {nb} (×{REPEAT} in E5-b), val {nv}")


if __name__ == "__main__":
    main()
