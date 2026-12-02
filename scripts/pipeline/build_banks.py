"""
분류용 임베딩 저장소(bank) 만들기 → data/emb/*.npz  (feat: L2 정규화 384차원, y: 클래스 번호, src: 출처)

  d1     낱개 사진 861장 (봉지 단위 union 박스 crop, 모든 각도)
  base   기준 쟁반 원본 72장의 빵 79개 (실제 쟁반 위 모습)
  synth  합성 쟁반에 붙인 빵 9,562개 (가림·회전·크기 변화가 들어간 모습)
  val_gt 검증 세트 정답 박스 139개 (평가용, 학습에 쓰지 않음)

모두 train 데이터에서 나온다 (val_gt만 예외 — 분류기 비교·기준값 튜닝용).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Embedder, classes, crop, load_rgb  # noqa: E402

OUT = Path("data/emb")


def save(name, feats, ys, src):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}.npz", feat=feats, y=np.array(ys), src=np.array(src))
    print(name, feats.shape)


def main():
    C = classes()
    ci = {c: i for i, c in enumerate(C)}
    emb = Embedder()
    todo = sys.argv[1:] or ["d1", "base", "synth", "val_gt"]

    if "d1" in todo:
        d = pd.read_csv("data/synth/d1_detect.csv")
        d = d[d.bread_score > 0]
        crops = [crop(load_rgb(Path("data/processed") / r.file), [r.ux0, r.uy0, r.ux1, r.uy1]) for r in d.itertuples()]
        save("d1", emb(crops), [ci[c] for c in d.class_name], list(d.file))

    if "base" in todo:
        d = pd.read_csv("data/synth/base_labels.csv")
        crops, ys, src = [], [], []
        for f, g in d.groupby("file"):
            im = load_rgb(Path("data/processed/images/base") / f)
            for r in g.itertuples():
                crops.append(crop(im, [r.x0, r.y0, r.x1, r.y1]))
                ys.append(ci[r.cls])
                src.append(f)
        save("base", emb(crops), ys, src)

    if "synth" in todo:
        d = pd.read_csv("data/synth/trays/annotations.csv")
        d = d[d.src == "paste"]
        feats, ys, src = [], [], []
        for f, g in d.groupby("file"):
            im = load_rgb(Path("data/synth/trays/images") / f)
            cs = [crop(im, [r.x0, r.y0, r.x1, r.y1]) for r in g.itertuples()]
            feats.append(cs)
            ys += [ci[c] for c in g.cls]
            src += [f] * len(g)
        flat = [c for cs in feats for c in cs]
        out = []
        for i in range(0, len(flat), 1024):
            out.append(emb(flat[i:i + 1024]))
            print("synth", i + len(flat[i:i + 1024]), "/", len(flat), flush=True)
        save("synth", np.concatenate(out), ys, src)

    if "val_gt" in todo:
        d = pd.read_csv("data/labels/val_labels.csv")
        crops, ys, src = [], [], []
        for f, g in d.groupby("file"):
            im = load_rgb(Path("data/processed/images/val") / f)
            for r in g.itertuples():
                crops.append(crop(im, [r.x0, r.y0, r.x1, r.y1]))
                ys.append(ci[r.cls])
                src.append(f)
        save("val_gt", emb(crops), ys, src)


if __name__ == "__main__":
    main()
