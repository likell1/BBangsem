"""
기준 쟁반(learn_set, train_base) 라벨 초안: 빵 박스 + 클래스.
사용자가 시트를 보고 틀린 것만 고친다 → data/synth/base_labels_fix.csv

1) USB learn_set HEIC → data/processed/images/base/{IMG_xxxx}.jpg (q95, EXIF 회전 적용, 원본은 건드리지 않음)
2) Grounding DINO("bread.") → 쟁반 전체 박스 제거, NMS, 큰 박스 안에 든 작은 박스 제거
3) DINOv2 kNN: DB = 낱개 사진 877장 crop (봉지 단위 union 박스). 클래스 점수 = 그 클래스 DB와의 최대 코사인 유사도
4) 같은 클래스로 분류된 박스가 붙어 있으면 합친다 (여러 조각이 든 봉지 = 박스 1개 규칙)

출력:
  data/synth/base_labels_draft.csv  file, W, H, box_id, x0,y0,x1,y1, cls, score, margin, top3
  results/synth/base_label_sheet_{n}.jpg

사용:
    python scripts/synth/label_base.py                 # 기준 쟁반 (learn_set)
    python scripts/synth/label_base.py --set val       # 검증 세트 실제 쟁반 (10/29~30, 42장)
검증 세트도 '같은 클래스 박스 합치기'를 한다 (여러 조각 봉지가 조각마다 잡히는 경우가 더 많음). 같은 빵 2개가 나란히 있으면 잘못 합쳐질 수 있어 사람이 확인한다.
⚠️ test 세트에는 쓰지 않는다 (정답은 사람이 직접 만들고 모델 결과는 보지 않는다).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pillow_heif
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import AutoImageProcessor, AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor

pillow_heif.register_heif_opener()
DET_ID = "IDEA-Research/grounding-dino-tiny"
EMB_ID = "facebook/dinov2-small"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
FONT = str(Path.home() / "Library/Fonts/Pretendard-SemiBold.ttf")
PROC, SYNTH = Path("data/processed"), Path("data/synth")
SETS = {
    "base": dict(split="data/splits/learn_set_split.csv", role="train_base", src="/Volumes/USB/data/learn_set",
                 img="images/base", draft=SYNTH / "base_labels_draft.csv", sheet="results/synth/base_label_sheet",
                 merge=True, per=24, cols=6, T=320),
    "val": dict(split="data/splits/test_folder_split.csv", role="val", src="/Volumes/USB/data/test_set",
                img="images/val", draft=Path("data/labels/val_draft.csv"), sheet="results/labels/val_sheet",
                merge=True, per=12, cols=4, T=480),
}


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (area(a) + area(b) - i + 1e-9)


def gap(a, b):
    """두 박스 사이 거리 (겹치면 0)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def pad_square(im):
    s = max(im.size)
    c = Image.new("RGB", (s, s), (255, 255, 255))
    c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return c


def crop(im, b, m=0.05):
    w, h = b[2] - b[0], b[3] - b[1]
    return im.crop((max(0, b[0] - m * w), max(0, b[1] - m * h), min(im.width, b[2] + m * w), min(im.height, b[3] + m * h)))


class Embedder:
    def __init__(self):
        self.p = AutoImageProcessor.from_pretrained(EMB_ID)
        self.m = AutoModel.from_pretrained(EMB_ID).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, crops, bs=48):
        out = []
        for i in range(0, len(crops), bs):
            x = self.p(images=[pad_square(c) for c in crops[i:i + bs]], return_tensors="pt").to(DEVICE)
            out.append(torch.nn.functional.normalize(self.m(**x).pooler_output, dim=-1).cpu().numpy())
        return np.concatenate(out)


def convert(cfg) -> list[Path]:
    split = pd.read_csv(cfg["split"], encoding="utf-8-sig")
    out = PROC / cfg["img"]
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in split[split.role == cfg["role"]].file:
        dst = out / (Path(f).stem + ".jpg")
        if not dst.exists():
            ImageOps.exif_transpose(Image.open(Path(cfg["src"]) / f)).convert("RGB").save(dst, quality=95)
        paths.append(dst)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="base", choices=list(SETS))
    ap.add_argument("--thresh", type=float, default=0.3)
    a = ap.parse_args()
    cfg = SETS[a.set]

    bases = convert(cfg)
    print(a.set, "images:", len(bases))

    emb = Embedder()
    db_cache = SYNTH / "d1_db.npz"
    det1 = pd.read_csv(SYNTH / "d1_detect.csv")
    det1 = det1[det1.bread_score > 0]
    classes = sorted(det1.class_name.unique())
    if db_cache.exists():
        z = np.load(db_cache)
        db, db_y = z["feat"], z["y"]
    else:
        crops = []
        for r in det1.itertuples():
            im = Image.open(PROC / r.file).convert("RGB")
            crops.append(crop(im, [r.ux0, r.uy0, r.ux1, r.uy1]))
        db = emb(crops)
        db_y = np.array([classes.index(c) for c in det1.class_name])
        np.savez(db_cache, feat=db, y=db_y)
    print("DB:", db.shape)

    gp = AutoProcessor.from_pretrained(DET_ID)
    gm = AutoModelForZeroShotObjectDetection.from_pretrained(DET_ID).to(DEVICE).eval()

    rows = []
    for p in bases:
        im = Image.open(p).convert("RGB")
        small = im.copy()
        small.thumbnail((1024, 1024))
        k = im.width / small.width
        inp = gp(images=small, text="bread.", return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            o = gm(**inp)
        res = gp.post_process_grounded_object_detection(
            o, inp.input_ids, threshold=a.thresh, text_threshold=a.thresh, target_sizes=[small.size[::-1]])[0]
        dets = sorted(((float(s), (b * k).tolist()) for s, b in zip(res["scores"].cpu(), res["boxes"].cpu().numpy())
                       if area(b * k) < 0.5 * im.width * im.height), key=lambda d: -d[0])
        kept = []
        for d in dets:
            if all(iou(d[1], q[1]) < 0.5 for q in kept):
                kept.append(d)
        # 큰 박스 안에 80% 이상 들어간 작은 박스(조각·태그)는 뺀다
        def inside(a, b):
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            return ix * iy / (area(a) + 1e-9)
        kept = [d for d in kept if not any(inside(d[1], q[1]) > 0.8 and area(q[1]) > area(d[1]) for q in kept)]
        if not kept:
            rows.append(dict(file=p.name, W=im.width, H=im.height, box_id=-1))
            continue

        def classify(boxes):
            f = emb([crop(im, b) for b in boxes])
            sim = f @ db.T
            sc = np.stack([sim[:, db_y == c].max(1) for c in range(len(classes))], 1)
            return sc

        boxes = [d[1] for d in kept]
        sc = classify(boxes)
        # 같은 클래스 + 서로 붙어 있는 박스는 합친다 (봉지 단위 박스 1개)
        merged = True
        while cfg["merge"] and merged and len(boxes) > 1:
            merged = False
            top = sc.argmax(1)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if top[i] == top[j] and gap(boxes[i], boxes[j]) < 0.03 * im.width:
                        b = [min(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1]),
                             max(boxes[i][2], boxes[j][2]), max(boxes[i][3], boxes[j][3])]
                        boxes = [x for t, x in enumerate(boxes) if t not in (i, j)] + [b]
                        sc = classify(boxes)
                        merged = True
                        break
                if merged:
                    break

        for bi, (b, s) in enumerate(zip(boxes, sc)):
            o3 = np.argsort(-s)[:3]
            rows.append(dict(file=p.name, W=im.width, H=im.height, box_id=bi,
                             x0=round(b[0]), y0=round(b[1]), x1=round(b[2]), y1=round(b[3]),
                             cls=classes[o3[0]], score=round(float(s[o3[0]]), 3),
                             margin=round(float(s[o3[0]] - s[o3[1]]), 3),
                             top3=json.dumps([[classes[c], round(float(s[c]), 3)] for c in o3], ensure_ascii=False)))
        print(p.name, [(r["cls"], r["score"]) for r in rows if r["file"] == p.name], flush=True)

    df = pd.DataFrame(rows)
    cfg["draft"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg["draft"], index=False, encoding="utf-8-sig")
    print("saved", cfg["draft"], "boxes:", (df.box_id >= 0).sum(), "no box:", (df.box_id < 0).sum())
    draw(df, cfg)


def draw(df, cfg):
    per, cols, T = cfg["per"], cfg["cols"], cfg["T"]
    Path(cfg["sheet"]).parent.mkdir(parents=True, exist_ok=True)
    font, small = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 15)
    n_max = df.groupby("file").size().max()
    H = T * 4 // 3 + 40 + 18 * n_max
    files = sorted(df.file.unique())
    for si in range(0, len(files), per):
        fs = files[si:si + per]
        sheet = Image.new("RGB", (cols * T, ((len(fs) + cols - 1) // cols) * H), "white")
        dr = ImageDraw.Draw(sheet)
        for i, f in enumerate(fs):
            im = Image.open(PROC / cfg["img"] / f).convert("RGB")
            im.thumbnail((T - 10, T * 4 // 3 - 10))
            k = im.width / df[df.file == f].W.iloc[0]
            x, y = (i % cols) * T + 5, (i // cols) * H + 28
            dr.text((x, y - 24), f"{si + i + 1:02d}  {Path(f).stem}", fill="black", font=font)
            sheet.paste(im, (x, y))
            ty = y + im.height + 4
            for r in df[(df.file == f) & (df.box_id >= 0)].itertuples():
                col = (15, 90, 70) if r.margin >= 0.05 else (240, 140, 0)
                dr.rectangle([x + r.x0 * k, y + r.y0 * k, x + r.x1 * k, y + r.y1 * k], outline=col, width=3)
                dr.text((x + r.x0 * k + 3, y + r.y0 * k + 2), str(r.box_id + 1), fill=col, font=font)
                dr.text((x, ty), f"{r.box_id + 1}. {r.cls} ({r.score:.2f})", fill=col, font=small)
                ty += 18
        p = Path(f"{cfg['sheet']}_{si // per + 1}.jpg")
        sheet.save(p, quality=85)
        print("sheet", p)


if __name__ == "__main__":
    main()
