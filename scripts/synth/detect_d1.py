"""
낱개 사진(D1)마다 빵 박스와 쟁반 박스를 찾아 저장한다 (Grounding DINO, zero-shot).
→ 탑뷰 사진 고르기, 쟁반 폭 기준 크기 보정, SAM 2 cutout 프롬프트에 쓴다.

출력: data/synth/d1_detect.csv
  file, class_name, W, H, bread_score, bread_box(bx*), union_box(ux*: score≥0.3 박스 합집합), all_boxes(json),
  tray_score, tray_box, n_bread
  좌표는 원본 해상도(EXIF 회전 적용 후) 기준 픽셀.

사용:
    python scripts/synth/detect_d1.py --processed data/processed --out data/synth
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

DET_ID = "IDEA-Research/grounding-dino-tiny"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SIDE = 1024


@torch.no_grad()
def detect(proc, model, im, text, thresh=0.25):
    inp = proc(images=im, text=text, return_tensors="pt").to(DEVICE)
    out = model(**inp)
    res = proc.post_process_grounded_object_detection(
        out, inp.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[im.size[::-1]])[0]
    return [(float(s), [float(v) for v in b]) for s, b in zip(res["scores"].cpu(), res["boxes"].cpu())]


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/synth")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    proc = AutoProcessor.from_pretrained(DET_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DET_ID).to(DEVICE).eval()

    files = sorted(Path(a.processed, "images/D1").glob("*/*.jpg"))
    rows = []
    for i, f in enumerate(files):
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        W, H = im.size
        small = im.copy()
        small.thumbnail((SIDE, SIDE))
        s = W / small.width

        breads = [d for d in detect(proc, model, small, "bread.") if area(d[1]) < 0.7 * small.width * small.height]
        trays = detect(proc, model, small, "white tray.", thresh=0.2)
        b = max(breads, key=lambda d: d[0]) if breads else (0.0, [0, 0, 0, 0])
        # 여러 조각이 든 봉지(러스크, 미니롤 등)는 조각마다 잡히므로 합친 박스(union)도 저장
        strong = [d[1] for d in breads if d[0] >= 0.3] or [b[1]]
        u = [min(x[0] for x in strong), min(x[1] for x in strong), max(x[2] for x in strong), max(x[3] for x in strong)]
        t = max(trays, key=lambda d: area(d[1])) if trays else (0.0, [0, 0, 0, 0])
        rows.append(dict(
            file=str(f.relative_to(a.processed)), class_name=f.parent.name, W=W, H=H,
            bread_score=round(b[0], 3), bx0=round(b[1][0] * s), by0=round(b[1][1] * s),
            bx1=round(b[1][2] * s), by1=round(b[1][3] * s),
            ux0=round(u[0] * s), uy0=round(u[1] * s), ux1=round(u[2] * s), uy1=round(u[3] * s),
            all_boxes=json.dumps([[round(d[0], 3)] + [round(v * s) for v in d[1]] for d in breads]),
            tray_score=round(t[0], 3), tx0=round(t[1][0] * s), ty0=round(t[1][1] * s),
            tx1=round(t[1][2] * s), ty1=round(t[1][3] * s), n_bread=len(breads)))
        if i % 100 == 0:
            print(f"{i}/{len(files)}", flush=True)

    with open(out / "d1_detect.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", out / "d1_detect.csv", len(rows))


if __name__ == "__main__":
    main()
