"""
탑뷰 낱개 사진에서 빵을 SAM 2로 잘라낸다 → 합성 쟁반에 붙일 재료(cutout).

- 프롬프트: d1_detect.csv의 합친 박스(union, 봉지 단위)
- 마스크 후처리: 가장 큰 덩어리만 남기고 구멍 메우기 → 경계 2px 줄이기 → feathering
- 크기 기준: 탑뷰 사진은 쟁반이 화면 폭을 거의 채운다 → cutout 폭/이미지 폭(w_rel)을 '쟁반 폭 대비 크기'로 쓴다
- 추가 재료(뒷면 근접 사진 등): data/synth/d1_extra_cutouts.csv (file,note)
  쟁반 대비 크기를 알 수 없으므로, 같은 클래스 탑뷰 cutout의 긴 변 중앙값에 맞춘다 (scale_src=matched)

출력:
  data/synth/cutouts/{class}/{stem}.png   RGBA, 마스크 bbox로 crop
  data/synth/cutouts.csv                  class_name, file, cutout, w_rel, h_rel(cutout 크기/이미지 폭),
                                          lx0..ly1(cutout 안 라벨 박스, 0~1), fill, flag, scale_src
  results/synth/cutout_sheet_{n}.jpg      확인용

⚠️ 다시 실행했다면 이어서 cutout_pkg.py도 실행해야 포장·태그 상품(7종)이 포장 포함으로 바뀐다.
눈으로 보고 뺄 cutout: data/synth/cutout_exclude.csv (file,reason) → cutouts.csv의 use 열에 반영

사용:
    python scripts/synth/cutout_d1.py                # 전체
    python scripts/synth/cutout_d1.py --limit 12     # 샘플만 (품질 확인)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy import ndimage
from transformers import Sam2Model, Sam2Processor

SAM_ID = "facebook/sam2.1-hiera-tiny"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
WORK_W = 2048          # 작업 해상도 (이미지 폭). 합성 쟁반 해상도보다 크게 잡아 여유를 둔다
ERODE_PX = 2
OPEN_R = 8       # px @2048. 이보다 얇은 돌기는 본체에서 뺀다
CLOSE_R = 30     # px @2048. 이보다 좁은 홈은 메운다
FEATHER = 1.2
FONT = str(Path.home() / "Library/Fonts/Pretendard-SemiBold.ttf")


def largest(m: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (np.argmax(sizes) + 1)
    return m


def disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def clean_mask(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """→ (body, paste)
    body : 얇게 튀어나온 부분(태그 끝, 막대, 비닐 자락)을 opening으로 떼어낸 빵 본체 → 라벨 박스 기준
    paste: 본체의 움푹 파인 곳(태그가 가린 자리 등)을 closing으로 메운 붙여넣기용 마스크.
           메운 자리에는 원본의 쟁반·비닐·태그가 그대로 들어가서 자연스럽다"""
    m = largest(m)
    body = largest(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(OPEN_R)).astype(bool))
    paste = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, disk(CLOSE_R)).astype(bool)
    paste = ndimage.binary_fill_holes(paste | body)
    if ERODE_PX:
        paste = cv2.erode(paste.astype(np.uint8), disk(ERODE_PX)).astype(bool)
    return body, paste


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--synth", default="data/synth")
    ap.add_argument("--sheets", default="results/synth")
    ap.add_argument("--limit", type=int, default=0, help="클래스마다 앞에서 1장씩, 총 N장만 (품질 확인용)")
    a = ap.parse_args()
    synth, proc = Path(a.synth), Path(a.processed)

    det = pd.read_csv(synth / "d1_detect.csv").set_index("file")
    top = pd.read_csv(synth / "d1_topview.csv")
    jobs = [(f, "topview") for f in top[top.is_top].file]
    extra_p = synth / "d1_extra_cutouts.csv"
    if extra_p.exists():
        jobs += [(f, "matched") for f in pd.read_csv(extra_p, encoding="utf-8-sig").file]
    if a.limit:
        seen, js = set(), []
        for f, s in jobs:
            c = Path(f).parent.name
            if c not in seen:
                seen.add(c)
                js.append((f, s))
        jobs = js[:a.limit]

    sp = Sam2Processor.from_pretrained(SAM_ID)
    sm = Sam2Model.from_pretrained(SAM_ID).to(DEVICE).eval()

    rows = []
    for i, (f, scale_src) in enumerate(jobs):
        r = det.loc[f]
        im = ImageOps.exif_transpose(Image.open(proc / f)).convert("RGB")
        s = WORK_W / im.width
        im = im.resize((WORK_W, round(im.height * s)), Image.LANCZOS)
        box = [r.ux0 * s, r.uy0 * s, r.ux1 * s, r.uy1 * s]

        inp = sp(images=im, input_boxes=[[box]], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = sm(**inp, multimask_output=False)
        m = sp.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0, 0].numpy() > 0
        body, m = clean_mask(m)
        if body.sum() == 0:
            rows.append(dict(class_name=Path(f).parent.name, file=f, cutout="", w_rel=0, h_rel=0, fill=0,
                             flag="마스크 없음", scale_src=scale_src))
            continue

        ys, xs = np.where(body)                      # 라벨 박스 = 빵 본체
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        ys, xs = np.where(m)                         # 잘라낼 범위 = 붙여넣기 마스크
        px0, py0, px1, py1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        fill = body.sum() / max(box_area, 1)
        # 마스크가 박스를 얼마나 덮는지: 너무 작으면 일부만 잡힌 것, 박스 밖으로 크게 나가면 배경까지 잡힌 것
        over = ((x1 - x0) * (y1 - y0)) / max(box_area, 1)
        flag = ""
        if fill < 0.35:
            flag = "마스크가 박스보다 많이 작음"
        elif over > 1.3:
            flag = "마스크가 박스 밖으로 나감"
        else:
            # 볼록 껍질 대비 면적(solidity)이 낮으면 태그 등에 가려 크게 파인 모양 → 붙이면 부자연스러울 수 있음
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
            if m.sum() / max(hull, 1) < 0.85:
                flag = "모양이 크게 파임"

        alpha = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(FEATHER))
        rgba = im.convert("RGBA")
        rgba.putalpha(alpha)
        pad = 4
        cx0, cy0 = max(0, px0 - pad), max(0, py0 - pad)
        cut = rgba.crop((cx0, cy0, min(im.width, px1 + pad), min(im.height, py1 + pad)))
        cls = Path(f).parent.name
        dst = synth / "cutouts" / cls / (Path(f).stem + ".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        cut.save(dst)
        rows.append(dict(class_name=cls, file=f, cutout=str(dst.relative_to(synth)),
                         w_rel=round(cut.width / WORK_W, 4), h_rel=round(cut.height / WORK_W, 4),
                         # cutout 이미지 안에서 라벨 박스(빵 본체) 위치, 0~1 비율
                         lx0=round((x0 - cx0) / cut.width, 4), ly0=round((y0 - cy0) / cut.height, 4),
                         lx1=round((x1 - cx0) / cut.width, 4), ly1=round((y1 - cy0) / cut.height, 4),
                         fill=round(fill, 3), flag=flag, scale_src=scale_src))
        if i % 50 == 0:
            print(f"{i}/{len(jobs)}", flush=True)

    df = pd.DataFrame(rows)
    # 뒷면 근접 사진 등: 같은 클래스 탑뷰 cutout의 긴 변 중앙값에 맞춰 크기 보정
    tv = df[(df.scale_src == "topview") & (df.cutout != "")]
    long_med = tv.assign(L=tv[["w_rel", "h_rel"]].max(axis=1)).groupby("class_name").L.median()
    for idx in df.index[df.scale_src == "matched"]:
        c = df.at[idx, "class_name"]
        if c in long_med and df.at[idx, "cutout"]:
            k = long_med[c] / max(df.at[idx, "w_rel"], df.at[idx, "h_rel"])
            df.at[idx, "w_rel"] = round(df.at[idx, "w_rel"] * k, 4)
            df.at[idx, "h_rel"] = round(df.at[idx, "h_rel"] * k, 4)
        else:
            df.at[idx, "flag"] = "크기 기준 없음"

    ex_p = synth / "cutout_exclude.csv"
    df["use"] = ~df.file.isin(pd.read_csv(ex_p).file) if ex_p.exists() else True
    name = "cutouts_sample.csv" if a.limit else "cutouts.csv"
    df.to_csv(synth / name, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print("saved", synth / name, len(df), "flag:", df.flag.value_counts().to_dict())
    draw_sheets(df, synth, Path(a.sheets), "cutout_sample" if a.limit else "cutout_sheet")


def draw_sheets(df, synth: Path, out: Path, prefix: str, per_sheet: int = 16):
    """한 줄 = 한 클래스. 체크무늬 위에 cutout을 올려 경계를 확인. 주황 테두리 = 확인 필요."""
    out.mkdir(parents=True, exist_ok=True)
    font, small = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 14)
    tw = th = 150
    lab = 210
    classes = sorted(df.class_name.unique())
    maxn = df.groupby("class_name").size().max()
    tile = Image.new("RGB", (tw - 6, th - 6), (255, 255, 255))
    td = ImageDraw.Draw(tile)
    for yy in range(0, th, 12):
        for xx in range(0, tw, 12):
            if (xx // 12 + yy // 12) % 2:
                td.rectangle([xx, yy, xx + 11, yy + 11], fill=(214, 218, 222))
    for si in range(0, len(classes), per_sheet):
        cs = classes[si:si + per_sheet]
        sheet = Image.new("RGB", (lab + maxn * tw, len(cs) * th), "white")
        dr = ImageDraw.Draw(sheet)
        for ri, c in enumerate(cs):
            g = df[df.class_name == c].sort_values("file")
            dr.text((8, ri * th + 8), c, fill="black", font=font)
            dr.text((8, ri * th + 40), f"{(g.cutout != '').sum()}개", fill=(15, 90, 70), font=font)
            for ci, r in enumerate(g.itertuples()):
                x, y = lab + ci * tw, ri * th
                dr.rectangle([x, y, x + tw - 1, y + th - 1],
                             fill=(255, 179, 0) if r.flag else ((99, 102, 241) if r.scale_src == "matched" else (230, 232, 235)))
                t = tile.copy()
                if r.cutout:
                    cimg = Image.open(synth / r.cutout)
                    cimg.thumbnail((tw - 14, th - 14))
                    t.paste(cimg, ((t.width - cimg.width) // 2, (t.height - cimg.height) // 2), cimg)
                sheet.paste(t, (x + 3, y + 3))
                dr.text((x + 6, y + 5), Path(r.file).stem[-3:], fill="black", font=small)
        p = out / f"{prefix}_{si // per_sheet + 1}.jpg"
        sheet.save(p, quality=85)
        print("sheet", p)


if __name__ == "__main__":
    main()
