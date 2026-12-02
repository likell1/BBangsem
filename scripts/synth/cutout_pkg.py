"""
포장·태그가 항상 함께 오는 상품은 '포장까지' 잘라낸다.
라벨 박스는 그대로 빵 본체 기준 (규칙 유지), 붙여넣는 모양만 포장 전체로 바꾼다.

MODES (클래스 → 방식)
  box : 종이 받침·상자·슬리브. "brown paper box. paper sleeve."
        → 빵 박스를 감싸고 면적이 빵 박스의 1.1~4배인 것 중 가장 작은 것 (쟁반 깔개를 잡는 것을 막음)
  bag : 봉지 전체(묶음 끈 포함). "plastic bag."
        → 빵 박스를 감싸고 이미지의 70% 미만인 것 중 점수가 가장 높은 것
        → 투명 봉지는 조각으로 잡혀서 볼록 껍질(convex hull)로 채운다
  tag : 빵 위 태그(스티커). "tag." → 빵 박스(10% 확장)와 겹치고 빵 박스보다 작은 태그 전부

1) Grounding DINO로 포장 후보 박스를 찾는다
2) SAM 2: 빵 박스 → 본체 마스크(라벨용), 포장 박스 → 포장 마스크
3) 붙여넣기 마스크 = 본체 ∪ 포장 (가장 큰 덩어리, closing, 구멍 메우기)
포장을 못 찾으면 기존 cutout을 그대로 두고 flag를 남긴다.

입력: data/synth/cutouts.csv (cutout_d1.py), d1_detect.csv
출력: 해당 클래스 cutout PNG 덮어쓰기, cutouts.csv 해당 행 갱신(pkg 열), results/synth/cutout_pkg.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

sys.path.insert(0, str(Path(__file__).parent))
from cutout_d1 import CLOSE_R, DEVICE, ERODE_PX, FEATHER, FONT, SAM_ID, WORK_W, clean_mask, disk, largest  # noqa: E402

import cv2  # noqa: E402
from scipy import ndimage  # noqa: E402

MODES = {"치즈방앗간": "box", "슈크림슈": "box", "마담얼그레이크림번": "box", "새우오믈렛토스트": "box",
         "32겹브레드": "tag", "밤이듬뿍밤모스": "bag", "후르츠호밀사워도우": "bag"}
TEXT = {"box": "brown paper box. paper sleeve.", "bag": "plastic bag.", "tag": "tag."}
DET_ID = "IDEA-Research/grounding-dino-tiny"
SYNTH, PROC = Path("data/synth"), Path("data/processed")


def sam_mask(sp, sm, im, box):
    inp = sp(images=im, input_boxes=[[box]], return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = sm(**inp, multimask_output=False)
    return sp.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0, 0].numpy() > 0


def pick_boxes(mode, res_boxes, res_scores, bbox, img_wh):
    """포장 후보 중 붙여넣기에 쓸 박스 목록."""
    W, H = img_wh
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    barea, tol = bw * bh, 0.03 * W
    cands = []
    for b, sc in zip(res_boxes, res_scores):
        a = (b[2] - b[0]) * (b[3] - b[1])
        inside = b[0] <= bbox[0] + tol and b[1] <= bbox[1] + tol and b[2] >= bbox[2] - tol and b[3] >= bbox[3] - tol
        if mode == "box" and inside and 1.1 * barea <= a <= 4.0 * barea:
            cands.append((a, b))
        elif mode == "bag" and inside and a < 0.7 * W * H:
            cands.append((-sc, b))
        elif mode == "tag":
            ex = [bbox[0] - 0.1 * bw, bbox[1] - 0.1 * bh, bbox[2] + 0.1 * bw, bbox[3] + 0.1 * bh]
            if b[0] < ex[2] and b[2] > ex[0] and b[1] < ex[3] and b[3] > ex[1] and a < 1.0 * barea:
                cands.append((a, b))
    if not cands:
        return []
    return [b for _, b in cands] if mode == "tag" else [min(cands)[1]]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="*", default=None, help="이 클래스만 다시 처리 (기본: MODES 전체)")
    a = ap.parse_args()
    classes = a.classes or list(MODES)
    df = pd.read_csv(SYNTH / "cutouts.csv")
    det = pd.read_csv(SYNTH / "d1_detect.csv").set_index("file")
    gp = AutoProcessor.from_pretrained(DET_ID)
    gm = AutoModelForZeroShotObjectDetection.from_pretrained(DET_ID).to(DEVICE).eval()
    sp = Sam2Processor.from_pretrained(SAM_ID)
    sm = Sam2Model.from_pretrained(SAM_ID).to(DEVICE).eval()

    for c in ("pkg", "pkg_mode"):
        if c not in df.columns:
            df[c] = ""
    viz = []
    for idx in df.index[df.class_name.isin(classes) & (df.cutout.fillna("") != "")]:
        mode = MODES[df.at[idx, "class_name"]]
        f = df.at[idx, "file"]
        r = det.loc[f]
        im = ImageOps.exif_transpose(Image.open(PROC / f)).convert("RGB")
        s = WORK_W / im.width
        im = im.resize((WORK_W, round(im.height * s)), Image.LANCZOS)
        bbox = [r.ux0 * s, r.uy0 * s, r.ux1 * s, r.uy1 * s]

        small = im.copy()
        small.thumbnail((1024, 1024))
        k = im.width / small.width
        inp = gp(images=small, text=TEXT[mode], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            o = gm(**inp)
        res = gp.post_process_grounded_object_detection(
            o, inp.input_ids, threshold=0.2, text_threshold=0.2, target_sizes=[small.size[::-1]])[0]
        pboxes = pick_boxes(mode, [(b * k).tolist() for b in res["boxes"].cpu().numpy()],
                            res["scores"].cpu().numpy().tolist(), bbox, im.size)

        body, paste = clean_mask(sam_mask(sp, sm, im, bbox))
        if pboxes:
            pm = body.copy()
            for pb in pboxes:
                pm |= sam_mask(sp, sm, im, pb)
            pm = largest(pm)
            if mode == "bag":
                # 투명 봉지는 SAM이 조각조각 잡는다 → 볼록 껍질로 봉지 윤곽을 채운다 (안쪽은 쟁반이 비쳐 보이므로 자연스럽다)
                cnts, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hull = cv2.convexHull(np.concatenate(cnts))
                pm = np.zeros_like(pm, dtype=np.uint8)
                cv2.fillPoly(pm, [hull], 1)
                pm = pm.astype(bool)
            paste = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_CLOSE, disk(CLOSE_R)).astype(bool)
            paste = ndimage.binary_fill_holes(paste)
            if ERODE_PX:
                paste = cv2.erode(paste.astype(np.uint8), disk(ERODE_PX)).astype(bool)
            df.at[idx, "pkg"] = {"box": "포장 포함", "bag": "봉지 포함", "tag": "태그 포함"}[mode]
        else:
            df.at[idx, "pkg"] = "포장 못 찾음"
        df.at[idx, "pkg_mode"] = mode

        ys, xs = np.where(body)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        ys, xs = np.where(paste)
        px0, py0, px1, py1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        alpha = Image.fromarray(paste.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(FEATHER))
        rgba = im.convert("RGBA")
        rgba.putalpha(alpha)
        pad = 4
        cx0, cy0 = max(0, px0 - pad), max(0, py0 - pad)
        cut = rgba.crop((cx0, cy0, min(im.width, px1 + pad), min(im.height, py1 + pad)))
        cut.save(SYNTH / df.at[idx, "cutout"])
        df.loc[idx, ["w_rel", "h_rel"]] = [round(cut.width / WORK_W, 4), round(cut.height / WORK_W, 4)]
        df.loc[idx, ["lx0", "ly0", "lx1", "ly1"]] = [round((x0 - cx0) / cut.width, 4), round((y0 - cy0) / cut.height, 4),
                                                   round((x1 - cx0) / cut.width, 4), round((y1 - cy0) / cut.height, 4)]
        viz.append((df.loc[idx].copy(), cut))
        print(f, df.at[idx, "pkg"], flush=True)

    df.to_csv(SYNTH / "cutouts.csv", index=False, encoding="utf-8-sig")

    # 확인용: 초록 배경 위 cutout + 빨간 라벨 박스
    T, W = 260, 8
    font = ImageFont.truetype(FONT, 16)
    sheet = Image.new("RGB", (W * T, ((len(viz) + W - 1) // W) * (T + 26)), (120, 160, 140))
    dr = ImageDraw.Draw(sheet)
    for i, (r, c) in enumerate(viz):
        c = c.copy()
        c.thumbnail((T - 10, T - 10))
        ox, oy = (i % W) * T + 5, (i // W) * (T + 26) + 24
        sheet.paste(c, (ox, oy), c)
        dr.rectangle([ox + r.lx0 * c.width, oy + r.ly0 * c.height, ox + r.lx1 * c.width, oy + r.ly1 * c.height],
                     outline=(255, 40, 40), width=2)
        dr.text((ox, oy - 22), f"{r.class_name} {Path(r.file).stem[-3:]} {'' if r.pkg != '포장 못 찾음' else '(못 찾음)'}",
                fill="white", font=font)
    name = "results/synth/cutout_pkg" + ("_" + "_".join(a.classes) if a.classes else "") + ".jpg"
    sheet.save(name, quality=85)
    print("sheet", name)


if __name__ == "__main__":
    main()
