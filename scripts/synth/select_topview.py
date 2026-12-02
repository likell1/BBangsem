"""
낱개 사진 중 '쟁반 전체가 보이는 탑뷰' 사진을 고른다 → 합성에 붙일 빵(cutout)의 재료.

기준: 같은 빵이면 탑뷰가 가장 멀리서 찍힌 사진이라 화면에서 빵이 차지하는 비율(bf)이 가장 작다.
      클래스별로 bf 최솟값(두 번째로 작은 값)의 RATIO배 이하인 사진을 탑뷰로 본다.
      근접·45°·옆면 사진은 빵이 화면을 크게 차지해서 빠진다.
빵 크기는 score≥0.3 박스의 합집합(union)으로 잰다 → 여러 조각이 든 봉지도 봉지 단위.
경고(flag): 빵 박스를 못 찾음 / 합친 박스가 가장 큰 박스보다 훨씬 큼(여러 조각) / 탑뷰가 3장 미만인 클래스.
수동 수정: data/synth/d1_topview_override.csv (file,is_top) 가 있으면 자동 판정보다 우선한다.

입력: data/synth/d1_detect.csv (detect_d1.py)
출력: data/synth/d1_topview.csv, results/synth/topview_sheet_{1..N}.jpg (확인용)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

RATIO = 1.6
FONT = str(Path.home() / "Library/Fonts/Pretendard-SemiBold.ttf")
GREEN, GRAY, AMBER = (15, 90, 70), (200, 200, 200), (255, 179, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--synth", default="data/synth")
    ap.add_argument("--sheets", default="results/synth")
    ap.add_argument("--per-sheet", type=int, default=16)
    a = ap.parse_args()

    d = pd.read_csv(Path(a.synth) / "d1_detect.csv")
    # 조각이 여러 개인 봉지도 봉지 전체 크기로 보도록 합친 박스(union)를 쓴다
    for k in ("x0", "y0", "x1", "y1"):
        d["b" + k] = d["u" + k]
    d["bf"] = (d.bx1 - d.bx0) * (d.by1 - d.by0) / (d.W * d.H)
    d["has_bread"] = d.bread_score > 0
    ref = d[d.has_bread].groupby("class_name").bf.apply(lambda s: np.sort(s.values)[min(1, len(s) - 1)])
    d["bf_ref"] = d.class_name.map(ref)
    d["is_top"] = d.has_bread & (d.bf <= RATIO * d.bf_ref)
    d["flag"] = ""
    d.loc[~d.has_bread, "flag"] = "빵 못 찾음"
    best = d.all_boxes.map(lambda j: max(((b[3] - b[1]) * (b[4] - b[2]), b[0]) for b in json.loads(j))[0] if j != "[]" else 0)
    d.loc[d.has_bread & d.is_top & ((d.bx1 - d.bx0) * (d.by1 - d.by0) > 1.8 * best), "flag"] = "여러 조각"
    # 빵이 잡힌 박스 크기를 이미지 폭 기준으로 저장 (쟁반이 화면 폭을 거의 채움 → 크기 보정에 사용)
    d["bread_w_rel"] = ((d.bx1 - d.bx0) / d.W).round(4)
    d["bread_h_rel"] = ((d.by1 - d.by0) / d.W).round(4)

    ov = Path(a.synth) / "d1_topview_override.csv"
    if ov.exists():
        o = pd.read_csv(ov, encoding="utf-8-sig").set_index("file").is_top.astype(bool)
        m = d.file.isin(o.index)
        d.loc[m, "is_top"] = d.loc[m, "file"].map(o)
        d.loc[m, "flag"] = "수동"
        print("override:", m.sum())

    n_top = d.groupby("class_name").is_top.sum()
    few = n_top[n_top < 3]
    d.to_csv(Path(a.synth) / "d1_topview.csv", index=False, encoding="utf-8-sig",
             columns=["file", "class_name", "is_top", "flag", "bf", "bf_ref", "bread_w_rel", "bread_h_rel",
                      "bx0", "by0", "bx1", "by1", "W", "H"])
    print(f"탑뷰 {int(d.is_top.sum())} / {len(d)}장, 클래스당 {n_top.min()}~{n_top.max()}장 (중앙값 {n_top.median():.0f})")
    print("3장 미만:", dict(few))
    print("flag:", d.flag.value_counts().to_dict())

    # 확인용 시트: 한 줄 = 한 클래스. 초록 테두리 = 탑뷰, 회색 = 제외, 주황 = 확인 필요
    out = Path(a.sheets)
    out.mkdir(parents=True, exist_ok=True)
    font, small = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 15)
    tw, th, lab = 132, 176, 210
    classes = sorted(d.class_name.unique())
    maxn = d.groupby("class_name").size().max()
    for si in range(0, len(classes), a.per_sheet):
        cs = classes[si:si + a.per_sheet]
        sheet = Image.new("RGB", (lab + maxn * tw, len(cs) * th), "white")
        dr = ImageDraw.Draw(sheet)
        for ri, c in enumerate(cs):
            g = d[d.class_name == c].sort_values("file")
            dr.text((8, ri * th + 8), c, fill="black", font=font)
            dr.text((8, ri * th + 40), f"탑뷰 {int(g.is_top.sum())}장", fill=GREEN, font=font)
            for ci, r in enumerate(g.itertuples()):
                im = Image.open(Path(a.processed) / r.file)
                im.thumbnail((tw - 8, th - 8))
                x, y = lab + ci * tw, ri * th
                col = AMBER if r.flag else (GREEN if r.is_top else GRAY)
                dr.rectangle([x, y, x + tw - 1, y + th - 1], fill=col)
                sheet.paste(im, (x + 4, y + 4))
                if r.has_bread:
                    s = (tw - 8) / r.W if im.width == tw - 8 else im.width / r.W
                    dr.rectangle([x + 4 + r.bx0 * s, y + 4 + r.by0 * s, x + 4 + r.bx1 * s, y + 4 + r.by1 * s],
                                 outline=(240, 68, 82), width=2)
                dr.rectangle([x + 4, y + 4, x + 34, y + 22], fill="black")
                dr.text((x + 6, y + 5), Path(r.file).stem[-3:], fill="white", font=small)
        p = out / f"topview_sheet_{si // a.per_sheet + 1}.jpg"
        sheet.save(p, quality=82)
        print("sheet", p)


if __name__ == "__main__":
    main()
