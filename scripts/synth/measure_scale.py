"""
기준 쟁반 사진마다 '낱개 사진 대비 확대 배율(k)'을 잰다 → 붙일 빵 크기를 그 쟁반에 맞추는 데 쓴다.

손으로 들고 찍어서 쟁반 사진마다 카메라 높이가 다르다. 쟁반 테두리를 직접 찾는 대신,
쟁반에 원래 놓여 있던 실제 빵을 자로 쓴다:
  k = (기준 쟁반 속 빵의 크기) / (같은 클래스 낱개 cutout 크기의 중앙값)
  크기 = sqrt(마스크 면적) / 이미지 짧은 변  → 회전·가로세로 방향과 무관
  (쟁반이 화면 짧은 변을 거의 채운다. 가로로 찍은 사진도 있어서 폭이 아니라 짧은 변으로 나눈다)
  - 기준 쟁반 빵: 라벨 박스로 SAM 2 마스크
  - 낱개 cutout: PNG 알파 면적 (포장·태그·봉지를 함께 자른 클래스는 알파가 더 크므로
    라벨 박스 면적끼리 비교한다)
사진에 빵이 2개 이상이면 중앙값.

측정값은 개체 차이·SAM 마스크(봉지 포함 여부) 때문에 흔들린다 (사진 1장에 빵 1~2개뿐).
그래서 합성에는 k_used = 전체 중앙값 × (k / 전체 중앙값)^0.5 (절반만 반영), 0.8~1.25로 자른 값을 쓴다.
포장 클래스(라벨 박스끼리 비교)는 박스 정의가 달라 믿기 어려워 k 계산에서 빼고, 남는 빵이 없으면 전체 중앙값을 쓴다.

입력: data/synth/base_labels.csv, cutouts.csv, data/processed/images/base/
출력: data/synth/base_scale.csv  file, k, n, ratios, k_used
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from cutout_d1 import DEVICE, SAM_ID, WORK_W, largest  # noqa: E402
from transformers import Sam2Model, Sam2Processor  # noqa: E402

SYNTH, PROC = Path("data/synth"), Path("data/processed")


def main():
    lab = pd.read_csv(SYNTH / "base_labels.csv")
    cut = pd.read_csv(SYNTH / "cutouts.csv")
    cut = cut[cut.use & cut.cutout.notna() & (cut.scale_src == "topview")].copy()
    pkg = set(cut.loc[cut.pkg_mode.fillna("") != "", "class_name"])

    # 낱개 cutout 크기 (이미지 폭 기준)
    def alpha_size(p):
        a = np.asarray(Image.open(SYNTH / p).getchannel("A")) > 127
        return np.sqrt(a.sum()) / WORK_W
    norm = cut.w_s / cut.w_rel            # 이미지 폭 → 짧은 변 기준으로 바꾸는 배율 (세로 사진은 1)
    cut["s_alpha"] = [alpha_size(p) for p in cut.cutout] * norm
    cut["s_box"] = np.sqrt((cut.lx1 - cut.lx0) * cut.w_s * (cut.ly1 - cut.ly0) * cut.h_s)
    ref_alpha = cut.groupby("class_name").s_alpha.median()
    ref_box = cut.groupby("class_name").s_box.median()

    sp = Sam2Processor.from_pretrained(SAM_ID)
    sm = Sam2Model.from_pretrained(SAM_ID).to(DEVICE).eval()
    rows = []
    for f, g in lab.groupby("file"):
        im = Image.open(PROC / "images/base" / f).convert("RGB")
        s = WORK_W / im.width
        im = im.resize((WORK_W, round(im.height * s)))
        short = min(im.size)
        ratios = []
        for r in g.itertuples():
            box = [r.x0 * s, r.y0 * s, r.x1 * s, r.y1 * s]
            if r.cls in pkg:
                continue
            inp = sp(images=im, input_boxes=[[box]], return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out = sm(**inp, multimask_output=False)
            m = largest(sp.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0, 0].numpy() > 0)
            ratios.append(np.sqrt(m.sum()) / short / ref_alpha[r.cls])
        rows.append(dict(file=f, k=round(float(np.median(ratios)), 3) if ratios else np.nan, n=len(ratios),
                         ratios=json.dumps([round(float(x), 3) for x in ratios])))
    df = pd.DataFrame(rows)
    med = df.k.median()
    df["k_used"] = (med * np.sqrt(df.k.fillna(med) / med)).clip(0.8, 1.25).round(3)
    df.to_csv(SYNTH / "base_scale.csv", index=False, encoding="utf-8-sig")
    print(df.k.describe().round(3))
    print("global median", round(med, 3), "| k_used", df.k_used.min(), "~", df.k_used.max(), "| no ratio:", df.k.isna().sum())


if __name__ == "__main__":
    main()
