"""
합성 쟁반 생성 (copy-paste). 기준 쟁반(실제 빵 1~2개) + 낱개 cutout을 붙여 빵 1~10개짜리 쟁반을 만든다.

규칙 (CLAUDE.md 7장, docs/training_dataset_plan.md 2장)
- 기준 쟁반: 72장 중 무작위. 90° 단위 회전 + 반전(확률 FLIP_P)으로 원래 빵 위치·방향도 바꾼다
- 쟁반당 빵 개수 1~10 (원래 빵 포함). 클래스는 균등 할당(least-count first)으로 뽑는다:
  지금까지 가장 적게 나온 클래스부터. 자리가 없어 못 붙이면 다음 후보로 → 클래스별 등장 횟수가 거의 같다
- 기준 쟁반도 섞은 목록을 한 바퀴씩 돌아 골고루 쓴다
- 같은 cutout은 한 장에 두 번 쓰지 않는다
- 크기: cutout 크기(짧은 변 기준) × 그 쟁반 배율 k_used × U(1±SCALE_JIT)
- 회전: 0~360° 자유. 포장 상자(box) 클래스도 동일
- 겹침: 새 빵과 기존 빵의 겹침 ≤ MAX_OVERLAP (작은 쪽 면적 기준). 쟁반 가장자리 MARGIN 안쪽에만
- 가려진 빵은 보이는 부분만 박스로 (나중에 붙인 빵이 가린 부분을 빼고 bbox). 보이는 면적 < 50%면 그 빵은 지운다
- 그림자: 알파를 흐려서 한쪽으로 살짝 밀어 어둡게 (방향은 쟁반마다 하나)
- 색: cutout마다 밝기 ±BRIGHT_JIT만 (hue는 절대 바꾸지 않는다)
- 라벨 박스 = 빵 본체 (cutout의 label 박스 ∩ 알파, 회전 후 bbox). 포장·태그·봉지는 붙이지만 박스에서 뺀다

출력 (--out, 기본 data/synth/trays)
  images/synth_00001.jpg           긴 변 OUT_LONG px
  labels/synth_00001.txt           YOLO 1클래스 (0 cx cy w h, 0~1)
  annotations.csv                  file, obj, x0, y0, x1, y1, cls, src(real|paste), cutout, base
  sheet.jpg (--preview일 때)       박스·이름을 그린 확인용 시트

사용:
    python scripts/synth/make_synth.py --n 24 --preview --seed 0
    python scripts/synth/make_synth.py --n 3000 --seed 1
"""
from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SYNTH, PROC = Path("data/synth"), Path("data/processed")
FONT = str(Path.home() / "Library/Fonts/Pretendard-SemiBold.ttf")

OUT_LONG = 1280
FLIP_P = 0.35          # 반전하면 봉지 글자가 거울 글자가 되므로 50%보다 낮게
SCALE_JIT = 0.12
MAX_OVERLAP = 0.30
MARGIN = (0.04, 0.07)  # (짧은 변 방향, 긴 변 방향) 가장자리 비율. 쟁반 테두리·손잡이 쪽에 붙이지 않는다
MIN_VISIBLE = 0.5
MAX_FAIL = 8           # 한 쟁반에서 자리가 없어 실패한 클래스가 이만큼 쌓이면 그 쟁반은 마무리
BRIGHT_JIT = 0.06
SHADOW_ALPHA = (0.22, 0.38)


def d4(im: Image.Image, rot: int, flip: bool) -> Image.Image:
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return im.rotate(90 * rot, expand=True) if rot else im


def d4_box(b, W, H, rot, flip):
    """원본(W,H) 좌표 박스를 d4 변환 후 좌표로."""
    x0, y0, x1, y1 = b
    if flip:
        x0, x1 = W - x1, W - x0
    for _ in range(rot):          # PIL rotate(90)는 반시계: (x,y) -> (y, W-x)
        x0, y0, x1, y1 = y0, W - x1, y1, W - x0
        W, H = H, W
    return [x0, y0, x1, y1]


def rect_mask(size, box):
    m = np.zeros((size[1], size[0]), bool)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


class Sampler:
    """균등 할당(least-count first): 지금까지 등장 횟수(실제 빵 + 붙인 빵)가 가장 적은 클래스를 뽑는다.
    동점이면 무작위. 크기 때문에 못 붙인 클래스는 그 쟁반에서만 제외하고 다음 후보로 넘어가므로,
    전체 등장 횟수가 클래스마다 거의 같아진다 (차이 1~2회)."""
    def __init__(self, classes, rng):
        self.cnt = Counter({c: 0 for c in classes})
        self.rng = rng

    def pick(self, exclude=()):
        cands = [c for c in self.cnt if c not in exclude]
        if not cands:
            return None
        m = min(self.cnt[c] for c in cands)
        return self.rng.choice([c for c in cands if self.cnt[c] == m])

    def add(self, c):
        self.cnt[c] += 1


def make_one(i, base_row, labels, cuts, by_cls, sampler, rng, out):
    f = base_row.file
    src = Image.open(PROC / "images/base" / f).convert("RGB")
    W0, H0 = src.size
    rot, flip = rng.randrange(4), rng.random() < FLIP_P
    img = d4(src, rot, flip)
    s = OUT_LONG / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS).convert("RGBA")
    W, H = img.size
    short = min(W, H)

    objs = []  # dict(mask, cls, src, cutout)
    for r in labels[labels.file == f].itertuples():
        b = [v * s for v in d4_box([r.x0, r.y0, r.x1, r.y1], W0, H0, rot, flip)]
        objs.append(dict(mask=rect_mask((W, H), b), cls=r.cls, src="real", cutout=""))
        sampler.add(r.cls)

    n_total = rng.randint(max(1, len(objs)), 10)
    mx = MARGIN[0] if W <= H else MARGIN[1]
    my = MARGIN[1] if W <= H else MARGIN[0]
    region = (mx * W, my * H, (1 - mx) * W, (1 - my) * H)
    sh_ang = rng.uniform(0, 2 * math.pi)
    used = set()

    failed = set()
    while len(objs) < n_total and len(failed) < MAX_FAIL:
        cls = sampler.pick(exclude=failed)
        if cls is None:
            break
        pool = [r for r in by_cls[cls] if r.cutout not in used]
        if not pool:
            failed.add(cls)
            continue
        c = rng.choice(pool)
        cut = Image.open(SYNTH / c.cutout).convert("RGBA")
        sc = base_row.k_used * rng.uniform(1 - SCALE_JIT, 1 + SCALE_JIT)
        w, h = max(8, round(c.w_s * short * sc)), max(8, round(c.h_s * short * sc))
        cut = cut.resize((w, h), Image.LANCZOS)
        # 라벨용 마스크 = 알파 ∩ 본체 박스
        a = np.asarray(cut.getchannel("A")) > 127
        lm = np.zeros_like(a)
        lm[int(c.ly0 * h):int(math.ceil(c.ly1 * h)), int(c.lx0 * w):int(math.ceil(c.lx1 * w))] = True
        lab = Image.fromarray(((a & lm) * 255).astype(np.uint8))
        ang = rng.uniform(0, 360)
        cut = cut.rotate(ang, expand=True, resample=Image.BICUBIC)
        lab = lab.rotate(ang, expand=True, resample=Image.NEAREST)
        if rng.random() < 0.5:
            cut = Image.merge("RGBA", (*ImageEnhance.Brightness(cut.convert("RGB")).enhance(
                1 + rng.uniform(-BRIGHT_JIT, BRIGHT_JIT)).split(), cut.getchannel("A")))
        cw, ch = cut.size
        if cw >= region[2] - region[0] or ch >= region[3] - region[1]:
            failed.add(cls)
            continue

        placed = False
        for _try in range(120):
            x = rng.randint(int(region[0]), int(region[2] - cw))
            y = rng.randint(int(region[1]), int(region[3] - ch))
            m = np.zeros((H, W), bool)
            m[y:y + ch, x:x + cw] = np.asarray(cut.getchannel("A")) > 127
            ok = True
            for o in objs:
                inter = (m & o["mask"]).sum()
                if inter and inter / min(m.sum(), o["mask"].sum()) > MAX_OVERLAP:
                    ok = False
                    break
            if ok:
                placed = True
                break
        if not placed:
            failed.add(cls)
            continue

        # 그림자 (붙인 빵 아래, 기존 빵 위에도 드리워짐)
        d = max(3, int(0.012 * short))
        sa = cut.getchannel("A").filter(ImageFilter.GaussianBlur(max(2, d)))
        sa = sa.point(lambda v, k=rng.uniform(*SHADOW_ALPHA): int(v * k))
        sh = Image.new("RGBA", cut.size, (20, 20, 25, 0))
        sh.putalpha(sa)
        img.alpha_composite(sh, (int(x + d * math.cos(sh_ang)), int(y + d * math.sin(sh_ang))))
        img.alpha_composite(cut, (x, y))

        full = np.zeros((H, W), bool)
        full[y:y + ch, x:x + cw] = np.asarray(cut.getchannel("A")) > 127
        lm_full = np.zeros((H, W), bool)
        lm_full[y:y + ch, x:x + cw] = np.asarray(lab) > 127
        for o in objs:                       # 새 빵이 가린 부분은 기존 빵에서 뺀다
            o["mask"] = o["mask"] & ~full
        objs.append(dict(mask=lm_full, cls=cls, src="paste", cutout=c.cutout, area0=lm_full.sum()))
        used.add(c.cutout)
        sampler.add(cls)

    name = f"synth_{i:05d}"
    img.convert("RGB").save(out / "images" / f"{name}.jpg", quality=92)
    rows, yolo = [], []
    for k, o in enumerate(objs):
        m = o["mask"]
        if not m.any():
            continue
        area0 = o.get("area0", None)
        if area0 and m.sum() / area0 < MIN_VISIBLE:
            continue
        ys, xs = np.where(m)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        rows.append(dict(file=f"{name}.jpg", obj=k, x0=x0, y0=y0, x1=x1, y1=y1, cls=o["cls"], src=o["src"],
                         cutout=o["cutout"], base=f))
        yolo.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    (out / "labels" / f"{name}.txt").write_text("\n".join(yolo) + "\n")
    return rows


def draw_sheet(ann, out: Path, n=24, cols=6):
    font = ImageFont.truetype(FONT, 14)
    T = 320
    files = sorted(ann.file.unique())[:n]
    sheet = Image.new("RGB", (cols * T, ((len(files) + cols - 1) // cols) * T), "white")
    dr = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        im = Image.open(out / "images" / f).convert("RGB")
        k = (T - 6) / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)))
        d = ImageDraw.Draw(im)
        for r in ann[ann.file == f].itertuples():
            col = (240, 68, 82) if r.src == "paste" else (15, 90, 70)
            d.rectangle([r.x0 * k, r.y0 * k, r.x1 * k, r.y1 * k], outline=col, width=2)
            d.text((r.x0 * k + 2, r.y0 * k + 1), r.cls[:6], fill=col, font=font)
        sheet.paste(im, ((i % cols) * T + 3, (i // cols) * T + 3))
    sheet.save(out / "sheet.jpg", quality=85)
    print("sheet", out / "sheet.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(SYNTH / "trays"))
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(SYNTH / "base_labels.csv")
    bases = pd.read_csv(SYNTH / "base_scale.csv")
    cuts = pd.read_csv(SYNTH / "cutouts.csv")
    cuts = cuts[cuts.use & cuts.cutout.notna()]
    by_cls = {c: list(g.itertuples()) for c, g in cuts.groupby("class_name")}
    sampler = Sampler(sorted(by_cls), rng)

    rows = []
    deck = []                       # 기준 쟁반도 골고루: 섞은 목록을 한 바퀴씩 돈다
    for i in range(1, a.n + 1):
        if not deck:
            deck = list(range(len(bases)))
            rng.shuffle(deck)
        rows += make_one(i, bases.iloc[deck.pop()], labels, cuts, by_cls, sampler, rng, out)
        if i % 200 == 0:
            print(i, flush=True)
    ann = pd.DataFrame(rows)
    ann.to_csv(out / "annotations.csv", index=False, encoding="utf-8-sig")
    per = ann.groupby("file").size()
    cc = ann.cls.value_counts()
    print(f"images {a.n}, objects {len(ann)} (real {(ann.src == 'real').sum()}, paste {(ann.src == 'paste').sum()})")
    print(f"per image {per.min()}~{per.max()} (mean {per.mean():.1f}), per class {cc.min()}~{cc.max()}")
    if a.preview:
        draw_sheet(ann, out)


if __name__ == "__main__":
    main()
