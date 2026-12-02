"""
인식 파이프라인 공용 부품: ① 탐지(YOLO 1클래스) → ② crop → ③ DINOv2 임베딩 → ④ 분류(kNN / linear probe).

탐지 설정은 results/yolo_e5/REPORT.md에서 정한 값:
  E5-b 가중치, conf 0.5, '포함 박스 제거'(큰 박스 안에 70% 이상 들어간 작은 박스 삭제)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
DET_WEIGHTS = "models/yolo_e5b_best.pt"
DET_CONF = 0.5
DET_IMGSZ = 1024
CONTAIN_TH = 0.7
EMB_ID = "facebook/dinov2-small"
EMB_RES = 448     # 2026-11-11 val 비교: 224(기본, 가장자리 잘림) top-1 0.964 → 448(잘림 없음) 0.986
CROP_MARGIN = 0.05


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = inter(a, b)
    return i / (area(a) + area(b) - i + 1e-9)


def contain_filter(dets, th=CONTAIN_TH):
    """dets: [(conf, [x0,y0,x1,y1])]. 확신도 높은 순으로 보며, 이미 남긴 더 큰 박스 안에 th 이상 들어가면 버린다."""
    keep = []
    for c, b in sorted(dets, key=lambda d: -d[0]):
        if any(inter(b, k) / (area(b) + 1e-9) > th and area(k) > area(b) for _, k in keep):
            continue
        keep.append((c, b))
    return keep


def load_rgb(path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def crop(im: Image.Image, b, m=CROP_MARGIN) -> Image.Image:
    w, h = b[2] - b[0], b[3] - b[1]
    return im.crop((max(0, b[0] - m * w), max(0, b[1] - m * h), min(im.width, b[2] + m * w), min(im.height, b[3] + m * h)))


def pad_square(im: Image.Image) -> Image.Image:
    s = max(im.size)
    c = Image.new("RGB", (s, s), (255, 255, 255))
    c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return c


class Detector:
    def __init__(self, weights=DET_WEIGHTS, conf=DET_CONF):
        from ultralytics import YOLO
        self.m, self.conf = YOLO(weights), conf

    def __call__(self, im: Image.Image):
        r = self.m.predict(im, imgsz=DET_IMGSZ, conf=self.conf, verbose=False, device=DEVICE)[0]
        dets = [(float(c), b.tolist()) for c, b in zip(r.boxes.conf.cpu(), r.boxes.xyxy.cpu())]
        return contain_filter(dets)


class Embedder:
    """정사각 패딩한 crop을 res×res로 (가운데 자르기 없이) 넣고 CLS 토큰(=pooler_output)을 L2 정규화."""
    def __init__(self, model_id=EMB_ID, res=EMB_RES):
        from transformers import AutoImageProcessor, AutoModel
        self.p = AutoImageProcessor.from_pretrained(model_id)
        self.m = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
        self.kw = dict(size={"shortest_edge": res}, crop_size={"height": res, "width": res})

    @torch.no_grad()
    def __call__(self, crops, bs=32) -> np.ndarray:
        out = []
        for i in range(0, len(crops), bs):
            x = self.p(images=[pad_square(c) for c in crops[i:i + bs]], return_tensors="pt", **self.kw).to(DEVICE)
            out.append(torch.nn.functional.normalize(self.m(**x).pooler_output, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def knn_scores(q, db, db_y, n_cls):
    """클래스 점수 = 그 클래스 DB 벡터와의 최대 코사인 유사도."""
    sim = q @ db.T
    out = np.full((len(q), n_cls), -1.0, np.float32)
    for c in range(n_cls):
        m = db_y == c
        if m.any():
            out[:, c] = sim[:, m].max(1)
    return out


def classes() -> list[str]:
    """임베딩 DB의 클래스 (사진을 찍은 단위, 61종). 판매 단위 병합 전."""
    import pandas as pd
    return sorted(pd.read_csv("data/synth/cutouts.csv").class_name.unique())


def sale_map() -> dict[str, str | None]:
    """사진 클래스 → 판매 클래스. 겉모습이 같고 가격도 같은 상품은 하나로 합친다 (CLAUDE.md 4장).
    표: data/menu/class_merge.csv. 표에 없는 클래스는 그대로.
    sale_class가 비어 있으면 None = 지금 판매하지 않는 상품 → 인식 후보에서 뺀다."""
    import pandas as pd
    p = ROOT / "data/menu/class_merge.csv"
    m = {c: c for c in classes()}
    if p.exists():
        d = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        m.update({c: (s.strip() or None) for c, s in zip(d.class_name, d.sale_class)})
    return m


def merge_scores(sc: np.ndarray, C: list[str]):
    """사진 클래스 점수(kNN) → 판매 클래스 점수. 합쳐진 클래스 점수 = 구성원 점수의 최댓값.
    병합 뒤에 1·2등 점수 차(margin)를 계산해야 같은 상품끼리의 차이로 직원 확인이 뜨지 않는다.
    판매하지 않는 클래스(None)는 후보에서 빠진다."""
    m = sale_map()
    S = sorted(set(m[c] for c in C if m[c] is not None))
    si = {s: i for i, s in enumerate(S)}
    out = np.full((len(sc), len(S)), -1.0, np.float32)
    for j, c in enumerate(C):
        if m[c] is None:
            continue
        k = si[m[c]]
        out[:, k] = np.maximum(out[:, k], sc[:, j])
    return out, S


ROOT = Path(__file__).resolve().parents[2]
