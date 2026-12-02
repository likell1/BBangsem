"""
계산대 데모 서버 (FastAPI). 쟁반 사진 1장 → 빵 목록·개수·총액 + 애매한 빵은 '직원 확인'(top-3 후보).

  ① YOLO11s 1클래스(E5-b, conf 0.5, 포함 박스 제거) → ② crop → ③ DINOv2-S 448px
  → ④ kNN(낱개 + 기준 쟁반 DB) → 판매 단위 병합 → ⑤ 1·2등 점수 차 < 0.045 이면 직원 확인
  설정은 scripts/pipeline/common.py, eval_pipeline.py와 같다 (results/pipeline/REPORT.md).

가격표: data/menu/prices.csv (sale_class, price). 화면에서 입력하면 이 파일에 저장된다.
결제 기록: results/demo/checkout_log.jsonl (자동 예측 + 직원 수정 결과, 나중에 오류 분석·재학습 후보로)

실행:
    .venv/bin/python scripts/demo/server.py          # http://localhost:8000
⚠️ 샘플 버튼에는 검증(val) 사진만 쓴다. test 사진은 최종 평가 전까지 열어 보지 않는다.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
from common import Detector, Embedder, classes, crop, knn_scores, merge_scores  # noqa: E402

try:
    import pillow_heif
    pillow_heif.register_heif_opener()      # 아이폰 HEIC 바로 업로드
except ImportError:
    pass

MARGIN = 0.045
PRICES = ROOT / "data/menu/prices.csv"
SAMPLES = ROOT / "data/processed/images/val"
LOG = ROOT / "results/demo/checkout_log.jsonl"
STATIC = Path(__file__).parent / "static"
PREVIEW_LONG = 1280

app = FastAPI(title="Bakery Scan demo")
_lock = threading.Lock()


class Model:
    def __init__(self):
        t = time.perf_counter()
        self.C = classes()
        zs = [np.load(f"data/emb/{n}.npz") for n in ("d1", "base")]
        self.db = np.concatenate([z["feat"] for z in zs])
        self.dy = np.concatenate([z["y"] for z in zs])
        self.det, self.emb = Detector(), Embedder()
        _, self.S = merge_scores(np.zeros((0, len(self.C)), np.float32), self.C)
        w = Image.new("RGB", (640, 480), "white")             # 워밍업
        self.emb([w]); self.det(w)
        print(f"[demo] 모델 준비 {time.perf_counter() - t:.1f}s · DB {len(self.db)}장 · 판매 클래스 {len(self.S)}종")

    def __call__(self, im: Image.Image):
        t0 = time.perf_counter()
        dets = self.det(im)
        boxes = [b for _, b in dets]
        if not boxes:
            return [], time.perf_counter() - t0
        sc = knn_scores(self.emb([crop(im, b) for b in boxes]), self.db, self.dy, len(self.C))
        sc, S = merge_scores(sc, self.C)
        dt = time.perf_counter() - t0
        out = []
        for (conf, b), s in zip(dets, sc):
            o = np.argsort(-s)[:3]
            margin = float(s[o[0]] - s[o[1]])
            out.append(dict(
                box=[b[0] / im.width, b[1] / im.height, b[2] / im.width, b[3] / im.height],
                det_conf=round(conf, 3), pred=S[o[0]], margin=round(margin, 4), unsure=margin < MARGIN,
                top3=[dict(name=S[k], score=round(float(s[k]), 3)) for k in o]))
        out.sort(key=lambda d: (d["box"][1] + d["box"][3], d["box"][0]))   # 위→아래 순서
        return out, dt


MODEL: Model | None = None


def prices() -> dict[str, int]:
    if not PRICES.exists():
        return {}
    d = pd.read_csv(PRICES, encoding="utf-8-sig")
    d = d[pd.to_numeric(d.price, errors="coerce").notna()]
    return {r.sale_class: int(float(r.price)) for r in d.itertuples()}


def preview_b64(im: Image.Image) -> str:
    p = im.copy()
    p.thumbnail((PREVIEW_LONG, PREVIEW_LONG))
    buf = io.BytesIO()
    p.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.on_event("startup")
def _load():
    global MODEL
    MODEL = Model()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/meta")
def meta():
    return dict(classes=MODEL.S, prices=prices(), margin=MARGIN,
                samples=sorted(p.name for p in SAMPLES.glob("*.jpg")))


@app.get("/samples/{name}")
def sample(name: str):
    p = SAMPLES / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/scan")
async def scan(req: Request):
    """요청 본문 = 이미지 파일 바이트 그대로 (JPG/PNG/HEIC). ?sample=IMG_xxxx.jpg 이면 검증 사진."""
    name = req.query_params.get("sample")
    if name:
        p = SAMPLES / Path(name).name
        if not p.exists():
            raise HTTPException(404)
        raw, src = p.read_bytes(), name
    else:
        raw, src = await req.body(), req.headers.get("x-filename", "upload")
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"이미지를 열 수 없음: {e}")
    with _lock:
        items, dt = MODEL(im)
    return JSONResponse(dict(source=src, image=preview_b64(im), items=items, latency=round(dt, 3),
                             prices=prices()))


@app.post("/api/price")
async def set_price(req: Request):
    d = await req.json()
    name, price = d["sale_class"], int(d["price"])
    if name not in MODEL.S or price < 0:
        raise HTTPException(400)
    t = pd.read_csv(PRICES, encoding="utf-8-sig", dtype=str) if PRICES.exists() else pd.DataFrame(dict(sale_class=MODEL.S, price=""))
    if name not in set(t.sale_class):
        t = pd.concat([t, pd.DataFrame([dict(sale_class=name, price="")])])
    t.loc[t.sale_class == name, "price"] = str(price)
    t.to_csv(PRICES, index=False, encoding="utf-8-sig")
    return prices()


@app.post("/api/checkout")
async def checkout(req: Request):
    """결제 완료 시 자동 예측과 직원이 고친 최종 목록을 기록한다."""
    d = await req.json()
    d["time"] = datetime.now().isoformat(timespec="seconds")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return dict(ok=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
