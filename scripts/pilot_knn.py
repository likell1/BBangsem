"""
파일럿 예비 실험: 2단계 구조(탐지 → crop → 임베딩 kNN)가 지금 데이터로 어느 정도 되는지 빠르게 확인한다.

1) Grounding DINO("bread")로 빵 박스를 찾아 crop (학습 없음, zero-shot)
2) DINOv2 ViT-S/14 임베딩 (학습 없음)
3) 코사인 유사도 kNN 분류 — 클래스 점수 = 그 클래스 DB 이미지와의 최대 유사도
   - 실험 A: D1 사진끼리 leave-one-out
   - 실험 B: D1 사진 = DB, 영상 프레임(손 의심 제외) = 질의
4) D2 쟁반: 탐지 → 분류 → 박스·이름을 그린 이미지 저장 (정답 라벨이 없어 눈으로 확인)

⚠️ 클래스당 개체가 1개라 DB와 질의가 같은 빵이다 → 수치는 낙관적인 상한. 헷갈리는 쌍을 찾는 용도.

사용:
    python scripts/pilot_knn.py --processed data/processed --out results/pilot_knn
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import AutoImageProcessor, AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor

DET_ID = "IDEA-Research/grounding-dino-tiny"
EMB_ID = "facebook/dinov2-small"
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_small(path: Path, max_side: int = 1280) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


class Detector:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(DET_ID)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(DET_ID).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, im: Image.Image, thresh: float = 0.3) -> list[tuple[float, list[float]]]:
        inp = self.proc(images=im, text="bread.", return_tensors="pt").to(DEVICE)
        out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[im.size[::-1]])[0]
        return [(float(s), [float(v) for v in b]) for s, b in zip(res["scores"].cpu(), res["boxes"].cpu())]


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (box_area(a) + box_area(b) - inter + 1e-9)


def filter_boxes(dets, im_size, max_frac=0.6, nms=0.5):
    """쟁반 전체를 잡은 큰 박스를 버리고 NMS."""
    W, H = im_size
    dets = sorted((d for d in dets if box_area(d[1]) < max_frac * W * H), key=lambda d: -d[0])
    kept = []
    for d in dets:
        if all(iou(d[1], k[1]) < nms for k in kept):
            kept.append(d)
    return kept


def pad_square(im: Image.Image) -> Image.Image:
    s = max(im.size)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return canvas


def crop(im, box, margin=0.05):
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return im.crop((max(0, x0 - mx), max(0, y0 - my), min(im.width, x1 + mx), min(im.height, y1 + my)))


class Embedder:
    def __init__(self):
        self.proc = AutoImageProcessor.from_pretrained(EMB_ID)
        self.model = AutoModel.from_pretrained(EMB_ID).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, crops: list[Image.Image], bs: int = 64) -> np.ndarray:
        feats = []
        for i in range(0, len(crops), bs):
            batch = [pad_square(c) for c in crops[i:i + bs]]
            inp = self.proc(images=batch, return_tensors="pt").to(DEVICE)
            f = self.model(**inp).pooler_output
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(feats)


def class_scores(q: np.ndarray, db: np.ndarray, db_lab: np.ndarray, classes: list[str]) -> np.ndarray:
    sim = q @ db.T
    out = np.full((len(q), len(classes)), -1.0, dtype=np.float32)
    for ci in range(len(classes)):
        m = db_lab == ci
        if m.any():
            out[:, ci] = sim[:, m].max(axis=1)
    return out


def evaluate(scores, y, classes, name, out_dir: Path):
    order = np.argsort(-scores, axis=1)
    top1 = (order[:, 0] == y).mean()
    top3 = (order[:, :3] == y[:, None]).any(axis=1).mean()
    per_cls = {classes[c]: float((order[y == c, 0] == c).mean()) for c in np.unique(y)}
    f1s = []
    for c in np.unique(y):
        tp = ((order[:, 0] == c) & (y == c)).sum()
        p = tp / max(1, (order[:, 0] == c).sum())
        r = tp / max(1, (y == c).sum())
        f1s.append(0 if p + r == 0 else 2 * p * r / (p + r))
    pairs = Counter((classes[t], classes[p]) for t, p in zip(y, order[:, 0]) if t != p)
    with open(out_dir / f"{name}_confusions.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["정답", "예측", "횟수", "정답클래스_질의수"])
        n_by_cls = Counter(classes[t] for t in y)
        for (t, p), n in pairs.most_common():
            w.writerow([t, p, n, n_by_cls[t]])
    return dict(n=int(len(y)), top1=float(top1), top3=float(top3), macro_f1=float(np.mean(f1s)),
                per_class=per_cls, top_confusions=[[t, p, n] for (t, p), n in pairs.most_common(15)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot_knn"))
    ap.add_argument("--max-frames", type=int, default=10, help="영상당 최대 질의 프레임 수")
    ap.add_argument("--include-hand-suspect", action="store_true",
                    help="손 의심 프레임도 질의에 포함 (피부색 휴리스틱이 빵에 오탐이 많을 때)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    cache.mkdir(exist_ok=True)

    # ---- 데이터 목록
    photo_root = args.processed / "images" / "D1"
    classes = sorted(d.name for d in photo_root.iterdir() if d.is_dir())
    cid = {c: i for i, c in enumerate(classes)}
    photos = [(p, cid[p.parent.name]) for c in classes for p in sorted((photo_root / c).glob("*.jpg"))]

    frames = []
    fidx = args.processed / "frames" / "D1" / "frames_index.csv"
    if fidx.exists():
        by_vid = defaultdict(list)
        with open(fidx, encoding="utf-8-sig") as fp:
            for r in csv.DictReader(fp):
                if args.include_hand_suspect or r["hand_suspect"] == "0":
                    by_vid[r["video"]].append(Path(r["frame"]))
        for v, fs in by_vid.items():
            cls = Path(v).parent.name
            step = max(1, len(fs) // args.max_frames)
            frames += [(f, cid[cls]) for f in fs[::step][:args.max_frames]]
    print(f"classes={len(classes)} photos={len(photos)} frames={len(frames)} device={DEVICE}")

    det, emb = Detector(), Embedder()

    def crops_for(items, tag):
        f = cache / f"{tag}.npz"
        if f.exists():
            z = np.load(f)
            return z["feat"], z["y"], z["det_ok"]
        crops, ys, ok = [], [], []
        for i, (p, y) in enumerate(items):
            im = load_small(p)
            dets = filter_boxes(det(im, 0.25), im.size, max_frac=0.9)
            if dets:
                crops.append(crop(im, dets[0][1]))
                ok.append(1)
            else:
                crops.append(im)
                ok.append(0)
            ys.append(y)
            if (i + 1) % 100 == 0:
                print(f"  {tag}: {i + 1}/{len(items)}")
        feat = emb(crops)
        np.savez(f, feat=feat, y=np.array(ys), det_ok=np.array(ok))
        return feat, np.array(ys), np.array(ok)

    pf, py, pok = crops_for(photos, "photos")
    summary = {"classes": len(classes), "photos": len(photos), "photo_det_rate": float(pok.mean())}

    # 실험 A: 사진끼리 leave-one-out
    sA = class_scores(pf, pf, py, classes)
    sim = pf @ pf.T
    np.fill_diagonal(sim, -1)
    for ci in range(len(classes)):
        m = py == ci
        sA[:, ci] = sim[:, m].max(axis=1)
    summary["A_photo_loo"] = evaluate(sA, py, classes, "A_photo_loo", args.out)

    # 실험 B: 사진 DB → 영상 프레임 질의
    if frames:
        ff, fy, fok = crops_for(frames, "frames")
        sB = class_scores(ff, pf, py, classes)
        summary["frames"] = len(frames)
        summary["frame_det_rate"] = float(fok.mean())
        summary["B_video_query"] = evaluate(sB, fy, classes, "B_video_query", args.out)
        # confidence(1·2위 유사도 차이) 기준 직원 확인 시뮬레이션
        srt = np.sort(sB, axis=1)
        margin = srt[:, -1] - srt[:, -2]
        correct = np.argmax(sB, axis=1) == fy
        sweep = []
        for t in [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]:
            auto = margin >= t
            sweep.append(dict(margin_thresh=t, auto_rate=float(auto.mean()),
                              auto_acc=float(correct[auto].mean()) if auto.any() else None,
                              silent_error=float((auto & ~correct).mean())))
        summary["B_review_sweep"] = sweep

    # 쟁반 데모
    tray_root = args.processed / "images" / "D2"
    tray_out = args.out / "trays"
    tray_out.mkdir(exist_ok=True)
    font = ImageFont.truetype(FONT, 22)
    tray_rows = []
    for p in sorted(tray_root.rglob("*.jpg")):
        im = load_small(p, 1600)
        dets = filter_boxes(det(im, 0.3), im.size)
        if dets:
            f = emb([crop(im, b) for _, b in dets])
            sc = class_scores(f, pf, py, classes)
        draw = ImageDraw.Draw(im)
        for k, (s, b) in enumerate(dets):
            order = np.argsort(-sc[k])
            m = sc[k, order[0]] - sc[k, order[1]]
            color = (0, 200, 0) if m >= 0.03 else (255, 190, 0)
            draw.rectangle(b, outline=color, width=4)
            label = f"{classes[order[0]]} ({sc[k, order[0]]:.2f})"
            tw = draw.textlength(label, font=font)
            draw.rectangle([b[0], b[1] - 28, b[0] + tw + 8, b[1]], fill=color)
            draw.text((b[0] + 4, b[1] - 27), label, fill=(0, 0, 0), font=font)
            tray_rows.append(dict(tray=p.name, box=k, det_score=round(s, 3), pred1=classes[order[0]],
                                  pred2=classes[order[1]], pred3=classes[order[2]],
                                  sim1=round(float(sc[k, order[0]]), 3), margin=round(float(m), 3)))
        im.save(tray_out / p.name, quality=90)
        print(f"  tray {p.name}: {len(dets)} boxes")
    with open(args.out / "tray_predictions.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(tray_rows[0].keys()) if tray_rows else ["tray"])
        w.writeheader()
        w.writerows(tray_rows)

    with open(args.out / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    for k in ["A_photo_loo", "B_video_query"]:
        if k in summary:
            s = summary[k]
            print(f"{k}: n={s['n']} top1={s['top1']:.3f} top3={s['top3']:.3f} macroF1={s['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
