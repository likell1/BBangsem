"""
약점 보강 실험: 분류 DB(kNN bank)를 바꿔 가며 검증 세트(탐지 박스 crop)로 비교한다.

보강 후보
  rot     낱개 crop을 90·180·270° 돌린 사본 → 눕히거나 돌려 놓은 빵 대응
  frames  낱개 영상 프레임(위→45°→옆, 1,750장)에서 YOLO로 잘라낸 빵 → 다양한 각도
  yolo    낱개·기준 쟁반 crop을 GDINO 대신 YOLO 박스로 다시 잘라 질의(탐지 박스)와 자르는 방식을 맞춤

지표 (탐지 박스 crop 139개, 정답과 IoU≥0.5로 짝지음)
  top1, 구성 자동 일치(쟁반), 그리고 '조용한 오류 0'을 지키는 가장 낮은 margin에서의 직원 확인 쟁반 비율
⚠️ 검증 세트로 여러 조합을 고르므로 최종 선택값은 낙관적이다 → 공식 수치는 test로.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Detector, Embedder, classes, crop, iou, knn_scores, load_rgb  # noqa: E402

E = Path("data/emb")


def bank(name):
    z = np.load(E / f"{name}.npz", allow_pickle=True)
    return z["feat"], z["y"]


def build(emb, det, C):
    ci = {c: i for i, c in enumerate(C)}
    # 질의: 검증 세트 탐지 박스
    if not (E / "val_det.npz").exists():
        gt = pd.read_csv("data/labels/val_labels.csv")
        crops, ys, files = [], [], []
        for f, g in gt.groupby("file"):
            im = load_rgb(f"data/processed/images/val/{f}")
            G = [[r.x0, r.y0, r.x1, r.y1] for r in g.itertuples()]
            gc = list(g.cls)
            used = set()
            for _, b in det(im):
                best, j = 0.0, None
                for t, gg in enumerate(G):
                    if t not in used and iou(b, gg) > best:
                        best, j = iou(b, gg), t
                if best >= 0.5:
                    used.add(j)
                crops.append(crop(im, b))
                ys.append(ci[gc[j]] if best >= 0.5 else -1)
                files.append(f)
        np.savez(E / "val_det.npz", feat=emb(crops), y=np.array(ys), files=np.array(files),
                 gt_count=np.array([len(g) for _, g in gt.groupby("file")]), gt_files=np.array(sorted(gt.file.unique())))

    d1 = pd.read_csv("data/synth/d1_detect.csv")
    d1 = d1[d1.bread_score > 0]
    if not (E / "d1_rot.npz").exists():
        feats, ys = [], []
        for k in (90, 180, 270):
            cs = [crop(load_rgb(Path("data/processed") / r.file), [r.ux0, r.uy0, r.ux1, r.uy1]).rotate(k, expand=True)
                  for r in d1.itertuples()]
            feats.append(emb(cs))
            ys += [ci[c] for c in d1.class_name]
        np.savez(E / "d1_rot.npz", feat=np.concatenate(feats), y=np.array(ys))

    if not (E / "frames.npz").exists():
        fi = pd.read_csv("data/processed/frames/D1/frames_index.csv")
        cs, ys = [], []
        for r in fi.itertuples():
            cls = Path(r.frame).parent.name
            if cls not in ci:
                continue
            im = load_rgb(r.frame)
            d = det(im)
            if not d:
                continue
            b = max(d, key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1]))[1]   # 가장 큰 박스 = 그 빵
            cs.append(crop(im, b))
            ys.append(ci[cls])
        np.savez(E / "frames.npz", feat=emb(cs), y=np.array(ys))

    if not (E / "d1_yolo.npz").exists():
        cs, ys = [], []
        for r in d1.itertuples():
            im = load_rgb(Path("data/processed") / r.file)
            d = det(im)
            if not d:
                continue
            b = max(d, key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1]))[1]
            cs.append(crop(im, b))
            ys.append(ci[r.class_name])
        np.savez(E / "d1_yolo.npz", feat=emb(cs), y=np.array(ys))

    if not (E / "base_yolo.npz").exists():
        lab = pd.read_csv("data/synth/base_labels.csv")
        cs, ys = [], []
        for f, g in lab.groupby("file"):
            im = load_rgb(f"data/processed/images/base/{f}")
            dets = det(im)
            for r in g.itertuples():
                G = [r.x0, r.y0, r.x1, r.y1]
                best = max(dets, key=lambda x: iou(x[1], G), default=None)
                b = best[1] if best and iou(best[1], G) >= 0.5 else G
                cs.append(crop(im, b))
                ys.append(ci[r.cls])
        np.savez(E / "base_yolo.npz", feat=emb(cs), y=np.array(ys))


def evaluate(q, qy, qf, gt_files, gt_count, db, dy, n_cls):
    sc = knn_scores(q, db, dy, n_cls)
    o = np.argsort(-sc, 1)
    s = np.sort(sc, 1)
    m = s[:, -1] - s[:, -2]
    pred = o[:, 0]
    matched = qy >= 0
    ok = pred == qy
    top1 = ok[matched].mean()
    wrong = matched & ~ok
    th = (m[wrong].max() + 1e-4) if wrong.any() else 0.0          # 조용한 오류 0을 지키는 최소 기준
    df = pd.DataFrame(dict(file=qf, ok=ok | ~matched, ask=m < th))
    gt = pd.read_csv("data/labels/val_labels.csv")
    auto = []
    for f in gt_files:
        g = gt[gt.file == f]
        pr = [pred[i] for i in np.where(qf == f)[0]]
        auto.append(Counter(pr) == Counter(classes_idx(g.cls)))
    asked = df.groupby("file").ask.any().reindex(gt_files, fill_value=False)
    return dict(top1=top1, auto_match=np.mean(auto), th=th, ask_tray=asked.mean(), ask_item=df.ask.mean(),
                n_wrong=int(wrong.sum()))


_CI = None


def classes_idx(names):
    return [_CI[n] for n in names]


def main():
    global _CI
    C = classes()
    _CI = {c: i for i, c in enumerate(C)}
    emb, det = Embedder(), Detector()
    build(emb, det, C)
    z = np.load(E / "val_det.npz", allow_pickle=True)
    q, qy, qf, gfiles = z["feat"], z["y"], z["files"], z["gt_files"]

    combos = {
        "기본: 낱개 + 기준 쟁반": ["d1", "base"],
        "+ 회전 사본": ["d1", "base", "d1_rot"],
        "+ 영상 프레임": ["d1", "base", "frames"],
        "+ 회전 + 프레임": ["d1", "base", "d1_rot", "frames"],
        "YOLO crop (낱개+기준)": ["d1_yolo", "base_yolo"],
        "YOLO crop + GDINO crop": ["d1", "base", "d1_yolo", "base_yolo"],
        "YOLO crop + 회전 + 프레임": ["d1", "base", "d1_yolo", "base_yolo", "d1_rot", "frames"],
    }
    rows = []
    for name, bs in combos.items():
        parts = [bank(b) for b in bs]
        db, dy = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        r = evaluate(q, qy, qf, gfiles, z["gt_count"], db, dy, len(C))
        rows.append(dict(DB=name, n=len(db), **r))
    df = pd.DataFrame(rows)
    Path("results/pipeline").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/pipeline/bank_experiments.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
