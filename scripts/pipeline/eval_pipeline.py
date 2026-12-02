"""
탐지 + 분류 전체 파이프라인을 쟁반 단위로 평가 (검증 세트). 테스트 세트에는 마지막에 한 번만 쓴다.

  ① YOLO(E5-b, conf 0.5, 포함 박스 제거) → ② crop → ③ DINOv2(448px) → ④ kNN(d1+base) → 판매 단위 병합
  ⑤ 1·2등 점수 차 < MARGIN(0.045) 이면 '직원 확인'

쟁반 단위 지표 (가격: data/menu/prices.csv = 포스 가격표 2026-11-13)
  - 총액 완전 일치: 예측 빵 가격 합 = 정답 가격 합 (같은 가격끼리 헷갈리면 총액은 맞으므로 구성 일치 이상)
  - 개수 정확도: 탐지한 빵 개수 = 정답 개수
  - 구성 완전 일치 (자동): 모든 빵을 자동으로 판단했을 때 구성이 정답과 같은 비율
  - 직원 확인 요청률: 애매한 빵이 하나라도 있어 직원에게 묻는 쟁반 비율
  - 최종 일치 (직원 확인 포함): 직원이 애매한 빵을 바로잡는다고 가정
  - 조용한 오류: 직원에게 묻지 않았는데 구성이 틀린 쟁반 비율 (가장 위험)
빵 단위: 탐지 박스를 정답과 IoU≥0.5로 짝지어 분류 top-1/top-3

사용:
    python scripts/pipeline/eval_pipeline.py --split val
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Detector, Embedder, classes, crop, iou, knn_scores, load_rgb, merge_scores, sale_map  # noqa: E402

MARGIN = 0.045   # val 스윕으로 정함 (448px 임베딩 기준, results/pipeline/REPORT.md)


def evaluate(split: str, margin_th: float = MARGIN):
    """쟁반 단위(T)·빵 단위(I) 결과와 쟁반별 인식 시간. val/test 공용 (test는 final_test.py에서만 부른다)."""
    a = argparse.Namespace(split=split, margin=margin_th)
    C = classes()
    SM = sale_map()                       # 판매 단위 병합 (data/menu/class_merge.csv)
    gt = pd.read_csv(f"data/labels/{a.split}_labels.csv")
    gt["cls"] = gt.cls.map(lambda c: SM.get(c, c))
    pr = pd.read_csv("data/menu/prices.csv", encoding="utf-8-sig")
    PRICE = dict(zip(pr.sale_class, pr.price))                 # 판매 클래스 가격 (포스 가격표, 2026-11-13)
    won = lambda names: sum(PRICE[n] for n in names)
    zs = [np.load(f"data/emb/{n}.npz") for n in ("d1", "base")]
    db, dy = np.concatenate([z["feat"] for z in zs]), np.concatenate([z["y"] for z in zs])
    det, emb = Detector(), Embedder()

    # 워밍업 (첫 호출은 느림)
    _w = load_rgb(Path(f"data/processed/images/{a.split}") / gt.file.iloc[0])
    emb([crop(_w, d[1]) for d in det(_w)])

    trays, items, times = [], [], []
    for f, g in gt.groupby("file"):
        im = load_rgb(Path(f"data/processed/images/{a.split}") / f)
        t0 = time.perf_counter()
        dets = det(im)
        boxes = [b for _, b in dets]
        feats = emb([crop(im, b) for b in boxes])
        sc = knn_scores(feats, db, dy, len(C)) if len(boxes) else np.zeros((0, len(C)))
        sc, S = merge_scores(sc, C)
        times.append(time.perf_counter() - t0)

        order = np.argsort(-sc, 1)
        srt = np.sort(sc, 1)
        margin = srt[:, -1] - srt[:, -2] if len(boxes) else np.zeros(0)
        pred = [S[o[0]] for o in order]
        unsure = margin < a.margin

        G = [[r.x0, r.y0, r.x1, r.y1] for r in g.itertuples()]
        gcls = list(g.cls)
        used = set()
        for k, b in enumerate(boxes):
            best, j = 0.0, None
            for t, gg in enumerate(G):
                if t not in used and iou(b, gg) > best:
                    best, j = iou(b, gg), t
            m = best >= 0.5
            if m:
                used.add(j)
            items.append(dict(file=f, matched=m, gt_cls=gcls[j] if m else None, pred=pred[k],
                              top3=[S[o] for o in order[k, :3]], margin=float(margin[k]), unsure=bool(unsure[k])))
        # 직원 확인 후: 애매한 빵은 직원이 정답으로 고친다고 가정 (짝지어진 경우만 고칠 수 있음)
        final = []
        for k, b in enumerate(boxes):
            it = items[-len(boxes) + k]
            final.append(it["gt_cls"] if (it["unsure"] and it["matched"]) else it["pred"])
        auto_ok = Counter(pred) == Counter(gcls)
        total_auto_ok = won(pred) == won(gcls)
        total_final_ok = won(final) == won(gcls)
        final_ok = Counter(final) == Counter(gcls)
        trays.append(dict(file=f, n_gt=len(G), n_det=len(boxes), count_ok=len(boxes) == len(G),
                          auto_ok=auto_ok, asked=bool(unsure.any()), final_ok=final_ok,
                          total_gt=won(gcls), total_auto=won(pred), total_auto_ok=total_auto_ok, total_final_ok=total_final_ok,
                          silent_err=(not unsure.any()) and not auto_ok))

    return pd.DataFrame(trays), pd.DataFrame(items), times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--margin", type=float, default=MARGIN)
    a = ap.parse_args()
    assert a.split != "test", "test는 최종 평가 스크립트(final_test.py)에서만 한 번 돌린다"
    T, I, times = evaluate(a.split, a.margin)
    M = I[I.matched]
    top1 = (M["gt_cls"] == M["pred"]).mean()
    top3 = M.apply(lambda r: r["gt_cls"] in r["top3"], axis=1).mean()
    summ = {
        "쟁반 수": len(T), "빵(정답) 수": int(T.n_gt.sum()), "탐지 짝지음": f"{len(M)}/{int(T.n_gt.sum())}",
        "개수 정확도": round(T.count_ok.mean(), 3),
        "분류 top-1 (짝지어진 빵)": round(top1, 3), "분류 top-3": round(top3, 3),
        "구성 완전 일치 (자동)": round(T.auto_ok.mean(), 3),
        "총액 완전 일치 (자동)": round(T.total_auto_ok.mean(), 3),
        "총액 완전 일치 (직원 확인 포함)": round(T.total_final_ok.mean(), 3),
        f"직원 확인 요청률 (margin<{a.margin})": round(T.asked.mean(), 3),
        "최종 일치 (직원 확인 포함)": round(T.final_ok.mean(), 3),
        "조용한 오류 (쟁반)": round(T.silent_err.mean(), 3),
        "빵 단위 직원 확인 비율": round(I.unsure.mean(), 3),
        "인식 시간 (쟁반당, M4 Pro MPS)": f"{np.median(times):.2f}s (최대 {np.max(times):.2f}s)",
    }
    out = Path("results/pipeline")
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / f"{a.split}_trays.csv", index=False, encoding="utf-8-sig")
    I.to_csv(out / f"{a.split}_items.csv", index=False, encoding="utf-8-sig")
    (out / f"{a.split}_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    for k, v in summ.items():
        print(f"{k}: {v}")
    bad = I[I.matched & (I["gt_cls"] != I["pred"])]
    if len(bad):
        print("\n틀린 빵:\n" + bad[["file", "gt_cls", "pred", "margin", "unsure"]].round(3).to_string(index=False))
    # 직원 확인 기준(margin) 스윕 — 쟁반 단위
    rows = []
    for th in (0.0, 0.01, 0.02, 0.03, 0.035, 0.04, 0.05, 0.08):
        r = dict(margin=th)
        asked = I.assign(u=I.margin < th).groupby("file").u.any()
        wrong = I.assign(w=I.matched & (I["gt_cls"] != I["pred"]) & (I.margin >= th)).groupby("file").w.any()
        cnt_bad = ~T.set_index("file").count_ok
        r["직원확인 쟁반"] = asked.mean()
        r["직원확인 빵"] = (I.margin < th).mean()
        r["조용한 오류 쟁반"] = (wrong | (cnt_bad & ~asked)).mean()
        rows.append(r)
    sw = pd.DataFrame(rows)
    sw.to_csv(out / f"{a.split}_margin_sweep.csv", index=False, encoding="utf-8-sig")
    print("\n[직원 확인 기준 스윕 — 쟁반 단위]\n" + sw.round(3).to_string(index=False))
    print("\n틀린 쟁반:\n" + T[~T.final_ok | ~T.auto_ok][["file", "n_gt", "n_det", "auto_ok", "asked", "final_ok"]].to_string(index=False))


if __name__ == "__main__":
    main()
