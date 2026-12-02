"""
검증 세트 정답 박스(val_gt, 139개)로 분류기 비교. 탐지 오류를 빼고 '분류만'의 성능을 본다.

  kNN(DB 조합별): 클래스 점수 = 그 클래스 DB와의 최대 코사인 유사도
  linear probe : DINOv2 임베딩 위에 로지스틱 회귀 (train bank로 학습)
직원 확인: 1등과 2등 점수 차(margin)가 기준보다 작으면 '직원 확인' → 자동 확정 비율 / 자동 확정 정확도 / 조용한 오류율

출력: results/pipeline/classifier_compare.csv, 화면 요약
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from common import classes, knn_scores  # noqa: E402

E = Path("data/emb")


def load(*names):
    zs = [np.load(E / f"{n}.npz") for n in names]
    return np.concatenate([z["feat"] for z in zs]), np.concatenate([z["y"] for z in zs])


def metrics(sc, y, prob=False):
    o = np.argsort(-sc, 1)
    top1 = (o[:, 0] == y).mean()
    top3 = (o[:, :3] == y[:, None]).any(1).mean()
    f1 = f1_score(y, o[:, 0], labels=np.unique(y), average="macro")
    s = np.sort(sc, 1)
    margin = s[:, -1] - s[:, -2]
    return top1, top3, f1, margin, o[:, 0] == y


def sweep(margin, correct, ths):
    rows = []
    for t in ths:
        auto = margin >= t
        rows.append(dict(th=t, auto_rate=auto.mean(), auto_acc=correct[auto].mean() if auto.any() else np.nan,
                         silent_err=(auto & ~correct).mean()))
    return pd.DataFrame(rows)


def main():
    C = classes()
    q, y = load("val_gt")
    res = []
    out = {}
    for name, banks in [("kNN d1", ["d1"]), ("kNN base", ["base"]), ("kNN synth", ["synth"]),
                        ("kNN d1+base", ["d1", "base"]), ("kNN d1+base+synth", ["d1", "base", "synth"])]:
        db, dy = load(*banks)
        sc = knn_scores(q, db, dy, len(C))
        t1, t3, f1, mg, ok = metrics(sc, y)
        res.append(dict(model=name, n_db=len(db), top1=t1, top3=t3, macroF1=f1))
        out[name] = (mg, ok)

    for banks in (["d1", "base"], ["d1", "base", "synth"]):
        X, Y = load(*banks)
        for Cr in (1.0, 10.0):
            clf = LogisticRegression(C=Cr, max_iter=3000, class_weight="balanced").fit(X, Y)
            P = np.full((len(q), len(C)), 0.0)
            P[:, clf.classes_] = clf.predict_proba(q)
            name = f"probe {'+'.join(banks)} C={Cr:g}"
            t1, t3, f1, mg, ok = metrics(P, y)
            res.append(dict(model=name, n_db=len(X), top1=t1, top3=t3, macroF1=f1))
            out[name] = (mg, ok)

    df = pd.DataFrame(res)
    Path("results/pipeline").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/pipeline/classifier_compare.csv", index=False, encoding="utf-8-sig")
    print(f"val_gt: {len(y)} crops, {len(np.unique(y))} classes\n")
    print(df.round(3).to_string(index=False))

    best = df.sort_values(["top1", "macroF1"], ascending=False).iloc[0].model
    print(f"\n[직원 확인 기준 스윕: {best}]")
    mg, ok = out[best]
    ths = [0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3] if "probe" in best else [0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1]
    print(sweep(mg, ok, ths).round(3).to_string(index=False))
    wrong = np.where(~ok)[0]
    if len(wrong):
        z = np.load(E / "val_gt.npz")
        print("\n틀린 crop:", [(str(z["src"][i]), C[y[i]]) for i in wrong])


if __name__ == "__main__":
    main()
