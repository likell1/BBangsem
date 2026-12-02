"""
최종 평가 — test 세트에 **한 번만** 돌린다. 설정은 val로 정한 그대로 고정 (results/pipeline/REPORT.md).

  ① YOLO11s 1클래스 E5-b (conf 0.5, 포함 박스 제거) → ② crop → ③ DINOv2-S 448px
  → ④ kNN(낱개 + 기준 쟁반 DB) → 판매 단위 병합 → ⑤ 1·2등 점수 차 < 0.045 이면 직원 확인

정답: data/labels/test_labels.csv (Label Studio, 박스 초안 = Grounding DINO, 이름 = 촬영 메모 목록에서 사람이 고름)
      data/labels/test_memo.csv  (촬영할 때 쓴 메모) — 실행 전에 두 정답이 쟁반별로 같은지 확인한다

추가로 재는 것 (val 스크립트에 없던 것)
  - 탐지 AP@50: YOLO 원본 출력(conf 0.001)으로 계산한 1클래스 AP (보통의 mAP@50)
  - macro-F1 (짝지어진 빵, 판매 클래스 기준), 헷갈린 쌍
  - 쟁반 단위 비율의 95% 신뢰구간 (Wilson) — 쟁반 85장이라 오차가 크다
  - 촬영일별 (기존 test 11/05·11/07 vs 새로 찍은 11/12)

한 번만: results/test/ 가 이미 있으면 멈춘다. 실행한 설정(가중치·DB·가격표 해시)을 config.json에 남긴다.

사용:
    .venv/bin/python scripts/pipeline/final_test.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from common import Detector, iou, load_rgb  # noqa: E402
from eval_pipeline import MARGIN, evaluate  # noqa: E402

OUT = Path("results/test")
IMG = Path("data/processed/images/test")


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


def ap50(gt: pd.DataFrame) -> tuple[float, int]:
    """1클래스 AP@50 (all-point 보간). YOLO 원본 출력(NMS 후, conf ≥ 0.001), 포함 박스 제거 전."""
    det = Detector(conf=0.001)
    preds, n_gt = [], len(gt)
    for f, g in gt.groupby("file"):
        im = load_rgb(IMG / f)
        r = det.m.predict(im, imgsz=common.DET_IMGSZ, conf=0.001, verbose=False, device=common.DEVICE)[0]
        G = [[x.x0, x.y0, x.x1, x.y1] for x in g.itertuples()]
        used = set()
        for c, b in sorted(zip(r.boxes.conf.cpu().tolist(), r.boxes.xyxy.cpu().tolist()), key=lambda t: -t[0]):
            best, j = 0.0, None
            for t, gg in enumerate(G):
                if t not in used and iou(b, gg) > best:
                    best, j = iou(b, gg), t
            tp = best >= 0.5
            if tp:
                used.add(j)
            preds.append((c, tp))
    preds.sort(key=lambda t: -t[0])
    tp = np.cumsum([p[1] for p in preds])
    fp = np.cumsum([not p[1] for p in preds])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])), len(preds)


def macro_f1(M: pd.DataFrame) -> float:
    cls = sorted(set(M.gt_cls) | set(M.pred))
    f1 = []
    for c in sorted(set(M.gt_cls)):          # 정답에 나온 클래스 기준 평균
        tp = ((M.gt_cls == c) & (M.pred == c)).sum()
        fp = ((M.gt_cls != c) & (M.pred == c)).sum()
        fn = ((M.gt_cls == c) & (M.pred != c)).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1)) if cls else float("nan")


def summarize(T: pd.DataFrame, I: pd.DataFrame) -> dict:
    M = I[I.matched]
    n = len(T)
    rate = lambda col: dict(값=round(T[col].mean(), 3), 구간95=wilson(int(T[col].sum()), n))
    return {
        "쟁반 수": n, "빵(정답) 수": int(T.n_gt.sum()),
        "탐지: 정답과 짝지어진 빵": f"{len(M)}/{int(T.n_gt.sum())}",
        "탐지: 정답 없는 박스(오탐)": int((~I.matched).sum()),
        "개수 정확도 (쟁반)": rate("count_ok"),
        "분류 top-1 (짝지어진 빵)": round((M.gt_cls == M.pred).mean(), 3),
        "분류 top-3": round(M.apply(lambda r: r.gt_cls in r.top3, axis=1).mean(), 3),
        "macro-F1": round(macro_f1(M), 3),
        "구성 완전 일치 (자동)": rate("auto_ok"),
        "총액 완전 일치 (자동)": rate("total_auto_ok"),
        "총액 완전 일치 (직원 확인 포함)": rate("total_final_ok"),
        "최종 구성 일치 (직원 확인 포함)": rate("final_ok"),
        f"직원 확인 요청 (쟁반, margin<{MARGIN})": rate("asked"),
        "직원 확인 (빵 단위)": round(I.unsure.mean(), 3),
        "조용한 오류 (쟁반)": rate("silent_err"),
        "확신 높은데 틀린 빵": round((I.matched & (I.gt_cls != I.pred) & ~I.unsure).sum() / max(len(I), 1), 4),
    }


def main():
    if OUT.exists():
        sys.exit(f"{OUT} 가 이미 있다 — test 최종 평가는 한 번만 돌린다.")

    lab = pd.read_csv("data/labels/test_labels.csv", encoding="utf-8-sig")
    memo = pd.read_csv("data/labels/test_memo.csv", encoding="utf-8-sig")
    a = lab.assign(file=lab.file.str.replace(".jpg", "")).groupby(["file", "cls"]).size()
    b = memo.set_index(["file", "sale_class"])["count"]
    b.index.names = a.index.names = ["file", "cls"]
    m = pd.concat([a.rename("lab"), b.rename("memo")], axis=1).fillna(0)
    bad = m[m.lab != m.memo]
    if len(bad):
        sys.exit(f"정답(Label Studio)과 메모가 다르다 — 먼저 맞춘다:\n{bad}")

    split = pd.read_csv("data/splits/test_final_split.csv", encoding="utf-8-sig")
    date = dict(zip(split.file.str.replace(".HEIC", ".jpg"), split.date))

    cfg = dict(
        time=datetime.now().isoformat(timespec="seconds"), margin=MARGIN, det_weights=common.DET_WEIGHTS,
        det_weights_sha=sha(common.DET_WEIGHTS), det_conf=common.DET_CONF, det_imgsz=common.DET_IMGSZ,
        contain_th=common.CONTAIN_TH, emb=common.EMB_ID, emb_res=common.EMB_RES,
        db_sha={n: sha(f"data/emb/{n}.npz") for n in ("d1", "base")},
        prices_sha=sha("data/menu/prices.csv"), class_merge_sha=sha("data/menu/class_merge.csv"),
        labels_sha=sha("data/labels/test_labels.csv"), device=common.DEVICE,
    )
    OUT.mkdir(parents=True)
    (OUT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))

    T, I, times = evaluate("test", MARGIN)
    T["date"] = T.file.map(date)
    I["date"] = I.file.map(date)
    T["latency"] = times

    summ = summarize(T, I)
    ap, n_pred = ap50(lab)
    summ["탐지 AP@50 (YOLO 원본 출력)"] = round(ap, 4)
    summ["인식 시간 (쟁반당, 중앙값 / 최대)"] = f"{np.median(times):.2f}s / {np.max(times):.2f}s"
    by_date = {d: summarize(T[T.date == d], I[I.date == d]) for d in sorted(T.date.unique())}

    M = I[I.matched]
    wrong = M[M.gt_cls != M.pred]
    pairs = wrong.groupby(["gt_cls", "pred"]).agg(n=("file", "size"), 직원확인=("unsure", "sum"),
                                                   files=("file", lambda x: " ".join(sorted(set(x)))))
    T.to_csv(OUT / "trays.csv", index=False, encoding="utf-8-sig")
    I.to_csv(OUT / "items.csv", index=False, encoding="utf-8-sig")
    pairs.reset_index().to_csv(OUT / "confusions.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(dict(전체=summ, 촬영일별=by_date), ensure_ascii=False, indent=1))

    for k, v in summ.items():
        print(f"{k}: {v}")
    print("\n[촬영일별]")
    for d, s in by_date.items():
        print(d, {k: (v["값"] if isinstance(v, dict) else v) for k, v in s.items()
                  if k in ("쟁반 수", "개수 정확도 (쟁반)", "분류 top-1 (짝지어진 빵)", "총액 완전 일치 (자동)",
                           "총액 완전 일치 (직원 확인 포함)", f"직원 확인 요청 (쟁반, margin<{MARGIN})", "조용한 오류 (쟁반)")})
    print("\n[헷갈린 빵]\n" + (pairs.to_string() if len(pairs) else "없음"))
    print("\n[틀린 쟁반]\n" + T[~T.final_ok | ~T.auto_ok | ~T.count_ok][
        ["file", "date", "n_gt", "n_det", "count_ok", "auto_ok", "asked", "final_ok", "silent_err"]].to_string(index=False))


if __name__ == "__main__":
    main()
