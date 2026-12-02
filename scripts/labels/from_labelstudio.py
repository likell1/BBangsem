"""
Label Studio에서 사람이 고친 정답 → 정답 파일. (Label Studio DB를 읽기 전용으로 직접 읽는다)

출력:
  data/labels/{set}_labels.csv     file, W, H, x0, y0, x1, y1, cls   (원본 해상도 픽셀)
  data/labels/{set}/labels/*.txt   YOLO 1클래스 (0 cx cy w h) — 탐지 평가용
  data/labels/{set}_counts.csv     쟁반별 클래스 개수 (총액·개수 정확도 평가용)
  results/labels/{set}_diff.txt    초안 대비 수정량 요약

사용:
    python scripts/labels/from_labelstudio.py --set val --project 1
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

DB = "data/labels/ls_home/label_studio.sqlite3"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val")
    ap.add_argument("--project", type=int, default=1)
    a = ap.parse_args()

    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = """select t.id, t.data, c.result, c.updated_at from task t
           join task_completion c on c.task_id = t.id
           where t.project_id = ? and c.was_cancelled = 0 order by c.updated_at"""
    latest = {}
    for tid, data, result, _ in db.execute(q, (a.project,)):
        latest[tid] = (json.loads(data), json.loads(result))   # 같은 작업에 여러 번 제출했으면 마지막 것
    n_tasks = db.execute("select count(*) from task where project_id = ?", (a.project,)).fetchone()[0]

    rows, notes = [], {}
    for data, result in latest.values():
        f = data["file"]
        for r in result:
            if r["type"] == "textarea":
                notes[f] = " ".join(r["value"].get("text", []))
            if r["type"] != "rectanglelabels":
                continue
            W, H, v = r["original_width"], r["original_height"], r["value"]
            if abs(v.get("rotation", 0)) > 0.5:
                print("⚠️ 회전된 박스", f)
            rows.append(dict(file=f, W=W, H=H, x0=round(v["x"] * W / 100), y0=round(v["y"] * H / 100),
                             x1=round((v["x"] + v["width"]) * W / 100), y1=round((v["y"] + v["height"]) * H / 100),
                             cls=v["rectanglelabels"][0]))
    lab = pd.DataFrame(rows).sort_values(["file", "y0", "x0"])
    out = Path("data/labels")
    lab.to_csv(out / f"{a.set}_labels.csv", index=False, encoding="utf-8-sig")
    ydir = out / a.set / "labels"
    ydir.mkdir(parents=True, exist_ok=True)
    for f, g in lab.groupby("file"):
        (ydir / (Path(f).stem + ".txt")).write_text("".join(
            f"0 {(r.x0 + r.x1) / 2 / r.W:.6f} {(r.y0 + r.y1) / 2 / r.H:.6f} {(r.x1 - r.x0) / r.W:.6f} {(r.y1 - r.y0) / r.H:.6f}\n"
            for r in g.itertuples()))
    cnt = lab.groupby(["file", "cls"]).size().rename("n").reset_index()
    cnt.to_csv(out / f"{a.set}_counts.csv", index=False, encoding="utf-8-sig")

    # 초안 대비 수정량 (test는 초안 csv 없이 Label Studio predictions만 있음 → 생략)
    dp = out / f"{a.set}_draft.csv"
    if not dp.exists():
        msg = (f"제출 {len(latest)}/{n_tasks}장, 정답 박스 {len(lab)}개, 클래스 {lab.cls.nunique()}종\n"
               f"'목록에 없음' {int((lab.cls == '목록에 없음').sum())}개, '이름 선택 필요' {int((lab.cls == '이름 선택 필요').sum())}개\n"
               f"메모: {notes}\n")
        Path("results/labels").mkdir(parents=True, exist_ok=True)
        (Path("results/labels") / f"{a.set}_diff.txt").write_text(msg)
        print(msg)
        return
    draft = pd.read_csv(dp)
    draft = draft[draft.box_id >= 0]
    kept_same, relabeled, moved = 0, 0, 0
    matched_gt = set()
    for r in draft.itertuples():
        g = lab[lab.file == r.file]
        best, bi = 0, None
        for j, t in g.iterrows():
            v = iou([r.x0, r.y0, r.x1, r.y1], [t.x0, t.y0, t.x1, t.y1])
            if v > best:
                best, bi = v, j
        if best >= 0.5 and bi not in matched_gt:
            matched_gt.add(bi)
            if lab.loc[bi, "cls"] == r.cls:
                kept_same += 1 if best >= 0.9 else 0
                moved += 0 if best >= 0.9 else 1
            else:
                relabeled += 1
    deleted = len(draft) - len(matched_gt)
    added = len(lab) - len(matched_gt)
    msg = (f"제출 {len(latest)}/{n_tasks}장, 정답 박스 {len(lab)}개, 클래스 {lab.cls.nunique()}종\n"
           f"초안 {len(draft)}개 중: 그대로 {kept_same}, 박스만 조정 {moved}, 이름 수정 {relabeled}, 삭제 {deleted} | 새로 그림 {added}\n"
           f"쟁반당 빵 {lab.groupby('file').size().min()}~{lab.groupby('file').size().max()}개 (평균 {lab.groupby('file').size().mean():.1f})\n"
           f"'목록에 없음' {int((lab.cls == '목록에 없음').sum())}개\n"
           f"메모: {notes}\n")
    Path("results/labels").mkdir(parents=True, exist_ok=True)
    (Path("results/labels") / f"{a.set}_diff.txt").write_text(msg)
    print(msg)


if __name__ == "__main__":
    main()
