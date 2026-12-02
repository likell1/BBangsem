"""
기준 쟁반 라벨 초안(base_labels_draft.csv)에 사용자 수정(base_labels_fix.csv)을 적용해 확정 라벨을 만든다.

수정 형식 (box_ids는 초안의 box_id, 0부터. 시트에 보이는 번호 - 1)
  set   : 클래스 바꾸기            IMG_x.jpg,set,0,클래스명
  merge : 박스 합치고 클래스 지정   IMG_x.jpg,merge,0;1,클래스명
  drop  : 박스 지우기              IMG_x.jpg,drop,1,
시트에 나온 나머지 박스는 사용자가 맞다고 확인한 것으로 본다 (2026-11-11 검토).

출력: data/synth/base_labels.csv  file, W, H, x0, y0, x1, y1, cls
"""
import pandas as pd

d = pd.read_csv("data/synth/base_labels_draft.csv")
d = d[d.box_id >= 0].copy()
fix = pd.read_csv("data/synth/base_labels_fix.csv").fillna("")
for r in fix.itertuples():
    ids = [int(x) for x in str(r.box_ids).split(";")]
    m = (d.file == r.file) & d.box_id.isin(ids)
    assert m.sum() == len(ids), (r.file, ids)
    if r.action == "set":
        d.loc[m, "cls"] = r.cls
    elif r.action == "drop":
        d = d[~m]
    elif r.action == "merge":
        g = d[m]
        keep = g.index[0]
        d.loc[keep, ["x0", "y0", "x1", "y1"]] = [g.x0.min(), g.y0.min(), g.x1.max(), g.y1.max()]
        d.loc[keep, "cls"] = r.cls
        d = d.drop(g.index[1:])
out = d[["file", "W", "H", "x0", "y0", "x1", "y1", "cls"]]
out.to_csv("data/synth/base_labels.csv", index=False, encoding="utf-8-sig")
print("images", out.file.nunique(), "boxes", len(out), "classes", out.cls.nunique())
