"""
라벨 초안(label_base.py 결과) → Label Studio 가져오기 파일.

- 설정: data/labels/ls/config.xml  (RectangleLabels: 61종 + '목록에 없음')
- 작업: data/labels/ls/{set}_tasks.json  (초안 박스를 predictions로 넣어 미리 채워진 상태로 시작)
- 이미지는 로컬 정적 서버(http://localhost:8081/)에서 불러온다 (.claude/launch.json의 "label-images")

사용:
    python scripts/labels/to_labelstudio.py --set val
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

OUT = Path("data/labels/ls")
IMG_URL = "http://localhost:8081/{set}/{file}"
OTHER = "목록에 없음"
COLORS = ["#0F5A46", "#F04452", "#FFB300", "#3182F6", "#8B5CF6", "#00B86B", "#FF6B00", "#4E5968"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val")
    ap.add_argument("--draft", default=None)
    a = ap.parse_args()
    draft = Path(a.draft or f"data/labels/{a.set}_draft.csv")
    OUT.mkdir(parents=True, exist_ok=True)

    classes = sorted(pd.read_csv("data/synth/cutouts.csv").class_name.unique())
    labels = "\n".join(f'    <Label value="{c}" background="{COLORS[i % len(COLORS)]}"/>' for i, c in enumerate(classes))
    (OUT / "config.xml").write_text(f"""<View>
  <Header value="빵 본체 기준 박스 (비닐 여백·태그·막대·그림자 제외). 여러 조각이 든 봉지는 봉지 단위 1개."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" showInline="false">
{labels}
    <Label value="{OTHER}" background="#000000"/>
  </RectangleLabels>
  <TextArea name="note" toName="image" placeholder="메모 (선택)" editable="true" maxSubmissions="1"/>
</View>
""", encoding="utf-8")

    d = pd.read_csv(draft)
    tasks = []
    for f, g in d.groupby("file"):
        W, H = int(g.W.iloc[0]), int(g.H.iloc[0])
        res = []
        for r in g[g.box_id >= 0].itertuples():
            res.append({
                "id": f"b{r.box_id}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                "original_width": W, "original_height": H, "image_rotation": 0,
                "value": {"x": 100 * r.x0 / W, "y": 100 * r.y0 / H,
                          "width": 100 * (r.x1 - r.x0) / W, "height": 100 * (r.y1 - r.y0) / H,
                          "rotation": 0, "rectanglelabels": [r.cls]},
                "score": float(r.score),
            })
        tasks.append({"data": {"image": IMG_URL.format(set=a.set, file=f), "file": f},
                      "predictions": [{"model_version": "draft_gdino_dinov2knn", "result": res}]})
    p = OUT / f"{a.set}_tasks.json"
    p.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    print("config", OUT / "config.xml", "| tasks", p, len(tasks), "| boxes", sum(len(t["predictions"][0]["result"]) for t in tasks))


if __name__ == "__main__":
    main()
