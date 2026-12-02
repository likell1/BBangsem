"""
턴테이블 동영상에서 학습용 프레임을 뽑는다.

1) interval 초마다 프레임 샘플링
2) 흐린 프레임 제거 (Laplacian 분산 < blur_thresh)
3) 거의 같은 프레임 제거 (perceptual hash 거리 < dedup_dist)
4) 손 의심 프레임 표시 (피부색 픽셀 비율이 높으면 hand_suspect=1) → 사람이 훑어보고 지움
   - 휴리스틱일 뿐. 정확한 손 검출이 필요하면 MediaPipe Hands 등으로 교체 (TODO)

사용:
    python extract_frames.py --videos processed/videos/D1 --out processed/frames/D1
결과:
    processed/frames/D1/{class}/{video_stem}_f{idx:03d}.jpg
    processed/frames/D1/frames_index.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

SHARP_SIDE = 1280


def skin_ratio(bgr: np.ndarray) -> float:
    # ⚠️ 실제 영상 확인 결과 빵의 갈색·베이지가 피부색 범위에 들어가 손이 없어도 높게 나온다 → MediaPipe 등으로 교체 필요
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 135, 85), (255, 175, 125))
    return float(mask.mean() / 255.0)


def process_video(path: Path, out_dir: Path, interval: float, blur_thresh: float, dedup_dist: int,
                  skin_thresh: float, max_side: int) -> list[dict]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * interval)))
    kept_hashes: list[imagehash.ImageHash] = []
    rows, idx, n = [], 0, 0
    while True:
        if not cap.grab():  # 샘플링하지 않는 프레임은 retrieve(변환)를 건너뛴다
            break
        if n % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            # 선명도는 해상도에 따라 값이 달라지므로 긴 변 SHARP_SIDE px로 맞춘 뒤 잰다 (1080p와 4K를 같은 임계값으로)
            s = SHARP_SIDE / max(frame.shape[:2])
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
            if sharp >= blur_thresh:
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                h = imagehash.phash(pil)
                if all(h - k >= dedup_dist for k in kept_hashes):
                    kept_hashes.append(h)
                    idx += 1
                    if max(pil.size) > max_side:
                        pil.thumbnail((max_side, max_side))
                    out = out_dir / f"{path.stem}_f{idx:03d}.jpg"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    pil.save(out, "JPEG", quality=95)
                    sr = skin_ratio(frame)
                    rows.append(dict(video=str(path), frame=str(out), t_sec=round(n / fps, 2),
                                     sharpness=round(sharp, 1), skin_ratio=round(sr, 3),
                                     hand_suspect=int(sr >= skin_thresh)))
        n += 1
    cap.release()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path, help="동영상 루트 (하위 폴더 = 클래스)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--interval", type=float, default=0.4, help="샘플링 간격(초)")
    ap.add_argument("--blur-thresh", type=float, default=60.0)
    ap.add_argument("--dedup-dist", type=int, default=8, help="pHash 해밍 거리, 작을수록 비슷해도 남김")
    ap.add_argument("--skin-thresh", type=float, default=0.08)
    ap.add_argument("--max-side", type=int, default=2048)
    args = ap.parse_args()

    all_rows = []
    vids = sorted(p for p in args.videos.rglob("*") if p.suffix.lower() in {".mov", ".mp4"})
    for v in vids:
        rel = v.parent.relative_to(args.videos)
        rows = process_video(v, args.out / rel, args.interval, args.blur_thresh, args.dedup_dist,
                             args.skin_thresh, args.max_side)
        print(f"{v.name}: {len(rows)} frames kept ({sum(r['hand_suspect'] for r in rows)} hand-suspect)")
        all_rows += rows

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "frames_index.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=["video", "frame", "t_sec", "sharpness", "skin_ratio", "hand_suspect"])
        w.writeheader()
        w.writerows(all_rows)


if __name__ == "__main__":
    main()
