"""
원본 촬영 폴더를 읽어 JPG로 변환·규칙적인 이름으로 복사하고 metadata.csv를 만든다.

입력 폴더 구조 (사용자가 USB에 정리하는 형태):
    RAW/
    ├── D1_낱개/{빵이름}/{개체폴더}/IMG_xxxx.HEIC | .JPG | .MOV
    └── D2_쟁반/{YYYY-MM-DD}/IMG_xxxx.HEIC | .JPG
        (D5_negative, D6_test, D7_stress 도 D2와 같은 구조로 넣으면 같이 처리)

출력:
    OUT/images/D1/{class}/{class}_{indiv}_{seq:03d}.jpg
    OUT/images/{D2|D5|D6|D7}/{date}/{split_tag}_{date}_{seq:03d}.jpg
    OUT/videos/D1/{class}/{class}_{indiv}_{seq:02d}.mov   (원본 복사, 프레임 추출은 extract_frames.py)
    OUT/metadata.csv

원본은 절대 수정하지 않는다. 여러 번 실행해도 같은 결과(멱등).

사용:
    python build_index.py --raw /path/to/RAW --out /path/to/processed
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import unicodedata
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # HEIC가 없으면 없어도 동작
    pillow_heif = None

IMG_EXT = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
VID_EXT = {".mov", ".mp4"}
IGNORE_EXT = {".xmp", ".aae"}  # 사이드카 메타데이터: 무시

TRAY_SETS = {"D2_쟁반": "D2", "D5_negative": "D5", "D6_test": "D6", "D7_stress": "D7"}


def slug(name: str) -> str:
    """폴더 이름을 파일명에 안전한 형태로 (한글은 유지).
    macOS는 한글 파일명을 NFD(자모 분리)로 저장하므로 NFC로 정규화한 뒤 처리한다."""
    name = unicodedata.normalize("NFC", name).strip().replace(" ", "")
    return re.sub(r"[^\w가-힣\-]", "", name)


def find_dir(parent: Path, name: str) -> Path | None:
    """NFC/NFD 차이와 무관하게 하위 폴더를 찾는다."""
    target = unicodedata.normalize("NFC", name)
    if not parent.exists():
        return None
    for d in parent.iterdir():
        if d.is_dir() and unicodedata.normalize("NFC", d.name) == target:
            return d
    return None


def exif_datetime(img: Image.Image) -> str:
    try:
        exif = img.getexif()
        dt = exif.get(36867) or exif.get(306)  # DateTimeOriginal, DateTime
        if dt:
            return datetime.strptime(dt, "%Y:%m:%d %H:%M:%S").isoformat()
    except Exception:
        pass
    return ""


def convert_image(src: Path, dst: Path) -> dict:
    with Image.open(src) as im:
        taken = exif_datetime(im)
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=95)
    return {"width": w, "height": h, "taken_at": taken}


def sorted_files(folder: Path):
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))


def process_d1(raw: Path, out: Path, rows: list):
    root = find_dir(raw, "D1_낱개")
    if root is None:
        return
    for cls_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        cls = slug(cls_dir.name)
        for ind_dir in sorted(d for d in cls_dir.iterdir() if d.is_dir()):
            indiv = slug(ind_dir.name)
            img_seq = vid_seq = 0
            for f in sorted_files(ind_dir):
                ext = f.suffix.lower()
                if ext in IGNORE_EXT:
                    continue
                if ext in IMG_EXT:
                    img_seq += 1
                    dst = out / "images" / "D1" / cls / f"{cls}_{indiv}_{img_seq:03d}.jpg"
                    info = convert_image(f, dst)
                    rows.append(dict(dataset="D1", kind="image", class_name=cls, individual=indiv,
                                     date="", file=str(dst.relative_to(out)), source=str(f.relative_to(raw)), **info))
                elif ext in VID_EXT:
                    vid_seq += 1
                    dst = out / "videos" / "D1" / cls / f"{cls}_{indiv}_{vid_seq:02d}{ext}"
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst)
                    rows.append(dict(dataset="D1", kind="video", class_name=cls, individual=indiv, date="",
                                     file=str(dst.relative_to(out)), source=str(f.relative_to(raw)),
                                     width="", height="", taken_at=""))


def process_tray_sets(raw: Path, out: Path, rows: list):
    for folder_name, tag in TRAY_SETS.items():
        root = find_dir(raw, folder_name)
        if root is None:
            continue
        for day_dir in sorted(d for d in root.iterdir() if d.is_dir()):
            date = slug(day_dir.name)
            seq = 0
            for f in sorted_files(day_dir):
                if f.suffix.lower() not in IMG_EXT:
                    continue
                seq += 1
                dst = out / "images" / tag / date / f"{tag}_{date}_{seq:03d}.jpg"
                info = convert_image(f, dst)
                rows.append(dict(dataset=tag, kind="image", class_name="", individual="", date=date,
                                 file=str(dst.relative_to(out)), source=str(f.relative_to(raw)), **info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    rows: list[dict] = []
    process_d1(args.raw, args.out, rows)
    process_tray_sets(args.raw, args.out, rows)

    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "kind", "class_name", "individual", "date", "file", "source", "width", "height", "taken_at"]
    with open(args.out / "metadata.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # 요약
    from collections import Counter
    c = Counter((r["dataset"], r["kind"]) for r in rows)
    for (ds, kind), n in sorted(c.items()):
        print(f"{ds:3s} {kind:5s} {n}")
    cls = Counter((r["class_name"], r["individual"]) for r in rows if r["dataset"] == "D1" and r["kind"] == "image")
    per_class = Counter(k[0] for k in cls)
    print("\nD1 클래스별 개체 수:")
    for k, v in sorted(per_class.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
