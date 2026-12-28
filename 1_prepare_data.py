"""Chuyen nhan Pascal VOC (.xml) sang dinh dang YOLO va chia train/val/test = 70/15/15.

Khong copy anh: nhan ghi vao dataset/labels, danh sach anh ghi vao train/val/test.txt.
"""
import hashlib
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent / "dataset"
CLASSES = ["with_mask", "without_mask"]
# Dataset goc co 3 nhan. De bai dinh nghia with_mask la deo DUNG,
# nen deo sai cach duoc tinh la without_mask.
CLASS_ID = {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 1}


def convert(xml_path):
    """Tra ve danh sach dong 'class xc yc w h' (toa do chuan hoa 0-1)."""
    root = ET.parse(xml_path).getroot()
    W, H = int(root.find("size/width").text), int(root.find("size/height").text)
    lines = []
    for obj in root.iter("object"):
        x1, y1, x2, y2 = (int(obj.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax"))
        # Mot vai box vuot ra ngoai anh nen phai cat lai theo bien anh
        x1, x2 = max(0, x1), min(W, x2)
        y1, y2 = max(0, y1), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        c = CLASS_ID[obj.find("name").text]
        lines.append(f"{c} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    return lines


def main():
    (ROOT / "labels").mkdir(exist_ok=True)
    # Bo anh trung nhau de cung 1 anh khong nam o ca train lan test
    unique = {}
    for p in sorted((ROOT / "images").glob("*.png")):
        unique.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), p.stem)
    names = sorted(unique.values())
    print(f"{len(names)} anh khac nhau")
    random.Random(42).shuffle(names)
    n_train, n_val = int(len(names) * 0.70), int(len(names) * 0.15)
    splits = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }
    for split, items in splits.items():
        count = Counter()
        for name in items:
            lines = convert(ROOT / "annotations" / f"{name}.xml")
            (ROOT / "labels" / f"{name}.txt").write_text("\n".join(lines))
            count.update(int(l[0]) for l in lines)
        (ROOT / f"{split}.txt").write_text("\n".join(f"./images/{n}.png" for n in items))
        print(f"{split:5s}: {len(items)} images, with_mask={count[0]}, without_mask={count[1]}")

    (ROOT / "data.yaml").write_text(
        "train: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    )


if __name__ == "__main__":
    main()
