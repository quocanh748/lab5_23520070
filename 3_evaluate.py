"""Danh gia tren tap test (anh mo hinh chua tung thay) va ve hinh du doan."""
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).parent
ROOT = HERE / "dataset"
OUT = HERE / "results"
CONF, IOU = 0.25, 0.5
COLORS = [(0, 170, 0), (0, 0, 230)]  # BGR: xanh = with_mask, do = without_mask


def load_gt(name, w, h):
    rows = [list(map(float, l.split())) for l in (ROOT / "labels" / f"{name}.txt").read_text().splitlines()]
    return [(int(c), [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
            for c, x, y, bw, bh in rows]


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(gts, preds):
    """Ghep moi khuon mat that voi 1 du doan (khong xet lop). Tra ve list (gt, pred hoac None)."""
    used, pairs = set(), []
    pairs_iou = sorted(((iou(g[1], p[1]), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)), reverse=True)
    got = {}
    for v, i, j in pairs_iou:
        if v >= IOU and i not in got and j not in used:
            got[i] = j
            used.add(j)
    for i, g in enumerate(gts):
        pairs.append((g, preds[got[i]] if i in got else None))
    return pairs, len(preds) - len(used)


def draw(img, boxes, title):
    s = 900 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for c, b, *conf in boxes:
        x1, y1, x2, y2 = (int(v * s) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 3)
        if conf:
            cv2.putText(img, f"{conf[0]:.2f}", (x1, max(18, y1 - 6)), 0, 0.65, COLORS[c], 2, cv2.LINE_AA)
    bar = np.full((44, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 31), 0, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def plot_training():
    """Ve loss va mAP theo epoch tu runs/train/results.csv."""
    rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(HERE / "runs" / "train" / "results.csv"))]
    ep = [r["epoch"] for r in rows]
    total = lambda s: [sum(r[f"{s}/{k}_loss"] for k in ("box", "cls", "dfl")) for r in rows]
    panels = [("Tổng loss", [("Train", total("train")), ("Validation", total("val"))]),
              ("mAP trên tập validation", [("mAP50", [r["metrics/mAP50(B)"] for r in rows]),
                                           ("mAP50-95", [r["metrics/mAP50-95(B)"] for r in rows])])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=160)
    for ax, (title, series) in zip(axes, panels):
        for (name, y), color in zip(series, ("#257de0", "#f47230")):
            ax.plot(ep, y, color=color, lw=2, label=name)
            ax.annotate(f"{y[-1]:.2f}", (ep[-1], y[-1]), xytext=(5, 0), textcoords="offset points", va="center", color="#191919")
        ax.set_title(title, loc="left", color="#191919")
        ax.set_xlabel("Epoch", color="#666666")
        ax.set_ylim(bottom=0)
        ax.set_xlim(1, 54)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors="#666666", length=0)
        ax.legend(frameon=False)
    (HERE / "report_images").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(HERE / "report_images" / "hinh1_training.png")


def main():
    plot_training()
    OUT.mkdir(exist_ok=True)
    model = YOLO(HERE / "runs" / "train" / "weights" / "best.pt")

    # 1. Chi so chuan: precision, recall, mAP
    m = model.val(data=str(ROOT / "data.yaml"), split="test", imgsz=640, workers=0,
                  project=str(HERE / "runs"), name="test", exist_ok=True)
    metrics = {"all": dict(zip(("precision", "recall", "mAP50", "mAP50-95"), map(float, m.box.mean_results())))}
    for i, c in enumerate(m.box.ap_class_index):
        metrics[m.names[int(c)]] = dict(zip(("precision", "recall", "mAP50", "mAP50-95"), map(float, m.box.class_result(i))))

    # 2. Phan tich loi o nguong conf = 0.25, theo kich thuoc khuon mat
    names = [Path(l).stem for l in (ROOT / "test.txt").read_text().splitlines()]
    sizes = {"<16px": [0, 0, 0], "16-32px": [0, 0, 0], ">32px": [0, 0, 0]}  # tong, tim thay, dung lop
    confusion = {c: {"with_mask": 0, "without_mask": 0, "missed": 0} for c in ("with_mask", "without_mask")}
    extra = 0
    label = ["with_mask", "without_mask"]
    for name in names:
        path = ROOT / "images" / f"{name}.png"
        img = cv2.imread(str(path))
        r = model.predict(img, conf=CONF, imgsz=640, verbose=False)[0]
        preds = [(int(c), b, float(s)) for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        gts = load_gt(name, img.shape[1], img.shape[0])
        pairs, fp = match(gts, preds)
        extra += fp
        wrong = 0
        for g, p in pairs:
            side = max(g[1][2] - g[1][0], g[1][3] - g[1][1])
            k = "<16px" if side < 16 else "16-32px" if side <= 32 else ">32px"
            sizes[k][0] += 1
            sizes[k][1] += p is not None
            sizes[k][2] += p is not None and p[0] == g[0]
            confusion[label[g[0]]][label[p[0]] if p else "missed"] += 1
            wrong += p is None or p[0] != g[0]
        left, right = draw(img, gts, "Ground truth"), draw(img, preds, "Prediction")
        gap = np.full((left.shape[0], 12, 3), 255, np.uint8)
        cv2.imwrite(str(OUT / f"{wrong + fp:02d}loi_{len(gts):02d}mat_{name}.jpg"), np.hstack([left, gap, right]))

    metrics["by_size (total, found, correct class)"] = sizes
    metrics["confusion at conf=0.25"] = confusion
    metrics["false positives"] = extra
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
