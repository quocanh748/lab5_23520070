"""Fine-tune YOLO11s (da pretrain tren COCO) cho bai toan 2 lop."""
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent

if __name__ == "__main__":
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(HERE / "dataset" / "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        seed=42,
        workers=0,         # may 16 GB RAM: nhieu worker se het bo nho
        cache=True,        # nap anh vao RAM cho nhanh
        project=str(HERE / "runs"),
        name="train",
        exist_ok=True,
    )
