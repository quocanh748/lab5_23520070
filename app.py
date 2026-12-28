"""App demo: upload anh -> khoanh khuon mat va cho biet co deo khau trang hay khong."""
import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

model = YOLO(Path(__file__).parent / "runs" / "train" / "weights" / "best.pt")
COLORS = [(0, 170, 0), (230, 0, 0)]  # RGB: xanh = with_mask, do = without_mask


def detect(image, conf):
    if image is None:
        return None, "Hãy chọn một ảnh."
    # agnostic_nms: moi khuon mat chi giu 1 khung, khong bi 2 lop chong nhau
    r = model.predict(image, conf=conf, imgsz=640, agnostic_nms=True, verbose=False)[0]
    classes = r.boxes.cls.int().tolist()

    img = np.array(image)
    s = max(1, 1000 / max(img.shape[:2]))  # phong to anh nho cho de nhin
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    t = max(2, round(max(img.shape[:2]) / 400))
    for c, box, p in zip(classes, r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = (int(v * s) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], t)
        cv2.putText(img, f"{p:.2f}", (x1, max(18, y1 - 6)), 0, t / 4, COLORS[c], t, cv2.LINE_AA)

    text = (f"Tìm thấy {len(classes)} khuôn mặt: "
            f"{classes.count(0)} đeo khẩu trang đúng, {classes.count(1)} không đeo hoặc đeo sai.")
    return img, text


demo = gr.Interface(
    fn=detect,
    inputs=[gr.Image(type="pil", image_mode="RGB", label="Ảnh đầu vào"),
            gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Ngưỡng tin cậy")],
    outputs=[gr.Image(label="Kết quả"), gr.Textbox(label="Thống kê")],
    title="Phát hiện đeo khẩu trang",
    description="Khung xanh: đeo khẩu trang đúng. Khung đỏ: không đeo hoặc đeo sai.",
    submit_btn="Dò tìm",
    clear_btn="Xóa",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
