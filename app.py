"""
YOLO 目标检测 Web 平台
======================
功能：上传图片 → YOLO 检测 → 网页展示标注结果
运行：python app.py  然后浏览器访问 http://127.0.0.1:5000
"""
import base64
import io
import time

from flask import Flask, jsonify, render_template, request
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)

# 全局加载一次模型（避免每次请求重新加载，yolov8n.pt 首次会自动下载）
MODEL_PATH = "yolov8n.pt"
model = YOLO(MODEL_PATH)

# 允许上传的图片格式
ALLOWED_EXT = {"jpg", "jpeg", "png", "bmp", "webp"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    # 1. 校验上传
    if "image" not in request.files:
        return jsonify({"error": "未收到图片"}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "文件名为空"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "仅支持 jpg / jpeg / png / bmp / webp 格式"}), 400

    try:
        conf = float(request.form.get("conf", 0.25))
    except ValueError:
        conf = 0.25

    # 2. 读取图片字节流 → PIL Image → 送入模型
    img_bytes = file.read()
    try:
        img = Image.open(io.BytesIO(img_bytes))
    except Exception:
        return jsonify({"error": "无法解析图片，请确认文件未损坏"}), 400

    # 3. 推理
    t0 = time.time()
    results = model(img, conf=conf)
    elapsed = round(time.time() - t0, 2)

    r = results[0]

    # 4. 生成标注图（BGR → RGB → JPEG → base64）
    annotated_bgr = r.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    buf = io.BytesIO()
    Image.fromarray(annotated_rgb).save(buf, format="JPEG", quality=90)
    annotated_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # 5. 提取检测结果
    detections = []
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf_val = float(box.conf[0])
        xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]
        detections.append({
            "name": r.names[cls_id],
            "confidence": round(conf_val, 2),
            "box": xyxy,
        })
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    return jsonify({
        "annotated": annotated_b64,
        "detections": detections,
        "count": len(detections),
        "time": elapsed,
        "model": MODEL_PATH,
    })


if __name__ == "__main__":
    print(f"模型 {MODEL_PATH} 已就绪，访问 http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
