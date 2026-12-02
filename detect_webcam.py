"""
YOLO 摄像头实时检测 Demo
==============================================
用法:
    python detect_webcam.py                    # 打开默认摄像头（编号 0）
    python detect_webcam.py --camera 1         # 指定摄像头
    python detect_webcam.py --model yolov11n.pt --conf 0.5

说明:
    - 画面上会实时画出检测框，按键盘 q 键退出
"""
import argparse

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO 摄像头实时检测 Demo")
    parser.add_argument("--model", default="yolov8n.pt", help="模型权重")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    args = parser.parse_args()

    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"无法打开摄像头（编号 {args.camera}），请检查摄像头是否可用")
        return

    print("实时检测中... 按 q 退出")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # verbose=False 关闭每帧的日志输出
        results = model(frame, conf=args.conf, verbose=False)

        # plot() 直接在画面上画出检测框和标签
        annotated = results[0].plot()

        cv2.imshow("YOLO 实时检测", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
