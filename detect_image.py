"""
YOLO 目标检测最小 Demo —— 检测一张图片
==============================================
用法:
    python detect_image.py                      # 使用内置示例图 bus.jpg
    python detect_image.py cat.jpg              # 检测你自己的图片
    python detect_image.py --model yolov11n.pt --conf 0.4 --img my.jpg

说明:
    - 首次运行会自动下载预训练权重 yolov8n.pt（约 6MB）
    - 检测完成后会在当前目录生成 result.jpg（标注了框的结果图）
"""
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO 图片目标检测 Demo")
    parser.add_argument("image", nargs="?", default="", help="要检测的图片路径（留空则用内置示例图）")
    parser.add_argument("--model", default="yolov8n.pt", help="模型权重，如 yolov8n.pt / yolov11n.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值（低于此值的目标被过滤）")
    args = parser.parse_args()

    # 第 1 步：加载模型。后缀 n = nano（最小最快），首次运行自动下载权重
    print(f"[1/3] 加载模型 {args.model} ...")
    model = YOLO(args.model)

    # 第 2 步：确定输入图片
    img = args.image
    if not img:
        from ultralytics.utils import ASSETS
        img = str(ASSETS / "bus.jpg")
        print("[提示] 未指定图片，使用内置示例图 bus.jpg")

    # 第 3 步：推理。model() 直接接收图片路径，内部完成预处理 -> 网络前向 -> 后处理
    print(f"[2/3] 对 {img} 执行推理（conf={args.conf}）...")
    results = model(img, conf=args.conf)

    # 第 4 步：打印并保存结果
    print("[3/3] 检测结果：")
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])          # 类别编号
            conf = float(box.conf[0])         # 置信度
            xyxy = box.xyxy[0].tolist()       # 框坐标 [x1, y1, x2, y2]
            name = r.names[cls_id]            # 类别名称
            print(f"  - {name:<15} 置信度={conf:.2f}  框={[round(v, 1) for v in xyxy]}")

        save_path = r.save(filename="result.jpg")
        print(f"\n标注结果已保存到: {save_path}")


if __name__ == "__main__":
    main()
