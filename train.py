"""
YOLO 自定义数据集训练模板
==============================================
数据集需整理成 YOLO 格式，目录结构如下:

    dataset/
    ├── data.yaml            # 数据集描述文件
    ├── images/
    │   ├── train/           # 训练图片
    │   └── val/             # 验证图片
    └── labels/
        ├── train/           # 每张图对应的 .txt 标注（同文件名）
        └── val/

data.yaml 内容示例:

    path: dataset            # 数据集根目录
    train: images/train
    val: images/val
    names:                   # 类别列表（下标从 0 开始）
      0: person
      1: car

每张图的 .txt 标注格式（每行一个目标）:
    class_id  cx  cy  w  h   # 均为相对坐标（0~1），cx/cy 是框中心
    0 0.5123 0.4567 0.1234 0.2345

用法:
    python train.py --data dataset/data.yaml --epochs 50
"""
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO 自定义数据集训练模板")
    parser.add_argument("--data", default="dataset/data.yaml", help="data.yaml 路径")
    parser.add_argument("--model", default="yolov8n.pt", help="预训练权重（迁移学习起点）")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批大小（显存不足可调小）")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )

    print("训练完成！最佳权重位于: runs/detect/train/weights/best.pt")


if __name__ == "__main__":
    main()
