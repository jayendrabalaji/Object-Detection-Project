import argparse
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description='Train a YOLOv8 model on your dataset')
    p.add_argument('--data', default='data/dataset.yaml', help='Path to dataset YAML')
    p.add_argument('--model', default='yolov8n.pt', help='Pretrained model or weights to start from')
    p.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    p.add_argument('--batch', type=int, default=16, help='Batch size')
    p.add_argument('--imgsz', type=int, default=640, help='Image size')
    p.add_argument('--device', default=None, help="Device to use, e.g. 'cpu' or '0' for GPU")
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == '__main__':
    main()
