import argparse
import os
from ultralytics import YOLO
import cv2
import numpy as np


def draw_boxes(image, boxes, class_ids, scores, names):
    for (x1, y1, x2, y2), cid, score in zip(boxes, class_ids, scores):
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        label = f"{names.get(int(cid), str(cid))}: {score:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return image


def run(source, model_path='yolov8n.pt', conf=0.25, out_dir='outputs', device=None, classes=None):
    os.makedirs(out_dir, exist_ok=True)
    model = YOLO(model_path)
    # device: e.g. 'cpu' or '0' for GPU
    predict_kwargs = {'source': source, 'conf': conf}
    if device:
        predict_kwargs['device'] = device
    results = model.predict(**predict_kwargs)
    res0 = results[0]
    names = model.names if hasattr(model, 'names') else {}

    # Extract boxes, class ids, and scores
    boxes = []
    class_ids = []
    scores = []
    if hasattr(res0, 'boxes') and res0.boxes is not None:
        for b in res0.boxes:
            xyxy = b.xyxy.tolist()[0]
            boxes.append(xyxy)
            class_ids.append(int(b.cls.tolist()[0]))
            scores.append(float(b.conf.tolist()[0]))

    # If classes filter provided, convert names to ids and filter
    if classes:
        allowed = set()
        for token in str(classes).split(','):
            token = token.strip()
            if token == '':
                continue
            # try int
            try:
                allowed.add(int(token))
                continue
            except Exception:
                pass
            # try name -> id (case-insensitive)
            for cid, cname in (names.items() if isinstance(names, dict) else enumerate(names)):
                if str(cname).lower() == token.lower():
                    allowed.add(int(cid))
                    break

        # apply filter
        fboxes, fclass_ids, fscores = [], [], []
        for b, cid, s in zip(boxes, class_ids, scores):
            if cid in allowed:
                fboxes.append(b)
                fclass_ids.append(cid)
                fscores.append(s)
        boxes, class_ids, scores = fboxes, fclass_ids, fscores

    # Load source image if single image
    if os.path.isfile(source):
        img = cv2.imread(source)
        img = draw_boxes(img, boxes, class_ids, scores, names)
        out_path = os.path.join(out_dir, os.path.basename(source))
        cv2.imwrite(out_path, img)
        print(f"Saved annotated image to {out_path}")
    else:
        print("Output saved by Ultralytics in runs/ detect folder; check that location for videos/streams.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='Image/video file or folder or webcam (0)')
    p.add_argument('--model', default='yolov8n.pt', help='Model weights or name')
    p.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    p.add_argument('--output', default='outputs', help='Output directory for annotated images')
    p.add_argument('--device', default=None, help="Device: 'cpu' or GPU index like '0'")
    p.add_argument('--classes', default=None, help="Comma-separated class ids or names to keep (e.g. 'person,animal' or '0,2')")
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run(args.source, model_path=args.model, conf=args.conf, out_dir=args.output, device=args.device, classes=args.classes)
