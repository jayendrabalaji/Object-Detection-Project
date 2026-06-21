import os
import time
import urllib.request
import cv2
import numpy as np
import requests

MODEL_CFG_URL = 'https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg'
MODEL_WEIGHTS_URL = 'https://pjreddie.com/media/files/yolov3-tiny.weights'
NAMES_URL = 'https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names'
MODEL_CFG = 'models/yolov3-tiny.cfg'
MODEL_WEIGHTS = 'models/yolov3-tiny.weights'
NAMES_FILE = 'models/coco.names'

CLASSES = [
    'person', 'bicycle', 'car', 'motorbike', 'aeroplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'sofa', 'pottedplant', 'bed', 'diningtable', 'toilet', 'tvmonitor', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

MAPPING = {
    'person': 'human',
    'dog': 'animal',
    'cat': 'animal',
    'cow': 'animal',
    'horse': 'animal',
    'sheep': 'animal',
    'bird': 'animal',
    'elephant': 'animal',
    'bear': 'animal',
    'zebra': 'animal',
    'giraffe': 'animal',
}


def get_category(label):
    return MAPPING.get(label, 'other')


def download_file(url, target):
    headers = {'User-Agent': 'Mozilla/5.0'}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(target, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)


def ensure_model():
    os.makedirs('models', exist_ok=True)
    if not os.path.exists(MODEL_CFG):
        download_file(MODEL_CFG_URL, MODEL_CFG)
    if not os.path.exists(MODEL_WEIGHTS):
        download_file(MODEL_WEIGHTS_URL, MODEL_WEIGHTS)
    if not os.path.exists(NAMES_FILE):
        download_file(NAMES_URL, NAMES_FILE)


def is_valid_frame(frame):
    if frame is None or frame.size == 0:
        return False
    if frame.ndim != 3 or frame.shape[2] != 3:
        return False
    if np.std(frame) < 2.0:
        return False
    return True


def capture_once(output='outputs/capture.jpg', conf_thresh=0.5):
    ensure_model()
    os.makedirs('outputs', exist_ok=True)
    net = cv2.dnn.readNetFromDarknet(MODEL_CFG, MODEL_WEIGHTS)
    output_layers = net.getUnconnectedOutLayersNames()
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    resolutions = [(1280, 720), (1024, 576), (960, 540), (640, 480), (0, 0)]
    cap = None
    for idx in range(4):
        for backend in backends:
            for width, height in resolutions:
                temp = cv2.VideoCapture(idx, backend)
                if not temp.isOpened():
                    temp.release()
                    continue
                time.sleep(0.3)
                if width > 0 and height > 0:
                    temp.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    temp.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                temp.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if hasattr(cv2, 'CAP_PROP_AUTOFOCUS'):
                    temp.set(cv2.CAP_PROP_AUTOFOCUS, 1)
                valid = False
                for _ in range(8):
                    ret, frame = temp.read()
                    if ret and is_valid_frame(frame):
                        valid = True
                        break
                if valid:
                    actual_w = int(temp.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(temp.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(f'Camera opened on index {idx} backend {backend} @ {actual_w}x{actual_h} codec=default')
                    cap = temp
                    break
                temp.release()
            if cap is not None:
                break
        if cap is not None:
            break
    if cap is None or not cap.isOpened():
        print('Cannot open camera on indices 0-3 with available backends')
        return
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None or frame.size == 0:
        print('Failed to capture frame from camera')
        return
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (416, 416)), 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    class_ids = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence > conf_thresh:
                center_x = int(detection[0] * w)
                center_y = int(detection[1] * h)
                width = int(detection[2] * w)
                height = int(detection[3] * h)
                left = int(center_x - width / 2)
                top = int(center_y - height / 2)
                class_ids.append(class_id)
                confidences.append(confidence)
                boxes.append([left, top, width, height])
    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, 0.4)
    count = {'human': 0, 'animal': 0, 'other': 0}
    if len(indices) > 0:
        for i in indices.flatten():
            left, top, width, height = boxes[i]
            right = left + width
            bottom = top + height
            label = CLASSES[class_ids[i]] if class_ids[i] < len(CLASSES) else str(class_ids[i])
            category = get_category(label)
            count[category] += 1
            text = f'{category}:{confidences[i]:.2f}'
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, text, (left, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if count['human'] > 0 and count['animal'] > 0:
        result_text = 'It is human and animal'
    elif count['human'] > 0:
        result_text = 'It is human'
    elif count['animal'] > 0:
        result_text = 'It is animal'
    elif count['other'] > 0:
        result_text = 'It is other object'
    else:
        result_text = 'No human or animal detected'
    cv2.putText(frame, result_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(output, frame)
    print('Saved capture to', output)
    print(result_text)


if __name__ == '__main__':
    capture_once()
