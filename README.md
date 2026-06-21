# Object Detection: Fruits, Humans, Animals, and Other Items

This project provides a minimal Python scaffold to run object detection using Ultralytics YOLOv8. It includes an inference script and a sample runner. Use a pre-trained model for quick testing or prepare a COCO-format dataset to train custom classes (fruits, humans, animals, others).

Quick start

1. Create and activate a Python environment (recommended).

```bash
python -m venv venv
venv\Scripts\activate
pip install -r "requirements.txt"
```

2. Run detection on an image:

```bash
python detect.py --source path/to/image.jpg --output outputs
```

3. Try the sample runner which downloads a test image and runs detection:

```bash
python sample_run.py
```

Training notes

- To train a custom detector for specific fruit categories, animals, and other items, prepare a dataset in COCO or YOLOv8 YAML format and follow Ultralytics training docs. Replace `model='yolov8n.pt'` with your custom weights when training is complete.

Files

- `detect.py`: inference script using the Ultralytics API.
- `sample_run.py`: downloads a sample image and runs `detect.py`.
- `requirements.txt`: Python dependencies.

Training

To train a custom model on your own dataset, prepare the dataset in the layout described in `data/README.md` and update `data/dataset.yaml` if your paths differ or you need more classes.

Train with:

```bash
python train.py --data data/dataset.yaml --model yolov8n.pt --epochs 50
```

Replace `--model` with your starting weights or a custom `best.pt` after a prior training run.

Next steps

- Do you want me to add a dataset template (labels/images), a training script, or auto-download a pre-trained weights file? Reply with which you prefer.
You can now scaffold a minimal dataset and filter classes at inference time.

Scaffold dataset

```bash
python create_dataset_skeleton.py
```

This will create `data/train` and `data/val` with example images and YOLO-format labels.

Run detection on only specific classes (by name or id):

```bash
python detect.py --source sample.jpg --classes person,animal
# or by ids
python detect.py --source sample.jpg --classes 1,2
```

Project is ready — let me know if you want model evaluation scripts, CI, or dataset upload helpers.

Webcam demo (lightweight)

If your system blocks heavy compiled packages, you can try the lightweight OpenCV DNN MobileNet-SSD demo added (`webcam_demo.py`) which detects people and some animals without `torch`:

Live demo:
```bash
venv\Scripts\python.exe webcam_demo.py
```

Single-frame capture (headless):
```bash
venv\Scripts\python.exe webcam_capture_once.py
```

Notes:
- This model doesn't detect fruits specifically; for full YOLOv8 detection use `detect.py` after resolving the system policy blocking compiled DLLs.