"""Create a minimal dataset skeleton with example images and labels.

This script downloads a sample image twice (train and val) and writes simple YOLO labels.
"""
import os
import shutil
from sample_run import download_image


def ensure_dirs():
    base = os.path.join('data')
    paths = [
        os.path.join(base, 'train', 'images'),
        os.path.join(base, 'train', 'labels'),
        os.path.join(base, 'val', 'images'),
        os.path.join(base, 'val', 'labels'),
    ]
    for p in paths:
        os.makedirs(p, exist_ok=True)
    return paths


def write_label(path, class_id=0):
    # simple centered box
    with open(path, 'w') as f:
        f.write(f"{class_id} 0.5 0.5 0.5 0.5\n")


def main():
    ensure_dirs()
    # download sample image
    train_img = download_image('https://ultralytics.com/images/zidane.jpg', target='data/train/images/sample_train.jpg')
    val_img = download_image('https://ultralytics.com/images/zidane.jpg', target='data/val/images/sample_val.jpg')
    # write label files (use class 1=person as example)
    write_label('data/train/labels/sample_train.txt', class_id=1)
    write_label('data/val/labels/sample_val.txt', class_id=1)
    print('Created dataset skeleton under data/ with example images and labels.')


if __name__ == '__main__':
    main()
