Dataset layout and labeling (YOLO format)

Place your images and labels under the following structure:

```
data/
  train/
    images/
    labels/
  val/
    images/
    labels/
```

- For each image `name.jpg` there must be a label file `name.txt` in the same split's `labels/` folder.
- Each label file uses YOLO format: one object per line:

  class_id x_center y_center width height

  where coordinates are normalized (0..1) relative to the image size.

- `class_id` must match the index in `dataset.yaml` `names` (0..nc-1).

Example label line for a single `person` centered in the image:

```
1 0.5 0.5 0.6 0.8
```

Use tools like LabelImg (YOLO mode) or Roboflow to create annotations.
