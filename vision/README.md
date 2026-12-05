# Vision

This crate fine-tunes the Burn YOLOX-Tiny detector for cup, plate, bowl, and
human-face detection from Open Images bounding boxes. It keeps all annotated
instances in each image and letterboxes inputs to 640x640, preserving object
geometry. The same `detect_frame` API can be used with decoded frames from the
base or end-effector camera; camera capture and calibration are not included.

## Dataset

The loader expects the standard Open Images files:

- JPEGs named `{ImageID}.jpg` in one image directory
- a bounding-box CSV with `ImageID`, `LabelName`, `XMin`, `XMax`, `YMin`, and `YMax`
- a class descriptions CSV with `LabelName` and `DisplayName`

The detector maps Open Images `Coffee cup`, `Plate`, `Bowl`, and `Human face`
to its four output categories. Include rows for all annotated classes so images
without these target labels are treated as negatives. Dataset acquisition is
manual; review Open Images terms and image licenses before training or
redistribution.

## Train and run

From the workspace root:

```sh
cargo run --release -p vision -- train \
  /data/open-images/train \
  /data/open-images/annotations-bbox.csv \
  /data/open-images/class-descriptions.csv \
  vision-yolox-tiny.bpk 20 10000

cargo run --release -p vision -- detect \
  /path/to/frame.jpg vision-yolox-tiny.bpk /path/to/frame-detections.png 0.5

cargo run --release -p vision -- evaluate \
  /data/open-images/train \
  /data/open-images/annotations-bbox.csv \
  /data/open-images/class-descriptions.csv \
  vision-yolox-tiny.bpk 10000 1000
```

Training downloads the Apache-2.0 COCO-pretrained YOLOX-Tiny weights on first
use, then fine-tunes the full model with a fixed 640x640 input and batch size 4.
The pretrained 80-class output head is retained; four of its class channels
(cup, dining-table initialized for plate, bowl, and person initialized for
face) are fine-tuned for the requested categories. The remaining channels are
ignored at inference. The selected output channels are an initialization, not
the final class definitions.

YOLOX uses three feature-map strides (8, 16, and 32), center/size regression,
objectness and class losses, and class-wise non-maximum suppression. This crate
uses prediction-dependent SimOTA matching, IoU-based box regression, and
objectness/classification binary cross-entropy losses. SimOTA matching is
computed on the host from detached predictions, so training time should be
measured on the target device. Checkpoints from the previous custom detector
are not compatible. Training logs and checkpoints are saved in a sibling
`.training` directory; held-out precision, recall, and mean IoU are printed after training. Detection saves an
annotated image to `<input-stem>-detections.png` by default; pass an output path
to choose another location. The confidence threshold defaults to `0.5` and may
be supplied as the first optional argument to preserve the earlier CLI syntax.
`evaluate` reloads the deterministic 80/20 split, reports train and held-out
metrics per class at several confidence thresholds, and computes AP50 with
predictions retained down to confidence `0.01`. By default it evaluates a
seeded sample of up to 1,000 images from each split; the last argument adjusts
that sample size. The held-out split is useful for diagnostics but is not a
substitute for an independent test set.

## Scope and limitations

This is a research baseline, not a production or safety-rated detector. Validate
it on held-out images from the actual camera viewpoints and tune confidence
thresholds using precision/recall. Add safety-reviewed perception and motion
controls before any physical feeding use. Face images are sensitive; keep data
and checkpoints under appropriate access controls.
