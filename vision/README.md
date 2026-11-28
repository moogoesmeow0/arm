# Vision

This crate provides an initial Burn-based object detector for Open Images
bounding-box annotations. Its four fixed categories are cup, plate, bowl, and
human face. The same `detect_frame` API can be called for frames from either a
static base camera or an end-effector camera; camera capture and calibration are
not included.

## Dataset

Use the Open Images bounding-box annotations and class descriptions, and download
the corresponding JPEG images into one directory. The CSV files are expected to
be the standard Open Images files:

- bounding-box CSV with `ImageID`, `LabelName`, `XMin`, `XMax`, `YMin`, `YMax`
- class descriptions CSV with `LabelName`, `DisplayName`

The loader maps Open Images `Coffee cup` to the detector's `cup` category and
uses the `Plate`, `Bowl`, and `Human face` entries. The
annotation CSV should contain rows for all annotated classes so images without
one of the four target labels can act as negative samples. Dataset acquisition
is intentionally manual; check the current Open Images terms and image licenses
before training or redistribution.

## Train and run

From the workspace root:

```sh
cargo run -p vision -- train /data/open-images/train \
  /data/open-images/annotations-bbox.csv \
  /data/open-images/class-descriptions.csv \
  vision-model 10 5000

cargo run -p vision -- detect /path/to/frame.jpg vision-model
```

The default training values are 10 epochs and at most 5,000 image IDs. Training
uses an 80/20 train/validation split, Burn's data loader and supervised learner,
and saves a Burnpack checkpoint at the supplied path. Training logs and learner
checkpoints are saved in a sibling `.training` directory. `detect_frame` accepts a decoded
`image::DynamicImage` and returns pixel-coordinate boxes and confidence scores,
so a camera adapter can pass frames directly without using the CLI.

## Scope and limitations

This is a small baseline, not a production or safety-rated detector. It predicts
at most one box per category per frame, resizes images without preserving aspect
ratio, and has no non-maximum suppression. Train/validate it on representative
camera views and add safety-reviewed perception and motion
controls before any physical feeding use. Face images are sensitive; keep data
and checkpoints under appropriate access controls.
