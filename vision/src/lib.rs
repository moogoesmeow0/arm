mod batcher;
mod dataset;
mod model;
mod simota;
mod training;

pub use batcher::{DetectionBatch, DetectionBatcher};
pub use dataset::{
    ALL_CLASSES, BoundingBox, Detection, DetectionSample, ItemClass, OpenImagesDataset,
};
pub use model::{DetectionModel, IMAGE_SIZE, NUM_ANCHORS, NUM_CLASSES, STRIDES};
pub use training::{annotate_frame, detect_frame, evaluate_open_images, train_open_images};
