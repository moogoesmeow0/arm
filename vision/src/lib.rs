mod batcher;
mod dataset;
mod model;
mod training;

pub use batcher::{DetectionBatch, DetectionBatcher};
pub use dataset::{
    ALL_CLASSES, BoundingBox, Detection, DetectionSample, ItemClass, OpenImagesDataset,
};
pub use model::{DetectionModel, IMAGE_SIZE, OUTPUT_SIZE};
pub use training::{detect_frame, train_open_images};
