use std::{fs, path::Path};

use anyhow::{Context, Result, bail};
use burn::{
    data::dataloader::DataLoaderBuilder,
    lr_scheduler::constant::ConstantLr,
    module::Module,
    optim::AdamConfig,
    tensor::{Device, Tensor, TensorData},
    train::{Learner, SupervisedTraining, metric::LossMetric},
};
use image::DynamicImage;

use crate::{
    BoundingBox, Detection, DetectionBatcher, DetectionModel, IMAGE_SIZE, ItemClass,
    OpenImagesDataset, dataset::image_tensor_data,
};

const BATCH_SIZE: usize = 16;
const LEARNING_RATE: f64 = 0.001;

pub fn train_open_images(
    dataset: &OpenImagesDataset,
    epochs: usize,
    checkpoint_path: impl AsRef<Path>,
) -> Result<()> {
    if epochs == 0 {
        bail!("epochs must be greater than zero");
    }
    let (training_data, validation_data) = dataset.train_validation_split()?;
    let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice).autodiff();
    let batcher = DetectionBatcher;
    let training_loader = DataLoaderBuilder::new(batcher.clone())
        .batch_size(BATCH_SIZE)
        .shuffle(42)
        .num_workers(2)
        .set_device(device.clone())
        .build(training_data);
    let validation_loader = DataLoaderBuilder::new(batcher)
        .batch_size(BATCH_SIZE)
        .num_workers(2)
        .set_device(device.clone())
        .build(validation_data);
    let model = DetectionModel::new(&device);
    let learner = Learner::new(
        model,
        AdamConfig::new().init(),
        ConstantLr::new(LEARNING_RATE),
    );
    let checkpoint_path = checkpoint_path.as_ref();
    let training_directory = checkpoint_path.with_extension("training");
    fs::create_dir_all(&training_directory).with_context(|| {
        format!(
            "failed to create training directory {}",
            training_directory.display()
        )
    })?;

    let result = SupervisedTraining::new(&training_directory, training_loader, validation_loader)
        .num_epochs(epochs)
        .with_default_checkpointers()
        .with_application_logger(None)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .summary()
        .launch(learner);

    result
        .model
        .save_file(checkpoint_path)
        .with_context(|| format!("failed to save checkpoint {}", checkpoint_path.display()))?;
    Ok(())
}

pub fn detect_frame(
    model: &DetectionModel,
    frame: &DynamicImage,
    confidence_threshold: f32,
) -> Result<Vec<Detection>> {
    if !(0.0..=1.0).contains(&confidence_threshold) {
        bail!("confidence_threshold must be between 0 and 1");
    }
    let (width, height) = (frame.width(), frame.height());
    let device = model
        .devices()
        .into_iter()
        .next()
        .context("model has no device")?;
    let input = Tensor::from_data(
        TensorData::new(image_tensor_data(frame), [1, 3, IMAGE_SIZE, IMAGE_SIZE]),
        &device,
    );
    let output = model
        .forward(input)
        .into_data()
        .try_into_vec_as::<f32>()
        .map_err(|error| anyhow::anyhow!("could not decode model output: {error:?}"))?;
    let mut detections = Vec::new();

    for class in [
        ItemClass::Cup,
        ItemClass::Plate,
        ItemClass::Bowl,
        ItemClass::Face,
    ] {
        let offset = class.index() * 5;
        let confidence = output[offset];
        if confidence < confidence_threshold {
            continue;
        }
        let center_x = output[offset + 1].clamp(0.0, 1.0);
        let center_y = output[offset + 2].clamp(0.0, 1.0);
        let box_width = output[offset + 3].clamp(0.0, 1.0);
        let box_height = output[offset + 4].clamp(0.0, 1.0);
        let x_min = (center_x - box_width * 0.5).clamp(0.0, 1.0);
        let y_min = (center_y - box_height * 0.5).clamp(0.0, 1.0);
        let x_max = (center_x + box_width * 0.5).clamp(0.0, 1.0);
        let y_max = (center_y + box_height * 0.5).clamp(0.0, 1.0);
        if x_min >= x_max || y_min >= y_max {
            continue;
        }
        detections.push(Detection {
            class,
            confidence,
            bounding_box: BoundingBox {
                x_min: x_min * width as f32,
                y_min: y_min * height as f32,
                x_max: x_max * width as f32,
                y_max: y_max * height as f32,
            },
        });
    }
    Ok(detections)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OUTPUT_SIZE, dataset::ImageRecord};
    use std::{fs, time::SystemTime};

    #[test]
    fn model_returns_four_per_class_boxes() {
        let device = Device::flex().autodiff();
        let model = DetectionModel::new(&device);
        let input = Tensor::zeros([1, 3, IMAGE_SIZE, IMAGE_SIZE], &device);
        let output = model.forward(input);
        assert_eq!(output.dims(), [1, crate::OUTPUT_SIZE]);
    }

    #[test]
    fn training_checkpoint_can_be_loaded_for_frame_inference() {
        let directory = std::env::temp_dir().join(format!(
            "vision-training-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&directory).unwrap();
        let image_paths = [
            directory.join("sample-a.png"),
            directory.join("sample-b.png"),
        ];
        for path in &image_paths {
            image::RgbImage::from_pixel(16, 16, image::Rgb([128, 64, 32]))
                .save(path)
                .unwrap();
        }

        let mut target = [0.0; OUTPUT_SIZE];
        BoundingBox {
            x_min: 0.2,
            y_min: 0.2,
            x_max: 0.8,
            y_max: 0.8,
        }
        .to_model_target(&mut target, ItemClass::Cup);
        let dataset = OpenImagesDataset {
            samples: image_paths
                .iter()
                .map(|path| ImageRecord {
                    image_path: path.clone(),
                    target,
                })
                .collect(),
        };
        let checkpoint = directory.join("detector.bpk");
        train_open_images(&dataset, 1, &checkpoint).unwrap();

        let device = Device::flex();
        let model = DetectionModel::new(&device)
            .try_load_file(&checkpoint)
            .unwrap();
        let frame = image::open(&image_paths[0]).unwrap();
        assert!(!detect_frame(&model, &frame, 0.0).unwrap().is_empty());

        fs::remove_dir_all(directory).unwrap();
    }
}
