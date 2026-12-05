use burn::{
    data::dataloader::batcher::Batcher,
    tensor::{Device, Tensor, TensorData},
};

use crate::{DetectionSample, IMAGE_SIZE, dataset::LabeledBox};

#[derive(Clone, Debug)]
pub struct DetectionBatch {
    pub(crate) images: Tensor<4>,
    pub(crate) targets: Vec<Vec<LabeledBox>>,
}

#[derive(Clone, Debug, Default)]
pub struct DetectionBatcher;

impl Batcher<DetectionSample, DetectionBatch> for DetectionBatcher {
    fn batch(&self, samples: Vec<DetectionSample>, device: &Device) -> DetectionBatch {
        let batch_size = samples.len();
        let mut images = Vec::with_capacity(batch_size * 3 * IMAGE_SIZE * IMAGE_SIZE);
        let mut targets = Vec::with_capacity(batch_size);

        for sample in samples {
            images.extend(sample.image);
            targets.push(sample.boxes);
        }

        DetectionBatch {
            images: Tensor::from_data(
                TensorData::new(images, [batch_size, 3, IMAGE_SIZE, IMAGE_SIZE]),
                device,
            ),
            targets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoundingBox, ItemClass};

    fn sample() -> DetectionSample {
        DetectionSample {
            image: vec![0.0; 3 * IMAGE_SIZE * IMAGE_SIZE],
            boxes: vec![
                LabeledBox {
                    class: ItemClass::Cup,
                    bounding_box: BoundingBox {
                        x_min: 40.0,
                        y_min: 50.0,
                        x_max: 120.0,
                        y_max: 150.0,
                    },
                },
                LabeledBox {
                    class: ItemClass::Cup,
                    bounding_box: BoundingBox {
                        x_min: 400.0,
                        y_min: 350.0,
                        x_max: 550.0,
                        y_max: 550.0,
                    },
                },
            ],
        }
    }

    #[test]
    fn batcher_preserves_all_boxes_for_dynamic_assignment() {
        let batch = DetectionBatcher.batch(vec![sample()], &Device::flex());
        assert_eq!(batch.targets[0].len(), 2);
        assert!(
            batch.targets[0]
                .iter()
                .all(|target| target.class == ItemClass::Cup)
        );
    }
}
