use burn::{
    data::dataloader::batcher::Batcher,
    tensor::{Device, Tensor, TensorData},
};

use crate::{DetectionSample, IMAGE_SIZE, OUTPUT_SIZE};

#[derive(Clone, Debug)]
pub struct DetectionBatch {
    pub(crate) images: Tensor<4>,
    pub(crate) targets: Tensor<2>,
}

#[derive(Clone, Debug, Default)]
pub struct DetectionBatcher;

impl Batcher<DetectionSample, DetectionBatch> for DetectionBatcher {
    fn batch(&self, samples: Vec<DetectionSample>, device: &Device) -> DetectionBatch {
        let batch_size = samples.len();
        let mut images = Vec::with_capacity(batch_size * 3 * IMAGE_SIZE * IMAGE_SIZE);
        let mut targets = Vec::with_capacity(batch_size * OUTPUT_SIZE);

        for sample in samples {
            images.extend(sample.image);
            targets.extend_from_slice(&sample.target);
        }

        DetectionBatch {
            images: Tensor::from_data(
                TensorData::new(images, [batch_size, 3, IMAGE_SIZE, IMAGE_SIZE]),
                device,
            ),
            targets: Tensor::from_data(TensorData::new(targets, [batch_size, OUTPUT_SIZE]), device),
        }
    }
}
