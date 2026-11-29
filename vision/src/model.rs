use anyhow::Result;
use burn::{
    module::Module,
    tensor::Tensor,
    train::{InferenceStep, RegressionOutput, TrainOutput, TrainStep},
};
use yolox_burn::model::{weights::YoloxTiny, yolox::Yolox};

use crate::batcher::DetectionBatch;

pub const IMAGE_SIZE: usize = 640;
pub const STRIDES: [usize; 3] = [8, 16, 32];
pub const NUM_CLASSES: usize = 4;
pub const NUM_ANCHORS: usize =
    (IMAGE_SIZE / 8).pow(2) + (IMAGE_SIZE / 16).pow(2) + (IMAGE_SIZE / 32).pow(2);
const YOLOX_NUM_CLASSES: usize = 80;
// COCO channels initialize cup, dining table, bowl, and person, respectively.
const CLASSIFICATION_CHANNELS: [usize; NUM_CLASSES] = [41, 60, 45, 0];
const BOX_LOSS_WEIGHT: f32 = 5.0;

#[derive(Module, Debug)]
pub struct DetectionModel {
    detector: Yolox,
}

impl DetectionModel {
    pub fn new(device: &burn::tensor::Device) -> Self {
        Self {
            detector: Yolox::yolox_tiny(YOLOX_NUM_CLASSES, device),
        }
    }

    pub fn pretrained(device: &burn::tensor::Device) -> Result<Self> {
        Ok(Self {
            detector: Yolox::yolox_tiny_pretrained(YoloxTiny::Coco, device)?,
        })
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<3> {
        self.detector.forward(images)
    }
}

impl TrainStep for DetectionModel {
    type Input = DetectionBatch;
    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> TrainOutput<Self::Output> {
        let output = self.forward(item.images.clone());
        let loss = detection_loss(output.clone(), &item);
        let predictions = training_predictions(output);
        let targets = training_targets(&item);
        let metric_output = RegressionOutput::new(
            loss.clone(),
            predictions.flatten(1, 2),
            targets.flatten(1, 2),
        );

        TrainOutput::new(self, loss.backward(), metric_output)
    }
}

impl InferenceStep for DetectionModel {
    type Input = DetectionBatch;
    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> Self::Output {
        let output = self.forward(item.images.clone());
        let loss = detection_loss(output.clone(), &item);
        RegressionOutput::new(
            loss,
            training_predictions(output).flatten(1, 2),
            training_targets(&item).flatten(1, 2),
        )
    }
}

fn detection_loss(output: Tensor<3>, batch: &DetectionBatch) -> Tensor<1> {
    let [batch_size, anchor_count, _] = output.dims();
    let objectness = output.clone().slice([0..batch_size, 0..anchor_count, 4..5]);
    let class_scores = selected_class_scores(output.clone());
    let predicted_boxes = output.slice([0..batch_size, 0..anchor_count, 0..4]);

    let positives = batch.objectness.clone().sum();
    let negatives = positives
        .clone()
        .neg()
        .add_scalar((batch_size * anchor_count) as f32);
    let safe_objectness = objectness.clamp(1e-6, 1.0 - 1e-6);
    let inverse_objectness = safe_objectness.clone().neg().add_scalar(1.0);
    let positive_objectness_loss = (batch.objectness.clone() * safe_objectness.log().neg())
        .sum()
        .div(positives.clone().add_scalar(1e-6));
    let negative_objectness_loss = (batch.objectness.clone().neg().add_scalar(1.0)
        * inverse_objectness.log().neg())
    .sum()
    .div(negatives.add_scalar(1e-6));
    let objectness_loss = (positive_objectness_loss + negative_objectness_loss).mul_scalar(0.5);

    let safe_classes = class_scores.clamp(1e-6, 1.0 - 1e-6);
    let inverse_classes = safe_classes.clone().neg().add_scalar(1.0);
    let class_loss = ((batch.classes.clone() * safe_classes.log().neg()
        + batch.classes.clone().neg().add_scalar(1.0) * inverse_classes.log().neg())
        * batch.objectness.clone())
    .sum()
    .div(positives.clone().add_scalar(1e-6));

    let box_loss = ((predicted_boxes - batch.boxes.clone())
        .mul_scalar(1.0 / IMAGE_SIZE as f32)
        .powi_scalar(2)
        * batch.objectness.clone())
    .sum()
    .div(positives.add_scalar(1e-6));

    objectness_loss + class_loss + box_loss.mul_scalar(BOX_LOSS_WEIGHT)
}

pub(crate) fn selected_class_scores(output: Tensor<3>) -> Tensor<3> {
    let [batch_size, anchor_count, _] = output.dims();
    Tensor::cat(
        CLASSIFICATION_CHANNELS
            .into_iter()
            .map(|channel| {
                output
                    .clone()
                    .slice([0..batch_size, 0..anchor_count, 5 + channel..6 + channel])
            })
            .collect(),
        2,
    )
}

fn training_predictions(output: Tensor<3>) -> Tensor<3> {
    let [batch_size, anchor_count, _] = output.dims();
    Tensor::cat(
        vec![
            output.clone().slice([0..batch_size, 0..anchor_count, 4..5]),
            output.clone().slice([0..batch_size, 0..anchor_count, 0..4]),
            selected_class_scores(output),
        ],
        2,
    )
}

fn training_targets(batch: &DetectionBatch) -> Tensor<3> {
    Tensor::cat(
        vec![
            batch.objectness.clone(),
            batch.boxes.clone(),
            batch.classes.clone(),
        ],
        2,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn yolox_tiny_emits_the_expected_anchor_tensor() {
        let device = Device::flex();
        let model = DetectionModel::new(&device);
        let input = Tensor::zeros([1, 3, 64, 64], &device);
        let output = model.forward(input);

        assert_eq!(output.dims(), [1, 84, 5 + YOLOX_NUM_CLASSES]);
    }

    #[test]
    fn yolox_training_step_produces_a_finite_loss() {
        let device = Device::flex().autodiff();
        let model = DetectionModel::new(&device);
        let mut objectness = vec![0.0; 84];
        objectness[20] = 1.0;
        let mut boxes = vec![0.0; 84 * 4];
        boxes[20 * 4..20 * 4 + 4].copy_from_slice(&[24.0, 24.0, 20.0, 16.0]);
        let mut classes = vec![0.0; 84 * NUM_CLASSES];
        classes[20 * NUM_CLASSES + 2] = 1.0;
        let batch = DetectionBatch {
            images: Tensor::zeros([1, 3, 64, 64], &device),
            objectness: Tensor::from_data(TensorData::new(objectness, [1, 84, 1]), &device),
            boxes: Tensor::from_data(TensorData::new(boxes, [1, 84, 4]), &device),
            classes: Tensor::from_data(TensorData::new(classes, [1, 84, NUM_CLASSES]), &device),
        };
        let output = <DetectionModel as TrainStep>::step(&model, batch);
        let loss = output.item.loss.into_data().try_into_vec::<f32>().unwrap()[0];

        assert!(loss.is_finite());
    }
}
