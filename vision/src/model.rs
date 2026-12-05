use anyhow::Result;
use burn::{
    module::Module,
    tensor::Tensor,
    train::{InferenceStep, RegressionOutput, TrainOutput, TrainStep},
};
use yolox_burn::model::{weights::YoloxTiny, yolox::Yolox};

use crate::batcher::DetectionBatch;
use crate::simota::{self, SimotaTargets};

pub const IMAGE_SIZE: usize = 640;
pub const STRIDES: [usize; 3] = [8, 16, 32];
pub const NUM_CLASSES: usize = 4;
pub const NUM_ANCHORS: usize =
    (IMAGE_SIZE / 8).pow(2) + (IMAGE_SIZE / 16).pow(2) + (IMAGE_SIZE / 32).pow(2);
const YOLOX_NUM_CLASSES: usize = 80;
// COCO channels initialize cup, dining table, bowl, and person, respectively.
pub(crate) const CLASSIFICATION_CHANNELS: [usize; NUM_CLASSES] = [41, 60, 45, 0];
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
        let targets = simota::build_targets(output.clone(), &item);
        let loss = detection_loss(output.clone(), &targets);
        let predictions = training_predictions(output);
        let metric_output = RegressionOutput::new(
            loss.clone(),
            predictions.flatten(1, 2),
            training_targets(&targets).flatten(1, 2),
        );

        TrainOutput::new(self, loss.backward(), metric_output)
    }
}

impl InferenceStep for DetectionModel {
    type Input = DetectionBatch;
    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> Self::Output {
        let output = self.forward(item.images.clone());
        let targets = simota::build_targets(output.clone(), &item);
        let loss = detection_loss(output.clone(), &targets);
        RegressionOutput::new(
            loss,
            training_predictions(output).flatten(1, 2),
            training_targets(&targets).flatten(1, 2),
        )
    }
}

fn detection_loss(output: Tensor<3>, targets: &SimotaTargets) -> Tensor<1> {
    let [batch_size, anchor_count, _] = output.dims();
    let objectness = output.clone().slice([0..batch_size, 0..anchor_count, 4..5]);
    let class_scores = selected_class_scores(output.clone());
    let predicted_boxes = output.slice([0..batch_size, 0..anchor_count, 0..4]);

    let positives = targets.objectness.clone().sum();
    let denominator = positives.clamp(1.0, f32::MAX);

    let safe_objectness = objectness.clamp(1e-6, 1.0 - 1e-6);
    let inverse_objectness = safe_objectness.clone().neg().add_scalar(1.0);
    let inverse_target = targets.objectness.clone().neg().add_scalar(1.0);
    let objectness_loss = (targets.objectness.clone() * safe_objectness.log().neg()
        + inverse_target.clone() * inverse_objectness.log().neg())
    .sum()
    .div(denominator.clone());

    let safe_classes = class_scores.clamp(1e-6, 1.0 - 1e-6);
    let inverse_classes = safe_classes.clone().neg().add_scalar(1.0);
    let class_loss = (targets.classes.clone() * safe_classes.log().neg()
        + targets.classes.clone().neg().add_scalar(1.0) * inverse_classes.log().neg())
        * targets.objectness.clone();
    let class_loss = class_loss.sum().div(denominator.clone());

    let box_iou = aligned_box_iou(predicted_boxes, targets.boxes.clone());
    let box_loss = (box_iou.powi_scalar(2).neg().add_scalar(1.0) * targets.objectness.clone())
        .sum()
        .div(denominator);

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

fn aligned_box_iou(predictions: Tensor<3>, targets: Tensor<3>) -> Tensor<3> {
    let [batch_size, anchor_count, _] = predictions.dims();
    let predicted_x = predictions
        .clone()
        .slice([0..batch_size, 0..anchor_count, 0..1]);
    let predicted_y = predictions
        .clone()
        .slice([0..batch_size, 0..anchor_count, 1..2]);
    let predicted_width = predictions
        .clone()
        .slice([0..batch_size, 0..anchor_count, 2..3]);
    let predicted_height = predictions.slice([0..batch_size, 0..anchor_count, 3..4]);
    let target_x = targets
        .clone()
        .slice([0..batch_size, 0..anchor_count, 0..1]);
    let target_y = targets
        .clone()
        .slice([0..batch_size, 0..anchor_count, 1..2]);
    let target_width = targets
        .clone()
        .slice([0..batch_size, 0..anchor_count, 2..3]);
    let target_height = targets.slice([0..batch_size, 0..anchor_count, 3..4]);

    let predicted_x_min = predicted_x.clone() - predicted_width.clone().mul_scalar(0.5);
    let predicted_y_min = predicted_y.clone() - predicted_height.clone().mul_scalar(0.5);
    let predicted_x_max = predicted_x + predicted_width.clone().mul_scalar(0.5);
    let predicted_y_max = predicted_y + predicted_height.clone().mul_scalar(0.5);
    let target_x_min = target_x.clone() - target_width.clone().mul_scalar(0.5);
    let target_y_min = target_y.clone() - target_height.clone().mul_scalar(0.5);
    let target_x_max = target_x + target_width.clone().mul_scalar(0.5);
    let target_y_max = target_y + target_height.clone().mul_scalar(0.5);
    let intersection_width = (predicted_x_max.min_pair(target_x_max)
        - predicted_x_min.max_pair(target_x_min))
    .clamp(0.0, IMAGE_SIZE as f32);
    let intersection_height = (predicted_y_max.min_pair(target_y_max)
        - predicted_y_min.max_pair(target_y_min))
    .clamp(0.0, IMAGE_SIZE as f32);
    let intersection = intersection_width * intersection_height;
    let predicted_area = predicted_width * predicted_height;
    let target_area = target_width * target_height;
    let union = (predicted_area + target_area - intersection.clone()).clamp(1e-6, f32::MAX);
    intersection / union
}

fn training_targets(targets: &SimotaTargets) -> Tensor<3> {
    Tensor::cat(
        vec![
            targets.objectness.clone(),
            targets.boxes.clone(),
            targets.classes.clone(),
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
        let batch = DetectionBatch {
            images: Tensor::zeros([1, 3, 64, 64], &device),
            targets: vec![vec![crate::dataset::LabeledBox {
                class: crate::ItemClass::Bowl,
                bounding_box: crate::BoundingBox {
                    x_min: 20.0,
                    y_min: 20.0,
                    x_max: 40.0,
                    y_max: 40.0,
                },
            }]],
        };
        let output = <DetectionModel as TrainStep>::step(&model, batch);
        let loss = output.item.loss.into_data().try_into_vec::<f32>().unwrap()[0];

        assert!(loss.is_finite());
    }

    #[test]
    fn aligned_iou_is_one_for_identical_boxes() {
        let device = Device::flex();
        let boxes = Tensor::from_data(
            TensorData::new(vec![24.0, 24.0, 20.0, 16.0], [1, 1, 4]),
            &device,
        );
        let iou = aligned_box_iou(boxes.clone(), boxes)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap()[0];

        assert!((iou - 1.0).abs() < 1e-6);
    }
}
