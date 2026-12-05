use burn::tensor::{Tensor, TensorData};

use crate::{
    BoundingBox, NUM_CLASSES, STRIDES, batcher::DetectionBatch, dataset::LabeledBox,
    model::CLASSIFICATION_CHANNELS,
};

const YOLOX_OUTPUT_CLASSES: usize = 80;
const YOLOX_OUTPUT_WIDTH: usize = 5 + YOLOX_OUTPUT_CLASSES;
const CENTER_RADIUS: f32 = 2.5;
const IOU_COST_WEIGHT: f32 = 3.0;
const OUTSIDE_COST: f32 = 100_000.0;
const EPSILON: f32 = 1e-8;

#[derive(Clone, Debug)]
pub(crate) struct SimotaTargets {
    pub(crate) objectness: Tensor<3>,
    pub(crate) boxes: Tensor<3>,
    pub(crate) classes: Tensor<3>,
}

#[derive(Clone, Copy, Debug)]
struct GridPoint {
    index: usize,
    x: f32,
    y: f32,
    stride: f32,
}

pub(crate) fn build_targets(output: Tensor<3>, batch: &DetectionBatch) -> SimotaTargets {
    let [batch_size, anchor_count, output_width] = output.dims();
    assert_eq!(output_width, YOLOX_OUTPUT_WIDTH);
    assert_eq!(batch.targets.len(), batch_size);
    let [_, _, image_height, image_width] = batch.images.dims();
    let grid_points = make_grid_points(image_width, image_height);
    assert_eq!(grid_points.len(), anchor_count);

    let predictions: Vec<f32> = output.into_data().iter::<f32>().collect();
    let mut objectness = vec![0.0; batch_size * anchor_count];
    let mut boxes = vec![0.0; batch_size * anchor_count * 4];
    let mut classes = vec![0.0; batch_size * anchor_count * NUM_CLASSES];
    let image_stride = anchor_count * output_width;

    for (batch_index, ground_truths) in batch.targets.iter().enumerate() {
        let image_predictions =
            &predictions[batch_index * image_stride..(batch_index + 1) * image_stride];
        let assignments = match_image(image_predictions, output_width, ground_truths, &grid_points);

        for (anchor_index, ground_truth_index) in assignments.into_iter().enumerate() {
            let Some(ground_truth_index) = ground_truth_index else {
                continue;
            };
            let ground_truth = ground_truths[ground_truth_index];
            let [center_x, center_y, width, height] = ground_truth.bounding_box.center_size();
            objectness[batch_index * anchor_count + anchor_index] = 1.0;
            let box_offset = (batch_index * anchor_count + anchor_index) * 4;
            boxes[box_offset..box_offset + 4].copy_from_slice(&[center_x, center_y, width, height]);
            let class_offset = (batch_index * anchor_count + anchor_index) * NUM_CLASSES
                + ground_truth.class.index();
            classes[class_offset] = 1.0;
        }
    }

    let device = batch.images.device();
    SimotaTargets {
        objectness: Tensor::from_data(
            TensorData::new(objectness, [batch_size, anchor_count, 1]),
            &device,
        ),
        boxes: Tensor::from_data(
            TensorData::new(boxes, [batch_size, anchor_count, 4]),
            &device,
        ),
        classes: Tensor::from_data(
            TensorData::new(classes, [batch_size, anchor_count, NUM_CLASSES]),
            &device,
        ),
    }
}

fn match_image(
    predictions: &[f32],
    output_width: usize,
    ground_truths: &[LabeledBox],
    grid_points: &[GridPoint],
) -> Vec<Option<usize>> {
    let mut assignments = vec![None; grid_points.len()];
    if ground_truths.is_empty() {
        return assignments;
    }

    let candidates: Vec<_> = grid_points
        .iter()
        .filter(|point| {
            ground_truths
                .iter()
                .any(|ground_truth| inside_box_or_center(**point, ground_truth.bounding_box))
        })
        .collect();
    if candidates.is_empty() {
        return assignments;
    }

    let mut costs = vec![vec![0.0; candidates.len()]; ground_truths.len()];
    let mut ious = vec![vec![0.0; candidates.len()]; ground_truths.len()];

    for (ground_truth_index, ground_truth) in ground_truths.iter().enumerate() {
        for (candidate_index, point) in candidates.iter().enumerate() {
            let offset = point.index * output_width;
            let prediction = &predictions[offset..offset + output_width];
            let predicted_box = prediction_box(prediction);
            let iou = box_iou(predicted_box, ground_truth.bounding_box);
            let inside_both = inside_box(**point, ground_truth.bounding_box)
                && inside_center(**point, ground_truth.bounding_box);
            ious[ground_truth_index][candidate_index] = iou;
            costs[ground_truth_index][candidate_index] =
                classification_cost(prediction, ground_truth.class.index())
                    + IOU_COST_WEIGHT * -(iou + EPSILON).ln()
                    + if inside_both { 0.0 } else { OUTSIDE_COST };
        }
    }

    let mut matches = vec![vec![false; candidates.len()]; ground_truths.len()];
    for ground_truth_index in 0..ground_truths.len() {
        let dynamic_k = dynamic_k(&ious[ground_truth_index]);
        let mut candidate_order: Vec<_> = (0..candidates.len()).collect();
        candidate_order.sort_unstable_by(|a, b| {
            costs[ground_truth_index][*a]
                .total_cmp(&costs[ground_truth_index][*b])
                .then_with(|| a.cmp(b))
        });
        for candidate_index in candidate_order.into_iter().take(dynamic_k) {
            matches[ground_truth_index][candidate_index] = true;
        }
    }

    for (candidate_index, point) in candidates.iter().enumerate() {
        let best_ground_truth = (0..ground_truths.len())
            .filter(|ground_truth_index| matches[*ground_truth_index][candidate_index])
            .min_by(|a, b| costs[*a][candidate_index].total_cmp(&costs[*b][candidate_index]));
        if let Some(ground_truth_index) = best_ground_truth {
            assignments[point.index] = Some(ground_truth_index);
        }
    }
    assignments
}

fn make_grid_points(image_width: usize, image_height: usize) -> Vec<GridPoint> {
    let mut points = Vec::new();
    let mut offset = 0;
    for stride in STRIDES {
        let grid_width = image_width / stride;
        let grid_height = image_height / stride;
        for grid_y in 0..grid_height {
            for grid_x in 0..grid_width {
                points.push(GridPoint {
                    index: offset + grid_y * grid_width + grid_x,
                    x: grid_x as f32 * stride as f32,
                    y: grid_y as f32 * stride as f32,
                    stride: stride as f32,
                });
            }
        }
        offset += grid_width * grid_height;
    }
    points
}

fn inside_box_or_center(point: GridPoint, bounds: BoundingBox) -> bool {
    inside_box(point, bounds) || inside_center(point, bounds)
}

fn inside_box(point: GridPoint, bounds: BoundingBox) -> bool {
    point.x >= bounds.x_min
        && point.x <= bounds.x_max
        && point.y >= bounds.y_min
        && point.y <= bounds.y_max
}

fn inside_center(point: GridPoint, bounds: BoundingBox) -> bool {
    let [center_x, center_y, _, _] = bounds.center_size();
    let radius = CENTER_RADIUS * point.stride;
    point.x >= center_x - radius
        && point.x <= center_x + radius
        && point.y >= center_y - radius
        && point.y <= center_y + radius
}

fn prediction_box(prediction: &[f32]) -> BoundingBox {
    let center_x = prediction[0];
    let center_y = prediction[1];
    let width = prediction[2];
    let height = prediction[3];
    if ![center_x, center_y, width, height]
        .into_iter()
        .all(f32::is_finite)
        || width <= 0.0
        || height <= 0.0
    {
        return BoundingBox::default();
    }
    BoundingBox {
        x_min: center_x - width * 0.5,
        y_min: center_y - height * 0.5,
        x_max: center_x + width * 0.5,
        y_max: center_y + height * 0.5,
    }
}

fn box_iou(first: BoundingBox, second: BoundingBox) -> f32 {
    let intersection_width =
        (first.x_max.min(second.x_max) - first.x_min.max(second.x_min)).max(0.0);
    let intersection_height =
        (first.y_max.min(second.y_max) - first.y_min.max(second.y_min)).max(0.0);
    let intersection = intersection_width * intersection_height;
    let first_area = (first.x_max - first.x_min).max(0.0) * (first.y_max - first.y_min).max(0.0);
    let second_area =
        (second.x_max - second.x_min).max(0.0) * (second.y_max - second.y_min).max(0.0);
    let union = first_area + second_area - intersection;
    if union <= 0.0 || !union.is_finite() {
        0.0
    } else {
        intersection / union
    }
}

fn classification_cost(prediction: &[f32], target_class: usize) -> f32 {
    let objectness = prediction[4].clamp(EPSILON, 1.0 - EPSILON);
    CLASSIFICATION_CHANNELS
        .iter()
        .enumerate()
        .map(|(class_index, channel)| {
            let class_score = prediction[5 + *channel].clamp(EPSILON, 1.0 - EPSILON);
            let score = (objectness * class_score)
                .sqrt()
                .clamp(EPSILON, 1.0 - EPSILON);
            if class_index == target_class {
                -score.ln()
            } else {
                -(1.0 - score).ln()
            }
        })
        .sum()
}

fn dynamic_k(ious: &[f32]) -> usize {
    let mut sorted_ious = ious.to_vec();
    sorted_ious.sort_unstable_by(|a, b| b.total_cmp(a));
    sorted_ious
        .into_iter()
        .take(10)
        .sum::<f32>()
        .floor()
        .max(1.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ItemClass;

    const OUTPUT_WIDTH: usize = 5 + YOLOX_OUTPUT_CLASSES;

    fn bowl_box() -> LabeledBox {
        LabeledBox {
            class: ItemClass::Bowl,
            bounding_box: BoundingBox {
                x_min: 300.0,
                y_min: 300.0,
                x_max: 340.0,
                y_max: 340.0,
            },
        }
    }

    fn exact_predictions(bounds: BoundingBox, class: ItemClass) -> Vec<f32> {
        let [center_x, center_y, width, height] = bounds.center_size();
        let mut predictions = vec![0.01; crate::NUM_ANCHORS * OUTPUT_WIDTH];
        for prediction in predictions.chunks_exact_mut(OUTPUT_WIDTH) {
            prediction[..4].copy_from_slice(&[center_x, center_y, width, height]);
            prediction[4] = 0.9;
            prediction[5 + CLASSIFICATION_CHANNELS[class.index()]] = 0.9;
        }
        predictions
    }

    #[test]
    fn matching_uses_dynamic_k_for_well_fitting_predictions() {
        let target = bowl_box();
        let predictions = exact_predictions(target.bounding_box, target.class);
        let assignments = match_image(
            &predictions,
            OUTPUT_WIDTH,
            &[target],
            &make_grid_points(640, 640),
        );
        assert_eq!(
            assignments
                .iter()
                .filter(|assignment| assignment.is_some())
                .count(),
            10
        );
    }

    #[test]
    fn matching_handles_images_without_ground_truth() {
        let predictions = vec![0.01; crate::NUM_ANCHORS * OUTPUT_WIDTH];
        let assignments = match_image(&predictions, OUTPUT_WIDTH, &[], &make_grid_points(640, 640));
        assert!(assignments.iter().all(Option::is_none));
    }

    #[test]
    fn dynamic_k_increases_with_candidate_iou() {
        assert_eq!(dynamic_k(&[0.19; 10]), 1);
        assert_eq!(dynamic_k(&[0.51; 10]), 5);
    }

    #[test]
    fn overlapping_ground_truths_never_assign_a_candidate_twice() {
        let first = bowl_box();
        let mut second = first;
        second.class = ItemClass::Cup;
        let predictions = exact_predictions(first.bounding_box, first.class);
        let assignments = match_image(
            &predictions,
            OUTPUT_WIDTH,
            &[first, second],
            &make_grid_points(640, 640),
        );
        assert!(assignments.iter().flatten().all(|index| *index == 0));
        assert!(
            assignments
                .iter()
                .filter(|assignment| assignment.is_some())
                .count()
                <= 20
        );
    }
}
