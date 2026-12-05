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
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use yolox_burn::model::{BoundingBox as YoloxBoundingBox, boxes::nms};

use crate::{
    ALL_CLASSES, BoundingBox, Detection, DetectionBatcher, DetectionModel, IMAGE_SIZE, ItemClass,
    OpenImagesDataset, dataset::image_tensor_data, model::selected_class_scores,
};

const BATCH_SIZE: usize = 4;
const LEARNING_RATE: f64 = 0.0001;
const NMS_IOU_THRESHOLD: f32 = 0.5;
const EVALUATION_FLOOR: f32 = 0.01;
const EVALUATION_THRESHOLDS: [f32; 4] = [0.1, 0.25, 0.5, 0.75];

pub fn train_open_images(
    dataset: &OpenImagesDataset,
    epochs: usize,
    checkpoint_path: impl AsRef<Path>,
) -> Result<()> {
    if epochs == 0 {
        bail!("epochs must be greater than zero");
    }

    let (training_data, validation_data) = dataset.train_validation_split()?;
    let evaluation_data = validation_data.clone();
    let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice).autodiff();
    let training_loader = DataLoaderBuilder::new(DetectionBatcher::default())
        .batch_size(BATCH_SIZE)
        .shuffle(42)
        .num_workers(2)
        .set_device(device.clone())
        .build(training_data);
    let validation_loader = DataLoaderBuilder::new(DetectionBatcher::default())
        .batch_size(BATCH_SIZE)
        .num_workers(2)
        .set_device(device.clone())
        .build(validation_data);
    let model = DetectionModel::pretrained(&device)?;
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

    evaluate_validation(&result.model, &evaluation_data)?;
    result
        .model
        .save_file(checkpoint_path)
        .with_context(|| format!("failed to save checkpoint {}", checkpoint_path.display()))?;
    Ok(())
}

fn evaluate_validation(model: &DetectionModel, dataset: &OpenImagesDataset) -> Result<()> {
    let mut stats = [ClassStats::default(); 4];

    for sample in &dataset.samples {
        let frame = image::open(&sample.image_path)
            .with_context(|| format!("failed to open image {}", sample.image_path.display()))?;
        let (width, height) = (frame.width() as f32, frame.height() as f32);
        let detections = detect_frame(model, &frame, 0.5)?;

        for class in ALL_CLASSES {
            let class_stats = &mut stats[class.index()];
            let truths: Vec<_> = sample
                .boxes
                .iter()
                .filter(|item| item.class == class)
                .map(|item| BoundingBox {
                    x_min: item.bounding_box.x_min * width,
                    y_min: item.bounding_box.y_min * height,
                    x_max: item.bounding_box.x_max * width,
                    y_max: item.bounding_box.y_max * height,
                })
                .collect();
            let predictions: Vec<_> = detections
                .iter()
                .filter(|detection| detection.class == class)
                .collect();
            let mut matched = vec![false; truths.len()];

            for prediction in predictions {
                let best_match = truths
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !matched[*index])
                    .map(|(index, truth)| {
                        (
                            index,
                            intersection_over_union(prediction.bounding_box, *truth),
                        )
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1));

                if let Some((index, iou)) = best_match.filter(|(_, iou)| *iou >= 0.5) {
                    matched[index] = true;
                    class_stats.true_positives += 1;
                    class_stats.matched_iou_sum += iou;
                } else {
                    class_stats.false_positives += 1;
                }
            }
            class_stats.false_negatives += matched.iter().filter(|&&found| !found).count();
        }
    }

    println!("validation metrics (confidence >= 0.5, IoU >= 0.5):");
    for (class, class_stats) in ALL_CLASSES.into_iter().zip(stats) {
        let precision = ratio(
            class_stats.true_positives as f32,
            (class_stats.true_positives + class_stats.false_positives) as f32,
        );
        let recall = ratio(
            class_stats.true_positives as f32,
            (class_stats.true_positives + class_stats.false_negatives) as f32,
        );
        let mean_iou = ratio(
            class_stats.matched_iou_sum,
            class_stats.true_positives as f32,
        );
        println!(
            "{}: precision={precision:.3} recall={recall:.3} mean-IoU={mean_iou:.3} (TP={} FP={} FN={})",
            class.name(),
            class_stats.true_positives,
            class_stats.false_positives,
            class_stats.false_negatives
        );
    }
    Ok(())
}

pub fn evaluate_open_images(
    model: &DetectionModel,
    dataset: &OpenImagesDataset,
    max_images_per_split: usize,
) -> Result<()> {
    if max_images_per_split == 0 {
        bail!("max_images_per_split must be greater than zero");
    }
    let (training_data, validation_data) = dataset.train_validation_split()?;
    for (split_name, split, seed) in [
        ("train", &training_data, 43),
        ("validation", &validation_data, 44),
    ] {
        let total_images = split.len();
        let mut sample = split.clone();
        sample.samples.shuffle(&mut StdRng::seed_from_u64(seed));
        sample
            .samples
            .truncate(max_images_per_split.min(total_images));
        println!(
            "\n{split_name} split: evaluating {} of {total_images} images (confidence floor {:.2}, IoU >= 0.50)",
            sample.len(),
            EVALUATION_FLOOR
        );
        evaluate_split(model, &sample)?;
    }
    Ok(())
}

fn evaluate_split(model: &DetectionModel, dataset: &OpenImagesDataset) -> Result<()> {
    let mut truths: [Vec<Vec<BoundingBox>>; 4] =
        std::array::from_fn(|_| Vec::with_capacity(dataset.samples.len()));
    let mut predictions: [Vec<(usize, f32, BoundingBox)>; 4] = std::array::from_fn(|_| Vec::new());

    for (image_index, sample) in dataset.samples.iter().enumerate() {
        let frame = image::open(&sample.image_path)
            .with_context(|| format!("failed to open image {}", sample.image_path.display()))?;
        let width = frame.width() as f32;
        let height = frame.height() as f32;
        for class_truths in &mut truths {
            class_truths.push(Vec::new());
        }
        for item in &sample.boxes {
            truths[item.class.index()][image_index].push(BoundingBox {
                x_min: item.bounding_box.x_min * width,
                y_min: item.bounding_box.y_min * height,
                x_max: item.bounding_box.x_max * width,
                y_max: item.bounding_box.y_max * height,
            });
        }

        for detection in detect_frame(model, &frame, EVALUATION_FLOOR)? {
            predictions[detection.class.index()].push((
                image_index,
                detection.confidence,
                detection.bounding_box,
            ));
        }

        if (image_index + 1) % 250 == 0 || image_index + 1 == dataset.len() {
            eprintln!("  evaluated {}/{} images", image_index + 1, dataset.len());
        }
    }

    println!(
        "{:<14} {:>5} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8}",
        "class", "GT", "AP50", "P@.25", "R@.25", "P@.50", "R@.50", "IoU@.50"
    );
    let mut ap_sum = 0.0;
    for class in ALL_CLASSES {
        let class_truths = &truths[class.index()];
        let mut class_predictions = std::mem::take(&mut predictions[class.index()]);
        class_predictions.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let ground_truth_count: usize = class_truths.iter().map(Vec::len).sum();
        let (ap50, threshold_stats) =
            evaluate_class(&class_predictions, class_truths, ground_truth_count);
        ap_sum += ap50;
        let at_025 = threshold_stats[1];
        let at_050 = threshold_stats[2];
        println!(
            "{:<14} {:>5} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>8.3}",
            class.name(),
            ground_truth_count,
            ap50,
            at_025.precision,
            at_025.recall,
            at_050.precision,
            at_050.recall,
            at_050.mean_iou,
        );
        println!(
            "  thresholds: {}",
            EVALUATION_THRESHOLDS
                .iter()
                .zip(threshold_stats)
                .map(|(threshold, stats)| format!(
                    "{threshold:.2}: P={:.3} R={:.3} TP={} FP={} FN={}",
                    stats.precision,
                    stats.recall,
                    stats.true_positives,
                    stats.false_positives,
                    stats.false_negatives
                ))
                .collect::<Vec<_>>()
                .join(" | ")
        );
    }
    println!("mAP50: {:.3}", ap_sum / ALL_CLASSES.len() as f32);
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct ThresholdStats {
    true_positives: usize,
    false_positives: usize,
    false_negatives: usize,
    matched_iou_sum: f32,
    precision: f32,
    recall: f32,
    mean_iou: f32,
}

fn evaluate_class(
    predictions: &[(usize, f32, BoundingBox)],
    truths: &[Vec<BoundingBox>],
    ground_truth_count: usize,
) -> (f32, [ThresholdStats; EVALUATION_THRESHOLDS.len()]) {
    let mut stats = [ThresholdStats::default(); EVALUATION_THRESHOLDS.len()];
    let mut matched: Vec<Vec<bool>> = truths
        .iter()
        .map(|image_truths| vec![false; image_truths.len()])
        .collect();
    let mut precision_recall = Vec::new();
    let mut true_positives = 0usize;
    let mut false_positives = 0usize;

    for &(image_index, confidence, prediction) in predictions {
        let best_match = truths[image_index]
            .iter()
            .enumerate()
            .filter(|(index, _)| !matched[image_index][*index])
            .map(|(index, truth)| (index, intersection_over_union(prediction, *truth)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, iou)| *iou >= 0.5);

        let is_true_positive = if let Some((truth_index, _)) = best_match {
            matched[image_index][truth_index] = true;
            true_positives += 1;
            true
        } else {
            false_positives += 1;
            false
        };
        precision_recall.push((
            confidence,
            true_positives as f32 / (true_positives + false_positives) as f32,
            if ground_truth_count == 0 {
                0.0
            } else {
                true_positives as f32 / ground_truth_count as f32
            },
        ));

        for (index, threshold) in EVALUATION_THRESHOLDS.iter().enumerate() {
            if confidence >= *threshold {
                if is_true_positive {
                    stats[index].true_positives += 1;
                    if let Some((_, iou)) = best_match {
                        stats[index].matched_iou_sum += iou;
                    }
                } else {
                    stats[index].false_positives += 1;
                }
            }
        }
    }

    for (index, _) in EVALUATION_THRESHOLDS.iter().enumerate() {
        let class_stats = &mut stats[index];
        class_stats.false_negatives = ground_truth_count - class_stats.true_positives;
        class_stats.precision = ratio(
            class_stats.true_positives as f32,
            (class_stats.true_positives + class_stats.false_positives) as f32,
        );
        class_stats.recall = ratio(class_stats.true_positives as f32, ground_truth_count as f32);
        class_stats.mean_iou = ratio(
            class_stats.matched_iou_sum,
            class_stats.true_positives as f32,
        );
    }

    let ap50 = average_precision_101(&precision_recall, ground_truth_count);
    (ap50, stats)
}

fn average_precision_101(points: &[(f32, f32, f32)], ground_truth_count: usize) -> f32 {
    if ground_truth_count == 0 {
        return 0.0;
    }
    (0..=100)
        .map(|recall_step| {
            let recall_threshold = recall_step as f32 / 100.0;
            points
                .iter()
                .filter(|(_, _, recall)| *recall >= recall_threshold)
                .map(|(_, precision, _)| *precision)
                .fold(0.0, f32::max)
        })
        .sum::<f32>()
        / 101.0
}

#[derive(Clone, Copy, Debug, Default)]
struct ClassStats {
    true_positives: usize,
    false_positives: usize,
    false_negatives: usize,
    matched_iou_sum: f32,
}

fn ratio(numerator: f32, denominator: f32) -> f32 {
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

pub fn detect_frame(
    model: &DetectionModel,
    frame: &DynamicImage,
    confidence_threshold: f32,
) -> Result<Vec<Detection>> {
    if !(0.0..=1.0).contains(&confidence_threshold) {
        bail!("confidence_threshold must be between 0 and 1");
    }

    let (image_data, transform) = image_tensor_data(frame);
    let device = model
        .devices()
        .into_iter()
        .next()
        .context("model has no device")?;
    let input = Tensor::from_data(
        TensorData::new(image_data, [1, 3, IMAGE_SIZE, IMAGE_SIZE]),
        &device,
    );
    let output = model.forward(input);
    let [_, anchor_count, _] = output.dims();
    let boxes = output.clone().slice([0..1, 0..anchor_count, 0..4]);
    let objectness = output.clone().slice([0..1, 0..anchor_count, 4..5]);
    let scores = selected_class_scores(output) * objectness;
    let grouped = nms(boxes, scores, NMS_IOU_THRESHOLD, confidence_threshold);

    let Some(batch) = grouped.into_iter().next() else {
        return Ok(Vec::new());
    };
    let mut detections = Vec::new();
    for (class, class_boxes) in ALL_CLASSES.into_iter().zip(batch) {
        for candidate in class_boxes {
            let confidence = candidate.confidence;
            let bounding_box = transform.to_original_box(from_yolox_box(candidate));
            if bounding_box.x_min < bounding_box.x_max && bounding_box.y_min < bounding_box.y_max {
                detections.push(Detection {
                    class,
                    confidence,
                    bounding_box,
                });
            }
        }
    }
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    Ok(detections)
}

fn from_yolox_box(bounds: YoloxBoundingBox) -> BoundingBox {
    BoundingBox {
        x_min: bounds.xmin,
        y_min: bounds.ymin,
        x_max: bounds.xmax,
        y_max: bounds.ymax,
    }
}

fn intersection_over_union(first: BoundingBox, second: BoundingBox) -> f32 {
    let intersection_width =
        (first.x_max.min(second.x_max) - first.x_min.max(second.x_min)).max(0.0);
    let intersection_height =
        (first.y_max.min(second.y_max) - first.y_min.max(second.y_min)).max(0.0);
    let intersection = intersection_width * intersection_height;
    let first_area = (first.x_max - first.x_min).max(0.0) * (first.y_max - first.y_min).max(0.0);
    let second_area =
        (second.x_max - second.x_min).max(0.0) * (second.y_max - second.y_min).max(0.0);
    let union = first_area + second_area - intersection;

    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

pub fn annotate_frame(frame: &DynamicImage, detections: &[Detection]) -> DynamicImage {
    let mut image = frame.to_rgb8();
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return DynamicImage::ImageRgb8(image);
    }

    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    for detection in detections {
        let bounds = detection.bounding_box;
        if !bounds.x_min.is_finite()
            || !bounds.y_min.is_finite()
            || !bounds.x_max.is_finite()
            || !bounds.y_max.is_finite()
            || bounds.x_min > bounds.x_max
            || bounds.y_min > bounds.y_max
            || bounds.x_max < 0.0
            || bounds.y_max < 0.0
            || bounds.x_min > max_x
            || bounds.y_min > max_y
        {
            continue;
        }

        let color = match detection.class {
            ItemClass::Cup => image::Rgb([255, 64, 64]),
            ItemClass::Plate => image::Rgb([64, 255, 64]),
            ItemClass::Bowl => image::Rgb([64, 128, 255]),
            ItemClass::Face => image::Rgb([255, 220, 32]),
        };
        let x_min = bounds.x_min.round().clamp(0.0, max_x) as u32;
        let y_min = bounds.y_min.round().clamp(0.0, max_y) as u32;
        let x_max = bounds.x_max.round().clamp(0.0, max_x) as u32;
        let y_max = bounds.y_max.round().clamp(0.0, max_y) as u32;

        for thickness in 0..3 {
            let left = x_min.saturating_add(thickness).min(x_max);
            let right = x_max.saturating_sub(thickness).max(x_min);
            let top = y_min.saturating_add(thickness).min(y_max);
            let bottom = y_max.saturating_sub(thickness).max(y_min);
            for x in left..=right {
                image.put_pixel(x, top, color);
                image.put_pixel(x, bottom, color);
            }
            for y in top..=bottom {
                image.put_pixel(left, y, color);
                image.put_pixel(right, y, color);
            }
        }
    }

    DynamicImage::ImageRgb8(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_counts_true_and_false_positives_by_confidence() {
        let truth = BoundingBox {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 10.0,
            y_max: 10.0,
        };
        let predictions = [
            (0, 0.9, truth),
            (
                0,
                0.8,
                BoundingBox {
                    x_min: 20.0,
                    y_min: 20.0,
                    x_max: 30.0,
                    y_max: 30.0,
                },
            ),
        ];

        let (ap50, stats) = evaluate_class(&predictions, &[vec![truth]], 1);

        assert_eq!(stats[2].true_positives, 1);
        assert_eq!(stats[2].false_positives, 1);
        assert_eq!(stats[2].false_negatives, 0);
        assert_eq!(stats[2].precision, 0.5);
        assert_eq!(stats[2].recall, 1.0);
        assert_eq!(stats[2].mean_iou, 1.0);
        assert!(ap50 > 0.99);
    }

    #[test]
    fn annotation_overlay_draws_class_colored_box_edges() {
        let frame =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(12, 12, image::Rgb([0, 0, 0])));
        let detections = [Detection {
            class: ItemClass::Cup,
            confidence: 0.9,
            bounding_box: BoundingBox {
                x_min: 2.0,
                y_min: 3.0,
                x_max: 8.0,
                y_max: 9.0,
            },
        }];

        let output = annotate_frame(&frame, &detections).to_rgb8();

        assert_eq!(*output.get_pixel(2, 5), image::Rgb([255, 64, 64]));
        assert_eq!(*output.get_pixel(5, 6), image::Rgb([0, 0, 0]));
    }

    #[test]
    fn annotation_overlay_clips_boxes_and_skips_non_finite_bounds() {
        let frame =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(8, 8, image::Rgb([0, 0, 0])));
        let detections = [
            Detection {
                class: ItemClass::Bowl,
                confidence: 0.9,
                bounding_box: BoundingBox {
                    x_min: -3.0,
                    y_min: -2.0,
                    x_max: 4.0,
                    y_max: 5.0,
                },
            },
            Detection {
                class: ItemClass::Face,
                confidence: 0.8,
                bounding_box: BoundingBox {
                    x_min: f32::NAN,
                    y_min: 1.0,
                    x_max: 5.0,
                    y_max: 6.0,
                },
            },
        ];

        let output = annotate_frame(&frame, &detections).to_rgb8();

        assert_eq!(*output.get_pixel(0, 2), image::Rgb([64, 128, 255]));
        assert_eq!(*output.get_pixel(7, 7), image::Rgb([0, 0, 0]));
    }
}
