use burn::{
    data::dataloader::batcher::Batcher,
    tensor::{Device, Tensor, TensorData},
};

use crate::{DetectionSample, IMAGE_SIZE, NUM_ANCHORS, NUM_CLASSES, STRIDES, dataset::LabeledBox};

#[derive(Clone, Debug)]
pub struct DetectionBatch {
    pub(crate) images: Tensor<4>,
    pub(crate) objectness: Tensor<3>,
    pub(crate) boxes: Tensor<3>,
    pub(crate) classes: Tensor<3>,
}

#[derive(Clone, Debug, Default)]
pub struct DetectionBatcher;

impl Batcher<DetectionSample, DetectionBatch> for DetectionBatcher {
    fn batch(&self, samples: Vec<DetectionSample>, device: &Device) -> DetectionBatch {
        let batch_size = samples.len();
        let mut images = Vec::with_capacity(batch_size * 3 * IMAGE_SIZE * IMAGE_SIZE);
        let mut objectness = vec![0.0; batch_size * NUM_ANCHORS];
        let mut boxes = vec![0.0; batch_size * NUM_ANCHORS * 4];
        let mut classes = vec![0.0; batch_size * NUM_ANCHORS * NUM_CLASSES];
        let anchors = make_anchors();

        for (sample_index, sample) in samples.into_iter().enumerate() {
            images.extend(sample.image);
            let mut occupied = vec![false; NUM_ANCHORS];

            for item in sample.boxes {
                let anchor_index = assign_anchor(&item, &anchors, &occupied);
                occupied[anchor_index] = true;
                objectness[sample_index * NUM_ANCHORS + anchor_index] = 1.0;

                let [center_x, center_y, width, height] = item.bounding_box.center_size();
                let box_offset = (sample_index * NUM_ANCHORS + anchor_index) * 4;
                boxes[box_offset..box_offset + 4]
                    .copy_from_slice(&[center_x, center_y, width, height]);

                let class_offset =
                    (sample_index * NUM_ANCHORS + anchor_index) * NUM_CLASSES + item.class.index();
                classes[class_offset] = 1.0;
            }
        }

        DetectionBatch {
            images: Tensor::from_data(
                TensorData::new(images, [batch_size, 3, IMAGE_SIZE, IMAGE_SIZE]),
                device,
            ),
            objectness: Tensor::from_data(
                TensorData::new(objectness, [batch_size, NUM_ANCHORS, 1]),
                device,
            ),
            boxes: Tensor::from_data(TensorData::new(boxes, [batch_size, NUM_ANCHORS, 4]), device),
            classes: Tensor::from_data(
                TensorData::new(classes, [batch_size, NUM_ANCHORS, NUM_CLASSES]),
                device,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Anchor {
    index: usize,
    stride: usize,
    grid_x: usize,
    grid_y: usize,
    level: usize,
}

fn make_anchors() -> Vec<Anchor> {
    let mut anchors = Vec::with_capacity(NUM_ANCHORS);
    let mut offset = 0;
    for (level, stride) in STRIDES.into_iter().enumerate() {
        let grid_size = IMAGE_SIZE / stride;
        for grid_y in 0..grid_size {
            for grid_x in 0..grid_size {
                anchors.push(Anchor {
                    index: offset + grid_y * grid_size + grid_x,
                    stride,
                    grid_x,
                    grid_y,
                    level,
                });
            }
        }
        offset += grid_size * grid_size;
    }
    anchors
}

fn assign_anchor(item: &LabeledBox, anchors: &[Anchor], occupied: &[bool]) -> usize {
    let bounds = item.bounding_box;
    let [center_x, center_y, width, height] = bounds.center_size();
    let object_size = width.max(height);
    let preferred_level = if object_size < 64.0 {
        0
    } else if object_size < 192.0 {
        1
    } else {
        2
    };

    anchors
        .iter()
        .filter(|anchor| !occupied[anchor.index])
        .min_by(|a, b| {
            anchor_cost(**a, center_x, center_y, preferred_level).total_cmp(&anchor_cost(
                **b,
                center_x,
                center_y,
                preferred_level,
            ))
        })
        .map(|anchor| anchor.index)
        .expect("there are more YOLOX anchors than objects in an image")
}

fn anchor_cost(anchor: Anchor, center_x: f32, center_y: f32, preferred_level: usize) -> f32 {
    let x = anchor.grid_x as f32 * anchor.stride as f32;
    let y = anchor.grid_y as f32 * anchor.stride as f32;
    let stride = anchor.stride as f32;
    let dx = (center_x - x) / stride;
    let dy = (center_y - y) / stride;
    let level_difference = anchor.level.abs_diff(preferred_level) as f32;
    dx * dx + dy * dy + 2.0 * level_difference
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
    fn batcher_assigns_each_instance_to_a_unique_anchor() {
        let batch = DetectionBatcher.batch(vec![sample()], &Device::flex());
        let objectness = batch.objectness.into_data().try_into_vec::<f32>().unwrap();
        assert_eq!(objectness.iter().filter(|&&value| value == 1.0).count(), 2);
    }

    #[test]
    fn anchor_assignment_prefers_object_scale_and_center() {
        let anchors = make_anchors();
        let bounds = LabeledBox {
            class: ItemClass::Bowl,
            bounding_box: BoundingBox {
                x_min: 150.0,
                y_min: 150.0,
                x_max: 250.0,
                y_max: 250.0,
            },
        };
        let index = assign_anchor(&bounds, &anchors, &vec![false; NUM_ANCHORS]);
        let anchor = anchors[index];
        assert_eq!(anchor.stride, 16);
        assert_eq!(anchor.index, index);
    }
}
