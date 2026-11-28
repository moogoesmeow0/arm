use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use burn::data::dataset::{Dataset, DatasetError};
use csv::{Reader, StringRecord};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use crate::{IMAGE_SIZE, OUTPUT_SIZE};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ItemClass {
    Cup,
    Plate,
    Bowl,
    Face,
}

pub const ALL_CLASSES: [ItemClass; 4] = [
    ItemClass::Cup,
    ItemClass::Plate,
    ItemClass::Bowl,
    ItemClass::Face,
];

impl ItemClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cup => "cup",
            Self::Plate => "plate",
            Self::Bowl => "bowl",
            Self::Face => "human face",
        }
    }

    fn from_display_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cup" | "coffee cup" => Some(Self::Cup),
            "plate" => Some(Self::Plate),
            "bowl" => Some(Self::Bowl),
            "human face" => Some(Self::Face),
            _ => None,
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Self::Cup => 0,
            Self::Plate => 1,
            Self::Bowl => 2,
            Self::Face => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundingBox {
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
}

impl BoundingBox {
    fn from_open_images(record: &StringRecord, columns: &[usize; 4]) -> Result<Option<Self>> {
        let parse = |column: usize| -> Result<f32> {
            record
                .get(column)
                .context("missing bounding-box coordinate")?
                .parse::<f32>()
                .context("invalid bounding-box coordinate")
        };
        let x_min = parse(columns[0])?.clamp(0.0, 1.0);
        let x_max = parse(columns[1])?.clamp(0.0, 1.0);
        let y_min = parse(columns[2])?.clamp(0.0, 1.0);
        let y_max = parse(columns[3])?.clamp(0.0, 1.0);
        if !(x_min < x_max && y_min < y_max) {
            return Ok(None);
        }
        Ok(Some(Self {
            x_min,
            y_min,
            x_max,
            y_max,
        }))
    }

    pub(crate) fn to_model_target(self, target: &mut [f32; OUTPUT_SIZE], class: ItemClass) {
        let offset = class.index() * 5;
        target[offset] = 1.0;
        target[offset + 1] = (self.x_min + self.x_max) * 0.5;
        target[offset + 2] = (self.y_min + self.y_max) * 0.5;
        target[offset + 3] = self.x_max - self.x_min;
        target[offset + 4] = self.y_max - self.y_min;
    }
}

#[derive(Clone, Debug)]
pub struct Detection {
    pub class: ItemClass,
    pub confidence: f32,
    pub bounding_box: BoundingBox,
}

#[derive(Clone, Debug)]
pub(crate) struct ImageRecord {
    pub image_path: PathBuf,
    pub target: [f32; OUTPUT_SIZE],
}

#[derive(Clone, Debug)]
pub struct DetectionSample {
    pub(crate) image: Vec<f32>,
    pub(crate) target: [f32; OUTPUT_SIZE],
}

#[derive(Clone, Debug)]
pub struct OpenImagesDataset {
    pub(crate) samples: Vec<ImageRecord>,
}

impl OpenImagesDataset {
    pub fn load(
        image_directory: impl AsRef<Path>,
        annotations_csv: impl AsRef<Path>,
        class_descriptions_csv: impl AsRef<Path>,
        max_images: usize,
    ) -> Result<Self> {
        if max_images == 0 {
            bail!("max_images must be greater than zero");
        }

        let class_ids = read_class_ids(class_descriptions_csv)?;
        let mut reader = Reader::from_path(annotations_csv)?;
        let headers = reader.headers()?.clone();
        let image_id_column = column(&headers, "ImageID")?;
        let label_column = column(&headers, "LabelName")?;
        let coordinates = [
            column(&headers, "XMin")?,
            column(&headers, "XMax")?,
            column(&headers, "YMin")?,
            column(&headers, "YMax")?,
        ];

        let image_directory = image_directory.as_ref();
        let mut positions = HashMap::<String, usize>::new();
        let mut samples = Vec::<ImageRecord>::new();

        for record in reader.records() {
            let record = record?;
            let image_id = record
                .get(image_id_column)
                .context("missing ImageID in annotation row")?;
            let index = if let Some(&index) = positions.get(image_id) {
                index
            } else {
                if samples.len() >= max_images {
                    continue;
                }
                let index = samples.len();
                positions.insert(image_id.to_owned(), index);
                samples.push(ImageRecord {
                    image_path: image_directory.join(format!("{image_id}.jpg")),
                    target: [0.0; OUTPUT_SIZE],
                });
                index
            };

            let Some(class) = record
                .get(label_column)
                .and_then(|label_id| class_ids.get(label_id))
                .copied()
            else {
                continue;
            };

            if let Some(bounding_box) = BoundingBox::from_open_images(&record, &coordinates)? {
                let mut candidate = [0.0; OUTPUT_SIZE];
                bounding_box.to_model_target(&mut candidate, class);
                let offset = class.index() * 5;
                if candidate[offset + 3] * candidate[offset + 4]
                    > samples[index].target[offset + 3] * samples[index].target[offset + 4]
                {
                    samples[index].target =
                        set_class_target(samples[index].target, candidate, class);
                }
            }
        }

        if samples.is_empty() {
            bail!("the annotations CSV contained no image rows");
        }

        Ok(Self { samples })
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub(crate) fn train_validation_split(&self) -> Result<(Self, Self)> {
        if self.samples.len() < 2 {
            bail!("at least two images are required for a training/validation split");
        }

        let mut samples = self.samples.clone();
        samples.shuffle(&mut StdRng::seed_from_u64(42));
        let validation_size = (samples.len() / 5).max(1);
        let validation = samples.split_off(samples.len() - validation_size);

        Ok((
            Self { samples },
            Self {
                samples: validation,
            },
        ))
    }
}

impl Dataset<DetectionSample> for OpenImagesDataset {
    fn get(&self, index: usize) -> Result<DetectionSample, DatasetError> {
        let sample = &self.samples[index];
        let image = image::open(&sample.image_path).map_err(|error| {
            DatasetError::new(std::io::Error::other(format!(
                "failed to open image {}: {error}",
                sample.image_path.display()
            )))
        })?;

        Ok(DetectionSample {
            image: image_tensor_data(&image),
            target: sample.target,
        })
    }

    fn len(&self) -> usize {
        self.samples.len()
    }
}

fn set_class_target(
    mut target: [f32; OUTPUT_SIZE],
    candidate: [f32; OUTPUT_SIZE],
    class: ItemClass,
) -> [f32; OUTPUT_SIZE] {
    let offset = class.index() * 5;
    target[offset..offset + 5].copy_from_slice(&candidate[offset..offset + 5]);
    target
}

fn column(headers: &StringRecord, name: &str) -> Result<usize> {
    headers
        .iter()
        .position(|header| header == name)
        .with_context(|| format!("CSV is missing required column {name}"))
}

fn read_class_ids(path: impl AsRef<Path>) -> Result<HashMap<String, ItemClass>> {
    let mut reader = Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    let id_column = column(&headers, "LabelName")?;
    let name_column = column(&headers, "DisplayName")?;
    let mut class_ids = HashMap::new();

    for record in reader.records() {
        let record = record?;
        let id = record
            .get(id_column)
            .context("missing LabelName in class-description row")?;
        let name = record
            .get(name_column)
            .context("missing DisplayName in class-description row")?;
        if let Some(class) = ItemClass::from_display_name(name) {
            class_ids.insert(id.to_owned(), class);
        }
    }
    Ok(class_ids)
}

pub(crate) fn image_tensor_data(image: &image::DynamicImage) -> Vec<f32> {
    let resized = image.resize_exact(
        IMAGE_SIZE as u32,
        IMAGE_SIZE as u32,
        image::imageops::FilterType::Triangle,
    );
    let rgb = resized.to_rgb8();
    let plane = IMAGE_SIZE * IMAGE_SIZE;
    let mut data = vec![0.0; 3 * plane];

    for (x, y, pixel) in rgb.enumerate_pixels() {
        let offset = y as usize * IMAGE_SIZE + x as usize;
        for channel in 0..3 {
            data[channel * plane + offset] = pixel[channel] as f32 / 255.0;
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, time::SystemTime};

    #[test]
    fn class_names_match_open_images_labels() {
        assert_eq!(ItemClass::from_display_name("Cup"), Some(ItemClass::Cup));
        assert_eq!(
            ItemClass::from_display_name("Coffee cup"),
            Some(ItemClass::Cup)
        );
        assert_eq!(
            ItemClass::from_display_name("Human face"),
            Some(ItemClass::Face)
        );
        assert_eq!(ItemClass::from_display_name("person"), None);
    }

    #[test]
    fn box_target_uses_center_and_size() {
        let mut target = [0.0; OUTPUT_SIZE];
        BoundingBox {
            x_min: 0.2,
            y_min: 0.1,
            x_max: 0.8,
            y_max: 0.5,
        }
        .to_model_target(&mut target, ItemClass::Bowl);
        assert_eq!(&target[10..15], &[1.0, 0.5, 0.3, 0.6, 0.4]);
    }

    #[test]
    fn loader_maps_open_images_rows_to_four_category_targets() {
        let directory = std::env::temp_dir().join(format!(
            "vision-dataset-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&directory).unwrap();
        let annotations = directory.join("annotations.csv");
        let descriptions = directory.join("classes.csv");
        fs::write(
            &annotations,
            "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax\n\
             image-a,x,/cup,1,0.1,0.7,0.2,0.8\n\
             image-a,x,/plate,1,0.2,0.9,0.1,0.5\n\
             image-b,x,/other,1,0.0,1.0,0.0,1.0\n",
        )
        .unwrap();
        fs::write(
            &descriptions,
            "LabelName,DisplayName\n/cup,Cup\n/plate,Plate\n/other,Other\n",
        )
        .unwrap();

        let result = OpenImagesDataset::load(&directory, &annotations, &descriptions, 10);
        fs::remove_dir_all(&directory).unwrap();
        let dataset = result.unwrap();

        assert_eq!(dataset.len(), 2);
        let expected_cup = [1.0, 0.4, 0.5, 0.6, 0.6];
        let expected_plate = [1.0, 0.55, 0.3, 0.7, 0.4];
        assert!(
            dataset.samples[0].target[0..5]
                .iter()
                .zip(expected_cup)
                .all(|(actual, expected)| (actual - expected).abs() < 1e-6)
        );
        assert!(
            dataset.samples[0].target[5..10]
                .iter()
                .zip(expected_plate)
                .all(|(actual, expected)| (actual - expected).abs() < 1e-6)
        );
        assert_eq!(&dataset.samples[1].target, &[0.0; OUTPUT_SIZE]);
    }
}
