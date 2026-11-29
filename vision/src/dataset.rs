use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use burn::data::dataset::{Dataset, DatasetError};
use csv::{Reader, StringRecord};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use crate::IMAGE_SIZE;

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

    pub(crate) fn center_size(self) -> [f32; 4] {
        [
            (self.x_min + self.x_max) * 0.5,
            (self.y_min + self.y_max) * 0.5,
            self.x_max - self.x_min,
            self.y_max - self.y_min,
        ]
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
    pub boxes: Vec<LabeledBox>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LabeledBox {
    pub class: ItemClass,
    pub bounding_box: BoundingBox,
}

#[derive(Clone, Debug)]
pub struct DetectionSample {
    pub(crate) image: Vec<f32>,
    pub(crate) boxes: Vec<LabeledBox>,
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
                    boxes: Vec::new(),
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
                samples[index].boxes.push(LabeledBox {
                    class,
                    bounding_box,
                });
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
        let (image_data, transform) = image_tensor_data(&image);

        Ok(DetectionSample {
            image: image_data,
            boxes: sample
                .boxes
                .iter()
                .map(|item| LabeledBox {
                    class: item.class,
                    bounding_box: transform.to_model_box(item.bounding_box),
                })
                .collect(),
        })
    }

    fn len(&self) -> usize {
        self.samples.len()
    }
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

#[derive(Clone, Copy, Debug)]
pub(crate) struct LetterboxTransform {
    original_width: f32,
    original_height: f32,
    scale_x: f32,
    scale_y: f32,
    pad_x: f32,
    pad_y: f32,
}

impl LetterboxTransform {
    pub(crate) fn to_model_box(self, bounds: BoundingBox) -> BoundingBox {
        BoundingBox {
            x_min: bounds.x_min * self.original_width * self.scale_x + self.pad_x,
            y_min: bounds.y_min * self.original_height * self.scale_y + self.pad_y,
            x_max: bounds.x_max * self.original_width * self.scale_x + self.pad_x,
            y_max: bounds.y_max * self.original_height * self.scale_y + self.pad_y,
        }
    }

    pub(crate) fn to_original_box(self, bounds: BoundingBox) -> BoundingBox {
        BoundingBox {
            x_min: ((bounds.x_min - self.pad_x) / self.scale_x).clamp(0.0, self.original_width),
            y_min: ((bounds.y_min - self.pad_y) / self.scale_y).clamp(0.0, self.original_height),
            x_max: ((bounds.x_max - self.pad_x) / self.scale_x).clamp(0.0, self.original_width),
            y_max: ((bounds.y_max - self.pad_y) / self.scale_y).clamp(0.0, self.original_height),
        }
    }
}

pub(crate) fn image_tensor_data(image: &image::DynamicImage) -> (Vec<f32>, LetterboxTransform) {
    let original_width = image.width() as f32;
    let original_height = image.height() as f32;
    let scale = (IMAGE_SIZE as f32 / original_width).min(IMAGE_SIZE as f32 / original_height);
    let resized_width = (original_width * scale)
        .round()
        .clamp(1.0, IMAGE_SIZE as f32) as u32;
    let resized_height = (original_height * scale)
        .round()
        .clamp(1.0, IMAGE_SIZE as f32) as u32;
    let pad_x = (IMAGE_SIZE as u32 - resized_width) / 2;
    let pad_y = (IMAGE_SIZE as u32 - resized_height) / 2;
    let scale_x = resized_width as f32 / original_width;
    let scale_y = resized_height as f32 / original_height;
    let resized = image::imageops::resize(
        &image.to_rgb8(),
        resized_width,
        resized_height,
        image::imageops::FilterType::Triangle,
    );
    let mut canvas = image::RgbImage::from_pixel(
        IMAGE_SIZE as u32,
        IMAGE_SIZE as u32,
        image::Rgb([114, 114, 114]),
    );
    image::imageops::replace(&mut canvas, &resized, pad_x as i64, pad_y as i64);

    let plane = IMAGE_SIZE * IMAGE_SIZE;
    let mut data = vec![0.0; 3 * plane];

    for (x, y, pixel) in canvas.enumerate_pixels() {
        let offset = y as usize * IMAGE_SIZE + x as usize;
        for channel in 0..3 {
            data[channel * plane + offset] = pixel[channel] as f32;
        }
    }
    (
        data,
        LetterboxTransform {
            original_width,
            original_height,
            scale_x,
            scale_y,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
        },
    )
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
    fn box_converts_to_center_and_size() {
        let target = BoundingBox {
            x_min: 0.2,
            y_min: 0.1,
            x_max: 0.8,
            y_max: 0.5,
        }
        .center_size();
        assert_eq!(target, [0.5, 0.3, 0.6, 0.4]);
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
             image-a,x,/cup,1,0.7,0.9,0.1,0.3\n\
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
        assert_eq!(dataset.samples[0].boxes.len(), 3);
        assert_eq!(
            dataset.samples[0]
                .boxes
                .iter()
                .filter(|item| item.class == ItemClass::Cup)
                .count(),
            2
        );
        assert!(dataset.samples[1].boxes.is_empty());
    }

    #[test]
    fn letterbox_preserves_aspect_ratio_and_round_trips_boxes() {
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            800,
            400,
            image::Rgb([12, 34, 56]),
        ));
        let (pixels, transform) = image_tensor_data(&image);
        assert_eq!(pixels.len(), 3 * IMAGE_SIZE * IMAGE_SIZE);
        assert_eq!(pixels[0], 114.0);
        assert_eq!(pixels[IMAGE_SIZE * (IMAGE_SIZE / 4)], 12.0);
        let original = BoundingBox {
            x_min: 0.1,
            y_min: 0.2,
            x_max: 0.8,
            y_max: 0.9,
        };
        let mapped = transform.to_model_box(original);
        let restored = transform.to_original_box(mapped);
        assert!((restored.x_min - original.x_min * 800.0).abs() < 1e-3);
        assert!((restored.y_min - original.y_min * 400.0).abs() < 1e-3);
    }
}
