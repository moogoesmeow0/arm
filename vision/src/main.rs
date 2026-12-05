use std::{
    env,
    path::{Path, PathBuf},
    process,
};

use anyhow::{Context, Result, bail};
use burn::{module::Module, tensor::Device};
use image::ImageReader;
use vision::{
    DetectionModel, OpenImagesDataset, annotate_frame, detect_frame, evaluate_open_images,
    train_open_images,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("train") => {
            let image_directory = required_arg(&mut args, "image directory")?;
            let annotations = required_arg(&mut args, "Open Images annotations CSV")?;
            let class_descriptions = required_arg(&mut args, "class descriptions CSV")?;
            let checkpoint = required_arg(&mut args, "checkpoint path")?;
            let epochs = args
                .next()
                .map(|value| value.parse())
                .transpose()
                .context("epochs must be a positive integer")?
                .unwrap_or(10);
            let max_images = args
                .next()
                .map(|value| value.parse())
                .transpose()
                .context("max-images must be a positive integer")?
                .unwrap_or(5_000);
            if args.next().is_some() {
                bail!("unexpected extra arguments");
            }
            let dataset = OpenImagesDataset::load(
                image_directory,
                annotations,
                class_descriptions,
                max_images,
            )?;
            println!("training on {} annotated images", dataset.len());
            train_open_images(&dataset, epochs, checkpoint)
        }
        Some("detect") => {
            let image_path = required_arg(&mut args, "image path")?;
            let checkpoint = required_arg(&mut args, "checkpoint path")?;
            let first_option = args.next();
            let (output_path, threshold_arg) = match first_option {
                Some(value) => match value.parse::<f32>() {
                    Ok(_) => (default_output_path(&image_path), Some(value)),
                    Err(_) => (PathBuf::from(value), args.next()),
                },
                None => (default_output_path(&image_path), None),
            };
            let confidence_threshold = threshold_arg
                .map(|value| value.parse::<f32>())
                .transpose()
                .context("confidence threshold must be between 0 and 1")?
                .unwrap_or(0.5);
            if args.next().is_some() {
                bail!("unexpected extra arguments");
            }
            let frame = ImageReader::open(&image_path)
                .with_context(|| format!("failed to open image {}", image_path))?
                .decode()
                .context("failed to decode image")?;
            let device = Device::flex();
            let model = DetectionModel::new(&device)
                .try_load_file(checkpoint)
                .context("failed to load Burn checkpoint")?;
            let detections = detect_frame(&model, &frame, confidence_threshold)?;
            for detection in &detections {
                let bounds = detection.bounding_box;
                println!(
                    "{} confidence={:.3} box=({:.1},{:.1})-({:.1},{:.1})",
                    detection.class.name(),
                    detection.confidence,
                    bounds.x_min,
                    bounds.y_min,
                    bounds.x_max,
                    bounds.y_max
                );
            }
            if detections.is_empty() {
                println!("No detections above confidence threshold.");
            }
            annotate_frame(&frame, &detections)
                .save(&output_path)
                .with_context(|| {
                    format!("failed to save annotated image {}", output_path.display())
                })?;
            println!("Annotated image saved to {}", output_path.display());
            Ok(())
        }
        Some("evaluate") => {
            let image_directory = required_arg(&mut args, "image directory")?;
            let annotations = required_arg(&mut args, "Open Images annotations CSV")?;
            let class_descriptions = required_arg(&mut args, "class descriptions CSV")?;
            let checkpoint = required_arg(&mut args, "checkpoint path")?;
            let max_images = args
                .next()
                .map(|value| value.parse())
                .transpose()
                .context("max-images must be a positive integer")?
                .unwrap_or(10_000);
            let max_eval_images = args
                .next()
                .map(|value| value.parse())
                .transpose()
                .context("max-eval-images must be a positive integer")?
                .unwrap_or(1_000);
            if args.next().is_some() {
                bail!("unexpected extra arguments");
            }
            let dataset = OpenImagesDataset::load(
                image_directory,
                annotations,
                class_descriptions,
                max_images,
            )?;
            println!("loaded {} annotated images", dataset.len());
            let device = Device::flex();
            let model = DetectionModel::new(&device)
                .try_load_file(checkpoint)
                .context("failed to load Burn checkpoint")?;
            evaluate_open_images(&model, &dataset, max_eval_images)
        }
        _ => {
            bail!(
                "usage:\n  vision train <image-dir> <annotations.csv> \
                 <class-descriptions.csv> <checkpoint> [epochs] [max-images]\n  \
                 vision evaluate <image-dir> <annotations.csv> <class-descriptions.csv> \
                 <checkpoint> [max-images] [max-eval-images-per-split]\n  \
                 vision detect <image-file> <checkpoint> [output-image] \
                 [confidence-threshold]"
            )
        }
    }
}

fn default_output_path(image_path: &str) -> PathBuf {
    let path = Path::new(image_path);
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!("{stem}-detections.png"))
}

fn required_arg(args: &mut impl Iterator<Item = String>, name: &str) -> Result<String> {
    args.next().with_context(|| format!("missing {name}"))
}
