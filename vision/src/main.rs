use std::{env, process};

use anyhow::{Context, Result, bail};
use burn::{module::Module, tensor::Device};
use image::ImageReader;
use vision::{DetectionModel, OpenImagesDataset, detect_frame, train_open_images};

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
            for detection in detect_frame(&model, &frame, 0.5)? {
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
            Ok(())
        }
        _ => {
            bail!(
                "usage:\n  vision train <image-dir> <annotations.csv> \
                 <class-descriptions.csv> <checkpoint> [epochs] [max-images]\n  \
                 vision detect <image-file> <checkpoint>"
            )
        }
    }
}

fn required_arg(args: &mut impl Iterator<Item = String>, name: &str) -> Result<String> {
    args.next().with_context(|| format!("missing {name}"))
}
