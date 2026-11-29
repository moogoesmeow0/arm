#!/usr/bin/env python3
"""Expand the local Open Images subset with balanced target-class samples."""

import argparse
import csv
import os
import random
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUBSET = ROOT / "vision/datasets/open-images-training-subset"
DEFAULT_METADATA = (
    Path.home() / ".cache/arm-open-images/train-images-boxable-with-rotation.csv"
)
DEFAULT_CLASS_DESCRIPTIONS = (
    Path.home() / ".cache/arm-open-images/class-descriptions-boxable.csv"
)
METADATA_URL = (
    "https://storage.googleapis.com/openimages/2018_04/train/"
    "train-images-boxable-with-rotation.csv"
)
TARGET_CLASSES = ("Coffee cup", "Plate", "Bowl", "Human face")
S3_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations_csv", type=Path, help="full Open Images V6 bbox CSV")
    parser.add_argument("--subset-dir", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--class-descriptions", type=Path)
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--target-per-class", type=int, default=1000)
    parser.add_argument(
        "--background-images",
        type=int,
        default=2000,
        help="target number of images with none of the four target classes",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_target_labels(class_descriptions):
    with class_descriptions.open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        name_to_id = {
            row["DisplayName"].strip().casefold(): row["LabelName"]
            for row in rows
        }
    missing = [name for name in TARGET_CLASSES if name.casefold() not in name_to_id]
    if missing:
        raise ValueError(f"class descriptions are missing target classes: {missing}")
    return {
        name_to_id[name.casefold()]: name
        for name in TARGET_CLASSES
    }


def current_class_ids(annotations_csv, labels):
    class_ids = {name: set() for name in TARGET_CLASSES}
    image_ids = set()
    with annotations_csv.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            image_id = row["ImageID"]
            image_ids.add(image_id)
            class_name = labels.get(row["LabelName"])
            if class_name:
                class_ids[class_name].add(image_id)
    return image_ids, class_ids


def sample_new_ids(source_csv, labels, existing_ids, current_ids, target_count, seed):
    needed = {
        name: max(0, target_count - len(current_ids[name]))
        for name in TARGET_CLASSES
    }
    reservoirs = {name: [] for name in TARGET_CLASSES}
    seen = {name: set() for name in TARGET_CLASSES}
    candidates_seen = {name: 0 for name in TARGET_CLASSES}
    rng = random.Random(seed)

    with source_csv.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            class_name = labels.get(row["LabelName"])
            if class_name is None or needed[class_name] == 0:
                continue
            image_id = row["ImageID"]
            if image_id in existing_ids or image_id in seen[class_name]:
                continue
            seen[class_name].add(image_id)
            candidates_seen[class_name] += 1
            reservoir = reservoirs[class_name]
            capacity = needed[class_name]
            if len(reservoir) < capacity:
                reservoir.append(image_id)
            else:
                replacement = rng.randrange(candidates_seen[class_name])
                if replacement < capacity:
                    reservoir[replacement] = image_id

    insufficient = {
        name: len(reservoirs[name])
        for name in TARGET_CLASSES
        if len(reservoirs[name]) < needed[name]
    }
    if insufficient:
        raise ValueError(f"not enough remaining images to reach targets: {insufficient}")
    return {
        image_id
        for reservoir in reservoirs.values()
        for image_id in reservoir
    }


def sample_background_ids(source_csv, labels, existing_ids, target_image_ids, target_count, seed):
    existing_background_count = len(existing_ids - target_image_ids)
    needed = max(0, target_count - existing_background_count)
    if needed == 0:
        return set()

    source_target_ids = set()
    with source_csv.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["LabelName"] in labels:
                source_target_ids.add(row["ImageID"])

    reservoir = []
    seen = set()
    candidates_seen = 0
    rng = random.Random(seed)
    with source_csv.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            image_id = row["ImageID"]
            if (
                image_id in existing_ids
                or image_id in source_target_ids
                or image_id in seen
            ):
                continue
            seen.add(image_id)
            candidates_seen += 1
            if len(reservoir) < needed:
                reservoir.append(image_id)
            else:
                replacement = rng.randrange(candidates_seen)
                if replacement < needed:
                    reservoir[replacement] = image_id

    if len(reservoir) < needed:
        raise ValueError(
            f"not enough target-free images to reach {target_count}: "
            f"found {existing_background_count + len(reservoir)}"
        )
    return set(reservoir)


def download_metadata(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    os.close(descriptor)
    try:
        request = Request(METADATA_URL, headers={"User-Agent": "vision-dataset-fetch/1.0"})
        with urlopen(request, timeout=90) as response, open(temporary_name, "wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def read_attribution(metadata_csv, selected_ids):
    rows = {}
    with metadata_csv.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        if not fields or "ImageID" not in fields:
            raise ValueError("metadata CSV is missing the ImageID column")
        for row in reader:
            if row["ImageID"] in selected_ids:
                rows[row["ImageID"]] = row
                if len(rows) == len(selected_ids):
                    break
    missing = selected_ids - set(rows)
    if missing:
        raise ValueError(f"metadata is missing {len(missing)} selected image IDs")
    return fields, rows


def download_one_image(image_id, image_directory):
    destination = image_directory / f"{image_id}.jpg"
    if destination.exists():
        with destination.open("rb") as file:
            if file.read(2) == b"\xff\xd8":
                return image_id
        raise ValueError(f"existing image is not a JPEG: {destination}")

    partial = destination.with_suffix(".jpg.part")
    request = Request(
        S3_IMAGE_URL.format(image_id=image_id),
        headers={"User-Agent": "vision-dataset-fetch/1.0"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output, length=256 * 1024)
            with partial.open("rb") as file:
                if file.read(2) != b"\xff\xd8":
                    raise ValueError(f"downloaded image is not a JPEG: {image_id}")
            os.replace(partial, destination)
            return image_id
        except (OSError, URLError, TimeoutError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(f"could not download image {image_id}")


def write_expanded_csvs(subset_dir, source_csv, metadata_rows, metadata_fields, new_ids):
    annotations_path = subset_dir / "annotations.csv"
    attribution_path = subset_dir / "image-attribution.csv"
    annotation_temp = temporary_csv_path(subset_dir, "annotations")
    attribution_temp = temporary_csv_path(subset_dir, "attribution")

    try:
        with annotations_path.open(newline="", encoding="utf-8") as existing, \
             annotation_temp.open("w", newline="", encoding="utf-8") as output:
            existing_reader = csv.DictReader(existing)
            fields = existing_reader.fieldnames
            if not fields:
                raise ValueError(f"{annotations_path} has no CSV header")
            writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(existing_reader)

            with source_csv.open(newline="", encoding="utf-8") as source:
                source_reader = csv.DictReader(source)
                if source_reader.fieldnames != fields:
                    raise ValueError("source and subset annotation CSV headers differ")
                found_ids = set()
                for row in source_reader:
                    if row["ImageID"] in new_ids:
                        writer.writerow(row)
                        found_ids.add(row["ImageID"])
            if found_ids != new_ids:
                raise ValueError(f"annotations missing {len(new_ids - found_ids)} selected IDs")

        with attribution_temp.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output, fieldnames=metadata_fields, lineterminator="\n"
            )
            writer.writeheader()
            if attribution_path.exists():
                with attribution_path.open(newline="", encoding="utf-8") as existing:
                    existing_reader = csv.DictReader(existing)
                    if existing_reader.fieldnames != metadata_fields:
                        raise ValueError(
                            "Open Images metadata and attribution CSV headers differ"
                        )
                    writer.writerows(existing_reader)
            writer.writerows(metadata_rows[image_id] for image_id in sorted(new_ids))

        os.replace(annotation_temp, annotations_path)
        os.replace(attribution_temp, attribution_path)
    finally:
        annotation_temp.unlink(missing_ok=True)
        attribution_temp.unlink(missing_ok=True)


def temporary_csv_path(directory, name):
    descriptor, path = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=directory)
    os.close(descriptor)
    return Path(path)


def initialize_subset(subset_dir, annotations_path, source_csv, class_descriptions_path):
    subset_dir.mkdir(parents=True, exist_ok=True)
    if not annotations_path.exists():
        with source_csv.open(newline="", encoding="utf-8") as source:
            fields = csv.DictReader(source).fieldnames
        if not fields:
            raise ValueError(f"{source_csv} has no CSV header")
        with annotations_path.open("w", newline="", encoding="utf-8") as output:
            csv.writer(output, lineterminator="\n").writerow(fields)
        print(f"Initialized {annotations_path} with source annotation headers.")

    subset_class_descriptions = subset_dir / "class-descriptions.csv"
    if not subset_class_descriptions.exists():
        if not class_descriptions_path.is_file():
            raise FileNotFoundError(
                f"class descriptions not found: {class_descriptions_path}"
            )
        shutil.copyfile(class_descriptions_path, subset_class_descriptions)


def main():
    args = parse_args()
    if args.target_per_class <= 0 or args.background_images < 0 or args.workers <= 0:
        raise ValueError("target-per-class and workers must be positive; background-images cannot be negative")

    subset_dir = args.subset_dir
    annotations_path = subset_dir / "annotations.csv"
    image_directory = subset_dir / "images"
    if not args.annotations_csv.is_file():
        raise FileNotFoundError(f"source annotations not found: {args.annotations_csv}")

    subset_class_descriptions = subset_dir / "class-descriptions.csv"
    class_descriptions_path = args.class_descriptions
    if class_descriptions_path is None:
        class_descriptions_path = (
            subset_class_descriptions
            if subset_class_descriptions.is_file()
            else DEFAULT_CLASS_DESCRIPTIONS
        )
    initialize_subset(
        subset_dir,
        annotations_path,
        args.annotations_csv,
        class_descriptions_path,
    )
    labels = load_target_labels(class_descriptions_path)
    existing_ids, existing_by_class = current_class_ids(annotations_path, labels)
    print(f"Current subset: {len(existing_ids)} images")
    for name in TARGET_CLASSES:
        print(f"  {name}: {len(existing_by_class[name])}")
    existing_target_ids = set().union(*existing_by_class.values())
    existing_background_count = len(existing_ids - existing_target_ids)
    print(f"  target-free background images: {existing_background_count}")

    new_target_ids = sample_new_ids(
        args.annotations_csv,
        labels,
        existing_ids,
        existing_by_class,
        args.target_per_class,
        args.seed,
    )
    new_background_ids = sample_background_ids(
        args.annotations_csv,
        labels,
        existing_ids,
        existing_target_ids,
        args.background_images,
        args.seed + 1,
    )
    new_ids = new_target_ids | new_background_ids
    if not new_ids:
        print("The subset already meets the requested target and background counts.")
        return
    print(
        f"Selected {len(new_target_ids)} target-class and "
        f"{len(new_background_ids)} target-free images."
    )

    if not args.metadata_csv.is_file():
        print(f"Downloading Open Images metadata to {args.metadata_csv}")
        download_metadata(args.metadata_csv)
    metadata_fields, metadata_rows = read_attribution(args.metadata_csv, new_ids)

    image_directory.mkdir(parents=True, exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_one_image, image_id, image_directory): image_id
            for image_id in sorted(new_ids)
        }
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except Exception as error:
                errors.append((futures[future], error))
            if index % 100 == 0 or index == len(futures):
                print(f"Downloaded {index}/{len(futures)} additional images.")
    if errors:
        details = "; ".join(f"{image_id}: {error}" for image_id, error in errors[:10])
        raise RuntimeError(f"{len(errors)} image downloads failed: {details}")

    write_expanded_csvs(
        subset_dir,
        args.annotations_csv,
        metadata_rows,
        metadata_fields,
        new_ids,
    )
    final_ids, final_by_class = current_class_ids(annotations_path, labels)
    final_target_ids = set().union(*final_by_class.values())
    print(f"Expanded subset: {len(final_ids)} images")
    for name in TARGET_CLASSES:
        print(f"  {name}: {len(final_by_class[name])}")
    print(f"  target-free background images: {len(final_ids - final_target_ids)}")


if __name__ == "__main__":
    main()
