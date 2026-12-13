
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import os
import yaml

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed/normalized_labels_v1"
OUTPUT = ROOT / "data/processed/visual_checks"

DATASETS = ["formulae_v1", "carescan_v1"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)


# Support long Windows paths
def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


def read_rows(path):
    return [
        line.split()
        for line in safe_path(path).read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def draw_labels(image_path, rows, classes):

    with Image.open(safe_path(image_path)) as original:
        image = original.convert("RGB")

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    width, height = image.size

    for row in rows:

        class_id = int(row[0])
        x, y, w, h = map(float, row[1:])

        # Convert normalized coordinates to pixels
        x_min = (x - w / 2) * width
        y_min = (y - h / 2) * height
        x_max = (x + w / 2) * width
        y_max = (y + h / 2) * height

        # Draw bounding box
        draw.rectangle(
            [x_min, y_min, x_max, y_max],
            outline="lime",
            width=3
        )

        # Draw class name
        label = classes[class_id]
        text_y = max(0, y_min - 14)

        draw.text(
            (max(0, x_min), text_y),
            label,
            fill="lime",
            font=font,
            stroke_width=2,
            stroke_fill="black"
        )

    return image


for dataset in DATASETS:

    config = yaml.safe_load(
        (RAW / dataset / "data.yaml").read_text(
            encoding="utf-8"
        )
    )

    classes = config["names"]
    images_path = RAW / dataset / "train/images"

    images = sorted(
        p for p in images_path.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    random.shuffle(images)

    saved = {"polygon": 0, "box": 0}
    limits = {"polygon": 3, "box": 2}

    for image_path in images:

        filename = image_path.stem + ".txt"

        raw_label = (
            RAW / dataset / "train/labels" / filename
        )

        processed_label = (
            PROCESSED / dataset / "train/labels" / filename
        )

        original_rows = read_rows(raw_label)
        processed_rows = read_rows(processed_label)

        if not processed_rows:
            continue

        if len(original_rows) != len(processed_rows):
            raise ValueError("Annotation count mismatch")

        has_polygon = any(
            len(row) > 5 for row in original_rows
        )

        kind = "polygon" if has_polygon else "box"

        if saved[kind] >= limits[kind]:
            continue

        image = draw_labels(
            image_path, processed_rows, classes
        )

        saved[kind] += 1

        destination = OUTPUT / dataset
        destination.mkdir(parents=True, exist_ok=True)

        output_file = (
            destination / f"{kind}_{saved[kind]}.jpg"
        )

        image.save(output_file)

        print("Source:", image_path.name)
        print("Saved:", output_file)

        if saved == limits:
            break

    print(f"\n{dataset}: {saved}\n")

print("Visualization completed.")
