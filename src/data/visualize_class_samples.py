
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageOps
import csv
import random
import yaml

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/washlens_baseline_v1"
OUTPUT = ROOT / "data/processed/class_samples"

OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CLASS = 8
random.seed(42)

# Load unified class names
config = yaml.safe_load(
    (DATASET / "data.yaml").read_text(encoding="utf-8")
)

names = config["names"]

if isinstance(names, dict):
    names = [names[i] for i in range(len(names))]

# Read dataset manifest
with (DATASET / "dataset_manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))

samples = defaultdict(list)

# Collect objects from training images only
for row in records:

    if row["new_split"] != "train":
        continue

    image_path = DATASET / row["output_image"]
    label_path = DATASET / row["output_label"]

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        parts = line.split()

        class_id = int(parts[0])
        box = tuple(float(x) for x in parts[1:])

        samples[class_id].append({
            "image": image_path,
            "box": box,
            "group": row["source_group"],
            "dataset": row["dataset"]
        })


def crop_symbol(image, box):

    width, height = image.size
    xc, yc, bw, bh = box

    padding = 0.12

    left = max(
        0, int((xc - bw / 2 - bw * padding) * width)
    )

    top = max(
        0, int((yc - bh / 2 - bh * padding) * height)
    )

    right = min(
        width, int((xc + bw / 2 + bw * padding) * width) + 1
    )

    bottom = min(
        height, int((yc + bh / 2 + bh * padding) * height) + 1
    )

    return image.crop((left, top, right, bottom))


# Create one contact sheet per class
for class_id, class_name in enumerate(names):

    candidates = samples[class_id]
    random.shuffle(candidates)

    chosen = []
    used_groups = set()

    # Prefer examples from different source groups
    for item in candidates:

        if item["group"] in used_groups:
            continue

        chosen.append(item)
        used_groups.add(item["group"])

        if len(chosen) == SAMPLES_PER_CLASS:
            break

    # If there are few source groups, fill remaining slots
    if len(chosen) < SAMPLES_PER_CLASS:

        for item in candidates:

            if item not in chosen:
                chosen.append(item)

            if len(chosen) == SAMPLES_PER_CLASS:
                break

    canvas = Image.new(
        "RGB", (1200, 700), "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (20, 15),
        f"Class {class_id}: {class_name}",
        fill="black"
    )

    draw.text(
        (20, 40),
        f"Training objects: {len(candidates)} | "
        f"Source groups: "
        f"{len({x['group'] for x in candidates})}",
        fill="black"
    )

    for i, item in enumerate(chosen):

        col = i % 4
        row = i // 4

        x = col * 300 + 15
        y = row * 310 + 75

        with Image.open(item["image"]) as image:

            image = image.convert("RGB")

            symbol = crop_symbol(image, item["box"])

            symbol = ImageOps.contain(
                symbol,
                (270, 245),
                method=Image.Resampling.LANCZOS
            )

        canvas.paste(
            symbol,
            (
                x + (270 - symbol.width) // 2,
                y + (245 - symbol.height) // 2
            )
        )

        draw.rectangle(
            (x, y, x + 270, y + 245),
            outline="gray"
        )

        draw.text(
            (x, y + 252),
            item["dataset"],
            fill="black"
        )

        draw.text(
            (x, y + 270),
            item["image"].name,
            fill="black"
        )

    filename = f"{class_id:02d}_{class_name}.jpg"

    canvas.save(OUTPUT / filename, quality=95)

    print(
        f"{class_name}: "
        f"{len(candidates)} objects | "
        f"{len(chosen)} samples"
    )

print("\nClass visualization completed.")
print("Classes:", len(names))
print("Output folder:", OUTPUT)
