
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw
import csv
import random
import os

ROOT = Path(__file__).resolve().parents[2]

REPORT = (
    ROOT / "data/processed/duplicate_analysis"
    / "shared_source_candidates.csv"
)

OUTPUT = (
    ROOT / "data/processed/duplicate_visuals"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

groups = defaultdict(list)


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


# Read the duplicate analysis report
with REPORT.open(encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        groups[row["group_key"]].append(row)


# Select groups shared between both datasets
shared_groups = [
    key for key, records in groups.items()
    if len({r["dataset"] for r in records}) > 1
]

selected = random.sample(
    sorted(shared_groups),
    min(5, len(shared_groups))
)


for index, key in enumerate(selected, start=1):

    records = groups[key]

    # Include examples from both datasets and
    # different splits when available
    buckets = defaultdict(list)

    for record in records:
        bucket = (record["dataset"], record["split"])
        buckets[bucket].append(record)

    samples = [
        random.choice(items)
        for items in buckets.values()
    ]

    remaining = [
        r for r in records if r not in samples
    ]

    samples += random.sample(
        remaining,
        min(8 - len(samples), len(remaining))
    )

    # Create a comparison grid
    canvas = Image.new(
        "RGB", (1000, 600), "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (10, 10),
        f"Source: {key[:95]} | Total: {len(records)}",
        fill="black"
    )

    for i, record in enumerate(samples):

        image_path = ROOT / record["path"]

        with Image.open(safe_path(image_path)) as original:
            image = original.convert("RGB")

        image.thumbnail((240, 240))

        x = (i % 4) * 250
        y = (i // 4) * 280 + 30

        canvas.paste(image, (x + 5, y))

        draw.text(
            (x + 5, y + 245),
            f'{record["dataset"]} | {record["split"]}',
            fill="black"
        )

    destination = OUTPUT / f"group_{index}.jpg"

    canvas.save(destination)

    print("Source:", key)
    print("Total images:", len(records))
    print("Saved:", destination)
    print()

print("Visualization completed.")
