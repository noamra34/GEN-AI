
from pathlib import Path
from PIL import Image, ImageDraw
import csv
import random
import os

ROOT = Path(__file__).resolve().parents[2]

REPORT = (
    ROOT / "data/processed/duplicate_analysis"
    / "image_quality_report.csv"
)

OUTPUT = ROOT / "data/processed/quality_visuals"
OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


with REPORT.open(encoding="utf-8-sig") as file:
    records = list(csv.DictReader(file))


statuses = [
    "very_dark",
    "very_bright",
    "passed_basic_check"
]


for status in statuses:

    samples = []

    for split in ["train", "valid", "test"]:

        candidates = [
            row for row in records
            if row["status"] == status
            and row["split"] == split
        ]

        samples.extend(
            random.sample(
                candidates,
                min(4, len(candidates))
            )
        )

    if not samples:
        continue

    canvas = Image.new(
        "RGB", (1200, 1000), "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (10, 10),
        f"WashLens - {status}",
        fill="black"
    )

    for i, row in enumerate(samples):

        image_path = ROOT / row["path"]

        with Image.open(safe_path(image_path)) as img:
            image = img.convert("RGB")

        image.thumbnail((280, 270))

        x = (i % 4) * 300 + 10
        y = (i // 4) * 320 + 35

        canvas.paste(image, (x, y))

        draw.text(
            (x, y + 275),
            f'{row["dataset"]} | {row["split"]}',
            fill="black"
        )

        draw.text(
            (x, y + 290),
            f'Brightness: {float(row["brightness"]):.1f}',
            fill="black"
        )

    destination = OUTPUT / f"{status}.jpg"

    canvas.save(destination)

    print("Status:", status)
    print("Images displayed:", len(samples))
    print("Saved:", destination)
    print()

print("Quality visualization completed.")
