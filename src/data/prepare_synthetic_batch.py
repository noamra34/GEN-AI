
from pathlib import Path
import csv
import random
import shutil

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data/processed/washlens_baseline_v1"
)

OUTPUT = (
    ROOT / "data/processed/synthetic_batch_001"
)

# Change this number to increase the batch size.
# Use 0 to select all eligible training images.
NUM_IMAGES = 25

random.seed(42)

if OUTPUT.exists():
    raise FileExistsError(
        "Batch folder already exists."
    )

# Read the dataset manifest
with (DATASET / "dataset_manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))

# Select training images only
train_records = [
    row for row in records
    if row["new_split"] == "train"
    and (DATASET / row["output_label"]).stat().st_size > 0
]

random.shuffle(train_records)

# Prefer different source groups
selected = []
used_groups = set()

target = (
    len(train_records)
    if NUM_IMAGES == 0
    else min(NUM_IMAGES, len(train_records))
)

for row in train_records:

    group = row["source_group"]

    if group in used_groups:
        continue

    selected.append(row)
    used_groups.add(group)

    if len(selected) == target:
        break

# Fill remaining slots if necessary
selected_paths = {
    row["output_image"] for row in selected
}

if len(selected) < target:

    for row in train_records:

        if row["output_image"] in selected_paths:
            continue

        selected.append(row)

        if len(selected) == target:
            break

OUTPUT.mkdir(parents=True)

# Copy images and matching labels
for row in selected:

    image_path = DATASET / row["output_image"]
    label_path = DATASET / row["output_label"]

    shutil.copy2(
        image_path, OUTPUT / image_path.name
    )

    shutil.copy2(
        label_path, OUTPUT / label_path.name
    )

# Save provenance information
with (OUTPUT / "batch_manifest.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(selected)

print("=== WashLens Synthetic Batch ===")
print("Eligible training images:", len(train_records))
print("Selected images:", len(selected))
print("Matching labels:", len(selected))
print("Source groups:", len(used_groups))
print("Validation images selected: 0")
print("Test images selected: 0")
print("Output folder:", OUTPUT)
print("Batch preparation completed!")
