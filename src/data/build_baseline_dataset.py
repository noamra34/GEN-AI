
from pathlib import Path
from collections import Counter, defaultdict
import csv
import os
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
LABELS = PROCESSED / "normalized_labels_v1"

MANIFEST = (
    PROCESSED / "quality_review"
    / "deduplicated_manifest.csv"
)

OUTPUT = PROCESSED / "washlens_baseline_v1"
BUILD = PROCESSED / "washlens_baseline_v1_building"

SPLITS = ["train", "valid", "test"]
DATASETS = ["formulae_v1", "carescan_v1"]


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


def write_csv(path, fields, rows):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# Load selected images
with MANIFEST.open(
    encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))


# Prevent accidental overwriting
if OUTPUT.exists() or BUILD.exists():
    raise FileExistsError(
        "Output or unfinished build already exists. "
        "Check it before running again."
    )


# Load original class names
source_classes = {}

for dataset in DATASETS:

    config = yaml.safe_load(
        (RAW / dataset / "data.yaml").read_text(
            encoding="utf-8"
        )
    )

    names = config["names"]

    if isinstance(names, dict):
        names = {
            int(key): value
            for key, value in names.items()
        }
    else:
        names = dict(enumerate(names))

    source_classes[dataset] = names


# Create unified class IDs
class_names = sorted({
    name
    for names in source_classes.values()
    for name in names.values()
})

class_to_id = {
    name: index
    for index, name in enumerate(class_names)
}

print("Unified classes:", len(class_names))


# Check known source-group leakage
group_splits = defaultdict(set)

for row in records:

    split = row["new_split"]

    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")

    group_splits[row["source_group"]].add(split)

if any(len(s) > 1 for s in group_splits.values()):
    raise ValueError("Source group leakage detected")


# Create dataset folders
for split in SPLITS:

    (BUILD / split / "images").mkdir(
        parents=True, exist_ok=True
    )

    (BUILD / split / "labels").mkdir(
        parents=True, exist_ok=True
    )


# Statistics
image_counts = Counter()
object_counts = Counter()
class_counts = defaultdict(Counter)
class_image_counts = defaultdict(Counter)

output_records = []


# Process all selected images
for index, row in enumerate(records, start=1):

    dataset = row["dataset"]
    split = row["new_split"]

    source_image = ROOT / row["path"]

    source_label = (
        LABELS / dataset / row["old_split"]
        / "labels"
        / (Path(row["filename"]).stem + ".txt")
    )

    # Short and unique filenames
    new_stem = f"washlens_{index:06d}"

    image_name = (
        new_stem + source_image.suffix.lower()
    )

    label_name = new_stem + ".txt"

    destination_image = (
        BUILD / split / "images" / image_name
    )

    destination_label = (
        BUILD / split / "labels" / label_name
    )

    # Read and remap annotations
    new_lines = []
    present_classes = set()

    for line in safe_path(source_label).read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid annotation: {source_label}"
            )

        old_id = int(parts[0])

        class_name = source_classes[dataset][old_id]
        new_id = class_to_id[class_name]

        new_line = (
            str(new_id) + " " + " ".join(parts[1:])
        )

        new_lines.append(new_line)

        class_counts[split][class_name] += 1
        object_counts[split] += 1
        present_classes.add(class_name)

    # Copy image without modifying original
    shutil.copyfile(
        safe_path(source_image),
        destination_image
    )

    # Write unified labels
    destination_label.write_text(
        "\n".join(new_lines)
        + ("\n" if new_lines else ""),
        encoding="utf-8"
    )

    image_counts[split] += 1

    for name in present_classes:
        class_image_counts[split][name] += 1

    output_records.append({
        **row,
        "output_image": f"{split}/images/{image_name}",
        "output_label": f"{split}/labels/{label_name}"
    })

    if index % 1000 == 0:
        print(f"Processed {index}/{len(records)}")


# Verify all training classes are present
missing_train = [
    name for name in class_names
    if class_counts["train"][name] == 0
]

if missing_train:
    raise ValueError(
        f"Missing training classes: {missing_train}"
    )


# Create YOLO data.yaml
config = {
    "path": OUTPUT.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(class_names),
    "names": class_names
}

with (BUILD / "data.yaml").open(
    "w", encoding="utf-8"
) as f:
    yaml.safe_dump(config, f, sort_keys=False)


# Save class mapping
mapping_rows = []

for dataset, names in source_classes.items():

    for old_id, name in names.items():

        mapping_rows.append({
            "dataset": dataset,
            "old_class_id": old_id,
            "new_class_id": class_to_id[name],
            "class_name": name
        })

write_csv(
    BUILD / "class_mapping.csv",
    [
        "dataset",
        "old_class_id",
        "new_class_id",
        "class_name"
    ],
    mapping_rows
)


# Save class distribution
distribution = []

for split in SPLITS:

    for name in class_names:

        distribution.append({
            "split": split,
            "class_id": class_to_id[name],
            "class_name": name,
            "objects": class_counts[split][name],
            "images": class_image_counts[split][name]
        })

write_csv(
    BUILD / "class_distribution.csv",
    [
        "split",
        "class_id",
        "class_name",
        "objects",
        "images"
    ],
    distribution
)


# Save dataset provenance
write_csv(
    BUILD / "dataset_manifest.csv",
    list(output_records[0].keys()),
    output_records
)


# Publish completed dataset
BUILD.rename(OUTPUT)


# Print final summary
print("\n=== WashLens Baseline Dataset ===")

for split in SPLITS:

    present = [
        name for name in class_names
        if class_counts[split][name] > 0
    ]

    missing = [
        name for name in class_names
        if class_counts[split][name] == 0
    ]

    print(f"\n{split.upper()}")
    print("Images:", image_counts[split])
    print("Objects:", object_counts[split])
    print("Classes present:", len(present))
    print("Missing classes:", missing)

print("\nTotal images:", sum(image_counts.values()))
print("Total objects:", sum(object_counts.values()))
print("Total classes:", len(class_names))

print("\nDataset saved:", OUTPUT)
print("Known source-group leakage: 0")
print("Original files were not modified.")
print("Dataset build completed successfully.")
