
from pathlib import Path
from collections import Counter, defaultdict
import csv
import os
import yaml

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"

LABELS = (
    ROOT / "data/processed/normalized_labels_v1"
)

ANALYSIS = (
    ROOT / "data/processed/duplicate_analysis"
)

REPORT = ANALYSIS / "shared_source_candidates.csv"

DATASETS = ["formulae_v1", "carescan_v1"]


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


# Load the class names for each dataset
classes = {}

for dataset in DATASETS:
    config = yaml.safe_load(
        (RAW / dataset / "data.yaml").read_text(
            encoding="utf-8"
        )
    )

    classes[dataset] = config["names"]


# Store statistics
object_counts = Counter()
image_counts = Counter()
class_groups = defaultdict(set)

all_groups = set()
seen_images = set()


with REPORT.open(encoding="utf-8-sig") as file:

    for record in csv.DictReader(file):

        dataset = record["dataset"]
        split = record["split"]
        group = record["group_key"]

        image_path = ROOT / record["path"]

        if record["path"] in seen_images:
            raise ValueError("Repeated image in report")

        seen_images.add(record["path"])
        all_groups.add(group)

        label_path = (
            LABELS / dataset / split / "labels"
            / f"{image_path.stem}.txt"
        )

        present_classes = set()

        for line in safe_path(label_path).read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid label: {label_path}"
                )

            class_id = int(parts[0])
            class_name = classes[dataset][class_id]

            object_counts[class_name] += 1
            present_classes.add(class_name)

            class_groups[class_name].add(group)

        for name in present_classes:
            image_counts[name] += 1


# Check that all expected images were included
if len(seen_images) != 11294:
    raise ValueError("Unexpected image count")


all_classes = set().union(*classes.values())

output = ANALYSIS / "class_source_coverage.csv"

print("=== WashLens Source Coverage ===")
print("Images analyzed:", len(seen_images))
print("Source-name groups:", len(all_groups))
print("Total annotations:", sum(object_counts.values()))

with output.open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "class_name",
        "objects",
        "images",
        "source_groups"
    ])

    for name in sorted(
        all_classes,
        key=lambda n: (len(class_groups[n]), n)
    ):

        groups_count = len(class_groups[name])

        writer.writerow([
            name,
            object_counts[name],
            image_counts[name],
            groups_count
        ])

        print(
            f"{name}\n"
            f"  Objects: {object_counts[name]} | "
            f"Images: {image_counts[name]} | "
            f"Groups: {groups_count}"
        )

print("\n=== Coverage Warnings ===")

for name in sorted(all_classes):

    count = len(class_groups[name])

    if count < 3:
        print(f"{name}: only {count} source groups")

print("\nReport saved:", output)
