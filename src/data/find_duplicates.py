
from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import os

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/duplicate_analysis"

DATASETS = ["formulae_v1", "carescan_v1"]
SPLITS = ["train", "valid", "test"]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


def calculate_hash(image_path):
    with safe_path(image_path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get_source_name(image_path):
    return image_path.stem.split(".rf.")[0].lower()


exact_groups = defaultdict(list)
source_groups = defaultdict(list)

total_images = 0

for dataset in DATASETS:

    print(f"\nScanning {dataset}...")

    for split in SPLITS:

        images_path = RAW / dataset / split / "images"

        if not images_path.exists():
            continue

        for image in sorted(images_path.iterdir()):

            if not image.is_file():
                continue

            if image.suffix.lower() not in EXTENSIONS:
                continue

            total_images += 1

            record = {
                "dataset": dataset,
                "split": split,
                "filename": image.name,
                "path": image.relative_to(ROOT).as_posix()
            }

            image_hash = calculate_hash(image)
            source_name = get_source_name(image)

            exact_groups[image_hash].append(record)
            source_groups[source_name].append(record)

        print(f"Completed: {split}")


def analyze_groups(groups, report_name):

    repeated = {
        key: records
        for key, records in groups.items()
        if len(records) > 1
    }

    cross_dataset = 0
    cross_split = 0

    for records in repeated.values():

        datasets = {r["dataset"] for r in records}
        splits = {r["split"] for r in records}

        if len(datasets) > 1:
            cross_dataset += 1

        if len(splits) > 1:
            cross_split += 1

    involved_images = sum(
        len(records) for records in repeated.values()
    )

    extra_copies = sum(
        len(records) - 1 for records in repeated.values()
    )

    print(f"\n=== {report_name} ===")
    print("Repeated groups:", len(repeated))
    print("Images in repeated groups:", involved_images)
    print("Extra copies or candidates:", extra_copies)
    print("Cross-dataset groups:", cross_dataset)
    print("Cross-split groups:", cross_split)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT / f"{report_name}.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "group_key",
            "dataset",
            "split",
            "filename",
            "path"
        ])

        for key, records in repeated.items():

            for record in records:

                writer.writerow([
                    key,
                    record["dataset"],
                    record["split"],
                    record["filename"],
                    record["path"]
                ])

    print("Report saved:", report_path)


print("\n=== WashLens Duplicate Analysis ===")
print("Total images scanned:", total_images)

analyze_groups(exact_groups, "exact_duplicates")
analyze_groups(source_groups, "shared_source_candidates")

print("\nDuplicate analysis completed.")
