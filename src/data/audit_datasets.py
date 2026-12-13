
from pathlib import Path
import yaml
from collections import Counter

# Find the project root
ROOT = Path(__file__).resolve().parents[2]

# Define dataset paths
FORMULAE_PATH = ROOT / "data/raw/formulae_v1"
CARESCAN_PATH = ROOT / "data/raw/carescan_v1"


def load_classes(dataset_path):
    with open(dataset_path / "data.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["names"]


# Load classes
formulae_classes = set(load_classes(FORMULAE_PATH))
carescan_classes = set(load_classes(CARESCAN_PATH))

# Compare classes
shared_classes = formulae_classes & carescan_classes
only_formulae = formulae_classes - carescan_classes
only_carescan = carescan_classes - formulae_classes
all_classes = formulae_classes | carescan_classes

# Print results
print("=== WashLens Dataset Audit ===")

print("FormulaE classes:", len(formulae_classes))
print("CareScan classes:", len(carescan_classes))
print("Shared classes:", len(shared_classes))
print("Total unique classes:", len(all_classes))

print("\nOnly in FormulaE:", sorted(only_formulae))
print("Only in CareScan:", sorted(only_carescan))

def count_dataset(dataset_path):
    classes = load_classes(dataset_path)
    class_counts = Counter()

    total_images = 0
    missing_labels = 0
    invalid_rows = 0

    for split in ["train", "valid", "test"]:

        images_path = dataset_path / split / "images"
        labels_path = dataset_path / split / "labels"

        if not images_path.exists():
            print(f"{split}: folder not found")
            continue

        images = [
            file for file in images_path.iterdir()
            if file.is_file() and file.suffix.lower()
            in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
        ]

        total_images += len(images)
        print(f"{split}: {len(images)} images")

        for image in images:
            label_file = labels_path / f"{image.stem}.txt"

            if not label_file.exists():
                missing_labels += 1
                continue

            with open(label_file, encoding="utf-8") as file:
                for line in file:
                    parts = line.split()

                    if not parts:
                        continue

                    if len(parts) != 5:
                        invalid_rows += 1
                        continue

                    try:
                        class_id = int(parts[0])
                    except ValueError:
                        invalid_rows += 1
                        continue

                    if 0 <= class_id < len(classes):
                        class_name = classes[class_id]
                        class_counts[class_name] += 1
                    else:
                        invalid_rows += 1

    print("Total images:", total_images)
    print("Total objects:", sum(class_counts.values()))
    print("Missing label files:", missing_labels)
    print("Invalid annotation rows:", invalid_rows)

    return class_counts


print("\n=== FormulaE Statistics ===")
formulae_counts = count_dataset(FORMULAE_PATH)

print("\n=== CareScan Statistics ===")
carescan_counts = count_dataset(CARESCAN_PATH)


print("\n=== Combined Class Distribution ===")

combined_counts = formulae_counts + carescan_counts

for name in sorted(all_classes, key=lambda x: combined_counts[x]):
    print(
        f"{name:55} "
        f"FormulaE: {formulae_counts[name]:5} "
        f"CareScan: {carescan_counts[name]:5} "
        f"Total: {combined_counts[name]:5}"
    )


def inspect_invalid_labels(dataset_path):
    classes = load_classes(dataset_path)
    reasons = Counter()

    for split in ["train", "valid", "test"]:
        images_path = dataset_path / split / "images"
        labels_path = dataset_path / split / "labels"

        if not images_path.exists():
            continue

        for image in images_path.iterdir():
            if image.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".webp", ".bmp"
            ] or not image.is_file():
                continue

            label_file = labels_path / f"{image.stem}.txt"

            if not label_file.exists():
                continue

            for line in label_file.read_text(
                encoding="utf-8"
            ).splitlines():

                parts = line.split()

                if not parts:
                    continue

                reason = None

                if len(parts) != 5:
                    reason = f"Unexpected number of values: {len(parts)}"

                else:
                    try:
                        class_id = int(parts[0])

                        if not 0 <= class_id < len(classes):
                            reason = "Class ID out of range"

                    except ValueError:
                        reason = "Invalid class ID"

                if reason:
                    reasons[reason] += 1

                    if reasons[reason] <= 3:
                        print("\nFile:", label_file)
                        print("Reason:", reason)
                        print("Content:", line)

    print("\nError summary:")

    for reason, count in reasons.most_common():
        print(f"{reason}: {count}")

    print("Total rejected rows:", sum(reasons.values()))


print("\n=== FormulaE Annotation Investigation ===")
inspect_invalid_labels(FORMULAE_PATH)

print("\n=== CareScan Annotation Investigation ===")
inspect_invalid_labels(CARESCAN_PATH)
