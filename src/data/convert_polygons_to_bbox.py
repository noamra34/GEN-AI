
from pathlib import Path
from collections import Counter
import math
import yaml
import os

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/normalized_labels_v1"

DATASETS = ["formulae_v1", "carescan_v1"]
SPLITS = ["train", "valid", "test"]


def polygon_to_bbox(coords):
    xs = coords[0::2]
    ys = coords[1::2]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    return [
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        x_max - x_min,
        y_max - y_min
    ]


def convert_row(line, num_classes):
    parts = line.split()

    class_id = int(parts[0])
    coords = [float(value) for value in parts[1:]]

    if not 0 <= class_id < num_classes:
        raise ValueError("Invalid class ID")

    if not all(
        math.isfinite(v) and 0 <= v <= 1
        for v in coords
    ):
        raise ValueError("Invalid coordinates")

    if len(coords) == 4:
        box = coords
        status = "original_boxes"

    elif len(coords) >= 6 and len(coords) % 2 == 0:

        points = list(zip(coords[0::2], coords[1::2]))

        area = abs(sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2)
            in zip(points, points[1:] + points[:1])
        )) / 2

        if len(set(points)) < 3 or area <= 0:
            raise ValueError("Invalid polygon")

        box = polygon_to_bbox(coords)
        status = "converted_polygons"

    else:
        raise ValueError("Unknown annotation format")

    x, y, w, h = box
    tolerance = 1e-6

    if (
        w <= 0 or h <= 0
        or x - w / 2 < -tolerance
        or y - h / 2 < -tolerance
        or x + w / 2 > 1 + tolerance
        or y + h / 2 > 1 + tolerance
    ):
        raise ValueError("Invalid bounding box")

    if status == "original_boxes":
        return " ".join(parts), status

    new_line = str(class_id) + " " + " ".join(
        f"{value:.15g}" for value in box
    )

    return new_line, status


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    pending_files = {}
    statistics = {}

    for dataset in DATASETS:

        config = yaml.safe_load(
            (RAW / dataset / "data.yaml").read_text(
                encoding="utf-8"
            )
        )

        num_classes = len(config["names"])
        counts = Counter()

        for split in SPLITS:

            source = RAW / dataset / split / "labels"

            if not source.exists():
                continue

            for label_file in sorted(source.glob("*.txt")):

                new_lines = []

                for line_number, line in enumerate(
                    label_file.read_text(
                        encoding="utf-8"
                    ).splitlines(), start=1
                ):
                    if not line.strip():
                        continue

                    try:
                        new_line, status = convert_row(
                            line, num_classes
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"{label_file}:{line_number}: {error}"
                        ) from error

                    new_lines.append(new_line)
                    counts[status] += 1

                destination = (
                    OUTPUT / dataset / split
                    / "labels" / label_file.name
                )

                pending_files[destination] = (
                    "\n".join(new_lines)
                    + ("\n" if new_lines else "")
                )

        statistics[dataset] = counts

    # Write files only after all rows pass validation
    
    for destination, content in pending_files.items():

        # Support long file paths on Windows
        if os.name == "nt":
            destination = Path("\\\\?\\" + str(destination))

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )
        destination.write_text(content, encoding="utf-8")


    for dataset, counts in statistics.items():
        print(f"\n=== {dataset} ===")
        print("Original boxes:", counts["original_boxes"])
        print("Converted polygons:", counts["converted_polygons"])
        print("Total annotations:", sum(counts.values()))

    print("\nLabel files saved:", len(pending_files))
    print("Output:", OUTPUT)
    print("Conversion completed successfully.")


if __name__ == "__main__":
    main()
