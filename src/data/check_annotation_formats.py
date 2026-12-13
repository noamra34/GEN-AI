
from pathlib import Path
from collections import Counter
import math
import yaml

ROOT = Path(__file__).resolve().parents[2]

DATASETS = [
    ROOT / "data/raw/formulae_v1",
    ROOT / "data/raw/carescan_v1"
]


def polygon_to_bbox(coords):
    xs = coords[0::2]
    ys = coords[1::2]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    width = x_max - x_min
    height = y_max - y_min

    return x_center, y_center, width, height


def inspect_row(line, num_classes):
    parts = line.split()

    try:
        class_id = int(parts[0])
        coords = [float(x) for x in parts[1:]]
    except (ValueError, IndexError):
        return "invalid_values"

    if not 0 <= class_id < num_classes:
        return "invalid_class"

    if not all(math.isfinite(x) for x in coords):
        return "invalid_coordinates"

    if not all(0 <= x <= 1 for x in coords):
        return "out_of_range_coordinates"

    if len(coords) == 4:
        x, y, w, h = coords

        if w <= 0 or h <= 0:
            return "invalid_box_size"

        tolerance = 1e-6

        if (
            x - w / 2 < -tolerance
            or y - h / 2 < -tolerance
            or x + w / 2 > 1 + tolerance
            or y + h / 2 > 1 + tolerance
        ):
            return "box_outside_image"

        return "bounding_box"

    if len(coords) >= 6 and len(coords) % 2 == 0:

        points = list(zip(coords[0::2], coords[1::2]))

        if len(set(points)) < 3:
            return "invalid_polygon"

        area = abs(sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2)
            in zip(points, points[1:] + points[:1])
        )) / 2

        if area <= 0:
            return "invalid_polygon"

        x, y, w, h = polygon_to_bbox(coords)

        if w <= 0 or h <= 0:
            return "invalid_polygon"

        return "convertible_polygon"

    return "unknown_format"


for dataset in DATASETS:

    print(f"\n=== {dataset.name} ===")

    with open(dataset / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    num_classes = len(config["names"])
    counts = Counter()

    for split in ["train", "valid", "test"]:

        labels_path = dataset / split / "labels"

        if not labels_path.exists():
            continue

        for label_file in labels_path.glob("*.txt"):

            for line in label_file.read_text(
                encoding="utf-8"
            ).splitlines():

                if not line.strip():
                    continue

                result = inspect_row(line, num_classes)
                counts[result] += 1

                if result not in [
                    "bounding_box",
                    "convertible_polygon"
                ] and counts[result] <= 3:
                    print("Review:", result, label_file.name)

    print("\nResults:")

    for name, count in counts.most_common():
        print(f"{name}: {count}")

    print("Total rows:", sum(counts.values()))
