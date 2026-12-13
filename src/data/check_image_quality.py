
from pathlib import Path
from PIL import Image, ImageStat
from collections import Counter
import csv
import os

ROOT = Path(__file__).resolve().parents[2]

ANALYSIS = ROOT / "data/processed/duplicate_analysis"
MANIFEST = ANALYSIS / "split_manifest.csv"
OUTPUT = ANALYSIS / "image_quality_report.csv"

counts = Counter()


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


with MANIFEST.open(encoding="utf-8-sig") as file:
    records = list(csv.DictReader(file))


with OUTPUT.open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "dataset",
        "split",
        "path",
        "brightness",
        "contrast",
        "status"
    ])

    for i, record in enumerate(records, start=1):

        image_path = ROOT / record["path"]

        try:
            with Image.open(safe_path(image_path)) as img:

                gray = img.convert("L")
                stats = ImageStat.Stat(gray)

                brightness = stats.mean[0]
                contrast = stats.stddev[0]

            if brightness < 25:
                status = "very_dark"

            elif brightness > 235:
                status = "very_bright"

            elif contrast < 15:
                status = "low_contrast"

            else:
                status = "passed_basic_check"

        except (OSError, ValueError):
            brightness = ""
            contrast = ""
            status = "unreadable"

        counts[status] += 1

        writer.writerow([
            record["dataset"],
            record["new_split"],
            record["path"],
            brightness,
            contrast,
            status
        ])

        if i % 1000 == 0:
            print("Checked:", i)


print("\n=== WashLens Image Quality Audit ===")
print("Total images:", len(records))

for status, count in counts.most_common():
    print(f"{status}: {count}")

print("\nReport saved:", OUTPUT)
