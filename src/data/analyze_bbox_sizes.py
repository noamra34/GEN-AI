from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/washlens_baseline_v1"

OUTPUT = ROOT / "reports/eda_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

all_areas = {}

print("=== Bounding Box Size Analysis ===")

for split in ["train", "valid", "test"]:

    labels_dir = DATASET / split / "labels"
    areas = []

    for label_file in labels_dir.glob("*.txt"):

        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            class_id, x, y, width, height = map(
                float, line.split()
            )

            area_percent = width * height * 100

            areas.append(area_percent)

    all_areas[split] = areas

    small = sum(a < 1 for a in areas)

    print(f"\n=== {split.upper()} ===")
    print("Total objects:", len(areas))
    print("Median area (%):", round(median(areas), 3))
    print("Objects below 1%:", small)
    print("Small objects (%):",
          round(small / len(areas) * 100, 2))

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5), sharey=True
)

for ax, (split, areas) in zip(axes, all_areas.items()):

    groups = [
        sum(a < 1 for a in areas),
        sum(1 <= a < 5 for a in areas),
        sum(5 <= a < 20 for a in areas),
        sum(a >= 20 for a in areas)
    ]

    percentages = [
        n / len(areas) * 100 for n in groups
    ]

    bars = ax.bar(
        ["<1%", "1-5%", "5-20%", "20%+"],
        percentages,
        color=["#DC9160", "#467AA5",
               "#467AA5", "#467AA5"]
    )

    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_title(split.upper())
    ax.set_xlabel("Bounding box area")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.2)

axes[0].set_ylabel("Percentage of objects")

fig.suptitle("WashLens V1 - Bounding Box Sizes")

plt.tight_layout()

output_path = OUTPUT / "bbox_size_distribution.png"

plt.savefig(output_path, dpi=200)
plt.close()

print("\nGraph saved successfully!")
print(output_path)