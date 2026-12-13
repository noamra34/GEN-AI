from pathlib import Path
from collections import Counter
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/washlens_baseline_v1"

OUTPUT = ROOT / "reports/eda_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

with (DATASET / "dataset_manifest.csv").open(
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

print("=== Source Diversity Analysis ===")

splits = ["train", "valid", "test"]

image_counts = []
group_counts = []
split_groups = {}

for split in splits:

    selected = [
        row for row in rows
        if row["new_split"] == split
    ]

    groups = Counter(
        row["source_group"] for row in selected
    )

    split_groups[split] = set(groups)

    image_counts.append(len(selected))
    group_counts.append(len(groups))

    print(f"\n=== {split.upper()} ===")
    print("Images:", len(selected))
    print("Source groups:", len(groups))
    print("Images per group:",
          round(len(selected) / len(groups), 2))
    print("Largest group:", max(groups.values()))

print("\n=== Source Group Overlap ===")

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    overlap = split_groups[a] & split_groups[b]
    print(f"{a} / {b}:", len(overlap))

fig, ax = plt.subplots(figsize=(10, 6))

x = range(len(splits))

bars1 = ax.bar(
    [i - 0.2 for i in x],
    image_counts,
    width=0.4,
    label="Images",
    color="#467AA5"
)

bars2 = ax.bar(
    [i + 0.2 for i in x],
    group_counts,
    width=0.4,
    label="Identified source groups",
    color="#DC9160"
)

ax.bar_label(bars1)
ax.bar_label(bars2)

ax.set_xticks(list(x), splits)
ax.set_ylabel("Count")
ax.set_title("WashLens V1 - Source Diversity")
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

output_path = OUTPUT / "source_diversity.png"

plt.savefig(output_path, dpi=200)
plt.close()

print("\nGraph saved successfully!")
print(output_path)