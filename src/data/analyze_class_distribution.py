from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/washlens_baseline_v1"

OUTPUT = ROOT / "reports/eda_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

with (DATASET / "class_distribution.csv").open(
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

train = [
    (row["class_name"], int(row["objects"]))
    for row in rows
    if row["split"] == "train"
]

train.sort(key=lambda x: x[1])

names = [x[0] for x in train]
counts = [x[1] for x in train]

colors = [
    "#DC9160" if n < 100 else "#467AA5"
    for n in counts
]

fig, ax = plt.subplots(figsize=(15, 18))

ax.barh(names, counts, color=colors)
ax.set_xscale("log")

ax.set_title(
    "WashLens V1 - Training Class Distribution",
    fontsize=18
)

ax.set_xlabel("Annotated objects (log scale)")

for i, count in enumerate(counts):
    ax.text(count * 1.05, i, str(count), va="center")

ax.set_xlim(1, max(counts) * 2)
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

output_path = OUTPUT / "class_distribution.png"

plt.savefig(output_path, dpi=200)
plt.close()

print("=== WashLens EDA ===")
print("Training classes:", len(train))
print("Training objects:", sum(counts))
print("Classes below 100:", sum(n < 100 for n in counts))
print("Classes below 50:", sum(n < 50 for n in counts))

for split in ["train", "valid", "test"]:
    missing = [
        row["class_name"]
        for row in rows
        if row["split"] == split
        and int(row["objects"]) == 0
    ]

    print(f"\nMissing classes in {split}:")
    print(missing)

print("\nGraph saved successfully!")
print(output_path)