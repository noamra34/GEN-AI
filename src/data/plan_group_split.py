
from pathlib import Path
from collections import defaultdict
import csv
import random
import os
import yaml

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
LABELS = ROOT / "data/processed/normalized_labels_v1"
ANALYSIS = ROOT / "data/processed/duplicate_analysis"

SPLITS = ["train", "valid", "test"]
DATASETS = ["formulae_v1", "carescan_v1"]


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


def read_csv(filename):
    with (ANALYSIS / filename).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


# Load image records
records = read_csv("shared_source_candidates.csv")

assert len(records) == 11294

# Map each image to its source-name group
path_to_group = {
    row["path"]: row["group_key"]
    for row in records
}

# Connect groups containing identical files
parents = {
    group: group
    for group in path_to_group.values()
}


def find(group):
    if parents[group] != group:
        parents[group] = find(parents[group])
    return parents[group]


exact_groups = defaultdict(list)

for row in read_csv("exact_duplicates.csv"):
    exact_groups[row["group_key"]].append(row["path"])

for paths in exact_groups.values():
    first = path_to_group[paths[0]]

    for path in paths[1:]:
        other = path_to_group[path]
        parents[find(other)] = find(first)


# Load dataset class names
classes = {}

for dataset in DATASETS:
    config = yaml.safe_load(
        (RAW / dataset / "data.yaml").read_text(
            encoding="utf-8"
        )
    )
    classes[dataset] = config["names"]

all_classes = set().union(*classes.values())

groups = defaultdict(list)
group_classes = defaultdict(set)
class_groups = defaultdict(set)

# Find the classes represented in each group
for row in records:

    group = find(row["group_key"])
    dataset = row["dataset"]
    old_split = row["split"]

    groups[group].append(row)

    label_path = (
        LABELS / dataset / old_split / "labels"
        / (Path(row["filename"]).stem + ".txt")
    )

    for line in safe_path(label_path).read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        class_id = int(line.split()[0])
        name = classes[dataset][class_id]

        group_classes[group].add(name)
        class_groups[name].add(group)


# Classes with only one group must stay in training
forced_train = set()

for name in all_classes:
    if len(class_groups[name]) == 1:
        forced_train.update(class_groups[name])


# Classes potentially represented in all three splits
eligible = {
    name for name in all_classes
    if len(class_groups[name]) >= 3
}


def get_coverage(group_ids):
    result = set()

    for group in group_ids:
        result.update(group_classes[group])

    return result


# Search for a suitable reproducible split
rng = random.Random(42)

remaining = sorted(set(groups) - forced_train)

n_valid = round(len(groups) * 0.15)
n_test = round(len(groups) * 0.15)

best_score = None
best_split = None

for attempt in range(1000):

    rng.shuffle(remaining)

    valid = set(remaining[:n_valid])

    test = set(
        remaining[n_valid:n_valid + n_test]
    )

    train = set(groups) - valid - test

    coverage = {
        "train": get_coverage(train),
        "valid": get_coverage(valid),
        "test": get_coverage(test)
    }

    score = (
        len(all_classes - coverage["train"]),
        len(eligible - coverage["valid"])
        + len(eligible - coverage["test"])
    )

    if best_score is None or score < best_score:

        best_score = score

        best_split = {
            "train": train,
            "valid": valid,
            "test": test
        }

    if score == (0, 0):
        break


if best_score[0] != 0:
    raise RuntimeError(
        "Could not preserve all classes in training"
    )


# Verify that no group appears in multiple splits
assert not best_split["train"] & best_split["valid"]
assert not best_split["train"] & best_split["test"]
assert not best_split["valid"] & best_split["test"]

assert set().union(*best_split.values()) == set(groups)


# Save the proposed split
output = ANALYSIS / "split_manifest.csv"

with output.open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "dataset",
        "old_split",
        "new_split",
        "source_group",
        "filename",
        "path"
    ])

    for split, group_ids in best_split.items():

        for group in sorted(group_ids):

            for row in groups[group]:

                writer.writerow([
                    row["dataset"],
                    row["split"],
                    split,
                    group,
                    row["filename"],
                    row["path"]
                ])


# Print split statistics
print("=== WashLens Proposed Group Split ===")

for split, group_ids in best_split.items():

    num_images = sum(
        len(groups[group]) for group in group_ids
    )

    coverage = get_coverage(group_ids)

    print(f"\n=== {split.upper()} ===")
    print("Source groups:", len(group_ids))
    print("Images:", num_images)
    print("Classes:", len(coverage))
    print("Missing classes:", sorted(
        all_classes - coverage
    ))

print("\nGroups shared between splits: 0")
print("Manifest saved:", output)
print("Split planning completed.")
