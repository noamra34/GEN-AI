
from pathlib import Path
from collections import defaultdict
import csv
import os
import yaml

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
ANALYSIS = ROOT / "data/processed/duplicate_analysis"
REVIEW = ROOT / "data/processed/quality_review"
LABELS = ROOT / "data/processed/normalized_labels_v1"


def safe_path(path):
    if os.name == "nt":
        return Path("\\\\?\\" + str(path.absolute()))
    return path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# Load candidate images after quality review
records = read_csv(REVIEW / "candidate_manifest.csv")

candidates = {row["path"]: row for row in records}

if len(candidates) != len(records):
    raise ValueError("Repeated paths in candidate manifest")


# Load class names for each dataset
classes = {}

for dataset in ["formulae_v1", "carescan_v1"]:

    config = yaml.safe_load(
        (RAW / dataset / "data.yaml").read_text(
            encoding="utf-8"
        )
    )

    classes[dataset] = config["names"]


# Read labels and compare by class name
def get_annotations(record):

    dataset = record["dataset"]

    label_path = (
        LABELS / dataset / record["old_split"]
        / "labels"
        / (Path(record["filename"]).stem + ".txt")
    )

    annotations = []

    for line in safe_path(label_path).read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid label: {label_path}")

        class_id = int(parts[0])
        class_name = classes[dataset][class_id]

        coordinates = tuple(
            float(x) for x in parts[1:]
        )

        annotations.append(
            (class_name, coordinates)
        )

    return sorted(annotations)


# Load exact duplicate groups
groups = defaultdict(list)

for row in read_csv(ANALYSIS / "exact_duplicates.csv"):

    if row["path"] in candidates:
        groups[row["group_key"]].append(
            candidates[row["path"]]
        )


excluded = set()
conflicts = 0
report = []


for group_key, group in groups.items():

    if len(group) < 2:
        continue

    # Exact duplicates must be in the same split
    splits = {row["new_split"] for row in group}

    if len(splits) != 1:
        raise ValueError(
            "Exact duplicates across different splits"
        )

    group = sorted(group, key=lambda r: r["path"])

    reference = get_annotations(group[0])

    same_labels = all(
        get_annotations(row) == reference
        for row in group[1:]
    )

    if not same_labels:

        conflicts += 1

        for row in group:
            report.append({
                "group_key": group_key,
                "path": row["path"],
                "decision": "annotation_conflict"
            })

        continue

    # Keep one copy and exclude the rest
    for i, row in enumerate(group):

        decision = "keep" if i == 0 else "exclude_duplicate"

        if i > 0:
            excluded.add(row["path"])

        report.append({
            "group_key": group_key,
            "path": row["path"],
            "decision": decision
        })


cleaned = [
    row for row in records
    if row["path"] not in excluded
]


write_csv(
    REVIEW / "duplicate_review.csv",
    ["group_key", "path", "decision"],
    report
)


print("=== WashLens Exact Duplicate Removal ===")
print("Images before:", len(records))
print("Extra copies excluded:", len(excluded))
print("Annotation conflicts:", conflicts)
print("Candidate images after:", len(cleaned))


if conflicts == 0:

    output = REVIEW / "deduplicated_manifest.csv"

    write_csv(
        output,
        list(records[0].keys()),
        cleaned
    )

    print("Manifest saved:", output)

else:

    print("ACTION REQUIRED: Review annotation conflicts.")
    print("See duplicate_review.csv")
    print("Final manifest NOT written.")
    print("Do not use an older deduplicated manifest.")


print("\nOriginal images were not deleted.")
print("Duplicate analysis completed.")
