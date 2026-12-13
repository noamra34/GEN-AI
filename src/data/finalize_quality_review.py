
from pathlib import Path
from collections import Counter, defaultdict
import csv
import os
import yaml

ROOT = Path(__file__).resolve().parents[2]

ANALYSIS = ROOT / "data/processed/duplicate_analysis"
REVIEW = ROOT / "data/processed/quality_review"
LABELS = ROOT / "data/processed/normalized_labels_v1"

SPLITS = ["train", "valid", "test"]


def safe_path(path):
    path = Path(path).absolute()

    if os.name == "nt":
        return Path("\\\\?\\" + str(path))

    return path


def read_csv(path):
    with safe_path(path).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def index_rows(rows):
    result = {row["path"]: row for row in rows}

    if len(result) != len(rows):
        raise ValueError("Duplicate paths in report")

    return result


def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")

    with safe_path(temp).open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(safe_path(temp), safe_path(path))


# Read previous reports
manifest = index_rows(
    read_csv(ANALYSIS / "split_manifest.csv")
)

quality = index_rows(
    read_csv(ANALYSIS / "image_quality_report.csv")
)

decisions = index_rows(
    read_csv(REVIEW / "review_decisions.csv")
)

if manifest.keys() != quality.keys():
    raise ValueError("Manifest and quality report disagree")

if decisions.keys() - manifest.keys():
    raise ValueError("Unknown images in review decisions")


# Load class names
classes = {}

for dataset in ["formulae_v1", "carescan_v1"]:

    yaml_path = ROOT / "data/raw" / dataset / "data.yaml"

    config = yaml.safe_load(
        yaml_path.read_text(encoding="utf-8")
    )

    classes[dataset] = config["names"]

all_classes = sorted(
    set().union(*classes.values())
)


# Statistics
totals = Counter()
split_counts = defaultdict(Counter)

before = defaultdict(Counter)
after = defaultdict(Counter)

coverage = defaultdict(lambda: defaultdict(set))

selected = []
pending = []


# Apply review decisions
for path, row in manifest.items():

    dataset = row["dataset"]
    split = row["new_split"]

    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")

    q = quality[path]
    decision = decisions.get(path)

    if q["split"] != split or q["dataset"] != dataset:
        raise ValueError(f"Quality report mismatch: {path}")

    if decision:

        for key in [
            "dataset", "old_split",
            "new_split", "source_group"
        ]:
            if decision[key] != row[key]:
                raise ValueError(f"Stale review: {path}")

        if decision["status"] != q["status"]:
            raise ValueError(f"Stale quality status: {path}")

        if decision["decision"] not in ["keep", "remove"]:
            raise ValueError(f"Invalid decision: {path}")

        state = "manual_" + decision["decision"]

    elif q["status"] == "passed_basic_check":
        state = "automatic_pass_unreviewed"

    else:
        state = "pending_flagged"

    if q["status"] == "unreadable" and state == "manual_keep":
        raise ValueError(f"Unreadable image kept: {path}")

    totals[state] += 1
    split_counts[split][state] += 1

    # Read normalized labels
    label_path = (
        LABELS / dataset / row["old_split"]
        / "labels"
        / (Path(row["filename"]).stem + ".txt")
    )

    if not safe_path(ROOT / path).is_file():
        raise FileNotFoundError(path)

    image_classes = Counter()

    for line in safe_path(label_path).read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid label: {label_path}")

        class_id = int(parts[0])

        if not 0 <= class_id < len(classes[dataset]):
            raise ValueError(f"Invalid class ID: {label_path}")

        class_name = classes[dataset][class_id]

        image_classes[class_name] += 1

    before[split].update(image_classes)

    if state == "pending_flagged":
        pending.append(path)

    if state not in [
        "manual_keep",
        "automatic_pass_unreviewed"
    ]:
        continue

    selected.append({
        **row,
        "quality_decision": state
    })

    after[split].update(image_classes)

    for name in image_classes:
        coverage[split][name].add(row["source_group"])


# Print overall results
print("=== WashLens Quality Review Summary ===")

print("Total images:", len(manifest))
print("Manual keep:", totals["manual_keep"])
print("Manual remove:", totals["manual_remove"])
print("Automatic pass:", totals["automatic_pass_unreviewed"])
print("Pending review:", totals["pending_flagged"])

print("\nCandidate images:", len(selected))

print(
    "Candidate annotations:",
    sum(sum(c.values()) for c in after.values())
)


# Print results for each split
for split in SPLITS:

    print(f"\n=== {split.upper()} ===")

    print(
        "Candidate images:",
        split_counts[split]["manual_keep"]
        + split_counts[split]["automatic_pass_unreviewed"]
    )

    print("Removed:", split_counts[split]["manual_remove"])

    print(
        "Classes present:",
        sum(after[split][name] > 0 for name in all_classes)
    )

    print(
        "Missing classes:",
        [name for name in all_classes
         if not after[split][name]]
    )

    print(
        "Classes lost after review:",
        [name for name in all_classes
         if before[split][name] and not after[split][name]]
    )


# Check remaining exact duplicates
remaining = {row["path"] for row in selected}

exact_groups = defaultdict(list)

for row in read_csv(ANALYSIS / "exact_duplicates.csv"):

    if row["path"] in remaining:
        exact_groups[row["group_key"]].append(row["path"])

repeated = [
    rows for rows in exact_groups.values()
    if len(rows) > 1
]

print("\n=== Remaining Duplicates ===")

print("Duplicate groups:", len(repeated))

print(
    "Extra identical copies:",
    sum(len(rows) - 1 for rows in repeated)
)


# Save class coverage report
coverage_rows = []

for split in SPLITS:
    for name in all_classes:

        coverage_rows.append({
            "split": split,
            "class_name": name,
            "objects_before": before[split][name],
            "objects_after": after[split][name],
            "source_name_groups_after":
                len(coverage[split][name])
        })

write_csv(
    REVIEW / "class_coverage_after_review.csv",
    [
        "split",
        "class_name",
        "objects_before",
        "objects_after",
        "source_name_groups_after"
    ],
    coverage_rows
)


# Save candidate dataset manifest
output = REVIEW / "candidate_manifest.csv"

missing_train = [
    name for name in all_classes
    if not after["train"][name]
]

if pending or missing_train:

    print("\nACTION REQUIRED")
    print("Pending images:", len(pending))
    print("Missing training classes:", missing_train)
    print("Candidate manifest NOT written.")
    print("Do not use an older manifest.")

else:

    fields = list(
        next(iter(manifest.values())).keys()
    ) + ["quality_decision"]

    write_csv(output, fields, selected)

    print("\nCandidate manifest saved:", output)

print("\nQuality review analysis completed.")
print("Original images and labels were not changed.")
