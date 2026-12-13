
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/washlens_baseline_v1"

OUTPUT = ROOT / "data/processed/washlens_baseline_v1.zip"

assert DATASET.is_dir(), "Dataset folder not found"

for split in ["train", "valid"]:
    assert (DATASET / split / "images").is_dir()
    assert (DATASET / split / "labels").is_dir()

assert (DATASET / "data.yaml").is_file()

print("Preparing dataset for Google Colab...")

with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as archive:

    for split in ["train", "valid"]:

        count = 0

        for path in (DATASET / split).rglob("*"):

            if path.is_file():

                archive.write(
                    path,
                    path.relative_to(DATASET)
                )

                count += 1

        print(f"{split}: {count} files added")

    archive.write(
        DATASET / "data.yaml",
        "data.yaml"
    )

print("\nBaseline archive created successfully!")
print("Location:", OUTPUT)
print("Size:", round(OUTPUT.stat().st_size / 1024**2, 2), "MB")
