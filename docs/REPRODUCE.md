# Running and reproducing WashLens

These instructions were written from the code and notebooks. **They have not been re-run end to end on a clean machine.**

Run all commands from the repository root.

## 0. Environment

```bash
conda env create -f environment.yml
conda activate washlens
```

For the local data scripts only, `pip install -r requirements.txt` is enough (plus `pandas`, and Tkinter for the review tools).
Training and generation ran in Google Colab on a Tesla T4 (torch 2.14.1+cu130; Python 3.13.16 for the baseline, 3.13.18 for the comparison).
No API keys or environment variables are required (see `.env.example`).

## 1. Data

Download version 1 of both datasets from Roboflow in YOLO format. See the README for links and declared licenses.

```text
data/raw/formulae_v1/   data.yaml, train/, valid/, test/
data/raw/carescan_v1/   data.yaml, train/, valid/, test/
```

## 2. Build WashLens V1

Run in this order. Scripts that build a dataset folder refuse to overwrite it.

```bash
python src/data/audit_datasets.py
python src/data/check_annotation_formats.py
python src/data/convert_polygons_to_bbox.py
python src/data/find_duplicates.py
python src/data/audit_source_groups.py
python src/data/plan_group_split.py
python src/data/check_image_quality.py
python src/data/review_image_quality.py      # manual review window
python src/data/finalize_quality_review.py
python src/data/remove_exact_duplicates.py
python src/data/build_baseline_dataset.py
python src/data/prepare_baseline_for_colab.py
```

Expected result: 7,465 training, 1,738 validation and 1,518 test images, 49 classes.
These counts depend on the manual quality decisions (557 images removed), which are not in the repository.

Output: `data/processed/washlens_baseline_v1.zip`. Upload it privately to `MyDrive/WashLens/datasets/`.

## 3. Baseline A0 (Colab)

`notebooks/WashLens_YOLO11_Baseline.ipynb`, T4 runtime.

Known issues in this notebook:
- Run the `drive.mount` cell **before** the training cell, which writes to Drive.
- The first install cell is not pinned. Use `ultralytics==8.4.226`.
- The error-analysis cells assert the exact number of predictions from our run (11,016). A retrained model will differ.

Expected (our run): mAP50 30.58%, mAP50–95 16.90% on validation.

## 4. Candidate images

```bash
python src/data/prepare_synthetic_batch.py   # 25 training sources -> data/processed/synthetic_batch_001
```

**C, diffusion textures (Colab):** `notebooks/WashLens_Synthetic_Generation.ipynb`. Run the setup cells (GPU check, folders, install, pipeline load), then from the cell that uploads `synthetic_batch_001` to the end. The cells in between are exploration, including the rejected direct-inpainting attempt. Extract the downloaded archive to `data/synthetic/batch_001/`.

**B and D (local):**

```bash
python src/data/prepare_classical_augmentation.py
python src/data/prepare_nongenerative_textures.py
```

## 5. Manual semantic review

```bash
python src/data/review_control_augmentations.py --method B --reviewer NAME
python src/data/review_diffusion_augmentation.py --reviewer NAME
python src/data/review_control_augmentations.py --method D --reviewer NAME
```

Then check, and build the matched archive:

```bash
python src/data/prepare_comparison_pilot.py          # check only
python src/data/prepare_comparison_pilot.py --build  # writes data/processed/washlens_pilot_additions.zip
```

A variant is used only if it is KEEP in B, C and D. Our review logs are not published, so another reviewer may select a different set (we had 32).

## 6. Comparison A–D (Colab)

Upload `washlens_pilot_additions.zip` privately to `MyDrive/WashLens/datasets/`, then use `notebooks/WashLens_Comparison_Pilot.ipynb` on a T4:

1. Sections 1–5: mount, check archives, install, prepare datasets, write `protocol.json`.
2. Section 6: set `METHOD` to `A`, `B`, `C`, `D`, one at a time.
3. Section 7: evaluate every `last.pt` on the same validation set.
4. Section 8: comparison chart.

The published notebook has its outputs removed. The guard cell after section 5 stops a run when you set `EXPECTED_ID` and the protocol differs; the training cell never overwrites an existing run folder.

The settings, versions and file hashes of our runs are in `reports/week9/comparison/protocol.json`.

Expected per finished run: `{'optimizer_updates': 4690, 'batches': 4690}`.
Outputs: `comparison_validation.csv`, `per_class_ap_validation.csv` per condition, `comparison_validation.png`.

The experiment folder name is a hash of the settings, data, weights, library versions and GPU. A different runtime creates a different folder; do not mix runs from two folders.

## 7. Analysis

```bash
python src/data/analyze_class_distribution.py
python src/data/analyze_bbox_sizes.py
python src/data/analyze_source_diversity.py
python src/data/analyze_error_factors.py
python src/data/analyze_augmentation_strength.py
python src/data/plot_semantic_review.py
python src/analysis/analyze_comparison.py          # A-D per-class analysis and figures (published files are enough)
python src/analysis/measure_change_intensity.py    # pixel change per method (needs local image data)
```

Some of these need local data or review logs.

## Inference example

No trained weights are published. With your own `last.pt`:

```bash
yolo detect predict model=path/to/last.pt source=path/to/label_photo.jpg imgsz=640 conf=0.25
```

Output: an annotated image under `runs/detect/`, with one box, class and confidence per detected symbol.

## What can differ on a rerun

- Manual quality and semantic review decisions.
- GPU training is not bit-for-bit repeatable.
- Library versions on Colab change over time.

## Other scripts

`visualize_*.py` draw local inspection sheets. `review_synthetic_symbols.py` is the review window used by the review tools. `review_synthetic_symbols_team.py` packages a three-person review that was prepared but not used. `analyze_synthetic_review.py` charts an earlier preliminary screening.
