# Controlled comparison pilot: validation results

Validation split of WashLens V1 (1,738 images), single seed (42), 7,497 training records per condition.
Experiment folder: `comparison_pilot_0202ae13a825` (the hash of `protocol.json`).

| File | Content |
|---|---|
| `protocol.json` | settings, data and weight hashes, library versions, GPU |
| `A/` … `D/` | `args.yaml`, `results.csv` (training log), `exposure.json`, `per_class_ap_validation.csv` |
| `comparison_validation.csv`, `.png` | **final uniform evaluation of each `last.pt`** (use these numbers) |
| `per_class_comparison.csv` | per-class AP for A–D with object counts and differences |
| `subset_summary.csv`, `family_summary.csv` | post-hoc class subsets and the five symbol families |
| `added_objects_per_class.csv` | objects per class in the 32 added variants (identical for B, C, D) |
| `change_intensity.csv`, `change_by_diffusion_texture.csv` | how strongly each method changed pixels |
| `class_counts.csv` | objects per class and split |
| `figures/` | charts built from these files |
| `partial_results_validation.csv` | superseded: epoch 10 log rows of A–C, kept for history |

Regenerate the analysis from the repository root: `python src/analysis/analyze_comparison.py`.
`measure_change_intensity.py` also needs the local image data, which is not published.

Limits: one seed, validation only, 32 added records. Between late epochs mAP50-95 moves by about one point, as large as the gaps between conditions. No independent test set has been evaluated.
