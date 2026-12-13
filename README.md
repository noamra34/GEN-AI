# WashLens

**Meaning-preserving generative augmentation for fine-grained laundry care symbol detection**

Deep Generative Models · Holon Institute of Technology (HIT) · Dr. Alexander Apartsin · 2026
Team: Noam, Noa, Nadav

**Status:** midterm work in progress. All comparison results are **preliminary validation results**, not test results. The central hypothesis is **not yet confirmed**.

---

![Visual abstract: problem, data and research question, four training conditions, evaluation](visuals/visual_abstract.png)

## Motivation and task

Care labels tell a user how to wash, bleach, dry, iron and professionally clean a garment. The symbols are small and look alike (30°C vs 40°C, one iron dot vs two, allowed vs crossed out), and real labels are faded, wrinkled or badly lit.

- **Input:** a photo of a care label.
- **Output:** a bounding box, class and confidence for every symbol.
- **Planned:** rule-based conversion of detections into readable instructions.

## Research question

> Does meaning-preserving diffusion-generated texture augmentation improve fine-grained laundry care symbol detection on challenging, unseen real labels compared with the baseline, conventional augmentation and non-generative texture augmentation?

| Condition | Additions to the base training set |
|---|---|
| A: matched baseline | repeated copies of the matched original sources |
| B: classical | brightness, contrast, blur, noise |
| C: diffusion texture | Stable Diffusion generated fabric textures, blended locally |
| D: procedural texture | mathematical textures, blended the same way as C |

C vs D is the primary comparison: it asks what the generative model adds beyond the blending itself.

## Data: WashLens V1

Sources: [FormulaE laundry symbols](https://universe.roboflow.com/formulae/laundry-symbols-ivsbw-vnhn7/dataset/1) (8,043 images) and [CareScan laundry labels](https://universe.roboflow.com/carescan/laundry-labels-obuwg/dataset/1) (3,251 images).

11,294 raw → 557 removed in quality screening → 16 exact duplicates removed → **10,721 images, 70,926 annotated symbols, 49 provisional classes**.

| Split | Images | Objects | Identified source groups |
|---|---:|---:|---:|
| Train | 7,465 | 45,863 | 268 |
| Validation | 1,738 | 12,303 | 58 |
| Test (not used for development) | 1,518 | 12,760 | 58 |

No source-group overlap was detected between splits under a filename and exact-duplicate heuristic. Unknown near-duplicates may remain. The public sources already contain augmented images, so these are not 10,721 independent physical labels.

### EDA

- Severe imbalance: 7,298 objects in the largest train class, 6 in the smallest.
- Small objects: 59.4% / 56.8% / 70.2% of train / validation / test boxes cover under 1% of the image.
- Limited source diversity, ambiguous classes; ISO 3758:2023 coverage is not verified.

![Training class distribution](reports/eda_v1/class_distribution.png)
![Bounding box sizes](reports/eda_v1/bbox_size_distribution.png)
![Source diversity](reports/eda_v1/source_diversity.png)

## Pipeline

![Implemented pipeline from public datasets to the four training conditions; dashed boxes are planned](visuals/pipeline.png)

Editable source of both figures: [visuals/washlens_diagrams.pptx](visuals/washlens_diagrams.pptx).

## Generative method

Direct diffusion inpainting of label images sometimes altered symbol details, which invalidates the annotation. The current method does not regenerate the symbols:

1. A pretrained Stable Diffusion 1.5 Inpainting model (`stable-diffusion-v1-5/stable-diffusion-inpainting`, not trained by us) generates five 512×512 fabric textures (30 steps, guidance 7.5, seeds 123–127).
2. Soft local masks are built from the existing boxes (8% padding).
3. The texture is blended as `I_aug = clip(I × [1 + M × s × (T − 0.5)], 0, 255)` with `s` = 0.2 or 0.4.
4. Image size and box coordinates are unchanged.
5. Every candidate is reviewed manually.

This changes local texture and shading only. It does not simulate geometric wrinkles.

## Pilot augmentation and quality control

25 training sources, 2 variants each, 50 candidates per method. All 150 passed technical checks and were reviewed by one team member (Noam).

| Method | KEEP | REVIEW | REJECT |
|---|---:|---:|---:|
| B: classical | 35 | 9 | 6 |
| C: diffusion | 33 | 13 | 4 |
| D: procedural | 36 | 10 | 4 |

![Manual semantic review](reports/week9/augmentation_quality/semantic_review_comparison.png)

**Matched set:** 32 variants, from 16 distinct source images, were approved in all three methods and are used for training.

An earlier AI-assisted screening of the diffusion candidates (29 / 13 / 8) is superseded by the manual review.

### Augmentation strength (all 50 candidates, symbol regions)

| Blend level | C median MAE | D median MAE |
|---|---:|---:|
| 0.2 | 8.98 | 7.67 |
| 0.4 | 15.50 | 14.81 |

D was weaker than C in 41 of 50 paired candidates, so C and D are not intensity-calibrated. Pixel change does not measure realism, difficulty or semantic safety.

![Augmentation strength](reports/week9/augmentation_strength/symbol_strength_comparison.png)

## Initial baseline (A0)

YOLO11n, pretrained, 10 epochs, 640 px, batch 16, AdamW, lr 0.001, seed 42, Tesla T4, 7,465 training images. Validation at epoch 10:

| Precision | Recall | mAP50 | mAP50–95 |
|---:|---:|---:|---:|
| 33.42% | 35.84% | 30.58% | 16.90% |

## Controlled comparison: preliminary validation results (A and B)

Same pretrained start, 10 epochs, seed 42, 7,497 training records, 4,690 optimizer updates, `last.pt`, same validation set.

| Condition | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| A: matched baseline | 39.55% | 37.01% | 32.45% | 17.44% |
| B: classical | 38.46% | 38.27% | 33.08% | 18.32% |
| C: diffusion | pending | pending | pending | pending |
| D: procedural | pending | pending | pending | pending |

These are single-seed validation results with 32 added records (0.43% of the base set). They do not show that any method is better. A0 and A are not directly comparable: among other differences, A0 used `nbs=64` and the comparison uses `nbs=16`.

## Error analysis of A0

Fixed-threshold diagnostic matching on validation (confidence 0.25, NMS IoU 0.7, one-to-one class-agnostic IoU matching; not an official AP metric). Analysis run with Ultralytics 8.4.230.

| Outcome per ground-truth object | Count | Share |
|---|---:|---:|
| Correct | 6,119 | 49.7% |
| Classification error | 2,730 | 22.2% |
| Localization error | 109 | 0.9% |
| Localization and classification error | 158 | 1.3% |
| Missed | 3,187 | 25.9% |

Separately, 1,900 of 11,016 predictions matched no annotation.

The 30°C/40°C and low/medium iron confusions account for 640 classification errors. Classes with more training objects are detected more often (under 30: 0%; 500 or more: 55.9%). This is an association, not a proven cause. Small box size alone does not explain the errors: the largest-box groups performed worst and need inspection.

![Error distribution](reports/week9/error_analysis/charts/error_distribution.png)
![Top class confusions](reports/week9/error_analysis/charts/top_class_confusions.png)
![Outcomes by training frequency](reports/week9/error_analysis/factors/errors_by_training_frequency.png)
![Outcomes by box size](reports/week9/error_analysis/factors/errors_by_box_size.png)

## Related work

- Su & Wang (2024), [Large scale multimodal fashion care recognition](https://doi.org/10.1007/s00530-024-01461-2)
- Cubuk et al. (2020), [RandAugment](https://arxiv.org/abs/1909.13719)
- Chen et al., [GeoDiffusion](https://arxiv.org/abs/2306.04607)
- Feng et al. (2024), [InstaGen](https://arxiv.org/abs/2402.05937)

## Repository layout and reproduction

```text
src/data/     data audit, cleaning, splitting, augmentation, review and analysis scripts
notebooks/    Colab notebooks (outputs removed)
reports/      aggregate charts and tables
slides/       presentations (PPTX and PDF)
data/         local only, not in git
```

1. Download both datasets (YOLO format, v1) into `data/raw/formulae_v1/` and `data/raw/carescan_v1/`.
2. `pip install -r requirements.txt`
3. Run the scripts in `src/data/` from the project root: audit → label normalization → quality and duplicate checks → group split → `build_baseline_dataset.py` → `prepare_baseline_for_colab.py`.
4. Baseline: `notebooks/WashLens_YOLO11_Baseline.ipynb`.
5. Augmentation: `notebooks/WashLens_Synthetic_Generation.ipynb`, `prepare_classical_augmentation.py`, `prepare_nongenerative_textures.py`, the review tools, then `prepare_comparison_pilot.py --build`.
6. Comparison: `notebooks/WashLens_Comparison_Pilot.ipynb`.

Some steps involve manual review, so a rerun will not reproduce the exact same selection. The review logs are kept locally. A full clean-environment reproduction has not been tested yet.

## Limitations

- Small pilot: 32 additions, one seed, 10 epochs.
- Validation only; no independent real-world test set has been collected.
- One reviewer; no inter-rater agreement.
- Mild augmentation; no geometric distortion.
- Provisional taxonomy and unverified annotations in places.

## Next steps

- [ ] Train C and D, evaluate all four conditions uniformly.
- [ ] Audit the taxonomy against ISO 3758:2023 and check near-duplicates (V2).
- [ ] Harder, calibrated augmentation that keeps symbol meaning.
- [ ] Collect about 100 physical labels for an independent test set (target, not yet collected).
- [ ] Repeat with seeds 42, 43, 44 and report uncertainty.

## Data and licensing

Dataset links are given for attribution. Image-level rights have not been verified, so this repository contains no dataset photographs, derived images, labels or model weights, and grants no rights to third-party material.

Proposal slides: [PPTX](slides/proposal.pptx) · [PDF](slides/proposal.pdf) (public copy, dataset photographs withheld).

## License

Original source code: [AGPL-3.0](LICENSE). This does not grant any rights to third-party datasets, images or models; see [NOTICE.md](NOTICE.md).
