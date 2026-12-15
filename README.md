# WashLens

**Meaning-preserving generative augmentation for fine-grained laundry care symbol detection**

Deep Generative Models · Holon Institute of Technology (HIT) · Dr. Alexander Apartsin · 2026
Team: Noam, Noa, Nadav

**Status:** midterm. The A–D pilot is complete on validation data (one seed): **diffusion textures did not improve detection**. This is not a test-set result and not evidence that diffusion augmentation is useless.

**Week 9 presentation:** [PPTX](slides/week9_midterm.pptx) · [PDF](slides/week9_midterm.pdf) (12 slides: 10 main and 2 backup; public copy, dataset photographs withheld).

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
3. The texture is converted to grayscale, blurred and stretched between its 5th and 95th percentiles to give `T` in [0, 1].
4. It is blended as `I_aug = clip(I × [1 + M × s × (T − 0.5)], 0, 255)` with `s` = 0.2 or 0.4.
5. Image size and box coordinates are unchanged.
6. Every candidate is reviewed manually.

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

## Controlled comparison: validation results

Same pretrained start, 10 epochs, seed 42, 7,497 training records, 4,690 optimizer updates, the same 1,738 validation images. Each `last.pt` was evaluated in one uniform pass.

| Condition | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| A: matched baseline | 39.56% | 37.06% | 32.43% | 17.42% |
| B: classical | 38.49% | 38.34% | 33.11% | **18.31%** |
| C: diffusion texture | 32.21% | 36.50% | 30.18% | 16.14% |
| D: procedural texture | 36.10% | 31.55% | 30.30% | 16.20% |

![Overall metrics of the four conditions](reports/week9/comparison/figures/overall_metrics.png)

mAP50–95 differences: C − A = −1.28, C − B = −2.18, C − D = −0.07 percentage points.

### What the per-class results say (post-hoc)

| mAP50–95 over | A | B | C | D |
|---|---:|---:|---:|---:|
| all 47 classes with validation objects (official) | 17.4 | 18.3 | 16.1 | 16.2 |
| 24 classes with at least 100 validation objects | 21.8 | 21.4 | 21.0 | 21.0 |
| 12 classes with under 100 training objects | 6.8 | 10.4 | 3.8 | 5.9 |

- Much of the headline gap comes from rare classes. `tumble_dry_no_heat` alone (30 validation objects) accounts for 0.62 of the 1.28 points between C and A.
- C is higher than A in 22 classes, lower in 22 and equal in 3.
- Classes that received no added objects moved by a similar amount as classes that did (mean |C − A| 3.5 vs 3.8 points). This hints at, but does not show, run-to-run variation, which has not been measured.
- Per-class AP does not show which symbols were confused; no confusion analysis has been run for A–D.

![Per-class difference between diffusion and procedural textures](reports/week9/comparison/figures/per_class_C_minus_D.png)

This is an exploratory analysis: the subsets were chosen after seeing the results. 47 of the 49 classes are evaluated because `drip_dry_in_shade` and `DN_wet_clean` have no validation objects. The "weighted by validation objects" row in the CSV files is a diagnostic average, not the official mAP, and a small gap does not show that two conditions are equivalent. Full tables and files: [reports/week9/comparison](reports/week9/comparison/).

### Caveats on the comparison

- One seed; 32 added records (0.43% of the base set) from 16 source images.
- Change strength differs between methods: B changes the whole image (mean gray-level change 18.6 / 33.2 inside boxes), C and D only symbol areas (9.2 / 16.8 and 7.2 / 13.8).
- Four of the five raw diffusion textures have low contrast (gray standard deviation 3–7% of the range, against 25% for the fifth). All are normalized before blending, so this does not mean the image change was weak (see the measured changes above). Whether texture content affected training was not tested.
- A0 and A are not directly comparable (`nbs` 64 vs 16, 7,465 vs 7,497 records). YOLO detection augmentations were disabled in both.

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

Midterm summary of task, methods, results and limitations for these four studies is on slide 2 of the presentation.

- Su & Wang (2024), [Large scale multimodal fashion care recognition](https://doi.org/10.1007/s00530-024-01461-2)
- Cubuk et al. (2020), [RandAugment](https://arxiv.org/abs/1909.13719)
- Chen et al., [GeoDiffusion](https://arxiv.org/abs/2306.04607)
- Feng et al. (2024), [InstaGen](https://arxiv.org/abs/2402.05937)

## Repository layout and reproduction

```text
src/data/     data audit, cleaning, splitting, augmentation, review and analysis scripts
src/analysis/ post-hoc analysis of the A-D results
notebooks/    Colab notebooks (outputs removed)
reports/      aggregate charts and tables
slides/       presentations (PPTX and PDF)
visuals/      pipeline diagram and visual abstract
docs/         reproduction guide
data/         local only, not in git
```

Full steps, expected outputs and known issues: [docs/REPRODUCE.md](docs/REPRODUCE.md).

Environment: [environment.yml](environment.yml) (or `requirements.txt` for the local data scripts only). No API keys are needed ([.env.example](.env.example)).

Some steps involve manual review, so a rerun will not reproduce the exact same selection. The review logs are kept locally. A full clean-environment reproduction has not been tested yet.

## Limitations

- Small pilot: 32 additions, one seed, 10 epochs, no hyperparameter tuning, one detector architecture.
- Validation only; no independent real-world test set has been collected.
- One reviewer; no inter-rater agreement.
- Mild augmentation; no geometric distortion.
- Provisional taxonomy and unverified annotations in places.

## Next steps

- [ ] Repeat the pilot A–D with seeds 43 and 44 to measure run-to-run variation.
- [ ] Collect about 100 new physical labels as an independent test set, freeze it and keep it out of all tuning (target, not yet collected).
- [ ] Audit the taxonomy against ISO 3758:2023 and check near-duplicates (V2).
- [ ] Scale the additions, favour rare classes, use richer textures, match change strength across methods, then **repeat A–D on the new data with seeds 42, 43, 44**.
- [ ] Try a larger input size and run confusion analysis for A–D.

## Team and contributions

Contributions and future task ownership are **not yet confirmed by the team**.

- **Noam** (recorded so far): manual semantic review of all 150 augmentation candidates, the C and D training runs, the data-status check and repository publishing.
- **Noa, Nadav:** to be confirmed.

**AI assistance:** code, analysis, documentation and slides were prepared with help from AI tools. The team is responsible for the content.

## Data and licensing

Dataset links are given for attribution. Image-level rights have not been verified, so this repository contains no dataset photographs, derived images, labels or model weights, and grants no rights to third-party material.

Slides: proposal [PPTX](slides/proposal.pptx) · [PDF](slides/proposal.pdf), midterm [PPTX](slides/week9_midterm.pptx) · [PDF](slides/week9_midterm.pdf) (public copies, dataset photographs withheld).

## License

Original source code: [AGPL-3.0](LICENSE). This does not grant any rights to third-party datasets, images or models; see [NOTICE.md](NOTICE.md).
