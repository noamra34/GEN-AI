# Controlled comparison pilot: preliminary validation results (partial)

Validation split of WashLens V1 (1,738 images), single seed (42). Training records per condition: 7,497.
Experiment folder: `comparison_pilot_0202ae13a825` (the hash of `protocol.json`).

| File | Content |
|---|---|
| `protocol.json` | settings, data and weight hashes, library versions, GPU |
| `A/`, `B/`, `C/` | original `args.yaml`, `results.csv` and `exposure.json` of each run |
| `partial_results_validation.csv` | epoch 10 rows of the three `results.csv` files |

These are the metrics logged during training at epoch 10. The planned comparison is a separate, identical evaluation of each `last.pt`, which has not been run yet, so final values may differ slightly.
Method D is pending. No independent test set has been evaluated.

Within a single run, mAP50-95 moves by about one point between late epochs, which is as large as the gaps between conditions. No method is shown to be better.
