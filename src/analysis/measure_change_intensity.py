"""How strongly did each method change the pixels? Compares the 32 matched variants with their sources.

Run from the repository root:  python src/analysis/measure_change_intensity.py
Needs the local (unpublished) data/processed folders; writes aggregate numbers only.
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data/processed/washlens_baseline_v1/train/images"
ADDITIONS = ROOT / "data/processed/washlens_pilot_additions.zip"
OUT = ROOT / "reports/week9/comparison/change_intensity.csv"
PAD = 0.08  # same box padding as the texture masks


def gray(data) -> np.ndarray:
    return np.asarray(Image.open(data).convert("L"), dtype=np.float32)


def box_mask(label_text: str, shape) -> np.ndarray:
    h, w = shape
    mask = np.zeros(shape, bool)
    for line in label_text.split("\n"):
        if not line.strip():
            continue
        _, cx, cy, bw, bh = map(float, line.split()[:5])
        bw, bh = bw * (1 + 2 * PAD), bh * (1 + 2 * PAD)
        mask[max(0, int((cy - bh / 2) * h)):int((cy + bh / 2) * h) + 1,
             max(0, int((cx - bw / 2) * w)):int((cx + bw / 2) * w) + 1] = True
    return mask


def main() -> None:
    archive = zipfile.ZipFile(ADDITIONS)
    metadata = json.loads((ROOT / "data/synthetic/batch_001/generation_metadata.json").read_text(encoding="utf-8"))
    texture_of = {(m["source"], m["texture_level"]): m["texture"] for m in metadata}
    rows = []
    for pair in json.loads(archive.read("manifest.json"))["pairs"]:
        source = gray(SOURCES / pair["source"])
        for method, files in pair["files"].items():
            variant = gray(io.BytesIO(archive.read(files["image"])))
            assert variant.shape == source.shape, (pair["slot"], method)
            mask = box_mask(archive.read(files["label"]).decode(), source.shape)
            diff = np.abs(variant - source)
            rows.append({"texture": texture_of[(pair["source"], pair["texture_level"])] if method == "C" else "",
                         "method": method, "level": pair["texture_level"], "slot": pair["slot"],
                         "inside_boxes": diff[mask].mean(), "outside_boxes": diff[~mask].mean()})
    table = (pd.DataFrame(rows).groupby(["method", "level"])[["inside_boxes", "outside_boxes"]]
             .mean().round(2).reset_index())
    table.to_csv(OUT, index=False)
    frame = pd.DataFrame(rows)
    by_texture = (frame[frame.method == "C"].groupby("texture")
                  .agg(variants=("slot", "size"), inside_boxes=("inside_boxes", "mean")).round(2).reset_index())
    by_texture.to_csv(OUT.with_name("change_by_diffusion_texture.csv"), index=False)
    print(by_texture.to_string(index=False))
    print("mean absolute gray-level change (0-255)")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
