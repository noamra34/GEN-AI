"""Review B (classical) or D (procedural) using the existing WashLens reviewer.
Run from project: python src/data/review_control_augmentations.py --method B
No original images or previous C review decisions are modified.
"""
import argparse
import json
from pathlib import Path
import tkinter as tk
import yaml
from PIL import Image
from review_synthetic_symbols import Reviewer, load_csv, local_file, read_boxes, index

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    'B': ('classical_batch_001', 'classical_manifest.csv', 'pilot_pair_level'),
    'D': ('nongenerative_texture_batch_001', 'nongenerative_manifest.csv', 'texture_level'),
}


def load_controls(root, method):
    folder, manifest, level_field = METHODS[method]
    source_batch = root / 'data/synthetic/batch_001'
    batch = root / 'data/processed' / folder
    diffusion = json.loads((source_batch / 'generation_metadata.json').read_text(encoding='utf-8'))
    paired = index(diffusion)
    rows = load_csv(batch / manifest)
    if len(rows) != 50 or len(paired) != 50 or len(index(rows)) != 50:
        raise ValueError('Expected 50 unique candidates in each method')
    seen = set()
    records = []
    for row in rows:
        key = row['paired_diffusion_output']
        if key in seen or key not in paired:
            raise ValueError(f'Invalid or duplicate paired output: {key}')
        seen.add(key)
        c = paired[key]
        level = float(row[level_field])
        if (row['split'] != 'train' or c['split'] != 'train' or row['source'] != c['source']
                or row['source_group'] != c['source_group'] or level != float(c['texture_level'])
                or level not in (.2, .4)):
            raise ValueError(f'Pair provenance mismatch: {key}')
        original = local_file(source_batch / 'sources', row['source'])
        generated = local_file(batch / 'images', row['output'])
        original_label = original.with_suffix('.txt')
        generated_label = local_file(batch / 'labels', row['label'])
        for p in (original, generated, original_label, generated_label):
            if not p.is_file():
                raise FileNotFoundError(p)
        boxes = read_boxes(original_label)
        with Image.open(original) as a, Image.open(generated) as b:
            dimensions_ok = a.size == b.size == (int(row['width']), int(row['height']))
            a.verify(); b.verify()
        technical = (row['technical_pass'].strip().lower() == 'true' and dimensions_ok
                     and len(boxes) == int(row['objects'])
                     and original_label.read_bytes() == generated_label.read_bytes())
        records.append({**row, 'texture_level': level, 'original_path': original,
                        'generated_path': generated, 'original_label': original_label,
                        'generated_label': generated_label, 'technical_pass': technical})
    if seen != set(paired):
        raise ValueError('Missing paired outputs')
    return sorted(records, key=lambda r: (r['source'], r['texture_level'])), batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=['B', 'D'])
    parser.add_argument('--reviewer', default='', help='Optional reviewer name, filled once')
    parser.add_argument('--check-only', action='store_true', help='Validate input without opening GUI')
    args = parser.parse_args()
    records, batch = load_controls(ROOT, args.method)
    classes = yaml.safe_load((ROOT / 'data/processed/washlens_baseline_v1/data.yaml').read_text(encoding='utf-8'))['names']
    names = {int(k): v for k, v in classes.items()} if isinstance(classes, dict) else dict(enumerate(classes))
    for row in records:
        if any(box[0] not in names for box in read_boxes(row['original_label'])):
            raise ValueError(f"Unknown class in {row['original_label']}")
    output = batch / 'review' / f'semantic_review_{args.method}.csv'
    print(f'Method {args.method}: {len(records)} matched candidates')
    print(f"Technical checks passed: {sum(r['technical_pass'] for r in records)}/{len(records)}")
    print(f'Review log: {output}')
    if args.check_only:
        return
    root = tk.Tk()
    app = Reviewer(root, records, output, names)
    root.title(f'WashLens | Method {args.method} semantic review')
    if args.reviewer:
        app.reviewer.set(args.reviewer)
    root.mainloop()


if __name__ == '__main__':
    main()
