"""WashLens C: review all diffusion variants locally with the existing review GUI.
Run: python src/data/review_diffusion_augmentation.py --reviewer Noam
The canonical C review log is compatible with prepare_comparison_pilot.py.
No images, labels, B/D logs or individual team review files are changed.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import tkinter as tk
from PIL import Image
import yaml
from review_synthetic_symbols import Reviewer, load_batch, load_csv, index, read_boxes, FIELDS

ROOT = Path(__file__).resolve().parents[2]


def prepare(root, reviewer):
    batch = root / 'data/synthetic/batch_001'
    records = load_batch(batch)
    grouped = defaultdict(list)
    for r in records:
        grouped[r['source']].append(float(r['texture_level']))
    if len(records) != 50 or len(grouped) != 25 or any(sorted(v) != [0.2, 0.4] for v in grouped.values()):
        raise ValueError('Expected 50 unique variants from 25 sources at levels 0.2 and 0.4.')
    names = yaml.safe_load((root / 'data/processed/washlens_baseline_v1/data.yaml').read_text(encoding='utf-8'))['names']
    names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    for r in records:
        boxes = read_boxes(r['original_label'])
        if any(b[0] not in names for b in boxes):
            raise ValueError('Unknown class: ' + str(r['original_label']))
        with Image.open(r['original_path']) as a, Image.open(r['generated_path']) as b:
            same_size = a.size == b.size
            a.verify(); b.verify()
        r['technical_pass'] = (r['technical_pass'] and same_size and
                               r['original_label'].read_bytes() == r['generated_label'].read_bytes())
    output = batch / 'review/semantic_review_decisions_team.csv'
    existing = index(load_csv(output)) if output.exists() else {}
    expected = index(records)
    if set(existing) - set(expected):
        raise ValueError('Existing C log contains unknown images. No files changed.')
    for key, row in existing.items():
        r = expected[key]
        if set(row) != set(FIELDS) or row['reviewer'] != reviewer:
            raise ValueError('Existing canonical C log has a different reviewer or format. Preserve it; do not overwrite it.')
        if row['source'] != r['source'] or float(row['texture_level']) != float(r['texture_level']):
            raise ValueError('Existing C review metadata mismatch: ' + key)
    return records, names, output, existing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reviewer', default='Noam')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    who = args.reviewer.strip()
    if not who:
        p.error('Reviewer must not be empty.')
    records, names, output, existing = prepare(ROOT, who)
    print('Method C: 50 matched candidates')
    print(f"Technical checks passed: {sum(r['technical_pass'] for r in records)}/50")
    print(f'Reviewer: {who} | Previously saved in canonical log: {len(existing)}/50')
    print(f'Review log: {output}')
    print('Individual team logs and earlier screening logs are not modified or imported.')
    if args.check_only:
        return
    window = tk.Tk()
    app = Reviewer(window, records, output, names)
    app.reviewer.set(who)
    window.title('WashLens | Method C semantic review (all 50)')
    window.mainloop()


if __name__ == '__main__':
    main()
