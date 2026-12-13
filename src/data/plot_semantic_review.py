"""Aggregate the B/C/D semantic review logs into a summary CSV and chart.

Reads the private per-image review CSVs and writes aggregate counts only.
Run from the project root: python src/data/plot_semantic_review.py
"""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
LOGS = {
    'B - Classical': ROOT / 'data/processed/classical_batch_001/review/semantic_review_B.csv',
    'C - Diffusion': ROOT / 'data/synthetic/batch_001/review/semantic_review_decisions_team.csv',
    'D - Procedural': ROOT / 'data/processed/nongenerative_texture_batch_001/review/semantic_review_D.csv',
}
DECISIONS = (('keep', 'KEEP', '#0F9F9F'), ('review', 'REVIEW', '#E0A33A'), ('reject', 'REJECT', '#C0504D'))
OUT = ROOT / 'reports/week9/augmentation_quality'


def main():
    counts = {}
    for name, path in LOGS.items():
        with path.open(encoding='utf-8-sig', newline='') as f:
            counts[name] = Counter(row['decision'] for row in csv.DictReader(f))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'semantic_review_summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'reviewed', 'keep', 'review', 'reject'])
        for name, c in counts.items():
            writer.writerow([name, sum(c.values()), c['keep'], c['review'], c['reject']])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = list(counts)[::-1]
    left = [0] * len(names)
    for key, label, color in DECISIONS:
        values = [counts[n][key] for n in names]
        bars = ax.barh(names, values, left=left, label=label, color=color)
        ax.bar_label(bars, labels=[str(v) for v in values], label_type='center', color='white', fontweight='bold')
        left = [a + b for a, b in zip(left, values)]
    ax.set_xlabel('Candidates (50 per method)')
    ax.set_title('Manual semantic review, one reviewer (acceptance is not detector performance)', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(ncols=3, loc='upper center', bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / 'semantic_review_comparison.png', dpi=180)
    for name, c in counts.items():
        print(name, dict(c))


if __name__ == '__main__':
    main()
