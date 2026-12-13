from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--csv', type=Path, default=ROOT / 'data/synthetic/batch_001/review/review_decisions.csv')
parser.add_argument('--output', type=Path, default=ROOT / 'reports/eda_v1')
args = parser.parse_args()

with args.csv.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))

# Generation order: variant 1 = level 0.2, variant 2 = level 0.4.
# Verify this mapping against generation metadata if generation settings change.
levels = {'1': '0.2', '2': '0.4'}
statuses = ['keep', 'review', 'reject']
counts = defaultdict(Counter)
pairs = defaultdict(list)
seen = set()
for row in rows:
    output = row['output']
    source = row['source']
    variant = Path(output).stem.rsplit('_', 1)[-1]
    decision = row['decision'].strip().lower()
    assert output not in seen, f'Duplicate output: {output}'
    assert variant in levels, f'Unexpected variant: {output}'
    assert decision in statuses, f'Unreviewed/invalid decision: {output}'
    assert Path(output).stem == f'{Path(source).stem}_synthetic_{variant}', output
    seen.add(output)
    pairs[source].append(variant)
    counts[levels[variant]][decision] += 1

assert len(rows) == 50 and len(pairs) == 25, 'Expected 50 variants of 25 sources'
assert all(sorted(v) == ['1', '2'] for v in pairs.values()), 'Missing or duplicate variant'

print('=== Preliminary synthetic image review ===')
print('Source images:', len(pairs))
print('Generated variants:', len(rows))
for level in levels.values():
    print(f'Texture {level}: ' + ', '.join(f'{s.upper()}={counts[level][s]}' for s in statuses))
print('Total:', dict(Counter(r['decision'].strip().lower() for r in rows)))

fig, ax = plt.subplots(figsize=(9, 4.7))
positions = [1, 0]
left = [0, 0]
colors = ['#27816D', '#E2B04A', '#BB5A60']
for status, color in zip(statuses, colors):
    values = [counts[level][status] for level in levels.values()]
    bars = ax.barh(positions, values, left=left, height=.46, color=color, label=status.upper())
    for bar, value in zip(bars, values):
        if value:
            ax.text(bar.get_x()+value/2, bar.get_y()+bar.get_height()/2,
                    f'{value} ({value/25:.0%})', ha='center', va='center',
                    color='#18252A' if status=='review' else 'white', fontsize=12, fontweight='bold')
    left = [a+b for a,b in zip(left, values)]
ax.set_yticks(positions, ['Texture 0.2', 'Texture 0.4'])
ax.set_xlim(0, 25)
ax.set_xticks(range(0,26,5))
ax.set_xlabel('Generated images (25 per level)')
ax.spines[['top','right','left']].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.legend(loc='lower center', bbox_to_anchor=(.5,-.42), ncol=3, frameon=False)
fig.suptitle('WashLens | Preliminary synthetic image review', fontsize=17, fontweight='bold')
fig.text(.5,.885,'25 source images • 50 variants • visual screening of contact sheets', ha='center', fontsize=11, color='#4b5563')
fig.text(.5,.025,'Preliminary quality decisions, not detector performance or final training approval.', ha='center', fontsize=9, color='#4b5563')
fig.subplots_adjust(left=.18,right=.96,top=.79,bottom=.31)
args.output.mkdir(parents=True, exist_ok=True)
path = args.output / 'synthetic_review_summary.png'
fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.25)
plt.close(fig)
print('Graph saved:', path)
