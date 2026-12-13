"""WashLens: measure the actual pixel changes of matched C and D candidates.
No training or image/annotation/review changes. Reports contain aggregate data only.
Run from project: python src/data/analyze_augmentation_strength.py
"""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_synthetic_symbols import load_batch, read_boxes, pixel_box, index
from review_control_augmentations import load_controls

ROOT = Path(__file__).resolve().parents[2]


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float32)


def measure(original, generated, boxes, mask):
    if original.shape != generated.shape or mask.shape != original.shape[:2]:
        raise ValueError('Image or mask shape mismatch')
    if not boxes or not mask.any():
        raise ValueError('Empty annotations or mask')
    diff = np.abs(generated - original).mean(axis=2)
    h, w = diff.shape
    union = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(union)
    for box in boxes:
        x1, y1, x2, y2 = pixel_box(box, (w,h))
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Empty box region')
        draw.rectangle((x1,y1,x2-1,y2-1), fill=255)
    region = np.asarray(union) > 0
    # Luma proxy in the encoded RGB values, not calibrated physical luminance.
    weights = np.array([.299,.587,.114],dtype=np.float32)
    a = original @ weights; b = generated @ weights
    # Average absolute change in per-symbol luma standard deviation (local contrast).
    contrast = []
    for box in boxes:
        x1,y1,x2,y2 = pixel_box(box,(w,h))
        contrast.append(abs(float(b[y1:y2,x1:x2].std()) - float(a[y1:y2,x1:x2].std())))
    return dict(full_mae=float(diff.mean()), symbol_mae=float(diff[region].mean()),
                symbol_p90=float(np.percentile(diff[region],90)),
                symbol_changed_5_pct=float(100*np.mean(diff[region]>=5)),
                symbol_luma_shift=float((b-a)[region].mean()),
                mean_symbol_contrast_change=float(np.mean(contrast)),
                mask_mae=float(diff[mask>0].mean()),
                outside_mask_mae=float(diff[mask==0].mean()) if (mask==0).any() else None,
                mask_coverage_pct=float(100*np.mean(mask>0)))


def run(root):
    batch = root/'data/synthetic/batch_001'
    c = index(load_batch(batch))
    drows, _ = load_controls(root,'D')
    d = {r['paired_diffusion_output']:r for r in drows}
    if len(c)!=50 or len(drows)!=50 or set(c)!=set(d):
        raise ValueError('Expected 50 unique matched C/D pairs')
    grouped = defaultdict(list)
    paired = defaultdict(list)
    source_levels = defaultdict(list)
    for key, cr in sorted(c.items()):
        dr = d[key]
        level = float(cr['texture_level'])
        if (cr['source'] != dr['source'] or cr['source_group'] != dr['source_group']
                or level != float(dr['texture_level']) or cr['split'] != 'train' or dr['split'] != 'train'):
            raise ValueError(f'Pair mismatch: {key}')
        if not cr['technical_pass'] or not dr['technical_pass']:
            raise ValueError(f'Technical check failed: {key}')
        source_levels[cr['source']].append(level)
        original = rgb(cr['original_path'])
        boxes = read_boxes(cr['original_label'])
        with Image.open(batch/'masks'/f"{Path(cr['source']).stem}.png") as im:
            mask = np.asarray(im.convert('L'))
        scores = {}
        for method, record in [('C',cr),('D',dr)]:
            if record['generated_label'].read_bytes()!=cr['original_label'].read_bytes():
                raise ValueError(f'Annotation mismatch: {key}')
            scores[method]=measure(original,rgb(record['generated_path']),boxes,mask)
            grouped[(method,level)].append(scores[method])
        paired[level].append(scores['D']['symbol_mae']-scores['C']['symbol_mae'])
    if len(source_levels)!=25 or any(sorted(v)!=[.2,.4] for v in source_levels.values()):
        raise ValueError('Expected 25 sources with two levels each')
    out = root/'reports/week9/augmentation_strength'
    out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for level in (.2,.4):
        for method in ('C','D'):
            records=grouped[(method,level)]
            row={'method':method,'level':level,'n':len(records)}
            for metric in records[0]:
                v=[r[metric] for r in records if r[metric] is not None]
                row[f'{metric}_median']=round(float(np.median(v)),6) if v else ''
                row[f'{metric}_q1']=round(float(np.percentile(v,25)),6) if v else ''
                row[f'{metric}_q3']=round(float(np.percentile(v,75)),6) if v else ''
            summary.append(row)
    with (out/'strength_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    pairrows=[]
    print('=== WashLens C/D augmentation strength ===')
    print('Matched candidate pairs: 50 | unique sources: 25 | all candidates, not just KEEP')
    print('MAE = mean absolute RGB pixel difference (0-255 scale); median across images')
    for row in summary:
        print(f"{row['method']} | level {row['level']:.1f} | n={row['n']} | full MAE={row['full_mae_median']:.3f} | symbol MAE={row['symbol_mae_median']:.3f} | symbol pixels changed >=5: {row['symbol_changed_5_pct_median']:.2f}% | contrast change={row['mean_symbol_contrast_change_median']:.3f}")
    for level, vals in sorted(paired.items()):
        v=np.array(vals)
        row=dict(level=level,n=len(v),median_D_minus_C_symbol_mae=float(np.median(v)),q1=float(np.percentile(v,25)),q3=float(np.percentile(v,75)),D_lower=int(np.sum(v<0)),D_higher=int(np.sum(v>0)),equal=int(np.sum(v==0)))
        pairrows.append(row)
        print(f"Level {level:.1f} | paired D-C symbol MAE median={row['median_D_minus_C_symbol_mae']:.3f} | D lower in {row['D_lower']}/{len(v)} pairs")
    with (out/'paired_difference_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(pairrows[0])); writer.writeheader(); writer.writerows(pairrows)
    fig,ax=plt.subplots(figsize=(9,5))
    keys=[('C',.2),('D',.2),('C',.4),('D',.4)]
    ax.boxplot([[r['symbol_mae'] for r in grouped[k]] for k in keys])
    ax.set_xticks(range(1,5),[f'{m} / {l:.1f}' for m,l in keys]); ax.set_ylabel('Mean absolute RGB change inside symbol boxes (0–255)')
    ax.set_title('Actual augmentation strength: matched C and D candidates')
    ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(out/'symbol_strength_comparison.png',dpi=160); plt.close(fig)
    print('Saved:',out)
    print('Descriptive only: no semantic approval, perceptual equivalence, or detector benefit inferred.')

if __name__=='__main__':
    run(ROOT)
