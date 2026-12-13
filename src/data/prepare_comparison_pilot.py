"""WashLens: audit matched B/C/D candidates; export approved pilot additions only.
Run from project: python src/data/prepare_comparison_pilot.py
After all reviews: python src/data/prepare_comparison_pilot.py --build
No training, no changes to datasets, no public upload.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import os
from PIL import Image
from review_synthetic_symbols import load_batch, load_csv, index, read_boxes, FIELDS
from review_control_augmentations import load_controls

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('B', 'C', 'D')


def assigned(records):
    by_source = defaultdict(list)
    for r in records:
        by_source[r['source']].append(r)
    pairs = [sorted(by_source[s], key=lambda r: float(r['texture_level'])) for s in sorted(by_source)]
    if len(pairs) != 25 or any([float(r['texture_level']) for r in p] != [.2, .4] for p in pairs):
        raise ValueError('Expected 25 source pairs at levels 0.2 and 0.4')
    return {'Noa': [r for p in pairs[:12] for r in p]+[pairs[-1][0]],
            'Nadav': [r for p in pairs[12:24] for r in p]+[pairs[-1][1]]}


def check_decision(row, record):
    if set(row) != set(FIELDS) or row['source'] != record['source'] or row['output'] != record['output'] or float(row['texture_level']) != float(record['texture_level']):
        raise ValueError('Review metadata mismatch: '+record['output'])
    n = len(read_boxes(record['original_label']))
    checked = [int(v) for v in row['symbols_checked'].split(';') if v]
    if (int(row['total_symbols']) != n or len(checked) != len(set(checked)) or not set(checked).issubset(range(1,n+1))
        or row['decision'] not in ('keep','review','reject') or not row['reviewer'].strip() or not row['reason'].strip()):
        raise ValueError('Invalid review: '+record['output'])
    if row['decision'] == 'keep' and not (record['technical_pass'] and row['technical_pass']=='true' and row['full_image_checked']=='true' and set(checked)==set(range(1,n+1))):
        raise ValueError('KEEP without complete checks: '+record['output'])


def collect_reviews(root, method, records, batch):
    # Prefer the canonical merged/local log. Do not read the earlier AI screening CSV.
    canonical = batch/'review'/('semantic_review_decisions_team.csv' if method=='C' else f'semantic_review_{method}.csv')
    expected = index(records)
    assignment = assigned(records)
    if canonical.exists():
        sources = [(canonical,expected,None)]
    else:
        sources = []
        for who, subset in assignment.items():
            if method=='C':
                p = batch/'review'/f'semantic_review_{who}.csv'
            else:
                p = root/'control_review_returns'/f'semantic_review_{method}_{who}.csv'
            sources.append((p,index(subset),who))
    result = {}
    for path, allowed, who in sources:
        if not path.exists():
            print('  Missing review file:',path.relative_to(root))
            continue
        print('  Reading:',path.relative_to(root))
        for key,row in index(load_csv(path)).items():
            if key not in allowed or key in result or (who and row['reviewer'] != who):
                raise ValueError('Unexpected/duplicate reviewer decision: '+key)
            check_decision(row,allowed[key]); result[key]=row
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    base = root/'data/processed/washlens_baseline_v1'
    batch = root/'data/synthetic/batch_001'
    c = load_batch(batch)
    b, bb = load_controls(root,'B')
    d, db = load_controls(root,'D')
    sets = {'B':b,'C':c,'D':d}; batches={'B':bb,'C':batch,'D':db}
    cidx=index(c); assigned(c)
    pairs = {'C':cidx}
    for m in ('B','D'):
        pairs[m]={r['paired_diffusion_output']:r for r in sets[m]}
        if set(pairs[m])!=set(cidx) or len(sets[m])!=len(cidx): raise ValueError('Unmatched variants '+m)
    manifest=load_csv(base/'dataset_manifest.csv')
    counts=Counter(r['new_split'] for r in manifest)
    if counts != {'train':7465,'valid':1738,'test':1518}: raise ValueError(f'Unexpected V1 split counts: {counts}')
    training={Path(r['output_image']).name:r for r in manifest if r['new_split']=='train'}
    if len(training)!=7465: raise ValueError('Duplicate training filenames')
    groups=defaultdict(set)
    for r in manifest: groups[r['source_group']].add(r['new_split'])
    if any(len(v)>1 for v in groups.values()): raise ValueError('Identified source-group overlap')
    source_checks={}
    for key, cr in cidx.items():
        src=cr['source']; item=training.get(src)
        if not item or item['source_group']!=cr['source_group']: raise ValueError('Source not in V1 train: '+src)
        oi=base/item['output_image']; ol=base/item['output_label']
        if src not in source_checks:
            if sha(oi)!=sha(cr['original_path']) or ol.read_bytes()!=cr['original_label'].read_bytes(): raise ValueError('Original differs from V1: '+src)
            source_checks[src]=True
        for m in METHODS:
            r=pairs[m][key]
            if r['source']!=src or r['source_group']!=cr['source_group'] or float(r['texture_level'])!=float(cr['texture_level']) or r['split']!='train': raise ValueError('Pair mismatch: '+key)
            if r['generated_label'].read_bytes()!=ol.read_bytes(): raise ValueError('Annotation mismatch: '+r['output'])
            with Image.open(oi) as im, Image.open(r['generated_path']) as aug:
                if im.size!=aug.size: raise ValueError('Dimension mismatch: '+r['output'])
                aug.verify()
    print('=== WashLens comparison pilot ===')
    print('Base train: 7465 | validation: 1738 | held-out public test: 1518')
    print('Matched candidate slots:',len(cidx),'| unique training sources:',len(source_checks))
    print('Identified source-group overlap: 0')
    reviews={}
    for m in METHODS:
        print('\nMethod',m)
        reviews[m]=collect_reviews(root,m,sets[m],batches[m])
        stats=Counter(r['decision'] for r in reviews[m].values())
        print(f"  Technical pass: {sum(bool(r['technical_pass']) for r in sets[m])}/50")
        print(f"  Reviewed: {len(reviews[m])}/50 | KEEP {stats['keep']} | REVIEW {stats['review']} | REJECT {stats['reject']}")
    approved=[key for key in sorted(cidx) if all(reviews[m].get(pairs[m][key]['output'],{}).get('decision')=='keep' for m in METHODS)]
    ready=all(len(reviews[m])==50 for m in METHODS)
    print('\nMatched KEEP variants so far:',len(approved))
    print('Review coverage complete:',ready)
    print('REVIEW and REJECT are never included.')
    return pairs,approved,ready


def export(root,pairs,approved):
    if not approved: raise ValueError('No matched approved variants; do not train comparison.')
    out=root/'data/processed/washlens_pilot_additions.zip'
    if out.exists(): raise FileExistsError(f'Existing archive not overwritten: {out}')
    tmp=out.with_suffix('.zip.partial')
    rows=[]
    try:
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            for i,key in enumerate(approved,1):
                cr=pairs['C'][key]
                row={'slot':i,'source':cr['source'],'texture_level':float(cr['texture_level']),'source_group':cr['source_group'],'files':{}}
                for m in METHODS:
                    r=pairs[m][key]; ext=r['generated_path'].suffix.lower()
                    img=f'{m}/images/pilot_{i:03d}{ext}'; lab=f'{m}/labels/pilot_{i:03d}.txt'
                    z.write(r['generated_path'],img); z.write(r['generated_label'],lab)
                    row['files'][m]={'image':img,'label':lab,'sha256_image':sha(r['generated_path']),'sha256_label':sha(r['generated_label'])}
                rows.append(row)
            z.writestr('manifest.json',json.dumps({'base':'washlens_baseline_v1','n':len(rows),'pairs':rows},indent=2))
        os.replace(tmp,out)
    finally:
        tmp.unlink(missing_ok=True)
    print('Private additions archive:',out)
    print('Each of B/C/D adds',len(rows),'approved matched variants. No test or validation images exported.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--build',action='store_true'); args=p.parse_args()
    pairs,approved,ready=audit(ROOT)
    if args.build:
        if not ready: raise SystemExit('BLOCKED: complete all three review logs before building.')
        export(ROOT,pairs,approved)
    else:
        print('CHECK ONLY: no files created, changed or uploaded.')

if __name__=='__main__': main()
