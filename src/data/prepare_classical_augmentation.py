"""WashLens V1 pilot: create matched classical augmentation candidates (arm B).
No training; no changes to existing images or labels. Python 3.10+.
Run from project root: python src/data/prepare_classical_augmentation.py
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
import tempfile
import shutil

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    0.2: dict(brightness_delta=0.10, contrast=0.95, blur_radius=0.35, noise_sigma=1.5),
    0.4: dict(brightness_delta=0.18, contrast=0.85, blur_radius=0.65, noise_sigma=3.0),
}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def filename(value):
    if not isinstance(value, str) or not value or value in ('.','..') or '/' in value or '\\' in value:
        raise ValueError(f'Expected plain filename: {value!r}')
    return value

def check_labels(raw, n_classes):
    count = 0
    for line in raw.decode('utf-8').splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        x, y, w, h = map(float, (x,y,w,h))
        if not 0 <= int(c) < n_classes or not all(math.isfinite(v) for v in (x,y,w,h)) or w <= 0 or h <= 0 or min(x-w/2,y-h/2) < -1e-6 or max(x+w/2,y+h/2) > 1+1e-6:
            raise ValueError(f'Invalid YOLO annotation: {line}')
        count += 1
    if not count:
        raise ValueError('Empty source annotation')
    return count

def augment(image, level, seed):
    profile = PROFILES[level]
    brightness = 1 + random.Random(seed).choice((-1,1))*profile['brightness_delta']
    result = ImageEnhance.Brightness(image).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(profile['contrast'])
    result = result.filter(ImageFilter.GaussianBlur(profile['blur_radius']))
    a = np.asarray(result, dtype=np.float32)
    # Shared channel noise avoids adding artificial colored speckles to symbols.
    noise = np.random.default_rng(seed).normal(0,profile['noise_sigma'],size=(*a.shape[:2],1))
    a = np.clip(np.rint(a + noise),0,255).astype(np.uint8)
    return Image.fromarray(a), dict(brightness=brightness, **profile)

def preview(stage, batch, rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['source']].append(r)
    sources = sorted(grouped)[:5]
    W,H = 300,270
    sheet = Image.new('RGB',(W*3,H*len(sources)+30),'white')
    d = ImageDraw.Draw(sheet)
    for i, title in enumerate(['Original training source','B: mild','B: stronger']):
        d.text((i*W+10,8),title,fill='black')
    for j, source in enumerate(sources):
        rs = sorted(grouped[source],key=lambda r:r['pilot_pair_level'])
        paths = [batch/'sources'/source] + [stage/'images'/r['output'] for r in rs]
        for i, path in enumerate(paths):
            with Image.open(path) as im:
                thumb = ImageOps.contain(im.convert('RGB'),(W-20,H-35))
            sheet.paste(thumb,(i*W+(W-thumb.width)//2,30+j*H))
            d.text((i*W+8,30+j*H+H-29),path.stem[:42],fill='black')
    sheet.save(stage/'preview.png')

def run(root, batch, output):
    import yaml
    if output.exists():
        raise FileExistsError(f'Output already exists; no files overwritten: {output}')
    baseline = root/'data/processed/washlens_baseline_v1'
    classes = yaml.safe_load((baseline/'data.yaml').read_text(encoding='utf-8'))['names']
    manifest = read_csv(baseline/'dataset_manifest.csv')
    training = {Path(r['output_image']).name:r for r in manifest if r['new_split']=='train'}
    assert len(training)==sum(r['new_split']=='train' for r in manifest), 'Duplicate training filenames'
    batch_rows = read_csv(batch/'batch_manifest.csv')
    batch_sources = {Path(r['output_image']).name:r for r in batch_rows}
    if len(batch_sources)!=25 or len(batch_rows)!=25:
        raise ValueError('Expected 25 unique source images in pilot batch')
    metadata = json.loads((batch/'generation_metadata.json').read_text(encoding='utf-8'))
    if len(metadata)!=50 or len({r['output'] for r in metadata})!=50:
        raise ValueError('Expected 50 unique diffusion candidates')
    groups = defaultdict(list)
    for r in metadata:
        src=filename(r['source']); filename(r['output']); filename(r['label'])
        if r['split']!='train' or src not in training or src not in batch_sources:
            raise ValueError(f'Not a confirmed training source: {src}')
        if not (r['source_group']==training[src]['source_group']==batch_sources[src]['source_group']) or batch_sources[src]['new_split']!='train':
            raise ValueError(f'Source provenance mismatch: {src}')
        groups[src].append(float(r['texture_level']))
    if set(groups)!=set(batch_sources) or any(sorted(v)!=[0.2,0.4] for v in groups.values()):
        raise ValueError('Expected each source to have one 0.2 and one 0.4 variant')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.classical_build_',dir=output.parent))
    rows=[]
    try:
        (stage/'images').mkdir(); (stage/'labels').mkdir()
        for item in sorted(metadata,key=lambda r:(r['source'],float(r['texture_level']))):
            src=item['source']; level=float(item['texture_level']); source=batch/'sources'/src
            label=source.with_suffix('.txt').read_bytes()
            train=training[src]
            if source.read_bytes()!=(baseline/train['output_image']).read_bytes() or label!=(baseline/train['output_label']).read_bytes():
                raise ValueError(f'Copied source differs from original training data: {src}')
            if label!=(batch/'labels'/item['label']).read_bytes():
                raise ValueError(f'Diffusion label differs from source: {src}')
            objects=check_labels(label,len(classes))
            if objects!=int(item['objects']):
                raise ValueError(f'Annotation count mismatch: {src}')
            seed=int.from_bytes(hashlib.sha256(f'42|B|{src}|{level}'.encode()).digest()[:4],'big')
            with Image.open(source) as im:
                image=im.convert('RGB')
            if image.size!=(int(item['width']),int(item['height'])):
                raise ValueError(f'Source image dimensions mismatch: {src}')
            result, params=augment(image,level,seed)
            if result.size!=image.size:
                raise ValueError('Unexpected geometric change')
            variant=1 if level==0.2 else 2
            stem=f'{Path(src).stem}_classic_{variant}'
            dst=stage/'images'/f'{stem}.png'; lab=stage/'labels'/f'{stem}.txt'
            if dst.exists() or lab.exists():
                raise ValueError(f'Output collision: {stem}')
            result.save(dst); lab.write_bytes(label)
            with Image.open(dst) as check:
                if check.size!=image.size or lab.read_bytes()!=label:
                    raise ValueError('Saved output failed technical verification')
            rows.append(dict(source=src,source_group=item['source_group'],split='train',
                 paired_diffusion_output=item['output'],pilot_pair_level=level,output=dst.name,label=lab.name,
                 method='classical_photometric',seed=seed,**params,width=image.width,height=image.height,
                 objects=objects,technical_pass=True,review_status='pending'))
        with (stage/'classical_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        preview(stage,batch,rows)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print('=== WashLens Classical Augmentation (B) ===')
    print('Training source images:',len(groups))
    print('Generated candidates:',len(rows))
    print('Technical pass:',sum(r['technical_pass'] for r in rows))
    print('Profiles:',dict(Counter(r['pilot_pair_level'] for r in rows)))
    print('Validation/test sources selected: 0')
    print('Semantic review / training approval: PENDING')
    print('Saved:',output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    args=p.parse_args(); root=args.root.resolve()
    run(root,root/'data/synthetic/batch_001',root/'data/processed/classical_batch_001')
