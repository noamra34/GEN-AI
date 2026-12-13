"""WashLens pilot D: procedural texture control, no diffusion or training.
Run: python src/data/prepare_nongenerative_textures.py
Uses the same sources, texture IDs, masks, blend levels and shading operator as C.
Procedural texture bank is a fixed control, not claimed perceptually equivalent to C.
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def plain(value):
    if not isinstance(value, str) or not value or value in ('.', '..') or '/' in value or '\\' in value:
        raise ValueError(f'Invalid filename: {value!r}')
    return value


def seed_for(name):
    return int.from_bytes(hashlib.sha256(f'42|D|{name}'.encode()).digest()[:4], 'big')


def procedural_texture(seed, size=512):
    """Fixed multi-scale random fields and smooth irregular crease-like shading."""
    rng = np.random.default_rng(seed)
    field = np.zeros((size, size), dtype=np.float32)
    for grid, weight in [(5, 0.45), (12, 0.25), (36, 0.12), (96, 0.05)]:
        coarse = rng.normal(0, 1, (grid, grid)).astype(np.float32)
        field += weight * np.asarray(Image.fromarray(coarse).resize((size, size), Image.Resampling.BICUBIC))
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    for _ in range(3):
        angle = rng.uniform(0, np.pi)
        u = x * np.cos(angle) + y * np.sin(angle)
        v = -x * np.sin(angle) + y * np.cos(angle)
        center = rng.uniform(-0.25, 1.0) + 0.04 * np.sin(v * rng.uniform(8, 18) + rng.uniform(0, 6))
        field += rng.uniform(-0.5, 0.5) * np.exp(-0.5 * ((u - center) / rng.uniform(.012, .055)) ** 2)
    lo, hi = np.percentile(field, [1, 99])
    return Image.fromarray(np.rint(np.clip((field - lo) / max(hi-lo, 1e-6), 0, 1) * 255).astype(np.uint8))


def mask_region(label, size, n_classes):
    # Exact region construction from the C notebook, cell 19 (8% box padding).
    width, height = size
    hard = Image.new('L', size, 0)
    draw = ImageDraw.Draw(hard)
    count = 0
    for line in label.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        c, xc, yc, bw, bh = line.split()
        xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
        if not 0 <= int(c) < n_classes or not all(math.isfinite(v) for v in (xc,yc,bw,bh)) or min(bw,bh)<=0 or min(xc-bw/2,yc-bh/2)<-1e-6 or max(xc+bw/2,yc+bh/2)>1+1e-6:
            raise ValueError(f'Invalid annotation: {line}')
        x1 = max(0, math.floor((xc-bw/2-bw*.08)*width))
        y1 = max(0, math.floor((yc-bh/2-bh*.08)*height))
        x2 = min(width-1, math.ceil((xc+bw/2+bw*.08)*width))
        y2 = min(height-1, math.ceil((yc+bh/2+bh*.08)*height))
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Degenerate box')
        draw.rectangle((x1,y1,x2,y2),fill=255)
        count += 1
    if not count:
        raise ValueError('Empty annotations')
    return hard.getbbox(), count


def blend(image, mask, region, texture, level):
    # Same local multiplicative shading operator as C notebook cell 20.
    width,height=image.size
    x1,y1,x2,y2=region
    t=np.asarray(texture.convert('L').resize((x2-x1,y2-y1)).filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)
    low,high=np.percentile(t,[5,95])
    normalized=np.clip((t-low)/max(high-low,1),0,1)
    shading=np.ones((height,width),dtype=np.float32)
    shading[y1:y2,x1:x2]=1+level*(normalized-.5)
    original=np.asarray(image,dtype=np.float32)
    alpha=np.asarray(mask,dtype=np.float32)[:,:,None]/255.0
    combined=original*(1-alpha)+(original*shading[:,:,None])*alpha
    return Image.fromarray(np.clip(combined,0,255).astype(np.uint8))


def preview(stage,batch,rows):
    grouped=defaultdict(list)
    for row in rows: grouped[row['source']].append(row)
    sources=sorted(grouped)[:5]
    W,H=300,270
    canvas=Image.new('RGB',(W*3,H*len(sources)+30),'white')
    draw=ImageDraw.Draw(canvas)
    for i,title in enumerate(['Original training source','D: level 0.2','D: level 0.4']):
        draw.text((i*W+10,8),title,fill='black')
    for j,source in enumerate(sources):
        rs=sorted(grouped[source],key=lambda r:r['texture_level'])
        for i,p in enumerate([batch/'sources'/source]+[stage/'images'/r['output'] for r in rs]):
            with Image.open(p) as im: thumb=ImageOps.contain(im.convert('RGB'),(W-20,H-35))
            canvas.paste(thumb,(i*W+(W-thumb.width)//2,30+j*H))
            draw.text((i*W+8,30+j*H+H-29),p.stem[:42],fill='black')
    canvas.save(stage/'preview.png')


def run(root):
    batch=root/'data/synthetic/batch_001'
    baseline=root/'data/processed/washlens_baseline_v1'
    output=root/'data/processed/nongenerative_texture_batch_001'
    if output.exists():
        raise FileExistsError(f'Output already exists; no files overwritten: {output}')
    classes=yaml.safe_load((baseline/'data.yaml').read_text(encoding='utf-8'))['names']
    manifest=read_csv(baseline/'dataset_manifest.csv')
    train_rows=[r for r in manifest if r['new_split']=='train']
    training={Path(r['output_image']).name:r for r in train_rows}
    if len(training)!=len(train_rows): raise ValueError('Duplicate training filenames')
    br=read_csv(batch/'batch_manifest.csv')
    batch_sources={Path(r['output_image']).name:r for r in br}
    meta=json.loads((batch/'generation_metadata.json').read_text(encoding='utf-8'))
    if len(br)!=25 or len(batch_sources)!=25 or len(meta)!=50 or len({r['output'] for r in meta})!=50:
        raise ValueError('Expected pilot with 25 sources and 50 unique outputs')
    groups=defaultdict(list)
    for r in meta:
        src=plain(r['source']); plain(r['output']); plain(r['label']); plain(r['texture'])
        if src not in training or src not in batch_sources or r['split']!='train' or batch_sources[src]['new_split']!='train' or r['source_group']!=training[src]['source_group'] or r['source_group']!=batch_sources[src]['source_group']:
            raise ValueError(f'Invalid training provenance: {src}')
        groups[src].append(float(r['texture_level']))
    if set(groups)!=set(batch_sources) or any(sorted(v)!=[.2,.4] for v in groups.values()):
        raise ValueError('Missing matched levels')
    texture_ids=sorted({r['texture'] for r in meta})
    # Include all actual C bank IDs, even if a texture was unused in this pilot.
    texture_ids=sorted(set(texture_ids)|{p.name for p in (batch/'textures').glob('texture_*.png')})
    if not all((batch/'textures'/t).is_file() for t in texture_ids): raise ValueError('Missing C texture bank file')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.nongenerative_build_',dir=output.parent))
    rows=[]
    try:
        for sub in ('images','labels','textures'): (stage/sub).mkdir()
        bank={}
        for tex in texture_ids:
            seed=seed_for(tex); generated=procedural_texture(seed)
            fname=f'procedural_{Path(tex).stem}.png'
            generated.save(stage/'textures'/fname)
            bank[tex]=(generated,seed,fname)
        for item in sorted(meta,key=lambda r:(r['source'],float(r['texture_level']))):
            src=item['source']; level=float(item['texture_level']); source=batch/'sources'/src
            label=source.with_suffix('.txt').read_bytes(); tr=training[src]
            if source.read_bytes()!=(baseline/tr['output_image']).read_bytes() or label!=(baseline/tr['output_label']).read_bytes() or label!=(batch/'labels'/item['label']).read_bytes():
                raise ValueError(f'Source or label mismatch: {src}')
            with Image.open(source) as im: image=im.convert('RGB')
            if image.size!=(int(item['width']),int(item['height'])): raise ValueError('Image dimension mismatch')
            region,objects=mask_region(label,image.size,len(classes))
            if objects!=int(item['objects']): raise ValueError('Object count mismatch')
            mask_path=batch/'masks'/f'{Path(src).stem}.png'
            with Image.open(mask_path) as im: mask=im.convert('L')
            if mask.size!=image.size or not mask.getbbox(): raise ValueError('Invalid saved C mask')
            texture,seed,texname=bank[item['texture']]
            result=blend(image,mask,region,texture,level)
            stem=f'{Path(src).stem}_procedural_{1 if level==.2 else 2}'
            dst=stage/'images'/f'{stem}.png'; lab=stage/'labels'/f'{stem}.txt'
            if dst.exists() or lab.exists(): raise ValueError('Output collision')
            result.save(dst); lab.write_bytes(label)
            with Image.open(dst) as saved: actual=np.asarray(saved.convert('RGB'),dtype=np.float32)
            original=np.asarray(image,dtype=np.float32); alpha=np.asarray(mask,dtype=np.float32)/255
            delta=np.abs(actual-original)
            if actual.shape!=original.shape or lab.read_bytes()!=label or not np.all(delta[alpha==0]==0) or not np.all(delta<=original*alpha[:,:,None]*level/2+1.0):
                raise ValueError(f'Technical validation failed: {dst.name}')
            rows.append(dict(source=src,source_group=item['source_group'],split='train',paired_diffusion_output=item['output'],texture_level=level,output=dst.name,label=lab.name,method='procedural_texture_augmentation',paired_diffusion_texture=item['texture'],texture=texname,texture_seed=seed,mask=mask_path.name,width=image.width,height=image.height,objects=objects,technical_pass=True,review_status='pending'))
        with (stage/'nongenerative_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        preview(stage,batch,rows)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print('=== WashLens Non-Generative Texture Augmentation (D) ===')
    print('Training source images:',len(groups))
    print('Procedural textures:',len(bank))
    print('Generated candidates:',len(rows))
    print('Technical pass:',sum(r['technical_pass'] for r in rows))
    print('Levels:',dict(Counter(r['texture_level'] for r in rows)))
    print('Validation/test sources selected: 0')
    print('Semantic review / training approval: PENDING')
    print('Saved:',output)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    run(parser.parse_args().root.resolve())
