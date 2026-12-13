"""Reproduce Week9 diagnostic matching and summarize validation error factors.
Run from project root: python src/data/analyze_error_factors.py
Only aggregate CSV/PNG outputs; does not modify input files or train a model.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CATS = ('correct','classification_error','localization_error','localization_and_class_error','missed_object')
SIZE = ('<1%', '1–5%', '5–20%', '20%+')
FREQ = ('<30','30–99','100–499','500+')

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def iou(a,b):
    x1=max(a['x1'],b['x1']); y1=max(a['y1'],b['y1'])
    x2=min(a['x2'],b['x2']); y2=min(a['y2'],b['y2'])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=area(a)+area(b)-inter
    return inter/union if union>0 else 0

def area(a):
    return (a['x2']-a['x1'])*(a['y2']-a['y1'])

def boxes(rows):
    out=defaultdict(list)
    for r in rows:
        b={**r, **{k:float(r[k]) for k in ('x1','y1','x2','y2')}, 'class_id':int(r['class_id'])}
        if area(b)<=0: raise ValueError('Invalid box')
        out[r['image']].append(b)
    return out

def size_bucket(b):
    a=area(b)*100
    return SIZE[0 if a<1 else 1 if a<5 else 2 if a<20 else 3]

def freq_bucket(n):
    return FREQ[0 if n<30 else 1 if n<100 else 2 if n<500 else 3]

def aggregate(groups, order, out, stem, xlabel, title):
    rows=[]
    for k in order:
        c=groups[k]; n=sum(c.values())
        rows.append({'group':k,'total_objects':n,**{t:c[t] for t in CATS},'correct_rate_pct':round(100*c['correct']/n,4) if n else '', 'missed_rate_pct':round(100*c['missed_object']/n,4) if n else ''})
    with (out/f'{stem}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig,ax=plt.subplots(figsize=(9,4.8)); x=list(range(len(rows))); bottom=[0.0]*len(rows)
    for cat,label in zip(CATS,('Correct','Class error','Localization error','Both errors','Missed')):
        values=[100*r[cat]/r['total_objects'] if r['total_objects'] else 0 for r in rows]
        ax.bar(x,values,bottom=bottom,label=label)
        bottom=[a+b for a,b in zip(bottom,values)]
    ax.set_xticks(x,[f"{r['group']}\nn={r['total_objects']:,}" for r in rows]); ax.set_ylim(0,105)
    ax.set_ylabel('Share of annotated objects (%)'); ax.set_xlabel(xlabel); ax.set_title(title)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=3,frameon=False)
    fig.text(.5,.015,'Fixed-threshold diagnostic matching on validation; not AP or causal evidence.',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.32,top=.88); fig.savefig(out/f'{stem}.png',dpi=180); plt.close(fig)
    for r in rows: print(r['group'], 'n=',r['total_objects'],'correct %=',r['correct_rate_pct'],'missed %=',r['missed_rate_pct'])


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=root/'reports/week9/error_analysis'); p.add_argument('--output',type=Path,default=root/'reports/week9/error_analysis/factors'); p.add_argument('--training-counts',type=Path,default=root/'data/processed/washlens_baseline_v1/class_distribution.csv'); args=p.parse_args()
    cfg=json.loads((args.input/'analysis_config.json').read_text(encoding='utf-8'))
    match=float(cfg['matching_iou_threshold']); partial=.1
    gt=boxes(read(args.input/'validation_ground_truth.csv')); preds=boxes(read(args.input/'validation_predictions.csv'))
    expected=Counter((r['image'],r['ground_truth'],r['prediction'],r['error_type']) for r in read(args.input/'validation_error_analysis.csv'))
    actual=Counter(); by_size=defaultdict(Counter); by_val=defaultdict(Counter); by_train=defaultdict(Counter)
    support=Counter(b['class_name'] for bs in gt.values() for b in bs)
    train=None
    if args.training_counts.is_file():
        train={r['class_name']:int(r['objects']) for r in read(args.training_counts) if r['split']=='train'}
        if not set(support)<=train.keys(): raise ValueError('Training class mapping incomplete')
    for image in sorted(gt.keys()|preds.keys()):
        g=gt.get(image,[]); pr=preds.get(image,[]); ug=set(); up=set()
        def record(a,b,cat):
            actual[(image,a['class_name'] if a else '',b['class_name'] if b else '',cat)]+=1
            if a:
                by_size[size_bucket(a)][cat]+=1
                by_val[freq_bucket(support[a['class_name']])][cat]+=1
                if train is not None: by_train[freq_bucket(train[a['class_name']])][cat]+=1
        pairs=sorted(((iou(a,b),i,j) for i,a in enumerate(g) for j,b in enumerate(pr)),reverse=True)
        for strong in (True,False):
            for score,i,j in pairs:
                if not (score>=match if strong else partial<=score<match) or i in ug or j in up: continue
                same=g[i]['class_id']==pr[j]['class_id']
                cat=('correct' if same else 'classification_error') if strong else ('localization_error' if same else 'localization_and_class_error')
                record(g[i],pr[j],cat); ug.add(i); up.add(j)
        for i,a in enumerate(g):
            if i not in ug: record(a,None,'missed_object')
        for j,b in enumerate(pr):
            if j not in up: record(None,b,'extra_prediction')
    if actual!=expected: raise ValueError(f'Matching does not reproduce original rows: {(actual-expected).total()} extra / {(expected-actual).total()} missing')
    args.output.mkdir(parents=True,exist_ok=True)
    print('Verified matching against original diagnostic records:',sum(actual.values()))
    print('\nBY BOX AREA'); aggregate(by_size,SIZE,args.output,'errors_by_box_size','Ground-truth box area (% of image)','Validation outcomes by symbol size')
    print('\nBY VALIDATION CLASS SUPPORT'); aggregate(by_val,FREQ,args.output,'errors_by_validation_support','Validation objects per class','Validation outcomes by class support')
    if train is not None:
        print('\nBY TRAINING CLASS FREQUENCY'); aggregate(by_train,FREQ,args.output,'errors_by_training_frequency','Training objects per class','Validation outcomes by training class frequency')
    else: print('Training frequency analysis skipped: supply class_distribution.csv to --training-counts.')
    print('Saved:',args.output)

if __name__=='__main__': main()
