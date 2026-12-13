"""WashLens batch_001: manual paired semantic review; never changes source data."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw
import yaml
from collections import defaultdict, Counter
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ['source', 'output', 'texture_level', 'decision', 'reason', 'reviewer',
          'symbols_checked', 'total_symbols', 'full_image_checked', 'technical_pass', 'reviewed_at_utc']


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def index(rows):
    result = {r['output']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate output filenames in review or metadata')
    return result


def local_file(folder, name):
    if Path(name).name != name or '/' in name or '\\' in name:
        raise ValueError(f'Unexpected filename: {name}')
    return folder / name


def load_batch(batch):
    meta = json.loads((batch / 'generation_metadata.json').read_text(encoding='utf-8'))
    audit = index(json.loads((batch / 'technical_audit.json').read_text(encoding='utf-8')))
    if set(index(meta)) != set(audit):
        raise ValueError('Generation metadata and technical audit disagree')
    records = []
    for item in sorted(meta, key=lambda r: (r['source'], float(r['texture_level']))):
        if item['split'] != 'train':
            raise ValueError('Only training sources may be augmented')
        original = local_file(batch / 'sources', item['source'])
        generated = local_file(batch / 'images', item['output'])
        original_label = original.with_suffix('.txt')
        label = local_file(batch / 'labels', item['label'])
        for p in (original, generated, original_label, label):
            if not p.is_file():
                raise FileNotFoundError(p)
        records.append({**item, 'original_path': original, 'generated_path': generated,
                        'original_label': original_label, 'generated_label': label,
                        'technical_pass': audit[item['output']]['technical_pass'] is True})
    if not records:
        raise ValueError('No generated images found')
    return records


def read_boxes(path):
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c = int(c)
        x, y, w, h = map(float, (x, y, w, h))
        if c < 0 or not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f'Invalid annotation: {path}')
        if min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
            raise ValueError(f'Box outside image: {path}')
        boxes.append((c, x, y, w, h))
    if not boxes:
        raise ValueError(f'Empty annotations: {path}')
    return boxes


def pixel_box(box, size, padding=0):
    _, x, y, w, h = box
    W, H = size
    return (max(0, math.floor((x-w*(.5+padding))*W)),
            max(0, math.floor((y-h*(.5+padding))*H)),
            min(W, math.ceil((x+w*(.5+padding))*W)),
            min(H, math.ceil((y+h*(.5+padding))*H)))


def save_rows(path, rows, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[r['output']] for r in records if r['output'] in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class Reviewer:
    def __init__(self, root, records, output, names, reviewer):
        self.root, self.records, self.output, self.names = root, records, output, names
        self.rows = index(load_csv(output)) if output.exists() else {}
        if set(self.rows) - set(index(records)):
            raise ValueError('Saved review contains unknown image names')
        self.i = next((i for i,r in enumerate(records) if r['output'] not in self.rows), 0)
        self.checked = set()
        self.photos = []
        self.zoom = tk.StringVar(value='Fit')
        self.overlay = tk.BooleanVar(value=True)
        self.full = tk.BooleanVar(value=False)
        self.reviewer = tk.StringVar(value=reviewer)
        self.reason = tk.StringVar()
        root.title(f'WashLens | Semantic review — {reviewer}')
        root.geometry(f'{min(1250, root.winfo_screenwidth()-60)}x{min(850, root.winfo_screenheight()-100)}')
        root.minsize(900, 540)
        top = ttk.Frame(root, padding=8); top.pack(fill='x')
        self.info = ttk.Label(top, wraplength=1100); self.info.pack(fill='x')
        row = ttk.Frame(top); row.pack(fill='x', pady=4)
        ttk.Label(row, text='Reviewer:').pack(side='left')
        ttk.Label(row, textvariable=self.reviewer, width=10).pack(side='left', padx=4)
        for text, command in [('Previous image', lambda:self.move(-1)), ('Next image', lambda:self.move(1)), ('Next pending', self.next_pending)]:
            ttk.Button(row, text=text, command=command).pack(side='left', padx=3)
        ttk.Label(row, text='Zoom:').pack(side='left', padx=(12,0))
        z = ttk.Combobox(row, textvariable=self.zoom, values=['Fit','1x','2x','4x','8x'], width=5, state='readonly'); z.pack(side='left')
        z.bind('<<ComboboxSelected>>', lambda e:self.render())
        ttk.Checkbutton(row, text='Boxes (full view)', variable=self.overlay, command=self.render).pack(side='left', padx=6)
        body = ttk.Frame(root); body.pack(fill='both', expand=True, padx=8)
        self.canvases = []
        for col, title in enumerate(['ORIGINAL', 'SYNTHETIC']):
            panel = ttk.Frame(body); panel.grid(row=0,column=col,sticky='nsew',padx=4)
            body.columnconfigure(col,weight=1,uniform='images'); body.rowconfigure(0,weight=1)
            ttk.Label(panel,text=title).grid(row=0,column=0,sticky='w')
            canvas = tk.Canvas(panel,bg='#303030',highlightthickness=0)
            canvas.grid(row=1,column=0,sticky='nsew')
            h = ttk.Scrollbar(panel,orient='horizontal',command=canvas.xview); h.grid(row=2,column=0,sticky='ew')
            v = ttk.Scrollbar(panel,orient='vertical',command=canvas.yview); v.grid(row=1,column=1,sticky='ns')
            canvas.configure(xscrollcommand=h.set,yscrollcommand=v.set)
            panel.columnconfigure(0,weight=1); panel.rowconfigure(1,weight=1)
            canvas.bind('<Configure>',lambda e:self.render())
            self.canvases.append(canvas)
        bottom = ttk.Frame(root,padding=8); bottom.pack(fill='x')
        self.symbol_info = ttk.Label(bottom); self.symbol_info.pack(fill='x')
        tools = ttk.Frame(bottom); tools.pack(fill='x',pady=4)
        for text,command in [('Full image',self.full_view),('Previous symbol',lambda:self.symbol_move(-1)),('Next symbol',lambda:self.symbol_move(1)),('Confirm symbol & next',self.confirm_symbol)]:
            ttk.Button(tools,text=text,command=command).pack(side='left',padx=3)
        ttk.Checkbutton(bottom,text='Full image checked: realistic, no misleading changes, annotations still appropriate',variable=self.full,command=self.check_full).pack(anchor='w')
        ttk.Label(bottom,text='Confirm only if class meaning, digits, dots, bars, crosses, outline and readability are preserved.').pack(anchor='w')
        reasons = ttk.Frame(bottom); reasons.pack(fill='x',pady=5)
        ttk.Label(reasons,text='Reason / notes:').pack(side='left')
        ttk.Entry(reasons,textvariable=self.reason).pack(side='left',fill='x',expand=True,padx=5)
        for text,decision in [('KEEP','keep'),('REVIEW','review'),('REJECT','reject')]:
            ttk.Button(reasons,text=text,command=lambda d=decision:self.save(d)).pack(side='left',padx=3)
        ttk.Label(bottom,text='KEEP requires full-image check, every symbol confirmed, and technical checks passed. REVIEW/REJECT require a reason.').pack(anchor='w')
        self.load()

    def load(self):
        r=self.records[self.i]
        with Image.open(r['original_path']) as im: self.original=im.convert('RGB')
        with Image.open(r['generated_path']) as im: self.generated=im.convert('RGB')
        self.boxes=read_boxes(r['original_label'])
        self.technical=(r['technical_pass'] and all(b[0] in self.names for b in self.boxes) and self.original.size==self.generated.size and
                        r['original_label'].read_bytes()==r['generated_label'].read_bytes())
        self.symbol=-1; self.checked=set(); self.full.set(False); self.reason.set('')
        self.zoom.set('Fit')
        self.update_info(); self.render()

    def update_info(self):
        r=self.records[self.i]; old=self.rows.get(r['output'],{})
        counts={d:sum(x['decision']==d for x in self.rows.values()) for d in ('keep','review','reject')}
        self.info.config(text=f"Image {self.i+1}/{len(self.records)} | {r['output']} | Level {r['texture_level']} | Technical: {'PASS' if self.technical else 'FAIL'}\nSaved: {len(self.rows)}/{len(self.records)} | Keep {counts['keep']} | Review {counts['review']} | Reject {counts['reject']} | Current saved decision: {old.get('decision','pending')}")
        if self.symbol<0: detail='Full image'
        else:
            c=self.boxes[self.symbol][0]
            detail=f'Symbol {self.symbol+1}/{len(self.boxes)} | Class {c}: {self.names.get(c,"unknown")} | '+('confirmed' if self.symbol in self.checked else 'not confirmed')
        self.symbol_info.config(text=f'{detail} | Confirmed symbols: {len(self.checked)}/{len(self.boxes)}')

    def render(self):
        if not hasattr(self,'original') or len(self.canvases)!=2: return
        self.photos=[]
        for canvas, im in zip(self.canvases,(self.original,self.generated)):
            display=im.copy()
            if self.symbol>=0:
                display=display.crop(pixel_box(self.boxes[self.symbol],im.size,.20))
            elif self.overlay.get():
                draw=ImageDraw.Draw(display)
                for i,b in enumerate(self.boxes):
                    x1,y1,x2,y2=pixel_box(b,im.size)
                    draw.rectangle((x1,y1,x2-1,y2-1),outline='lime',width=1)
                    draw.text((x1,max(0,y1-12)),str(i+1),fill='lime',stroke_width=1,stroke_fill='black')
            cw,ch=max(canvas.winfo_width(),1),max(canvas.winfo_height(),1)
            scale=min(cw/display.width,ch/display.height,8) if self.zoom.get()=='Fit' else int(self.zoom.get()[:-1])
            scale=min(scale,4096/max(display.size))
            display=display.resize((max(1,round(display.width*scale)),max(1,round(display.height*scale))),Image.Resampling.NEAREST)
            photo=ImageTk.PhotoImage(display); self.photos.append(photo)
            canvas.delete('all'); canvas.create_image(max(cw,display.width)//2,max(ch,display.height)//2,image=photo)
            canvas.configure(scrollregion=(0,0,max(cw,display.width),max(ch,display.height)))
            canvas.xview_moveto(0); canvas.yview_moveto(0)

    def full_view(self): self.symbol=-1; self.update_info(); self.render()
    def symbol_move(self,step):
        self.symbol=max(0,min(len(self.boxes)-1,self.symbol+step)); self.update_info(); self.render()
    def confirm_symbol(self):
        if self.symbol<0:
            self.symbol_move(1); return
        self.checked.add(self.symbol)
        if self.symbol+1<len(self.boxes): self.symbol+=1
        self.update_info(); self.render()
    def check_full(self):
        if self.full.get() and self.symbol!=-1:
            self.full.set(False)
            messagebox.showinfo('Full image','Open Full image and inspect both images before checking this box.')
    def move(self,step):
        target=max(0,min(len(self.records)-1,self.i+step))
        if target!=self.i:
            if (self.checked or self.full.get() or self.reason.get()) and not messagebox.askyesno('Unsaved review','Move without saving current checks?'): return
            self.i=target; self.load()
    def next_pending(self):
        for offset in range(1,len(self.records)+1):
            j=(self.i+offset)%len(self.records)
            if self.records[j]['output'] not in self.rows:
                self.i=j; self.load(); return
        messagebox.showinfo('Review','All images have a saved decision. REVIEW images still need resolution.')
    def save(self,decision):
        who=self.reviewer.get().strip(); reason=self.reason.get().strip()
        if not who: messagebox.showwarning('Reviewer','Enter your name or initials.'); return
        if decision=='keep' and not (self.technical and self.full.get() and len(self.checked)==len(self.boxes)):
            messagebox.showwarning('Incomplete checks','KEEP requires all symbols confirmed, a full-image check and technical pass.'); return
        if decision!='keep' and not reason: messagebox.showwarning('Reason','Enter a reason for REVIEW or REJECT.'); return
        r=self.records[self.i]
        row={'source':r['source'],'output':r['output'],'texture_level':r['texture_level'],
             'decision':decision,'reason':reason or 'All annotated symbols and full image manually checked',
             'reviewer':who,'symbols_checked':';'.join(str(i+1) for i in sorted(self.checked)),
             'total_symbols':len(self.boxes),'full_image_checked':str(self.full.get()).lower(),
             'technical_pass':str(self.technical).lower(),'reviewed_at_utc':datetime.now(timezone.utc).isoformat()}
        updated={**self.rows,r['output']:row}
        try: save_rows(self.output,updated,self.records)
        except OSError as e: messagebox.showerror('Save failed',str(e)); return
        self.rows=updated; self.checked=set(); self.full.set(False); self.reason.set('')
        self.update_info(); self.next_pending()



def assign(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['source']].append(row)
    if len(records) != 50 or len(groups) != 25:
        raise ValueError('Expected exactly 50 variants from 25 source images.')
    pairs = []
    for source in sorted(groups):
        pair = sorted(groups[source], key=lambda r: float(r['texture_level']))
        if len(pair) != 2 or [float(r['texture_level']) for r in pair] != [0.2, 0.4]:
            raise ValueError(f'Expected levels 0.2 and 0.4 for {source}')
        pairs.append(pair)
    # Keep both variants together for 24 sources; split one pair for 25 each.
    assigned = {'Noa': [r for pair in pairs[:12] for r in pair] + [pairs[-1][0]],
                'Nadav': [r for pair in pairs[12:24] for r in pair] + [pairs[-1][1]]}
    assert all(len(v) == 25 for v in assigned.values())
    assert set(index(assigned['Noa'])).isdisjoint(index(assigned['Nadav']))
    return assigned


def reviewer_log(batch, who):
    return batch / 'review' / f'semantic_review_{who}.csv'


def merge(batch, records, assignments):
    combined = {}
    for who, subset in assignments.items():
        path = reviewer_log(batch, who)
        rows = index(load_csv(path))
        expected = index(subset)
        if set(rows) != set(expected):
            raise ValueError(f'{who}: missing {len(set(expected)-set(rows))}, unexpected {len(set(rows)-set(expected))} decisions')
        for output, row in rows.items():
            item = expected[output]
            if row['reviewer'] != who or row['source'] != item['source'] or float(row['texture_level']) != float(item['texture_level']):
                raise ValueError(f'{who}: inconsistent metadata for {output}')
            if set(row) != set(FIELDS) or row['decision'] not in ('keep','review','reject') or not row['reason'].strip():
                raise ValueError(f'{who}: invalid decision for {output}')
            boxes = read_boxes(item['original_label'])
            checked = [int(x) for x in row['symbols_checked'].split(';') if x]
            if int(row['total_symbols']) != len(boxes) or len(checked) != len(set(checked)) or not set(checked).issubset(range(1,len(boxes)+1)):
                raise ValueError(f'{who}: invalid symbol checks for {output}')
            if row['decision'] == 'keep':
                if not (set(checked) == set(range(1,len(boxes)+1)) and row['full_image_checked']=='true' and row['technical_pass']=='true' and item['technical_pass']):
                    raise ValueError(f'{who}: incomplete KEEP checks for {output}')
                with Image.open(item['original_path']) as a, Image.open(item['generated_path']) as b:
                    if a.size != b.size or item['original_label'].read_bytes() != item['generated_label'].read_bytes():
                        raise ValueError(f'{who}: technical mismatch for {output}')
            if output in combined:
                raise ValueError(f'Duplicate decision: {output}')
            combined[output] = row
    if set(combined) != set(index(records)):
        raise ValueError('Merged decisions do not cover all 50 variants')
    dest = batch / 'review' / 'semantic_review_decisions_team.csv'
    save_rows(dest, combined, records)
    print('Merged:', len(combined), 'images')
    print(dict(Counter(row['decision'] for row in combined.values())))
    print('Saved:', dest)
    print('Original and preliminary decisions are unchanged. REVIEW remains unresolved.')


def windows_launcher(who):
    return r'''@echo off
setlocal
cd /d "%~dp0"
set "PY=py -3"
py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if not errorlevel 1 goto check_tk
set "PY=python"
python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if not errorlevel 1 goto check_tk
echo Python 3.10+ is required. Install from https://www.python.org/downloads/windows/
echo During installation select Add Python to PATH and keep Tcl/Tk enabled.
pause
exit /b 1
:check_tk
%PY% -c "import tkinter" >nul 2>&1
if errorlevel 1 (
  echo Tkinter is missing. Install Python with Tcl/Tk support.
  pause
  exit /b 1
)
%PY% -c "from PIL import Image, ImageTk; assert hasattr(Image, 'Resampling'); import yaml" >nul 2>&1
if not errorlevel 1 goto run_review
echo Installing required libraries Pillow and PyYAML...
%PY% -m pip install "Pillow>=9.1" PyYAML
if errorlevel 1 (
  echo Installation failed. Check your internet connection or send Noam a screenshot.
  pause
  exit /b 1
)
:run_review
%PY% src/data/review_synthetic_symbols_team.py --reviewer REVIEWER_NAME
if errorlevel 1 (
  echo Review stopped with an error. Send Noam a screenshot of this window.
  pause
  exit /b 1
)
echo Your saved CSV is in data\synthetic\batch_001\review\semantic_review_REVIEWER_NAME.csv
pause
'''.replace('REVIEWER_NAME',who).replace('\n','\r\n')


INSTRUCTIONS_HE = """WashLens — בדיקה סמנטית של תמונות גנרטיביות

מטרה: לבדוק אם השינוי בתמונה שמר על המשמעות של סמלי הכביסה ועל התיוגים. לא בודקים את איכות YOLO כאן.

1. חלצו את כל ה-ZIP (Extract All). אל תפעילו מתוך חלון ה-ZIP.
2. פתחו את תיקיית WashLens_Review. נעה: הפעילי START_NOA.bat. נדב: הפעל START_NADAV.bat.
3. צריך Python 3.10 ומעלה עם Tkinter. אם חסר, התקינו מהאתר python.org ובחרו Add Python to PATH. בהרצה הראשונה הקובץ מתקין Pillow ו-PyYAML אם חסרות (נדרש אינטרנט רק להתקנה). אין צורך ב-VS Code, Colab או GPU.
4. בכל תמונה ORIGINAL משמאל, SYNTHETIC מימין. בדקו את כל התמונה: האם השינוי סביר? האם הסמלים עדיין קריאים? האם נוספו או נעלמו סימנים והאם המלבנים עדיין מתאימים?
5. לחצו Next symbol כדי להתחיל לבדוק את הסמל הראשון. שם המחלקה מוצג מתחת לתמונות. השתמשו ב-Zoom ובגלילה לפי הצורך. השוו ספרות, נקודות, קווים, איקסים, צורה ומשמעות לתיוג המקורי. אם הכל תקין לחצו Confirm symbol & next. אם יש ספק אל תאשרו את הסמל. אפשר לעבור עם Next symbol ללא אישור. בדקו את כל הסמלים גם אם מצאתם בעיה.
6. לאחר סיום הסמלים חזרו ל-Full image. אם התמונה המלאה תקינה סמנו Full image checked.
7. KEEP: כל הסמלים אושרו, התמונה המלאה תקינה והבדיקה הטכנית PASS. תמונה מאתגרת מותרת אם עדיין קריאה ומתויגת נכון.
   REVIEW: יש ספק, למשל ספרה שאינה ברורה או תיוג מקורי חשוד. כתבו סיבה קצרה ב-Reason / notes.
   REJECT: משמעות או פרטים חשובים נפגעו, התיוג שגוי בוודאות, התמונה אינה מתאימה או נכשלה הבדיקה הטכנית. כתבו סיבה קצרה.
   דוגמאות לסיבות: Unreadable temperature digit; Incorrect original class; Excessive texture artifacts; Technical check failed.
8. כל החלטה נשמרת מיד; אפשר לסגור ולהפעיל שוב ולהמשיך מאותה חבילה שחולצה. אין צורך להזין שם. אין לשנות או למחוק את התמונות או לערוך ידנית את קובץ ה-CSV.
9. כשמופיע Saved: 25/25, סיימתם את הסבב. REVIEW נשאר פתוח לבדיקה נוספת ואינו מאושר לאימון.
10. שלחו לנעם רק את הקובץ המתאים מתוך data/synthetic/batch_001/review:
    semantic_review_Noa.csv או semantic_review_Nadav.csv

אם ההפעלה בלחיצה כפולה אינה עובדת, פתחו טרמינל בתיקיית WashLens_Review והריצו:
python -m pip install Pillow PyYAML
python src/data/review_synthetic_symbols_team.py --reviewer Noa
או עבור נדב החליפו את Noa ב-Nadav.

שיתוף פרטי לצוות בלבד, בכפוף לרישיונות הנתונים. אין להעלות את החבילה ל-GitHub או להפיץ לציבור.
"""


def package(batch, classes, records, destination):
    if destination.exists():
        raise FileExistsError(f'Package already exists: {destination}. Rename or move it before recreating.')
    config = yaml.safe_load(classes.read_text(encoding='utf-8'))
    names = config['names']
    names = {int(k): str(v) for k,v in names.items()} if isinstance(names,dict) else dict(enumerate(names))
    files = {batch/'generation_metadata.json', batch/'technical_audit.json'}
    for row in records:
        files.update(row[k] for k in ('original_path','generated_path','original_label','generated_label'))
        boxes = read_boxes(row['original_label'])
        if any(b[0] not in names for b in boxes):
            raise ValueError(f"Class ID missing from data.yaml: {row['source']}")
        with Image.open(row['original_path']) as a, Image.open(row['generated_path']) as b:
            a.load(); b.load()
    # Export class names only: no local paths, source manifests or previous decisions.
    root = 'WashLens_Review/'
    temp = destination.with_suffix('.partial')
    if temp.exists():
        raise FileExistsError(f'Previous partial package exists: {temp}')
    try:
        with ZipFile(temp, 'x', ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.write(path, root+'data/synthetic/batch_001/'+path.relative_to(batch).as_posix())
            archive.writestr(root+'data/processed/washlens_baseline_v1/data.yaml', yaml.safe_dump({'names': names}, sort_keys=True, allow_unicode=True))
            archive.write(Path(__file__), root+'src/data/review_synthetic_symbols_team.py')
            archive.writestr(root+'START_NOA.bat', windows_launcher('Noa').encode('ascii'))
            archive.writestr(root+'START_NADAV.bat', windows_launcher('Nadav').encode('ascii'))
            archive.writestr(root+'READ_ME_HE.txt', INSTRUCTIONS_HE.replace('\n','\r\n').encode('utf-8-sig'))
        with ZipFile(temp) as archive:
            bad=archive.testzip()
            if bad: raise ValueError(f'Invalid ZIP entry: {bad}')
        temp.rename(destination)
    finally:
        if temp.exists(): temp.unlink()
    print('Created:', destination)
    print('Noa: 25 images | Nadav: 25 images')
    print('Share privately; this archive contains source and generated images.')


def main():
    p=argparse.ArgumentParser(description='WashLens: separate, balanced team review (v2, Windows launchers)')
    p.add_argument('--batch',type=Path,default=ROOT/'data/synthetic/batch_001')
    p.add_argument('--classes',type=Path,default=ROOT/'data/processed/washlens_baseline_v1/data.yaml')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--reviewer',choices=['Noa','Nadav'])
    mode.add_argument('--merge',action='store_true')
    mode.add_argument('--package',action='store_true')
    args=p.parse_args()
    records=load_batch(args.batch)
    assignments=assign(records)
    if args.merge:
        merge(args.batch,records,assignments); return
    names=yaml.safe_load(args.classes.read_text(encoding='utf-8'))['names']
    names={int(k):v for k,v in names.items()} if isinstance(names,dict) else dict(enumerate(names))
    if args.package:
        package(args.batch,args.classes,records,ROOT/'WashLens_Team_Review.zip'); return
    subset=assignments[args.reviewer]
    output=reviewer_log(args.batch,args.reviewer)
    print(f'{args.reviewer}: {len(subset)} assigned images.\nReview log: {output}\nOriginal files and preliminary decisions are not modified.')
    root=tk.Tk(); Reviewer(root,subset,output,names,args.reviewer); root.mainloop()

if __name__=='__main__': main()
