"""WashLens: local, resumable image review. Never modifies raw data."""
import argparse
import csv
import hashlib
import os
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / 'data/processed/duplicate_analysis'
NORMALIZED = ROOT / 'data/processed/normalized_labels_v1'
REVIEW = ROOT / 'data/processed/quality_review'
LOG = REVIEW / 'review_decisions.csv'
FIELDS = ['path', 'dataset', 'old_split', 'new_split', 'source_group',
          'status', 'brightness', 'contrast', 'decision',
          'image_copy', 'label_copy']


def safe(path):
    path = Path(path).absolute()
    if os.name == 'nt':
        s = str(path)
        if s.startswith('\\\\?\\'):
            return path
        if s.startswith('\\\\'):
            return Path('\\\\?\\UNC\\' + s[2:])
        return Path('\\\\?\\' + s)
    return path


def read_csv(path):
    with safe(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def index_rows(rows):
    result = {r['path']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate path in CSV')
    return result


def load_records():
    manifest = index_rows(read_csv(ANALYSIS / 'split_manifest.csv'))
    quality = index_rows(read_csv(ANALYSIS / 'image_quality_report.csv'))
    if manifest.keys() != quality.keys():
        raise ValueError('Split and quality reports contain different images')
    result = []
    for path, row in manifest.items():
        q = quality[path]
        if q['split'] != row['new_split'] or q['dataset'] != row['dataset']:
            raise ValueError('Reports disagree; rerun the quality audit')
        result.append({**row, **{k: q[k] for k in ('status', 'brightness', 'contrast')}})
    return sorted(result, key=lambda r: (r['status'] == 'passed_basic_check',
                                         r['status'], r['dataset'], r['path']))


def save_log(decisions):
    safe(LOG.parent).mkdir(parents=True, exist_ok=True)
    temp = LOG.with_suffix('.tmp')
    with safe(temp).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(decisions):
            writer.writerow(decisions[key])
        f.flush()
        os.fsync(f.fileno())
    os.replace(safe(temp), safe(LOG))


def original_label(row):
    return (NORMALIZED / row['dataset'] / row['old_split'] / 'labels'
            / (Path(row['filename']).stem + '.txt'))


def destinations(row, decision, backup):
    base = REVIEW / 'keep' if decision == 'keep' else backup
    base = base / row['dataset'] / row['new_split']
    # Short stable name to avoid Windows path limits and name collisions.
    name = hashlib.sha256(row['path'].encode('utf-8')).hexdigest()[:32]
    return (base / 'images' / (name + Path(row['filename']).suffix.lower()),
            base / 'labels' / (name + '.txt'))


def copy_atomic(source, dest):
    safe(dest.parent).mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + '.partial')
    try:
        shutil.copy2(safe(source), safe(temp))
        os.replace(safe(temp), safe(dest))
    finally:
        safe(temp).unlink(missing_ok=True)


def set_decision(row, decision, decisions, backup):
    key = row['path']
    previous = decisions.get(key)
    updated = dict(decisions)
    if decision is None:
        updated.pop(key, None)
    else:
        image, label = destinations(row, decision, backup)
        source = ROOT / key
        source_label = original_label(row)
        if not safe(source).is_file() or not safe(source_label).is_file():
            raise FileNotFoundError('Original image or normalized label missing')
        copy_atomic(source, image)
        copy_atomic(source_label, label)
        entry = {k: row[k] for k in FIELDS if k in row}
        entry.update(decision=decision, image_copy=str(image), label_copy=str(label))
        updated[key] = entry
    # Save decision before removing old review copies. Originals are untouched.
    save_log(updated)
    decisions.clear()
    decisions.update(updated)
    warnings = []
    if previous:
        current = updated.get(key, {})
        for field in ('image_copy', 'label_copy'):
            old = Path(previous[field])
            if str(old) != current.get(field):
                try:
                    safe(old).unlink(missing_ok=True)
                except OSError as exc:
                    warnings.append(str(exc))
    return warnings


class Reviewer:
    def __init__(self, window, records, decisions, backup):
        self.window, self.records = window, records
        self.decisions, self.backup = decisions, backup
        self.scope = tk.StringVar(value='Flagged (default)')
        self.overlay = tk.BooleanVar(value=False)
        self.idx = 0
        self.visible = []
        self.history = []
        self.photo = None
        window.title('WashLens - Image Quality Review')
        window.geometry('1100x850')
        window.minsize(800, 620)
        top = ttk.Frame(window, padding=8)
        top.pack(fill='x')
        ttk.Label(top, text='Review scope:').pack(side='left')
        combo = ttk.Combobox(top, textvariable=self.scope, state='readonly', width=23,
                            values=['Flagged (default)', 'Passed basic check', 'All images'])
        combo.pack(side='left', padx=8)
        combo.bind('<<ComboboxSelected>>', lambda e: self.refresh())
        ttk.Checkbutton(top, text='Show bounding boxes', variable=self.overlay,
                        command=self.render).pack(side='left', padx=8)
        self.progress = ttk.Label(window, padding=6)
        self.progress.pack(fill='x')
        self.info = ttk.Label(window, padding=6, wraplength=1000)
        self.info.pack(fill='x')
        self.canvas = tk.Canvas(window, bg='#222222', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=10, pady=5)
        self.canvas.bind('<Configure>', lambda e: self.render())
        actions = ttk.Frame(window, padding=10)
        actions.pack(fill='x')
        for title, action in [('Previous', lambda: self.move(-1)),
                              ('KEEP (K)', lambda: self.mark('keep')),
                              ('REMOVE (R)', lambda: self.mark('remove')),
                              ('Skip / Next', lambda: self.move(1)),
                              ('Next pending', self.next_pending),
                              ('Undo last', self.undo)]:
            ttk.Button(actions, text=title, command=action).pack(side='left', expand=True, padx=3)
        ttk.Label(window, text=f'Removed backup: {backup}', padding=6,
                  wraplength=1000).pack(fill='x')
        window.bind('<KeyPress-k>', lambda e: self.mark('keep'))
        window.bind('<KeyPress-r>', lambda e: self.mark('remove'))
        window.bind('<Left>', lambda e: self.move(-1))
        window.bind('<Right>', lambda e: self.move(1))
        window.bind('<Control-z>', lambda e: self.undo())
        self.refresh()

    def refresh(self):
        scope = self.scope.get()
        self.visible = [r for r in self.records if scope == 'All images' or
                        (r['status'] == 'passed_basic_check') == (scope == 'Passed basic check')]
        self.idx = next((i for i, r in enumerate(self.visible)
                         if r['path'] not in self.decisions), 0)
        self.render()

    def render(self):
        self.canvas.delete('all')
        if not self.visible:
            self.progress.config(text='No images in this scope')
            self.info.config(text='')
            return
        row = self.visible[self.idx]
        counts = {d: sum(self.decisions.get(r['path'], {}).get('decision') == d
                         for r in self.visible) for d in ('keep', 'remove')}
        pending = len(self.visible) - sum(counts.values())
        self.progress.config(text=f"Image {self.idx + 1}/{len(self.visible)} | Keep: {counts['keep']} | Remove: {counts['remove']} | Pending: {pending}")
        state = self.decisions.get(row['path'], {}).get('decision', 'pending')
        self.info.config(text=f"{row['dataset']} | {row['new_split']} | {row['status']} | Brightness: {row['brightness'][:6]} | Decision: {state.upper()}\n{row['filename']}")
        try:
            with Image.open(safe(ROOT / row['path'])) as original:
                img = original.convert('RGB')
            if self.overlay.get():
                draw = ImageDraw.Draw(img)
                w, h = img.size
                for line in safe(original_label(row)).read_text(encoding='utf-8').splitlines():
                    if not line.strip():
                        continue
                    _, x, y, bw, bh = map(float, line.split())
                    draw.rectangle(((x-bw/2)*w, (y-bh/2)*h,
                                    (x+bw/2)*w, (y+bh/2)*h), outline='lime', width=2)
            cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
            scale = min(cw / img.width, ch / img.height)
            img = img.resize((max(1, int(img.width*scale)), max(1, int(img.height*scale))), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.create_image(cw//2, ch//2, image=self.photo)
        except (OSError, ValueError) as exc:
            self.canvas.create_text(20, 20, anchor='nw', fill='white', text=f'Cannot display image: {exc}', width=700)

    def move(self, step):
        if self.visible:
            self.idx = max(0, min(len(self.visible)-1, self.idx+step))
            self.render()

    def next_pending(self):
        n = len(self.visible)
        for offset in range(1, n+1):
            i = (self.idx+offset) % n
            if self.visible[i]['path'] not in self.decisions:
                self.idx = i
                self.render()
                return
        self.render()
        messagebox.showinfo('Review', 'All images in this scope have a decision.')

    def mark(self, decision):
        if not self.visible:
            return
        row = self.visible[self.idx]
        old = self.decisions.get(row['path'], {}).get('decision')
        try:
            warnings = set_decision(row, decision, self.decisions, self.backup)
        except (OSError, ValueError) as exc:
            messagebox.showerror('Could not save', str(exc))
            return
        if old != decision:
            self.history.append((row, old))
        if warnings:
            messagebox.showwarning('Decision saved', 'Old copy cleanup failed:\n'+'\n'.join(warnings))
        self.next_pending()

    def undo(self):
        if not self.history:
            messagebox.showinfo('Undo', 'No decision to undo in this session. Use Previous to change a saved decision.')
            return
        row, old = self.history[-1]
        try:
            warnings = set_decision(row, old, self.decisions, self.backup)
        except (OSError, ValueError) as exc:
            messagebox.showerror('Could not undo', str(exc))
            return
        self.history.pop()
        if warnings:
            messagebox.showwarning('Undo saved', '\n'.join(warnings))
        if row not in self.visible:
            self.scope.set('All images')
            self.refresh()
        self.idx = self.visible.index(row)
        self.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup-dir', type=Path, default=ROOT.parent / 'WashLens_removed_backup')
    args = parser.parse_args()
    backup = args.backup_dir.resolve()
    if backup == ROOT or ROOT in backup.parents or backup in ROOT.parents:
        parser.error('Backup folder must be outside the project, not a parent of it.')
    records = load_records()
    decisions = index_rows(read_csv(LOG)) if safe(LOG).exists() else {}
    window = tk.Tk()
    Reviewer(window, records, decisions, backup)
    window.mainloop()


if __name__ == '__main__':
    main()
