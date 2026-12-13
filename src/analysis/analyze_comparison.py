"""Post-hoc analysis of the A/B/C/D validation results (no training, no weights needed).

Run from the repository root:  python src/analysis/analyze_comparison.py
Reads   reports/week9/comparison/{comparison_validation.csv, class_counts.csv, added_objects_per_class.csv, A..D/per_class_ap_validation.csv}
Writes  per_class_comparison.csv, subset_summary.csv, family_summary.csv and figures/*.png next to them.
All values are validation-set, single seed; the subsets were chosen after seeing the results.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "reports" / "week9" / "comparison"
FIG = ROOT / "figures"
METHODS = list("ABCD")
NAMES = {"A": "A  matched baseline", "B": "B  conventional", "C": "C  diffusion texture", "D": "D  procedural texture"}
COLORS = {"A": "#257de0", "B": "#00b894", "C": "#6a4ce2", "D": "#f47230"}
UP, DOWN, INK, MUTED = "#257de0", "#dc3c3d", "#191919", "#666666"


def family(name: str) -> str:
    if name in {"hand_wash", "DN_wash", "DN_wring", "wring"} or name.startswith("machine_wash") or (name.endswith("C") and name[:-1].isdigit()):
        return "Washing"
    if "bleach" in name:
        return "Bleaching"
    if "iron" in name or "steam" == name or name == "DN_steam":
        return "Ironing"
    if "dry_clean" in name or "wet_clean" in name:
        return "Professional care"
    return "Drying"


def load() -> pd.DataFrame:
    counts = pd.read_csv(ROOT / "class_counts.csv")
    t = counts.pivot_table(index=["class_id", "class_name"], columns="split", values="objects", fill_value=0).reset_index()
    t = t[["class_id", "class_name", "train", "valid"]].rename(columns={"train": "train_objects", "valid": "val_objects"})
    t = t.merge(pd.read_csv(ROOT / "added_objects_per_class.csv"), on="class_id", how="left")
    for m in METHODS:
        ap = pd.read_csv(ROOT / m / "per_class_ap_validation.csv")[["class_id", "AP50_95"]]
        t = t.merge(ap.rename(columns={"AP50_95": m}), on="class_id", how="left")
    t.insert(2, "family", t.class_name.map(family))
    for other in "ABD":
        t[f"C_minus_{other}"] = t.C - t[other]
    return t


def subsets(t: pd.DataFrame) -> pd.DataFrame:
    v = t.dropna(subset=METHODS)
    groups = {
        "all classes (official mAP50-95)": v,
        "validation objects >= 30": v[v.val_objects >= 30],
        "validation objects >= 100": v[v.val_objects >= 100],
        "validation objects < 30": v[v.val_objects < 30],
        "training objects < 100": v[v.train_objects < 100],
        "training objects 100-499": v[v.train_objects.between(100, 499)],
        "training objects >= 500": v[v.train_objects >= 500],
    }
    rows = [{"subset": k, "classes": len(g), **{m: g[m].mean() * 100 for m in METHODS}} for k, g in groups.items()]
    rows.append({"subset": "weighted by validation objects", "classes": len(v),
                 **{m: (v[m] * v.val_objects).sum() / v.val_objects.sum() * 100 for m in METHODS}})
    return pd.DataFrame(rows)


def overall_figure(summary: pd.DataFrame) -> None:
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95 (primary)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for ax, (col, title) in zip(axes, metrics):
        vals = summary.set_index("method").loc[METHODS, col] * 100
        ax.bar(METHODS, vals, color=[COLORS[m] for m in METHODS], width=0.7)
        for i, val in enumerate(vals):
            ax.text(i, val + 0.5, f"{val:.2f}", ha="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 45)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% (validation, last.pt)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in METHODS], labels=[NAMES[m] for m in METHODS],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "overall_metrics.png", dpi=180)
    plt.close(fig)


def delta_figure(t: pd.DataFrame, other: str, min_val: int = 30) -> None:
    g = t.dropna(subset=METHODS)
    g = g[g.val_objects >= min_val].sort_values(f"C_minus_{other}")
    d = g[f"C_minus_{other}"] * 100
    fig, ax = plt.subplots(figsize=(8, 0.24 * len(g) + 1.4))
    ax.barh([f"{n}  (n={int(k)})" for n, k in zip(g.class_name, g.val_objects)], d, color=[UP if x > 0 else DOWN for x in d])
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel(f"AP50-95 difference C − {other}, percentage points")
    fig.suptitle(f"AP50-95: C (diffusion) minus {other} ({NAMES[other].split('  ')[1]})\n"
                 f"classes with ≥{min_val} validation objects · C higher in {(d > 0).sum()}, lower in {(d < 0).sum()}", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / f"per_class_C_minus_{other}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(ROOT / "comparison_validation.csv")
    t = load()
    for m in METHODS:  # the per-class files must reproduce the reported mAP50-95
        reported = summary.set_index("method").loc[m, "mAP50_95"]
        assert abs(t[m].mean() - reported) < 1e-9, (m, t[m].mean(), reported)
    s = subsets(t)
    fam = t.dropna(subset=METHODS).groupby("family")[METHODS].mean().mul(100)
    fam.insert(0, "classes", t.dropna(subset=METHODS).groupby("family").size())
    t.to_csv(ROOT / "per_class_comparison.csv", index=False, float_format="%.6f")
    s.to_csv(ROOT / "subset_summary.csv", index=False, float_format="%.3f")
    fam.to_csv(ROOT / "family_summary.csv", float_format="%.3f")
    overall_figure(summary)
    for other in "ABD":
        delta_figure(t, other)
    print(s.to_string(index=False, float_format="%.2f"))
    print(fam.to_string(float_format="%.2f"))
    v = t.dropna(subset=METHODS)
    for label, part in (("received added objects", v[v.added_objects > 0]), ("received none", v[v.added_objects == 0])):
        print(f"{label}: {len(part)} classes, mean |C-A| {part.C_minus_A.abs().mean() * 100:.2f} pts, mean C-A {part.C_minus_A.mean() * 100:+.2f} pts")
    for other in "ABD":
        d = v[f"C_minus_{other}"]
        big = v[v.val_objects >= 30].sort_values(f"C_minus_{other}")
        print(f"C-{other}: higher {(d > 0).sum()}, lower {(d < 0).sum()}, equal {(d == 0).sum()} of {len(v)}; median {d.median() * 100:.3f} pts")
        for label, part in (("worst", big.head(5)), ("best", big.tail(5)[::-1])):
            print(f"  {label}: " + ", ".join(f"{r.class_name} {r[f'C_minus_{other}'] * 100:+.1f} (n={int(r.val_objects)})" for _, r in part.iterrows()))


if __name__ == "__main__":
    main()
