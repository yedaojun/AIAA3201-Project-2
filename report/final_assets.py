"""Rebuild the final paper's held-out table and qualitative examples."""

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from experiment_utils.common import ROOT, outcome, write_json
from experiments.part3_review_2026_12_08.stage4_accuracy import dense_maps, positive_indices
from experiments.part3_review_2026_12_08.stage4_data import final_arm, original_setting
from experiment_utils.common import load_manifest
from part3.records import read_json, read_rows, write_rows

REPORT = ROOT / "report"
STAGES = ROOT / "results/part3_review_2026_12_08"
ASSETS = ROOT / "demo/final_representative_outputs"
CASES = (
    ("Recovered defect", "candle", "test/bad/002.JPG", "FN", "TP"),
    ("Cleared false alarm", "capsules", "test/good/427.JPG", "FP", "TN"),
    ("Small defect missed", "capsules", "test/bad/034.JPG", "FN", "FN"),
    ("Persistent false alarm", "chewinggum", "test/good/342.JPG", "FP", "FP"),
    ("New miss after fusion", "capsules", "test/bad/012.JPG", "TP", "FN"),
)


def overlay(rgb, data):
    level = np.clip(data / 1.25, 0, 1)
    alpha = (.72 * level)[..., None]
    return np.rint(255 * ((1 - alpha) * rgb / 255 + alpha * plt.cm.inferno(level)[..., :3])).astype(np.uint8)


def record(score, cutoff, truth):
    bad = score > cutoff
    return dict(score=score, threshold=cutoff, decision="NG" if bad else "OK", outcome=outcome(truth, bad))


def cases():
    manifest = load_manifest()["categories"]
    settings = {name: original_setting(name, 0, manifest[name]) for name in {key[1] for key in CASES}}
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(5, 4, figsize=(8.3, 6.85), gridspec_kw={"wspace": 0.12, "hspace": 0.36})
    evidence = []
    for ri, (title, category, file, old_outcome, new_outcome) in enumerate(CASES):
        setting = settings[category]
        case = next(r for r in setting.cases if r.key == file)
        with Image.open(case.image) as img:
            rgb = np.asarray(img.convert("RGB"))
        h, w = rgb.shape[:2]
        old, new = (x.reshape(h, w) for x in dense_maps(case, setting, rgb.shape))
        indices = positive_indices(case, None, rgb.shape)
        mask = np.zeros(h * w, dtype=np.uint8)
        mask[indices] = 255
        mask = mask.reshape(h, w)
        if len(indices):
            y, x = (int(np.median(v)) for v in np.unravel_index(indices, (h, w)))
        else:
            y, x = np.unravel_index(np.argmax(old if new_outcome == "TN" else new), (h, w))
        side = min(320, h, w)
        x = int(np.clip(x - side // 2, 0, w - side))
        y = int(np.clip(y - side // 2, 0, h - side))
        roi = np.s_[y:y + side, x:x + side]
        low = record(case.low_score, setting.thresholds[0], case.label)
        final = record(case.final_score, setting.thresholds[4], case.label)
        if (low["outcome"], final["outcome"]) != (old_outcome, new_outcome):
            raise ValueError(f"Representative decision differs: {category}/{file}")
        label = chr(97 + ri)
        meta = dict(case=label, description=title, category=category, file=file, ground_truth=case.label,
                    official=low, final=final, roi_xywh=[x, y, side, side], shots=4, seed=0)
        evidence.append(meta)
        directory = ASSETS / f"{label}_{category}_{case.image.stem}"
        write_json(directory / "metadata.json", meta)
        low_crop, final_crop = overlay(rgb[roi], old[roi]), overlay(rgb[roi], new[roi])
        for name, content in (("input.png", rgb), ("gt_mask.png", mask), ("official_overlay.png", low_crop),
                              ("final_overlay.png", final_crop)):
            Image.fromarray(content).save(directory / name)
        for ci, (axis, value) in enumerate(zip(axes[ri], (rgb, mask[roi], low_crop, final_crop))):
            axis.imshow(value, cmap="gray" if ci == 1 else None, vmin=0 if ci == 1 else None,
                        vmax=255 if ci == 1 else None)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#94A3B8")
                spine.set_linewidth(.55)
            if ri == 0:
                axis.set_title(("Input & ROI", "Ground truth", "Official DINO 448", "Final (Ours)")[ci],
                               fontsize=9.5, fontweight="bold", pad=6, color="#0F172A")
        axes[ri, 0].add_patch(Rectangle((x, y), side, side, fill=False, ec="#FF3B5C", lw=1.6))
        axes[ri, 0].set_xlabel(f"({label}) {title}\n{category}/{case.image.name}",
                               fontsize=7.8, fontweight="bold", color="#1E293B", labelpad=3)
        if not case.label:
            axes[ri, 1].add_patch(Rectangle((0, 0), side, side, facecolor="#0F172A",
                                            edgecolor="#334155", hatch="///", lw=0.0, alpha=0.55))
            axes[ri, 1].text(.5, .5, "Normal\n(all-zero mask)", ha="center", va="center",
                             color="#E2E8F0", transform=axes[ri, 1].transAxes, fontsize=7.6, fontweight="bold")
        for j, trial in ((2, low), (3, final)):
            ok_color = "#0F766E" if trial["outcome"] in ("TP", "TN") else "#C81E1E"
            axes[ri, j].set_xlabel(
                f"{trial['decision']} ({trial['outcome']})  |  {trial['score']:.4f} / {trial['threshold']:.4f}",
                fontsize=7.6, fontweight="bold", color=ok_color, labelpad=3)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.955, bottom=0.112)
    cax = fig.add_axes([0.30, 0.030, 0.44, 0.015])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.25), cmap=plt.cm.inferno)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    cb.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    cb.outline.set_edgecolor("#64748B")
    cb.outline.set_linewidth(0.5)
    fig.text(0.285, 0.037, "Overlay scale (map / τ):", ha="right", va="center",
             fontsize=8.0, fontweight="bold", color="#1E293B")
    fig.savefig(REPORT / "figures/submission_cases.pdf", dpi=240)
    plt.close(fig)
    write_json(REPORT / "evidence/final_qualitative_cases.json", {"cases": evidence})


def shot_curves():
    shots = np.array([1, 2, 4, 8])
    img_data = {
        "RGB template (Part 1)":     ([52.67, 55.84, 57.80, 61.00], [0.97, 4.65, 4.31, 0.36], "#B97A3D", "s", "--"),
        "Official DINO (Part 2)":    ([94.61, 95.33, 96.15, 96.62], [1.03, 0.57, 0.49, 0.70], "#4B6B8A", "o", "-"),
        "Two-layer A (Part 3)":      ([94.74, 95.47, 96.45, 96.85], [0.99, 0.54, 0.38, 0.74], "#7C3AED", "^", "-."),
        "Final multi-context (Ours)": ([96.13, 96.48, 97.06, 97.42], [0.61, 0.27, 0.35, 0.63], "#0F766E", "D", "-"),
    }
    pix_data = {
        "RGB template (Part 1)":     ([76.71, 77.22, 77.12, 77.46], [0.84, 0.60, 0.38, 0.39], "#B97A3D", "s", "--"),
        "Official DINO (Part 2)":    ([97.76, 97.92, 98.09, 98.21], [0.07, 0.08, 0.03, 0.02], "#4B6B8A", "o", "-"),
        "Two-layer A (Part 3)":      ([97.71, 97.92, 98.12, 98.25], [0.06, 0.04, 0.05, 0.05], "#7C3AED", "^", "-."),
        "Final multi-context (Ours)": ([98.61, 98.70, 98.80, 98.88], [0.06, 0.07, 0.05, 0.03], "#0F766E", "D", "-"),
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.05))
    configs = [
        (axes[0], img_data, "Image AUROC (%)", (48, 102), [0.34, 0.24, 0.61, 0.54], (93.8, 98.2), [94, 95, 96, 97, 98]),
        (axes[1], pix_data, "Pixel AUROC (%)", (74, 101.5), [0.34, 0.24, 0.61, 0.54], (97.45, 99.18), [97.6, 98.0, 98.4, 98.8]),
    ]
    handles, labels = [], []
    for idx, (ax, series, ylabel, ylim, inset_box, zlim, zticks) in enumerate(configs):
        for name, (mean, sd, color, marker, ls) in series.items():
            lw = 2.0 if "Final" in name else 1.35
            ms = 5.2 if "Final" in name else 4.3
            h = ax.errorbar(shots, mean, yerr=sd, color=color, marker=marker, linestyle=ls,
                            linewidth=lw, markersize=ms, capsize=2.8, elinewidth=0.95, label=name)
            if idx == 0:
                handles.append(h)
                labels.append(name)
        ax.set_xticks(shots)
        ax.set_xlim(0.5, 8.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Normal references ($K$-shot)", fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.tick_params(labelsize=8.0)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1", alpha=0.85)

        ins = ax.inset_axes(inset_box)
        for name, (mean, sd, color, marker, ls) in series.items():
            if "RGB" in name:
                continue
            lw = 1.9 if "Final" in name else 1.25
            ms = 4.6 if "Final" in name else 3.8
            ins.errorbar(shots, mean, yerr=sd, color=color, marker=marker, linestyle=ls,
                         linewidth=lw, markersize=ms, capsize=2.0, elinewidth=0.8)
        ins.set_xticks(shots)
        ins.set_xlim(0.6, 8.4)
        ins.set_ylim(*zlim)
        ins.set_yticks(zticks)
        ins.tick_params(labelsize=7.0, pad=1.5)
        ins.grid(True, linestyle=":", linewidth=0.45, color="#CBD5E1")
        ins.set_facecolor("#F8FAFC")
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_color("#64748B")
            sp.set_linewidth(0.7)
        ins.set_title("Zoom: DINOv2 variants", fontsize=7.4, fontweight="bold", color="#334155", pad=3)

    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=7.9, bbox_to_anchor=(0.5, 1.01), handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.87, wspace=0.24)
    fig.savefig(REPORT / "figures/final_shot_curves.pdf", dpi=240)
    plt.close(fig)


def tables():
    staged = STAGES / "stage3/frozen_4shot"
    source = [{**row, "arm": final_arm(row["arm"])} for row in read_rows(staged / "by_category.csv")]
    heldout = read_json(staged / "summary.json")
    summary = {final_arm(name): result for name, result in heldout["arms"].items()}
    pairs = [(name, *[next(r for r in source if r["category"] == name and r["arm"] == arm)
                       for arm in ("official_448", "full_final")])
             for name in dict.fromkeys(r["category"] for r in source)]
    pairs.append(("Macro / pooled", summary["official_448"], summary["full_final"]))

    def cell(a, b, key, pct=False):
        values = [100 * float(x[key]) for x in (a, b)] if pct else [int(x[key]) for x in (a, b)]
        return rf"\({values[0]:.2f}\to {values[1]:.2f}\)" if pct else rf"\({values[0]}\to {values[1]}\)"

    lines = []
    for label, a, b in pairs:
        if label == "Macro / pooled":
            lines.extend((r"\midrule", r"\rowcolor{rowtint}"))
        values = [cell(a, b, k, True) for k in ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_at_30")]
        fpfn = rf"\({a['FP']}/{a['FN']}\to {b['FP']}/{b['FN']}\)"
        lines.append(" & ".join([label, *values, fpfn, cell(a, b, "errors"), cell(a, b, "pooled_f1", True)]) + r" \\")
    lines.append(r"\bottomrule")
    (REPORT / "tables/final_heldout_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bench = read_json(REPORT / "evidence/final_benchmark/summary.json")
    methods = {"rgb_template": "RGB template (CPU)", "official_448": "Official DINO 448",
               "two_layer_a": "Two-layer A", "full_final": "Full Final"}
    rows = []
    for key, label in methods.items():
        t = bench["modes"][key]
        rows.append(f"{label} & {t['mean_ms']:.1f} & {t['fps']:.2f} & {t['peak_mib']:.1f}" + r" \\")
    rows.append(r"\bottomrule")
    (REPORT / "tables/final_efficiency_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    final = bench["modes"]["full_final"]
    definitions = dict(BenchmarkN=bench["query_count"], FinalMS=f"{final['mean_ms']:.1f}",
                       FinalMiB=f"{final['peak_mib']:.1f}",
                       TimeRatio=f"{final['mean_ms']/bench['modes']['official_448']['mean_ms']:.2f}")
    (REPORT / "tables/final_numbers.tex").write_text("".join(
        rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in definitions.items()),
        encoding="utf-8")
    trace = REPORT / "evidence"
    write_rows(trace / "stage3_heldout_by_category.csv", source)
    write_json(trace / "stage3_heldout_summary.json", {**heldout, "arms": summary})
    shutil.copy2(STAGES / "stage4/cascade_4shot/summary.csv", trace / "stage4_cascade_operating_points.csv")


if __name__ == "__main__":
    cases()
    shot_curves()
    tables()
