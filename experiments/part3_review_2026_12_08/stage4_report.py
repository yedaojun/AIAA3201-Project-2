"""Validate the Stage 4 sweeps and report the measured operating points."""

from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_utils.common import ROOT, outcome, sha256, write_json
from part3.records import read_json, read_rows, write_rows
from .stage4_data import BANDS, COHORTS, MODES, RUN, SEEDS, switch_bucket, uses_final


COUNTS = ("TP", "TN", "FP", "FN")
LABELS = dict(zip(MODES, ("官方 448", *(f"[{a:.2f}, {b:.2f}]" for a, b in BANDS), "完整 Final"), strict=True))
ARM_METRICS = ("image_auroc", "pixel_ap")


def audit_accuracy():
    protocol = read_json(RUN / "accuracy_protocol.json")
    if protocol["timing_protocol_sha256"] != sha256(RUN / "protocol.json"):
        raise ValueError("The accuracy sweep refers to different trigger or timing settings")
    rows = read_rows(RUN / "comparison.csv")
    indexed = {(r["cohort"], r["category"], int(r["seed"]), r["policy"]): r for r in rows}
    expected = {(g, c, s, mode) for g, cats in COHORTS.items() for c in cats for s in SEEDS for mode in MODES}
    if len(rows) != 252 or set(indexed) != expected:
        raise ValueError("Accuracy policy coverage is incomplete")
    count = 0
    routing = defaultdict(Counter)
    for group, categories in COHORTS.items():
        for category in categories:
            for seed in SEEDS:
                folder = RUN / "accuracy" / group / category / f"seed_{seed}"
                if not (folder / "endpoint_audit.json").is_file():
                    raise ValueError(f"Missing frozen-endpoint audit: {folder}")
                per_policy = defaultdict(list)
                for row in read_rows(folder / "predictions.csv"):
                    mode, label = MODES.index(row["policy"]), int(row["label"])
                    trigger = uses_final(mode, switch_bucket(float(row["stage1_ratio"])))
                    score = float(row["final_ratio"] if trigger else row["stage1_ratio"])
                    bad = score > 1.
                    if (score != float(row["score"]) or trigger != (row["triggered"] == "True")
                            or row["outcome"] != outcome(label, bad)
                            or row["decision"] != ("NG" if bad else "OK")):
                        raise ValueError(f"Inconsistent cascade route or output: {folder}/{row['file']}")
                    per_policy[row["policy"]].append(row)
                    observed = routing[(group, row["policy"])]
                    if trigger:
                        observed["defect_triggered" if label else "normal_triggered"] += 1
                    elif label and float(row["stage1_ratio"]) > 1:
                        observed["defect_ng_using_fast_map"] += 1
                    count += 1
                query_set = {r["file"] for r in per_policy[MODES[0]]}
                for mode in MODES:
                    sample = per_policy[mode]
                    stat = indexed[(group, category, seed, mode)]
                    confusion = Counter(r["outcome"] for r in sample)
                    if (len(sample) != len(query_set) or {r["file"] for r in sample} != query_set
                            or len(sample) != int(stat["test_images"]) or
                            sum(r["triggered"] == "True" for r in sample) != int(stat["triggered"]) or
                            any(confusion[k] != int(stat[k]) for k in COUNTS)):
                        raise ValueError(f"Details and counts differ: {folder}/{mode}")
    if count != 45_402:
        raise ValueError("Unexpected number of policy decisions")
    return rows, count, routing


def audit_timing(protocol):
    rows = read_rows(RUN / "timing_queries.csv")
    expected = {(group, c, name, mode) for group, cats in COHORTS.items() for c in cats
                for name in protocol["timing_cases"][f"{group}/{c}"] for mode in MODES}
    observed = {(r["cohort"], r["category"], r["file"], r["policy"]) for r in rows}
    if len(rows) != 840 or observed != expected:
        raise ValueError("Live timing coverage differs from the protocol")
    for row in rows:
        triggered = uses_final(MODES.index(row["policy"]), switch_bucket(float(row["low_ratio"])))
        if (triggered != (row["triggered"] == "True") or int(row["seed"]) != 0
                or not np.isfinite(float(row["latency_ms"])) or float(row["latency_ms"]) <= 0):
            raise ValueError(f"Invalid live timing row: {row['file']}")
    return rows


def summarize(accuracy, timing, routing):
    rows = []
    for cohort in COHORTS:
        for policy in MODES:
            a = [r for r in accuracy if r["cohort"] == cohort and r["policy"] == policy]
            t = [r for r in timing if r["cohort"] == cohort and r["policy"] == policy]
            counts = {key: sum(int(r[key]) for r in a) for key in COUNTS}
            decisions = sum(int(r["test_images"]) for r in a)
            tp, tn, fp, fn = (counts[k] for k in COUNTS)
            times = np.asarray([float(r["latency_ms"]) for r in t])
            routes = routing[(cohort, policy)]
            rows.append(dict(cohort=cohort, policy=policy, decisions=decisions, **counts,
                             errors=fp + fn, recall=tp / (tp + fn), fpr=fp / (fp + tn),
                             pooled_f1=2 * tp / (2 * tp + fp + fn),
                             trigger_rate=sum(int(r["triggered"]) for r in a) / decisions,
                             defect_trigger_rate=routes["defect_triggered"] / (tp + fn),
                             normal_trigger_rate=routes["normal_triggered"] / (tn + fp),
                             defect_ng_using_fast_map=routes["defect_ng_using_fast_map"],
                             image_auroc=float(np.mean([float(r["image_auroc"]) for r in a])),
                             pixel_ap=float(np.mean([float(r["pixel_ap"]) for r in a])),
                             timed_images=len(times), timing_trigger_rate=sum(r["triggered"] == "True" for r in t) / len(t),
                             timing_trigger_disagreements=sum(r["triggered"] != r["cached_triggered"] for r in t),
                             mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                             p95_ms=float(np.percentile(times, 95)), peak_mib=max(float(r["peak_mib"]) for r in t)))
    groups = {cohort: [r for r in rows if r["cohort"] == cohort] for cohort in COHORTS}
    for group in groups.values():
        light, full = group[0], group[-1]
        for row in group:
            row["saving_vs_full"] = 1 - row["mean_ms"] / full["mean_ms"]
            for key in ARM_METRICS:
                improvement = full[key] - light[key]
                row[f"{key}_gain_retained"] = (row[key] - light[key]) / improvement
            row["recall_loss_vs_full"] = full["recall"] - row["recall"]
    return rows, groups


def recommend(groups, selection):
    original = groups[selection["selection_cohort"]]
    feasible = [r for r in original[1:-1]
                if r["saving_vs_full"] >= selection["min_latency_reduction"]
                and r["image_auroc_gain_retained"] >= selection["min_image_gain_retention"]
                and r["pixel_ap_gain_retained"] >= selection["min_pixel_ap_gain_retention"]
                and r["recall_loss_vs_full"] <= selection["max_recall_loss"]]
    return min(feasible, key=lambda row: row["mean_ms"])["policy"] if feasible else MODES[-1], bool(feasible)


def nondominated(group, metric):
    sign = -1 if metric == "errors" else 1
    return [r for r in group if not any(
        other["mean_ms"] <= r["mean_ms"] and sign * other[metric] >= sign * r[metric]
        and (other["mean_ms"] < r["mean_ms"] or sign * other[metric] > sign * r[metric])
        for other in group)]


def plot(groups, recommendation):
    columns = (("image_auroc", "Image AUROC (%)"), ("pixel_ap", "Pixel AP (%)"),
               ("recall", "Defect recall (%)"), ("errors", "Total errors"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.4), constrained_layout=True)
    color = "#225D82"
    labels = ("448", "±10%", "±15%", "±25%", "±40%", "±50%", "Final")
    for row, (cohort, group) in enumerate(groups.items()):
        name = "Original six classes" if cohort == "original" else "Held-out six classes"
        for ax, (key, label) in zip(axes[row], columns, strict=True):
            multiplier = 1 if key == "errors" else 100
            ax.plot([p["mean_ms"] for p in group], [multiplier * p[key] for p in group],
                    "o-", color="#C1CCD3", lw=1.2, ms=4.2, zorder=1)
            frontier = sorted(nondominated(group, key), key=lambda p: p["mean_ms"])
            ax.plot([p["mean_ms"] for p in frontier], [multiplier * p[key] for p in frontier],
                    "o-", color=color, lw=1.4, ms=4.5, zorder=2)
            picked = next(p for p in group if p["policy"] == recommendation)
            ax.scatter([picked["mean_ms"]], [multiplier * picked[key]], marker="D", s=31,
                       color="#CB623D", zorder=3)
            if key == "pixel_ap":
                for i, (p, text) in enumerate(zip(group, labels, strict=True)):
                    align = "right" if p["mean_ms"] == max(s["mean_ms"] for s in group) else "left"
                    ax.annotate(text, (p["mean_ms"], multiplier * p[key]), textcoords="offset points",
                                xytext=((-3 if align == "right" else 3), 9 if i == 3 else 5 if i % 2 else -11),
                                ha=align, fontsize=7)
            ax.grid(axis="both", alpha=.22, color="#A8B1B7")
            ax.margins(x=.10, y=.16)
            ax.set_title(label)
            ax.set_xlabel("Mean live latency (ms/image)")
        axes[row][0].set_ylabel(name)
    fig.suptitle("Stage 4  ·  Live latency vs. defect detection and localization", fontsize=15,
                 fontweight="bold")
    fig.savefig(RUN / "pareto.png", dpi=190)
    plt.close(fig)


def markdown(groups, chosen, feasible, count):
    absolute = RUN.relative_to(ROOT).as_posix()
    lines = [
        "# Stage 4 两阶段缺陷检测级联",
        "",
        "每张图先用官方 DINO 448 得到分数，并除以其正常校准阈值。比值落在预设区间内时，"
        "沿用刚提取的 448 特征，执行 672、局部检索和两个 AnyUp 分支。"
        "触发后采用Final 的分数与热力图。其余图片采用官方 448 的输出。"
        "图像分数以各阶段自己的正常阈值归一化，统一按大于 1 判为缺陷。",
        "",
        f"准确率覆盖原六类和未见六类各三个参考组，共 {count:,} 条工作点判定。"
        "Image AUROC 和 Pixel AP 按类别与参考组宏平均。Recall、FP、FN 和错误按判定合并。"
        "Pixel AP 在原尺寸上计算，包含正常图的背景像素。",
        "",
        "延迟来自 RTX 4060 Laptop GPU 上真实执行的七种策略。每类固定 5 张正常图和 5 张缺陷图，"
        "采用 seed 0、热身后单图运行。计时从解码到原尺寸热力图与判定，建库和保存结果在计时范围外。"
        "表内触发率来自全量三组准确率集，测时子集的触发率另存 CSV。",
    ]
    for cohort, group in groups.items():
        title = "原六类" if cohort == "original" else "未见六类"
        lines += [
            "", f"## {title}", "",
            "| 工作点 | 触发率 | 平均 ms | 延迟 P95 ms | Image AUROC | Pixel AP | Recall | FP | FN | 错误 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in group:
            label = LABELS[r["policy"]]
            if r["policy"] == chosen:
                label = f"**{label}**"
            lines.append(f"| {label} | {100*r['trigger_rate']:.2f}% | {r['mean_ms']:.1f} | "
                         f"{r['p95_ms']:.1f} | {100*r['image_auroc']:.2f}% | {100*r['pixel_ap']:.2f}% | "
                         f"{100*r['recall']:.2f}% | {r['FP']} | {r['FN']} | {r['errors']} |")
    lines += [
        "", "## 工作点选择", "",
        "在原六类中，预先要求候选区间比完整 Final 少用至少 20% 的时间，"
        "同时保留相对官方 448 至少 75% 的图像 AUROC 增益和至少 75% 的 Pixel AP 增益，"
        "Recall 降幅不超过 2 个百分点。从达标候选里选择最快一档，然后在未见六类沿用同一档。",
        "增益保留率以官方 448 为起点，完整 Final 相对该起点的增益记为 100%。",
        "",
    ]
    if feasible:
        lines.append(f"原六类满足要求的最快档为 **{LABELS[chosen]}**。")
    else:
        lines.append("五档中间策略均未同时满足要求。按预定规则，**完整 Final** 是质量优先的工作点。")
        viable_time = [r for r in groups["original"][1:-1] if r["saving_vs_full"] >= .20]
        if viable_time:
            best_ap = max(viable_time, key=lambda r: r["pixel_ap"])
            recall_change = -100 * best_ap["recall_loss_vs_full"]
            recall_text = (f"Recall 变化 {recall_change:+.2f} 个百分点"
                           if abs(recall_change) >= .005 else "Recall 持平")
            lines.append(f"原六类中，达到省时 20% 目标的档位里，"
                         f"**{LABELS[best_ap['policy']]}** 的 Pixel AP 最高。"
                         f"这一档省时 {100*best_ap['saving_vs_full']:.1f}%，"
                         f"保留 {100*best_ap['image_auroc_gain_retained']:.1f}% 的图像 AUROC 增益和 "
                         f"{100*best_ap['pixel_ap_gain_retained']:.1f}% 的 Pixel AP 增益，"
                         f"相较完整 Final，{recall_text}。")
    lines.append("")
    for cohort, group in groups.items():
        title = "原六类" if cohort == "original" else "未见六类"
        selected = next(r for r in group if r["policy"] == chosen)
        saving = (f"，比完整 Final 省时 {100*selected['saving_vs_full']:.1f}%"
                  if selected["policy"] != MODES[-1] else "")
        lines.append(f"- {title}沿用 **{LABELS[chosen]}** 时，平均耗时 {selected['mean_ms']:.1f} ms，"
                     f"Pixel AP {100*selected['pixel_ap']:.2f}%，Recall {100*selected['recall']:.2f}%{saving}。")
    disagreements = sum(r["timing_trigger_disagreements"] for group in groups.values() for r in group)
    image_only = [r for r in groups["original"][1:-1] if r["saving_vs_full"] >= .20
                  and r["image_auroc_gain_retained"] >= .75 and r["recall_loss_vs_full"] <= .02]
    if image_only:
        fast = min(image_only, key=lambda r: r["mean_ms"])
        lines += ["", "## 整图筛查与像素定位的取舍", "",
                  f"按原六类的时延、图像 AUROC 和 Recall 条件，最快的中间档为 **{LABELS[fast['policy']]}**。"
                  "这项诊断只比较整图筛查的取舍。", ""]
        for cohort, group in groups.items():
            title = "原六类" if cohort == "original" else "未见六类"
            fixed = next(r for r in group if r["policy"] == fast["policy"])
            lines.append(f"- {title}平均耗时 **{fixed['mean_ms']:.1f} ms**，"
                         f"相比完整 Final 省时 **{100*fixed['saving_vs_full']:.1f}%**，"
                         f"图像 AUROC **{100*fixed['image_auroc']:.2f}%**，"
                         f"Pixel AP **{100*fixed['pixel_ap']:.2f}%**，"
                         f"Recall **{100*fixed['recall']:.2f}%**。"
                         f"共 **{fixed['defect_ng_using_fast_map']:,}** 张次缺陷图被 448 正确判成 NG 后直接保留了快路热力图。")
        lines += ["", "整图判定已经明确的样本仍可能需要更精细的热力图。按图像阈值分流，"
                  "会让部分正确检出的缺陷只使用较粗的 448 定位。"]
    lines += ["", f"实测时，840 条策略的触发结果与缓存分数复算相比，有 {disagreements} 条差异。"
              "所有实测分数及判定均和所选端点配对核对，每类另抽一张图逐像素核对热力图。",
              "", "蓝线标出每个指标各自的延迟–效果帕累托前沿，橙色菱形标出按原六类选定的工作点。",
              "", f"[帕累托图](../../{absolute}/pareto.png) · [工作点 CSV](../../{absolute}/summary.csv) · "
              f"[逐类逐组指标](../../{absolute}/comparison.csv) · [逐图实测耗时](../../{absolute}/timing_queries.csv) · "
              f"[预定方案](../../{absolute}/protocol.json)"]
    target = ROOT / "local/notes/Part3_Stage4_级联速度与精度对照_2026-12-08.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main():
    protocol = read_json(RUN / "protocol.json")
    raw, count, routing = audit_accuracy()
    timing = audit_timing(protocol)
    rows, groups = summarize(raw, timing, routing)
    choice, feasible = recommend(groups, protocol["selection"])
    write_rows(RUN / "summary.csv", rows)
    write_json(RUN / "summary.json", {"verified_decisions": count, "verified_live_timings": len(timing),
                                      "selected_policy": choice, "intermediate_policy_feasible": feasible,
                                      "cohorts": groups})
    plot(groups, choice)
    report = markdown(groups, choice, feasible, count)
    print(f"Verified {count:,} decisions and {len(timing)} live timings. Report saved at {report}.")


if __name__ == "__main__":
    main()
