"""Audit the complete held-out cohort and write paired Stage 3 summaries."""

from collections import Counter
from pathlib import PurePosixPath

import numpy as np

from experiment_utils.common import ROOT, outcome, sha256, write_json
from part3.records import read_json, read_rows, write_rows
from .evaluation_banks import calibration_thresholds, thresholds_from
from .stage3 import ARMS, RUN, SEEDS, STAGE, UNSEEN


METRICS = ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_at_30")
COUNTS = ("TP", "TN", "FP", "FN")


def audit_predictions():
    protocol = read_json(RUN / "protocol.json")
    if protocol["split_sha256"] != sha256(STAGE / "split_manifest.json"):
        raise ValueError("Execution split no longer matches the preregistration")
    for name, digest in protocol["runner_sources"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Execution source differs from the preregistration: {name}")
    plan = read_json(STAGE / "split_manifest.json")
    rows = []
    n = 0
    for category in UNSEEN:
        metadata = plan["categories"][category]["test_metadata"]
        expected = {f"case_{i:04}.JPG": (row["image"], int(row["mask"] is not None))
                    for i, row in enumerate(metadata)}
        for seed in SEEDS:
            folder = RUN / category / f"seed_{seed}"
            calibration = read_rows(folder / "calibration.csv")
            calibration_names = [PurePosixPath(p).name for p in plan["categories"][category]["calibration"]]
            if [r["file"] for r in calibration] != calibration_names:
                raise ValueError(f"Calibration files differ: {folder}")
            thresholds = thresholds_from(folder)
            if calibration_thresholds([(float(r["low"]), float(r["high"]), float(r["local"]))
                                       for r in calibration]) != thresholds:
                raise ValueError(f"Inference cutoff differs from calibration: {folder}")
            cutoff_by_arm = dict(zip(ARMS, (thresholds[0], thresholds[4]), strict=True))
            stats = read_json(folder / "metrics.json")
            if len(stats) != len(ARMS) or {r["arm"] for r in stats} != set(ARMS):
                raise ValueError(f"Incomplete metrics: {folder}")
            predictions = read_rows(folder / "predictions.csv")
            if len(predictions) != 2 * len(expected):
                raise ValueError(f"Missing or duplicated predictions: {folder}")
            for row in stats:
                arm = row["arm"]
                subset = [p for p in predictions if p["arm"] == arm]
                if len(subset) != len(expected) or {p["case_id"] for p in subset} != set(expected):
                    raise ValueError(f"Coverage differs: {folder}/{arm}")
                for p in subset:
                    name, label = expected[p["case_id"]]
                    bad = float(p["score"]) > float(p["threshold"])
                    if (p["file"] != name or int(p["label"]) != label or
                            float(p["threshold"]) != cutoff_by_arm[arm] or
                            p["decision"] != ("NG" if bad else "OK") or p["outcome"] != outcome(label, bad)):
                        raise ValueError(f"Prediction differs from frozen decision: {folder}/{p['case_id']}")
                counts = Counter(p["outcome"] for p in subset)
                if any(counts[k] != row[k] for k in COUNTS):
                    raise ValueError(f"Error counts differ: {folder}/{arm}")
                if any(not (0. <= row[key] <= 1.) for key in (*METRICS, "f1")):
                    raise ValueError(f"Invalid metric: {folder}/{arm}")
                n += len(subset)
            rows.extend(stats)
    if n != 7212 or len(rows) != 36 or len(read_rows(RUN / "comparison.csv")) != 36:
        raise ValueError("Invalid final Stage 3 cohort size")
    return rows, n


def pool(rows):
    counts = {key: sum(row[key] for row in rows) for key in COUNTS}
    errors = counts["FP"] + counts["FN"]
    return dict(decisions=sum(row["test_images"] for row in rows),
                **{key: float(np.mean([row[key] for row in rows])) for key in METRICS},
                **counts, errors=errors, pooled_f1=2 * counts["TP"] / (2 * counts["TP"] + errors))


def summaries(rows):
    by_category, by_seed, summary = [], [], {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        by_category.extend(dict(category=c, arm=arm, **pool([r for r in group if r["category"] == c]))
                           for c in UNSEEN)
        seed_rows = [dict(seed=s, arm=arm, **pool([r for r in group if r["seed"] == s])) for s in SEEDS]
        by_seed.extend(seed_rows)
        summary[arm] = {**pool(group),
                        "seed_macro_sample_sd": {
                            key: float(np.std([row[key] for row in seed_rows], ddof=1)) for key in METRICS},
                        }
    return by_category, by_seed, summary


def render(summary, by_category, n):
    official, final = (summary[arm] for arm in ARMS)
    diffs = [100 * (final[k] - official[k]) for k in METRICS]
    diff_fp = final["FP"] - official["FP"]
    diff_fn = final["FN"] - official["FN"]
    diff_total = final["errors"] - official["errors"]
    lines = [
        "# Stage 3 未见六类 VisA 验证",
        "",
        "在 macaroni1、macaroni2、pcb1、pcb2、pcb3 和 pcb4 上评价同一 VisA 基准内的未见类别。"
        "每类使用三组互不重叠的正常参考图，每组四张，以及原先锁定的 20 张正常校准图。"
        "两种方法共享名单，分别按其正常校准分数的第 95 百分位定阈值。"
        "DINOv2、AnyUp、分支权重和预处理配置在测试推理前已锁定。Final 采用双全图尺度、局部图块和双 AnyUp。",
        "",
        f"1,202 张测试图包括 602 张正常图和 600 张缺陷图，每张图在三个参考组中各评价一次。"
        f"每种方法得到 3,606 次判定，两种方法合计 {n:,} 条已核对记录。"
        "测试标签和掩码在全部推理结果保存后用于计算指标。",
        "",
        "## 六类汇总",
        "",
        "AUROC、AP 和 AUPRO 先在每个参考组内对六类取宏平均，再报告三个参考组的均值 ± 样本标准差。"
        "误报、漏报和 F1 由全部判定合并计算。",
        "",
        "| 方法 | Image AUROC | Pixel AUROC | Pixel AP | AUPRO@0.30 | FP | FN | 错误 | Pooled F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, values in (("官方 DINO 448", official), ("Final", final)):
        cells = [f"{100 * values[key]:.2f} ± {100 * values['seed_macro_sample_sd'][key]:.2f}%" for key in METRICS]
        cells += [str(values[key]) for key in ("FP", "FN", "errors")]
        cells += [f"{100 * values['pooled_f1']:.2f}%"]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "相较官方 DINO，Final 的 Image AUROC、Pixel AUROC、Pixel AP 和 AUPRO@0.30 "
        f"分别变化 **{diffs[0]:+.2f}、{diffs[1]:+.2f}、{diffs[2]:+.2f}、{diffs[3]:+.2f} 个百分点**。"
        f"固定阈值下，误报变化 **{diff_fp:+d}**，漏检变化 **{diff_fn:+d}**，总错误变化 **{diff_total:+d}**。",
        "",
        "## 逐类变化",
        "",
        "四项连续指标按三个参考组的均值计算差值，单位为百分点。FP 和 FN 为三组合计。",
        "",
        "| 类别 | Δ Image AUROC | Δ Pixel AUROC | Δ Pixel AP | Δ AUPRO@0.30 | 官方 FP / FN | Final FP / FN | Δ 错误 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    indexed = {(row["category"], row["arm"]): row for row in by_category}
    for category in UNSEEN:
        a, b = (indexed[(category, arm)] for arm in ARMS)
        cells = [f"{100 * (b[key] - a[key]):+.2f}" for key in METRICS]
        cells += [f"{a['FP']} / {a['FN']}", f"{b['FP']} / {b['FN']}", f"{b['errors'] - a['errors']:+d}"]
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "像素指标使用原尺寸图和掩码，纳入所有正常测试图的背景像素。"
        "AUPRO 对八连通缺陷区域等权计算，积分至像素 FPR 0.30 后归一化。"
        "参考组间标准差描述这三次固定参考组评估的波动。",
        "",
    ]
    data = RUN.relative_to(ROOT).as_posix()
    links = [("设定级结果", "comparison.csv"), ("逐类别指标", "by_category.csv"),
             ("逐 seed 指标", "by_seed.csv"), ("汇总 JSON", "summary.json"), ("运行锁", "protocol.json")]
    lines.append(" · ".join(f"[{title}](../../{data}/{filename})" for title, filename in links))
    path = ROOT / "local/notes/Part3_Stage3_未见六类VisA验证_2026-12-08.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    rows, n = audit_predictions()
    by_category, by_seed, summary = summaries(rows)
    write_rows(RUN / "by_category.csv", by_category)
    write_rows(RUN / "by_seed.csv", by_seed)
    write_json(RUN / "summary.json", {"categories": list(UNSEEN), "settings": 18,
                                     "unique_images": 1202, "verified_predictions": n,
                                     "arms": summary})
    report = render(summary, by_category, n)
    print(f"Verified all 18 settings and {n} predictions. Report saved at {report}")


if __name__ == "__main__":
    main()
