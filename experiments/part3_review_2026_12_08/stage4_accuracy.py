"""Evaluate exact Stage 4 metrics by composing the frozen endpoint caches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from anomaly_dino.official import utils
from experiment_utils.common import outcome, sha256, write_json
from part3.records import SHOTS, read_json, write_rows
from .prepare_unseen import ARCHIVE
from .stage4_data import (ARMS, BANDS, MODES, RUN, SEEDS, endpoint_metrics, frozen_settings,
                          switch_bucket, uses_final)


def pixel_ap_policies(pos, neg):
    """The bands are nested. Sort each disjoint negative bucket once per path."""
    buckets = len(BANDS) + 1
    for source in neg:
        for values in source:
            values.sort()
    aps = []
    for mode in range(len(MODES)):
        source_by_bucket = [int(uses_final(mode, b)) for b in range(buckets)]
        positives = np.concatenate([pos[source][b] for b, source in enumerate(source_by_bucket)])
        scores, counts = np.unique(positives, return_counts=True)
        true_positives = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
        false_positives = np.zeros(len(scores), dtype=np.int64)
        for b, source in enumerate(source_by_bucket):
            background = neg[source][b]
            false_positives += len(background) - np.searchsorted(background, scores, side="left")
        aps.append(float(np.sum(counts * true_positives / (true_positives + false_positives))
                         / len(positives)))
    return aps


def positive_indices(case, archive, shape):
    if case.mask is None:
        return np.empty(0, dtype=np.int64)
    source = case.mask if isinstance(case.mask, Path) else BytesIO(archive.read(case.mask))
    with Image.open(source) as opened:
        binary = np.asarray(opened) != 0
    if binary.ndim == 3:
        binary = binary.any(axis=-1)
    if binary.shape != shape[:2]:
        raise ValueError(f"Ground truth shape differs from image: {case.key}")
    return np.flatnonzero(binary)


def dense_maps(case, setting, shape):
    if case.learned is None:
        with np.load(case.cache) as raw:
            low, left, right = (raw[k].astype(np.float64) for k in ("low_patch", "low_map", "high_map"))
    else:
        low = np.load(case.cache).astype(np.float64)
        index = SHOTS.index(4) * len(SEEDS) + setting.seed
        with np.load(case.learned[0]) as raw:
            left = raw["anyup_2x"][index].astype(np.float64)
        with np.load(case.learned[1]) as raw:
            right = raw["anyup_2x"][index].astype(np.float64)
    low_cutoff, high_cutoff = setting.thresholds[:2]
    official = utils.dists2map(low, shape) / low_cutoff
    final = .5 * (utils.dists2map(left, shape) / low_cutoff + utils.dists2map(right, shape) / high_cutoff)
    return official.ravel(), final.ravel()


def evaluate_pixels(setting, buckets):
    p_count = np.zeros(len(BANDS) + 1, dtype=np.int64)
    n_count = np.zeros_like(p_count)
    items = []
    source = ZipFile(ARCHIVE) if setting.cohort == "unseen" else nullcontext(None)
    with source as archive:
        for case, group in zip(setting.cases, buckets, strict=True):
            with Image.open(case.image) as image:
                shape = (image.height, image.width, 3)
            pos = positive_indices(case, archive, shape)
            p_count[group] += len(pos)
            n_count[group] += shape[0] * shape[1] - len(pos)
            items.append((case, group, shape, pos))
    if p_count.sum() == 0 or n_count.sum() == 0:
        raise ValueError(f"Pixel metrics lack both labels: {setting.category}")
    positives = [[np.empty(n, dtype=np.float64) for n in p_count] for _ in range(2)]
    negatives = [[np.empty(n, dtype=np.float64) for n in n_count] for _ in range(2)]
    pi, ni = np.zeros_like(p_count), np.zeros_like(n_count)
    for case, group, shape, defect in items:
        keep = np.ones(shape[0] * shape[1], dtype=bool)
        keep[defect] = False
        p_end = pi[group] + len(defect)
        n_end = ni[group] + len(keep) - len(defect)
        for source, dense in enumerate(dense_maps(case, setting, shape)):
            if not np.isfinite(dense).all():
                raise ValueError(f"Nonfinite cached map: {case.key}")
            positives[source][group][pi[group]:p_end] = dense[defect]
            negatives[source][group][ni[group]:n_end] = dense[keep]
        pi[group], ni[group] = p_end, n_end
    if not np.array_equal(pi, p_count) or not np.array_equal(ni, n_count):
        raise ValueError(f"Unassigned original-resolution pixels: {setting.category}")
    return pixel_ap_policies(positives, negatives), int(p_count.sum() + n_count.sum())


def audit_endpoints(setting, rows, endpoints):
    deltas = {}
    for name, observed in zip(ARMS, (rows[0], rows[-1]), strict=True):
        expected = endpoints[(setting.cohort, setting.category, setting.seed, name)]
        for key in ("TP", "TN", "FP", "FN", "test_images"):
            if observed[key] != int(expected[key]):
                raise ValueError(f"Endpoint {key} differs: {setting.category}/{setting.seed}/{name}")
        changes = {key: abs(observed[key] - float(expected[key])) for key in ("image_auroc", "pixel_ap")}
        if changes["image_auroc"] > 1e-12 or changes["pixel_ap"] > 1e-6:
            raise ValueError(f"Endpoint metric differs: {setting.category}/{setting.seed}/{name}: {changes}")
        deltas[name] = changes
    return deltas


def evaluate_setting(setting, endpoints):
    folder = RUN / "accuracy" / setting.cohort / setting.category / f"seed_{setting.seed}"
    done = folder / "metrics.json"
    if done.is_file():
        return read_json(done)
    normalized = [(r.low_score / setting.thresholds[0], r.final_score / setting.thresholds[4])
                  for r in setting.cases]
    buckets = [switch_bucket(low) for low, _ in normalized]
    aps, pixels = evaluate_pixels(setting, buckets)
    predictions, metrics = [], []
    for mode_index, (mode, ap) in enumerate(zip(MODES, aps, strict=True)):
        subset = []
        for case, (low, final), bucket in zip(setting.cases, normalized, buckets, strict=True):
            trigger = uses_final(mode_index, bucket)
            ratio = final if trigger else low
            bad = ratio > 1.
            subset.append(dict(cohort=setting.cohort, category=setting.category, seed=setting.seed,
                               file=case.key, label=case.label, policy=mode, triggered=trigger,
                               score=ratio, stage1_ratio=low, final_ratio=final,
                               decision="NG" if bad else "OK", outcome=outcome(case.label, bad)))
        predictions.extend(subset)
        tp, tn, fp, fn = (sum(row["outcome"] == k for row in subset) for k in ("TP", "TN", "FP", "FN"))
        auc = roc_auc_score([r["label"] for r in subset], [r["score"] for r in subset])
        metrics.append(dict(cohort=setting.cohort, category=setting.category, seed=setting.seed,
                            policy=mode, test_images=len(subset), pixels=pixels,
                            triggered=sum(r["triggered"] for r in subset),
                            image_auroc=float(auc), pixel_ap=ap, TP=tp, TN=tn, FP=fp, FN=fn,
                            recall=tp / (tp + fn), errors=fp + fn, f1=2 * tp / (2 * tp + fp + fn)))
    audit = audit_endpoints(setting, metrics, endpoints)
    write_rows(folder / "predictions.csv", predictions)
    write_json(folder / "endpoint_audit.json", audit)
    write_json(done, metrics)
    print(f"{setting.cohort}/{setting.category} seed {setting.seed}: seven modes and endpoint audit complete",
          flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not (RUN / "timing_queries.csv").is_file():
        raise FileNotFoundError("Complete the live timing run first")
    names = ("stage4_data.py", "stage4_accuracy.py")
    lock = {"source_sha256": {name: sha256(Path(__file__).with_name(name)) for name in names},
            "timing_protocol_sha256": sha256(RUN / "protocol.json"),
            "pixel_ap": "exact native resolution, sorted disjoint trigger buckets, ties grouped",
            "preserve_frozen_endpoints": True}
    path = RUN / "accuracy_protocol.json"
    if args.resume:
        if read_json(path) != lock:
            raise ValueError("Accuracy resume requires the original protocol")
    elif path.exists():
        raise FileExistsError(path)
    else:
        write_json(path, lock)
    endpoints = endpoint_metrics()
    settings = frozen_settings()
    with ThreadPoolExecutor(max_workers=2) as executor:
        missing = [executor.submit(evaluate_setting, s, endpoints) for s in settings]
        rows = [r for future in missing for r in future.result()]
    write_rows(RUN / "comparison.csv", rows)
    print(f"Stage 4: {len(rows)} verified policy × setting results.", flush=True)


if __name__ == "__main__":
    main()
