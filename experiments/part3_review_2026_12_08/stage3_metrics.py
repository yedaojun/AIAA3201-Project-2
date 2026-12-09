"""Native-image pixel AUROC, AP and connected-region AUPRO for Stage 3."""

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import label

from anomaly_dino.official import utils


FPR_LIMIT = 0.30
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def clip_trapezoids(x, y, limit):
    """Integrate the increasing threshold curve through the exact FPR cap."""
    width = np.diff(x)
    used = np.minimum(width, np.maximum(0., limit - x[:-1]))
    fraction = np.divide(used, width, out=np.zeros_like(used), where=width > 0)
    return float(np.sum(used * (y[:-1] + .5 * np.diff(y) * fraction)))


def metrics_from_scores(positive, negative, weights, regions):
    """Use one full sort of normal pixels for the three exact metrics.

    PRO changes only at a score of a defect pixel. Insert the FPR immediately
    before and after each such score. All other points lie on horizontal
    segments, so the integration is unchanged, including score ties.
    """
    if len(positive) == 0 or len(negative) == 0 or regions < 1:
        raise ValueError("Pixel evaluation requires positive pixels, negative pixels and regions")
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError("Nonfinite pixel scores")
    if not np.isclose(np.sum(weights), regions, rtol=1e-10):
        raise ValueError("Region weights do not sum to the number of components")
    sorted_indices = np.argsort(positive)
    positive = positive[sorted_indices]
    scores, starts, counts = np.unique(positive, return_index=True, return_counts=True)
    contribution = np.add.reduceat(weights[sorted_indices], starts)
    negative.sort()
    below = np.searchsorted(negative, scores, side="left")
    at_or_below = np.searchsorted(negative, scores, side="right")
    n_pos, n_neg = len(positive), len(negative)
    auroc = np.dot(counts.astype(np.float64), .5 * (below + at_or_below)) / (n_pos * n_neg)
    tp = n_pos - starts
    fp = n_neg - below
    ap = np.sum(counts * tp / (tp + fp)) / n_pos

    count_above = (n_neg - at_or_below)[::-1]
    count_inclusive = fp[::-1]
    pro = np.r_[0., np.cumsum(contribution[::-1]) / regions]
    np.clip(pro, 0., 1., out=pro)
    x = np.r_[0., np.column_stack((count_above, count_inclusive)).ravel() / n_neg, 1.]
    y = np.r_[0., np.column_stack((pro[:-1], pro[1:])).ravel(), 1.]
    aupro = clip_trapezoids(x, y, FPR_LIMIT) / FPR_LIMIT
    return {"pixel_auroc": float(auroc), "pixel_ap": float(ap), "aupro_at_30": aupro}


def region_pixels(mask):
    components, regions = label(mask, structure=CONNECTIVITY)
    indices = np.flatnonzero(components)
    ids = components.ravel()[indices]
    sizes = np.bincount(ids, minlength=regions + 1)
    return indices, 1. / sizes[ids], regions


def ground_truth(archive, cases, shape):
    """Decode annotation masks after all locked test predictions are saved."""
    expected = shape[:2]
    records = []
    for case in cases:
        if case["mask"] is None:
            records.append(None)
            continue
        with Image.open(BytesIO(archive.read(case["mask"]))) as image:
            mask = np.asarray(image) != 0
        if mask.ndim == 3:
            mask = mask.any(axis=-1)
        if mask.shape != expected:
            raise ValueError(f"Ground truth size differs from original image size: {case['image']}")
        indices, weights, count = region_pixels(mask)
        if count == 0:
            raise ValueError(f"Empty mask on anomalous image: {case['image']}")
        records.append((indices, weights, count))
    return records


def evaluate_maps(paths, shape, annotated, thresholds, final):
    if len(paths) != len(annotated):
        raise ValueError("Prediction and annotation sets differ")
    pixel_count = len(paths) * shape[0] * shape[1]
    positive_count = sum(len(row[0]) for row in annotated if row is not None)
    regions = sum(row[2] for row in annotated if row is not None)
    weights = np.concatenate([row[1] for row in annotated if row is not None])
    positive = np.empty(positive_count, dtype=np.float64)
    negative = np.empty(pixel_count - positive_count, dtype=np.float64)
    pi = ni = 0
    for path, truth in zip(paths, annotated, strict=True):
        with np.load(path) as maps:
            if final:
                low = utils.dists2map(maps["low_map"].astype(np.float64), shape) / thresholds[0]
                high = utils.dists2map(maps["high_map"].astype(np.float64), shape) / thresholds[1]
                dense = (.5 * (low + high)).ravel()
            else:
                dense = utils.dists2map(maps["low_patch"].astype(np.float64), shape).ravel()
        background = dense
        if truth is not None:
            indices = truth[0]
            keep = np.ones(len(dense), dtype=bool)
            keep[indices] = False
            positive[pi:pi + len(indices)] = dense[indices]
            pi += len(indices)
            background = dense[keep]
        negative[ni:ni + len(background)] = background
        ni += len(background)
    if pi != len(positive) or ni != len(negative):
        raise ValueError("Incomplete positive or background pixel assignments")
    return {**metrics_from_scores(positive, negative, weights, regions),
            "pixels": pixel_count, "defect_pixels": positive_count, "defect_regions": regions}
