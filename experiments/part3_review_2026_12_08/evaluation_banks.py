"""Shared banks, calibration and cache I/O for the held-out evaluation."""

from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image

from anomaly_dino.official import post_eval
from anomaly_dino.predict import OfficialPredictor
from part3.upsampling import restore_scores
from part3.local_features import Detector, FeatureExtractor
from part3.records import read_json
from .branches import high_resolution_view

THRESHOLD_KEYS = ("low", "high", "global", "local", "final")


def thresholds_from(folder):
    saved = read_json(folder / "thresholds.json")
    return tuple(float(saved[key]) for key in THRESHOLD_KEYS)


def raw_file(folder, name):
    return (folder / "maps" / name).with_suffix(".npz")


def save_raw(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **row)
    temporary.replace(path)


class Banks:
    """Keep independent reference banks and a single DINO/AnyUp query path."""

    def __init__(self, low, upsampler, base, selection, seeds):
        self.low, self.high, self.upsampler = low, high_resolution_view(low), upsampler
        self.extractor = FeatureExtractor(self.low, "tiles_global", cache_queries=False)
        self.indices = {}
        self.local_banks = {}
        shared = set(selection["shared_B"])
        cache = {}
        for seed in seeds:
            names = selection["groups"][str(seed)]["A_union_B"]
            refs = [base / "train/good" / name for name in names]
            self.indices[seed] = (
                OfficialPredictor(self.low, refs, seed).index,
                OfficialPredictor(self.high, refs, seed).index,
            )
            detector = Detector(self.extractor, refs, cache)
            self.local_banks[seed] = detector.bank_t
            del detector
            cache = {key: f for key, f in cache.items() if Path(key[0]).name in shared}

    def global_patches(self, model, pixels, side, seeds):
        tensor, grid = model.prepare_image(pixels)
        features = model.extract_features(tensor)
        mask = model.compute_background_mask(features, grid, threshold=10, masking_type=True)
        query = features[mask]
        faiss.normalize_L2(query)
        patches = []
        for seed in seeds:
            distances, _ = self.indices[seed][side].search(query, k=1)
            output = np.zeros_like(mask, dtype=float)
            output[mask] = (distances / 2).squeeze()
            patches.append(output.reshape(grid))
        return tensor, features, np.stack(patches)

    @torch.inference_mode()
    def score(self, path, seeds, random_seed, *, restore):
        np.random.seed(random_seed)
        with Image.open(path) as opened:
            pixels = np.asarray(opened.convert("RGB"))
        tensor448, features448, low = self.global_patches(self.low, pixels, 0, seeds)
        low_maps = restore_scores(self.upsampler, tensor448, features448, low) if restore else None
        tensor672, features672, high = self.global_patches(self.high, pixels, 1, seeds)
        high_maps = restore_scores(self.upsampler, tensor672, features672, high) if restore else None
        # This extractor preserves the original third PCA call and tile geometry.
        features, mask, _ = self.extractor.extract(str(path))
        mask_device = torch.from_numpy(mask).cuda()
        foreground = features[mask_device]
        result = {}
        for index, seed in enumerate(seeds):
            distances = torch.cat([1.0 - (part @ self.local_banks[seed]).max(dim=1).values
                                   for part in foreground.split(128)])
            patch = torch.zeros(len(mask), device="cuda", dtype=torch.float32)
            patch[mask_device] = distances.clamp_min_(0)
            row = dict(low=float(post_eval.mean_top1p(low[index].ravel())),
                       high=float(post_eval.mean_top1p(high[index].ravel())),
                       local=float(post_eval.mean_top1p(patch.cpu().numpy().astype(np.float64))))
            if restore:
                row.update(low_patch=low[index], low_map=low_maps[index], high_map=high_maps[index])
            result[seed] = row
        return result


def calibration_thresholds(scores):
    low, high, local = np.asarray(scores).T
    t_low, t_high, t_local = np.percentile([low, high, local], 95, axis=1)
    if min(t_low, t_high, t_local) <= 0:
        raise ValueError("Branch calibration thresholds must be positive")
    global_scores = .5 * (low / t_low + high / t_high)
    t_global = np.percentile(global_scores, 95)
    t_final = np.percentile(.5 * (global_scores / t_global + local / t_local), 95)
    return tuple(float(t) for t in (t_low, t_high, t_global, t_local, t_final))


