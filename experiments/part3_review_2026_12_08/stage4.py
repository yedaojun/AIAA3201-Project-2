"""Time the seven Stage 4 policies through the live coarse-to-fine detector."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from anomaly_dino.official import load_model, utils
from experiment_utils.common import ROOT, sha256, write_json
from part3.upsampling import load_upsampler
from part3.records import read_json, read_rows, write_rows
from .branches import Branches, local_patch_scores, official_patch_scores, restore_scores
from .inference import configure_inference, fuse_scores
from .stage4_data import BANDS, MODES, RUN, frozen_settings, switch_bucket, uses_final


TIMED_PER_LABEL = 5
SELECTION = {"min_latency_reduction": .20, "min_image_gain_retention": .75,
             "min_pixel_ap_gain_retention": .75, "max_recall_loss": .02,
             "selection_cohort": "original", "policy": "fastest feasible intermediate band; full Final if none"}


class Cascade:
    """Reuse the first-pass tensor and features when the second pass is triggered."""

    def __init__(self, setting, low, decoder):
        self.thresholds = setting.thresholds
        self.branches = Branches(setting.references, setting.seed, model=low, upsampler=decoder)

    @torch.inference_mode()
    def predict(self, path, mode, rng_seed):
        np.random.seed(rng_seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        b = self.branches
        with Image.open(path) as opened:
            original = opened.convert("RGB")
        shape = (original.height, original.width, 3)
        pixels = np.asarray(original)
        tensor448, grid448 = b.low.prepare_image(pixels)
        low = b.low.extract_features(tensor448).astype(np.float32, copy=False)
        s448, patch448 = official_patch_scores(b.low_bank, low, grid448)
        low_ratio = s448 / self.thresholds[0]
        triggered = uses_final(mode, switch_bucket(low_ratio))
        if triggered:
            anyup448 = restore_scores(b.upsampler, tensor448, low, patch448, shape, b.chunk_size)
            tensor672, grid672 = b.high.prepare_image(pixels)
            high = b.high.extract_features(tensor672)
            s672, patch672 = official_patch_scores(b.high_bank, high, grid672)
            anyup672 = restore_scores(b.upsampler, tensor672, high, patch672, shape, b.chunk_size)
            local, _ = local_patch_scores(b.local_bank, original, low, grid448, b.tile_batch_size)
            _, final = fuse_scores(s448, s672, local, self.thresholds)
            score = final / self.thresholds[4]
            image_map = .5 * (anyup448 / self.thresholds[0] + anyup672 / self.thresholds[1])
        else:
            score = low_ratio
            image_map = utils.dists2map(patch448, shape) / self.thresholds[0]
        decision = "NG" if score > 1. else "OK"
        torch.cuda.synchronize()
        elapsed = 1000 * (perf_counter() - start)
        return {"score": score, "low_ratio": low_ratio, "triggered": triggered, "decision": decision,
                "latency_ms": elapsed, "peak_mib": torch.cuda.max_memory_allocated() / 2**20}, image_map


def timing_cases(setting):
    paths = []
    for label in (0, 1):
        options = sorted((r for r in setting.cases if r.label == label), key=lambda r: r.key)
        if len(options) < TIMED_PER_LABEL:
            raise ValueError(f"Short timing split: {setting.category}/{label}")
        # Deterministic coverage of the label's complete sorted filename list.
        indices = np.linspace(0, len(options) - 1, num=TIMED_PER_LABEL, dtype=int)
        paths.extend(options[i] for i in indices)
    return paths


def protocol(settings):
    filenames = ("stage4.py", "stage4_data.py", "branches.py", "inference.py")
    inherited = (
        "report/evidence/final_development_endpoints.csv",
        "results/final_evaluation/stage3/frozen_4shot/protocol.json",
        "results/final_evaluation/stage3/split_manifest.json",
        "configs/reference_manifest.json",
    )
    return {
        "bands_inclusive": [list(b) for b in BANDS], "modes": list(MODES),
        "score": "selected image score divided by the selected branch's frozen normal cutoff",
        "pixel_map": "selected native-size map in normal-cutoff units; Final retains its two normalized AnyUp maps",
        "threshold": 1.0, "comparison_shots": 4, "comparison_seeds": [0, 1, 2],
        "selection": SELECTION, "timing_seed": 0, "timing_per_class_per_label": TIMED_PER_LABEL,
        "timing_boundary": "actual warm batch-1 infer per policy, synchronized from decode to native map and decision; excludes model/bank setup and disk output",
        "timing_order": "cyclic rotations of seven policies per image; identical images for all policies",
        "timing_device": torch.cuda.get_device_name(), "total_gpu_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "timing_cases": {f"{s.cohort}/{s.category}": [r.key for r in timing_cases(s)] for s in settings},
        "fresh_runner_sha256": {name: sha256(Path(__file__).with_name(name)) for name in filenames},
        "inherited_sha256": {name: sha256(ROOT / name) for name in inherited},
    }


def run_timing(setting, low, decoder, offset):
    detector = Cascade(setting, low, decoder)
    cases = timing_cases(setting)
    detector.predict(cases[0].image, 0, cases[0].rng_seed)
    detector.predict(cases[-1].image, len(MODES) - 1, cases[-1].rng_seed)
    rows = []
    for i, case in enumerate(cases):
        shift = (i + offset) % len(MODES)
        visits = list(range(shift, len(MODES))) + list(range(shift))
        results = {}
        maps_to_audit = {}
        for order, mode in enumerate(visits):
            result, dense = detector.predict(case.image, mode, case.rng_seed)
            results[mode] = result
            if i == 0:
                maps_to_audit[mode] = dense
            expected = uses_final(mode, switch_bucket(case.low_score / setting.thresholds[0]))
            rows.append(dict(cohort=setting.cohort, category=setting.category, seed=setting.seed, file=case.key,
                             label=case.label, policy=MODES[mode], execution_order=order, **result,
                             cached_low_ratio=case.low_score / setting.thresholds[0],
                             cached_triggered=expected))
        for mode, result in results.items():
            endpoint_index = len(MODES) - 1 if result["triggered"] else 0
            reference = results[endpoint_index]
            if (result["score"] != reference["score"] or result["low_ratio"] != reference["low_ratio"]
                    or result["decision"] != reference["decision"]):
                raise ValueError(f"Live cascade did not reproduce selected endpoint: {case.key}/{MODES[mode]}")
            if i == 0 and not np.array_equal(maps_to_audit[mode], maps_to_audit[endpoint_index]):
                raise ValueError(f"Live cascade heatmap differs from selected endpoint: {case.key}/{MODES[mode]}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure_inference()
    all_settings = frozen_settings()
    settings = [s for s in all_settings if s.seed == 0]
    expected = protocol(settings)
    if args.resume:
        if expected != read_json(RUN / "protocol.json"):
            raise ValueError("Resume requires the original Stage 4 timing protocol")
    else:
        RUN.mkdir(parents=True, exist_ok=False)
        write_json(RUN / "protocol.json", expected)
    low, decoder = load_model(), load_upsampler()
    rows = []
    for index, setting in enumerate(settings):
        checkpoint = RUN / "timing" / f"{setting.cohort}_{setting.category}.csv"
        if checkpoint.is_file():
            rows.extend(read_rows(checkpoint))
            continue
        data = run_timing(setting, low, decoder, index)
        write_rows(checkpoint, data)
        rows.extend(data)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{setting.cohort}/{setting.category}: {len(data)} live timings", flush=True)
    write_rows(RUN / "timing_queries.csv", rows)
    print(f"Stage 4: {len(rows)} live policy timings saved.", flush=True)


if __name__ == "__main__":
    main()
