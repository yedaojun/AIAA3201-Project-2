"""Measure the four report methods in one session on the same 120 images."""

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from anomaly_baseline.core import TemplateDetector
from anomaly_dino.official import load_model
from anomaly_dino.predict import OfficialPredictor
from experiment_utils.common import DATA, ROOT, load_manifest, sha256, write_json
from experiments.part3_review_2026_12_08.final_detector import FinalDetector, save_prediction
from experiments.part3_review_2026_12_08.inference import configure_inference
from part3.multilayer import TwoLayerDINO
from part3.records import CATEGORIES, read_json, read_rows, write_rows

OUT = ROOT / "report/evidence/final_benchmark"
MODES = ("rgb_template", "official_448", "two_layer_a", "full_final")
LOCK = read_json(ROOT / "configs/final_benchmark.json")


def cases(category):
    base = DATA / category
    names = load_manifest()["categories"][category]["references"]["4"]["0"]
    refs = [base / "train/good" / name for name in names]
    queries = [base / name for name in LOCK["images"][category]]
    if len(queries) != 20 or not all(p.is_file() for p in queries):
        raise ValueError(f"Missing benchmark images: {category}")
    return refs, queries


def track(category, paths, mode, predict, cuda):
    predict(paths[0], 101)
    predict(paths[-1], 102)
    rows = []
    for i, path in enumerate(paths):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        predict(path, 20261208 + i)
        if cuda:
            torch.cuda.synchronize()
        rows.append(dict(category=category, file=f"test/{path.parent.name}/{path.name}", mode=mode,
                         elapsed_ms=1000 * (perf_counter() - start),
                         peak_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.))
    print(f"{category}: {mode} completed", flush=True)
    return rows


def rgb(output):
    if torch.cuda.is_available():
        raise RuntimeError("RGB timing requires a fresh CPU-only process")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    threadpool_limits(4)
    config = LOCK["rgb_config"]
    rows = []
    for c in CATEGORIES:
        refs, queries = cases(c)
        detector = TemplateDetector(refs, config)
        t = LOCK["cutoffs"][c][MODES[0]]
        rows.extend(track(c, queries, MODES[0], lambda p, _: detector.predict(p)[0] > t, False))
    write_rows(output / "rgb_queries.csv", rows)


def describe(output, rows):
    expected = {(category, image) for category, images in LOCK["images"].items() for image in images}
    modes = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        keys = {(r["category"], r["file"]) for r in subset}
        if len(subset) != 120 or keys != expected:
            raise ValueError(f"Benchmark differs from the locked 120-query list: {mode}")
        elapsed = float(np.mean([float(r["elapsed_ms"]) for r in subset]))
        modes[mode] = {"mean_ms": elapsed, "fps": 1000 / elapsed,
                       "peak_mib": max(float(r["peak_mib"]) for r in subset)}
    write_json(output / "summary.json", {
        "device": torch.cuda.get_device_name(), "shots": 4, "seed": 0, "query_count": 120,
        "boundary": "Batch 1, warmed and uncached, from decode to native map and decision. "
                    "Bank/model setup and disk writes excluded. One method resident per timing block.",
        "rgb_fresh_cpu_process": True, "modes": modes,
        "detector_and_config_sha256": {name: sha256(ROOT / name) for name in (
            "experiments/part3_review_2026_12_08/final_detector.py",
            "experiments/part3_review_2026_12_08/inference.py",
            "experiments/part3_review_2026_12_08/branches.py",
            "configs/final_detector.json", "configs/final_benchmark.json")},
    })


def smoke(output):
    c = "capsules"
    frozen = LOCK["smoke"]
    inspector = FinalDetector(c, 4, 0)
    records = {}
    for image in ("test/bad/034.JPG", "test/good/427.JPG"):
        path = DATA / c / image
        result, dense = inspector.predict(path)
        cached = frozen[image]
        if (result["final_decision"] != cached["decision"] or
                result["image_threshold"] != cached["cutoff"] or
                abs(result["image_score"] - float(cached["score"])) > 2e-5 or
                not np.isfinite(dense).all()):
            raise ValueError(f"Smoke output differs from frozen results: {image}")
        save_prediction(output / "smoke" / path.stem, path, result, dense)
        records[image] = {**result, "saved_score": float(cached["score"])}
    write_json(output / "smoke.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        rgb(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    subprocess.run([sys.executable, "-B", "-u", "-m", "report.benchmark_final", "--cpu",
                    "--output", str(args.output)], cwd=ROOT, env=env, check=True)
    rows = read_rows(args.output / "rgb_queries.csv")
    configure_inference()
    for i, category in enumerate(CATEGORIES):
        refs, queries = cases(category)
        ordered = MODES[1:]
        offset = i % len(ordered)
        for mode in ordered[offset:] + ordered[:offset]:
            if mode == MODES[-1]:
                detector = FinalDetector(category, 4, 0)
                rows.extend(track(category, queries, mode,
                                  lambda p, seed: detector.predict(p, rng_seed=seed), True))
            else:
                t = LOCK["cutoffs"][category][mode]
                model = load_model()
                detector = OfficialPredictor(TwoLayerDINO(model) if mode == MODES[2] else model, refs, 0)
                del model

                def predict(path, seed):
                    np.random.seed(seed)
                    return detector.predict(path)[0] > t

                rows.extend(track(category, queries, mode, predict, True))
            del detector
            gc.collect()
            torch.cuda.empty_cache()
        write_rows(args.output / "queries.csv", rows)
    describe(args.output, rows)
    smoke(args.output)
    print("120 matched queries per method and two live smoke cases verified.", flush=True)


if __name__ == "__main__":
    main()
