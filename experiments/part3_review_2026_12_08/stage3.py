"""Run the locked six-category Stage 3 comparison and evaluate after inference."""

import argparse
import gc
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from anomaly_dino.official import load_model
from experiment_utils.common import ROOT, outcome, sha256, write_json
from part3.upsampling import load_upsampler
from part3.records import read_json, write_rows
from .inference import OUTPUT, configure_inference, fuse_scores
from .prepare_unseen import ARCHIVE, PREFIX, UNSEEN
from .evaluation_banks import Banks, THRESHOLD_KEYS, calibration_thresholds, raw_file, save_raw, thresholds_from
from .stage3_metrics import evaluate_maps, ground_truth


STAGE = OUTPUT / "stage3"
RUN = STAGE / "frozen_4shot"
DATA = ROOT / "data/VisA_stage3_locked"
SEEDS = (0, 1, 2)
ARMS = ("official_448", "full_final")
RNG_SEED = 20261208


def verify_lock(split_file, lock, plan):
    if sha256(split_file) != lock["split_sha256"]:
        raise ValueError("The preregistered reference and test split changed")
    for name, digest in (lock["source_sha256"] | plan["weights"]).items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Frozen method or checkpoint differs: {name}")
    for name, revision in lock["third_party_revisions"].items():
        actual = subprocess.check_output(
            ["git", "-C", str(ROOT / "third_party" / name), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError(f"Frozen third-party revision differs: {name}")
    if set(plan["categories"]) != set(UNSEEN) or plan["shots"] != 4 or plan["seeds"] != list(SEEDS):
        raise ValueError("The locked unseen-category settings differ")


def register(resume):
    split_file = STAGE / "split_manifest.json"
    lock_file = STAGE / "method_lock.json"
    plan = read_json(split_file)
    lock = read_json(lock_file)
    verify_lock(split_file, lock, plan)
    source_paths = [Path(__file__).with_name(name) for name in (
        "stage3.py", "stage3_metrics.py", "evaluation_banks.py", "inference.py", "prepare_unseen.py")]
    source_paths += [ROOT / "third_party" / name for name in (
        "AnomalyDINO/src/backbones.py", "AnomalyDINO/src/post_eval.py", "AnomalyDINO/src/utils.py",
        "anyup/anyup/model.py", "anyup/anyup/layers/attention/chunked_attention.py")]
    protocol = {
        "split_sha256": sha256(split_file), "method_lock_sha256": sha256(lock_file),
        "runner_sources": {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths},
        "runtime": {name: version(name) for name in ("torch", "torchvision", "numpy", "scipy", "faiss-cpu")},
        "device": torch.cuda.get_device_name(),
        "arms": list(ARMS), "categories": list(UNSEEN), "seeds": list(SEEDS),
        "calibration": "same 20 normal training files; 95th percentile per arm",
        "pca_random_state": f"{RNG_SEED} plus zero-based query index, separately in calibration and test",
        "computation": "share frozen query features; independent four-reference banks and cutoffs",
        "memory_fallback": "retry missing maps with one seed at a time, preserving FP32 and q_chunk_size=512",
        "label_boundary": "masks and labels used only at evaluation, after all three seeds and six categories complete",
        "pixel_protocol": "native dimensions; normal images included; eight-connected equally weighted regions; FPR cap 0.30",
    }
    if resume:
        if read_json(RUN / "protocol.json") != protocol:
            raise ValueError("Stage 3 resume requires the same preregistered code and environment")
    else:
        RUN.mkdir(parents=True, exist_ok=False)
        write_json(RUN / "protocol.json", protocol)
    return plan


def save_member(archive, name, path):
    payload = archive.read(name)
    digest = hashlib.sha256(payload).hexdigest()
    if path.is_file():
        if sha256(path) != digest:
            raise ValueError(f"Prepared image does not match the locked archive: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(payload)
        temporary.replace(path)
    return digest


def inputs(plan):
    with ZipFile(ARCHIVE) as archive:
        contents = archive.read(PREFIX + "split_csv/1cls.csv")
        if hashlib.sha256(contents).hexdigest() != plan["split_csv_sha256"]:
            raise ValueError("VisA archive split file differs")
        for category in UNSEEN:
            selection = plan["categories"][category]
            calibration = selection["calibration"]
            references = [path for group in selection["references"].values() for path in group]
            if len(calibration) != 20 or len(references) != 12 or len(set(calibration + references)) != 32:
                raise ValueError(f"Overlapping or incomplete training roles: {category}")
            if any(len(selection["references"][str(seed)]) != 4 for seed in SEEDS):
                raise ValueError(f"Invalid reference count: {category}")
            base = DATA / category
            train_hashes = {}
            names = [PurePosixPath(path).name for path in calibration + references]
            if len(set(names)) != 32:
                raise ValueError(f"Colliding training basenames: {category}")
            for source, name in zip(calibration + references, names, strict=True):
                train_hashes[name] = save_member(archive, source, base / "train/good" / name)
            calibration_digests = {train_hashes[name] for name in names[:20]}
            reference_digests = {train_hashes[name] for name in names[20:]}
            if calibration_digests & reference_digests or len(reference_digests) != 12:
                raise ValueError(f"Image content overlaps the locked reference roles: {category}")
            tests = {}
            shape = None
            for idx, row in enumerate(selection["test_metadata"]):
                case_id = f"case_{idx:04}.JPG"
                path = base / "test" / case_id
                digest = save_member(archive, row["image"], path)
                if digest in calibration_digests | reference_digests:
                    raise ValueError(f"Image content crosses training/test roles: {category}/{case_id}")
                with Image.open(path) as image:
                    dims = [image.height, image.width, 3]
                if shape is None:
                    shape = dims
                if dims != shape:
                    raise ValueError(f"Unexpected original image size: {category}/{case_id}")
                tests[case_id] = digest
            write_json(RUN / category / "input_audit.json", {
                "train_sha256": train_hashes, "test_sha256": tests, "original_shape": shape,
            })
            print(f"{category}: verified {len(tests)} test images and 32 normal images", flush=True)


def infer_group(category, selection, opaque, low, decoder, seeds):
    base = DATA / category
    paths = {seed: RUN / category / f"seed_{seed}" for seed in seeds}
    waiting = {name for name in opaque if any(not raw_file(folder, name).is_file() for folder in paths.values())}
    if not waiting and all((folder / "thresholds.json").is_file() for folder in paths.values()):
        return
    # A locked four-image reference group goes directly into each bank.
    # Banks also serves the Stage 2 expanded-bank experiment, hence its key.
    banks_selection = {"shared_B": [], "groups": {
        str(seed): {"A_union_B": [PurePosixPath(x).name for x in selection["references"][str(seed)]]}
        for seed in seeds
    }}
    banks = Banks(low, decoder, base, banks_selection, seeds)
    calibration = {seed: [] for seed in seeds}
    for i, name in enumerate(selection["calibration"]):
        path = base / "train/good" / PurePosixPath(name).name
        for seed, row in banks.score(path, seeds, RNG_SEED + i, restore=False).items():
            calibration[seed].append({"file": path.name, **row})
    for seed, rows in calibration.items():
        folder = paths[seed]
        t = calibration_thresholds([(r["low"], r["high"], r["local"]) for r in rows])
        if (folder / "thresholds.json").is_file() and t != thresholds_from(folder):
            raise ValueError(f"Recomputed normal calibration differs: {category}/{seed}")
        write_rows(folder / "calibration.csv", rows)
        write_json(folder / "thresholds.json", dict(zip(THRESHOLD_KEYS, t)))
    print(f"{category}: calibration locked for seeds {list(seeds)}", flush=True)
    for i, name in enumerate(opaque):
        if name in waiting:
            scores = banks.score(base / "test" / name, seeds, RNG_SEED + i, restore=True)
            for seed, row in scores.items():
                path = raw_file(paths[seed], name)
                if not path.is_file():
                    save_raw(path, row)
        if (i + 1) % 25 == 0 or i + 1 == len(opaque):
            print(f"{category}: {i + 1}/{len(opaque)} queries for seeds {list(seeds)}", flush=True)


def infer(plan):
    low, decoder = load_model(), load_upsampler()
    for category in UNSEEN:
        selection = plan["categories"][category]
        audit = read_json(RUN / category / "input_audit.json")
        opaque = tuple(audit["test_sha256"])
        category_done = RUN / category / "inference_complete.json"
        if category_done.is_file():
            continue
        try:
            infer_group(category, selection, opaque, low, decoder, SEEDS)
        except torch.OutOfMemoryError:
            # Return from the exception before clearing abandoned bank tensors.
            fallback = True
            print(f"{category}: retry remaining queries one seed at a time", flush=True)
        else:
            fallback = False
        gc.collect()
        torch.cuda.empty_cache()
        if fallback:
            for seed in SEEDS:
                infer_group(category, selection, opaque, low, decoder, (seed,))
                gc.collect()
                torch.cuda.empty_cache()
        write_json(category_done, {"test_images": len(opaque), "seeds": list(SEEDS),
                                   "memory_fallback": fallback})
    write_json(RUN / "inference_complete.json", {"categories": list(UNSEEN), "unique_test_images": 1202})


def evaluate_category(category, selection):
    audit = read_json(RUN / category / "input_audit.json")
    opaque = tuple(audit["test_sha256"])
    shape = tuple(audit["original_shape"])
    cases = selection["test_metadata"]
    if len(cases) != len(opaque):
        raise ValueError(f"Test metadata count differs: {category}")
    with ZipFile(ARCHIVE) as archive:
        annotated = ground_truth(archive, cases, shape)
    rows = []
    for seed in SEEDS:
        folder = RUN / category / f"seed_{seed}"
        done = folder / "metrics.json"
        if done.is_file():
            rows.extend(read_json(done))
            continue
        thresholds = thresholds_from(folder)
        paths = [raw_file(folder, name) for name in opaque]
        predictions = []
        for name, file, case in zip(opaque, paths, cases, strict=True):
            with np.load(file) as raw:
                official = float(raw["low"])
                _, final = fuse_scores(official, float(raw["high"]), float(raw["local"]), thresholds)
            label = int(case["mask"] is not None)
            for arm, score, threshold in zip(ARMS, (official, final), (thresholds[0], thresholds[4]), strict=True):
                bad = score > threshold
                predictions.append(dict(category=category, seed=seed, case_id=name, file=case["image"],
                                        label=label, arm=arm, score=score, threshold=threshold,
                                        decision="NG" if bad else "OK", outcome=outcome(label, bad)))
        write_rows(folder / "predictions.csv", predictions)
        metrics = []
        for arm in ARMS:
            subset = [r for r in predictions if r["arm"] == arm]
            tp, tn, fp, fn = (sum(r["outcome"] == key for r in subset) for key in ("TP", "TN", "FP", "FN"))
            auc = roc_auc_score([r["label"] for r in subset], [r["score"] for r in subset])
            pixels = evaluate_maps(paths, shape, annotated, thresholds, arm == ARMS[1])
            metrics.append(dict(category=category, seed=seed, arm=arm, test_images=len(subset),
                                image_auroc=float(auc), **pixels, TP=tp, TN=tn, FP=fp, FN=fn,
                                errors=fp + fn, f1=2 * tp / (2 * tp + fp + fn)))
        write_json(done, metrics)
        rows.extend(metrics)
        print(f"{category} seed {seed}: original-size metrics complete", flush=True)
    return rows


def evaluate(plan):
    # A complete prediction manifest is required before opening any ground truth.
    marker = read_json(RUN / "inference_complete.json")
    if marker["categories"] != list(UNSEEN) or marker["unique_test_images"] != 1202:
        raise ValueError("Inference boundary marker is incomplete")
    for category in UNSEEN:
        audit = read_json(RUN / category / "input_audit.json")
        for seed in SEEDS:
            folder = RUN / category / f"seed_{seed}"
            if not (folder / "thresholds.json").is_file() or any(
                    not raw_file(folder, name).is_file() for name in audit["test_sha256"]):
                raise ValueError(f"Missing frozen prediction or threshold: {category}/{seed}")
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(evaluate_category, c, plan["categories"][c]) for c in UNSEEN]
        rows = [row for job in jobs for row in job.result()]
    write_rows(RUN / "comparison.csv", rows)
    print("Stage 3: all 36 arm × setting metrics evaluated.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure_inference()
    plan = register(args.resume)
    if not (RUN / "inference_complete.json").is_file():
        inputs(plan)
        infer(plan)
    evaluate(plan)


if __name__ == "__main__":
    main()
