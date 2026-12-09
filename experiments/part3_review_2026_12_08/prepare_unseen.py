"""Check the unused VisA split and freeze the selection before any inference."""

import csv
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from experiment_utils.common import ROOT, load_manifest, sha256, write_json
from part3.records import read_json
from .inference import OUTPUT

UNSEEN = ("macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4")
ARCHIVE = ROOT / "VisA_20220922.zip"
PREFIX = "visual_anomaly_(visa)_dataset/"


def prepare():
    used = load_manifest()["categories"]
    if set(used) & set(UNSEEN):
        raise ValueError("Some requested classes already belong to the development split")
    with ZipFile(ARCHIVE) as archive:
        split = archive.read(PREFIX + "split_csv/1cls.csv")
        rows = list(csv.DictReader(split.decode("utf-8-sig").splitlines()))
        members = set(archive.namelist())
    categories = {}
    for category in UNSEEN:
        selected = [row for row in rows if row["object"] == category]
        if len({row["image"] for row in selected}) != len(selected):
            raise ValueError(f"Duplicate split entry: {category}")
        files = {"train": [], "test": []}
        for row in selected:
            image = PREFIX + row["image"]
            mask = PREFIX + row["mask"] if row["mask"] else None
            if image not in members or (mask and mask not in members):
                raise ValueError(f"Missing archive member: {image}")
            if row["split"] == "train":
                if row["label"] != "normal" or mask:
                    raise ValueError(f"Invalid training entry: {image}")
                files["train"].append(image)
            else:
                if row["split"] != "test" or (row["label"] != "normal") != bool(mask):
                    raise ValueError(f"Invalid test entry: {image}")
                files["test"].append({"image": image, "mask": mask})
        train = sorted(files["train"], key=lambda file: PurePosixPath(file).name)
        if len(train) < 32:
            raise ValueError(f"{category}: fewer than 32 normal training images")
        tests = files["test"]
        good_count = sum(row["mask"] is None for row in tests)
        if not 0 < good_count < len(tests):
            raise ValueError(f"{category}: both test labels must be present")
        categories[category] = {"train_count": len(train), "test_good": good_count,
                                "test_bad": len(tests) - good_count, "calibration": train[:20],
                                "references": {str(i): train[20 + i * 4:24 + i * 4] for i in range(3)},
                                "test_metadata": tests}
        print(f"{category}: {len(train)} normal train, {good_count} good and {len(tests) - good_count} bad test")
    manifest = {
        "split_csv_sha256": hashlib.sha256(split).hexdigest(),
        "categories": categories, "shots": 4, "seeds": [0, 1, 2],
        "selection": "sort train normal filenames; reserve first 20; use next 12 in disjoint 4-image slices",
        "primary_arms": ["official frozen DINO 448", "frozen Final 448/672/tiles and dual AnyUp"],
        "weights": {p: sha256(ROOT / p) for p in ("models/anyup/anyup_paper.pth",
                                                "models/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")},
        "frozen_score": "report's 50/50 global scale fusion then 50/50 global-local fusion",
        "thresholds": "fixed 95th-percentile calibration, using only the listed normal train images",
        "primary_metrics": ["image AUROC", "pixel AUROC", "pixel AP", "AUPRO@0.30"],
        "status": "split and model plan frozen; test metadata only; no test predictions generated",
    }
    output = OUTPUT / "stage3" / "split_manifest.json"
    if output.exists() and read_json(output) != manifest:
        raise ValueError("An existing split lock differs")
    write_json(output, manifest)
    names = ("branches.py", "inference.py", "evaluation_banks.py", "stage3.py",
             "stage3_metrics.py", "prepare_unseen.py")
    files = [Path(__file__).with_name(name) for name in names]
    files += [ROOT / name for name in ("anomaly_dino/official.py", "anomaly_dino/predict.py",
                                       "part3/upsampling.py", "part3/local_features.py")]
    lock = {
        "split_sha256": sha256(output),
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        "third_party_revisions": {
            "AnomalyDINO": "b9d1c2648e3a5247437d4d953d907a8f3d994457",
            "dinov2": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
            "anyup": "351807a9c4287368732cc247f26c7c81c9139af4",
        },
    }
    lock_file = output.with_name("method_lock.json")
    if lock_file.exists() and read_json(lock_file) != lock:
        raise ValueError("An existing method lock differs")
    write_json(lock_file, lock)


if __name__ == "__main__":
    prepare()
