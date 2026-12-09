"""Frozen 4-shot endpoints and prespecified cascade operating points."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from experiment_utils.common import DATA, ROOT, load_manifest
from part3.records import CATEGORIES, read_json, read_keyed, read_rows
from .inference import OUTPUT
from .prepare_unseen import UNSEEN
from .evaluation_banks import thresholds_from
from .stage3 import DATA as UNSEEN_DATA, RNG_SEED, RUN as UNSEEN_RUN, STAGE as UNSEEN_STAGE


RUN = OUTPUT / "stage4" / "cascade_4shot"
SEEDS = (0, 1, 2)
COHORTS = {"original": CATEGORIES, "unseen": UNSEEN}
BANDS = ((.90, 1.10), (.85, 1.15), (.75, 1.25), (.60, 1.40), (.50, 1.50))
MODES = ("official", "band_090_110", "band_085_115", "band_075_125",
         "band_060_140", "band_050_150", "final")
ARMS = ("official_448", "full_final")
ORIGINAL_RESULT = ROOT / "report/evidence/final_development_endpoints.csv"


def final_arm(name):
    # Early held-out runs used a different identifier for the full endpoint.
    return ARMS[1] if name.startswith("final_") else name


def switch_bucket(ratio):
    return next((i for i, (low, high) in enumerate(BANDS) if low <= ratio <= high), len(BANDS))


def uses_final(mode_index, bucket):
    # Mode numbers 1–5 successively include more of the nested buckets.
    return bucket < mode_index


@dataclass(frozen=True)
class Case:
    key: str
    image: Path
    rng_seed: int
    label: int
    low_score: float
    final_score: float
    mask: Path | str | None
    cache: Path
    learned: tuple[Path, Path] | None = None


@dataclass(frozen=True)
class Setting:
    cohort: str
    category: str
    seed: int
    references: tuple[Path, ...]
    thresholds: tuple[float, ...]
    cases: tuple[Case, ...]


def original_setting(category, seed, manifest):
    setting = Path(category) / f"shot_4/seed_{seed}"
    base = ROOT / "results"
    roots = ("part2", "part3/high_resolution_pilot", "part3/multiscale_fusion",
             "part3_rebuild/feature_upsample/tiles_global", "part3_rebuild/tri_context_fusion")
    metrics = [read_json(base / group / setting / "metrics.json") for group in roots]
    references = manifest["references"]["4"][str(seed)]
    if any(m.get("references", m.get("reference_filenames")) != references for m in metrics):
        raise ValueError(f"Cached reference names do not match: {category}/seed {seed}")
    if any(sorted(m.get("calibration_files", m.get("calibration_filenames"))) != sorted(manifest["calibration"])
           for m in metrics):
        raise ValueError(f"Cached normal calibration differs: {category}/seed {seed}")
    thresholds = tuple(float(m["threshold"]) for m in metrics)
    official = read_keyed(base / roots[0] / setting / "predictions.csv", "file")
    final = read_keyed(base / roots[-1] / setting / "predictions.csv", "file")
    if set(official) != set(final):
        raise ValueError(f"Unpaired frozen endpoint predictions: {category}/seed {seed}")
    cases = []
    for i, key in enumerate(sorted(official)):
        low, high = official[key], final[key]
        label = int(low["label"])
        if (int(high["label"]) != label or float(low["threshold"]) != thresholds[0]
                or float(high["threshold"]) != thresholds[4]):
            raise ValueError(f"Endpoint scores refer to different cutoffs or labels: {key}")
        file = DATA / category / key
        mask = DATA / category / "ground_truth/bad" / (file.stem + ".png") if label else None
        suffix = (Path(category) / key.removeprefix("test/")).with_suffix(".npz")
        learned = (base / "part3/anyup_score_maps/maps" / suffix,
                   base / "part3_rebuild/anyup_672_maps/maps" / suffix)
        cases.append(Case(key, file, RNG_SEED + i, label, float(low["score"]), float(high["score"]), mask,
                          base / roots[0] / setting / low["anomaly_map"], learned))
    refs = tuple(DATA / category / "train/good" / name for name in references)
    return Setting("original", category, seed, refs, thresholds, tuple(cases))


def unseen_setting(category, seed, selection):
    folder = UNSEEN_RUN / category / f"seed_{seed}"
    t = thresholds_from(folder)
    outputs = {}
    for row in read_rows(folder / "predictions.csv"):
        index = (row["case_id"], final_arm(row["arm"]))
        if index in outputs:
            raise ValueError(f"Duplicate frozen prediction: {category}/{index}")
        outputs[index] = row
    cases = []
    for i, item in enumerate(selection["test_metadata"]):
        name = f"case_{i:04}.JPG"
        label = int(item["mask"] is not None)
        low, final = (outputs[(name, arm)] for arm in ARMS)
        if any(row["file"] != item["image"] or int(row["label"]) != label or float(row["threshold"]) != threshold
               for row, threshold in zip((low, final), (t[0], t[4]), strict=True)):
            raise ValueError(f"Stage 3 endpoint record differs from the lock: {category}/{name}")
        cases.append(Case(item["image"], UNSEEN_DATA / category / "test" / name,
                          RNG_SEED + i, label, float(low["score"]), float(final["score"]),
                          item["mask"], folder / "maps" / Path(name).with_suffix(".npz")))
    if len(outputs) != 2 * len(cases):
        raise ValueError(f"Stage 3 endpoint prediction count differs: {category}")
    refs = tuple(UNSEEN_DATA / category / "train/good" / PurePosixPath(p).name
                 for p in selection["references"][str(seed)])
    return Setting("unseen", category, seed, refs, t, tuple(cases))


def frozen_settings():
    original = load_manifest()["categories"]
    unseen = read_json(UNSEEN_STAGE / "split_manifest.json")["categories"]
    return ([original_setting(c, s, original[c]) for c in CATEGORIES for s in SEEDS] +
            [unseen_setting(c, s, unseen[c]) for c in UNSEEN for s in SEEDS])


def endpoint_metrics():
    records = {}
    for row in read_rows(ORIGINAL_RESULT):
        records[("original", row["category"], int(row["seed"]), row["arm"])] = row
    for row in read_rows(UNSEEN_RUN / "comparison.csv"):
        records[("unseen", row["category"], int(row["seed"]), final_arm(row["arm"]))] = row
    return records
